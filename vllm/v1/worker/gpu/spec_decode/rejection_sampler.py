# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import numpy as np
import torch

from vllm.config import SpeculativeConfig
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.spec_decode.utils import unconditional_to_conditional_rates
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    get_num_sampled_and_rejected,
)
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.logprob import compute_topk_logprobs
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    greedy_rejection_from_target_tokens,
    greedy_rejection_sample,
    rejection_sample,
)


@triton.jit
def _flatten_sampled_kernel(
    # [num_logits]
    flat_sampled_ptr,
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_sampled = tl.load(num_sampled_ptr + req_idx)
    for i in range(num_sampled):
        token_id = tl.load(sampled_ptr + req_idx * sampled_stride + i)
        tl.store(flat_sampled_ptr + start_idx + i, token_id)


class RejectionSampler:
    def __init__(
        self,
        sampler: Sampler,
        spec_config: SpeculativeConfig,
        device: torch.device,
    ):
        self.sampler = sampler
        self.num_speculative_steps = spec_config.num_speculative_tokens
        rejection_sample_method = spec_config.rejection_sample_method
        self.use_block_verification: bool = False
        self.synthetic_conditional_rates: torch.Tensor | None = None
        self.use_greedy_fused_rejection = (
            os.environ.get("VLLM_XPU_GREEDY_FUSED_REJECTION", "0") == "1"
        )
        self.use_greedy_sharded_target_argmax = (
            os.environ.get("VLLM_XPU_GREEDY_SHARDED_TARGET_ARGMAX", "0") == "1"
        )
        if rejection_sample_method == "synthetic":
            assert spec_config.synthetic_acceptance_rates is not None
            self.synthetic_conditional_rates = torch.tensor(
                unconditional_to_conditional_rates(
                    spec_config.synthetic_acceptance_rates
                ),
                dtype=torch.float32,
                device=device,
            )
        elif rejection_sample_method == "block":
            self.use_block_verification = True

    def can_use_sharded_target_argmax(self, input_batch: InputBatch) -> bool:
        """Fail closed unless raw target argmax is the complete sampling policy."""
        idx_mapping_np = input_batch.idx_mapping_np
        sampling_states = self.sampler.sampling_states
        return bool(
            self.use_greedy_sharded_target_argmax
            and self.use_greedy_fused_rejection
            and self.synthetic_conditional_rates is None
            and not self.sampler.compute_nans
            and not np.any(input_batch.is_prefilling_np)
            and np.all(sampling_states.temperature.np[idx_mapping_np] == 0.0)
            and np.all(
                sampling_states.top_k.np[idx_mapping_np]
                == self.sampler.sampling_states.vocab_size
            )
            and np.all(sampling_states.top_p.np[idx_mapping_np] == 1.0)
            and np.all(sampling_states.min_p.np[idx_mapping_np] == 0.0)
            and sampling_states.max_num_logprobs(idx_mapping_np) == NO_LOGPROBS
            and not np.any(self.sampler.penalties_state.use_penalty[idx_mapping_np])
            and not np.any(self.sampler.logit_bias_state.use_logit_bias[idx_mapping_np])
            and int(self.sampler.bad_words_state.num_bad_words.np[idx_mapping_np].max())
            == 0
            and self.sampler.logprob_token_ids_state.max_num_token_ids(idx_mapping_np)
            == 0
        )

    def from_sharded_target_tokens(
        self,
        target_tokens: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        """Build the normal sampler result from exact global target top-1 IDs."""
        draft_sampled = input_batch.input_ids[input_batch.logits_indices]
        sampled, num_sampled, num_rejected = greedy_rejection_from_target_tokens(
            target_tokens,
            draft_sampled,
            input_batch.cu_num_logits,
            self.num_speculative_steps,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def _get_logprobs_tensors(
        self,
        input_batch: InputBatch,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        logits: torch.Tensor,
    ) -> LogprobsTensors | None:
        max_num_logprobs = self.sampler.sampling_states.max_num_logprobs(
            input_batch.idx_mapping_np
        )
        if max_num_logprobs == NO_LOGPROBS:
            return None

        num_reqs = input_batch.cu_num_logits.shape[0] - 1
        num_logits = logits.shape[0]
        flat_sampled = torch.zeros(
            num_logits, dtype=sampled.dtype, device=sampled.device
        )
        _flatten_sampled_kernel[(num_reqs,)](
            flat_sampled,
            sampled,
            sampled.stride(0),
            num_sampled,
            input_batch.cu_num_logits,
            num_warps=1,
        )
        expanded_logits = num_logits != input_batch.idx_mapping.shape[0]
        return compute_topk_logprobs(
            logits,
            max_num_logprobs,
            flat_sampled,
            input_batch.cu_num_logits_np.tolist() if expanded_logits else None,
        )

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: torch.Tensor | None = None,
    ) -> SamplerOutput:
        # NOTE(woosuk): We intentionally compute num_nans before sampling to make clear
        # that num_nans is computed before applying penalties and temperature.
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None

        draft_sampled = input_batch.input_ids[input_batch.logits_indices]
        pos = input_batch.positions[input_batch.logits_indices]
        processed_logits = self.sampler.apply_sampling_params(
            logits,
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping_np,
            pos,
            draft_sampled,
            input_batch.expanded_local_pos,
        )
        all_greedy = np.all(
            self.sampler.sampling_states.temperature.np[input_batch.idx_mapping_np]
            == 0.0
        )
        if (
            self.use_greedy_fused_rejection
            and all_greedy
            and draft_logits is None
            and self.synthetic_conditional_rates is None
            and not np.any(input_batch.is_prefilling_np)
        ):
            sampled, num_sampled, num_rejected = greedy_rejection_sample(
                processed_logits,
                draft_sampled,
                input_batch.cu_num_logits,
                input_batch.expanded_idx_mapping,
                input_batch.expanded_local_pos,
                self.sampler.sampling_states.temperature.gpu,
                self.num_speculative_steps,
            )
            fused_num_rejected = True
        else:
            sampled, num_sampled = rejection_sample(
                processed_logits,
                draft_logits,
                draft_sampled,
                input_batch.cu_num_logits,
                pos,
                input_batch.idx_mapping,
                input_batch.expanded_idx_mapping,
                input_batch.expanded_local_pos,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                self.num_speculative_steps,
                self.synthetic_conditional_rates,
                use_fp64=self.sampler.use_fp64_gumbel,
                use_block_verification=self.use_block_verification,
            )
            fused_num_rejected = False
        logprobs_tensors = self._get_logprobs_tensors(
            input_batch,
            sampled,
            num_sampled,
            processed_logits
            if self.sampler.logprobs_mode == "processed_logprobs"
            else logits,
        )

        if not fused_num_rejected:
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                num_sampled,
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.sampler.req_states.prefill_len.gpu,
            )

        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
