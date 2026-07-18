# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator: semi-autoregressive parallel drafting.

DSpark drafts a block of ``num_speculative_tokens`` tokens in one parallel pass
(reusing the DFlash machinery: context-KV precompute + a query-block forward),
then injects intra-block dependency with a lightweight sequential Markov head.

Differences from DFlash:
  * Anchor-as-first-prediction: each request emits exactly ``N =
    num_speculative_tokens`` query tokens (anchor + N-1 noise), NOT ``1 + N``.
    Every query position is a prediction (the anchor predicts the first draft
    token), so we sample at all N positions and ``sample_pos = query_pos + 1``
    (standard next-token), whereas DFlash's masks sit AT the predicted position.
    This is the ``sample_from_anchor`` path in the shared prepare-inputs kernel.
    Speculators-format checkpoints instead use the DFlash ``1 + N`` fill-in
    layout (anchor is the bonus token).
  * Sequential Markov sampling: instead of DFlash's single parallel sample, we
    sample left-to-right, adding a prefix-dependent Markov bias derived from the
    previously sampled token at each step.

CUDA graphs (FULL, mirroring DFlash) cover the whole draft step: the parallel
backbone forward AND the sequential Markov sampling.
"""

import math
import os
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_tp_group
from vllm.triton_utils import tl, triton
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model


@triton.jit
def _dspark_local_markov_embed_out_kernel(
    token_ids_ptr,
    local_w1_ptr,
    output_ptr,
    partition_start,
    partition_size,
    markov_rank: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    token_id = tl.load(token_ids_ptr + req_idx).to(tl.int64)
    local_id = token_id - partition_start
    owned = (local_id >= 0) & (local_id < partition_size)
    local_id = tl.maximum(0, tl.minimum(local_id, partition_size - 1))
    block = tl.arange(0, BLOCK_SIZE)
    mask = block < markov_rank
    values = tl.load(
        local_w1_ptr + local_id * markov_rank + block,
        mask=mask & owned,
        other=0.0,
    )
    tl.store(output_ptr + req_idx * markov_rank + block, values, mask=mask)


class DSparkSpeculator(DFlashSpeculator):
    _speculator_name = "DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        # Anchor-as-first (N slots) unless the checkpoint uses the 1+N fill-in
        # block, where the anchor is a separate bonus token.
        self.sample_from_anchor = not getattr(
            self.draft_model_config.hf_config, "dspark_bonus_anchor", False
        )
        if self.sample_from_anchor:
            self.num_query_per_req = self.num_speculative_steps
        else:
            self.num_query_per_req = 1 + self.num_speculative_steps

        # DSpark consumes mean-pooled target aux hidden states at the target
        # layers, combined to hidden_size via main_proj. Store that combined
        # main_x (hidden_size wide). DSpark does not use the same pre-allocated buffer
        # that DeepSeek-V4's MTP uses.
        draft_hidden = self.draft_model_config.get_hidden_size()
        self.hidden_states = torch.zeros(
            self.max_num_tokens, draft_hidden, dtype=self.dtype, device=device
        )

        self.dflash_causal = False

        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )

        self._anchor_idx = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )

        # Reduced-vocab probabilistic drafting only; set in load_draft_model.
        self._d2t_scatter_index: torch.Tensor | None = None
        self._draft_scatter_buf: torch.Tensor | None = None

        # The private XPU PIECEWISE graph can safely include the fixed-width
        # sequential sampler as a trailing segment. Unlike monolithic FULL
        # replay, the breakable graph keeps attention/collectives as explicit
        # eager boundaries while graphing the launch-heavy pure tensor work.
        self._piecewise_sample_graph = (
            os.environ.get("VLLM_XPU_DSPARK_PIECEWISE_SAMPLE_GRAPH", "0") == "1"
        )
        self._sample_graph_runner: BreakableCUDAGraphWrapper | None = None

        # The ordinary TP4 Markov head performs an embedding all-reduce and a
        # full-vocabulary logits all-gather at every sequential draft position.
        # The two BF16 matrices are only 129280x256 each, so an experimental
        # fixed-geometry path replicates them once at model load and preserves
        # the original per-shard GEMV geometry locally. This removes fourteen
        # decode-time collectives at the cost of about 99 MiB/rank beyond the
        # already-loaded local shards.
        self._replicate_markov = (
            os.environ.get("VLLM_XPU_DSPARK_REPLICATED_MARKOV", "0") == "1"
        )
        self._fixed_m7_target_inputs = (
            os.environ.get("VLLM_XPU_DSPARK_FIXED_M7_TARGET_INPUTS", "0") == "1"
        )
        self._persistent_markov = (
            os.environ.get("VLLM_XPU_DSPARK_PERSISTENT_MARKOV", "0") == "1"
        )
        self._replicate_markov_w1 = (
            os.environ.get("VLLM_XPU_DSPARK_REPLICATED_MARKOV_W1", "0") == "1"
        )
        self._direct_draft_output = (
            os.environ.get("VLLM_XPU_DSPARK_DIRECT_DRAFT_OUTPUT", "0") == "1"
        )
        self._greedy_request_copy_elision = (
            os.environ.get("VLLM_XPU_DSPARK_GREEDY_COPY_ELISION", "0") == "1"
        )
        self._markov_bias_scale = float(
            os.environ.get("VLLM_XPU_DSPARK_MARKOV_BIAS_SCALE", "1.0")
        )
        if not math.isfinite(self._markov_bias_scale) or self._markov_bias_scale < 0.0:
            raise ValueError(
                "VLLM_XPU_DSPARK_MARKOV_BIAS_SCALE must be finite and non-negative"
            )
        self._replicated_markov_w1: torch.Tensor | None = None
        self._replicated_markov_w2: torch.Tensor | None = None
        self._markov_partition_size = 0
        self._persistent_local_w1: torch.Tensor | None = None
        self._persistent_local_w2: torch.Tensor | None = None
        self._persistent_embed: torch.Tensor | None = None
        self._persistent_local_bias: torch.Tensor | None = None
        self._persistent_gathered_bias: torch.Tensor | None = None
        self._persistent_logits: torch.Tensor | None = None
        self._persistent_prev: torch.Tensor | None = None
        self._persistent_partition_start = 0

    def capture(self) -> None:
        if self._piecewise_sample_graph and self._sample_graph_runner is None:
            self._sample_graph_runner = BreakableCUDAGraphWrapper(
                self._run_sample_graph, self.vllm_config
            )
        super().capture()

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Keep target PIECEWISE graphs enabled while allowing the DSpark draft
        # graph to be isolated.  This is intentionally XPU/diagnostic opt-in:
        # repeated identical greedy requests currently expose stale mutable
        # draft state under FULL replay, whereas eager DSpark is deterministic.
        if os.environ.get("VLLM_XPU_DSPARK_DISABLE_DRAFT_GRAPH", "0") == "1":
            cudagraph_mode = CUDAGraphMode.NONE
        elif os.environ.get("VLLM_XPU_DSPARK_PIECEWISE_DRAFT_GRAPH", "0") == "1":
            # DFlash defaults to FULL_DECODE_ONLY because CUDA/ROCm can capture
            # the complete parallel draft.  XPU target execution instead uses
            # the breakable PIECEWISE runner; give DSpark the same treatment so
            # attention/collective boundaries are not baked into one unsafe
            # Level Zero graph.
            self.query_cudagraph_manager = DFlashCudaGraphManager(
                self.vllm_config,
                self.device,
                CUDAGraphMode.PIECEWISE,
                decode_query_len=self.num_query_per_req,
            )
            # This private manager only ever sees one active request and a
            # fixed DSpark query width.  Generic PIECEWISE initialization also
            # schedules smaller 1/2/4-token warmups; those are unreachable at
            # runtime and can accidentally enter K160-only M=2 fast paths while
            # warming the 256-expert draft.  Capture only the smallest graph
            # that can serve the fixed query width (M=8 for DSpark-7).
            if os.environ.get("VLLM_XPU_DSPARK_EXACT_QUERY_CAPTURE", "0") == "1":
                selected = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.PIECEWISE,
                    num_tokens=self.num_query_per_req,
                    num_reqs=None,
                )
                self.query_cudagraph_manager._capture_descs[CUDAGraphMode.PIECEWISE] = [
                    selected
                ]
                self.query_cudagraph_manager._candidates[
                    (self.num_query_per_req, 0)
                ] = [selected]
            else:
                descs = self.query_cudagraph_manager._capture_descs.get(
                    CUDAGraphMode.PIECEWISE, []
                )
                eligible = [
                    desc for desc in descs if desc.num_tokens >= self.num_query_per_req
                ]
                if eligible:
                    selected = min(eligible, key=lambda desc: desc.num_tokens)
                    self.query_cudagraph_manager._capture_descs[
                        CUDAGraphMode.PIECEWISE
                    ] = [selected]
            return
        super().init_cudagraph_manager(cudagraph_mode)

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        markov_head = model.model.markov_head
        local_w1 = markov_head.markov_w1.weight
        local_w2 = markov_head.markov_w2.weight
        if self._persistent_markov:
            if (
                self.max_num_reqs != 1
                or self.num_speculative_steps != 7
                or self.draft_logits is not None
                or getattr(model, "draft_id_to_target_id", None) is not None
                or model.logits_processor.scale != 1.0
                or model.logits_processor.soft_cap is not None
                or local_w1.shape != local_w2.shape
                or local_w1.shape[1] != 256
                or local_w1.shape[0] * 4 != self.vocab_size
            ):
                raise RuntimeError(
                    "persistent DSpark Markov requires greedy full-vocab "
                    "TP4 decoding with max_num_reqs=1, M=7, rank=256, "
                    "scale=1, and no soft cap"
                )
            partition = local_w1.shape[0]
            rank = local_w1.shape[1]
            self._persistent_local_w1 = local_w1
            self._persistent_local_w2 = local_w2
            self._persistent_embed = torch.empty(
                (1, rank), dtype=local_w1.dtype, device=self.device
            )
            self._persistent_local_bias = torch.empty(
                (1, partition), dtype=local_w2.dtype, device=self.device
            )
            self._persistent_gathered_bias = torch.empty(
                (4, partition), dtype=local_w2.dtype, device=self.device
            )
            self._persistent_logits = torch.empty(
                (1, self.vocab_size), dtype=local_w2.dtype, device=self.device
            )
            self._persistent_prev = torch.empty(
                (1,), dtype=torch.int64, device=self.device
            )
            self._persistent_partition_start = get_tp_group().rank_in_group * partition
            if self._replicate_markov_w1:
                if self._replicate_markov:
                    raise RuntimeError(
                        "W1-only and full Markov replication are mutually exclusive"
                    )
                self._replicated_markov_w1 = tensor_model_parallel_all_gather(
                    local_w1, dim=0
                ).contiguous()
                if self._replicated_markov_w1.shape != (
                    self.vocab_size,
                    rank,
                ):
                    raise RuntimeError(
                        "replicated DSpark W1 gather produced unexpected geometry: "
                        f"w1={tuple(self._replicated_markov_w1.shape)}"
                    )
        if self._replicate_markov:
            if (
                self.max_num_reqs != 1
                or self.num_speculative_steps != 7
                or self.draft_logits is not None
                or getattr(model, "draft_id_to_target_id", None) is not None
                or model.logits_processor.scale != 1.0
                or model.logits_processor.soft_cap is not None
            ):
                raise RuntimeError(
                    "replicated DSpark Markov requires greedy full-vocab "
                    "TP decoding with max_num_reqs=1, M=7, scale=1, and no soft cap"
                )
            if (
                local_w1.shape != local_w2.shape
                or local_w1.shape[1] != 256
                or local_w1.shape[0] * 4 != self.vocab_size
            ):
                raise RuntimeError(
                    "unexpected DSpark Markov shard geometry: "
                    f"w1={tuple(local_w1.shape)}, w2={tuple(local_w2.shape)}"
                )
            self._replicated_markov_w1 = tensor_model_parallel_all_gather(
                local_w1, dim=0
            ).contiguous()
            self._replicated_markov_w2 = tensor_model_parallel_all_gather(
                local_w2, dim=0
            ).contiguous()
            if (
                self._replicated_markov_w1.shape
                != (
                    self.vocab_size,
                    local_w1.shape[1],
                )
                or self._replicated_markov_w2.shape != self._replicated_markov_w1.shape
            ):
                raise RuntimeError(
                    "replicated DSpark Markov gather produced unexpected geometry: "
                    f"w1={tuple(self._replicated_markov_w1.shape)}, "
                    f"w2={tuple(self._replicated_markov_w2.shape)}"
                )
            self._markov_partition_size = local_w2.shape[0]
        # Reduced draft vocab: probabilistic rejection sampling indexes draft
        # logits by target id, so precompute the draft->target column map and a
        # scratch buffer to scatter logits into target vocab before sampling.
        if self.draft_logits is not None and model.draft_id_to_target_id is not None:
            d2t = model.draft_id_to_target_id
            self._d2t_scatter_index = (
                torch.arange(d2t.shape[0], device=d2t.device) + d2t
            )
            # -inf once; the per-step scatter overwrites the draft->target
            # columns. Kept separate from draft_logits to avoid aliasing.
            self._draft_scatter_buf = torch.full(
                (self.max_num_reqs, self.vocab_size),
                float("-inf"),
                dtype=self.draft_logits.dtype,
                device=self.device,
            )
        return model

    def _run_sample_graph(self, head_hidden: torch.Tensor) -> torch.Tensor:
        """Fixed-M7 sampler with caller-owned input/output buffers."""
        # The exact-query graph is restricted to one active request. Fail
        # closed if this experimental boundary is used with another geometry.
        if self.max_num_reqs != 1 or self.num_query_per_req != 7:
            raise RuntimeError(
                "DSpark PIECEWISE sample graph requires max_num_reqs=1 and M=7"
            )
        self._sample_sequential(1, head_hidden)
        return head_hidden

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        # Sequential Markov sampling over the backbone's output hidden states.
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        # Per-(req, position) head hidden, ordered (req, step).
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        # Draft-vocab logits; sampled ids are remapped to target vocab below.
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]

        for i in range(n_spec):
            # Sequential stage: Markov bias from the previously sampled token.
            if self._persistent_local_w1 is not None:
                assert self._persistent_local_w2 is not None
                assert self._persistent_embed is not None
                assert self._persistent_local_bias is not None
                assert self._persistent_gathered_bias is not None
                assert self._persistent_logits is not None
                assert self._persistent_prev is not None
                markov_w1 = (
                    self._replicated_markov_w1
                    if self._replicate_markov_w1
                    else self._persistent_local_w1
                )
                partition_start = (
                    0 if self._replicate_markov_w1 else self._persistent_partition_start
                )
                partition_size = (
                    self.vocab_size
                    if self._replicate_markov_w1
                    else self._persistent_local_w1.shape[0]
                )
                _dspark_local_markov_embed_out_kernel[(num_reqs,)](
                    prev,
                    markov_w1,
                    self._persistent_embed,
                    partition_start,
                    partition_size,
                    markov_rank=self._persistent_local_w1.shape[1],
                    BLOCK_SIZE=256,
                )
                if not self._replicate_markov_w1:
                    dist.all_reduce(
                        self._persistent_embed,
                        group=get_tp_group().device_group,
                    )
                torch.mm(
                    self._persistent_embed,
                    self._persistent_local_w2.t(),
                    out=self._persistent_local_bias,
                )
                dist.all_gather_into_tensor(
                    self._persistent_gathered_bias,
                    self._persistent_local_bias,
                    group=get_tp_group().device_group,
                )
                torch.add(
                    base_logits[:, i],
                    self._persistent_gathered_bias.view(1, self.vocab_size),
                    alpha=self._markov_bias_scale,
                    out=self._persistent_logits,
                )
                if self._direct_draft_output:
                    draft_sampled_i = self.draft_tokens[:num_reqs, i]
                    torch.argmax(
                        self._persistent_logits,
                        dim=-1,
                        out=draft_sampled_i,
                    )
                else:
                    torch.argmax(
                        self._persistent_logits,
                        dim=-1,
                        out=self._persistent_prev,
                    )
                    draft_sampled_i = self._persistent_prev
            else:
                if self._replicated_markov_w1 is not None:
                    assert self._replicated_markov_w2 is not None
                    markov_embed = F.embedding(prev, self._replicated_markov_w1)
                    # Keep each output GEMV at exactly the original TP
                    # partition width. Besides limiting workspace, this
                    # preserves the production reduction geometry for every
                    # vocabulary row.
                    bias = torch.cat(
                        [
                            F.linear(
                                markov_embed,
                                self._replicated_markov_w2.narrow(
                                    0,
                                    partition * self._markov_partition_size,
                                    self._markov_partition_size,
                                ),
                            )
                            for partition in range(4)
                        ],
                        dim=-1,
                    )
                else:
                    markov_embed = self.model.markov_embed(prev)
                    bias = self.model.markov_bias(markov_embed)
                logits_i = torch.add(
                    base_logits[:, i], bias, alpha=self._markov_bias_scale
                )
                if self.draft_logits is not None:
                    # Probabilistic: sample in target vocab (a reduced draft
                    # vocab is scattered into its target columns; full vocab
                    # is already there).
                    if self._d2t_scatter_index is not None:
                        assert self._draft_scatter_buf is not None
                        buf = self._draft_scatter_buf[:num_reqs]
                        buf.index_copy_(
                            1, self._d2t_scatter_index, logits_i.to(buf.dtype)
                        )
                        logits_i = buf
                    # sample_pos is predicted position Q; verification keys
                    # Gumbel by the predecessor (Q-1).
                    draft_sampled_i = gumbel_sample(
                        logits_i,
                        idx_map[:, i],
                        self.temperature,
                        self.seeds,
                        sample_pos[:, i] - 1,
                        apply_temperature=True,
                        output_processed_logits=self.draft_logits,
                        output_processed_logits_col=self._step_cols[i],
                        use_fp64=self.use_fp64_gumbel,
                    )
                else:
                    draft_sampled_i = self.model.map_draft_to_target(
                        logits_i.argmax(dim=-1)
                    )
            if not (
                self._persistent_local_w1 is not None and self._direct_draft_output
            ):
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        # Full draft step (captured under CUDA graph): parallel backbone forward
        # then sequential Markov sampling over its hidden state outputs.
        with record_function_or_nullcontext("dspark: backbone"):
            head_hidden = self._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
        if (
            self._piecewise_sample_graph
            and cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        ):
            assert self._sample_graph_runner is not None
            with record_function_or_nullcontext("dspark: markov_sample_graph"):
                self._sample_graph_runner(head_hidden)
        else:
            with record_function_or_nullcontext("dspark: markov_sample"):
                self._sample_sequential(num_reqs, head_hidden)
