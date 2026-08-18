# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsLists, LogprobsTensors, SamplerOutput
from vllm.v1.sample.logits_processor.builtin import MinTokensLogitsProcessor
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.ops.bad_words import apply_bad_words_with_drafts
from vllm.v1.sample.ops.penalties import apply_all_penalties
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.sample.sampler import Sampler, _xpu_deterministic_greedy_sample
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.utils import unconditional_to_conditional_rates

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

logger = init_logger(__name__)

PLACEHOLDER_TOKEN_ID: tl.constexpr = -1
GREEDY_TEMPERATURE: tl.constexpr = 0
# Maximum number of speculative draft tokens allowed per request in a single
# step. This value is chosen to be large enough to handle typical use cases.
MAX_SPEC_LEN = 128


def _xpu_float_env(name: str, default: float = 0.0) -> float:
    try:
        return float(os.environ.get(name, str(default)) or str(default))
    except ValueError:
        return default


def _xpu_spec_margin_gate_enabled() -> bool:
    return (
        _xpu_float_env("VLLM_XPU_SPEC_DECODE_BONUS_MIN_MARGIN", 0.0) > 0.0
        or _xpu_float_env(
            "VLLM_XPU_SPEC_DECODE_REPLACEMENT_MIN_MARGIN", 0.0) > 0.0
    )


def _xpu_spec_suppress_replacement_enabled() -> bool:
    return (
        os.environ.get("VLLM_XPU_SPEC_DECODE_SUPPRESS_REPLACEMENT", "")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    )


def _xpu_spec_decode_draft_only_enabled() -> bool:
    return (
        os.environ.get("VLLM_XPU_SPEC_DECODE_DRAFT_ONLY", "")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    )


def _xpu_spec_decode_draft_only_accept_min_margin() -> float:
    """Return the minimum packed-verifier margin for trusting a draft.

    A packed verifier row can choose a different argmax than the ordinary
    one-token target at a near tie.  Draft-only mode has a safe recovery path:
    reject that row without emitting a packed target replacement, then let the
    scheduler run the ordinary target step.  Keep the gate opt-in so existing
    behavior and performance remain unchanged by default.
    """
    return max(
        0.0,
        _xpu_float_env(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY_ACCEPT_MIN_MARGIN", 0.0
        ),
    )


def _xpu_spec_decode_accept_min_margin() -> float:
    """Minimum margin for accepting a packed verifier draft row."""
    return max(
        0.0,
        _xpu_float_env("VLLM_XPU_SPEC_DECODE_ACCEPT_MIN_MARGIN", 0.0),
    )


def _xpu_spec_verify_trace_topk() -> int:
    """Return the bounded verifier-logit trace width.

    Values above one require the dense-logits verifier path.  The ordinary
    top-token-ID path remains untouched when this diagnostic is absent.
    """
    try:
        return max(
            1,
            min(
                16,
                int(
                    os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_VERIFY_TRACE_TOPK", "1"
                    )
                    or "1"
                ),
            ),
        )
    except ValueError:
        return 1


def _xpu_rejection_sync_debug_stage(stage: str) -> None:
    stages = {
        item.strip()
        for item in os.environ.get(
            "VLLM_XPU_REJECTION_SYNC_DEBUG_STAGES", "").split(",")
        if item.strip()
    }
    if "*" not in stages and stage not in stages:
        return
    try:
        torch.xpu.synchronize()
    except Exception as exc:
        raise RuntimeError(
            f"XPU rejection sampler sync failed at {stage}") from exc


def _select_spec_logits_rows(
    logits: torch.Tensor,
    indices: torch.Tensor,
    num_draft_tokens: list[int],
    *,
    target_rows: bool,
    draft_only: bool,
) -> torch.Tensor:
    if (
        os.environ.get("VLLM_XPU_SAFE_SPEC_LOGITS_SELECT", "0") != "1"
        or logits.device.type != "xpu"
    ):
        return logits[indices]

    total_target_rows = sum(num_draft_tokens)
    if target_rows:
        if total_target_rows == 0:
            return logits.new_empty((0, *logits.shape[1:]))
        if draft_only and logits.shape[0] == total_target_rows:
            return logits
        selected = torch.empty(
            (total_target_rows, *logits.shape[1:]),
            dtype=logits.dtype,
            device=logits.device,
        )
        src = 0
        dst = 0
        for num_draft in num_draft_tokens:
            if num_draft > 0:
                selected[dst:dst + num_draft].copy_(
                    logits[src:src + num_draft])
                dst += num_draft
            src += num_draft if draft_only else num_draft + 1
        return selected

    selected = torch.empty(
        (len(num_draft_tokens), *logits.shape[1:]),
        dtype=logits.dtype,
        device=logits.device,
    )
    src = 0
    for req_idx, num_draft in enumerate(num_draft_tokens):
        selected[req_idx].copy_(logits[src + num_draft])
        src += num_draft + 1
    return selected


class RejectionSampler(nn.Module):
    """
    The implementation strictly follows the algorithm described in
        https://arxiv.org/abs/2211.17192.
    However, we want to clarify the terminology used in the implementation:
    accepted tokens: tokens that are accepted based on the relationship
            between the "raw" draft and target probabilities.
    recovered tokens: tokens that are sampled based on the adjusted probability
        distribution, which is derived from both the draft and target
        probabilities.
    bonus tokens:
        If all proposed tokens are accepted, the bonus token is added to the
        end of the sequence. The bonus token is only sampled from the target
        probabilities. We pass in the bonus tokens instead of sampling them
        in the rejection sampler to allow for more flexibility in the
        sampling process. For example, we can use top_p, top_k sampling for
        bonus tokens, while spec decode does not support these sampling
        strategies.
    output tokens:
        Tokens are finally generated with the rejection sampler.
        output tokens = accepted tokens + recovered tokens + bonus tokens
    """

    def __init__(
        self,
        sampler: Sampler,
        spec_config: SpeculativeConfig | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.sampler = sampler
        logprobs_mode = self.sampler.logprobs_mode
        self.is_processed_logprobs_mode = logprobs_mode.startswith("processed")
        self.is_logits_logprobs_mode = logprobs_mode.endswith("logits")

        self.synthetic_conditional_rates: torch.Tensor | None = None
        if (
            spec_config is not None
            and spec_config.rejection_sample_method == "synthetic"
        ):
            assert spec_config.synthetic_acceptance_rates is not None
            self.synthetic_conditional_rates = torch.tensor(
                unconditional_to_conditional_rates(
                    spec_config.synthetic_acceptance_rates
                ),
                dtype=torch.float32,
                device=device,
            )
        self.synthetic_mode = self.synthetic_conditional_rates is not None
        self.xpu_bonus_logit_trace_file = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_BONUS_LOGIT_TRACE_FILE")
        self.xpu_bonus_logit_trace_max_lines = int(
            os.environ.get("VLLM_XPU_SPEC_DECODE_BONUS_LOGIT_TRACE_MAX_LINES",
                           "0") or "0")
        self.xpu_bonus_logit_trace_lines = 0
        self.xpu_spec_verify_trace_file = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_VERIFY_TRACE_FILE")
        self.xpu_spec_verify_trace_max_lines = int(
            os.environ.get("VLLM_XPU_SPEC_DECODE_VERIFY_TRACE_MAX_LINES",
                           "0") or "0")
        self.xpu_spec_verify_trace_lines = 0

    def forward(
        self,
        metadata: SpecDecodeMetadata,
        # [num_tokens, vocab_size]
        draft_probs: torch.Tensor | None,
        # [num_tokens + batch_size, vocab_size]
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput:
        """
        Args:
            metadata:
                Metadata for spec decoding.
            draft_probs (Optional[torch.Tensor]):
                Probability distribution for the draft tokens. Shape is
                [num_tokens, vocab_size]. Can be None if probabilities are
                not provided, which is the case for ngram spec decode.
            logits (torch.Tensor):
                Target model's logits probability distribution.
                Shape is [num_tokens + batch_size, vocab_size]. Here,
                probabilities from different requests are flattened into a
                single tensor because this is the shape of the output logits.
                NOTE: `logits` can be updated in place to save memory.
            sampling_metadata (vllm.v1.sample.metadata.SamplingMetadata):
                Additional metadata needed for sampling, such as temperature,
                top-k/top-p parameters, or other relevant information.
        Returns:
            SamplerOutput:
                Contains the final output token IDs and their logprobs if
                requested.
        """
        assert metadata.max_spec_len <= MAX_SPEC_LEN

        bonus_logits_indices = metadata.bonus_logits_indices
        target_logits_indices = metadata.target_logits_indices

        if metadata.tree_parent_indices is not None:
            if not sampling_metadata.all_greedy or self.synthetic_mode:
                raise NotImplementedError(
                    "The first DDTree endpoint supports exact greedy sampling only"
                )
            if sampling_metadata.max_num_logprobs is not None:
                raise NotImplementedError(
                    "DDTree logprobs require path-aware logits processing"
                )
            non_argmax_processors = (
                sampling_metadata.logitsprocs.non_argmax_invariant
            )
            unsupported_processors = [
                processor
                for processor in non_argmax_processors
                if not isinstance(processor, MinTokensLogitsProcessor)
            ]
            if (
                not sampling_metadata.no_penalties
                or sampling_metadata.bad_words_token_ids
                or sampling_metadata.allowed_token_ids_mask is not None
                or unsupported_processors
            ):
                raise NotImplementedError(
                    "DDTree penalties and logits processors are not implemented: "
                    f"no_penalties={sampling_metadata.no_penalties}, "
                    f"bad_words={bool(sampling_metadata.bad_words_token_ids)}, "
                    "allowed_mask="
                    f"{sampling_metadata.allowed_token_ids_mask is not None}, "
                    "unsupported_processors="
                    f"{[type(p).__name__ for p in unsupported_processors]}"
                )
            tree_logits = logits[metadata.logits_indices].float()
            assert metadata.tree_depths is not None
            for processor in non_argmax_processors:
                assert isinstance(processor, MinTokensLogitsProcessor)
                for req_index, (min_tokens, output_ids, stop_ids) in (
                    processor.min_toks.items()
                ):
                    if req_index >= len(metadata.num_draft_tokens) or not stop_ids:
                        continue
                    request_rows = metadata.num_draft_tokens[req_index] + 1
                    request_offset = sum(
                        count + 1
                        for count in metadata.num_draft_tokens[:req_index]
                    )
                    remaining = max(0, min_tokens - len(output_ids))
                    depths = metadata.tree_depths[
                        request_offset : request_offset + request_rows
                    ]
                    masked_rows = torch.nonzero(
                        depths < remaining, as_tuple=False
                    ).flatten() + request_offset
                    if masked_rows.numel():
                        stop_tensor = torch.tensor(
                            sorted(stop_ids),
                            dtype=torch.long,
                            device=tree_logits.device,
                        )
                        row_indices = masked_rows.repeat_interleave(
                            stop_tensor.numel()
                        )
                        token_indices = stop_tensor.repeat(masked_rows.numel())
                        tree_logits[row_indices, token_indices] = -float("inf")
            target_argmax = tree_logits.argmax(dim=-1).to(torch.int32).contiguous()
            output_token_ids, path_indices, winner_indices = ddtree_greedy_sample(
                metadata.draft_token_ids,
                metadata.num_draft_tokens,
                metadata.max_spec_len,
                metadata.cu_num_draft_tokens,
                metadata.cu_num_sampled_tokens,
                metadata.tree_parent_indices,
                target_argmax,
            )
            return SamplerOutput(
                sampled_token_ids=output_token_ids,
                logprobs_tensors=None,
                xpu_ddtree_path_indices=path_indices,
                xpu_ddtree_winner_indices=winner_indices,
            )

        draft_only = _xpu_spec_decode_draft_only_enabled()

        # When indexing with a tensor (bonus_logits_indices), PyTorch
        # creates a new tensor with separate storage from the original
        # logits tensor. This means any in-place operations on bonus_logits
        # won't affect the original logits tensor.
        assert logits is not None
        if draft_only:
            bonus_logits = None
            bonus_sampler_output = None
            bonus_token_ids = None
        else:
            bonus_logits = _select_spec_logits_rows(
                logits,
                bonus_logits_indices,
                metadata.num_draft_tokens,
                target_rows=False,
                draft_only=False,
            )
            _xpu_rejection_sync_debug_stage("after_bonus_logits_index")
            bonus_sampler_output = self.sampler(
                logits=bonus_logits,
                sampling_metadata=replace(
                    sampling_metadata,
                    max_num_logprobs=-1,
                ),
                predict_bonus_token=True,
                # Override the logprobs mode to return logits because they are
                # needed later to compute the accepted token logprobs.
                logprobs_mode_override="processed_logits"
                if self.is_processed_logprobs_mode
                else "raw_logits",
            )
            _xpu_rejection_sync_debug_stage("after_bonus_sampler")
            bonus_token_ids = bonus_sampler_output.sampled_token_ids
        xpu_suppressed_bonus_mask = None
        xpu_suppressed_replacement_mask = None

        # Just like `bonus_logits`, `target_logits` is a new tensor with
        # separate storage from the original `logits` tensor. Therefore,
        # it is safe to update `target_logits` in place.
        raw_target_logits = _select_spec_logits_rows(
            logits,
            target_logits_indices,
            metadata.num_draft_tokens,
            target_rows=True,
            draft_only=draft_only,
        )
        _xpu_rejection_sync_debug_stage("after_target_logits_index")
        # Use float32 for the target_logits.
        raw_target_logits = raw_target_logits.to(torch.float32)
        _xpu_rejection_sync_debug_stage("after_target_logits_float")
        target_logits = raw_target_logits
        if not self.is_processed_logprobs_mode:
            # Clone raw_target_logits before applying processors to preserve
            # the original raw logits for logprobs computation, since
            # apply_logits_processors modifies the tensor in-place.
            target_logits = target_logits.clone()
            _xpu_rejection_sync_debug_stage("after_target_logits_clone")
        target_logits = self.apply_logits_processors(
            target_logits, sampling_metadata, metadata
        )
        _xpu_rejection_sync_debug_stage("after_logits_processors")
        # [num_tokens, vocab_size]
        # NOTE(woosuk): `target_logits` can be updated in place inside the
        # `apply_sampling_constraints` function.
        target_logits = apply_sampling_constraints(
            target_logits,
            metadata.cu_num_draft_tokens,
            sampling_metadata,
        )
        _xpu_rejection_sync_debug_stage("after_sampling_constraints")

        if draft_only:
            if not sampling_metadata.all_greedy or self.synthetic_mode:
                # Quality-safe fallback for profiling or non-greedy requests:
                # accept no speculative draft tokens, so the scheduler rolls
                # the row back and computes the next token normally.
                output_token_ids = torch.full(
                    (len(metadata.num_draft_tokens),
                     metadata.max_spec_len + 1),
                    PLACEHOLDER_TOKEN_ID,
                    dtype=torch.int32,
                    device=target_logits.device,
                )
                return SamplerOutput(
                    sampled_token_ids=output_token_ids,
                    logprobs_tensors=None,
                    xpu_suppressed_bonus_mask=None,
                    xpu_suppressed_replacement_mask=None,
                )
            output_token_ids = draft_only_greedy_sample(
                metadata.draft_token_ids,
                metadata.num_draft_tokens,
                metadata.max_spec_len,
                metadata.cu_num_draft_tokens,
                target_logits,
            )
            _xpu_rejection_sync_debug_stage("after_draft_only_greedy_sample")
            self._trace_xpu_spec_verify_tokens(
                stage="dense_draft_only",
                metadata=metadata,
                output_token_ids=output_token_ids,
                target_logits=target_logits,
                bonus_token_ids=None,
                sampling_metadata=sampling_metadata,
                draft_only=draft_only,
            )
            # This experimental XPU path is used only for deterministic
            # throughput/parity work. Returning token IDs without logprobs keeps
            # the verifier transaction target-owned and avoids the known-bad
            # packed bonus/replacement row.
            return SamplerOutput(
                sampled_token_ids=output_token_ids,
                logprobs_tensors=None,
                xpu_suppressed_bonus_mask=None,
                xpu_suppressed_replacement_mask=None,
            )

        if _xpu_spec_margin_gate_enabled():
            (
                xpu_suppressed_bonus_mask,
                xpu_suppressed_replacement_mask,
            ) = self._xpu_spec_decode_margin_masks(
                metadata=metadata,
                bonus_logits=bonus_logits,
                target_logits=target_logits,
            )

        output_token_ids = rejection_sample(
            metadata.draft_token_ids,
            metadata.num_draft_tokens,
            metadata.max_spec_len,
            metadata.cu_num_draft_tokens,
            draft_probs,
            target_logits,
            bonus_token_ids,
            sampling_metadata,
            synthetic_mode=self.synthetic_mode,
            synthetic_conditional_rates=self.synthetic_conditional_rates,
        )
        _xpu_rejection_sync_debug_stage("after_rejection_sample")
        accept_min_margin = _xpu_spec_decode_accept_min_margin()
        if sampling_metadata.all_greedy and accept_min_margin > 0.0:
            output_token_ids, accept_margin_mask = (
                self._xpu_spec_decode_accept_margin_rewrite(
                    metadata=metadata,
                    target_logits=target_logits,
                    output_token_ids=output_token_ids,
                    min_margin=accept_min_margin,
                )
            )
            xpu_suppressed_replacement_mask = (
                accept_margin_mask
                if xpu_suppressed_replacement_mask is None
                else xpu_suppressed_replacement_mask | accept_margin_mask
            )
        self._trace_xpu_spec_verify_tokens(
            stage="dense",
            metadata=metadata,
            output_token_ids=output_token_ids,
            target_logits=target_logits,
            bonus_token_ids=bonus_token_ids,
            sampling_metadata=sampling_metadata,
            draft_only=draft_only,
        )
        self._trace_xpu_bonus_logits(
            metadata=metadata,
            bonus_logits=bonus_logits,
            bonus_token_ids=bonus_token_ids,
            output_token_ids=output_token_ids,
        )

        if _xpu_spec_suppress_replacement_enabled():
            replacement_mask = self._xpu_spec_decode_replacement_mask(
                metadata=metadata,
                output_token_ids=output_token_ids,
            )
            if replacement_mask is not None:
                xpu_suppressed_replacement_mask = (
                    replacement_mask
                    if xpu_suppressed_replacement_mask is None
                    else xpu_suppressed_replacement_mask | replacement_mask
                )

        logprobs_tensors = None
        if sampling_metadata.max_num_logprobs is not None:
            logprobs_tensors = self._get_logprobs_tensors(
                sampling_metadata.max_num_logprobs,
                metadata,
                logits,
                target_logits if self.is_processed_logprobs_mode else raw_target_logits,
                bonus_sampler_output.logprobs_tensors.logprobs,
                output_token_ids,
            )

        return SamplerOutput(
            sampled_token_ids=output_token_ids,
            logprobs_tensors=logprobs_tensors,
            xpu_suppressed_bonus_mask=xpu_suppressed_bonus_mask,
            xpu_suppressed_replacement_mask=xpu_suppressed_replacement_mask,
        )

    def forward_from_top_token_ids(
        self,
        metadata: SpecDecodeMetadata,
        # [num_tokens + batch_size]
        top_token_ids: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput:
        """Greedy spec verification from target top-token IDs.

        This is an exact replacement for the all-greedy/no-processors branch of
        ``forward`` when the caller has already computed target argmax IDs for
        all verifier and bonus rows. It avoids dense-logits sampler plumbing and
        gives XPU a clean integration point for a future LM-head top-1 kernel.
        """
        assert metadata.max_spec_len <= MAX_SPEC_LEN
        assert sampling_metadata.all_greedy
        assert top_token_ids.ndim == 1
        assert top_token_ids.is_contiguous()

        target_argmax = top_token_ids[metadata.target_logits_indices].to(
            torch.int32)
        target_argmax = target_argmax.contiguous()
        bonus_token_ids = top_token_ids[metadata.bonus_logits_indices].to(
            torch.int32)
        bonus_token_ids = bonus_token_ids.contiguous()

        output_token_ids = rejection_greedy_sample_from_argmax(
            metadata.draft_token_ids,
            metadata.num_draft_tokens,
            metadata.max_spec_len,
            metadata.cu_num_draft_tokens,
            target_argmax,
            bonus_token_ids,
        )
        _xpu_rejection_sync_debug_stage(
            "after_rejection_top_token_ids_greedy")
        self._trace_xpu_spec_verify_tokens(
            stage="top_token_ids",
            metadata=metadata,
            output_token_ids=output_token_ids,
            target_argmax=target_argmax,
            bonus_token_ids=bonus_token_ids,
            sampling_metadata=sampling_metadata,
            draft_only=False,
        )
        xpu_suppressed_replacement_mask = None
        if _xpu_spec_suppress_replacement_enabled():
            xpu_suppressed_replacement_mask = (
                self._xpu_spec_decode_replacement_mask(
                    metadata=metadata,
                    output_token_ids=output_token_ids,
                )
            )

        return SamplerOutput(
            sampled_token_ids=output_token_ids,
            logprobs_tensors=None,
            xpu_suppressed_bonus_mask=None,
            xpu_suppressed_replacement_mask=xpu_suppressed_replacement_mask,
        )

    def _trace_xpu_spec_verify_tokens(
        self,
        *,
        stage: str,
        metadata: SpecDecodeMetadata,
        output_token_ids: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        target_argmax: torch.Tensor | None = None,
        target_logits: torch.Tensor | None = None,
        bonus_token_ids: torch.Tensor | None = None,
        draft_only: bool = False,
    ) -> None:
        if not self.xpu_spec_verify_trace_file:
            return
        if (self.xpu_spec_verify_trace_max_lines > 0
                and self.xpu_spec_verify_trace_lines >=
                self.xpu_spec_verify_trace_max_lines):
            return
        try:
            if target_argmax is None:
                if target_logits is None:
                    return
                target_argmax = _xpu_deterministic_greedy_sample(
                    target_logits
                ).to(torch.int32)

            target_top_token_ids: list[list[int]] = []
            target_top_values: list[list[float]] = []
            target_top1_top2_margins: list[float | None] = []
            trace_topk = _xpu_spec_verify_trace_topk()
            if target_logits is not None and trace_topk > 1:
                topk = min(trace_topk, int(target_logits.shape[-1]))
                top = torch.topk(
                    target_logits.to(torch.float32), k=topk, dim=-1
                )
                target_top_token_ids = [
                    [int(token_id) for token_id in row]
                    for row in top.indices.detach().cpu().tolist()
                ]
                target_top_values = [
                    [float(value) for value in row]
                    for row in top.values.detach().cpu().tolist()
                ]
                target_top1_top2_margins = [
                    float(row[0] - row[1]) if len(row) >= 2 else None
                    for row in target_top_values
                ]

            drafts = metadata.draft_token_ids.detach().cpu().reshape(-1).tolist()
            targets = target_argmax.detach().cpu().reshape(-1).tolist()
            outputs = output_token_ids.detach().cpu().tolist()
            cu_drafts = metadata.cu_num_draft_tokens.detach().cpu().tolist()
            bonus_ids = (
                []
                if bonus_token_ids is None
                else bonus_token_ids.detach().cpu().reshape(-1).tolist()
            )
            target_indices = (
                metadata.target_logits_indices.detach().cpu().reshape(-1).tolist()
            )
            bonus_indices = (
                metadata.bonus_logits_indices.detach().cpu().reshape(-1).tolist()
            )

            records = []
            start = 0
            for row, num_draft_tokens in enumerate(metadata.num_draft_tokens):
                end = cu_drafts[row] if row < len(cu_drafts) else start
                row_drafts = [int(tok) for tok in drafts[start:end]]
                row_targets = [int(tok) for tok in targets[start:end]]
                row_output = outputs[row] if row < len(outputs) else []
                valid_output = [
                    int(tok) for tok in row_output
                    if int(tok) != int(PLACEHOLDER_TOKEN_ID)
                ]
                prefix_accepted = 0
                for draft_id, target_id in zip(row_drafts, row_targets):
                    if draft_id != target_id:
                        break
                    prefix_accepted += 1
                records.append({
                    "row": int(row),
                    "num_draft_tokens": int(num_draft_tokens),
                    "draft_token_ids": row_drafts,
                    "target_argmax_token_ids": row_targets,
                    "target_top_token_ids": target_top_token_ids[start:end],
                    "target_top_values": target_top_values[start:end],
                    "target_top1_top2_margins": (
                        target_top1_top2_margins[start:end]
                    ),
                    "output_token_ids": valid_output,
                    "prefix_accepted": int(prefix_accepted),
                    "full_accept": bool(
                        prefix_accepted == int(num_draft_tokens)),
                    "bonus_token_id": (
                        int(bonus_ids[row]) if row < len(bonus_ids) else None
                    ),
                    "target_logits_indices": [
                        int(idx) for idx in target_indices[start:end]
                    ],
                    "bonus_logits_index": (
                        int(bonus_indices[row])
                        if row < len(bonus_indices) else None
                    ),
                })
                start = end

            with open(self.xpu_spec_verify_trace_file, "a",
                      encoding="utf-8") as f:
                f.write(json.dumps({
                    "ts": time.time(),
                    "stage": stage,
                    "all_greedy": bool(sampling_metadata.all_greedy),
                    "draft_only": bool(draft_only),
                    "synthetic_mode": bool(self.synthetic_mode),
                    "records": records,
                }, separators=(",", ":")) + "\n")
            self.xpu_spec_verify_trace_lines += 1
        except Exception:
            logger.exception("Failed to write XPU spec verify trace")

    def _trace_xpu_bonus_logits(
        self,
        *,
        metadata: SpecDecodeMetadata,
        bonus_logits: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        output_token_ids: torch.Tensor,
    ) -> None:
        if not self.xpu_bonus_logit_trace_file:
            return
        if (self.xpu_bonus_logit_trace_max_lines > 0
                and self.xpu_bonus_logit_trace_lines >=
                self.xpu_bonus_logit_trace_max_lines):
            return
        try:
            max_rows = bonus_logits.shape[0]
            if max_rows == 0:
                return
            top_k = min(
                int(os.environ.get(
                    "VLLM_XPU_SPEC_DECODE_BONUS_LOGIT_TRACE_TOPK", "5")
                    or "5"),
                bonus_logits.shape[-1],
            )
            top = torch.topk(
                bonus_logits.to(torch.float32), k=max(1, top_k), dim=-1)
            top_ids = top.indices.detach().cpu().tolist()
            top_values = top.values.detach().cpu().tolist()
            bonus_ids = bonus_token_ids.detach().cpu().reshape(-1).tolist()
            outputs = output_token_ids.detach().cpu().tolist()
            drafts = metadata.draft_token_ids.detach().cpu().tolist()
            cu_drafts = metadata.cu_num_draft_tokens.detach().cpu().tolist()
            start = 0
            records = []
            for row, num_draft_tokens in enumerate(metadata.num_draft_tokens):
                end = cu_drafts[row] if row < len(cu_drafts) else start
                row_drafts = drafts[start:end]
                start = end
                row_output = outputs[row] if row < len(outputs) else []
                valid_output = [
                    int(tok) for tok in row_output
                    if int(tok) != int(PLACEHOLDER_TOKEN_ID)
                ]
                row_top_values = top_values[row] if row < len(top_values) else []
                margin = None
                if len(row_top_values) >= 2:
                    margin = float(row_top_values[0] - row_top_values[1])
                records.append({
                    "row": row,
                    "num_draft_tokens": int(num_draft_tokens),
                    "draft_token_ids": [int(tok) for tok in row_drafts],
                    "output_token_ids": valid_output,
                    "bonus_token_id": (
                        int(bonus_ids[row]) if row < len(bonus_ids) else None
                    ),
                    "bonus_top_token_ids": [
                        int(tok) for tok in (
                            top_ids[row] if row < len(top_ids) else [])
                    ],
                    "bonus_top_values": [
                        float(value) for value in row_top_values
                    ],
                    "bonus_top1_top2_margin": margin,
                })
            with open(self.xpu_bonus_logit_trace_file, "a",
                      encoding="utf-8") as f:
                f.write(json.dumps({
                    "ts": time.time(),
                    "records": records,
                }, separators=(",", ":")) + "\n")
            self.xpu_bonus_logit_trace_lines += 1
        except Exception:
            logger.exception("Failed to write XPU bonus logit trace")

    @staticmethod
    def _xpu_spec_decode_accept_margin_rewrite(
        *,
        metadata: SpecDecodeMetadata,
        target_logits: torch.Tensor,
        output_token_ids: torch.Tensor,
        min_margin: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn a low-margin accepted draft into a recoverable rejection.

        Keep the target argmax at the low-margin position as the nominal
        replacement token, truncate every later packed output, and mark the
        request for the existing suppressed-replacement recovery path.  The
        scheduler then discards the packed row and recomputes it with ordinary
        one-token target steps.  Rows that naturally reject before the first
        low-margin accepted draft are left unchanged.
        """
        top2 = torch.topk(target_logits.to(torch.float32), k=2, dim=-1)
        target_argmax = top2.indices[:, 0].to(metadata.draft_token_ids.dtype)
        target_margin = top2.values[:, 0] - top2.values[:, 1]
        draft_ids = metadata.draft_token_ids.reshape(-1)
        output_positions = torch.arange(
            output_token_ids.shape[1], device=output_token_ids.device
        )
        rewritten_rows: list[torch.Tensor] = []
        suppressed_rows: list[torch.Tensor] = []
        start = 0
        for row, num_draft_tokens in enumerate(metadata.num_draft_tokens):
            num = int(num_draft_tokens)
            end = start + num
            if num <= 0 or end > draft_ids.numel():
                rewritten_rows.append(output_token_ids[row])
                suppressed_rows.append(
                    torch.tensor(False, device=output_token_ids.device)
                )
                start = end
                continue

            matches = target_argmax[start:end] == draft_ids[start:end]
            matching_prefix = torch.cumprod(matches.to(torch.int32), dim=0).bool()
            low_margin_accept = matching_prefix & (
                target_margin[start:end] < min_margin
            )
            suppress = torch.any(low_margin_accept)
            first_low_margin = torch.argmax(low_margin_accept.to(torch.int32))
            cutoff = torch.where(
                suppress,
                first_low_margin,
                torch.tensor(
                    output_token_ids.shape[1] - 1,
                    device=output_token_ids.device,
                    dtype=first_low_margin.dtype,
                ),
            )
            rewritten_rows.append(
                torch.where(
                    output_positions <= cutoff,
                    output_token_ids[row],
                    PLACEHOLDER_TOKEN_ID,
                )
            )
            suppressed_rows.append(suppress)
            start = end

        return (
            torch.stack(rewritten_rows),
            torch.stack(suppressed_rows).to(dtype=torch.bool),
        )

    @staticmethod
    def _xpu_spec_decode_replacement_mask(
        *,
        metadata: SpecDecodeMetadata,
        output_token_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        """Mark rows whose final valid token is a rejection replacement.

        For a row with k drafts, the rejection sampler returns either k+1
        valid tokens for full acceptance (accepted drafts plus target bonus) or
        p+1 valid tokens for a rejection after p accepted drafts.  Therefore,
        a valid count less than or equal to k identifies a target-owned
        replacement token.  XPU packed k>1 replacement rows are currently not
        exact, so this opt-in guard lets the scheduler emit only accepted
        drafts and recompute the replacement normally.
        """
        if not metadata.num_draft_tokens:
            return None
        if output_token_ids.ndim != 2:
            return None

        masks: list[torch.Tensor] = []
        for row, num_draft_tokens in enumerate(metadata.num_draft_tokens):
            if num_draft_tokens <= 0 or row >= output_token_ids.shape[0]:
                masks.append(torch.tensor(False, device=output_token_ids.device))
                continue
            valid_count = (
                output_token_ids[row] != PLACEHOLDER_TOKEN_ID
            ).sum()
            masks.append((valid_count > 0) & (valid_count <= num_draft_tokens))
        if not masks:
            return None
        return torch.stack(masks).to(dtype=torch.bool)

    @staticmethod
    def _xpu_spec_decode_margin_masks(
        *,
        metadata: SpecDecodeMetadata,
        bonus_logits: torch.Tensor,
        target_logits: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return opt-in low-confidence spec rows to recompute normally.

        This is deliberately conservative.  Bonus rows can be gated for any
        speculative length because bonus logits are one row per request.
        Replacement-margin gating remains limited to k=1 because target logits
        are flattened by draft token and need row-specific mapping for k>1.
        The scheduler still receives the full sampler result for acceptance
        accounting; these masks only tell it which target-owned token should
        not become user-visible because the verifier row is too low-margin to
        trust under the current XPU packed replay path.
        """
        bonus_min_margin = _xpu_float_env(
            "VLLM_XPU_SPEC_DECODE_BONUS_MIN_MARGIN", 0.0)
        replacement_min_margin = _xpu_float_env(
            "VLLM_XPU_SPEC_DECODE_REPLACEMENT_MIN_MARGIN", 0.0)
        if bonus_min_margin <= 0.0 and replacement_min_margin <= 0.0:
            return None, None
        if not metadata.num_draft_tokens:
            return None, None

        suppressed_bonus_mask = None
        suppressed_replacement_mask = None
        if bonus_min_margin > 0.0 and bonus_logits.shape[0]:
            bonus_top2 = torch.topk(
                bonus_logits.to(torch.float32), k=2, dim=-1).values
            bonus_margin = bonus_top2[:, 0] - bonus_top2[:, 1]
            suppressed_bonus_mask = bonus_margin < bonus_min_margin

        if replacement_min_margin > 0.0 and target_logits.shape[0]:
            target_top2 = torch.topk(
                target_logits.to(torch.float32), k=2, dim=-1)
            target_argmax = target_top2.indices[:, 0].to(
                metadata.draft_token_ids.dtype)
            target_margin = target_top2.values[:, 0] - target_top2.values[:, 1]
            draft_ids = metadata.draft_token_ids.reshape(-1)
            masks: list[torch.Tensor] = []
            start = 0
            for num_draft_tokens in metadata.num_draft_tokens:
                num = int(num_draft_tokens)
                end = start + num
                if num <= 0 or end > draft_ids.numel():
                    masks.append(
                        torch.tensor(False, device=target_logits.device))
                    start = end
                    continue
                row_mismatch = target_argmax[start:end] != draft_ids[start:end]
                has_reject = torch.any(row_mismatch)
                # For k>1, the replacement token comes from the first rejected
                # target row. Gate only that row's confidence instead of
                # suppressing every partial reject.
                first_reject = torch.argmax(row_mismatch.to(torch.int32))
                reject_margin = target_margin[start + first_reject]
                masks.append(has_reject & (reject_margin < replacement_min_margin))
                start = end
            if masks:
                suppressed_replacement_mask = torch.stack(masks).to(
                    dtype=torch.bool)

        return suppressed_bonus_mask, suppressed_replacement_mask

    def _get_logprobs_tensors(
        self,
        max_num_logprobs: int,
        metadata: SpecDecodeMetadata,
        logits: torch.Tensor,
        target_logits: torch.Tensor,
        bonus_logits: torch.Tensor,
        sampled_token_ids: torch.Tensor,
    ) -> LogprobsTensors:
        cu_num_sampled_tokens = torch.zeros_like(metadata.cu_num_sampled_tokens)
        cu_num_sampled_tokens[1:] = metadata.cu_num_sampled_tokens[:-1]

        # Collect target and bonus logits.
        bonus_logits_indices = metadata.bonus_logits_indices
        target_logits_indices = metadata.target_logits_indices
        final_logits = torch.zeros_like(logits, dtype=torch.float32)
        final_logits[target_logits_indices] = target_logits.to(torch.float32)
        final_logits[bonus_logits_indices] = bonus_logits.to(torch.float32)

        # NOTE: To avoid cpu-gpu synchronization, we now simply compute indices for
        # all draft tokens, including the rejected ones. The rejected tokens will
        # be filtered out in the `parse_output`.
        logit_start_indices = cu_num_sampled_tokens
        offsets = torch.arange(
            sampled_token_ids.shape[-1],
            device=logit_start_indices.device,
            dtype=logit_start_indices.dtype,
        )
        accepted_logit_indices = (
            logit_start_indices.unsqueeze(1) + offsets.unsqueeze(0)
        ).flatten()
        accepted_logit_indices.clamp_(max=final_logits.shape[0] - 1)
        accepted_tokens = sampled_token_ids.clone().flatten()
        # we replace rejected token ids with 0 to avoid gather_logprobs error
        accepted_tokens[accepted_tokens == PLACEHOLDER_TOKEN_ID] = 0

        # Compute logprobs for accepted tokens.
        accepted_logits = final_logits[accepted_logit_indices]
        accepted_logprobs = (
            accepted_logits
            if self.is_logits_logprobs_mode
            else self.sampler.compute_logprobs(accepted_logits)
        )
        return self.sampler.gather_logprobs(
            accepted_logprobs,
            max_num_logprobs,
            accepted_tokens.to(torch.int64),
        )

    @staticmethod
    def parse_output(
        output_token_ids: torch.Tensor,
        vocab_size: int,
        discard_req_indices: Sequence[int] = (),
        logprobs_tensors: LogprobsTensors | None = None,
    ) -> tuple[list[list[int]], LogprobsLists | None]:
        """Parse the output of the rejection sampler.
        Args:
            output_token_ids: The sampled token IDs in shape
                [batch_size, max_spec_len + 1]. The rejected tokens are
                replaced with `PLACEHOLDER_TOKEN_ID` by the rejection sampler
                and will be filtered out in this function.
            vocab_size: The size of the vocabulary.
            discard_req_indices: Optional row indices to discard tokens in.
            logprobs_tensors: Optional logprobs tensors to filter.
        Returns:
            A list of lists of token IDs.
        """
        output_token_ids_np = output_token_ids.cpu().numpy()
        # Create mask for valid tokens.
        valid_mask = (output_token_ids_np != PLACEHOLDER_TOKEN_ID) & (
            output_token_ids_np < vocab_size
        )
        output_logprobs = None
        if logprobs_tensors is not None:
            cu_num_tokens = [0] + valid_mask.sum(axis=1).cumsum().tolist()
            filtered_tensors = logprobs_tensors.filter(valid_mask.flatten())
            output_logprobs = filtered_tensors.tolists(cu_num_tokens)

        if len(discard_req_indices) > 0:
            valid_mask[discard_req_indices] = False
        outputs = [
            row[valid_mask[i]].tolist() for i, row in enumerate(output_token_ids_np)
        ]
        return outputs, output_logprobs

    def apply_logits_processors(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        metadata: SpecDecodeMetadata,
    ) -> torch.Tensor:
        has_penalties = not sampling_metadata.no_penalties
        any_penalties_or_bad_words = (
            sampling_metadata.bad_words_token_ids or has_penalties
        )
        holder = sampling_metadata.thinking_budget_state_holder
        needs_thinking = holder is not None and holder.has_tracked_requests()

        output_token_ids = sampling_metadata.output_token_ids
        if any_penalties_or_bad_words or needs_thinking:
            output_token_ids = self._combine_outputs_with_spec_tokens(
                output_token_ids,
                sampling_metadata.spec_token_ids,
            )

        # Calculate indices of target logits.
        repeat_indices: torch.Tensor | None = None
        need_repeat_indices = (
            sampling_metadata.allowed_token_ids_mask is not None
            or has_penalties
            or needs_thinking
        )
        if need_repeat_indices:
            num_requests = len(metadata.num_draft_tokens)
            num_draft_tokens = torch.tensor(metadata.num_draft_tokens, device="cpu")
            original_indices = torch.arange(num_requests, device="cpu")
            repeat_indices_cpu = original_indices.repeat_interleave(num_draft_tokens)
            repeat_indices = repeat_indices_cpu.to(
                device=logits.device, non_blocking=True
            )
            logits = self.apply_penalties(
                logits, sampling_metadata, metadata, repeat_indices, output_token_ids
            )

            # Apply allowed token ids.
            if sampling_metadata.allowed_token_ids_mask is not None:
                token_mask = sampling_metadata.allowed_token_ids_mask[repeat_indices]
                logits.masked_fill_(token_mask, float("-inf"))

        # Apply bad words exclusion.
        if bad_words_token_ids := sampling_metadata.bad_words_token_ids:
            apply_bad_words_with_drafts(
                logits, bad_words_token_ids, output_token_ids, metadata.num_draft_tokens
            )

        for processor in sampling_metadata.logitsprocs.non_argmax_invariant:
            if isinstance(processor, MinTokensLogitsProcessor):
                logits = processor.apply_with_spec_decode(
                    logits, metadata.num_draft_tokens
                )
        if holder is not None and holder.has_tracked_requests():
            logits = holder.apply_to_logits(
                logits,
                predict_bonus_token=False,
                spec_token_ids=sampling_metadata.spec_token_ids,
            )
        return logits

    @staticmethod
    def apply_penalties(
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        metadata: SpecDecodeMetadata,
        repeat_indices: torch.Tensor,
        output_token_ids: list[list[int]],
    ) -> torch.Tensor:
        if sampling_metadata.no_penalties:
            return logits

        assert sampling_metadata.prompt_token_ids is not None

        prompt_token_ids = sampling_metadata.prompt_token_ids[repeat_indices]
        presence_penalties = sampling_metadata.presence_penalties[repeat_indices]
        frequency_penalties = sampling_metadata.frequency_penalties[repeat_indices]
        repetition_penalties = sampling_metadata.repetition_penalties[repeat_indices]

        logits = apply_all_penalties(
            logits,
            prompt_token_ids,
            presence_penalties,
            frequency_penalties,
            repetition_penalties,
            output_token_ids,
        )
        return logits

    @staticmethod
    def _combine_outputs_with_spec_tokens(
        output_token_ids: list[list[int]],
        spec_token_ids: list[list[int]] | None = None,
    ) -> list[list[int]]:
        if spec_token_ids is None:
            return output_token_ids

        result = []
        for out, spec in zip(output_token_ids, spec_token_ids):
            if len(spec) == 0:
                continue
            result.append(out)
            for i in range(len(spec) - 1):
                result.append([*result[-1], spec[i]])
        return result


def rejection_sample(
    # [num_tokens]
    draft_token_ids: torch.Tensor,
    # [batch_size]
    num_draft_tokens: list[int],
    max_spec_len: int,
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # [num_tokens, vocab_size]
    draft_probs: torch.Tensor | None,
    # [num_tokens, vocab_size]
    target_logits: torch.Tensor,
    # [batch_size, 1]
    bonus_token_ids: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    synthetic_mode: bool = False,
    synthetic_conditional_rates: torch.Tensor | None = None,
) -> torch.Tensor:
    assert draft_token_ids.ndim == 1
    assert draft_probs is None or draft_probs.ndim == 2
    assert cu_num_draft_tokens.ndim == 1
    assert target_logits.ndim == 2

    batch_size = len(num_draft_tokens)
    num_tokens = draft_token_ids.shape[0]
    vocab_size = target_logits.shape[-1]
    device = target_logits.device
    assert draft_token_ids.is_contiguous()
    assert draft_probs is None or draft_probs.is_contiguous()
    assert bonus_token_ids.is_contiguous()
    assert target_logits.shape == (num_tokens, vocab_size)

    # Create output buffer.
    output_token_ids = torch.full(
        (batch_size, max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,  # Consistent with SamplerOutput.sampled_token_ids.
        device=device,
    )
    _xpu_rejection_sync_debug_stage("after_rejection_output_alloc")

    if sampling_metadata.all_greedy:
        is_greedy = None
    else:
        is_greedy = sampling_metadata.temperature == GREEDY_TEMPERATURE

    # Generate uniform probabilities before either kernel because synthetic
    # mode needs them in the greedy kernel too.  Skip only when all requests
    # are greedy *and* synthetic mode is off (the standard fast-path).
    # [num_tokens]
    uniform_probs: torch.Tensor | None = None
    if synthetic_mode or not sampling_metadata.all_greedy:
        uniform_probs = generate_uniform_probs(
            num_tokens,
            num_draft_tokens,
            sampling_metadata.generators,
            device,
        )

    if not sampling_metadata.all_random:
        # Rejection sampling for greedy sampling requests.
        target_argmax = _xpu_deterministic_greedy_sample(target_logits)
        _xpu_rejection_sync_debug_stage("after_rejection_target_argmax")
        rejection_greedy_sample_kernel[(batch_size,)](
            output_token_ids,
            cu_num_draft_tokens,
            draft_token_ids,
            target_argmax,
            bonus_token_ids,
            is_greedy,
            max_spec_len,
            uniform_probs,
            synthetic_conditional_rates,
            SYNTHETIC_MODE=synthetic_mode,
        )
        _xpu_rejection_sync_debug_stage("after_rejection_greedy_kernel")
        if sampling_metadata.all_greedy:
            return output_token_ids

    # Compute probability distribution from target logits.
    target_probs = target_logits.softmax(dim=-1, dtype=torch.float32)
    _xpu_rejection_sync_debug_stage("after_rejection_target_softmax")
    assert target_probs.is_contiguous()

    # Sample recovered tokens for each position.
    # [num_tokens]
    recovered_token_ids = sample_recovered_tokens(
        max_spec_len,
        num_draft_tokens,
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        sampling_metadata,
        device,
    )

    # Rejection sampling for random sampling requests.
    assert uniform_probs is not None
    rejection_random_sample_kernel[(batch_size,)](
        output_token_ids,
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        bonus_token_ids,
        recovered_token_ids,
        uniform_probs,
        is_greedy,
        max_spec_len,
        vocab_size,
        synthetic_conditional_rates,
        NO_DRAFT_PROBS=draft_probs is None,
        SYNTHETIC_MODE=synthetic_mode,
    )
    return output_token_ids


def rejection_greedy_sample_from_argmax(
    # [num_tokens]
    draft_token_ids: torch.Tensor,
    # [batch_size]
    num_draft_tokens: list[int],
    max_spec_len: int,
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # [num_tokens]
    target_argmax: torch.Tensor,
    # [batch_size]
    bonus_token_ids: torch.Tensor,
) -> torch.Tensor:
    assert draft_token_ids.ndim == 1
    assert cu_num_draft_tokens.ndim == 1
    assert target_argmax.ndim == 1
    assert bonus_token_ids.ndim == 1

    batch_size = len(num_draft_tokens)
    device = target_argmax.device
    assert draft_token_ids.is_contiguous()
    assert target_argmax.is_contiguous()
    assert bonus_token_ids.is_contiguous()
    assert target_argmax.shape == draft_token_ids.shape

    output_token_ids = torch.full(
        (batch_size, max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )
    _xpu_rejection_sync_debug_stage("after_rejection_topids_output_alloc")

    rejection_greedy_sample_kernel[(batch_size,)](
        output_token_ids,
        cu_num_draft_tokens,
        draft_token_ids,
        target_argmax,
        bonus_token_ids,
        None,
        max_spec_len,
        None,
        None,
        SYNTHETIC_MODE=False,
    )
    _xpu_rejection_sync_debug_stage("after_rejection_topids_greedy_kernel")
    return output_token_ids


def ddtree_greedy_sample(
    draft_token_ids: torch.Tensor,
    num_draft_tokens: list[int],
    max_spec_len: int,
    cu_num_draft_tokens: torch.Tensor,
    cu_num_sampled_tokens: torch.Tensor,
    tree_parent_indices: torch.Tensor,
    target_argmax: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Follow target argmax tokens through a root-plus-node DDTree."""

    batch_size = len(num_draft_tokens)
    output_token_ids = torch.full(
        (batch_size, max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=target_argmax.device,
    )
    path_indices = torch.full(
        (batch_size, max_spec_len),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=target_argmax.device,
    )
    winner_indices = torch.zeros(
        (batch_size,), dtype=torch.int32, device=target_argmax.device
    )
    ddtree_greedy_sample_kernel[(batch_size,)](
        output_token_ids,
        path_indices,
        winner_indices,
        cu_num_draft_tokens,
        cu_num_sampled_tokens,
        draft_token_ids,
        tree_parent_indices,
        target_argmax,
        max_spec_len,
        MAX_SPEC_LEN=max_spec_len,
    )
    return output_token_ids, path_indices, winner_indices


def draft_only_greedy_sample(
    # [num_tokens]
    draft_token_ids: torch.Tensor,
    # [batch_size]
    num_draft_tokens: list[int],
    max_spec_len: int,
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # [num_tokens, vocab_size]
    target_logits: torch.Tensor,
) -> torch.Tensor:
    """Verify draft tokens and emit only the accepted draft prefix.

    This XPU diagnostic path deliberately never emits a target-owned bonus or
    rejection replacement from the packed verifier row.  On rejection, the
    scheduler rolls back the unaccepted draft positions and schedules a normal
    target decode step for the replacement token.
    """
    assert draft_token_ids.ndim == 1
    assert cu_num_draft_tokens.ndim == 1
    assert target_logits.ndim == 2

    batch_size = len(num_draft_tokens)
    num_tokens = draft_token_ids.shape[0]
    device = target_logits.device
    assert target_logits.shape[0] == num_tokens

    output_token_ids = torch.full(
        (batch_size, max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )
    _xpu_rejection_sync_debug_stage("after_draft_only_output_alloc")
    if num_tokens == 0:
        return output_token_ids

    accept_min_margin = _xpu_spec_decode_draft_only_accept_min_margin()
    use_accept_min_margin = accept_min_margin > 0.0
    if use_accept_min_margin:
        top_values, top_indices = target_logits.topk(k=2, dim=-1)
        target_argmax = top_indices[:, 0]
        target_margin = top_values[:, 0] - top_values[:, 1]
    else:
        target_argmax = _xpu_deterministic_greedy_sample(target_logits)
        # A valid device pointer keeps the Triton call signature uniform.  The
        # constexpr guard removes every margin load in the default path.
        target_margin = target_logits
    _xpu_rejection_sync_debug_stage("after_draft_only_target_argmax")
    draft_only_greedy_sample_kernel[(batch_size,)](
        output_token_ids,
        cu_num_draft_tokens,
        draft_token_ids,
        target_argmax,
        target_margin,
        accept_min_margin,
        max_spec_len,
        USE_ACCEPT_MIN_MARGIN=use_accept_min_margin,
    )
    _xpu_rejection_sync_debug_stage("after_draft_only_kernel")
    return output_token_ids


def apply_sampling_constraints(
    logits: torch.Tensor,  # [num_tokens, vocab_size]
    cu_num_draft_tokens: torch.Tensor,  # [batch_size]
    sampling_metadata: SamplingMetadata,
) -> torch.Tensor:
    """Process logits based on sampling metadata.

    This function applies temperature scaling to the logits,
    as well as top-k and top-p. For greedy decoding, it returns
    the original logits.

    Args:
        logits: Input logits tensor to be processed.
        cu_num_draft_tokens: Cumulative number of draft tokens.
        sampling_metadata: Metadata containing sampling parameters such as
            temperature and whether greedy sampling is used.

    Returns:
        torch.Tensor: Processed logits if non-greedy sampling is used,
        otherwise returns the original logits.
    """
    assert logits.ndim == 2
    assert cu_num_draft_tokens.ndim == 1
    if sampling_metadata.all_greedy:
        return logits

    num_tokens = logits.shape[0]
    temperature = expand_batch_to_tokens(
        sampling_metadata.temperature,
        cu_num_draft_tokens,
        num_tokens,
        replace_from=GREEDY_TEMPERATURE,
        replace_to=1,
    )
    # NOTE(woosuk): Update `logits` in place to avoid allocating a new tensor.
    logits.div_(temperature.unsqueeze(-1))

    # Get expanded top_k and top_p tensors.
    top_k = None
    if sampling_metadata.top_k is not None:
        top_k = expand_batch_to_tokens(
            sampling_metadata.top_k,
            cu_num_draft_tokens,
            num_tokens,
        )
    top_p = None
    if sampling_metadata.top_p is not None:
        top_p = expand_batch_to_tokens(
            sampling_metadata.top_p,
            cu_num_draft_tokens,
            num_tokens,
        )

    # NOTE(woosuk): `apply_top_k_top_p` uses sorting to calculate the mask,
    # which is slow for large vocab sizes. This may cause performance issues.
    return apply_top_k_top_p(logits, top_k, top_p)


def expand_batch_to_tokens(
    x: torch.Tensor,  # [batch_size]
    cu_num_tokens: torch.Tensor,  # [batch_size]
    num_tokens: int,
    replace_from: int = 0,
    replace_to: int = 0,
) -> torch.Tensor:
    """Expand [batch_size] tensor to [num_tokens] tensor based on the number of
    tokens per batch in cu_num_tokens.

    For example, if x = [a, b, c] and cu_num_tokens = [2, 5, 6], then
    num_tokens = 6, and expanded_x = [a, a, b, b, b, c].

    Args:
        x: [batch_size] tensor to expand.
        cu_num_tokens: [batch_size] tensor containing the cumulative number of
            tokens per batch. Each element represents the total number of
            tokens up to and including that batch.
        num_tokens: Total number of tokens.
        replace_from: int = 0
            Value to be replaced if it is found in x.
        replace_to: int = 0
            Value to replace with when replace_from is found.
    Returns:
        expanded_x: [num_tokens] tensor.
    """
    batch_size = x.shape[0]
    assert cu_num_tokens.shape[0] == batch_size
    expanded_x = x.new_empty(num_tokens)
    expand_kernel[(batch_size,)](
        expanded_x,
        x,
        cu_num_tokens,
        replace_from,
        replace_to,
        MAX_NUM_TOKENS=MAX_SPEC_LEN,  # To avoid recompilation.
    )
    return expanded_x


def generate_uniform_probs(
    num_tokens: int,
    num_draft_tokens: list[int],
    generators: dict[int, torch.Generator],
    device: torch.device,
) -> torch.Tensor:
    """
    Generates a batch of uniform random samples, with optional seeding
    if available.

    This method creates a tensor of shape `(num_tokens, )` filled
    with uniform random values in the range [0, 1). If `generators` is provided,
    the requests with their own seeds will use the provided `torch.Generator`
    for reproducibility. The samples for the other requests will be generated
    without a seed.

    Args:
        num_tokens: int
            Total number of tokens.
        num_draft_tokens: List[List[int]]
            Number of draft tokens per request.
        generators: Optional[Dict[int, torch.Generator]]
            A dictionary mapping indices in the batch to
            `torch.Generator` objects.
        device: torch.device
            The device on which to allocate the tensor.
    Returns:
        uniform_rand: torch.Tensor
            A tensor of shape `(num_tokens, )` containing uniform
            random values in the range [0, 1).
    """
    # NOTE(woosuk): We deliberately use float64 instead of float32 here
    # because when using float32, there's a non-negligible chance that
    # uniform_prob is sampled to be exact 0.0 as reported in
    # https://github.com/pytorch/pytorch/issues/16706. Using float64
    # mitigates the issue.
    uniform_probs = torch.rand(
        (num_tokens,),
        dtype=torch.float64,
        device=device,
    )
    start_idx = 0
    for req_idx, n in enumerate(num_draft_tokens):
        # Do not generate random numbers for requests with no draft tokens.
        # This can be important for reproducibility.
        if n == 0:
            continue
        end_idx = start_idx + n
        generator = generators.get(req_idx)
        if generator is not None:
            uniform_probs[start_idx:end_idx].uniform_(generator=generator)
        start_idx = end_idx
    return uniform_probs


def sample_recovered_tokens(
    max_spec_len: int,
    num_draft_tokens: list[int],
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # [num_tokens]
    draft_token_ids: torch.Tensor,
    # [num_tokens, vocab_size]
    draft_probs: torch.Tensor | None,
    # [num_tokens, vocab_size]
    target_probs: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    device: torch.device,
) -> torch.Tensor:
    # NOTE(woosuk): Create only one distribution for each request.
    batch_size = len(num_draft_tokens)
    vocab_size = target_probs.shape[-1]
    q = torch.empty(
        (batch_size, vocab_size),
        dtype=torch.float32,
        device=device,
    )
    q.exponential_()
    for i, generator in sampling_metadata.generators.items():
        # Do not generate random numbers for requests with no draft tokens.
        # This can be important for reproducibility.
        if num_draft_tokens[i] > 0:
            q[i].exponential_(generator=generator)

    inv_q = q.reciprocal()

    recovered_token_ids = torch.empty_like(draft_token_ids)
    BLOCK_SIZE = 8192
    sample_recovered_tokens_kernel[(batch_size, max_spec_len)](
        recovered_token_ids,
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        inv_q,
        vocab_size,
        BLOCK_SIZE,
        NO_DRAFT_PROBS=draft_probs is None,
    )
    return recovered_token_ids


# NOTE(woosuk): Avoid specialization to prevent unnecessary recompilation.
@triton.jit(do_not_specialize=["max_spec_len"])
def ddtree_greedy_sample_kernel(
    output_token_ids_ptr,
    path_indices_ptr,
    winner_indices_ptr,
    cu_num_draft_tokens_ptr,
    cu_num_sampled_tokens_ptr,
    draft_token_ids_ptr,
    tree_parent_indices_ptr,
    target_argmax_ptr,
    max_spec_len,
    MAX_SPEC_LEN: tl.constexpr,
):
    req_idx = tl.program_id(0)
    draft_start = (
        0
        if req_idx == 0
        else tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    )
    draft_end = tl.load(cu_num_draft_tokens_ptr + req_idx)
    tree_start = (
        0
        if req_idx == 0
        else tl.load(cu_num_sampled_tokens_ptr + req_idx - 1)
    )
    num_drafts = draft_end - draft_start

    current = 0
    active = True
    for output_pos in tl.static_range(0, MAX_SPEC_LEN + 1):
        step_active = active & (output_pos <= num_drafts)
        target_id = tl.load(
            target_argmax_ptr + tree_start + current,
            mask=step_active,
            other=-1,
        ).to(tl.int32)
        tl.store(
            output_token_ids_ptr
            + req_idx * (max_spec_len + 1)
            + output_pos,
            target_id,
            mask=step_active,
        )

        matching_child = -1
        for child in tl.static_range(1, MAX_SPEC_LEN + 1):
            valid_child = child <= num_drafts
            parent = tl.load(
                tree_parent_indices_ptr + tree_start + child,
                mask=valid_child,
                other=-2,
            )
            child_token = tl.load(
                draft_token_ids_ptr + draft_start + child - 1,
                mask=valid_child,
                other=-1,
            )
            is_match = (
                step_active
                & valid_child
                & (parent == current)
                & (child_token == target_id)
                & (matching_child < 0)
            )
            matching_child = tl.where(is_match, child, matching_child)

        accepted = step_active & (matching_child >= 0)
        tl.store(
            path_indices_ptr + req_idx * max_spec_len + output_pos,
            matching_child,
            mask=accepted & (output_pos < max_spec_len),
        )
        tl.store(winner_indices_ptr + req_idx, current, mask=step_active & ~accepted)
        current = tl.where(accepted, matching_child, current)
        active = active & accepted


# NOTE(woosuk): Avoid specialization to prevent unnecessary recompilation.
@triton.jit(do_not_specialize=["max_spec_len"])
def rejection_greedy_sample_kernel(
    output_token_ids_ptr,  # [batch_size, max_spec_len + 1]
    cu_num_draft_tokens_ptr,  # [batch_size]
    draft_token_ids_ptr,  # [num_tokens]
    target_argmax_ptr,  # [num_tokens]
    bonus_token_ids_ptr,  # [batch_size]
    is_greedy_ptr,  # [batch_size] or None
    max_spec_len,
    uniform_probs_ptr,  # [num_tokens] or None (synthetic mode only)
    synthetic_conditional_rates_ptr,  # [num_speculative_tokens] or None
    SYNTHETIC_MODE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    # FIXME(woosuk): Because is_greedy_ptr is not None at profiling run,
    # re-compilation may happen during runtime when is_greedy_ptr is None.
    is_greedy = True if is_greedy_ptr is None else tl.load(is_greedy_ptr + req_idx)
    if not is_greedy:
        # Early exit for non-greedy sampling requests.
        return

    start_idx = 0 if req_idx == 0 else tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    rejected = False
    for pos in range(num_draft_tokens):
        if not rejected:
            draft_token_id = tl.load(draft_token_ids_ptr + start_idx + pos)
            target_argmax_id = tl.load(target_argmax_ptr + start_idx + pos).to(tl.int32)
            if SYNTHETIC_MODE:
                uniform_prob = tl.load(uniform_probs_ptr + start_idx + pos)
                rate = tl.load(synthetic_conditional_rates_ptr + pos)
                accepted = uniform_prob < rate
                token_id = draft_token_id if accepted else target_argmax_id
                rejected = not accepted
            else:
                token_id = target_argmax_id
                rejected = draft_token_id != target_argmax_id
            tl.store(
                output_token_ids_ptr + req_idx * (max_spec_len + 1) + pos,
                token_id,
            )

    if not rejected:
        # If all tokens are accepted, append the bonus token.
        bonus_token_id = tl.load(bonus_token_ids_ptr + req_idx)
        tl.store(
            output_token_ids_ptr + req_idx * (max_spec_len + 1) + num_draft_tokens,
            bonus_token_id,
        )


@triton.jit(do_not_specialize=["max_spec_len"])
def draft_only_greedy_sample_kernel(
    output_token_ids_ptr,  # [batch_size, max_spec_len + 1]
    cu_num_draft_tokens_ptr,  # [batch_size]
    draft_token_ids_ptr,  # [num_tokens]
    target_argmax_ptr,  # [num_tokens]
    target_margin_ptr,  # [num_tokens] when USE_ACCEPT_MIN_MARGIN
    accept_min_margin,
    max_spec_len,
    USE_ACCEPT_MIN_MARGIN: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start_idx = 0 if req_idx == 0 else tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    rejected = False
    for pos in range(num_draft_tokens):
        if not rejected:
            draft_token_id = tl.load(draft_token_ids_ptr + start_idx + pos)
            target_argmax_id = tl.load(target_argmax_ptr + start_idx + pos).to(tl.int32)
            accepted = draft_token_id == target_argmax_id
            if USE_ACCEPT_MIN_MARGIN:
                margin = tl.load(target_margin_ptr + start_idx + pos)
                accepted = accepted & (margin >= accept_min_margin)
            if accepted:
                tl.store(
                    output_token_ids_ptr + req_idx * (max_spec_len + 1) + pos,
                    draft_token_id,
                )
            rejected = not accepted


# NOTE(woosuk): Avoid specialization to prevent unnecessary recompilation.
@triton.jit(do_not_specialize=["max_spec_len"])
def rejection_random_sample_kernel(
    output_token_ids_ptr,  # [batch_size, max_spec_len + 1]
    cu_num_draft_tokens_ptr,  # [batch_size]
    draft_token_ids_ptr,  # [num_tokens]
    draft_probs_ptr,  # [num_tokens, vocab_size] or None
    target_probs_ptr,  # [num_tokens, vocab_size]
    bonus_token_ids_ptr,  # [batch_size]
    recovered_token_ids_ptr,  # [num_tokens]
    uniform_probs_ptr,  # [num_tokens]
    is_greedy_ptr,  # [batch_size]
    max_spec_len,
    vocab_size,
    synthetic_conditional_rates_ptr,  # [num_speculative_tokens] or None
    NO_DRAFT_PROBS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    is_greedy = tl.load(is_greedy_ptr + req_idx)
    if is_greedy:
        # Early exit for greedy sampling requests.
        return

    start_idx = 0 if req_idx == 0 else tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    rejected = False
    for pos in range(num_draft_tokens):
        if not rejected:
            draft_token_id = tl.load(draft_token_ids_ptr + start_idx + pos)
            uniform_prob = tl.load(uniform_probs_ptr + start_idx + pos)
            if SYNTHETIC_MODE:
                rate = tl.load(synthetic_conditional_rates_ptr + pos)
                accepted = uniform_prob < rate
            else:
                if NO_DRAFT_PROBS:
                    draft_prob = 1
                else:
                    draft_prob = tl.load(
                        draft_probs_ptr
                        + (start_idx + pos) * vocab_size
                        + draft_token_id
                    )
                target_prob = tl.load(
                    target_probs_ptr + (start_idx + pos) * vocab_size + draft_token_id
                )
                # NOTE(woosuk): While the draft probability should never be 0,
                # we check it to avoid NaNs. If it happens to be 0, we reject.
                accepted = draft_prob > 0 and target_prob / draft_prob >= uniform_prob
            if accepted:
                token_id = draft_token_id
            else:
                rejected = True
                token_id = tl.load(recovered_token_ids_ptr + start_idx + pos)
            tl.store(
                output_token_ids_ptr + req_idx * (max_spec_len + 1) + pos, token_id
            )

    if not rejected:
        # If all tokens are accepted, append the bonus token.
        bonus_token_id = tl.load(bonus_token_ids_ptr + req_idx)
        tl.store(
            output_token_ids_ptr + req_idx * (max_spec_len + 1) + num_draft_tokens,
            bonus_token_id,
        )


# NOTE(woosuk): Avoid specialization to prevent unnecessary recompilation.
@triton.jit(do_not_specialize=["replace_from", "replace_to"])
def expand_kernel(
    output_ptr,  # [num_tokens]
    input_ptr,  # [batch_size]
    cu_num_tokens_ptr,  # [batch_size]
    replace_from,
    replace_to,
    MAX_NUM_TOKENS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    if req_idx == 0:  # noqa: SIM108
        start_idx = 0
    else:
        start_idx = tl.load(cu_num_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_tokens_ptr + req_idx)
    num_tokens = end_idx - start_idx

    src_val = tl.load(input_ptr + req_idx)
    src_val = tl.where(src_val == replace_from, replace_to, src_val)
    offset = tl.arange(0, MAX_NUM_TOKENS)
    tl.store(output_ptr + start_idx + offset, src_val, mask=offset < num_tokens)


@triton.jit
def sample_recovered_tokens_kernel(
    output_token_ids_ptr,  # [num_tokens]
    cu_num_draft_tokens_ptr,  # [batch_size]
    draft_token_ids_ptr,  # [num_tokens]
    draft_probs_ptr,  # [num_tokens, vocab_size] or None
    target_probs_ptr,  # [num_tokens, vocab_size]
    inv_q_ptr,  # [batch_size, vocab_size]
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    NO_DRAFT_PROBS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start_idx = 0 if req_idx == 0 else tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    # Early exit for out-of-range positions.
    pos = tl.program_id(1)
    if pos >= num_draft_tokens:
        return

    token_idx = start_idx + pos

    if NO_DRAFT_PROBS:
        draft_token_id = tl.load(draft_token_ids_ptr + token_idx)

    max_val = float("-inf")
    recovered_id = 0
    for v in range(0, vocab_size, BLOCK_SIZE):
        vocab_offset = v + tl.arange(0, BLOCK_SIZE)
        vocab_mask = vocab_offset < vocab_size

        if NO_DRAFT_PROBS:
            prob = tl.load(
                target_probs_ptr + token_idx * vocab_size + vocab_offset,
                mask=(vocab_mask & (vocab_offset != draft_token_id)),
                other=0.0,
            )
        else:
            draft_prob = tl.load(
                draft_probs_ptr + token_idx * vocab_size + vocab_offset,
                mask=vocab_mask,
                other=0.0,
            )
            target_prob = tl.load(
                target_probs_ptr + token_idx * vocab_size + vocab_offset,
                mask=vocab_mask,
                other=0.0,
            )
            prob = tl.maximum(target_prob - draft_prob, 0.0)
            # NOTE(woosuk): We don't need `prob = prob / tl.sum(prob)` here because
            # `tl.argmax` will select the maximum value.

        inv_q = tl.load(
            inv_q_ptr + req_idx * vocab_size + vocab_offset,
            mask=vocab_mask,
            other=0.0,
        )

        # Local tile reduction
        score = prob * inv_q
        local_max, local_id = tl.max(score, axis=0, return_indices=True)

        if local_max > max_val:
            max_val = local_max
            recovered_id = v + local_id

    tl.store(output_token_ids_ptr + token_idx, recovered_id)
