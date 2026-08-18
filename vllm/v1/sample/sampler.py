# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A layer that samples the next tokens from the model's outputs."""

import json
import os
import time

import torch
import torch.nn as nn

from vllm.config.model import LogprobsMode
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.outputs import LogprobsTensors, SamplerOutput
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.ops.bad_words import apply_bad_words
from vllm.v1.sample.ops.logprobs import batched_count_greater_than
from vllm.v1.sample.ops.penalties import apply_all_penalties
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler

_SAMPLING_EPS = 1e-5
_XPU_SAMPLER_DEVICE_TIMING = (
    os.environ.get("VLLM_XPU_SAMPLER_DEVICE_TIMING", "0") == "1"
)
_XPU_GREEDY_BF16_TOPK_FASTPATH = (
    os.environ.get("VLLM_XPU_GREEDY_SAMPLE_BF16_TOPK_FASTPATH", "0") == "1"
)
_XPU_GREEDY_TOPK_PER_ROW_CACHE: dict[tuple[str, int, int], tuple[
    torch.Tensor, torch.Tensor
]] = {}
_XPU_LOGIT_MARGIN_TRACE_LINES = 0


def _xpu_deterministic_greedy_margin() -> float:
    try:
        return max(
            0.0,
            float(os.environ.get("VLLM_XPU_DETERMINISTIC_GREEDY_MARGIN", "0")),
        )
    except ValueError:
        return 0.0


def _xpu_deterministic_greedy_sample(logits: torch.Tensor) -> torch.Tensor:
    """Use a stable token-id tie break for explicitly bounded near ties."""
    margin = _xpu_deterministic_greedy_margin()
    if margin <= 0.0 or logits.shape[-1] < 2:
        return logits.argmax(dim=-1).view(-1)
    # Two masked max reductions instead of topk(k=2): on XPU a 248k-wide
    # topk costs ~6x a max reduction, and the tie branch below takes
    # min(first, second), so it does not depend on the order the two
    # largest entries are returned in.
    first_value, first_index = logits.max(dim=-1)
    masked = logits.scatter(
        -1,
        first_index.unsqueeze(-1),
        torch.finfo(logits.dtype).min,
    )
    second_value, second_index = masked.max(dim=-1)
    # The gap must be differenced in fp32 so the margin test is not itself
    # subject to the logit dtype's rounding; only the two surviving values
    # need the wider type, not the whole vocabulary.
    gap = first_value.to(torch.float32) - second_value.to(torch.float32)
    near_tie = gap <= margin
    stable_tie = torch.minimum(first_index, second_index)
    return torch.where(near_tie, stable_tie, first_index).view(-1)


def _xpu_logit_margin_trace_int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)) or str(default))
    except ValueError:
        return default


def _xpu_logit_margin_trace_write(
    *,
    logits: torch.Tensor,
    sampled: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> None:
    trace_file = os.environ.get("VLLM_XPU_LOGIT_MARGIN_TRACE_FILE")
    if not trace_file:
        return

    global _XPU_LOGIT_MARGIN_TRACE_LINES
    max_lines = _xpu_logit_margin_trace_int_env(
        "VLLM_XPU_LOGIT_MARGIN_TRACE_MAX_LINES", 0)
    if max_lines > 0 and _XPU_LOGIT_MARGIN_TRACE_LINES >= max_lines:
        return

    try:
        top_k = max(2, _xpu_logit_margin_trace_int_env(
            "VLLM_XPU_LOGIT_MARGIN_TRACE_TOPK", 5))
        top_k = min(top_k, int(logits.shape[-1]))
        top_values, top_indices = torch.topk(logits, k=top_k, dim=-1)
        sampled_cpu = sampled.detach().to(torch.int64).cpu().reshape(-1)
        top_values_cpu = top_values.detach().to(torch.float32).cpu()
        top_indices_cpu = top_indices.detach().to(torch.int64).cpu()
        rows = []
        for row in range(top_values_cpu.shape[0]):
            vals = [float(x) for x in top_values_cpu[row].tolist()]
            ids = [int(x) for x in top_indices_cpu[row].tolist()]
            margin = vals[0] - vals[1] if len(vals) > 1 else None
            rows.append({
                "row": row,
                "sampled": int(sampled_cpu[row])
                if row < sampled_cpu.numel() else None,
                "top_ids": ids,
                "top_values": vals,
                "top1_top2_margin": margin,
            })
        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "shape": list(logits.shape),
            "all_greedy": bool(sampling_metadata.all_greedy),
            "all_random": bool(sampling_metadata.all_random),
            "max_num_logprobs": sampling_metadata.max_num_logprobs,
            "spec_token_ids": sampling_metadata.spec_token_ids,
            "rows": rows,
        }
        trace_dir = os.path.dirname(trace_file)
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)
        with open(trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
        _XPU_LOGIT_MARGIN_TRACE_LINES += 1
    except Exception:
        # Sampler tracing must never affect generation.
        return


def _xpu_sampler_record_event(device_type: str):
    if not _XPU_SAMPLER_DEVICE_TIMING:
        return None
    try:
        if device_type == "xpu" and hasattr(torch, "xpu"):
            event = torch.xpu.Event(enable_timing=True)
        elif device_type == "cuda" and torch.cuda.is_available():
            event = torch.cuda.Event(enable_timing=True)
        else:
            return None
        event.record()
        return event
    except Exception:
        return None


def _xpu_sampler_mark(timeline: dict[str, object] | None, key: str) -> None:
    if timeline is None:
        return
    device_type = timeline.get("device_type")
    if not isinstance(device_type, str):
        return
    event = _xpu_sampler_record_event(device_type)
    if event is not None:
        timeline[key] = event


def _xpu_topk_per_row_greedy_sample(
    logits: torch.Tensor,
    *,
    use_cache: bool = True,
    synchronize: bool = False,
) -> torch.Tensor:
    if logits.dim() != 2 or logits.dtype != torch.float32:
        return torch.topk(logits, k=1, dim=-1).indices.view(-1)

    num_rows = int(logits.shape[0])
    vocab_size = int(logits.shape[1])
    if num_rows <= 0 or vocab_size <= 0:
        return torch.topk(logits, k=1, dim=-1).indices.view(-1)

    cached = None
    if use_cache:
        cache_key = (str(logits.device), num_rows, vocab_size)
        cached = _XPU_GREEDY_TOPK_PER_ROW_CACHE.get(cache_key)
    if cached is None:
        indices = torch.empty((num_rows, 1),
                              dtype=torch.int32,
                              device=logits.device)
        seq_lens = torch.full((num_rows, ),
                              vocab_size,
                              dtype=torch.int32,
                              device=logits.device)
        if use_cache:
            cached = (indices, seq_lens)
            _XPU_GREEDY_TOPK_PER_ROW_CACHE[cache_key] = cached
    else:
        indices, seq_lens = cached

    try:
        torch.ops._C.top_k_per_row_decode(
            logits,
            1,  # next_n
            seq_lens,
            indices,
            num_rows,
            logits.stride(0),
            logits.stride(1),
            1,  # topK
        )
        sampled = indices.view(-1).long()
        if synchronize:
            torch.xpu.synchronize()
        return sampled
    except Exception:
        return torch.topk(logits, k=1, dim=-1).indices.view(-1)


def _xpu_non_argmax_processors_are_inactive(
    sampling_metadata: SamplingMetadata,
) -> bool:
    for processor in sampling_metadata.logitsprocs.non_argmax_invariant:
        if hasattr(processor, "min_toks"):
            if getattr(processor, "min_toks"):
                return False
            continue
        if hasattr(processor, "biases"):
            if getattr(processor, "biases"):
                return False
            continue
        # Unknown non-argmax-invariant processors can change greedy output.
        return False
    return True


def _xpu_can_use_bf16_greedy_topk_fastpath(
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    predict_bonus_token: bool,
) -> bool:
    if not _XPU_GREEDY_BF16_TOPK_FASTPATH:
        return False
    if logits.device.type != "xpu" or logits.dtype != torch.bfloat16:
        return False
    if logits.dim() != 2:
        return False
    if predict_bonus_token or sampling_metadata.spec_token_ids is not None:
        return False
    if not sampling_metadata.all_greedy or sampling_metadata.all_random:
        return False
    if sampling_metadata.max_num_logprobs is not None:
        return False
    if sampling_metadata.logprob_token_ids:
        return False
    if not sampling_metadata.no_penalties:
        return False
    if sampling_metadata.allowed_token_ids_mask is not None:
        return False
    if sampling_metadata.bad_words_token_ids:
        return False
    holder = sampling_metadata.thinking_budget_state_holder
    if holder is not None and holder.has_tracked_requests():
        return False
    return _xpu_non_argmax_processors_are_inactive(sampling_metadata)


class Sampler(nn.Module):
    """
    A layer that samples the next tokens from the model's outputs
    with the following steps in order:

    1. If logprobs are requested:
        a) If `logprobs_mode` is `raw_logprobs`, compute logprobs
           as the final logprobs to return.
        b) If `logprobs_mode` is `raw_logits`, clone the logits
           as the final logprobs to return.
    2. Convert logits to float32.
    3. Apply allowed token ids whitelist.
    4. Apply bad words exclusion.
    5. Apply logit processors which are not argmax-invariant,
       i.e. that can impact greedy sampling.
        a) Min tokens processor
        b) Logit bias processor
    6. Apply penalties
        a) Repetition penalty
        b) Frequency penalty
        c) Presence penalty
    7. Sample the next tokens. `sample` method performs the following steps:
        a) If not `all_random`, perform greedy sampling. If `all_greedy`,
           return the greedily sampled tokens and final logprobs if requested.
        b) Apply temperature.
        c) Apply logit processors which are argmax-invariant, by default
           the min_p processor.
        d) Apply top_k and/or top_p.
        e) Sample the next tokens with the probability distribution.
        f) If `all_random` or temperature >= epsilon (1e-5), return the
           randomly sampled tokens and final logprobs if requested. Else,
           return the greedily sampled tokens and logprobs if requested.
    8. Gather the logprobs of the top `max_num_logprobs` and sampled token
       (if requested). Note that if the sampled token is within the top
       `max_num_logprobs`, the logprob will be eventually merged in
       `LogprobsProcessor` during output processing. Therefore, the
       final output may contain either `max_num_logprobs + 1` or
       `max_num_logprobs` logprobs.
    9. Return the final `SamplerOutput`.
    """

    def __init__(self, logprobs_mode: LogprobsMode = "raw_logprobs"):
        super().__init__()
        self.topk_topp_sampler = TopKTopPSampler(logprobs_mode)
        self.pin_memory = is_pin_memory_available()
        self.logprobs_mode = logprobs_mode

    def forward(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        predict_bonus_token: bool = False,
        logprobs_mode_override: LogprobsMode | None = None,
    ) -> SamplerOutput:
        logprobs_mode = logprobs_mode_override or self.logprobs_mode
        sampler_timeline: dict[str, object] | None = None
        if _XPU_SAMPLER_DEVICE_TIMING:
            device_type = getattr(logits.device, "type", "")
            if device_type in ("xpu", "cuda"):
                sampler_timeline = {
                    "device_type": device_type,
                    "sampler_logprobs_mode": str(logprobs_mode),
                    "sampler_num_logprobs": sampling_metadata.max_num_logprobs,
                    "sampler_all_greedy": bool(sampling_metadata.all_greedy),
                    "sampler_all_random": bool(sampling_metadata.all_random),
                    "sampler_no_penalties": bool(sampling_metadata.no_penalties),
                    "sampler_has_allowed_token_mask": (
                        sampling_metadata.allowed_token_ids_mask is not None
                    ),
                    "sampler_bad_words_count": len(
                        sampling_metadata.bad_words_token_ids or ()
                    ),
                    "sampler_logprob_token_ids_count": len(
                        sampling_metadata.logprob_token_ids or {}
                    ),
                }
                _xpu_sampler_mark(sampler_timeline, "sampler_entry_event")
        if _xpu_can_use_bf16_greedy_topk_fastpath(
            logits, sampling_metadata, predict_bonus_token
        ):
            if sampler_timeline is not None:
                sampler_timeline["sampler_topk_fastpath"] = str(logits.dtype)
            _xpu_sampler_mark(sampler_timeline, "sampler_greedy_start_event")
            sampled = (
                _xpu_deterministic_greedy_sample(logits)
                if _xpu_deterministic_greedy_margin() > 0.0
                else torch.topk(logits, k=1, dim=-1).indices.view(-1)
            )
            _xpu_sampler_mark(sampler_timeline, "sampler_greedy_end_event")
            sampled = sampled.long()
            _xpu_sampler_mark(sampler_timeline, "sampler_long_end_event")
            _xpu_logit_margin_trace_write(
                logits=logits,
                sampled=sampled,
                sampling_metadata=sampling_metadata,
            )
            sampled = sampled.to(torch.int32)
            _xpu_sampler_mark(sampler_timeline, "sampler_int32_end_event")
            sampler_output = SamplerOutput(
                sampled_token_ids=sampled.unsqueeze(-1),
                logprobs_tensors=None,
            )
            _xpu_sampler_mark(sampler_timeline, "sampler_output_ready_event")
            if sampler_timeline is not None:
                sampler_output._xpu_sampler_timeline = sampler_timeline
            return sampler_output
        # NOTE(woosuk): Use the original logits (before any penalties or
        # temperature scaling) for the top-k logprobs.
        # This is different from the V0 sampler, which uses the logits that
        # is used for sampling (after penalties and temperature scaling).
        num_logprobs = sampling_metadata.max_num_logprobs
        raw_logprobs: torch.Tensor | None = None
        if num_logprobs is not None or sampling_metadata.logprob_token_ids:
            if logprobs_mode == "raw_logprobs":
                raw_logprobs = self.compute_logprobs(logits)
            elif logprobs_mode == "raw_logits":
                if logits.dtype == torch.float32:
                    raw_logprobs = logits.clone()
                else:
                    raw_logprobs = logits.to(torch.float32)
        _xpu_sampler_mark(sampler_timeline, "sampler_raw_logprobs_end_event")

        # Use float32 for the logits.
        logits = logits.to(torch.float32)
        _xpu_sampler_mark(sampler_timeline, "sampler_fp32_cast_end_event")

        logits = self.apply_logits_processors(
            logits, sampling_metadata, predict_bonus_token
        )
        _xpu_sampler_mark(sampler_timeline, "sampler_processors_end_event")
        # Sample the next token.
        self._xpu_sampler_timeline = sampler_timeline
        try:
            sampled, processed_logprobs = self.sample(logits, sampling_metadata)
        finally:
            self._xpu_sampler_timeline = None
        _xpu_sampler_mark(sampler_timeline, "sampler_sample_call_end_event")
        if processed_logprobs is not None:
            raw_logprobs = processed_logprobs
        # Convert sampled token ids to int64 (long) type to ensure compatibility
        # with subsequent operations that may use these values as indices.
        # This conversion is necessary because FlashInfer sampling operations
        # return int32 (while PyTorch argmax and topk return int64).
        sampled = sampled.long()
        _xpu_sampler_mark(sampler_timeline, "sampler_long_end_event")
        _xpu_logit_margin_trace_write(
            logits=logits,
            sampled=sampled,
            sampling_metadata=sampling_metadata,
        )

        # Handle logprob_token_ids if specified (more efficient than full vocab)
        # This is used by generative_scoring API to get logprobs for specific tokens
        logprob_token_ids_tensors = None
        if sampling_metadata.logprob_token_ids:
            assert raw_logprobs is not None
            logprob_token_ids_tensors = self.gather_specific_token_logprobs(
                raw_logprobs, sampling_metadata.logprob_token_ids, sampled
            )
        _xpu_sampler_mark(sampler_timeline, "sampler_specific_logprobs_end_event")

        if num_logprobs is None:
            logprobs_tensors = logprob_token_ids_tensors
        elif num_logprobs == -1:
            # Return the full unsorted and unranked logprobs.
            logprobs_tensors = LogprobsTensors(
                torch.empty(0), raw_logprobs, torch.empty(0)
            )
        else:
            # Gather the logprobs and ranks of the topk and sampled token.
            logprobs_tensors = self.gather_logprobs(
                raw_logprobs, num_logprobs, token_ids=sampled
            )

        # If we have both num_logprobs and logprob_token_ids, prefer
        # logprob_token_ids as it's more specific
        if logprob_token_ids_tensors is not None and num_logprobs is not None:
            logprobs_tensors = logprob_token_ids_tensors

        # Use int32 to reduce the tensor size.
        sampled = sampled.to(torch.int32)
        _xpu_sampler_mark(sampler_timeline, "sampler_int32_end_event")

        # These are GPU tensors.
        sampler_output = SamplerOutput(
            # The sampled tokens are expanded to 2D tensor with shape
            # [num_requests, 1], where each row represents one generated
            # token per request.
            sampled_token_ids=sampled.unsqueeze(-1),
            logprobs_tensors=logprobs_tensors,
        )
        _xpu_sampler_mark(sampler_timeline, "sampler_output_ready_event")
        if sampler_timeline is not None:
            sampler_output._xpu_sampler_timeline = sampler_timeline
        return sampler_output

    def gather_specific_token_logprobs(
        self,
        logprobs: torch.Tensor,
        logprob_token_ids: dict[int, list[int]],
        sampled: torch.Tensor,
    ) -> LogprobsTensors | None:
        """Gather logprobs for specific token IDs requested per request.

        Used by the generative_scoring API to return logprobs for an explicit
        set of token ids rather than the top-k. Handles heterogeneous token
        id lists across requests by padding shorter lists to the max length.

        Args:
            logprobs: [batch_size, vocab_size] tensor of (raw) logprobs to
                gather from.
            logprob_token_ids: dict mapping req_index -> list of token IDs
            sampled: [batch_size] tensor of sampled token IDs

        Returns:
            LogprobsTensors with logprobs for the specified tokens, or None
            if no requests have logprob_token_ids.
        """
        if not logprob_token_ids:
            return None

        batch_size = logprobs.shape[0]
        device = logprobs.device

        # Find max number of tokens across all requests
        max_num_tokens = max(len(tids) for tids in logprob_token_ids.values())
        pin = self.pin_memory

        # Build the padded token_ids and valid_mask matrices on pinned CPU,
        # then upload non-blocking.
        token_ids_cpu = torch.zeros(
            batch_size, max_num_tokens + 1, dtype=torch.int64, pin_memory=pin
        )
        # Create mask for valid positions (True = valid, False = padded)
        valid_mask_cpu = torch.zeros(
            batch_size, max_num_tokens + 1, dtype=torch.bool, pin_memory=pin
        )
        valid_mask_cpu[:, 0] = True  # Sampled token is always valid
        for req_idx, token_ids in logprob_token_ids.items():
            num_tokens = len(token_ids)
            token_ids_cpu[req_idx, 1 : num_tokens + 1] = torch.as_tensor(
                token_ids, dtype=torch.int64
            )
            valid_mask_cpu[req_idx, 1 : num_tokens + 1] = True

        token_ids_tensor = token_ids_cpu.to(device, non_blocking=True)
        valid_mask = valid_mask_cpu.to(device, non_blocking=True)
        # Sampled token in column 0 — fill on-device from the sampled GPU
        # tensor so we don't need to D2H + re-upload.
        token_ids_tensor[:, 0] = sampled

        # Gather logprobs at the requested token ids.
        gathered_logprobs = logprobs.gather(-1, token_ids_tensor)

        # Mask invalid (padded) positions with -inf
        gathered_logprobs = gathered_logprobs.masked_fill(~valid_mask, float("-inf"))

        # Compute ranks for the sampled token. log_softmax is monotonic w.r.t.
        # the original logits, so ranks computed from logprobs are equivalent.
        sampled_logprobs = logprobs.gather(-1, sampled.unsqueeze(-1))
        # Avoid 0/1 specialization recompile on the batch dimension of the
        # compiled batched_count_greater_than. See gather_logprobs for context.
        torch._dynamo.decorators.mark_unbacked(logprobs, 0)
        torch._dynamo.decorators.mark_unbacked(sampled_logprobs, 0)
        token_ranks = batched_count_greater_than(logprobs, sampled_logprobs)

        return LogprobsTensors(
            logprob_token_ids=token_ids_tensor.to(torch.int32),
            logprobs=gathered_logprobs,
            selected_token_ranks=token_ranks,
        )

    @staticmethod
    def apply_temperature(
        logits: torch.Tensor,
        temp: torch.Tensor,
        all_random: bool,
    ) -> torch.Tensor:
        # Use in-place division to avoid creating a new tensor.
        # Avoid division by zero if there are greedy requests.
        if not all_random:
            temp = torch.where(temp < _SAMPLING_EPS, 1.0, temp)
        return logits.div_(temp.unsqueeze(dim=1))

    @staticmethod
    def greedy_sample(logits: torch.Tensor) -> torch.Tensor:
        if logits.device.type == "xpu":
            if _xpu_deterministic_greedy_margin() > 0.0:
                return _xpu_deterministic_greedy_sample(logits)
            fallback = os.environ.get(
                "VLLM_XPU_GREEDY_SAMPLE_XPU_FALLBACK", ""
            ).strip().lower()
            if (
                not fallback
                and os.environ.get("VLLM_XPU_GREEDY_SAMPLE_TOPK_FALLBACK", "0")
                == "1"
            ):
                fallback = "topk"
            if fallback == "topk":
                return torch.topk(logits, k=1, dim=-1).indices.view(-1)
            if fallback in ("xpu_topk", "topk_per_row", "topk_per_row_decode"):
                return _xpu_topk_per_row_greedy_sample(logits)
            if fallback in (
                "xpu_topk_nocache",
                "topk_per_row_nocache",
                "topk_per_row_decode_nocache",
            ):
                return _xpu_topk_per_row_greedy_sample(logits, use_cache=False)
            if fallback in (
                "xpu_topk_sync",
                "topk_per_row_sync",
                "topk_per_row_decode_sync",
            ):
                return _xpu_topk_per_row_greedy_sample(logits, synchronize=True)
            if fallback in (
                "xpu_topk_nocache_sync",
                "topk_per_row_nocache_sync",
                "topk_per_row_decode_nocache_sync",
            ):
                return _xpu_topk_per_row_greedy_sample(
                    logits, use_cache=False, synchronize=True
                )
            if fallback == "max":
                return torch.max(logits, dim=-1).indices.view(-1)
            if fallback == "clone_argmax":
                return logits.clone().argmax(dim=-1).view(-1)
            if fallback == "contiguous_argmax":
                return logits.contiguous().argmax(dim=-1).view(-1)
            if fallback == "float_argmax":
                return logits.float().argmax(dim=-1).view(-1)
        return logits.argmax(dim=-1).view(-1)

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        logprobs_mode_override: LogprobsMode | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Sample logits based on sampling metadata.

        The various logits processing functions called in this method
        may update the logits tensor in-place.
        """

        logprobs_mode = logprobs_mode_override or self.logprobs_mode
        assert not (sampling_metadata.all_greedy and sampling_metadata.all_random)
        if sampling_metadata.all_random:
            greedy_sampled = None
        else:
            _xpu_sampler_mark(
                getattr(self, "_xpu_sampler_timeline", None),
                "sampler_greedy_start_event",
            )
            greedy_sampled = self.greedy_sample(logits)
            _xpu_sampler_mark(
                getattr(self, "_xpu_sampler_timeline", None),
                "sampler_greedy_end_event",
            )
            if sampling_metadata.all_greedy:
                processed_logprobs = None
                if (
                    sampling_metadata.max_num_logprobs is not None
                    or sampling_metadata.logprob_token_ids
                ):
                    if logprobs_mode == "processed_logits":
                        processed_logprobs = logits
                    elif logprobs_mode == "processed_logprobs":
                        processed_logprobs = self.compute_logprobs(logits)
                return greedy_sampled, processed_logprobs

        assert sampling_metadata.temperature is not None

        # Apply temperature.
        logits = self.apply_temperature(
            logits, sampling_metadata.temperature, sampling_metadata.all_random
        )

        # Apply logits processors that only apply to random sampling
        # (argmax invariant)
        for processor in sampling_metadata.logitsprocs.argmax_invariant:
            logits = processor.apply(logits)

        # Apply top_k and/or top_p.
        random_sampled, processed_logprobs = self.topk_topp_sampler(
            logits,
            sampling_metadata.generators,
            sampling_metadata.top_k,
            sampling_metadata.top_p,
        )

        if greedy_sampled is None:
            return random_sampled, processed_logprobs

        sampled = torch.where(
            sampling_metadata.temperature < _SAMPLING_EPS,
            greedy_sampled,
            random_sampled,
            out=greedy_sampled,  # Reuse tensor
        )
        return sampled, processed_logprobs

    @staticmethod
    def compute_logprobs(logits: torch.Tensor) -> torch.Tensor:
        return logits.log_softmax(dim=-1, dtype=torch.float32)

    @staticmethod
    def gather_logprobs(
        logprobs: torch.Tensor,
        num_logprobs: int,
        token_ids: torch.Tensor,
    ) -> LogprobsTensors:
        """
        Gather logprobs for topk and sampled/prompt token.

        Args:
          logprobs: (num tokens) x (vocab) tensor
          num_logprobs: maximum number of logprobs to
                        retain per token
          token_ids: prompt tokens (if prompt logprobs)
                     or sampled tokens (if sampled
                     logprobs); 1D token ID tensor
                     with (num tokens) elements
                     Must be int64.

        Returns:
          Top-k int indices tensor, (num tokens) x (num_logprobs + 1)
          Top-k float logprobs tensor, (num tokens) x (num_logprobs + 1)
          Sampled token rank tensor, (num tokens)
        """
        assert token_ids.dtype == torch.int64
        # Find the topK values.
        topk_logprobs, topk_indices = torch.topk(logprobs, num_logprobs, dim=-1)

        # Get with the logprob of the prompt or sampled token.
        token_ids = token_ids.unsqueeze(-1)
        token_logprobs = logprobs.gather(-1, token_ids)

        # Compute the ranks of the actual token.
        # Avoid 0/1 specialization recompile on the batch dimension
        # of the compiled batched_count_greater_than. mark_unbacked makes
        # the size fully symbolic so dynamo doesn't specialize when
        # batch_size transitions from 1 to >=2.
        torch._dynamo.decorators.mark_unbacked(logprobs, 0)
        torch._dynamo.decorators.mark_unbacked(token_logprobs, 0)
        token_ranks = batched_count_greater_than(logprobs, token_logprobs)

        # Concatenate together with the topk.
        indices = torch.cat((token_ids, topk_indices), dim=1)
        logprobs = torch.cat((token_logprobs, topk_logprobs), dim=1)

        # Use int32 to reduce the tensor size.
        indices = indices.to(torch.int32)

        return LogprobsTensors(indices, logprobs, token_ranks)

    @staticmethod
    def _combine_outputs_with_spec_tokens(
        output_token_ids: list[list[int]],
        spec_token_ids: list[list[int]] | None = None,
    ) -> list[list[int]]:
        if spec_token_ids is None:
            return output_token_ids

        return [
            [*out, *spec] if spec else out
            for out, spec in zip(output_token_ids, spec_token_ids)
        ]

    def apply_logits_processors(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        predict_bonus_token: bool,
    ) -> torch.Tensor:
        bad_words_token_ids = sampling_metadata.bad_words_token_ids
        any_penalties_or_bad_words = (
            bool(bad_words_token_ids) or not sampling_metadata.no_penalties
        )
        holder = sampling_metadata.thinking_budget_state_holder
        needs_thinking_combine = holder is not None and holder.has_tracked_requests()

        output_token_ids = sampling_metadata.output_token_ids
        if predict_bonus_token and (
            any_penalties_or_bad_words or needs_thinking_combine
        ):
            # Combine base outputs with spec tokens when speculative decoding
            # is enabled.
            output_token_ids = self._combine_outputs_with_spec_tokens(
                output_token_ids,
                sampling_metadata.spec_token_ids,
            )

        # Apply allowed token ids.
        if sampling_metadata.allowed_token_ids_mask is not None:
            logits.masked_fill_(sampling_metadata.allowed_token_ids_mask, float("-inf"))

        # Apply bad words exclusion.
        if bad_words_token_ids:
            apply_bad_words(logits, bad_words_token_ids, output_token_ids)

        # Apply logits processors which can impact greedy sampling.
        for processor in sampling_metadata.logitsprocs.non_argmax_invariant:
            logits = processor.apply(logits)

        # Apply penalties (e.g., freq_penalties).
        logits = self.apply_penalties(logits, sampling_metadata, output_token_ids)
        if holder is not None and holder.has_tracked_requests():
            holder.update_state(
                output_token_ids,
                sampling_metadata.spec_token_ids,
                repeat_indices=None,
            )
            logits = holder.apply_to_logits(
                logits,
                predict_bonus_token,
                sampling_metadata.spec_token_ids,
            )
        return logits

    @staticmethod
    def apply_penalties(
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        output_token_ids: list[list[int]],
    ) -> torch.Tensor:
        if sampling_metadata.no_penalties:
            return logits

        assert sampling_metadata.prompt_token_ids is not None
        return apply_all_penalties(
            logits,
            sampling_metadata.prompt_token_ids,
            sampling_metadata.presence_penalties,
            sampling_metadata.frequency_penalties,
            sampling_metadata.repetition_penalties,
            output_token_ids,
        )
