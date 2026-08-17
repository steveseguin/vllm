# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import re
import time
from typing import TYPE_CHECKING, Any

import torch
from vllm_xpu_kernels.flash_attn_interface import flash_attn_varlen_func

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.logger import init_logger
from vllm.model_executor.layers.fla.ops import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_update,
)
from vllm.platforms import current_platform
from vllm.utils.xpu_decode_timing import timed_region
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)
_XPU_GDN_TRACE_LINES = 0
_XPU_GDN_STATE_COPY_TRACE_LINES = 0

if TYPE_CHECKING:

    def register_fake(fn):
        return lambda name: fn
else:
    try:
        from torch.library import register_fake
    except ImportError:
        from torch.library import impl_abstract as register_fake

if hasattr(torch.ops._xpu_C, "fp8_gemm"):

    @register_fake("_xpu_C::fp8_gemm")
    def _fp8_gemm_fake(
        q_input: torch.Tensor,
        q_weight: torch.Tensor,
        out_dtype: torch.dtype,
        input_scales: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_2d = q_input.view(-1, q_input.shape[-1])
        M = input_2d.size(0)
        N = q_weight.size(1)
        return torch.empty((M, N), dtype=out_dtype, device=q_input.device)


if hasattr(torch.ops._xpu_C, "fp8_gemm_w8a16"):

    @register_fake("_xpu_C::fp8_gemm_w8a16")
    def _fp8_gemm_w8a16_fake(
        input: torch.Tensor,
        q_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_2d = input.view(-1, input.shape[-1])
        M = input_2d.size(0)
        N = q_weight.size(1)
        return torch.empty((M, N), dtype=input.dtype, device=input.device)


if hasattr(torch.ops._xpu_C, "int4_gemm_w4a8"):

    @register_fake("_xpu_C::int4_gemm_w4a8")
    def _int4_gemm_w4a8_fake(
        input: torch.Tensor,
        input_scales: torch.Tensor,
        input_zero_points: torch.Tensor,
        q_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zp: torch.Tensor,
        group_size: int,
        g_idx: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_2d = input.view(-1, input.shape[-1])
        M = input_2d.size(0)
        N = q_weight.size(1)
        return torch.empty((M, N), dtype=torch.float16, device=input.device)


if hasattr(torch.ops._xpu_C, "int4_gemm_w4a16"):

    @register_fake("_xpu_C::int4_gemm_w4a16")
    def _int4_gemm_w4a16_fake(
        input: torch.Tensor,
        q_weight: torch.Tensor,
        bias: torch.Tensor | None,
        weight_scale: torch.Tensor,
        qzeros: torch.Tensor,
        group_size: int,
        group_idx: torch.Tensor | None = None,
        input_dependency: bool = False,
    ) -> torch.Tensor:
        input_2d = input.view(-1, input.shape[-1])
        M = input_2d.size(0)
        N = q_weight.size(1)
        return torch.empty((M, N), dtype=input.dtype, device=input.device)


if hasattr(torch.ops._xpu_C, "qwen_gemma_rms_norm_f32_weight_out"):

    @register_fake("_xpu_C::qwen_gemma_rms_norm_f32_weight_out")
    def _qwen_gemma_rms_norm_f32_weight_out_fake(
        input: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        epsilon: float,
    ) -> torch.Tensor:
        del input, weight, epsilon
        return output


def qwen_gemma_rms_norm_f32_weight_out(
    input: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return torch.ops._xpu_C.qwen_gemma_rms_norm_f32_weight_out(
        input, weight, output, epsilon
    )


def _xpu_gdn_trace_int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)) or default)
    except ValueError:
        return default


def _xpu_gdn_truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _xpu_gdn_fallback_modes(value: str) -> set[str]:
    return {
        part
        for part in re.split(r"[\s,;]+", value.strip().lower())
        if part
    }


def _xpu_gdn_layer_index(layer_name: str) -> int | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _xpu_gdn_layer_list_match(layer_name: str, env_name: str) -> bool:
    raw_value = os.environ.get(env_name, "").strip()
    if not raw_value:
        return False

    layer_idx = _xpu_gdn_layer_index(layer_name)
    layer_tail = layer_name.rsplit(".", 1)[-1]
    for raw_part in raw_value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if part == layer_name or part == layer_tail:
            return True
        if layer_idx is None:
            continue
        try:
            if "-" in part:
                start_s, end_s = part.split("-", 1)
                start = int(start_s.strip())
                end = int(end_s.strip())
                if start <= layer_idx <= end:
                    return True
            elif int(part) == layer_idx:
                return True
        except ValueError:
            continue
    return False


def _xpu_gdn_decode_layer_fallback_enabled(layer_name: str) -> bool:
    if _xpu_gdn_layer_list_match(
        layer_name, "VLLM_XPU_GDN_NATIVE_FALLBACK_DECODE_LAYERS"
    ):
        return True

    max_layer = _xpu_gdn_trace_int_env(
        "VLLM_XPU_GDN_NATIVE_FALLBACK_DECODE_MAX_LAYER", -1
    )
    layer_idx = _xpu_gdn_layer_index(layer_name)
    if max_layer >= 0 and layer_idx is not None and layer_idx <= max_layer:
        return True

    layer_regex = os.environ.get(
        "VLLM_XPU_GDN_NATIVE_FALLBACK_DECODE_LAYER_REGEX", ""
    )
    if layer_regex:
        try:
            return re.search(layer_regex, layer_name) is not None
        except re.error:
            return False
    return False


def _xpu_gdn_spec_serial_layer_enabled(layer_name: str) -> bool:
    if _xpu_gdn_layer_list_match(
        layer_name, "VLLM_XPU_GDN_NATIVE_SPEC_DECODE_SERIAL_LAYERS"
    ):
        return True

    max_layer = _xpu_gdn_trace_int_env(
        "VLLM_XPU_GDN_NATIVE_SPEC_DECODE_SERIAL_MAX_LAYER", -1
    )
    layer_idx = _xpu_gdn_layer_index(layer_name)
    if max_layer >= 0 and layer_idx is not None and layer_idx <= max_layer:
        return True

    layer_regex = os.environ.get(
        "VLLM_XPU_GDN_NATIVE_SPEC_DECODE_SERIAL_LAYER_REGEX", ""
    )
    if layer_regex:
        try:
            return re.search(layer_regex, layer_name) is not None
        except re.error:
            return False
    return False


def _xpu_gdn_trace_rank() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:
        try:
            return int(os.environ.get("LOCAL_RANK", "0") or "0")
        except ValueError:
            return 0


def _xpu_gdn_json_number(value: Any) -> int | float | str | None:
    try:
        if value is None:
            return None
        if isinstance(value, bool):
            return bool(value)
        if isinstance(value, int):
            return int(value)
        if isinstance(value, float):
            if value == float("inf"):
                return "inf"
            if value == float("-inf"):
                return "-inf"
            if value != value:
                return "nan"
            return value
    except Exception:
        return repr(value)
    return value


def _xpu_gdn_tensor_digest(
    tensor: torch.Tensor | None,
    *,
    head_limit: int,
    include_head: bool = False,
) -> dict[str, Any] | None:
    if tensor is None:
        return None
    try:
        with torch.no_grad():
            t = tensor.detach()
            record: dict[str, Any] = {
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "device": str(t.device),
                "numel": int(t.numel()),
            }
            if t.numel() == 0:
                record.update({"finite": 0, "nan": 0, "posinf": 0, "neginf": 0})
                return record
            stats_t = t.float() if not t.is_floating_point() else t
            finite_mask = torch.isfinite(stats_t)
            nan_mask = torch.isnan(stats_t)
            posinf_mask = stats_t == float("inf")
            neginf_mask = stats_t == float("-inf")
            finite_count = int(finite_mask.sum().item())
            record.update(
                {
                    "finite": finite_count,
                    "nan": int(nan_mask.sum().item()),
                    "posinf": int(posinf_mask.sum().item()),
                    "neginf": int(neginf_mask.sum().item()),
                }
            )
            if finite_count:
                finite_vals = stats_t[finite_mask].float()
                record.update(
                    {
                        "min": _xpu_gdn_json_number(finite_vals.min().item()),
                        "max": _xpu_gdn_json_number(finite_vals.max().item()),
                        "mean": _xpu_gdn_json_number(finite_vals.mean().item()),
                        "sum": _xpu_gdn_json_number(finite_vals.sum().item()),
                        "l2": _xpu_gdn_json_number(
                            torch.linalg.vector_norm(finite_vals).item()
                        ),
                    }
                )
            if include_head and head_limit > 0:
                head = t.reshape(-1)[:head_limit].to("cpu").tolist()
                record["head"] = [_xpu_gdn_json_number(v) for v in head]
            return record
    except Exception as exc:
        return {"error": repr(exc)}


def _xpu_gdn_selected_state_digest(
    state: torch.Tensor | None,
    indices: torch.Tensor | None,
    *,
    head_limit: int,
    state_limit: int,
) -> dict[str, Any] | None:
    if state is None or indices is None:
        return None
    try:
        flat_indices = indices.detach().reshape(-1)
        valid = flat_indices[(flat_indices >= 0) & (flat_indices < state.shape[0])]
        if state_limit > 0:
            valid = valid[:state_limit]
        record: dict[str, Any] = {
            "indices_shape": list(indices.shape),
            "indices_head": [
                int(v) for v in flat_indices[: max(0, head_limit)].to("cpu").tolist()
            ],
            "selected_count": int(valid.numel()),
        }
        if valid.numel() > 0:
            selected = state.index_select(0, valid.to(device=state.device).long())
            record["selected"] = _xpu_gdn_tensor_digest(
                selected, head_limit=head_limit, include_head=True
            )
        return record
    except Exception as exc:
        return {"error": repr(exc)}


def _xpu_gdn_index_digest(
    tensor: torch.Tensor | None,
    *,
    head_limit: int,
) -> dict[str, Any] | None:
    if tensor is None:
        return None
    try:
        flat = tensor.detach().reshape(-1)
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "head": [
                _xpu_gdn_json_number(v)
                for v in flat[:head_limit].to("cpu").tolist()
            ],
        }
    except Exception as exc:
        return {"error": repr(exc)}


def _xpu_gdn_trace_enabled(
    forward_context: Any,
    layer_name: str,
    attn_metadata: Any,
) -> tuple[bool, dict[str, Any]]:
    trace_file = os.environ.get("VLLM_XPU_GDN_TRACE_FILE", "")
    if not trace_file:
        return False, {}

    global _XPU_GDN_TRACE_LINES
    max_lines = _xpu_gdn_trace_int_env("VLLM_XPU_GDN_TRACE_MAX_LINES", 0)
    if max_lines > 0 and _XPU_GDN_TRACE_LINES >= max_lines:
        return False, {}

    tp_rank = _xpu_gdn_trace_rank()
    rank_filter = os.environ.get("VLLM_XPU_GDN_TRACE_RANK", "")
    if rank_filter and rank_filter not in ("*", "all") and str(tp_rank) != rank_filter:
        return False, {}

    layer_regex = os.environ.get("VLLM_XPU_GDN_TRACE_LAYER_REGEX", "")
    if layer_regex:
        try:
            if not re.search(layer_regex, layer_name):
                return False, {}
        except re.error:
            return False, {}

    if (
        os.environ.get("VLLM_XPU_GDN_TRACE_PREFILL_ONLY", "0") == "1"
        and getattr(attn_metadata, "num_prefills", 0) <= 0
    ):
        return False, {}
    if (
        os.environ.get("VLLM_XPU_GDN_TRACE_DECODE_ONLY", "0") == "1"
        and getattr(attn_metadata, "num_decodes", 0) <= 0
    ):
        return False, {}

    extra = getattr(forward_context, "additional_kwargs", {}) or {}
    req_ids = [str(req_id) for req_id in extra.get("xpu_req_ids", [])]
    req_regex = os.environ.get("VLLM_XPU_GDN_TRACE_REQ_REGEX", "")
    matched_req_ids = req_ids
    if req_regex:
        try:
            matched_req_ids = [req_id for req_id in req_ids if re.search(req_regex, req_id)]
        except re.error:
            matched_req_ids = []
        if not matched_req_ids:
            return False, {}

    return True, {
        "trace_file": trace_file,
        "tp_rank": tp_rank,
        "req_ids": req_ids,
        "matched_req_ids": matched_req_ids,
        "forward_context_extra": extra,
    }


def _xpu_gdn_trace_write(
    *,
    stage: str,
    trace_context: dict[str, Any],
    layer_name: str,
    attn_metadata: Any,
    core_attn_out: torch.Tensor | None,
    z: torch.Tensor | None,
    projected_states_qkvz: torch.Tensor | None,
    projected_states_ba: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    ssm_state: torch.Tensor | None,
    non_spec_state_indices_tensor: torch.Tensor | None,
) -> None:
    global _XPU_GDN_TRACE_LINES
    max_lines = _xpu_gdn_trace_int_env("VLLM_XPU_GDN_TRACE_MAX_LINES", 0)
    if max_lines > 0 and _XPU_GDN_TRACE_LINES >= max_lines:
        return
    head_limit = max(0, _xpu_gdn_trace_int_env("VLLM_XPU_GDN_TRACE_TENSOR_LIMIT", 8))
    state_limit = max(1, _xpu_gdn_trace_int_env("VLLM_XPU_GDN_TRACE_STATE_LIMIT", 2))
    try:
        has_initial_state = getattr(attn_metadata, "has_initial_state", None)
        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "stage": stage,
            "tp_rank": trace_context.get("tp_rank"),
            "layer": layer_name,
            "req_ids": trace_context.get("req_ids", []),
            "matched_req_ids": trace_context.get("matched_req_ids", []),
            "forward_context_extra": trace_context.get("forward_context_extra", {}),
            "metadata": {
                "num_prefills": int(getattr(attn_metadata, "num_prefills", 0)),
                "num_decodes": int(getattr(attn_metadata, "num_decodes", 0)),
                "num_spec_decodes": int(
                    getattr(attn_metadata, "num_spec_decodes", 0)
                ),
                "num_spec_decode_tokens": int(
                    getattr(attn_metadata, "num_spec_decode_tokens", 0)
                ),
                "num_actual_tokens": int(
                    getattr(attn_metadata, "num_actual_tokens", 0)
                ),
                "has_initial_state": None
                if has_initial_state is None
                else [
                    bool(v)
                    for v in has_initial_state.detach()
                    .reshape(-1)[:head_limit]
                    .to("cpu")
                    .tolist()
                ],
                "num_accepted_tokens": _xpu_gdn_index_digest(
                    getattr(attn_metadata, "num_accepted_tokens", None),
                    head_limit=head_limit,
                ),
                "spec_state_indices_tensor": _xpu_gdn_index_digest(
                    getattr(attn_metadata, "spec_state_indices_tensor", None),
                    head_limit=head_limit,
                ),
                "non_spec_state_indices_tensor": _xpu_gdn_index_digest(
                    getattr(attn_metadata, "non_spec_state_indices_tensor", None),
                    head_limit=head_limit,
                ),
                "running_state_source_indices_tensor": _xpu_gdn_index_digest(
                    getattr(
                        attn_metadata,
                        "running_state_source_indices_tensor",
                        None,
                    ),
                    head_limit=head_limit,
                ),
                "spec_query_start_loc": _xpu_gdn_index_digest(
                    getattr(attn_metadata, "spec_query_start_loc", None),
                    head_limit=head_limit,
                ),
                "non_spec_query_start_loc": _xpu_gdn_index_digest(
                    getattr(attn_metadata, "non_spec_query_start_loc", None),
                    head_limit=head_limit,
                ),
                "spec_token_indx": _xpu_gdn_index_digest(
                    getattr(attn_metadata, "spec_token_indx", None),
                    head_limit=head_limit,
                ),
                "non_spec_token_indx": _xpu_gdn_index_digest(
                    getattr(attn_metadata, "non_spec_token_indx", None),
                    head_limit=head_limit,
                ),
            },
            "projected_states_qkvz": _xpu_gdn_tensor_digest(
                projected_states_qkvz, head_limit=head_limit, include_head=True
            ),
            "projected_states_ba": _xpu_gdn_tensor_digest(
                projected_states_ba, head_limit=head_limit, include_head=True
            ),
            "core_attn_out": _xpu_gdn_tensor_digest(
                core_attn_out, head_limit=head_limit, include_head=True
            ),
            "z": _xpu_gdn_tensor_digest(z, head_limit=head_limit, include_head=True),
            "conv_state": _xpu_gdn_selected_state_digest(
                conv_state,
                non_spec_state_indices_tensor,
                head_limit=head_limit,
                state_limit=state_limit,
            ),
            "ssm_state": _xpu_gdn_selected_state_digest(
                ssm_state,
                non_spec_state_indices_tensor,
                head_limit=head_limit,
                state_limit=state_limit,
            ),
        }
        trace_file = str(trace_context["trace_file"])
        trace_dir = os.path.dirname(trace_file)
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)
        with open(trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
        _XPU_GDN_TRACE_LINES += 1
    except Exception:
        logger.exception("Failed to write XPU GDN trace")


def _xpu_gdn_mirror_prefill_spec_state_native(
    *,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor | None,
) -> None:
    if state_indices is None or state_indices.ndim != 2:
        return
    if state_indices.size(1) <= 1:
        return

    src_all = state_indices[:, 0].to(torch.long)
    for col in range(1, state_indices.size(1)):
        dest_all = state_indices[:, col].to(torch.long)
        mirror_mask = (src_all > 0) & (dest_all > 0) & (src_all != dest_all)
        if not torch.any(mirror_mask):
            continue
        src = src_all[mirror_mask]
        dest = dest_all[mirror_mask]
        conv_state.index_copy_(0, dest,
                               conv_state.index_select(0, src).clone())
        ssm_state.index_copy_(0, dest,
                              ssm_state.index_select(0, src).clone())


def _xpu_gdn_state_copy_trace_enabled() -> bool:
    trace_file = os.environ.get("VLLM_XPU_GDN_STATE_COPY_TRACE_FILE", "")
    if not trace_file:
        return False
    try:
        max_lines = int(
            os.environ.get("VLLM_XPU_GDN_STATE_COPY_TRACE_MAX_LINES", "2000")
            or "2000")
    except ValueError:
        max_lines = 2000
    return (max_lines <= 0
            or _XPU_GDN_STATE_COPY_TRACE_LINES < max_lines)


def _xpu_gdn_state_copy_trace(record: dict[str, Any]) -> None:
    global _XPU_GDN_STATE_COPY_TRACE_LINES
    if not _xpu_gdn_state_copy_trace_enabled():
        return
    trace_file = os.environ["VLLM_XPU_GDN_STATE_COPY_TRACE_FILE"]
    trace_dir = os.path.dirname(trace_file)
    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
    record.setdefault("ts", time.time())
    record.setdefault("pid", os.getpid())
    try:
        with open(trace_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        _XPU_GDN_STATE_COPY_TRACE_LINES += 1
    except Exception:
        return


def _xpu_gdn_copy_state_rows_native(
    *,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    dest_indices: torch.Tensor,
    src_indices: torch.Tensor,
    trace_stage: str = "copy_state_rows_native",
    copy_conv: bool = True,
) -> None:
    trace_enabled = _xpu_gdn_state_copy_trace_enabled()
    trace_sync = (
        trace_enabled
        and os.environ.get("VLLM_XPU_GDN_STATE_COPY_TRACE_SYNC", "0") == "1"
        and torch.xpu.is_available()
    )
    dest = dest_indices.to(torch.long)
    src = src_indices.to(torch.long)
    copy_mask = (dest > 0) & (src > 0) & (dest != src)
    if not torch.any(copy_mask):
        if trace_enabled:
            _xpu_gdn_state_copy_trace({
                "stage": trace_stage,
                "copied_rows": 0,
                "requested_rows": int(min(dest.numel(), src.numel())),
                "conv_shape": list(conv_state.shape),
                "ssm_shape": list(ssm_state.shape),
                "reason": "empty_or_same",
            })
        return
    dest = dest[copy_mask]
    src = src[copy_mask]
    copied_rows = int(dest.numel()) if trace_enabled else 0
    bytes_per_row = 0
    start_ns = time.perf_counter_ns() if trace_enabled else 0
    if trace_enabled:
        bytes_per_row = int(ssm_state[0].numel()) * int(ssm_state.element_size())
        if copy_conv:
            bytes_per_row += (
                int(conv_state[0].numel()) * int(conv_state.element_size()))
        if trace_sync:
            torch.xpu.synchronize()
            start_ns = time.perf_counter_ns()
    if copy_conv:
        conv_state.index_copy_(0, dest,
                               conv_state.index_select(0, src).clone())
    ssm_state.index_copy_(0, dest,
                          ssm_state.index_select(0, src).clone())
    if trace_enabled:
        if trace_sync:
            torch.xpu.synchronize()
        _xpu_gdn_state_copy_trace({
            "stage": trace_stage,
            "copied_rows": copied_rows,
            "requested_rows": int(min(dest_indices.numel(),
                                      src_indices.numel())),
            "copy_bytes": int(copied_rows * bytes_per_row),
            "bytes_per_row": int(bytes_per_row),
            "copy_conv": bool(copy_conv),
            "conv_shape": list(conv_state.shape),
            "ssm_shape": list(ssm_state.shape),
            "elapsed_ms_sync": (
                (time.perf_counter_ns() - start_ns) / 1e6
                if trace_sync else None
            ),
        })


def _xpu_gdn_promote_running_state_native(
    *,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    dest_indices: torch.Tensor | None,
    source_indices: torch.Tensor | None,
    num_tokens: int,
    promote_conv: bool | None = None,
) -> None:
    if source_indices is None or dest_indices is None or num_tokens <= 0:
        return
    n = min(num_tokens, int(dest_indices.numel()), int(source_indices.numel()))
    if n <= 0:
        return
    if promote_conv is None:
        promote_conv = (
            os.environ.get("VLLM_XPU_GDN_NATIVE_PROMOTE_CONV_STATE", "1")
            .strip()
            .lower()
            not in ("0", "false", "no", "off")
        )
    _xpu_gdn_copy_state_rows_native(
        conv_state=conv_state,
        ssm_state=ssm_state,
        dest_indices=dest_indices[:n],
        src_indices=source_indices[:n],
        trace_stage="promote_running_state_native",
        copy_conv=promote_conv,
    )


def _xpu_gdn_manual_conv1d_state_update(
    mixed_qkv_step: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias: torch.Tensor | None,
    activation: str | None,
    state_indices: torch.Tensor,
) -> torch.Tensor:
    state_indices = state_indices.to(torch.long)
    raw_step = mixed_qkv_step.to(conv_state.dtype)
    current = conv_state.index_select(0, state_indices).clone()
    kernel_width = int(conv_weights.size(1))
    history_len = max(0, kernel_width - 1)

    if current.dim() != 3:
        raise RuntimeError(
            "manual GDN conv replay expects a 3D conv state tensor")

    # SD layout: [block, state_len, dim]. DS layout: [block, dim, state_len].
    if current.size(-1) == raw_step.size(-1):
        history = current[:, -history_len:, :]
        window = torch.cat((history, raw_step.unsqueeze(1)), dim=1)
        weight = conv_weights.to(window.dtype).transpose(0, 1).unsqueeze(0)
        conv_out = (window * weight).sum(dim=1)
        if conv_bias is not None:
            conv_out = conv_out + conv_bias.to(conv_out.dtype)
        new_state = torch.cat((current[:, 1:, :], raw_step.unsqueeze(1)),
                              dim=1)
    elif current.size(1) == raw_step.size(-1):
        history = current[:, :, -history_len:]
        window = torch.cat((history, raw_step.unsqueeze(-1)), dim=-1)
        weight = conv_weights.to(window.dtype).unsqueeze(0)
        conv_out = (window * weight).sum(dim=-1)
        if conv_bias is not None:
            conv_out = conv_out + conv_bias.to(conv_out.dtype)
        new_state = torch.cat((current[:, :, 1:], raw_step.unsqueeze(-1)),
                              dim=-1)
    else:
        raise RuntimeError(
            "manual GDN conv replay could not infer conv state layout")

    if activation in ("silu", "swish", True):
        conv_out = conv_out * torch.sigmoid(conv_out)
    conv_state.index_copy_(0, state_indices, new_state.to(conv_state.dtype))
    return conv_out.to(mixed_qkv_step.dtype)


def _gdn_attention_core_xpu_impl(
    core_attn_out: torch.Tensor,
    z: torch.Tensor,
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    layer_name: str,
) -> None:
    """Custom op wrapping the XPU SYCL GDN kernel for torch.compile."""
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    forward_context = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    attn_metadata_raw = forward_context.attn_metadata

    def unpack_projected_states() -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        if self.gqa_interleaved_layout:
            from einops import rearrange

            query, key, value, z_generic, b, a = self.fix_query_key_value_ordering(
                projected_states_qkvz, projected_states_ba
            )
            query, key, value = map(
                lambda x: rearrange(x, "l p d -> l (p d)"), (query, key, value)
            )
            mixed_qkv = torch.cat((query, key, value), dim=-1)
        else:
            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
            z_size = self.value_dim // self.tp_size
            mixed_qkv, z_generic = projected_states_qkvz.split(
                [qkv_size, z_size], dim=-1
            )
            z_generic = z_generic.reshape(z_generic.size(0), -1, self.head_v_dim)
            b, a = projected_states_ba.chunk(2, dim=-1)
            b = b.contiguous()
            a = a.contiguous()
        return mixed_qkv, z_generic, b, a

    gdn_native_fallback = os.environ.get(
        "VLLM_XPU_GDN_NATIVE_FALLBACK", "decode,prefill"
    )
    gdn_native_fallback_modes = _xpu_gdn_fallback_modes(gdn_native_fallback)
    gdn_fallback_all = bool(
        gdn_native_fallback_modes & {"1", "true", "yes", "on", "all"}
    )
    gdn_fallback_safe = "safe" in gdn_native_fallback_modes
    gdn_prefill_fallback_requested = (
        gdn_fallback_all
        or gdn_fallback_safe
        or bool(gdn_native_fallback_modes & {"prefill", "prefill_only"})
        or _xpu_gdn_truthy_env("VLLM_XPU_GDN_NATIVE_PREFILL_FALLBACK")
    )
    gdn_prefill_recurrent_fallback = (
        current_platform.is_xpu()
        and os.environ.get(
            "VLLM_XPU_GDN_PREFILL_RECURRENT_FALLBACK", "1"
        ).strip().lower()
        not in ("0", "false", "no", "off")
    )

    if attn_metadata_raw is None:
        if gdn_prefill_fallback_requested and not gdn_prefill_recurrent_fallback:
            mixed_qkv, z_generic, b, a = unpack_projected_states()
            z.copy_(z_generic)
            self._forward_core(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
            )
        return

    assert isinstance(attn_metadata_raw, dict)
    attn_metadata = attn_metadata_raw[self.prefix]
    assert isinstance(attn_metadata, GDNAttentionMetadata)
    if attn_metadata.num_tree_nodes > 0:
        # Keep DDTree dispatch inside this registered graph-splitting op.
        # Branching in the compiled model body specializes the backbone on
        # whichever metadata happened to be present during its first trace,
        # causing captured decode to replay the ordinary linear spec kernel.
        from vllm.model_executor.layers.mamba.mamba_utils import (
            is_conv_state_dim_first,
        )

        tree_token_indices = attn_metadata.tree_token_indices
        tree_state_indices = attn_metadata.tree_state_indices
        tree_source_state_indices = attn_metadata.tree_source_state_indices
        if (
            tree_token_indices is None
            or tree_state_indices is None
            or tree_source_state_indices is None
        ):
            raise RuntimeError("DDTree GDN metadata is missing native index tables")
        conv_state = (
            self.kv_cache[0].transpose(-1, -2)
            if is_conv_state_dim_first()
            else self.kv_cache[0]
        )
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        diag_sync = (
            os.environ.get("VLLM_XPU_DDTREE_GDN_DIAG_SYNC", "0") == "1"
            and not torch.xpu.is_current_stream_capturing()
        )
        if diag_sync:
            torch.xpu.synchronize()
            logger.warning(
                "DDTree GDN diagnostic: prefix=%s qkvz=%s/%s ba=%s/%s "
                "conv=%s/%s ssm=%s/%s tokens=%s states=%s sources=%s "
                "nodes=%s actual=%s",
                self.prefix,
                tuple(projected_states_qkvz.shape),
                projected_states_qkvz.dtype,
                tuple(projected_states_ba.shape),
                projected_states_ba.dtype,
                tuple(conv_state.shape),
                tuple(conv_state.stride()),
                tuple(self.kv_cache[1].shape),
                tuple(self.kv_cache[1].stride()),
                tree_token_indices.detach().cpu().tolist(),
                tree_state_indices.detach().cpu().tolist(),
                tree_source_state_indices.detach().cpu().tolist(),
                attn_metadata.num_tree_nodes,
                attn_metadata.num_actual_tokens,
            )
        torch.ops._xpu_C.gdn_attention_tree_indexed_decode(
            core_attn_out,
            z,
            projected_states_qkvz,
            projected_states_ba,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            conv_state,
            self.kv_cache[1],
            conv_weights,
            self.conv1d.bias,
            self.activation,
            self.A_log,
            self.dt_bias,
            tree_token_indices,
            tree_state_indices,
            tree_source_state_indices,
            attn_metadata.num_tree_nodes,
            attn_metadata.num_actual_tokens,
            self.tp_size,
            True,
        )
        if diag_sync:
            torch.xpu.synchronize()
        return
    initial_decode_fallback_steps = _xpu_gdn_trace_int_env(
        "VLLM_XPU_GDN_NATIVE_FALLBACK_INITIAL_DECODE_STEPS", 0
    )
    decode_without_spec = (
        attn_metadata.spec_sequence_masks is None  # type: ignore[attr-defined]
        and attn_metadata.num_prefills == 0  # type: ignore[attr-defined]
        and attn_metadata.num_decodes > 0  # type: ignore[attr-defined]
    )
    prefill_without_spec = (
        attn_metadata.spec_sequence_masks is None  # type: ignore[attr-defined]
        and attn_metadata.num_prefills > 0  # type: ignore[attr-defined]
    )
    initial_decode_fallback = False
    if (
        initial_decode_fallback_steps > 0
        and decode_without_spec
    ):
        try:
            extra = getattr(forward_context, "additional_kwargs", {}) or {}
            prompt_tokens = extra.get("xpu_num_prompt_tokens") or []
            computed_tokens = extra.get("xpu_num_computed_tokens") or []
            for prompt_count, computed_count in zip(prompt_tokens, computed_tokens):
                decode_index = int(computed_count) - int(prompt_count)
                if 0 <= decode_index < initial_decode_fallback_steps:
                    initial_decode_fallback = True
                    break
        except Exception:
            logger.exception("Failed to inspect initial GDN decode fallback state")
    decode_only_fallback = (
        (
            gdn_fallback_all
            or gdn_fallback_safe
            or bool(gdn_native_fallback_modes & {"decode", "decode_only"})
        )
        and decode_without_spec
    )
    prefill_fallback = (
        gdn_prefill_fallback_requested
        and prefill_without_spec
    )
    decode_layer_fallback = (
        decode_without_spec and _xpu_gdn_decode_layer_fallback_enabled(self.prefix)
    )
    trace_enabled, trace_context = _xpu_gdn_trace_enabled(
        forward_context, self.prefix, attn_metadata
    )
    if trace_enabled and (
        gdn_fallback_all
        or decode_only_fallback
        or prefill_fallback
        or initial_decode_fallback
        or decode_layer_fallback
    ):
        trace_state_indices = attn_metadata.non_spec_state_indices_tensor  # type: ignore[attr-defined]
        if trace_state_indices is not None:
            trace_state_indices = trace_state_indices.contiguous()
        _xpu_gdn_trace_write(
            stage="pre_fallback_core",
            trace_context=trace_context,
            layer_name=self.prefix,
            attn_metadata=attn_metadata,
            core_attn_out=core_attn_out,
            z=z,
            projected_states_qkvz=projected_states_qkvz,
            projected_states_ba=projected_states_ba,
            conv_state=self.kv_cache[0],
            ssm_state=self.kv_cache[1],
            non_spec_state_indices_tensor=trace_state_indices,
        )
    if (
        gdn_fallback_all
        or decode_only_fallback
        or prefill_fallback
        or initial_decode_fallback
        or decode_layer_fallback
    ):
        mixed_qkv, z_generic, b, a = unpack_projected_states()
        z.copy_(z_generic)
        self._forward_core(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_attn_out,
        )
        if prefill_without_spec:
            try:
                _xpu_gdn_mirror_prefill_spec_state_native(
                    conv_state=self.kv_cache[0],
                    ssm_state=self.kv_cache[1],
                    state_indices=getattr(
                        attn_metadata,
                        "prefill_mirror_state_indices_tensor",
                        None,
                    ),
                )
            except Exception:
                logger.exception(
                    "Failed to mirror fallback XPU GDN prefill state")
        return

    native_spec_decode_disabled = (
        os.environ.get("VLLM_XPU_GDN_NATIVE_SPEC_DECODE", "1")
        .strip()
        .lower()
        in ("0", "false", "no", "off")
        or _xpu_gdn_truthy_env("VLLM_XPU_GDN_REPLAYSSM_SPEC")
    )
    native_spec_decode_serial = _xpu_gdn_truthy_env(
        "VLLM_XPU_GDN_NATIVE_SPEC_DECODE_SERIAL"
    ) or _xpu_gdn_spec_serial_layer_enabled(self.prefix)
    native_spec_decode = (
        attn_metadata.spec_sequence_masks is not None  # type: ignore[attr-defined]
        and attn_metadata.num_prefills == 0  # type: ignore[attr-defined]
        and not native_spec_decode_disabled
        and not native_spec_decode_serial
    )
    if (
        attn_metadata.spec_sequence_masks is not None  # type: ignore[attr-defined]
        and not native_spec_decode
        and not native_spec_decode_serial
    ):
        mixed_qkv, z_generic, b, a = unpack_projected_states()
        z.copy_(z_generic)
        self._forward_core(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_attn_out,
        )
        return

    conv_weights = self.conv1d.weight.view(
        self.conv1d.weight.size(0), self.conv1d.weight.size(2)
    )

    non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # type: ignore[attr-defined]
    if non_spec_state_indices_tensor is not None:
        non_spec_state_indices_tensor = non_spec_state_indices_tensor.contiguous()

    non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc  # type: ignore[attr-defined]
    if non_spec_query_start_loc is not None:
        non_spec_query_start_loc = non_spec_query_start_loc.contiguous()

    conv_state = self.kv_cache[0]
    ssm_state = self.kv_cache[1]

    def run_native_decode(
        *,
        token_indices: torch.Tensor,
        state_indices: torch.Tensor,
        out_indices: torch.Tensor,
        write_outputs: bool = True,
    ) -> None:
        num_rows = int(token_indices.numel())
        if num_rows <= 0:
            return
        token_indices = token_indices.to(torch.long)
        state_indices = state_indices.to(torch.int32).contiguous()
        out_indices = out_indices.to(torch.long)
        query_start_loc = torch.arange(
            0,
            num_rows + 1,
            dtype=torch.int32,
            device=projected_states_qkvz.device,
        )
        temp_core = torch.empty(
            (num_rows, core_attn_out.size(1), core_attn_out.size(2)),
            dtype=core_attn_out.dtype,
            device=core_attn_out.device,
        )
        temp_z = torch.empty_like(temp_core)
        torch.ops._xpu_C.gdn_attention(
            temp_core,
            temp_z,
            projected_states_qkvz.index_select(0, token_indices).contiguous(),
            projected_states_ba.index_select(0, token_indices).contiguous(),
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            conv_state=conv_state,
            ssm_state=ssm_state,
            conv_weights=conv_weights,
            conv_bias=self.conv1d.bias,
            activation=self.activation,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_prefills=0,
            num_decodes=num_rows,
            has_initial_state=None,
            non_spec_query_start_loc=query_start_loc,
            non_spec_state_indices_tensor=state_indices,
            num_actual_tokens=num_rows,
            tp_size=self.tp_size,
            reorder_input=not self.gqa_interleaved_layout,
        )
        if write_outputs:
            core_attn_out.index_copy_(0, out_indices, temp_core)
            z.index_copy_(0, out_indices, temp_z)

    if native_spec_decode:
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # type: ignore[attr-defined]
        spec_query_start_loc = attn_metadata.spec_query_start_loc  # type: ignore[attr-defined]
        spec_token_indx = attn_metadata.spec_token_indx  # type: ignore[attr-defined]
        if (
            spec_state_indices_tensor is None
            or spec_query_start_loc is None
            or spec_token_indx is None
        ):
            mixed_qkv, z_generic, b, a = unpack_projected_states()
            z.copy_(z_generic)
            self._forward_core(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
            )
            return

        num_spec_decodes = int(attn_metadata.num_spec_decodes)  # type: ignore[attr-defined]
        if num_spec_decodes > 0 and int(spec_token_indx.numel()) > 0:
            num_accepted_tokens = getattr(
                attn_metadata, "num_accepted_tokens", None)
            if num_accepted_tokens is not None:
                num_accepted_tokens = num_accepted_tokens.contiguous()
            from vllm.model_executor import xpu_m4_m1_oracle

            gdn_oracle = (
                xpu_m4_m1_oracle.component_enabled("gdn")
                and num_spec_decodes == 1
                and int(spec_token_indx.numel()) == 4
                and int(spec_state_indices_tensor.size(1)) == 4
            )
            shadow_conv_state = None
            shadow_ssm_state = None
            shadow_state_index = None
            shadow_query_start = None
            if gdn_oracle:
                active_state_table = spec_state_indices_tensor.narrow(0, 0, 1)
                if num_accepted_tokens is None:
                    accepted_col = torch.zeros(
                        (1, 1),
                        dtype=torch.long,
                        device=active_state_table.device,
                    )
                else:
                    accepted_col = (
                        num_accepted_tokens[:1]
                        .to(torch.long)
                        .sub(1)
                        .clamp(0, 3)
                        .reshape(1, 1)
                    )
                accepted_state_index = active_state_table.gather(
                    1, accepted_col
                ).reshape(1).to(torch.long)
                # Snapshot exactly the live state consumed by verifier row 0.
                # These are ordered device copies; there is no host wait.
                shadow_conv_state = conv_state.index_select(
                    0, accepted_state_index
                ).clone()
                shadow_ssm_state = ssm_state.index_select(
                    0, accepted_state_index
                ).clone()
                shadow_state_index = torch.zeros(
                    (1,),
                    dtype=torch.int32,
                    device=projected_states_qkvz.device,
                )
                shadow_query_start = torch.tensor(
                    [0, 1],
                    dtype=torch.int32,
                    device=projected_states_qkvz.device,
                )
            if _xpu_gdn_truthy_env(
                "VLLM_XPU_GDN_NATIVE_SPEC_METADATA_SNAPSHOT"
            ):
                # Diagnostic isolation for endpoint-only state corruption.
                # A contiguous one-request metadata view may still alias a
                # live builder buffer.  Clone every device input and drain the
                # current stream before handing it to the raw SYCL op so this
                # arm cannot observe later metadata reuse or an incomplete
                # asynchronous producer.
                spec_query_start_loc = spec_query_start_loc.clone()
                spec_state_indices_tensor = spec_state_indices_tensor.clone()
                spec_token_indx = spec_token_indx.clone()
                if num_accepted_tokens is not None:
                    num_accepted_tokens = num_accepted_tokens.clone()
                torch.xpu.synchronize()
                logger.warning_once(
                    "VLLM_XPU_GDN_NATIVE_SPEC_METADATA_SNAPSHOT reached"
                )
            torch.ops._xpu_C.gdn_attention_spec_decode(
                core_attn_out,
                z,
                projected_states_qkvz,
                projected_states_ba,
                self.num_k_heads,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                conv_state=conv_state,
                ssm_state=ssm_state,
                conv_weights=conv_weights,
                conv_bias=self.conv1d.bias,
                activation=self.activation,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                spec_query_start_loc=spec_query_start_loc.contiguous(),
                spec_state_indices_tensor=spec_state_indices_tensor.contiguous(),
                spec_token_indices=spec_token_indx.contiguous(),
                num_accepted_tokens=num_accepted_tokens,
                num_spec_decodes=num_spec_decodes,
                num_actual_tokens=attn_metadata.num_actual_tokens,  # type: ignore[attr-defined]
                tp_size=self.tp_size,
                reorder_input=not self.gqa_interleaved_layout,
            )
            if gdn_oracle:
                assert shadow_conv_state is not None
                assert shadow_ssm_state is not None
                assert shadow_state_index is not None
                assert shadow_query_start is not None
                shadow_core_rows = []
                shadow_z_rows = []
                shadow_conv_rows = []
                shadow_ssm_rows = []
                for spec_pos in range(4):
                    token_index = spec_token_indx.narrow(0, spec_pos, 1).to(
                        torch.long
                    )
                    row_qkvz = projected_states_qkvz.index_select(
                        0, token_index
                    ).contiguous()
                    row_ba = projected_states_ba.index_select(
                        0, token_index
                    ).contiguous()
                    row_core = torch.empty(
                        (1, core_attn_out.size(1), core_attn_out.size(2)),
                        dtype=core_attn_out.dtype,
                        device=core_attn_out.device,
                    )
                    row_z = torch.empty_like(row_core)
                    torch.ops._xpu_C.gdn_attention(
                        row_core,
                        row_z,
                        row_qkvz,
                        row_ba,
                        self.num_k_heads,
                        self.num_v_heads,
                        self.head_k_dim,
                        self.head_v_dim,
                        conv_state=shadow_conv_state,
                        ssm_state=shadow_ssm_state,
                        conv_weights=conv_weights,
                        conv_bias=self.conv1d.bias,
                        activation=self.activation,
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        num_prefills=0,
                        num_decodes=1,
                        has_initial_state=None,
                        non_spec_query_start_loc=shadow_query_start,
                        non_spec_state_indices_tensor=shadow_state_index,
                        num_actual_tokens=1,
                        tp_size=self.tp_size,
                        reorder_input=not self.gqa_interleaved_layout,
                    )
                    shadow_core_rows.append(row_core)
                    shadow_z_rows.append(row_z)
                    shadow_conv_rows.append(
                        shadow_conv_state[
                            :, : conv_weights.size(1) - 1
                        ].clone()
                    )
                    shadow_ssm_rows.append(shadow_ssm_state.clone())

                active_tokens = spec_token_indx.to(torch.long)
                active_state_indices = spec_state_indices_tensor.narrow(
                    0, 0, 1
                ).reshape(-1).to(torch.long)
                prefix = f"{self.prefix}.gdn_live"
                xpu_m4_m1_oracle.record(
                    f"{prefix}.core",
                    core_attn_out.index_select(0, active_tokens),
                    torch.cat(shadow_core_rows, dim=0),
                )
                xpu_m4_m1_oracle.record(
                    f"{prefix}.z",
                    z.index_select(0, active_tokens),
                    torch.cat(shadow_z_rows, dim=0),
                )
                xpu_m4_m1_oracle.record(
                    f"{prefix}.conv_history",
                    conv_state.index_select(0, active_state_indices)[
                        :, : conv_weights.size(1) - 1
                    ],
                    torch.cat(shadow_conv_rows, dim=0),
                )
                xpu_m4_m1_oracle.record(
                    f"{prefix}.ssm_state",
                    ssm_state.index_select(0, active_state_indices),
                    torch.cat(shadow_ssm_rows, dim=0),
                )
            if (
                _xpu_gdn_truthy_env(
                    "VLLM_XPU_GDN_SYNC_AFTER_NATIVE_SPEC_DECODE")
                or _xpu_gdn_layer_list_match(
                    self.prefix,
                    "VLLM_XPU_GDN_SYNC_AFTER_NATIVE_SPEC_DECODE_LAYERS",
                )
            ):
                logger.info(
                    "Synchronizing after native XPU GDN spec decode for %s",
                    self.prefix,
                )
                try:
                    torch.xpu.synchronize()
                except Exception as exc:
                    raise RuntimeError(
                        "XPU sync failed after native GDN spec decode for "
                        f"{self.prefix}") from exc

        if (
            attn_metadata.num_decodes > 0  # type: ignore[attr-defined]
            and non_spec_state_indices_tensor is not None
            and non_spec_query_start_loc is not None
            and attn_metadata.non_spec_token_indx is not None  # type: ignore[attr-defined]
        ):
            non_spec_count = int(attn_metadata.num_decodes)  # type: ignore[attr-defined]
            non_spec_token_indx = attn_metadata.non_spec_token_indx  # type: ignore[attr-defined]
            _xpu_gdn_promote_running_state_native(
                conv_state=conv_state,
                ssm_state=ssm_state,
                dest_indices=non_spec_state_indices_tensor,
                source_indices=getattr(
                    attn_metadata, "running_state_source_indices_tensor", None),
                num_tokens=non_spec_count,
            )
            run_native_decode(
                token_indices=non_spec_token_indx[:non_spec_count],
                state_indices=non_spec_state_indices_tensor[:non_spec_count],
                out_indices=non_spec_token_indx[:non_spec_count],
            )

        if trace_enabled:
            _xpu_gdn_trace_write(
                stage="post_native_spec_decode",
                trace_context=trace_context,
                layer_name=self.prefix,
                attn_metadata=attn_metadata,
                core_attn_out=core_attn_out,
                z=z,
                projected_states_qkvz=projected_states_qkvz,
                projected_states_ba=projected_states_ba,
                conv_state=conv_state,
                ssm_state=ssm_state,
                non_spec_state_indices_tensor=spec_state_indices_tensor,
            )
        return

    if (
        (
            native_spec_decode_serial
            or _xpu_gdn_truthy_env("VLLM_XPU_GDN_NATIVE_SPEC_DECODE")
        )
        and attn_metadata.spec_sequence_masks is not None  # type: ignore[attr-defined]
        and attn_metadata.num_prefills == 0  # type: ignore[attr-defined]
    ):
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # type: ignore[attr-defined]
        spec_query_start_loc = attn_metadata.spec_query_start_loc  # type: ignore[attr-defined]
        spec_token_indx = attn_metadata.spec_token_indx  # type: ignore[attr-defined]
        if (
            spec_state_indices_tensor is None
            or spec_query_start_loc is None
            or spec_token_indx is None
        ):
            mixed_qkv, z_generic, b, a = unpack_projected_states()
            z.copy_(z_generic)
            self._forward_core(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
            )
            return

        num_spec_decodes = int(attn_metadata.num_spec_decodes)  # type: ignore[attr-defined]
        max_query_len = int(spec_state_indices_tensor.size(1))
        if num_spec_decodes > 0 and max_query_len > 0:
            spec_state_indices_tensor = spec_state_indices_tensor.contiguous()
            spec_token_count = int(spec_token_indx.numel())
            # Draft-only verifier rows can carry fewer scheduled token rows than
            # the speculative state table has columns. The state table still has
            # num_spec + 1 entries, but only the scheduled token rows may be used
            # to index projected_states/core outputs.
            spec_loop_len = min(
                max_query_len,
                max(1, (spec_token_count + num_spec_decodes - 1)
                    // num_spec_decodes),
            )
            query_starts = spec_query_start_loc[:num_spec_decodes].to(
                torch.long)
            initial_state_indices = spec_state_indices_tensor[
                :num_spec_decodes, 0]
            single_state_slot = _xpu_gdn_truthy_env(
                "VLLM_XPU_GDN_NATIVE_SPEC_SINGLE_STATE_SLOT")
            use_prefill_sequence = _xpu_gdn_truthy_env(
                "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_SEQUENCE")
            if native_spec_decode_serial and not use_prefill_sequence:
                # Match gdn_attention_spec_decode's accepted-state contract.
                # num_accepted_tokens belongs to the previous verifier row;
                # its accepted state is stored in column count - 1. Promote
                # that state into the running column before row 0 overwrites
                # it. Without this step, a full accept leaves column 0 stale
                # and the next verifier repeats the prior target token.
                num_accepted_tokens = getattr(
                    attn_metadata, "num_accepted_tokens", None)
                if num_accepted_tokens is not None:
                    accepted_offsets = torch.clamp(
                        num_accepted_tokens[:num_spec_decodes].to(torch.long)
                        - 1,
                        min=0,
                        max=spec_loop_len - 1,
                    )
                    accepted_state_indices = spec_state_indices_tensor[
                        :num_spec_decodes
                    ].gather(1, accepted_offsets.unsqueeze(1)).squeeze(1)
                    _xpu_gdn_promote_running_state_native(
                        conv_state=conv_state,
                        ssm_state=ssm_state,
                        dest_indices=initial_state_indices,
                        source_indices=accepted_state_indices,
                        num_tokens=num_spec_decodes,
                    )
            replay_exact_serial_state = False
            exact_serial_state_offset_plus_one = False
            if use_prefill_sequence:
                spec_token_count = min(
                    spec_token_count,
                    int(spec_query_start_loc[num_spec_decodes].item()))
                token_indices = spec_token_indx[:spec_token_count].to(torch.long)
                replay_decode_state = _xpu_gdn_truthy_env(
                    "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_OUTPUT_DECODE_STATE")
                replay_state_columns = _xpu_gdn_truthy_env(
                    "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_OUTPUT_REPLAY_COLUMNS")
                replay_state_prefixes = _xpu_gdn_truthy_env(
                    "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_OUTPUT_REPLAY_PREFIXES")
                replay_partial_prefix = _xpu_gdn_truthy_env(
                    "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_REPLAY_PARTIAL_PREFIX")
                replay_exact_serial_state = _xpu_gdn_truthy_env(
                    "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_REPLAY_EXACT_SERIAL_STATE")
                exact_serial_state_offset_plus_one = (
                    replay_exact_serial_state
                    and _xpu_gdn_truthy_env(
                        "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_EXACT_STATE_OFFSET_PLUS_ONE")
                    and spec_state_indices_tensor.size(1) > spec_loop_len
                )
                initial_state_long = initial_state_indices.to(torch.long)
                use_backup_state_column = (
                    _xpu_gdn_truthy_env(
                        "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_BACKUP_STATE_COLUMN")
                    and spec_state_indices_tensor.size(1) > spec_loop_len
                )
                backup_state_indices = None
                if use_backup_state_column:
                    backup_state_indices = spec_state_indices_tensor[
                        :num_spec_decodes, spec_loop_len]
                if _xpu_gdn_truthy_env(
                        "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_PREPROMOTE"):
                    num_accepted_tokens = getattr(
                        attn_metadata, "num_accepted_tokens", None)
                    if num_accepted_tokens is not None:
                        promote_offset_base = num_accepted_tokens[
                            :num_spec_decodes].to(torch.long)
                        promote_running_offset_plus_one = (
                            _xpu_gdn_truthy_env(
                                "VLLM_XPU_GDN_SPEC_PROMOTE_RUNNING_OFFSET_PLUS_ONE"
                            )
                            or _xpu_gdn_truthy_env(
                                "VLLM_XPU_GDN_SPEC_STATE_OFFSET_PLUS_ONE")
                        )
                        if not promote_running_offset_plus_one:
                            promote_offset_base = promote_offset_base - 1
                        if (
                            use_backup_state_column
                            and backup_state_indices is not None
                        ):
                            promote_offset_base = torch.where(
                                num_accepted_tokens[:num_spec_decodes].to(
                                    torch.long) <= 0,
                                torch.full_like(
                                    promote_offset_base, spec_loop_len),
                                promote_offset_base,
                            )
                        promote_offsets = torch.clamp(
                            promote_offset_base,
                            min=0,
                            max=(
                                spec_loop_len
                                if use_backup_state_column
                                else spec_loop_len - 1),
                        )
                        promote_source_indices = spec_state_indices_tensor[
                            :num_spec_decodes
                        ].gather(1, promote_offsets.unsqueeze(1)).squeeze(1)
                        _xpu_gdn_promote_running_state_native(
                            conv_state=conv_state,
                            ssm_state=ssm_state,
                            dest_indices=initial_state_indices,
                            source_indices=promote_source_indices,
                            num_tokens=num_spec_decodes,
                        )
                prefill_state_indices = (
                    backup_state_indices
                    if (
                        use_backup_state_column
                        and backup_state_indices is not None)
                    else initial_state_indices)
                if (
                    use_backup_state_column
                    and backup_state_indices is not None
                ):
                    # Preserve the current running state in the spare
                    # speculative column before the native prefill kernel
                    # mutates its state row. The replay below fills columns
                    # 0..k-1 with accepted-token states; column k remains the
                    # full-reject/base-state recovery source.
                    _xpu_gdn_copy_state_rows_native(
                        conv_state=conv_state,
                        ssm_state=ssm_state,
                        dest_indices=backup_state_indices,
                        src_indices=initial_state_indices,
                    )
                save_initial_state = (
                    replay_decode_state
                    or replay_partial_prefix
                    or replay_exact_serial_state)
                if save_initial_state:
                    initial_conv_state = conv_state.index_select(
                        0, initial_state_long).clone()
                    initial_ssm_state = ssm_state.index_select(
                        0, initial_state_long).clone()
                temp_core = torch.empty(
                    (
                        spec_token_count,
                        core_attn_out.size(1),
                        core_attn_out.size(2),
                    ),
                    dtype=core_attn_out.dtype,
                    device=core_attn_out.device,
                )
                temp_z = torch.empty_like(temp_core)
                has_initial_state = torch.ones(
                    (num_spec_decodes,),
                    dtype=torch.bool,
                    device=projected_states_qkvz.device,
                )
                torch.ops._xpu_C.gdn_attention(
                    temp_core,
                    temp_z,
                    projected_states_qkvz.index_select(
                        0, token_indices).contiguous(),
                    projected_states_ba.index_select(
                        0, token_indices).contiguous(),
                    self.num_k_heads,
                    self.num_v_heads,
                    self.head_k_dim,
                    self.head_v_dim,
                    conv_state=conv_state,
                    ssm_state=ssm_state,
                    conv_weights=conv_weights,
                    conv_bias=self.conv1d.bias,
                    activation=self.activation,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    num_prefills=num_spec_decodes,
                    num_decodes=0,
                    has_initial_state=has_initial_state,
                    non_spec_query_start_loc=spec_query_start_loc[
                        : num_spec_decodes + 1
                    ].contiguous(),
                    non_spec_state_indices_tensor=prefill_state_indices.to(
                        torch.int32).contiguous(),
                    num_actual_tokens=spec_token_count,
                    tp_size=self.tp_size,
                    reorder_input=not self.gqa_interleaved_layout,
                )
                core_attn_out.index_copy_(0, token_indices, temp_core)
                z.index_copy_(0, token_indices, temp_z)
                final_state_indices = spec_state_indices_tensor[
                    :num_spec_decodes, spec_loop_len - 1]
                if replay_decode_state:
                    conv_state.index_copy_(0, initial_state_long,
                                           initial_conv_state)
                    ssm_state.index_copy_(0, initial_state_long,
                                          initial_ssm_state)
                    if replay_state_columns:
                        if replay_state_prefixes:
                            # The full native prefill-sequence call emits the
                            # right verifier logits, but it leaves only the
                            # final sequence state. Rebuild each speculative
                            # state column from the original running state with
                            # native prefill prefixes so scheduler promotion can
                            # preserve the one-token-behind transaction.
                            for spec_pos in range(spec_loop_len - 1, -1, -1):
                                state_indices = spec_state_indices_tensor[
                                    :num_spec_decodes, spec_pos
                                ]
                                conv_state.index_copy_(
                                    0, initial_state_long, initial_conv_state)
                                ssm_state.index_copy_(
                                    0, initial_state_long, initial_ssm_state)
                                _xpu_gdn_copy_state_rows_native(
                                    conv_state=conv_state,
                                    ssm_state=ssm_state,
                                    dest_indices=state_indices,
                                    src_indices=initial_state_indices,
                                )
                                prefix_len = spec_pos + 1
                                prefix_offsets = torch.arange(
                                    prefix_len,
                                    dtype=torch.long,
                                    device=projected_states_qkvz.device,
                                )
                                prefix_token_indices = (
                                    query_starts.unsqueeze(1)
                                    + prefix_offsets.unsqueeze(0)
                                ).reshape(-1)
                                prefix_input_indices = spec_token_indx.index_select(
                                    0, prefix_token_indices)
                                prefix_count = int(prefix_input_indices.numel())
                                prefix_core = torch.empty(
                                    (
                                        prefix_count,
                                        core_attn_out.size(1),
                                        core_attn_out.size(2),
                                    ),
                                    dtype=core_attn_out.dtype,
                                    device=core_attn_out.device,
                                )
                                prefix_z = torch.empty_like(prefix_core)
                                prefix_query_start_loc = torch.arange(
                                    0,
                                    (num_spec_decodes + 1) * prefix_len,
                                    prefix_len,
                                    dtype=torch.int32,
                                    device=projected_states_qkvz.device,
                                )
                                prefix_has_initial_state = torch.ones(
                                    (num_spec_decodes,),
                                    dtype=torch.bool,
                                    device=projected_states_qkvz.device,
                                )
                                torch.ops._xpu_C.gdn_attention(
                                    prefix_core,
                                    prefix_z,
                                    projected_states_qkvz.index_select(
                                        0, prefix_input_indices).contiguous(),
                                    projected_states_ba.index_select(
                                        0, prefix_input_indices).contiguous(),
                                    self.num_k_heads,
                                    self.num_v_heads,
                                    self.head_k_dim,
                                    self.head_v_dim,
                                    conv_state=conv_state,
                                    ssm_state=ssm_state,
                                    conv_weights=conv_weights,
                                    conv_bias=self.conv1d.bias,
                                    activation=self.activation,
                                    A_log=self.A_log,
                                    dt_bias=self.dt_bias,
                                    num_prefills=num_spec_decodes,
                                    num_decodes=0,
                                    has_initial_state=prefix_has_initial_state,
                                    non_spec_query_start_loc=(
                                        prefix_query_start_loc),
                                    non_spec_state_indices_tensor=(
                                        state_indices.to(torch.int32)
                                        .contiguous()),
                                    num_actual_tokens=prefix_count,
                                    tp_size=self.tp_size,
                                    reorder_input=not self.gqa_interleaved_layout,
                                )
                        else:
                            for spec_pos in range(spec_loop_len):
                                state_indices = spec_state_indices_tensor[
                                    :num_spec_decodes, spec_pos
                                ]
                                if spec_pos == 0:
                                    _xpu_gdn_copy_state_rows_native(
                                        conv_state=conv_state,
                                        ssm_state=ssm_state,
                                        dest_indices=state_indices,
                                        src_indices=(
                                            backup_state_indices
                                            if (
                                                use_backup_state_column
                                                and backup_state_indices
                                                is not None)
                                            else initial_state_indices),
                                    )
                                else:
                                    prev_state_indices = spec_state_indices_tensor[
                                        :num_spec_decodes, spec_pos - 1
                                    ]
                                    _xpu_gdn_copy_state_rows_native(
                                        conv_state=conv_state,
                                        ssm_state=ssm_state,
                                        dest_indices=state_indices,
                                        src_indices=prev_state_indices,
                                    )
                                replay_token_indices = query_starts + spec_pos
                                replay_input_indices = spec_token_indx.index_select(
                                    0, replay_token_indices)
                                run_native_decode(
                                    token_indices=replay_input_indices,
                                    state_indices=state_indices,
                                    out_indices=replay_input_indices,
                                    write_outputs=False,
                                )
                    else:
                        for spec_pos in range(spec_loop_len):
                            replay_token_indices = query_starts + spec_pos
                            replay_input_indices = spec_token_indx.index_select(
                                0, replay_token_indices)
                            run_native_decode(
                                token_indices=replay_input_indices,
                                state_indices=prefill_state_indices,
                                out_indices=replay_input_indices,
                                write_outputs=False,
                            )
                if replay_partial_prefix:
                    num_accepted_tokens = getattr(
                        attn_metadata, "num_accepted_tokens", None)
                    if num_accepted_tokens is not None:
                        accepted_counts = torch.clamp(
                            num_accepted_tokens[:num_spec_decodes].to(
                                torch.long),
                            min=0,
                            max=spec_loop_len,
                        )
                        partial_mask = (
                            (accepted_counts > 0)
                            & (accepted_counts < spec_loop_len)
                        )
                        if torch.any(partial_mask):
                            partial_rows = torch.nonzero(
                                partial_mask, as_tuple=False).reshape(-1)
                            partial_state_indices = initial_state_indices.index_select(
                                0, partial_rows).to(torch.long)
                            conv_state.index_copy_(
                                0,
                                partial_state_indices,
                                initial_conv_state.index_select(
                                    0, partial_rows),
                            )
                            ssm_state.index_copy_(
                                0,
                                partial_state_indices,
                                initial_ssm_state.index_select(
                                    0, partial_rows),
                            )
                            partial_counts = accepted_counts.index_select(
                                0, partial_rows)
                            max_partial = int(partial_counts.max().item())
                            for spec_pos in range(max_partial):
                                active_local = torch.nonzero(
                                    partial_counts > spec_pos,
                                    as_tuple=False,
                                ).reshape(-1)
                                if int(active_local.numel()) <= 0:
                                    continue
                                active_rows = partial_rows.index_select(
                                    0, active_local)
                                replay_token_indices = (
                                    query_starts.index_select(0, active_rows)
                                    + spec_pos
                                )
                                replay_input_indices = spec_token_indx.index_select(
                                    0, replay_token_indices)
                                replay_state_indices = initial_state_indices.index_select(
                                    0, active_rows)
                                run_native_decode(
                                    token_indices=replay_input_indices,
                                    state_indices=replay_state_indices,
                                    out_indices=replay_input_indices,
                                    write_outputs=False,
                                )
                if not replay_state_columns and not replay_exact_serial_state:
                    _xpu_gdn_copy_state_rows_native(
                        conv_state=conv_state,
                        ssm_state=ssm_state,
                        dest_indices=final_state_indices,
                        src_indices=prefill_state_indices,
                    )
            else:
                for spec_pos in range(spec_loop_len):
                    state_indices = spec_state_indices_tensor[
                        :num_spec_decodes, spec_pos
                    ]
                    work_state_indices = (
                        initial_state_indices
                        if single_state_slot else state_indices)
                    if not single_state_slot:
                        if spec_pos == 0:
                            _xpu_gdn_copy_state_rows_native(
                                conv_state=conv_state,
                                ssm_state=ssm_state,
                                dest_indices=state_indices,
                                src_indices=initial_state_indices,
                            )
                        else:
                            prev_state_indices = spec_state_indices_tensor[
                                :num_spec_decodes, spec_pos - 1
                            ]
                            _xpu_gdn_copy_state_rows_native(
                                conv_state=conv_state,
                                ssm_state=ssm_state,
                                dest_indices=state_indices,
                                src_indices=prev_state_indices,
                            )
                    token_indices = query_starts + spec_pos
                    input_indices = spec_token_indx.index_select(
                        0, token_indices)
                    run_native_decode(
                        token_indices=input_indices,
                        state_indices=work_state_indices,
                        out_indices=input_indices,
                    )
                    if _xpu_gdn_truthy_env(
                            "VLLM_XPU_GDN_NATIVE_SPEC_SYNC_STEPS"):
                        try:
                            torch.xpu.synchronize()
                        except Exception:
                            logger.exception(
                                "Failed to synchronize native XPU GDN spec step")
                    if single_state_slot and spec_pos > 0:
                        _xpu_gdn_copy_state_rows_native(
                            conv_state=conv_state,
                            ssm_state=ssm_state,
                            dest_indices=state_indices,
                            src_indices=work_state_indices,
                        )

            if _xpu_gdn_truthy_env(
                    "VLLM_XPU_GDN_SPEC_PROMOTE_RUNNING_AFTER_SPEC"):
                num_accepted_tokens = getattr(
                    attn_metadata, "num_accepted_tokens", None)
                skip_native_final_promote = _xpu_gdn_truthy_env(
                    "VLLM_XPU_GDN_NATIVE_SPEC_SKIP_FINAL_PROMOTE")
                if num_accepted_tokens is not None and not skip_native_final_promote:
                    promote_accepted_counts = num_accepted_tokens[
                        :num_spec_decodes].to(torch.long)
                    if single_state_slot and spec_state_indices_tensor.size(1) > 1:
                        promote_source_indices = torch.where(
                            promote_accepted_counts > 0,
                            spec_state_indices_tensor[
                                :num_spec_decodes, 1].to(torch.long),
                            spec_state_indices_tensor[
                                :num_spec_decodes, 0].to(torch.long),
                        )
                    else:
                        promote_offset_base = promote_accepted_counts
                        promote_running_offset_plus_one = (
                            _xpu_gdn_truthy_env(
                                "VLLM_XPU_GDN_SPEC_PROMOTE_RUNNING_OFFSET_PLUS_ONE"
                            )
                            or _xpu_gdn_truthy_env(
                                "VLLM_XPU_GDN_SPEC_STATE_OFFSET_PLUS_ONE")
                        )
                        if not promote_running_offset_plus_one:
                            promote_offset_base = promote_offset_base - 1
                        promote_offsets = torch.clamp(
                            promote_offset_base,
                            min=0,
                            max=spec_loop_len - 1,
                        )
                        promote_source_indices = spec_state_indices_tensor[
                            :num_spec_decodes
                        ].gather(1, promote_offsets.unsqueeze(1)).squeeze(1)
                    promote_dest_indices = spec_state_indices_tensor[
                        :num_spec_decodes, 0]
                    _xpu_gdn_promote_running_state_native(
                        conv_state=conv_state,
                        ssm_state=ssm_state,
                        dest_indices=promote_dest_indices,
                        source_indices=promote_source_indices,
                        num_tokens=num_spec_decodes,
                    )

        if (
            attn_metadata.num_decodes > 0  # type: ignore[attr-defined]
            and non_spec_state_indices_tensor is not None
            and non_spec_query_start_loc is not None
            and attn_metadata.non_spec_token_indx is not None  # type: ignore[attr-defined]
        ):
            non_spec_count = int(attn_metadata.num_decodes)  # type: ignore[attr-defined]
            non_spec_token_indx = attn_metadata.non_spec_token_indx  # type: ignore[attr-defined]
            _xpu_gdn_promote_running_state_native(
                conv_state=conv_state,
                ssm_state=ssm_state,
                dest_indices=non_spec_state_indices_tensor,
                source_indices=getattr(
                    attn_metadata, "running_state_source_indices_tensor", None),
                num_tokens=non_spec_count,
            )
            run_native_decode(
                token_indices=non_spec_token_indx[:non_spec_count],
                state_indices=non_spec_state_indices_tensor[:non_spec_count],
                out_indices=non_spec_token_indx[:non_spec_count],
            )

        if replay_exact_serial_state:
            if not save_initial_state:
                raise RuntimeError(
                    "exact serial state replay requires saved state")
            skip_exact_replay_conv = _xpu_gdn_truthy_env(
                "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_EXACT_REPLAY_SKIP_CONV")
            skip_exact_replay_recurrent = _xpu_gdn_truthy_env(
                "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_EXACT_REPLAY_SKIP_RECURRENT")
            manual_exact_replay_conv = _xpu_gdn_truthy_env(
                "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_EXACT_REPLAY_MANUAL_CONV")
            trace_exact_replay_steps = _xpu_gdn_truthy_env(
                "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_EXACT_REPLAY_TRACE_STEPS")
            write_exact_replay_outputs = _xpu_gdn_truthy_env(
                "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_EXACT_REPLAY_WRITE_OUTPUTS")
            native_exact_replay_decode = _xpu_gdn_truthy_env(
                "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_EXACT_REPLAY_NATIVE_DECODE")
            conv_state.index_copy_(0, initial_state_long,
                                   initial_conv_state)
            ssm_state.index_copy_(0, initial_state_long,
                                  initial_ssm_state)
            mixed_qkv, _, b_exact, a_exact = unpack_projected_states()
            for spec_pos in range(spec_loop_len):
                state_col = (
                    spec_pos + 1
                    if exact_serial_state_offset_plus_one
                    else spec_pos)
                state_indices = spec_state_indices_tensor[
                    :num_spec_decodes, state_col
                ].to(torch.long)
                if spec_pos == 0:
                    _xpu_gdn_copy_state_rows_native(
                        conv_state=conv_state,
                        ssm_state=ssm_state,
                        dest_indices=state_indices,
                        src_indices=initial_state_indices,
                    )
                else:
                    prev_state_col = (
                        spec_pos
                        if exact_serial_state_offset_plus_one
                        else spec_pos - 1)
                    prev_state_indices = spec_state_indices_tensor[
                        :num_spec_decodes, prev_state_col
                    ]
                    _xpu_gdn_copy_state_rows_native(
                        conv_state=conv_state,
                        ssm_state=ssm_state,
                        dest_indices=state_indices,
                        src_indices=prev_state_indices,
                    )

                replay_token_indices = query_starts + spec_pos
                replay_input_indices = spec_token_indx.index_select(
                    0, replay_token_indices)
                if native_exact_replay_decode:
                    run_native_decode(
                        token_indices=replay_input_indices,
                        state_indices=state_indices,
                        out_indices=replay_input_indices,
                        write_outputs=write_exact_replay_outputs,
                    )
                    if trace_enabled and trace_exact_replay_steps:
                        _xpu_gdn_trace_write(
                            stage=f"exact_native_replay_post_step_{spec_pos}",
                            trace_context=trace_context,
                            layer_name=self.prefix,
                            attn_metadata=attn_metadata,
                            core_attn_out=core_attn_out.index_select(
                                0, replay_input_indices),
                            z=z.index_select(0, replay_input_indices),
                            projected_states_qkvz=projected_states_qkvz.index_select(
                                0, replay_input_indices),
                            projected_states_ba=projected_states_ba.index_select(
                                0, replay_input_indices),
                            conv_state=conv_state,
                            ssm_state=ssm_state,
                            non_spec_state_indices_tensor=state_indices,
                        )
                    continue
                mixed_qkv_step = mixed_qkv.index_select(
                    0, replay_input_indices)
                if manual_exact_replay_conv:
                    mixed_qkv_step = _xpu_gdn_manual_conv1d_state_update(
                        mixed_qkv_step=mixed_qkv_step,
                        conv_state=conv_state,
                        conv_weights=conv_weights,
                        conv_bias=self.conv1d.bias,
                        activation=self.activation,
                        state_indices=state_indices,
                    )
                elif not skip_exact_replay_conv:
                    mixed_qkv_step = causal_conv1d_update(
                        mixed_qkv_step,
                        conv_state,
                        conv_weights,
                        self.conv1d.bias,
                        self.activation,
                        conv_state_indices=state_indices,
                        num_accepted_tokens=None,
                        block_idx_last_scheduled_token=None,
                        initial_state_idx=None,
                        validate_data=False,
                    )
                a_step = a_exact.index_select(0, replay_input_indices)
                b_step = b_exact.index_select(0, replay_input_indices)
                if not skip_exact_replay_recurrent:
                    core_attn_out_step_3d = torch.empty(
                        (
                            num_spec_decodes,
                            self.num_v_heads // self.tp_size,
                            self.head_v_dim,
                        ),
                        dtype=core_attn_out.dtype,
                        device=core_attn_out.device,
                    )
                    fused_recurrent_gated_delta_rule_packed_decode(
                        mixed_qkv=mixed_qkv_step,
                        a=a_step,
                        b=b_step,
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        scale=self.head_k_dim**-0.5,
                        initial_state=ssm_state,
                        out=core_attn_out_step_3d.unsqueeze(1),
                        ssm_state_indices=state_indices,
                        use_qk_l2norm_in_kernel=True,
                    )
                    if write_exact_replay_outputs:
                        core_attn_out.index_copy_(
                            0,
                            replay_input_indices,
                            core_attn_out_step_3d,
                        )
                if trace_enabled and trace_exact_replay_steps:
                    _xpu_gdn_trace_write(
                        stage=f"exact_replay_post_step_{spec_pos}",
                        trace_context=trace_context,
                        layer_name=self.prefix,
                        attn_metadata=attn_metadata,
                        core_attn_out=(
                            None if skip_exact_replay_recurrent
                            else core_attn_out_step_3d),
                        z=None,
                        projected_states_qkvz=mixed_qkv_step,
                        projected_states_ba=torch.cat((b_step, a_step), dim=-1),
                        conv_state=conv_state,
                        ssm_state=ssm_state,
                        non_spec_state_indices_tensor=state_indices,
                    )

        if trace_enabled:
            _xpu_gdn_trace_write(
                stage="post_native_spec_decode",
                trace_context=trace_context,
                layer_name=self.prefix,
                attn_metadata=attn_metadata,
                core_attn_out=core_attn_out,
                z=z,
                projected_states_qkvz=projected_states_qkvz,
                projected_states_ba=projected_states_ba,
                conv_state=conv_state,
                ssm_state=ssm_state,
                non_spec_state_indices_tensor=(
                    spec_state_indices_tensor),
            )
        return

    if trace_enabled:
        _xpu_gdn_trace_write(
            stage="pre_native",
            trace_context=trace_context,
            layer_name=self.prefix,
            attn_metadata=attn_metadata,
            core_attn_out=core_attn_out,
            z=z,
            projected_states_qkvz=projected_states_qkvz,
            projected_states_ba=projected_states_ba,
            conv_state=conv_state,
            ssm_state=ssm_state,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
        )

    if decode_without_spec:
        _xpu_gdn_promote_running_state_native(
            conv_state=conv_state,
            ssm_state=ssm_state,
            dest_indices=non_spec_state_indices_tensor,
            source_indices=getattr(
                attn_metadata, "running_state_source_indices_tensor", None),
            num_tokens=int(attn_metadata.num_decodes),  # type: ignore[attr-defined]
        )
        if (
            trace_enabled
            and getattr(
                attn_metadata, "running_state_source_indices_tensor", None)
            is not None
        ):
            _xpu_gdn_trace_write(
                stage="post_native_running_state_promote",
                trace_context=trace_context,
                layer_name=self.prefix,
                attn_metadata=attn_metadata,
                core_attn_out=core_attn_out,
                z=z,
                projected_states_qkvz=projected_states_qkvz,
                projected_states_ba=projected_states_ba,
                conv_state=conv_state,
                ssm_state=ssm_state,
                non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            )

    if (
        decode_without_spec
        and (
            _xpu_gdn_truthy_env("VLLM_XPU_GDN_SYNC_BEFORE_NATIVE_DECODE")
            or _xpu_gdn_layer_list_match(
                self.prefix, "VLLM_XPU_GDN_SYNC_BEFORE_NATIVE_DECODE_LAYERS"
            )
        )
    ):
        try:
            torch.xpu.synchronize()
        except Exception:
            logger.exception("Failed to synchronize before native XPU GDN decode")

    zero_all_prefill_gdn_state = (
        os.environ.get("VLLM_XPU_ZERO_ALL_PREFILL_GDN_STATE", "0") == "1"
    )
    if (
        (
            os.environ.get("VLLM_XPU_ZERO_FRESH_GDN_STATE", "0") == "1"
            or zero_all_prefill_gdn_state
        )
        and getattr(attn_metadata, "num_prefills", 0) > 0
        and non_spec_state_indices_tensor is not None
        and (
            zero_all_prefill_gdn_state
            or getattr(attn_metadata, "has_initial_state", None) is not None
        )
    ):
        try:
            if zero_all_prefill_gdn_state:
                fresh_state_indices = non_spec_state_indices_tensor.reshape(-1)
            else:
                has_initial_state = attn_metadata.has_initial_state  # type: ignore[attr-defined]
                fresh_state_mask = ~has_initial_state
                fresh_state_indices = non_spec_state_indices_tensor[fresh_state_mask]
            conv_state[fresh_state_indices] = 0
            ssm_state[fresh_state_indices] = 0
            if trace_enabled:
                _xpu_gdn_trace_write(
                    stage=(
                        "post_prefill_state_zero"
                        if zero_all_prefill_gdn_state
                        else "post_fresh_state_zero"
                    ),
                    trace_context=trace_context,
                    layer_name=self.prefix,
                    attn_metadata=attn_metadata,
                    core_attn_out=core_attn_out,
                    z=z,
                    projected_states_qkvz=projected_states_qkvz,
                    projected_states_ba=projected_states_ba,
                    conv_state=conv_state,
                    ssm_state=ssm_state,
                    non_spec_state_indices_tensor=non_spec_state_indices_tensor,
                )
        except Exception:
            logger.exception("Failed to zero fresh XPU GDN state")

    with timed_region("gdn_attention_core_xpu.native"):
        torch.ops._xpu_C.gdn_attention(
            core_attn_out,
            z,
            projected_states_qkvz,
            projected_states_ba,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            conv_state=conv_state,
            ssm_state=ssm_state,
            conv_weights=conv_weights,
            conv_bias=self.conv1d.bias,
            activation=self.activation,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_prefills=attn_metadata.num_prefills,  # type: ignore[attr-defined]
            num_decodes=attn_metadata.num_decodes,  # type: ignore[attr-defined]
            has_initial_state=attn_metadata.has_initial_state,  # type: ignore[attr-defined]
            non_spec_query_start_loc=non_spec_query_start_loc,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            num_actual_tokens=attn_metadata.num_actual_tokens,  # type: ignore[attr-defined]
            tp_size=self.tp_size,
            reorder_input=not self.gqa_interleaved_layout,
        )
    if (
        _xpu_gdn_truthy_env("VLLM_XPU_GDN_SYNC_AFTER_NATIVE")
        or _xpu_gdn_layer_list_match(
            self.prefix, "VLLM_XPU_GDN_SYNC_AFTER_NATIVE_LAYERS"
        )
    ):
        try:
            torch.xpu.synchronize()
        except Exception:
            logger.exception("Failed to synchronize after native XPU GDN")
    if prefill_without_spec:
        try:
            _xpu_gdn_mirror_prefill_spec_state_native(
                conv_state=conv_state,
                ssm_state=ssm_state,
                state_indices=getattr(
                    attn_metadata, "prefill_mirror_state_indices_tensor", None),
            )
        except Exception:
            logger.exception("Failed to mirror native XPU GDN prefill state")
    if trace_enabled:
        _xpu_gdn_trace_write(
            stage="post_native_prefill_mirror"
            if prefill_without_spec else "post_native",
            trace_context=trace_context,
            layer_name=self.prefix,
            attn_metadata=attn_metadata,
            core_attn_out=core_attn_out,
            z=z,
            projected_states_qkvz=projected_states_qkvz,
            projected_states_ba=projected_states_ba,
            conv_state=conv_state,
            ssm_state=ssm_state,
            non_spec_state_indices_tensor=(
                getattr(
                    attn_metadata,
                    "prefill_mirror_state_indices_tensor",
                    None,
                )
                if prefill_without_spec
                else non_spec_state_indices_tensor
            ),
        )


def _gdn_attention_core_xpu_fake(
    core_attn_out: torch.Tensor,
    z: torch.Tensor,
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    layer_name: str,
) -> None:
    return


def _xpu_ops_deepseek_scaling_rope_impl(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    offsets: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    rotary_dim: int,
    is_neox_style: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert key is not None
    return torch.ops._xpu_C.deepseek_scaling_rope(
        positions, query, key, offsets, cos_sin_cache, rotary_dim, is_neox_style
    )


def _xpu_ops_deepseek_scaling_rope_fake(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    offsets: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    rotary_dim: int,
    is_neox_style: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return query, key


def _xpu_fp8_mqa_logits_impl(
    q: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    return torch.ops._xpu_C.fp8_mqa_logits(
        q,
        k_quant,
        k_scale,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
    )


def _xpu_fp8_mqa_logits_fake(
    q: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(
        (q.shape[0], k_quant.shape[0]),
        dtype=torch.float32,
        device=q.device,
    )


def _xpu_fp8_paged_mqa_logits_impl(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    return torch.ops._xpu_C.fp8_paged_mqa_logits(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
    )


def _xpu_fp8_paged_mqa_logits_fake(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    batch_size, next_n = q.shape[:2]
    return torch.empty(
        (batch_size * next_n, max_model_len),
        dtype=torch.float32,
        device=q.device,
    )


def _topk_topp_sample_impl(
    random_sampled: torch.Tensor,
    logits_to_return: torch.Tensor | None,
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    logprobs_mode: str,
    seeds: torch.Tensor | None,
    lambda_: float = 1.0,
) -> None:
    torch.ops._xpu_C.topk_topp_sampler(
        random_sampled, logits_to_return, logits, k, p, logprobs_mode, seeds, lambda_
    )
    return


def _topk_topp_sample_fake(
    random_sampled: torch.Tensor,
    logits_to_return: torch.Tensor | None,
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    logprobs_mode: str,
    seeds: torch.Tensor | None,
    lambda_: float = 1.0,
) -> None:
    return


def _xpu_mxfp8_quantize_impl(
    x: torch.Tensor, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    MXFP8_BLOCK_SIZE = 32
    assert x.shape[-1] % MXFP8_BLOCK_SIZE == 0
    if dtype is not None:
        assert dtype in (torch.float8_e4m3fn, torch.float8_e5m2), (
            f"Unsupported dtype for xpu_mxfp8_quantize: {dtype}. "
            f"Expected torch.float8_e4m3fn or torch.float8_e5m2."
        )
    else:
        dtype = current_platform.fp8_dtype()

    finfo = torch.finfo(dtype)
    fp8_min = finfo.min
    fp8_max = finfo.max
    eps = 1e-10

    x_q = torch.empty_like(x, device=x.device, dtype=dtype)
    shape = x.shape[:-1] + (x.shape[-1] // MXFP8_BLOCK_SIZE,)
    x_s = torch.empty(shape, device=x.device, dtype=torch.float32)
    torch.ops._C.per_token_group_fp8_quant(
        x, x_q, x_s, MXFP8_BLOCK_SIZE, eps, fp8_min, fp8_max, True
    )
    x_s = x_s.to(torch.float8_e8m0fnu)
    return x_q, x_s


def _xpu_mxfp8_quantize_fake(
    x: torch.Tensor, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if dtype is None:
        dtype = current_platform.fp8_dtype()

    MXFP8_BLOCK_SIZE = 32

    shape = x.shape[:-1] + (x.shape[-1] // MXFP8_BLOCK_SIZE,)
    x_s = torch.zeros(shape, device=x.device, dtype=torch.float32)

    return x.to(dtype), x_s.to(torch.float8_e8m0fnu)


def _xpu_mxfp4_quantize_impl(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    MXFP4_BLOCK_SIZE = 32
    eps = 1e-10
    assert x.ndim == 2, "input must be 2-D"
    assert x.shape[-1] % MXFP4_BLOCK_SIZE == 0, (
        f"last dimension {x.shape[-1]} must be divisible by group_size "
        f"{MXFP4_BLOCK_SIZE}"
    )
    assert x.is_contiguous(), "input groups must be contiguous"

    M, N = x.shape

    # Packed FP4 output: two nibbles per byte
    x_q = torch.empty(M, N // 2, device=x.device, dtype=torch.uint8)
    x_s = torch.empty(M, N // MXFP4_BLOCK_SIZE, device=x.device, dtype=torch.float32)

    torch.ops._C.per_token_group_quant_mxfp4(x, x_q, x_s, MXFP4_BLOCK_SIZE, eps)

    x_q = x_q.view(torch.float4_e2m1fn_x2)
    x_s = x_s.to(dtype=torch.float8_e8m0fnu, memory_format=torch.preserve_format)
    return x_q, x_s


def _xpu_mxfp4_quantize_fake(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    MXFP4_BLOCK_SIZE = 32
    M, N = x.shape

    # Packed FP4 output: two nibbles per byte
    x_q = torch.empty(M, N // 2, device=x.device, dtype=torch.uint8)
    x_s = torch.empty(M, N // MXFP4_BLOCK_SIZE, device=x.device, dtype=torch.float32)

    x_q = x_q.view(torch.float4_e2m1fn_x2)
    x_s = x_s.to(dtype=torch.float8_e8m0fnu, memory_format=torch.preserve_format)
    return x_q, x_s


# Global flag to ensure ops are registered only once
_OPS_REGISTERED = False


class xpu_ops:
    @staticmethod
    @torch.compile
    def dynamic_per_token_int8_quant_ref(
        input: torch.Tensor, use_sym_quant: bool, bits: int
    ):
        original_sizes = input.size()
        # view is not safe in torch.compile if input is not contiguous
        input = input.reshape(
            -1, original_sizes[-1]
        )  # Flatten except for the last dimension
        qmin = -(2 ** (bits - 1)) if use_sym_quant else 0
        qmax = 2 ** (bits - 1) - 1 if use_sym_quant else 2**bits - 1
        min_val = torch.min(input, dim=-1)[0].to(dtype=torch.float32).unsqueeze(-1)
        max_val = torch.max(input, dim=-1)[0].to(dtype=torch.float32).unsqueeze(-1)
        if use_sym_quant:
            scale = (
                torch.maximum(torch.abs(min_val), torch.abs(max_val)) / qmax
            ).clamp(min=1e-5)
            zero_point = torch.zeros_like(scale).to(dtype=torch.int32)
        else:
            scale = ((max_val - min_val) / qmax).clamp(min=1e-5)
            zero_point = -1 * torch.round(min_val / scale).to(dtype=torch.int32)
        scale = scale.to(dtype=input.dtype)
        quantized = torch.clamp(
            torch.round(input / scale.to(dtype=torch.float32) + zero_point),
            qmin,
            qmax,
        ).to(dtype=torch.int8 if use_sym_quant else torch.uint8)
        return (
            quantized.view(original_sizes),
            scale.view(original_sizes[:-1] + (1,)),
            zero_point.view(original_sizes[:-1] + (1,)),
        )

    @staticmethod
    def flash_attn_varlen_func(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float | None = None,
        causal: bool = False,
        out: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        alibi_slopes: torch.Tensor | None = None,
        window_size: list[int] | None = None,
        softcap: float | None = 0.0,
        seqused_k: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        # passed in qwen vl
        dropout_p: float = 0.0,
        # The following parameters are not used in xpu kernel currently,
        # we keep API compatible to CUDA's.
        scheduler_metadata=None,
        fa_version: int = 2,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        num_splits=0,
        return_softmax_lse: bool | None = False,
        s_aux: torch.Tensor | None = None,
        return_attn_probs: bool | None = False,
    ):
        assert cu_seqlens_k is not None or seqused_k is not None, (
            "cu_seqlens_k or seqused_k must be provided"
        )
        assert cu_seqlens_k is None or seqused_k is None, (
            "cu_seqlens_k and seqused_k cannot be provided at the same time"
        )
        assert block_table is None or seqused_k is not None, (
            "when enable block_table, seqused_k is needed"
        )
        assert block_table is not None or cu_seqlens_k is not None, (
            "when block_table is disabled, cu_seqlens_k is needed"
        )
        if out is None:
            out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        real_window_size: tuple[int, int]
        if window_size is None:
            real_window_size = (-1, -1)
        else:
            assert len(window_size) == 2
            real_window_size = (window_size[0], window_size[1])  # noqa: F841

        return flash_attn_varlen_func(
            out=out,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            block_table=block_table,
            s_aux=s_aux,
            window_size=real_window_size,
            # alibi_slopes = alibi_slopes,
            # softcap=softcap,
            return_softmax_lse=return_softmax_lse,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )

    @staticmethod
    def get_scheduler_metadata(
        batch_size,
        max_seqlen_q,
        max_seqlen_k,
        num_heads_q,
        num_heads_kv,
        headdim,
        cache_seqlens: torch.Tensor,
        qkv_dtype=torch.bfloat16,
        headdim_v=None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k_new: torch.Tensor | None = None,
        cache_leftpad: torch.Tensor | None = None,
        page_size: int | None = None,
        max_seqlen_k_new=0,
        causal=False,
        window_size=(-1, -1),  # -1 means infinite context window
        has_softcap=False,
        num_splits=0,  # Can be tuned for speed
        pack_gqa=None,  # Can be tuned for speed
        sm_margin=0,  # Can be tuned if some SMs are used for communication
    ) -> None:
        logger.warning_once(
            "get_scheduler_metadata is not implemented for xpu_ops, returning None."
        )
        return None

    @staticmethod
    def register_ops_once() -> None:
        global _OPS_REGISTERED
        if not _OPS_REGISTERED:
            # register all the custom ops here
            direct_register_custom_op(
                op_name="xpu_ops_deepseek_scaling_rope",
                op_func=_xpu_ops_deepseek_scaling_rope_impl,
                mutates_args=[],
                fake_impl=_xpu_ops_deepseek_scaling_rope_fake,
                dispatch_key=current_platform.dispatch_key,
            )

            direct_register_custom_op(
                op_name="xpu_mxfp8_quantize",
                op_func=_xpu_mxfp8_quantize_impl,
                fake_impl=_xpu_mxfp8_quantize_fake,
            )

            direct_register_custom_op(
                op_name="xpu_mxfp4_quantize",
                op_func=_xpu_mxfp4_quantize_impl,
                fake_impl=_xpu_mxfp4_quantize_fake,
            )

            direct_register_custom_op(
                op_name="xpu_fp8_mqa_logits",
                op_func=_xpu_fp8_mqa_logits_impl,
                fake_impl=_xpu_fp8_mqa_logits_fake,
            )

            direct_register_custom_op(
                op_name="xpu_fp8_paged_mqa_logits",
                op_func=_xpu_fp8_paged_mqa_logits_impl,
                fake_impl=_xpu_fp8_paged_mqa_logits_fake,
            )

            capture_native_spec_gdn = (
                os.environ.get("VLLM_XPU_GDN_CAPTURE_NATIVE_SPEC", "0")
                .strip()
                .lower()
                in ("1", "true", "yes", "on")
            )
            native_spec_recurrent_serial_exact = (
                os.environ.get(
                    "VLLM_XPU_GDN_NATIVE_SPEC_RECURRENT_SERIAL_EXACT", "0"
                )
                .strip()
                .lower()
                in ("1", "true", "yes", "on")
            )
            if capture_native_spec_gdn and native_spec_recurrent_serial_exact:
                logger.warning(
                    "Ignoring VLLM_XPU_GDN_CAPTURE_NATIVE_SPEC for exact "
                    "recurrent mode; exact GDN must remain an eager graph "
                    "break with authoritative dynamic metadata"
                )
                capture_native_spec_gdn = False
            if capture_native_spec_gdn:
                logger.warning(
                    "VLLM_XPU_GDN_CAPTURE_NATIVE_SPEC enabled: registering "
                    "gdn_attention_core_xpu without the eager graph break"
                )

            direct_register_custom_op(
                op_name="gdn_attention_core_xpu",
                op_func=(
                    _gdn_attention_core_xpu_impl
                    if capture_native_spec_gdn
                    else eager_break_during_capture(_gdn_attention_core_xpu_impl)
                ),
                mutates_args=["core_attn_out", "z"],
                fake_impl=_gdn_attention_core_xpu_fake,
            )

            direct_register_custom_op(
                op_name="xpu_topk_topp_sampler",
                op_func=_topk_topp_sample_impl,
                fake_impl=_topk_topp_sample_fake,
            )

            _OPS_REGISTERED = True


xpu_ops.register_ops_once()
