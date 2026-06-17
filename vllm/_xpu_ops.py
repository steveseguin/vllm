# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import re
import time
from typing import TYPE_CHECKING, Any

import torch
from vllm_xpu_kernels.flash_attn_interface import flash_attn_varlen_func

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.xpu_decode_timing import timed_region
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)
_XPU_GDN_TRACE_LINES = 0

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
    ) -> torch.Tensor:
        input_2d = input.view(-1, input.shape[-1])
        M = input_2d.size(0)
        N = q_weight.size(1)
        return torch.empty((M, N), dtype=input.dtype, device=input.device)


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
        return

    if attn_metadata.spec_sequence_masks is not None:  # type: ignore[attr-defined]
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
    if trace_enabled:
        _xpu_gdn_trace_write(
            stage="post_native",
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

        # In encode attention, k and v maybe not contiguous and current
        # kernel can't handle it
        if block_table is None:
            k = k.contiguous()
            v = v.contiguous()
        return flash_attn_varlen_func(
            out=out,
            q=q.contiguous(),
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
    def indexer_k_quant_and_cache(
        k: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        quant_block_size: int,
        scale_fmt: str | None,
    ) -> None:
        head_dim = k.shape[-1]
        k = k.view(-1, head_dim)  # [total_tokens, head_dim]

        def group_quant_torch(
            x: torch.Tensor,
            group_size: int,
            eps: float = 1e-10,
            dtype: torch.dtype | None = None,
            column_major_scales: bool = False,
            out_q: torch.Tensor | None = None,
            use_ue8m0: bool | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if use_ue8m0 is None:
                # Default fallback - could import is_deep_gemm_e8m0_used if needed
                use_ue8m0 = False

            if dtype is None:
                dtype = current_platform.fp8_dtype()

            # Validate inputs
            assert x.shape[-1] % group_size == 0, (
                f"Last dimension {x.shape[-1]} must be divisible by "
                f"group_size {group_size}"
            )
            assert x.stride(-1) == 1, "Input tensor groups must be contiguous"

            # Prepare output tensor
            if out_q is None:
                x_q = torch.empty_like(x, dtype=dtype)
            else:
                assert out_q.shape == x.shape
                x_q = out_q

            # Reshape input for group processing
            # Original shape: (..., last_dim)
            # Target shape: (..., num_groups, group_size)
            original_shape = x.shape
            num_groups = original_shape[-1] // group_size

            # Reshape to separate groups
            group_shape = original_shape[:-1] + (num_groups, group_size)
            x_grouped = x.view(group_shape)

            # Compute per-group absolute maximum values
            # Shape: (..., num_groups)
            abs_max = torch.amax(torch.abs(x_grouped), dim=-1, keepdim=False)
            abs_max = torch.maximum(
                abs_max, torch.tensor(eps, device=x.device, dtype=x.dtype)
            )

            # Compute scales
            FP8_MAX = torch.finfo(dtype).max
            FP8_MIN = torch.finfo(dtype).min
            scale_raw = abs_max / FP8_MAX

            if use_ue8m0:
                # For UE8M0 format, scales must be powers of 2
                scales = torch.pow(2.0, torch.ceil(torch.log2(scale_raw)))
            else:
                scales = scale_raw

            # Expand scales for broadcasting with grouped data
            # Shape: (..., num_groups, 1)
            scales_expanded = scales.unsqueeze(-1)

            # Quantize the grouped data
            x_scaled = x_grouped / scales_expanded
            x_clamped = torch.clamp(x_scaled, FP8_MIN, FP8_MAX)
            x_quantized = x_clamped.to(dtype)

            # Reshape back to original shape
            x_q.copy_(x_quantized.view(original_shape))

            # Prepare scales tensor in requested format
            if column_major_scales:
                # Column-major: (num_groups,) + batch_dims
                # Transpose the scales to put group dimension first
                scales_shape = (num_groups,) + original_shape[:-1]
                x_s = scales.permute(-1, *range(len(original_shape) - 1))
                x_s = x_s.contiguous().view(scales_shape)
            else:
                # Row-major: batch_dims + (num_groups,)
                x_s = scales.contiguous()

            # Ensure scales are float32
            return x_q, x_s.float()

        k_fp8, k_scale = group_quant_torch(
            k,
            group_size=quant_block_size,
            column_major_scales=False,
            use_ue8m0=(scale_fmt == "ue8m0"),
        )

        k_fp8_bytes = k_fp8.view(-1, head_dim).view(torch.uint8)
        scale_bytes = k_scale.view(torch.uint8).view(-1, 4)
        k = torch.cat(
            [k_fp8_bytes, scale_bytes], dim=-1
        )  # [total_tokens, head_dim + 4]

        slot_mapping = slot_mapping.flatten()
        # kv_cache: [num_block, block_size, head_dim + 4]
        kv_cache.view(-1, kv_cache.shape[-1]).index_copy_(0, slot_mapping, k)

    @staticmethod
    def cp_gather_indexer_k_quant_cache(
        kv_cache: torch.Tensor,
        dst_k: torch.Tensor,
        dst_scale: torch.Tensor,
        block_table: torch.Tensor,
        cu_seq_lens: torch.Tensor,
    ) -> None:
        """
        Args:
            kv_cache: [num_blocks, block_size, cache_stride] - quantized KV cache
                    Layout per block: [k_values, scale_values]
                    - k_values: [block_size * head_dim]
                    - scale_values: [block_size * head_dim * 4 / quant_block_size]
            dst_k: [num_tokens, head_dim] - output tensor for K values
            dst_scale: [num_tokens, head_dim / quant_block_size * 4]
                - output tensor for scale values
            block_table: [batch_size, num_blocks] - block table for indexing
            cu_seq_lens: [batch_size + 1] - cumulative sequence lengths
        """
        batch_size = block_table.size(0)
        num_tokens = dst_k.size(0)
        head_dim = dst_k.size(1)
        cache_block_size = kv_cache.size(1)
        quant_block_size = head_dim * 4 // dst_scale.size(1)

        # For each token, find which batch it belongs to using searchsorted
        token_indices = torch.arange(num_tokens, device=dst_k.device) + 1
        # cu_seq_lens is [batch_size + 1], we need to find which interval each
        # token belongs to
        batch_indices = torch.searchsorted(cu_seq_lens, token_indices) - 1
        batch_indices = torch.clamp(batch_indices, 0, batch_size - 1)

        # Calculate the in-batch sequence index for each token
        inbatch_seq_indices = token_indices - cu_seq_lens[batch_indices]

        # Find which block each token belongs to
        block_indices_in_table = inbatch_seq_indices // cache_block_size
        physical_block_indices = block_table[batch_indices, block_indices_in_table]

        # Calculate the offset within each block
        inblock_offsets = (inbatch_seq_indices - 1) % cache_block_size

        # Calculate strides
        block_stride = kv_cache.stride(0)  # stride for each block

        # Flatten kv_cache for easier indexing
        kv_cache_flat = kv_cache.view(-1)

        # Calculate source offset for K values for all tokens (vectorized)
        src_block_offsets = physical_block_indices * block_stride
        src_k_offsets = src_block_offsets + inblock_offsets * head_dim

        # Gather K values using advanced indexing
        # Create indices for all elements we need to gather
        k_indices = src_k_offsets.unsqueeze(1) + torch.arange(
            head_dim, device=dst_k.device
        )
        dst_k[:] = kv_cache_flat[k_indices]

        # Calculate source offset for scale values (vectorized)
        # Scales are stored after all K values for each block
        scale_size = head_dim * 4 // quant_block_size
        src_scale_offsets = src_block_offsets + head_dim + inblock_offsets * scale_size

        # Gather scale values
        scale_indices = src_scale_offsets.unsqueeze(1) + torch.arange(
            scale_size, device=dst_scale.device
        )
        dst_scale[:] = kv_cache_flat[scale_indices]

    @staticmethod
    def top_k_per_row_prefill(
        logits: torch.Tensor,
        cu_seqlen_ks: torch.Tensor,
        cu_seqlen_ke: torch.Tensor,
        raw_topk_indices: torch.Tensor,
        num_rows: int,
        stride0: int,
        strdide1: int,
        topk_tokens: int,
    ) -> torch.Tensor:
        real_topk = min(topk_tokens, logits.shape[-1])
        topk_indices = logits.topk(real_topk, dim=-1)[1].to(torch.int32)
        topk_indices -= cu_seqlen_ks[:, None]
        mask_lo = topk_indices >= 0
        mask_hi = topk_indices - (cu_seqlen_ke - cu_seqlen_ks)[:, None] < 0
        mask = torch.full_like(
            topk_indices, False, dtype=torch.bool, device=topk_indices.device
        )
        mask = mask_lo & mask_hi
        topk_indices.masked_fill_(~mask, -1)
        raw_topk_indices[: topk_indices.shape[0], : topk_indices.shape[1]] = (
            topk_indices
        )

    @staticmethod
    def top_k_per_row_decode(
        logits: torch.Tensor,
        next_n: int,
        seq_lens: torch.Tensor,
        raw_topk_indices: torch.Tensor,
        num_rows: int,
        stride0: int,
        stride1: int,
        topk_tokens: int,
    ) -> torch.Tensor:
        device = logits.device
        batch_size = seq_lens.size(0)
        # padded query len
        padded_num_tokens = batch_size * next_n
        positions = (
            torch.arange(logits.shape[-1], device=device)
            .unsqueeze(0)
            .expand(batch_size * next_n, -1)
        )
        row_indices = torch.arange(padded_num_tokens, device=device) // next_n
        next_n_offset = torch.arange(padded_num_tokens, device=device) % next_n
        index_end_pos = (seq_lens[row_indices] - next_n + next_n_offset).unsqueeze(1)
        # index_end_pos: [B * N, 1]
        mask = positions <= index_end_pos
        # mask: [B * N, L]
        logits = logits.masked_fill(~mask, float("-inf"))
        real_topk = min(topk_tokens, logits.shape[-1])
        topk_indices = logits.topk(real_topk, dim=-1)[1].to(torch.int32)  # [B * N, K]
        # ensure we don't set indices for the top k
        # that is out of range(masked already)
        # this will happen if context length is shorter than K
        topk_indices[topk_indices > index_end_pos] = -1
        raw_topk_indices[: topk_indices.shape[0], : topk_indices.shape[1]] = (
            topk_indices
        )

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
                op_name="gdn_attention_core_xpu",
                op_func=_gdn_attention_core_xpu_impl,
                mutates_args=["core_attn_out", "z"],
                fake_impl=_gdn_attention_core_xpu_fake,
            )

            _OPS_REGISTERED = True


xpu_ops.register_ops_once()
