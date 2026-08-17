# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3-Next/Qwen3.5 model."""

import hashlib
import json
import os
import re
import time

import torch
from einops import rearrange
from torch import nn
from transformers.activations import ACT2FN

from vllm import envs
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import (
    divide,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp, PluggableLayer
from vllm.model_executor.layers.fla.ops import (
    chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
)
from vllm.model_executor.layers.fla.ops import (
    fused_post_conv_prep,
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_sigmoid_gating_delta_rule_update,
)
from vllm.model_executor.layers.fla.ops.chunk import l2norm_fwd
from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_mixer2 import mamba_v2_sharded_weight_loader
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import (
    sharded_weight_loader,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.qwen3_next import Qwen3NextConfig
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.utils.xpu_decode_timing import timed_region
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

logger = init_logger(__name__)


_XPU_GDN_ROW_TRACE_LINES = 0
_XPU_GDN_ROW_TRACE_LAYER_COUNTS: dict[tuple[int, str, str], int] = {}
_XPU_GDN_SYNC_TRACE_LINES = 0


def _gdn_row_trace_int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)) or str(default))
    except ValueError:
        return default


def _gdn_row_trace_bool_env(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _gdn_row_trace_wanted_exec_indices() -> set[int] | None:
    raw = os.environ.get("VLLM_XPU_GDN_ROW_TRACE_EXEC_INDICES", "")
    if not raw:
        return None
    wanted: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            wanted.add(int(item))
        except ValueError:
            continue
    return wanted


def _xpu_gdn_spec_state_offset_plus_one_enabled() -> bool:
    return (
        _gdn_row_trace_bool_env(
            "VLLM_XPU_GDN_SPEC_STATE_OFFSET_PLUS_ONE", False)
        or _gdn_row_trace_bool_env(
            "VLLM_XPU_GDN_NATIVE_SPEC_PREFIX_BASE_STATE", False)
    )


def _xpu_gdn_replayssm_spec_enabled() -> bool:
    return _gdn_row_trace_bool_env("VLLM_XPU_GDN_REPLAYSSM_SPEC", False)


def _xpu_gdn_replayssm_commit_in_forward_enabled() -> bool:
    return _gdn_row_trace_bool_env(
        "VLLM_XPU_GDN_REPLAYSSM_COMMIT_IN_FORWARD", False)


def _xpu_gdn_replayssm_cache_len(max_spec_len: int) -> int:
    raw = (
        os.environ.get("VLLM_XPU_GDN_REPLAYSSM_SPEC_CACHE_LEN")
        or os.environ.get("VLLM_XPU_GDN_REPLAYSSM_CACHE_LEN")
        or ""
    )
    if raw:
        try:
            cache_len = int(raw)
        except ValueError:
            cache_len = 2 * max_spec_len
    else:
        cache_len = 2 * max_spec_len
    cache_len = max(cache_len, 1)
    if cache_len < 2 * max_spec_len:
        raise ValueError(
            "VLLM_XPU_GDN_REPLAYSSM_SPEC cache length must satisfy "
            f"ring_len >= 2 * max_spec_len; got {cache_len} < "
            f"{2 * max_spec_len}")
    # The reference uses a power-of-two circular buffer. Keep that invariant
    # even though torch modulo could handle arbitrary lengths.
    if cache_len & (cache_len - 1):
        cache_len = 1 << (cache_len - 1).bit_length()
    return cache_len


def _xpu_gdn_sync_trace_enabled(layer_name: str,
                                layer_idx: int | None) -> bool:
    if not os.environ.get("VLLM_XPU_GDN_SYNC_TRACE_FILE"):
        return False
    if not current_platform.is_xpu():
        return False
    max_lines = _gdn_row_trace_int_env(
        "VLLM_XPU_GDN_SYNC_TRACE_MAX_LINES", 2000)
    if max_lines > 0 and _XPU_GDN_SYNC_TRACE_LINES >= max_lines:
        return False

    rank_filter = os.environ.get("VLLM_XPU_GDN_SYNC_TRACE_RANK", "")
    if rank_filter:
        try:
            tp_rank = get_tensor_model_parallel_rank()
        except Exception:
            tp_rank = int(os.environ.get("RANK", "0") or "0")
        if str(tp_rank) != rank_filter:
            return False

    layer_filter = os.environ.get("VLLM_XPU_GDN_SYNC_TRACE_LAYERS", "")
    if layer_filter:
        wanted = {item.strip() for item in layer_filter.split(",")
                  if item.strip()}
        if layer_name not in wanted and (
            layer_idx is None or str(layer_idx) not in wanted
        ):
            return False

    return True


def _xpu_gdn_sync_trace(stage: str, layer_name: str,
                        layer_idx: int | None) -> None:
    global _XPU_GDN_SYNC_TRACE_LINES
    if not _xpu_gdn_sync_trace_enabled(layer_name, layer_idx):
        return

    def write_marker(status: str, error: str | None = None) -> None:
        global _XPU_GDN_SYNC_TRACE_LINES
        trace_file = os.environ["VLLM_XPU_GDN_SYNC_TRACE_FILE"]
        trace_dir = os.path.dirname(trace_file)
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)
        try:
            tp_rank = get_tensor_model_parallel_rank()
        except Exception:
            tp_rank = int(os.environ.get("RANK", "0") or "0")
        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "rank": tp_rank,
            "stage": stage,
            "status": status,
            "layer": layer_name,
            "layer_idx": layer_idx,
        }
        if error is not None:
            record["error"] = error
        with open(trace_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        _XPU_GDN_SYNC_TRACE_LINES += 1

    try:
        write_marker("before_sync")
        torch.xpu.synchronize()
        write_marker("after_sync")
    except Exception as exc:
        try:
            write_marker("sync_error", repr(exc))
        finally:
            raise


def _xpu_gdn_layer_filter_matches(layer_name: str, layer_idx: int | None,
                                  env_name: str) -> bool:
    raw_value = os.environ.get(env_name, "")
    if not raw_value:
        return False
    wanted = {item.strip() for item in raw_value.split(",") if item.strip()}
    return layer_name in wanted or (
        layer_idx is not None and str(layer_idx) in wanted)


def _xpu_gdn_sync_after_fallback_core(layer_name: str,
                                      layer_idx: int | None) -> None:
    if not current_platform.is_xpu():
        return
    if not (
        _gdn_row_trace_bool_env("VLLM_XPU_GDN_SYNC_AFTER_FALLBACK_CORE")
        or _xpu_gdn_layer_filter_matches(
            layer_name, layer_idx,
            "VLLM_XPU_GDN_SYNC_AFTER_FALLBACK_CORE_LAYERS")
    ):
        return
    torch.xpu.synchronize()


def _xpu_gdn_touch_state_after_fallback_core(
    layer_name: str,
    layer_idx: int | None,
    conv_state: torch.Tensor | None,
    ssm_state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> None:
    if not current_platform.is_xpu():
        return
    if not (
        _gdn_row_trace_bool_env("VLLM_XPU_GDN_TOUCH_STATE_AFTER_FALLBACK_CORE")
        or _xpu_gdn_layer_filter_matches(
            layer_name, layer_idx,
            "VLLM_XPU_GDN_TOUCH_STATE_AFTER_FALLBACK_CORE_LAYERS")
    ):
        return
    if conv_state is None or ssm_state is None or state_indices is None:
        return
    try:
        rank_filter = os.environ.get(
            "VLLM_XPU_GDN_TOUCH_STATE_AFTER_FALLBACK_CORE_RANK", "")
        if rank_filter:
            try:
                tp_rank = get_tensor_model_parallel_rank()
            except Exception:
                tp_rank = int(os.environ.get("RANK", "0") or "0")
            if str(tp_rank) != rank_filter:
                return
        trace_file = os.environ.get(
            "VLLM_XPU_GDN_TOUCH_STATE_AFTER_FALLBACK_CORE_TRACE_FILE", "")
        if trace_file:
            trace_dir = os.path.dirname(trace_file)
            if trace_dir:
                os.makedirs(trace_dir, exist_ok=True)
            with open(trace_file, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "ts": time.time(),
                    "stage": "touch_entry",
                    "layer": layer_name,
                    "layer_idx": layer_idx,
                    "state_indices_shape": list(state_indices.shape),
                }, sort_keys=True) + "\n")
        if _gdn_row_trace_bool_env(
            "VLLM_XPU_GDN_TOUCH_STATE_AFTER_FALLBACK_CORE_INDEX_CPU"):
            raw_indices = state_indices.detach().to(torch.int64).cpu().flatten().tolist()
            valid_values = [
                int(raw_idx)
                for raw_idx in raw_indices
                if 0 < int(raw_idx) < conv_state.shape[0]
            ]
            if not valid_values:
                return
            valid = torch.tensor(
                valid_values,
                dtype=torch.long,
                device=conv_state.device,
            )
        else:
            flat = state_indices.detach().reshape(-1).to(torch.long)
            valid = flat[(flat > 0) & (flat < conv_state.shape[0])]
        limit = _gdn_row_trace_int_env(
            "VLLM_XPU_GDN_TOUCH_STATE_AFTER_FALLBACK_CORE_LIMIT", 1)
        if limit > 0:
            valid = valid[:limit]
        if valid.numel() == 0:
            return
        conv_selected = conv_state.index_select(0, valid)
        ssm_selected = ssm_state.index_select(0, valid)
        if _gdn_row_trace_bool_env(
            "VLLM_XPU_GDN_TOUCH_STATE_AFTER_FALLBACK_CORE_CPU"):
            conv_cpu = conv_selected.to(torch.float32).cpu()
            ssm_cpu = ssm_selected.to(torch.float32).cpu()
            if _gdn_row_trace_bool_env(
                "VLLM_XPU_GDN_TOUCH_STATE_AFTER_FALLBACK_CORE_REDUCE_CPU"):
                _ = float(conv_cpu.sum().item())
                _ = float(ssm_cpu.sum().item())
        if trace_file:
            with open(trace_file, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "ts": time.time(),
                    "stage": "touch_exit",
                    "layer": layer_name,
                    "layer_idx": layer_idx,
                    "selected": int(valid.numel()),
                }, sort_keys=True) + "\n")
    except Exception:
        logger.exception("Failed to touch XPU GDN fallback state")


def _gdn_row_trace_enabled(layer_name: str, layer_idx: int | None) -> bool:
    trace_file = os.environ.get("VLLM_XPU_GDN_ROW_TRACE_FILE")
    if not trace_file:
        return False

    max_lines = _gdn_row_trace_int_env("VLLM_XPU_GDN_ROW_TRACE_MAX_LINES", 0)
    if max_lines > 0 and _XPU_GDN_ROW_TRACE_LINES >= max_lines:
        return False

    rank_filter = os.environ.get("VLLM_XPU_GDN_ROW_TRACE_RANK", "")
    if rank_filter:
        try:
            tp_rank = get_tensor_model_parallel_rank()
        except Exception:
            tp_rank = int(os.environ.get("RANK", "0") or "0")
        if str(tp_rank) != rank_filter:
            return False

    layer_filter = os.environ.get("VLLM_XPU_GDN_ROW_TRACE_LAYERS", "")
    if layer_filter:
        wanted = {item.strip() for item in layer_filter.split(",") if item.strip()}
        if layer_name not in wanted and (
            layer_idx is None or str(layer_idx) not in wanted
        ):
            return False

    return True


def _gdn_row_tensor_digest(tensor: torch.Tensor, row: int) -> dict[str, object]:
    if tensor.dim() >= 4 and tensor.shape[0] == 1:
        row_tensor = tensor[0, row].reshape(-1)
    else:
        row_tensor = tensor[row].reshape(-1)
    row_native_cpu = row_tensor.detach().contiguous().cpu()
    row_sha256 = hashlib.sha256(
        row_native_cpu.view(torch.uint8).numpy().tobytes()).hexdigest()
    row_cpu = row_native_cpu.to(torch.float32)
    head_limit = max(0, _gdn_row_trace_int_env(
        "VLLM_XPU_GDN_ROW_TRACE_HEAD", 8))
    return {
        "row": row,
        "shape": list(row_tensor.shape),
        "dtype": str(row_tensor.dtype),
        "sha256": row_sha256,
        "min": float(row_cpu.min().item()),
        "max": float(row_cpu.max().item()),
        "mean": float(row_cpu.mean().item()),
        "sum": float(row_cpu.sum().item()),
        "l2": float(torch.linalg.vector_norm(row_cpu).item()),
        "head": [float(x) for x in row_cpu[:head_limit].tolist()],
    }


def _gdn_row_trace_tensor_rows(tensor: torch.Tensor) -> list[dict[str, object]]:
    if tensor is None:
        return []
    if tensor.dim() == 0:
        return []
    if tensor.dim() >= 4 and tensor.shape[0] == 1:
        row_count = tensor.shape[1]
    else:
        row_count = tensor.shape[0]
    row_limit = max(1, _gdn_row_trace_int_env(
        "VLLM_XPU_GDN_ROW_TRACE_ROW_LIMIT", 4))
    rows = []
    for row in range(min(row_count, row_limit)):
        rows.append(_gdn_row_tensor_digest(tensor, row))
    return rows


def _gdn_row_trace_index_list(tensor: torch.Tensor | None,
                              limit: int = 16) -> object:
    if tensor is None:
        return None
    try:
        return tensor.detach().to(torch.int64).cpu().flatten()[:limit].tolist()
    except Exception:
        return None


def _gdn_row_trace_selected_states(
    state: torch.Tensor | None,
    indices: torch.Tensor | None,
) -> list[dict[str, object]] | None:
    if state is None or indices is None:
        return None
    try:
        state_limit = max(1, _gdn_row_trace_int_env(
            "VLLM_XPU_GDN_ROW_TRACE_STATE_LIMIT", 4))
        head_limit = max(0, _gdn_row_trace_int_env(
            "VLLM_XPU_GDN_ROW_TRACE_STATE_HEAD", 8))
        rows: list[dict[str, object]] = []
        seen: set[int] = set()
        for raw_idx in indices.detach().to(torch.int64).cpu().flatten().tolist():
            idx = int(raw_idx)
            if idx <= 0 or idx in seen:
                continue
            seen.add(idx)
            row = state[idx].detach().reshape(-1)
            row_native_cpu = row.contiguous().cpu()
            row_sha256 = hashlib.sha256(
                row_native_cpu.view(torch.uint8).numpy().tobytes()).hexdigest()
            row_cpu = row_native_cpu.to(torch.float32)
            rows.append({
                "index": idx,
                "shape": list(state[idx].shape),
                "dtype": str(state.dtype),
                "sha256": row_sha256,
                "min": float(row_cpu.min().item()),
                "max": float(row_cpu.max().item()),
                "mean": float(row_cpu.mean().item()),
                "sum": float(row_cpu.sum().item()),
                "l2": float(torch.linalg.vector_norm(row_cpu).item()),
                "head": [float(x) for x in row_cpu[:head_limit].tolist()],
            })
            if len(rows) >= state_limit:
                break
        return rows
    except Exception as exc:
        return [{"error": repr(exc)}]


def _gdn_row_trace_write(
    *,
    stage: str,
    layer_name: str,
    layer_idx: int | None,
    attn_metadata: GDNAttentionMetadata,
    tensors: dict[str, torch.Tensor | None],
    conv_state: torch.Tensor | None = None,
    ssm_state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
) -> None:
    stage_filter = os.environ.get("VLLM_XPU_GDN_ROW_TRACE_STAGES", "")
    if stage_filter:
        wanted_stages = {
            item.strip() for item in stage_filter.split(",") if item.strip()
        }
        if stage not in wanted_stages:
            return
    if not _gdn_row_trace_enabled(layer_name, layer_idx):
        return

    global _XPU_GDN_ROW_TRACE_LINES
    try:
        req_ids: list[str] = []
        matched_req_ids: list[str] = []
        req_regex = os.environ.get("VLLM_XPU_GDN_ROW_TRACE_REQ_REGEX", "")
        try:
            forward_context = get_forward_context()
            extra = getattr(forward_context, "additional_kwargs", {}) or {}
            req_ids = [str(req_id) for req_id in extra.get("xpu_req_ids", [])]
            matched_req_ids = req_ids
            if req_regex:
                matched_req_ids = [
                    req_id for req_id in req_ids if re.search(req_regex, req_id)
                ]
                if not matched_req_ids:
                    return
        except re.error:
            return
        except Exception:
            if req_regex:
                return

        try:
            tp_rank = get_tensor_model_parallel_rank()
        except Exception:
            tp_rank = int(os.environ.get("RANK", "0") or "0")

        layer_key = str(layer_idx) if layer_idx is not None else layer_name
        count_key = (tp_rank, layer_key, stage)
        trace_exec_idx = _XPU_GDN_ROW_TRACE_LAYER_COUNTS.get(count_key, 0)
        _XPU_GDN_ROW_TRACE_LAYER_COUNTS[count_key] = trace_exec_idx + 1
        wanted_exec_indices = _gdn_row_trace_wanted_exec_indices()
        if wanted_exec_indices is not None and trace_exec_idx not in wanted_exec_indices:
            return

        state_only = _gdn_row_trace_bool_env(
            "VLLM_XPU_GDN_ROW_TRACE_STATE_ONLY")
        tensor_records: dict[str, object] = {}
        for name, tensor in tensors.items():
            tensor_records[name] = {
                "shape": None if tensor is None else list(tensor.shape),
                "rows": [] if state_only or tensor is None else (
                    _gdn_row_trace_tensor_rows(tensor)),
            }

        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "tp_rank": tp_rank,
            "stage": stage,
            "layer": layer_name,
            "layer_idx": layer_idx,
            "trace_exec_idx": trace_exec_idx,
            "req_ids": req_ids,
            "matched_req_ids": matched_req_ids,
            "metadata": {
                "num_prefills": int(getattr(attn_metadata, "num_prefills", 0)),
                "num_decodes": int(getattr(attn_metadata, "num_decodes", 0)),
                "num_spec_decodes": int(
                    getattr(attn_metadata, "num_spec_decodes", 0)),
                "num_actual_tokens": int(
                    getattr(attn_metadata, "num_actual_tokens", 0)),
                "num_accepted_tokens": None
                if getattr(attn_metadata, "num_accepted_tokens", None) is None
                else _gdn_row_trace_index_list(
                    getattr(attn_metadata, "num_accepted_tokens")),
                "spec_token_indx": _gdn_row_trace_index_list(
                    getattr(attn_metadata, "spec_token_indx", None)),
                "non_spec_token_indx": _gdn_row_trace_index_list(
                    getattr(attn_metadata, "non_spec_token_indx", None)),
                "spec_state_indices_tensor": _gdn_row_trace_index_list(
                    getattr(attn_metadata, "spec_state_indices_tensor", None)),
                "non_spec_state_indices_tensor": _gdn_row_trace_index_list(
                    getattr(attn_metadata, "non_spec_state_indices_tensor", None)),
                "running_state_source_indices_tensor": _gdn_row_trace_index_list(
                    getattr(
                        attn_metadata,
                        "running_state_source_indices_tensor",
                        None,
                    )),
                "spec_query_start_loc": _gdn_row_trace_index_list(
                    getattr(attn_metadata, "spec_query_start_loc", None)),
                "non_spec_query_start_loc": _gdn_row_trace_index_list(
                    getattr(attn_metadata, "non_spec_query_start_loc", None)),
            },
            "tensors": tensor_records,
        }
        selected_indices = state_indices
        if selected_indices is None:
            selected_indices = getattr(
                attn_metadata, "spec_state_indices_tensor", None)
        if selected_indices is None:
            selected_indices = getattr(
                attn_metadata, "non_spec_state_indices_tensor", None)
        record["selected_state_indices"] = _gdn_row_trace_index_list(
            selected_indices)
        record["conv_state_selected"] = _gdn_row_trace_selected_states(
            conv_state, selected_indices)
        record["ssm_state_selected"] = _gdn_row_trace_selected_states(
            ssm_state, selected_indices)
        trace_file = os.environ["VLLM_XPU_GDN_ROW_TRACE_FILE"]
        trace_dir = os.path.dirname(trace_file)
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)
        with open(trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
        _XPU_GDN_ROW_TRACE_LINES += 1
    except Exception:
        logger.exception("Failed to write XPU GDN row trace")


def _gdn_row_trace_int_list(tensor: torch.Tensor | None,
                            limit: int = 16) -> object:
    if tensor is None:
        return None
    try:
        return [int(x) for x in tensor.detach().to(torch.int64).cpu().flatten()
                [:limit].tolist()]
    except Exception as exc:
        return {"error": repr(exc)}


def _gdn_replayssm_commit_trace(
    *,
    stage: str,
    layer_name: str,
    layer_idx: int | None,
    num_accepted_tokens: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    conv_state: torch.Tensor | None = None,
    d_cache: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    g_cache: torch.Tensor | None = None,
    conv_pending: torch.Tensor | None = None,
    write_pos: torch.Tensor | None,
    cache_base: torch.Tensor | None,
    is_flush: torch.Tensor | None,
    pending: torch.Tensor | None,
    pending_len: torch.Tensor | None,
) -> None:
    stage_filter = os.environ.get("VLLM_XPU_GDN_ROW_TRACE_STAGES", "")
    if stage_filter:
        wanted_stages = {
            item.strip() for item in stage_filter.split(",") if item.strip()
        }
        if stage not in wanted_stages:
            return
    if not _gdn_row_trace_enabled(layer_name, layer_idx):
        return

    global _XPU_GDN_ROW_TRACE_LINES
    try:
        try:
            tp_rank = get_tensor_model_parallel_rank()
        except Exception:
            tp_rank = int(os.environ.get("RANK", "0") or "0")

        slots = None
        if state_indices is not None:
            slots = state_indices.detach().to(torch.long).flatten()
            slots = slots[slots > 0]
        slot_limit = max(1, _gdn_row_trace_int_env(
            "VLLM_XPU_GDN_ROW_TRACE_STATE_LIMIT", 4))
        if slots is not None:
            slots = slots[:slot_limit]

        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "tp_rank": tp_rank,
            "stage": stage,
            "layer": layer_name,
            "layer_idx": layer_idx,
            "num_accepted_tokens": _gdn_row_trace_int_list(num_accepted_tokens),
            "state_indices": _gdn_row_trace_int_list(state_indices),
            "slots_sample": _gdn_row_trace_int_list(slots),
            "write_pos": _gdn_row_trace_int_list(
                None if write_pos is None or slots is None
                else write_pos.index_select(0, slots.to(write_pos.device))),
            "cache_base": _gdn_row_trace_int_list(
                None if cache_base is None or slots is None
                else cache_base.index_select(0, slots.to(cache_base.device))),
            "is_flush": _gdn_row_trace_int_list(
                None if is_flush is None or slots is None
                else is_flush.index_select(0, slots.to(is_flush.device))),
            "pending": _gdn_row_trace_int_list(
                None if pending is None or slots is None
                else pending.index_select(0, slots.to(pending.device))),
            "pending_len": _gdn_row_trace_int_list(
                None if pending_len is None or slots is None
                else pending_len.index_select(0, slots.to(pending_len.device))),
        }
        if _gdn_row_trace_bool_env(
            "VLLM_XPU_GDN_ROW_TRACE_REPLAYSSM_STATE", False
        ):
            record["replayssm_state"] = {
                "conv_state": _gdn_row_trace_selected_states(
                    conv_state, slots),
                "d_cache": _gdn_row_trace_selected_states(d_cache, slots),
                "k_cache": _gdn_row_trace_selected_states(k_cache, slots),
                "g_cache": _gdn_row_trace_selected_states(g_cache, slots),
                "conv_pending": _gdn_row_trace_selected_states(
                    conv_pending, slots),
            }
        trace_file = os.environ["VLLM_XPU_GDN_ROW_TRACE_FILE"]
        trace_dir = os.path.dirname(trace_file)
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)
        with open(trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
        _XPU_GDN_ROW_TRACE_LINES += 1
    except Exception:
        logger.exception("Failed to write XPU GDN ReplaySSM commit trace")


def _xpu_gdn_promote_running_state(
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    dest_indices: torch.Tensor | None,
    source_indices: torch.Tensor | None,
    num_tokens: int,
    promote_conv: bool | None = None,
) -> None:
    if source_indices is None or dest_indices is None or num_tokens <= 0:
        return
    n = min(num_tokens, dest_indices.numel(), source_indices.numel())
    if n <= 0:
        return
    dest = dest_indices[:n].to(torch.long)
    src = source_indices[:n].to(torch.long)
    promote_mask = (dest > 0) & (src > 0) & (dest != src)
    if not torch.any(promote_mask):
        return
    dest = dest[promote_mask]
    src = src[promote_mask]
    # The recurrent state is stored per accepted speculative block, so it is
    # promoted by copying the accepted source row into the running row. Conv
    # state is different: speculative conv keeps the accepted rolling window
    # in the running row with an accepted-token offset, so copying from the
    # source row corrupts the next ordinary decode.
    if promote_conv is None:
        promote_conv = (
            os.environ.get("VLLM_XPU_GDN_SPEC_PROMOTE_CONV_STATE", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
    if promote_conv:
        conv_state.index_copy_(0, dest, conv_state.index_select(0, src).clone())
    ssm_state.index_copy_(0, dest, ssm_state.index_select(0, src).clone())


def _xpu_gdn_spec_accepted_state_indices(
    spec_state_indices_tensor: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor | None,
    num_spec_decodes: int,
    max_query_len: int,
) -> torch.Tensor | None:
    if (
        spec_state_indices_tensor is None
        or num_accepted_tokens is None
        or num_spec_decodes <= 0
        or max_query_len <= 0
    ):
        return None
    n = min(
        num_spec_decodes,
        int(spec_state_indices_tensor.size(0)),
        int(num_accepted_tokens.numel()),
    )
    if n <= 0:
        return None
    if _xpu_gdn_spec_state_offset_plus_one_enabled():
        max_state_col = min(int(spec_state_indices_tensor.size(1)) - 1,
                            max_query_len)
    else:
        max_state_col = min(int(spec_state_indices_tensor.size(1)),
                            max_query_len) - 1
    if max_state_col < 0:
        return None
    offsets = num_accepted_tokens[:n].to(torch.long)
    if not _xpu_gdn_spec_state_offset_plus_one_enabled():
        offsets = offsets - 1
    offsets = torch.clamp(offsets, min=0, max=max_state_col)
    return spec_state_indices_tensor[:n].gather(
        1, offsets.unsqueeze(1)).squeeze(1)


def _xpu_gdn_publish_spec_conv_states(
    conv_state: torch.Tensor,
    spec_state_indices_tensor: torch.Tensor,
    raw_mixed_qkv_spec: torch.Tensor,
    base_conv_state: torch.Tensor,
    spec_query_start_loc: torch.Tensor,
    num_spec_decodes: int,
    max_query_len: int,
) -> None:
    if num_spec_decodes <= 0 or max_query_len <= 0:
        return
    n = min(
        num_spec_decodes,
        int(spec_state_indices_tensor.size(0)),
        int(spec_query_start_loc.numel()) - 1,
        int(base_conv_state.size(0)),
    )
    state_col_offset = 1 if _xpu_gdn_spec_state_offset_plus_one_enabled() else 0
    max_query_len = min(
        max_query_len,
        int(spec_state_indices_tensor.size(1)) - state_col_offset,
    )
    if n <= 0 or max_query_len <= 0:
        return

    dim = int(conv_state.size(1))
    state_len = int(conv_state.size(2))
    device = raw_mixed_qkv_spec.device
    seq_offsets = torch.arange(max_query_len, device=device, dtype=torch.long)
    seq_starts = spec_query_start_loc[:n].to(torch.long)
    seq_ends = spec_query_start_loc[1:n + 1].to(torch.long)
    token_indices = seq_starts.unsqueeze(1) + seq_offsets.unsqueeze(0)
    valid_tokens = token_indices < seq_ends.unsqueeze(1)
    safe_token_indices = torch.where(
        valid_tokens,
        token_indices,
        torch.zeros((), dtype=torch.long, device=device),
    )

    raw_tokens = raw_mixed_qkv_spec.index_select(
        0, safe_token_indices.reshape(-1)).reshape(
            n, max_query_len, dim).to(base_conv_state.dtype)
    raw_tokens = torch.where(
        valid_tokens.unsqueeze(-1),
        raw_tokens,
        torch.zeros((), dtype=raw_tokens.dtype, device=device),
    )
    history = torch.cat(
        (base_conv_state.transpose(1, 2).contiguous(), raw_tokens),
        dim=1,
    )

    state_offsets = torch.arange(state_len, device=device, dtype=torch.long)
    window_offsets = (
        seq_offsets.unsqueeze(1) + state_offsets.unsqueeze(0) + 1)
    flat_windows = history.index_select(1, window_offsets.reshape(-1))
    windows = flat_windows.reshape(
        n, max_query_len, state_len, dim).permute(0, 1, 3, 2).contiguous()

    dest_indices = spec_state_indices_tensor[
        :n, state_col_offset:state_col_offset + max_query_len
    ].to(torch.long)
    valid = valid_tokens & (dest_indices > 0)
    if not torch.any(valid):
        return
    conv_state.index_copy_(
        0,
        dest_indices[valid],
        windows.reshape(n * max_query_len, dim, state_len)[valid.reshape(-1)]
        .to(conv_state.dtype),
    )


def _xpu_gdn_publish_spec_recurrent_states(
    ssm_state: torch.Tensor,
    spec_state_indices_tensor: torch.Tensor,
    state_by_token: torch.Tensor,
    spec_query_start_loc: torch.Tensor,
    num_spec_decodes: int,
    max_query_len: int,
) -> None:
    if num_spec_decodes <= 0 or max_query_len <= 0:
        return
    n = min(
        num_spec_decodes,
        int(spec_state_indices_tensor.size(0)),
        int(spec_query_start_loc.numel()) - 1,
    )
    state_col_offset = 1 if _xpu_gdn_spec_state_offset_plus_one_enabled() else 0
    max_query_len = min(
        max_query_len,
        int(spec_state_indices_tensor.size(1)) - state_col_offset,
    )
    if n <= 0 or max_query_len <= 0:
        return

    device = state_by_token.device
    seq_offsets = torch.arange(max_query_len, device=device, dtype=torch.long)
    seq_starts = spec_query_start_loc[:n].to(torch.long)
    seq_ends = spec_query_start_loc[1:n + 1].to(torch.long)
    token_indices = seq_starts.unsqueeze(1) + seq_offsets.unsqueeze(0)
    valid = token_indices < seq_ends.unsqueeze(1)
    dest_indices = spec_state_indices_tensor[
        :n, state_col_offset:state_col_offset + max_query_len
    ].to(torch.long)
    valid = valid & (dest_indices > 0)
    if not torch.any(valid):
        return
    ssm_state.index_copy_(
        0,
        dest_indices[valid],
        state_by_token.index_select(0, token_indices[valid]).to(ssm_state.dtype),
    )


def _xpu_gdn_gather_padded_spec(
    tensor: torch.Tensor,
    query_start_loc: torch.Tensor,
    n_rows: int,
    max_query_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = tensor.device
    offsets = torch.arange(max_query_len, device=device, dtype=torch.long)
    starts = query_start_loc[:n_rows].to(torch.long)
    ends = query_start_loc[1:n_rows + 1].to(torch.long)
    token_indices = starts.unsqueeze(1) + offsets.unsqueeze(0)
    valid = token_indices < ends.unsqueeze(1)
    safe_indices = torch.where(
        valid,
        token_indices,
        torch.zeros((), dtype=torch.long, device=device),
    )
    gathered = tensor.index_select(0, safe_indices.reshape(-1)).reshape(
        n_rows, max_query_len, *tensor.shape[1:])
    return gathered, valid, token_indices


def _xpu_gdn_gather_ring(
    cache: torch.Tensor,
    state_indices: torch.Tensor,
    phys: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    selected = cache.index_select(0, state_indices)
    view_shape = [1] * selected.ndim
    view_shape[0] = phys.size(0)
    view_shape[dim] = phys.size(1)
    gather_index = phys.reshape(view_shape)
    expand_shape = list(selected.shape)
    expand_shape[dim] = phys.size(1)
    return selected.gather(dim, gather_index.expand(expand_shape))


def _xpu_gdn_replayssm_commit_pending(
    *,
    conv_state: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    pending: torch.Tensor,
    pending_len: torch.Tensor,
    conv_pending: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    max_cache_len: int,
    max_spec_len: int,
    conv_base_len: int,
) -> None:
    if num_accepted_tokens is None or state_indices is None:
        return
    n = min(int(num_accepted_tokens.numel()), int(state_indices.numel()))
    if n <= 0:
        return
    if (
        not _gdn_row_trace_bool_env(
            "VLLM_XPU_GDN_REPLAYSSM_COMMIT_TORCH_FALLBACK", False)
        and hasattr(torch.ops._xpu_C, "gdn_replayssm_commit_pending")
    ):
        torch.ops._xpu_C.gdn_replayssm_commit_pending(
            conv_state,
            write_pos,
            cache_base,
            is_flush,
            pending,
            pending_len,
            conv_pending,
            num_accepted_tokens[:n].to(
                dtype=torch.int32, device=conv_state.device).contiguous(),
            state_indices[:n].to(
                dtype=torch.int64, device=conv_state.device).contiguous(),
            max_cache_len,
            max_spec_len,
            conv_base_len,
            0,
        )
        return
    slots = state_indices[:n].to(torch.long)
    valid = (slots > 0) & (slots < int(write_pos.numel()))
    if not torch.any(valid):
        return
    slots = slots[valid]
    active = pending.index_select(0, slots) != 0
    if not torch.any(active):
        return
    slots = slots[active]
    accepted = num_accepted_tokens[:n].to(
        dtype=torch.long, device=slots.device)[valid][active]
    prev_len = pending_len.index_select(0, slots).to(torch.long)
    accepted = torch.clamp(accepted, min=0)
    accepted = torch.minimum(accepted, prev_len)

    if conv_base_len > 0:
        old_conv = conv_state.index_select(
            0, slots)[:, :, :conv_base_len]
        raw = conv_pending.index_select(0, slots)
        history = torch.cat((old_conv.transpose(1, 2).contiguous(), raw), dim=1)
        offsets = torch.arange(conv_base_len, device=slots.device, dtype=torch.long)
        window = accepted.unsqueeze(1) + offsets.unsqueeze(0)
        new_conv = history.gather(
            1, window.unsqueeze(-1).expand(-1, -1, history.size(-1)))
        conv_state.index_copy_(
            0, slots, torch.cat(
                (
                    new_conv.transpose(1, 2).to(conv_state.dtype),
                    conv_state.index_select(
                        0, slots)[:, :, conv_base_len:],
                ),
                dim=2,
            ))

    old_wp = write_pos.index_select(0, slots).to(torch.long)
    old_base = cache_base.index_select(0, slots).to(torch.long)
    old_flush = is_flush.index_select(0, slots) != 0
    flush_now = (accepted > 0) & old_flush
    new_base = torch.where(flush_now, (old_base + old_wp) % max_cache_len,
                           old_base)
    new_wp = torch.where(old_flush, accepted, old_wp + accepted)
    next_flush = (new_wp + 2 * max_spec_len) > max_cache_len

    write_pos.index_copy_(0, slots, new_wp.to(write_pos.dtype))
    cache_base.index_copy_(0, slots, new_base.to(cache_base.dtype))
    is_flush.index_copy_(0, slots, next_flush.to(is_flush.dtype))
    pending.index_fill_(0, slots, 0)


def _xpu_gdn_replayssm_flush_slots(
    *,
    ssm_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    state_indices: torch.Tensor | None,
    null_block_id: int = 0,
) -> None:
    if state_indices is None:
        return
    slots = state_indices.to(torch.long)
    max_cache_len = int(d_cache.size(2))
    safe_slots = torch.clamp(slots, min=0)
    valid = (
        (slots > null_block_id)
        & (write_pos.index_select(0, safe_slots) > 0)
    )
    HV = int(ssm_state.size(1))
    H = int(k_cache.size(1))
    hv_per_h = max(1, HV // H)
    hv_to_h = torch.div(
        torch.arange(HV, device=ssm_state.device),
        hv_per_h,
        rounding_mode="floor",
    ).clamp(max=H - 1)
    C = max_cache_len
    offsets = torch.arange(C, device=ssm_state.device, dtype=torch.long)
    wp = write_pos.index_select(0, safe_slots).to(torch.long)
    base = cache_base.index_select(0, safe_slots).to(torch.long)
    phys = (base.unsqueeze(1) + offsets.unsqueeze(0)) % C
    hist_mask = offsets.unsqueeze(0) < wp.unsqueeze(1)
    hist_mask = hist_mask & valid.unsqueeze(1)

    state = ssm_state.index_select(0, safe_slots).to(torch.float32)
    d_hist = _xpu_gdn_gather_ring(
        d_cache, safe_slots, phys, 2).to(torch.float32)
    k_hist = _xpu_gdn_gather_ring(
        k_cache, safe_slots, phys, 2).to(torch.float32)
    g_hist = _xpu_gdn_gather_ring(
        g_cache, safe_slots, phys, 2).to(torch.float32)
    g_hist = torch.where(hist_mask[:, None, :], g_hist, torch.zeros_like(g_hist))
    g_prefix = torch.cumsum(g_hist, dim=-1)
    g_total = g_hist.sum(dim=-1)
    replay_decay = torch.where(
        hist_mask[:, None, :],
        torch.exp(g_total.unsqueeze(-1) - g_prefix),
        torch.zeros_like(g_hist),
    )
    total_decay = torch.exp(g_total)
    d_scaled = d_hist * replay_decay.unsqueeze(-1)
    k_hv = k_hist.index_select(1, hv_to_h)
    replay_delta = torch.einsum("bhcv,bhck->bhvk", d_scaled, k_hv)
    replay_state = state * total_decay[:, :, None, None] + replay_delta
    ssm_state.index_copy_(0, safe_slots, replay_state.to(ssm_state.dtype))
    cache_base.index_copy_(
        0, safe_slots, ((base + wp) % C).to(cache_base.dtype))
    write_pos.index_fill_(0, safe_slots, 0)
    is_flush.index_fill_(0, safe_slots, 0)


def gdn_replayssm_spec_decode(
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    out: torch.Tensor,
    query_start_loc: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    pending: torch.Tensor,
    pending_len: torch.Tensor,
    write_pending_metadata: bool,
    max_cache_len: int,
    max_spec_len: int,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    layer_name: str = "",
    layer_idx: int | None = None,
) -> torch.Tensor:
    trace_replayssm = bool(
        layer_name and os.environ.get("VLLM_XPU_GDN_SYNC_TRACE_FILE"))

    def sync_trace(stage: str) -> None:
        if trace_replayssm:
            _xpu_gdn_sync_trace(f"replayssm_{stage}", layer_name, layer_idx)

    sync_trace("entry")
    if scale is None:
        scale = checkpoint_state.shape[-1] ** -0.5
    if max_cache_len < 2 * max_spec_len:
        raise ValueError(
            "ReplaySSM spec verify requires ring_len >= 2 * max_spec_len")

    q_3d = q.squeeze(0)
    k_3d = k.squeeze(0)
    v_3d = v.squeeze(0)
    B = int(ssm_state_indices.size(0))
    S = int(max_spec_len)
    HV = int(v_3d.size(1))
    H = int(k_3d.size(1))
    V = int(v_3d.size(2))
    K = int(k_3d.size(2))
    C = int(max_cache_len)
    if B <= 0 or S <= 0:
        return out
    if (
        not _gdn_row_trace_bool_env(
            "VLLM_XPU_GDN_REPLAYSSM_TORCH_FALLBACK", False)
        and hasattr(torch.ops._xpu_C, "gdn_replayssm_spec_decode")
        and max_spec_len <= 4
        and max_cache_len in (2, 4, 8)
    ):
        sync_trace("native_entry")
        torch.ops._xpu_C.gdn_replayssm_spec_decode(
            out,
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            a.contiguous(),
            b.contiguous(),
            A_log.contiguous(),
            dt_bias.contiguous(),
            checkpoint_state,
            d_cache,
            k_cache,
            g_cache,
            query_start_loc.contiguous(),
            ssm_state_indices.contiguous(),
            write_pos,
            cache_base,
            is_flush,
            pending,
            pending_len,
            write_pending_metadata,
            max_cache_len,
            max_spec_len,
            float(scale),
            use_qk_l2norm_in_kernel,
            null_block_id,
        )
        sync_trace("native_done")
        return out

    q_pad, valid_tokens, token_indices = _xpu_gdn_gather_padded_spec(
        q_3d, query_start_loc, B, S)
    k_pad, _, _ = _xpu_gdn_gather_padded_spec(k_3d, query_start_loc, B, S)
    v_pad, _, _ = _xpu_gdn_gather_padded_spec(v_3d, query_start_loc, B, S)
    a_pad, _, _ = _xpu_gdn_gather_padded_spec(a, query_start_loc, B, S)
    b_pad, _, _ = _xpu_gdn_gather_padded_spec(b, query_start_loc, B, S)
    valid_slots = ssm_state_indices.to(torch.long) > null_block_id
    valid_tokens = valid_tokens & valid_slots.unsqueeze(1)
    sync_trace("gather_inputs")

    q_f = q_pad.to(torch.float32)
    k_f = k_pad.to(torch.float32)
    if use_qk_l2norm_in_kernel:
        q_f = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + 1e-6)
        k_f = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + 1e-6)
    q_f = (q_f * scale).to(q_3d.dtype).to(torch.float32)
    k_f = k_f.to(k_3d.dtype).to(torch.float32)
    v_f = v_pad.to(torch.float32)

    hv_per_h = max(1, HV // H)
    hv_to_h = torch.div(
        torch.arange(HV, device=q.device),
        hv_per_h,
        rounding_mode="floor",
    ).clamp(max=H - 1)
    q_hv = q_f.index_select(2, hv_to_h)
    k_hv = k_f.index_select(2, hv_to_h)
    sync_trace("normalize")

    x = a_pad.to(torch.float32) + dt_bias.to(torch.float32).view(1, 1, HV)
    softplus_x = torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)
    g_s = -torch.exp(A_log.to(torch.float32)).view(1, 1, HV) * softplus_x
    beta_s = torch.sigmoid(b_pad.to(torch.float32))
    g_s = torch.where(valid_tokens.unsqueeze(-1), g_s, torch.zeros_like(g_s))
    beta_s = torch.where(
        valid_tokens.unsqueeze(-1), beta_s, torch.zeros_like(beta_s))
    G_s = torch.cumsum(g_s, dim=1)
    expG_s = torch.exp(G_s)
    sync_trace("decays")

    slots = torch.clamp(ssm_state_indices.to(torch.long), min=0)
    state = checkpoint_state.index_select(0, slots).to(q_3d.dtype).to(
        torch.float32)
    state = torch.where(
        valid_slots.view(B, 1, 1, 1), state, torch.zeros_like(state))

    offsets = torch.arange(C, device=q.device, dtype=torch.long)
    wp = write_pos.index_select(0, slots).to(torch.long)
    base = cache_base.index_select(0, slots).to(torch.long)
    hist_mask = offsets.unsqueeze(0) < wp.unsqueeze(1)
    hist_mask = hist_mask & valid_slots.unsqueeze(1)
    phys = (base.unsqueeze(1) + offsets.unsqueeze(0)) % C

    d_hist = _xpu_gdn_gather_ring(d_cache, slots, phys, 2).to(torch.float32)
    k_hist = _xpu_gdn_gather_ring(k_cache, slots, phys, 2).to(torch.float32)
    g_hist = _xpu_gdn_gather_ring(g_cache, slots, phys, 2).to(torch.float32)
    sync_trace("gather_history")
    g_hist = torch.where(hist_mask[:, None, :], g_hist, torch.zeros_like(g_hist))
    g_prefix = torch.cumsum(g_hist, dim=-1)
    g_total = g_hist.sum(dim=-1)
    replay_decay = torch.where(
        hist_mask[:, None, :],
        torch.exp(g_total.unsqueeze(-1) - g_prefix),
        torch.zeros_like(g_hist),
    )
    total_decay = torch.exp(g_total)
    d_scaled = (d_hist * replay_decay.unsqueeze(-1)).to(q_3d.dtype).to(
        torch.float32)
    k_hist_hv = k_hist.index_select(1, hv_to_h)

    base_q = torch.einsum("bhvk,bshk->bshv", state, q_hv)
    base_k = torch.einsum("bhvk,bshk->bshv", state, k_hv)
    hist_scores_q = torch.einsum("bhck,bshk->bhcs", k_hist_hv, q_hv)
    hist_scores_k = torch.einsum("bhck,bshk->bhcs", k_hist_hv, k_hv)
    hist_q = torch.einsum("bhcv,bhcs->bshv", d_scaled, hist_scores_q)
    hist_k = torch.einsum("bhcv,bhcs->bshv", d_scaled, hist_scores_k)
    hw_q = total_decay[:, None, :, None] * base_q + hist_q
    hw_k = total_decay[:, None, :, None] * base_k + hist_k
    sync_trace("history_replay")

    flush_mask = (is_flush.index_select(0, slots) != 0) & valid_slots
    replay_delta = torch.einsum("bhcv,bhck->bhvk", d_scaled, k_hist_hv)
    replay_state = state * total_decay[:, :, None, None] + replay_delta
    checkpoint_update = torch.where(
        flush_mask.view(B, 1, 1, 1), replay_state, state)
    checkpoint_state.index_copy_(
        0, slots, checkpoint_update.to(checkpoint_state.dtype))
    flush_q = torch.einsum("bhvk,bshk->bshv", replay_state, q_hv)
    flush_k = torch.einsum("bhvk,bshk->bshv", replay_state, k_hv)
    hw_q = torch.where(flush_mask.view(B, 1, 1, 1), flush_q, hw_q)
    hw_k = torch.where(flush_mask.view(B, 1, 1, 1), flush_k, hw_k)
    sync_trace("flush")

    kk_mat = torch.einsum("bihk,bjhk->bhij", k_hv, k_hv)
    kq_mat = torch.einsum("bihk,bjhk->bhij", k_hv, q_hv)
    seq = torch.arange(S, device=q.device)
    valid_i = valid_tokens[:, None, :, None]
    valid_j = valid_tokens[:, None, None, :]
    lower = seq[:, None] > seq[None, :]
    causal = seq[:, None] <= seq[None, :]
    G_h = G_s.permute(0, 2, 1)
    beta_h = beta_s.permute(0, 2, 1)
    A_mat = torch.where(
        lower.view(1, 1, S, S) & valid_i & valid_j,
        beta_h[:, :, :, None] * torch.exp(G_h[:, :, :, None] -
                                          G_h[:, :, None, :]) * kk_mat,
        torch.zeros_like(kk_mat),
    )
    sync_trace("a_matrix")
    eye = torch.eye(S, dtype=torch.float32, device=q.device).view(1, 1, S, S)
    # (I + A)^-1 for strictly-lower A.  This finite Neumann series avoids
    # torch.linalg.solve_triangular, which is not reliable on this XPU path.
    inv_t = eye.expand(B, HV, S, S).clone()
    term = inv_t
    neg_a = -A_mat
    for _ in range(1, S):
        term = torch.matmul(term, neg_a)
        inv_t = inv_t + term
    sync_trace("inverse")

    R = beta_s.unsqueeze(-1) * (v_f - expG_s.unsqueeze(-1) * hw_k)
    D_spec = torch.einsum("bhji,bjhv->bihv", inv_t, R)
    sync_trace("d_spec")

    F_mat = torch.where(
        causal.view(1, 1, S, S) & valid_i & valid_j,
        torch.exp(G_h[:, :, None, :] - G_h[:, :, :, None]) * kq_mat,
        torch.zeros_like(kq_mat),
    )
    DF = torch.einsum(
        "bhjv,bhji->bihv",
        D_spec.permute(0, 2, 1, 3),
        F_mat,
    )
    out_pad = expG_s.unsqueeze(-1) * hw_q + DF
    out_pad = torch.where(
        valid_tokens[:, :, None, None], out_pad, torch.zeros_like(out_pad))
    sync_trace("output")

    out_flat = out.squeeze(0)
    if out_flat.size(0) == B * S:
        out.copy_(out_pad.reshape(1, B * S, HV, V).to(out.dtype))
    else:
        flat_valid = valid_tokens.reshape(-1)
        safe_out_indices = torch.where(
            flat_valid,
            token_indices.reshape(-1),
            torch.zeros((), dtype=torch.long, device=q.device),
        ).to(torch.long)
        out_values = torch.where(
            flat_valid.view(B * S, 1, 1),
            out_pad.reshape(B * S, HV, V),
            torch.zeros((B * S, HV, V),
                        dtype=out_pad.dtype,
                        device=out_pad.device),
        ).to(out.dtype)
        out_flat.zero_()
        out_flat.index_add_(0, safe_out_indices, out_values)
    sync_trace("output_write")

    spec_pos = wp.unsqueeze(1) + seq.view(1, S)
    phys_spec = (base.unsqueeze(1) + spec_pos) % C
    store_mask = valid_tokens & (spec_pos < C)

    d_slots = d_cache.index_select(0, slots).clone()
    d_index = phys_spec[:, None, :, None].expand(B, HV, S, V)
    d_existing = d_slots.gather(2, d_index)
    d_updates = torch.where(
        store_mask[:, None, :, None],
        D_spec.permute(0, 2, 1, 3).to(d_cache.dtype),
        d_existing,
    )
    d_slots.scatter_(2, d_index, d_updates)
    d_cache.index_copy_(0, slots, d_slots)
    sync_trace("d_cache_write")

    k_slots = k_cache.index_select(0, slots).clone()
    k_index = phys_spec[:, None, :, None].expand(B, H, S, K)
    k_existing = k_slots.gather(2, k_index)
    k_updates = torch.where(
        store_mask[:, None, :, None],
        k_f.permute(0, 2, 1, 3).to(k_cache.dtype),
        k_existing,
    )
    k_slots.scatter_(2, k_index, k_updates)
    k_cache.index_copy_(0, slots, k_slots)
    sync_trace("k_cache_write")

    g_slots = g_cache.index_select(0, slots).clone()
    g_index = phys_spec[:, None, :].expand(B, HV, S)
    g_existing = g_slots.gather(2, g_index)
    g_updates = torch.where(
        store_mask[:, None, :],
        g_s.permute(0, 2, 1).to(g_cache.dtype),
        g_existing,
    )
    g_slots.scatter_(2, g_index, g_updates)
    g_cache.index_copy_(0, slots, g_slots)
    sync_trace("g_cache_write")
    if write_pending_metadata:
        seq_lens = (query_start_loc[1:B + 1] - query_start_loc[:B]).to(
            pending_len.dtype)
        active_slots = slots[valid_slots]
        pending.index_fill_(0, active_slots, 1)
        pending_len.index_copy_(0, active_slots, seq_lens[valid_slots])
    return out


def _xpu_gdn_mirror_prefill_spec_state(
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor | None,
    ssm_source_state: torch.Tensor | None = None,
) -> None:
    if state_indices is None or state_indices.ndim != 2:
        return
    if state_indices.size(1) <= 1:
        return
    src_all = state_indices[:, 0].to(torch.long)
    source_rows = torch.arange(
        state_indices.size(0),
        dtype=torch.long,
        device=state_indices.device,
    )
    for col in range(1, state_indices.size(1)):
        dest_all = state_indices[:, col].to(torch.long)
        mirror_mask = (src_all > 0) & (dest_all > 0) & (src_all != dest_all)
        if not torch.any(mirror_mask):
            continue
        src = src_all[mirror_mask]
        dest = dest_all[mirror_mask]
        conv_state.index_copy_(0, dest,
                               conv_state.index_select(0, src).clone())
        if ssm_source_state is None:
            ssm_state[dest] = ssm_state.index_select(0, src).clone()
        else:
            rows = source_rows[mirror_mask]
            ssm_state[dest] = ssm_source_state.index_select(
                0, rows).clone()


def _xpu_gdn_pair_accepted_counts(
    pair_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    if num_accepted_tokens is not None:
        return num_accepted_tokens[: pair_indices.size(0)].to(
            dtype=torch.int32, device=pair_indices.device
        )
    dest = pair_indices[:, 0].to(torch.long)
    src = pair_indices[:, 1].to(torch.long)
    accepted = torch.where(src != dest, 2, 1)
    return accepted.to(dtype=torch.int32, device=pair_indices.device)


def _xpu_gdn_running_state_pair_indices(
    dest_indices: torch.Tensor | None,
    source_indices: torch.Tensor | None,
    num_tokens: int,
) -> torch.Tensor | None:
    if source_indices is None or dest_indices is None or num_tokens <= 0:
        return None
    n = min(num_tokens, dest_indices.numel(), source_indices.numel())
    if n <= 0:
        return None
    return torch.stack(
        (
            dest_indices[:n].to(torch.int32),
            source_indices[:n].to(torch.int32),
        ),
        dim=1,
    ).contiguous()


def _xpu_gdn_offset_tensor(
    pair_indices: torch.Tensor,
    value: int,
) -> torch.Tensor:
    return torch.full(
        (pair_indices.size(0),),
        value,
        dtype=torch.int32,
        device=pair_indices.device,
    )


def _xpu_gdn_prefill_fallback_trace_write(
    *,
    stage,
    trace_enabled,
    trace_context,
    layer_name,
    attn_metadata,
    tensors,
    conv_state,
    ssm_state,
    non_spec_state_indices_tensor,
):
    if not trace_enabled:
        return
    try:
        from vllm._xpu_ops import (
            _xpu_gdn_selected_state_digest,
            _xpu_gdn_tensor_digest,
            _xpu_gdn_trace_int_env,
        )

        head_limit = max(
            0, _xpu_gdn_trace_int_env("VLLM_XPU_GDN_TRACE_TENSOR_LIMIT", 8)
        )
        state_limit = max(
            1, _xpu_gdn_trace_int_env("VLLM_XPU_GDN_TRACE_STATE_LIMIT", 2)
        )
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
            "tensors": {
                name: _xpu_gdn_tensor_digest(
                    tensor, head_limit=head_limit, include_head=True
                )
                for name, tensor in tensors.items()
            },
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
    except Exception:
        logger.exception("Failed to write XPU GDN prefill fallback trace")


def fi_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
):
    from flashinfer.gdn_prefill import (
        chunk_gated_delta_rule as chunk_gated_delta_rule_fi,
    )

    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q)
        k = l2norm_fwd(k)

    # use flashinfer implementation
    q = q.squeeze(0).contiguous()
    k = k.squeeze(0).contiguous()
    v = v.squeeze(0).contiguous()

    g = g.squeeze(0).contiguous()
    beta = beta.squeeze(0).contiguous()
    fi_state = initial_state.to(torch.float32)
    fi_g = g.to(torch.float32)
    fi_beta = beta.to(torch.float32)
    result = chunk_gated_delta_rule_fi(
        q=q,
        k=k,
        v=v,
        g=torch.exp(fi_g),
        beta=fi_beta,
        initial_state=fi_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    # FlashInfer returns (output, state) when output_final_state=True,
    # or just output when output_final_state=False.
    # Unsqueeze back to 4D (1, L, H, D) to match fla output format
    if output_final_state:
        output, final_state = result
        return output.unsqueeze(0), final_state
    else:
        return result.unsqueeze(0), None


@CustomOp.register("chunk_gated_delta_rule")
class ChunkGatedDeltaRule(CustomOp):
    def __init__(self) -> None:
        super().__init__()
        additional_config = get_current_vllm_config().additional_config
        assert isinstance(additional_config, dict)
        backend_cfg = additional_config.get("gdn_prefill_backend", "auto")
        backend = str(backend_cfg).strip().lower()

        supports_flashinfer = (
            current_platform.is_cuda() and current_platform.is_device_capability(90)
        )

        if backend == "flashinfer":
            use_flashinfer = supports_flashinfer
            if not use_flashinfer:
                logger.warning_once(
                    "GDN prefill backend 'flashinfer' is selected but "
                    "cannot use this kernel on the current platform. "
                    "Falling back to Triton/FLA."
                )
        elif backend == "triton":
            use_flashinfer = False
        else:
            use_flashinfer = supports_flashinfer

        if use_flashinfer:
            logger.info_once("Using FlashInfer GDN prefill kernel")
            logger.info_once(
                "FlashInfer GDN prefill kernel is JIT-compiled; first run may "
                "take a while to compile. Set `--gdn-prefill-backend triton` to "
                "avoid JIT compile time.",
            )
        else:
            logger.info_once("Using Triton/FLA GDN prefill kernel")

        self._forward_method = (
            self.forward_cuda if use_flashinfer else self.forward_native
        )

    def forward_cuda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
    ):
        return fi_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    def forward_native(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
    ):
        return fla_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )


@PluggableLayer.register("gated_delta_net_attention")
class GatedDeltaNetAttention(PluggableLayer, MambaBase):
    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_dtype(self) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            self.num_spec,
        )

    def __init__(
        self,
        config: Qwen3NextConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        create_in_proj_qkvz: bool = True,
        gqa_interleaved_layout=False,
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = extract_layer_index(prefix)
        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.layer_norm_epsilon = config.rms_norm_eps
        self.prefix = prefix
        self.config = config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.speculative_config = vllm_config.speculative_config
        self.num_spec = (
            self.speculative_config.num_speculative_tokens
            if self.speculative_config
            else 0
        )
        self.gqa_interleaved_layout = gqa_interleaved_layout
        self._forward_method = (
            self.forward_xpu if current_platform.is_xpu() else self.forward_cuda
        )

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_kernel_size,
            output_size=self.conv_dim,
            bias=False,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)

        # projection of the input hidden states
        # Qwen3-Next and Qwen3.5 has a different qkv_proj layout,
        # we need to create qkvz_proj adaptively here.
        # When create_in_proj_qkvz is False (e.g. LoRA enabled in Qwen3.5),
        # in_proj_qkv and in_proj_z are created separately instead.
        if create_in_proj_qkvz:
            self.in_proj_qkvz = self.create_qkvz_proj(
                hidden_size=self.hidden_size,
                key_dim=self.key_dim,
                value_dim=self.value_dim,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_qkvz",
            )
        else:
            # LoRA case (Qwen3.5 only): keep q/k/v and z as separate modules
            # so that LoRA adapters can be applied independently.
            self.in_proj_qkv = MergedColumnParallelLinear(
                input_size=self.hidden_size,
                output_sizes=[self.key_dim, self.key_dim, self.value_dim],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_qkv",
            )
            self.in_proj_z = ColumnParallelLinear(
                input_size=self.hidden_size,
                output_size=self.value_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_z",
            )
        # ba_proj doesn't support blockwise fp8 quantization.
        # Qwen3-Next and Qwen3.5 have different in_proj_ba checkpoint
        # layouts, so we use a factory method to create the projection.
        self.in_proj_ba = self.create_ba_proj(
            hidden_size=self.hidden_size,
            num_v_heads=self.num_v_heads,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj_ba",
        )

        query_key_settings = (self.key_dim, 0, False)
        value_settings = (self.value_dim, 0, False)

        self.conv1d.weight.weight_loader = mamba_v2_sharded_weight_loader(
            [
                query_key_settings,
                query_key_settings,
                value_settings,
            ],
            self.tp_size,
            self.tp_rank,
        )

        # selective projection used to make dt, B and C input dependent

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(
            torch.ones(self.num_v_heads // self.tp_size),
        )
        self.A_log = nn.Parameter(
            torch.empty(
                divide(self.num_v_heads, self.tp_size),
                dtype=torch.float32,
            )
        )

        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        output_gate_type = getattr(config, "output_gate_type", "silu")
        if output_gate_type == "swish":
            output_gate_type = "silu"
        assert output_gate_type in ["silu", "swish", "sigmoid"], (
            f"unsupported {output_gate_type=}"
        )

        self.norm = RMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            group_size=None,
            norm_before_gate=True,
            activation=output_gate_type,
            device=current_platform.current_device(),
        )

        self.out_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        self.chunk_gated_delta_rule = ChunkGatedDeltaRule()
        self.enable_packed_recurrent_decode = (
            envs.VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE
        )
        xpu_gdn_reuse_qkvz_ba_quant_mode = (
            envs.VLLM_XPU_GDN_REUSE_QKVZ_BA_QUANT
        )
        self.xpu_reuse_qkvz_ba_quant_mode = xpu_gdn_reuse_qkvz_ba_quant_mode
        self.xpu_reuse_qkvz_ba_quant = current_platform.is_xpu() and (
            xpu_gdn_reuse_qkvz_ba_quant_mode
            in ("1", "true", "clone", "clone-ba", "clone-qkvz")
        )
        self._gdn_replayssm_spec_cache_len = 0
        self._gdn_replayssm_spec_max_spec_len = 0
        self._gdn_replayssm_d_cache: torch.Tensor | None = None
        self._gdn_replayssm_k_cache: torch.Tensor | None = None
        self._gdn_replayssm_g_cache: torch.Tensor | None = None
        self._gdn_replayssm_write_pos: torch.Tensor | None = None
        self._gdn_replayssm_cache_base: torch.Tensor | None = None
        self._gdn_replayssm_is_flush: torch.Tensor | None = None
        self._gdn_replayssm_pending: torch.Tensor | None = None
        self._gdn_replayssm_pending_len: torch.Tensor | None = None
        self._gdn_replayssm_conv_pending: torch.Tensor | None = None

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def _ensure_gdn_replayssm_spec_state(
        self,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        max_spec_len: int,
    ) -> None:
        cache_len = _xpu_gdn_replayssm_cache_len(max_spec_len)
        num_slots = int(ssm_state.size(0))
        HV = int(ssm_state.size(1))
        V = int(ssm_state.size(2))
        K = int(ssm_state.size(3))
        H = self.num_k_heads // self.tp_size
        conv_dim = int(conv_state.size(1))
        needs_alloc = (
            self._gdn_replayssm_d_cache is None
            or self._gdn_replayssm_d_cache.device != ssm_state.device
            or self._gdn_replayssm_d_cache.size(0) != num_slots
            or self._gdn_replayssm_spec_cache_len != cache_len
            or self._gdn_replayssm_spec_max_spec_len != max_spec_len
        )
        if not needs_alloc:
            return
        self._gdn_replayssm_spec_cache_len = cache_len
        self._gdn_replayssm_spec_max_spec_len = max_spec_len
        self._gdn_replayssm_d_cache = torch.zeros(
            (num_slots, HV, cache_len, V),
            dtype=ssm_state.dtype,
            device=ssm_state.device,
        )
        self._gdn_replayssm_k_cache = torch.zeros(
            (num_slots, H, cache_len, K),
            dtype=ssm_state.dtype,
            device=ssm_state.device,
        )
        self._gdn_replayssm_g_cache = torch.zeros(
            (num_slots, HV, cache_len),
            dtype=torch.float32,
            device=ssm_state.device,
        )
        self._gdn_replayssm_write_pos = torch.zeros(
            (num_slots,), dtype=torch.int32, device=ssm_state.device)
        self._gdn_replayssm_cache_base = torch.zeros(
            (num_slots,), dtype=torch.int32, device=ssm_state.device)
        init_flush = 1 if 2 * max_spec_len > cache_len else 0
        self._gdn_replayssm_is_flush = torch.full(
            (num_slots,), init_flush, dtype=torch.int8, device=ssm_state.device)
        self._gdn_replayssm_pending = torch.zeros(
            (num_slots,), dtype=torch.int8, device=ssm_state.device)
        self._gdn_replayssm_pending_len = torch.zeros(
            (num_slots,), dtype=torch.int32, device=ssm_state.device)
        self._gdn_replayssm_conv_pending = torch.zeros(
            (num_slots, max_spec_len, conv_dim),
            dtype=conv_state.dtype,
            device=conv_state.device,
        )

    def _copy_gdn_replayssm_spec_slot(
        self,
        src_state_index: int,
        dst_state_index: int,
    ) -> None:
        if src_state_index == dst_state_index:
            return
        if (
            self._gdn_replayssm_d_cache is None
            or self._gdn_replayssm_k_cache is None
            or self._gdn_replayssm_g_cache is None
            or self._gdn_replayssm_write_pos is None
            or self._gdn_replayssm_cache_base is None
            or self._gdn_replayssm_is_flush is None
            or self._gdn_replayssm_pending is None
            or self._gdn_replayssm_pending_len is None
            or self._gdn_replayssm_conv_pending is None
        ):
            return
        device = self._gdn_replayssm_write_pos.device
        src = torch.tensor([src_state_index], dtype=torch.long, device=device)
        dst = torch.tensor([dst_state_index], dtype=torch.long, device=device)
        if (
            not _gdn_row_trace_bool_env(
                "VLLM_XPU_GDN_REPLAYSSM_SLOT_MGMT_TORCH_FALLBACK",
                False,
            )
            and hasattr(torch.ops._xpu_C, "gdn_replayssm_copy_slots")
        ):
            torch.ops._xpu_C.gdn_replayssm_copy_slots(
                self._gdn_replayssm_d_cache,
                self._gdn_replayssm_k_cache,
                self._gdn_replayssm_g_cache,
                self._gdn_replayssm_write_pos,
                self._gdn_replayssm_cache_base,
                self._gdn_replayssm_is_flush,
                self._gdn_replayssm_pending,
                self._gdn_replayssm_pending_len,
                self._gdn_replayssm_conv_pending,
                src,
                dst,
                0,
            )
            return
        self._gdn_replayssm_d_cache.index_copy_(
            0, dst, self._gdn_replayssm_d_cache.index_select(0, src))
        self._gdn_replayssm_k_cache.index_copy_(
            0, dst, self._gdn_replayssm_k_cache.index_select(0, src))
        self._gdn_replayssm_g_cache.index_copy_(
            0, dst, self._gdn_replayssm_g_cache.index_select(0, src))
        self._gdn_replayssm_write_pos.index_copy_(
            0, dst, self._gdn_replayssm_write_pos.index_select(0, src))
        self._gdn_replayssm_cache_base.index_copy_(
            0, dst, self._gdn_replayssm_cache_base.index_select(0, src))
        self._gdn_replayssm_is_flush.index_copy_(
            0, dst, self._gdn_replayssm_is_flush.index_select(0, src))
        self._gdn_replayssm_pending.index_copy_(
            0, dst, self._gdn_replayssm_pending.index_select(0, src))
        self._gdn_replayssm_pending_len.index_copy_(
            0, dst, self._gdn_replayssm_pending_len.index_select(0, src))
        self._gdn_replayssm_conv_pending.index_copy_(
            0, dst, self._gdn_replayssm_conv_pending.index_select(0, src))

    def _reset_gdn_replayssm_spec_slots(
        self,
        state_indices: torch.Tensor | None,
    ) -> None:
        if (
            state_indices is None
            or self._gdn_replayssm_write_pos is None
            or self._gdn_replayssm_cache_base is None
            or self._gdn_replayssm_is_flush is None
            or self._gdn_replayssm_pending is None
            or self._gdn_replayssm_pending_len is None
        ):
            return
        slots = state_indices.reshape(-1).to(torch.long)
        slots = slots[slots > 0]
        if int(slots.numel()) == 0:
            return
        init_flush = (
            1
            if 2 * self._gdn_replayssm_spec_max_spec_len
            > self._gdn_replayssm_spec_cache_len
            else 0
        )
        slots = slots.contiguous()
        if (
            not _gdn_row_trace_bool_env(
                "VLLM_XPU_GDN_REPLAYSSM_SLOT_MGMT_TORCH_FALLBACK",
                False,
            )
            and hasattr(torch.ops._xpu_C, "gdn_replayssm_reset_slots")
        ):
            torch.ops._xpu_C.gdn_replayssm_reset_slots(
                self._gdn_replayssm_write_pos,
                self._gdn_replayssm_cache_base,
                self._gdn_replayssm_is_flush,
                self._gdn_replayssm_pending,
                self._gdn_replayssm_pending_len,
                slots,
                init_flush,
                0,
            )
            return
        self._gdn_replayssm_write_pos.index_fill_(0, slots, 0)
        self._gdn_replayssm_cache_base.index_fill_(0, slots, 0)
        self._gdn_replayssm_is_flush.index_fill_(0, slots, init_flush)
        self._gdn_replayssm_pending.index_fill_(0, slots, 0)
        self._gdn_replayssm_pending_len.index_fill_(0, slots, 0)

    def _clear_gdn_replayssm_spec_state(
        self,
        state_indices: torch.Tensor | None = None,
    ) -> None:
        if (
            self._gdn_replayssm_d_cache is None
            or self._gdn_replayssm_k_cache is None
            or self._gdn_replayssm_g_cache is None
            or self._gdn_replayssm_write_pos is None
            or self._gdn_replayssm_cache_base is None
            or self._gdn_replayssm_is_flush is None
            or self._gdn_replayssm_pending is None
            or self._gdn_replayssm_pending_len is None
            or self._gdn_replayssm_conv_pending is None
        ):
            return
        init_flush = (
            1
            if 2 * self._gdn_replayssm_spec_max_spec_len
            > self._gdn_replayssm_spec_cache_len
            else 0
        )
        if state_indices is None:
            self._gdn_replayssm_d_cache.zero_()
            self._gdn_replayssm_k_cache.zero_()
            self._gdn_replayssm_g_cache.zero_()
            self._gdn_replayssm_write_pos.zero_()
            self._gdn_replayssm_cache_base.zero_()
            self._gdn_replayssm_is_flush.fill_(init_flush)
            self._gdn_replayssm_pending.zero_()
            self._gdn_replayssm_pending_len.zero_()
            self._gdn_replayssm_conv_pending.zero_()
            return
        else:
            slots = state_indices.reshape(-1).to(
                device=self._gdn_replayssm_write_pos.device,
                dtype=torch.long,
            )
            slots = slots[
                (slots >= 0) & (slots < self._gdn_replayssm_write_pos.numel())
            ]
        if int(slots.numel()) == 0:
            return
        self._gdn_replayssm_d_cache.index_fill_(0, slots, 0)
        self._gdn_replayssm_k_cache.index_fill_(0, slots, 0)
        self._gdn_replayssm_g_cache.index_fill_(0, slots, 0)
        self._gdn_replayssm_write_pos.index_fill_(0, slots, 0)
        self._gdn_replayssm_cache_base.index_fill_(0, slots, 0)
        self._gdn_replayssm_is_flush.index_fill_(0, slots, init_flush)
        self._gdn_replayssm_pending.index_fill_(0, slots, 0)
        self._gdn_replayssm_pending_len.index_fill_(0, slots, 0)
        self._gdn_replayssm_conv_pending.index_fill_(0, slots, 0)

    def _commit_gdn_replayssm_pending(
        self,
        conv_state: torch.Tensor,
        num_accepted_tokens: torch.Tensor | None,
        state_indices: torch.Tensor | None,
    ) -> None:
        if (
            self._gdn_replayssm_write_pos is None
            or self._gdn_replayssm_cache_base is None
            or self._gdn_replayssm_is_flush is None
            or self._gdn_replayssm_pending is None
            or self._gdn_replayssm_pending_len is None
            or self._gdn_replayssm_conv_pending is None
        ):
            return
        _gdn_replayssm_commit_trace(
            stage="replayssm_commit_pending_before",
            layer_name=self.prefix,
            layer_idx=self.layer_idx,
            num_accepted_tokens=num_accepted_tokens,
            state_indices=state_indices,
            conv_state=conv_state,
            d_cache=self._gdn_replayssm_d_cache,
            k_cache=self._gdn_replayssm_k_cache,
            g_cache=self._gdn_replayssm_g_cache,
            conv_pending=self._gdn_replayssm_conv_pending,
            write_pos=self._gdn_replayssm_write_pos,
            cache_base=self._gdn_replayssm_cache_base,
            is_flush=self._gdn_replayssm_is_flush,
            pending=self._gdn_replayssm_pending,
            pending_len=self._gdn_replayssm_pending_len,
        )
        _xpu_gdn_replayssm_commit_pending(
            conv_state=conv_state,
            write_pos=self._gdn_replayssm_write_pos,
            cache_base=self._gdn_replayssm_cache_base,
            is_flush=self._gdn_replayssm_is_flush,
            pending=self._gdn_replayssm_pending,
            pending_len=self._gdn_replayssm_pending_len,
            conv_pending=self._gdn_replayssm_conv_pending,
            num_accepted_tokens=num_accepted_tokens,
            state_indices=state_indices,
            max_cache_len=self._gdn_replayssm_spec_cache_len,
            max_spec_len=self._gdn_replayssm_spec_max_spec_len,
            conv_base_len=self.conv_kernel_size - 1,
        )
        _gdn_replayssm_commit_trace(
            stage="replayssm_commit_pending_after",
            layer_name=self.prefix,
            layer_idx=self.layer_idx,
            num_accepted_tokens=num_accepted_tokens,
            state_indices=state_indices,
            conv_state=conv_state,
            d_cache=self._gdn_replayssm_d_cache,
            k_cache=self._gdn_replayssm_k_cache,
            g_cache=self._gdn_replayssm_g_cache,
            conv_pending=self._gdn_replayssm_conv_pending,
            write_pos=self._gdn_replayssm_write_pos,
            cache_base=self._gdn_replayssm_cache_base,
            is_flush=self._gdn_replayssm_is_flush,
            pending=self._gdn_replayssm_pending,
            pending_len=self._gdn_replayssm_pending_len,
        )

    def _flush_gdn_replayssm_slots(
        self,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor | None,
    ) -> None:
        if (
            self._gdn_replayssm_d_cache is None
            or self._gdn_replayssm_k_cache is None
            or self._gdn_replayssm_g_cache is None
            or self._gdn_replayssm_write_pos is None
            or self._gdn_replayssm_cache_base is None
            or self._gdn_replayssm_is_flush is None
        ):
            return
        _xpu_gdn_replayssm_flush_slots(
            ssm_state=ssm_state,
            d_cache=self._gdn_replayssm_d_cache,
            k_cache=self._gdn_replayssm_k_cache,
            g_cache=self._gdn_replayssm_g_cache,
            write_pos=self._gdn_replayssm_write_pos,
            cache_base=self._gdn_replayssm_cache_base,
            is_flush=self._gdn_replayssm_is_flush,
            state_indices=state_indices,
        )

    def create_qkvz_proj(
        self,
        hidden_size: int,
        key_dim: int,
        value_dim: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:
        # When gqa_interleaved_layout=True (Qwen3-Next), qkvz weights are
        # stored as a single fused tensor with interleaved GQA layout, so we
        # use one output shard to preserve the interleaving across TP ranks.
        # When gqa_interleaved_layout=False (Qwen3.5), the checkpoint has
        # separate q, k, v, z weights, so we use 4 independent output sizes.
        output_sizes = (
            [sum((key_dim, key_dim, value_dim, value_dim))]
            if self.gqa_interleaved_layout
            else [key_dim, key_dim, value_dim, value_dim]
        )
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def create_ba_proj(
        self,
        hidden_size: int,
        num_v_heads: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:
        # When gqa_interleaved_layout=True (Qwen3-Next), in_proj_ba is stored
        # as a single fused weight [b_g0, a_g0, b_g1, a_g1, ...] interleaved
        # by key-head group; a single output shard preserves this across TP.
        # When gqa_interleaved_layout=False (Qwen3.5), in_proj_b and in_proj_a
        # are separate checkpoint weights, so we use 2 independent output sizes.
        output_sizes = (
            [num_v_heads * 2] if self.gqa_interleaved_layout else [num_v_heads] * 2
        )
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def fix_query_key_value_ordering(
        self,
        mixed_qkvz: torch.Tensor,
        mixed_ba: torch.Tensor,
    ):
        """
        Derives `query`, `key` and `value` tensors from `mixed_qkvzba`.
        """
        new_tensor_shape_qkvz = mixed_qkvz.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            (
                self.head_k_dim
                + self.head_k_dim
                + (self.head_v_dim + self.head_v_dim)
                * self.num_v_heads
                // self.num_k_heads
            ),
        )
        new_tensor_shape_ba = mixed_ba.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            2 * self.num_v_heads // self.num_k_heads,
        )

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)

        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [
            self.num_v_heads // self.num_k_heads,
            self.num_v_heads // self.num_k_heads,
        ]

        # [b, sq, ng, (hn + hn + np/ng * hn + np/ng + np/ng)]
        # --> [b, sq, ng, hn], [b, sq, ng, hn], [b, sq, ng, np/ng * hn],
        #  [b, sq, ng, np/ng * hn], [b, sq, ng, np/ng], [b, sq, ng, np/ng]
        (query, key, value, z) = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=2)
        (b, a) = torch.split(mixed_ba, split_arg_list_ba, dim=2)

        # [b, sq, ng, np/ng * hn] -> [b, sq, np, hn]
        value = value.reshape(value.size(0), -1, self.head_v_dim)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        b = b.reshape(b.size(0), self.num_v_heads // self.tp_size)
        a = a.reshape(a.size(0), self.num_v_heads // self.tp_size)

        return query, key, value, z, b, a

    def rearrange_mixed_qkv(self, mixed_qkv):
        if mixed_qkv is None:
            return None, None, None
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.key_dim // self.tp_size,
                self.key_dim // self.tp_size,
                self.value_dim // self.tp_size,
            ],
            dim=-1,
        )
        query, key = map(
            lambda x: rearrange(x, "l (h d) -> 1 l h d", d=self.head_k_dim),
            (query, key),
        )
        value = rearrange(value, "l (h d) -> 1 l h d", d=self.head_v_dim)
        return query.contiguous(), key.contiguous(), value.contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ):
        self._forward_method(hidden_states, output)

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ):
        """
        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection
        """
        num_tokens = hidden_states.size(0)
        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        if hasattr(self, "in_proj_qkv"):
            # LoRA path (Qwen3.5 only): separate in_proj_qkv and in_proj_z
            mixed_qkv, _ = self.in_proj_qkv(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)
            z, _ = self.in_proj_z(hidden_states)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = ba.chunk(2, dim=-1)
            b = b.contiguous()
            a = a.contiguous()
        else:
            mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)

            if self.gqa_interleaved_layout:
                # Qwen3-Next: unpack the interleaved GQA layout
                query, key, value, z, b, a = self.fix_query_key_value_ordering(
                    mixed_qkvz, ba
                )
                query, key, value = map(
                    lambda x: rearrange(x, "l p d -> l (p d)"), (query, key, value)
                )
                mixed_qkv = torch.cat((query, key, value), dim=-1)
            else:
                # Qwen3.5: weights are already in [q, k, v, z] and [b, a] order
                qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                z_size = self.value_dim // self.tp_size
                mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
                z = z.reshape(z.size(0), -1, self.head_v_dim)
                b, a = ba.chunk(2, dim=-1)
                b = b.contiguous()
                a = a.contiguous()

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        # Note: we should not use torch.empty here like other attention backends,
        # see discussions in https://github.com/vllm-project/vllm/pull/28182
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        torch.ops.vllm.gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            _encode_layer_name(self.prefix),
        )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        z_shape_og = z.shape
        # Reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
        output[:num_tokens], _ = self.out_proj(core_attn_out)

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ):
        """
        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection
        """
        num_tokens = hidden_states.size(0)

        assert not hasattr(self, "in_proj_qkv"), "lora isn't supported on XPU."

        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        if self.xpu_reuse_qkvz_ba_quant and (
            getattr(self.in_proj_qkvz, "xpu_native_int8_activation_quant", False)
            and getattr(self.in_proj_ba, "xpu_native_int8_activation_quant", False)
            and self.in_proj_qkvz.bias is None
            and self.in_proj_ba.bias is None
            and not self.in_proj_qkvz.gather_output
            and not self.in_proj_ba.gather_output
        ):
            x_2d = hidden_states.view(-1, hidden_states.shape[-1]).contiguous()
            with timed_region("qwen3_next.gdn.input_quant"):
                x_q, x_s = torch.ops._xpu_C.per_token_quant_int8_xpu(x_2d)
            if self.xpu_reuse_qkvz_ba_quant_mode == "clone":
                x_q_qkvz = x_q.clone()
                x_s_qkvz = x_s.clone()
                x_q_ba = x_q.clone()
                x_s_ba = x_s.clone()
            elif self.xpu_reuse_qkvz_ba_quant_mode == "clone-ba":
                x_q_qkvz = x_q
                x_s_qkvz = x_s
                x_q_ba = x_q.clone()
                x_s_ba = x_s.clone()
            elif self.xpu_reuse_qkvz_ba_quant_mode == "clone-qkvz":
                x_q_qkvz = x_q.clone()
                x_s_qkvz = x_s.clone()
                x_q_ba = x_q
                x_s_ba = x_s
            else:
                x_q_qkvz = x_q
                x_s_qkvz = x_s
                x_q_ba = x_q
                x_s_ba = x_s

            with timed_region("qwen3_next.gdn.qkvz_gemm_w8a8"):
                projected_states_qkvz = torch.ops._xpu_C.int8_gemm_w8a8(
                    x_q_qkvz,
                    x_s_qkvz,
                    self.in_proj_qkvz.weight,
                    self.in_proj_qkvz.weight_scale,
                    hidden_states.dtype,
                    None,
                ).view(*hidden_states.shape[:-1], self.in_proj_qkvz.weight.shape[1])
            with timed_region("qwen3_next.gdn.ba_gemm_w8a8"):
                projected_states_ba = torch.ops._xpu_C.int8_gemm_w8a8(
                    x_q_ba,
                    x_s_ba,
                    self.in_proj_ba.weight,
                    self.in_proj_ba.weight_scale,
                    hidden_states.dtype,
                    None,
                ).view(*hidden_states.shape[:-1], self.in_proj_ba.weight.shape[1])
        else:
            with timed_region("qwen3_next.gdn.qkvz_proj"):
                projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
            serial_ba_m1 = (
                os.environ.get("VLLM_XPU_GDN_BA_SERIAL_M1", "0") == "1"
                and hidden_states.shape[0] == 4
            )
            if serial_ba_m1:
                projected_ba_rows = []
                for row in hidden_states.split(1, dim=0):
                    with timed_region("qwen3_next.gdn.ba_proj"):
                        projected_row, _ = self.in_proj_ba(row)
                    projected_ba_rows.append(projected_row)
                projected_states_ba = torch.cat(projected_ba_rows, dim=0)
            else:
                with timed_region("qwen3_next.gdn.ba_proj"):
                    projected_states_ba, _ = self.in_proj_ba(hidden_states)

        trace_enabled = False
        trace_context = {}
        trace_attn_metadata = None
        ddtree_enabled = bool(
            int(os.environ.get("VLLM_XPU_DFLASH_DDTREE_BUDGET", "0") or 0)
        )
        if (
            ddtree_enabled
            or os.environ.get("VLLM_XPU_GDN_TRACE_FILE")
            or os.environ.get("VLLM_XPU_GDN_ROW_TRACE_FILE")
        ):
            try:
                forward_context = get_forward_context()
                attn_metadata_raw = forward_context.attn_metadata
                if isinstance(attn_metadata_raw, dict):
                    trace_attn_metadata = attn_metadata_raw.get(self.prefix)
                if (
                    isinstance(trace_attn_metadata, GDNAttentionMetadata)
                    and os.environ.get("VLLM_XPU_GDN_TRACE_FILE")
                ):
                    from vllm._xpu_ops import _xpu_gdn_trace_enabled

                    trace_enabled, trace_context = _xpu_gdn_trace_enabled(
                        forward_context, self.prefix, trace_attn_metadata
                    )
            except Exception:
                logger.exception("Failed to initialize XPU GDN forward trace")
        if isinstance(trace_attn_metadata, GDNAttentionMetadata):
            _xpu_gdn_prefill_fallback_trace_write(
                stage="forward_post_projection",
                trace_enabled=trace_enabled,
                trace_context=trace_context,
                layer_name=self.prefix,
                attn_metadata=trace_attn_metadata,
                tensors={
                    "hidden_states": hidden_states,
                    "projected_states_qkvz": projected_states_qkvz,
                    "projected_states_ba": projected_states_ba,
                },
                conv_state=self.kv_cache[0],
                ssm_state=self.kv_cache[1],
                non_spec_state_indices_tensor=(
                    trace_attn_metadata.non_spec_state_indices_tensor
                ),
            )

        # ============================================================
        # Part 2: Core Attention
        # ============================================================
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        z = torch.empty_like(core_attn_out)

        with timed_region("qwen3_next.gdn.core_op"):
            torch.ops.vllm.gdn_attention_core_xpu(
                core_attn_out,
                z,
                projected_states_qkvz,
                projected_states_ba,
                self.prefix,
            )
        if isinstance(trace_attn_metadata, GDNAttentionMetadata):
            trace_conv_state = (
                self.kv_cache[0]
                if is_conv_state_dim_first()
                else self.kv_cache[0].transpose(-1, -2)
            )
            _gdn_row_trace_write(
                stage="forward_post_core",
                layer_name=self.prefix,
                layer_idx=self.layer_idx,
                attn_metadata=trace_attn_metadata,
                tensors={
                    "projected_states_qkvz": projected_states_qkvz,
                    "projected_states_ba": projected_states_ba,
                    "core_attn_out": core_attn_out,
                    "z": z,
                },
                conv_state=trace_conv_state,
                ssm_state=self.kv_cache[1],
            )
        if isinstance(trace_attn_metadata, GDNAttentionMetadata):
            _xpu_gdn_prefill_fallback_trace_write(
                stage="forward_post_core",
                trace_enabled=trace_enabled,
                trace_context=trace_context,
                layer_name=self.prefix,
                attn_metadata=trace_attn_metadata,
                tensors={
                    "projected_states_qkvz": projected_states_qkvz,
                    "projected_states_ba": projected_states_ba,
                    "core_attn_out": core_attn_out,
                    "z": z,
                },
                conv_state=self.kv_cache[0],
                ssm_state=self.kv_cache[1],
                non_spec_state_indices_tensor=(
                    trace_attn_metadata.non_spec_state_indices_tensor
                ),
            )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        z_shape_og = z.shape
        # Reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        with timed_region("qwen3_next.gdn.output_norm"):
            core_attn_out = self.norm(core_attn_out, z)
        if isinstance(trace_attn_metadata, GDNAttentionMetadata):
            _gdn_row_trace_write(
                stage="forward_post_norm",
                layer_name=self.prefix,
                layer_idx=self.layer_idx,
                attn_metadata=trace_attn_metadata,
                tensors={"core_attn_out": core_attn_out.reshape(z_shape_og)},
            )
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
        with timed_region("qwen3_next.gdn.out_proj"):
            output[:num_tokens], _ = self.out_proj(core_attn_out)
        if isinstance(trace_attn_metadata, GDNAttentionMetadata):
            _gdn_row_trace_write(
                stage="forward_post_out_proj",
                layer_name=self.prefix,
                layer_idx=self.layer_idx,
                attn_metadata=trace_attn_metadata,
                tensors={"output": output[:num_tokens]},
            )

    def _warmup_prefill_kernels(self, mixed_qkv: torch.Tensor) -> None:
        """Warm up GDN prefill kernels during V1 profiling.

        During V1 profile runs, ``_forward_core`` returns early because
        ``attn_metadata`` is ``None``, so the autotuned kernels used by
        ``chunk_gated_delta_rule`` (e.g. ``solve_tril``,
        ``chunk_scaled_dot_kkt``) are never invoked.  After profiling,
        vLLM allocates KV cache using most of the remaining GPU memory.
        When the first real inference triggers the autotuner it OOMs
        because there is not enough memory left for benchmarking.

        This method runs minimal forward passes through
        ``chunk_gated_delta_rule`` with small dummy tensors to force
        autotuning while GPU memory is still plentiful.  The autotuner
        results are cached globally, so only the first layer incurs
        actual benchmarking cost.

        All kernels including ``chunk_fwd_kernel_o`` now use a fixed
        ``BT = chunk_size`` (64).  A single warmup pass with T = 64
        is sufficient to populate the autotuner cache.

        The decode path uses ``fused_sigmoid_gating_delta_rule_update``
        which has fixed kernel parameters (no autotuning), so only the
        prefill (chunked) path needs warming up.
        """
        if hasattr(self, "_prefill_kernels_warmed_up"):
            return
        self._prefill_kernels_warmed_up = True

        device = mixed_qkv.device
        dtype = mixed_qkv.dtype
        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size
        _, state_dtype = self.get_state_dtype()

        # All kernels use BT = chunk_size, so a single pass with T = chunk_size
        # is sufficient to populate every autotuner cache. Mirror the real
        # prefill path here: build q/k/v/g/beta via fused_post_conv_prep and
        # then run chunk_gated_delta_rule with in-kernel L2 norm disabled.
        T = FLA_CHUNK_SIZE
        dummy_mixed_qkv = torch.randn(
            T, mixed_qkv.shape[-1], device=device, dtype=dtype
        )
        dummy_a = torch.randn(T, num_v_heads, device=device, dtype=dtype)
        dummy_b = torch.randn(T, num_v_heads, device=device, dtype=dtype)
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=dummy_mixed_qkv,
            a=dummy_a,
            b=dummy_b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_k_heads=num_k_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            apply_l2norm=True,
            output_g_exp=False,
        )
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        g = g.unsqueeze(0)
        beta = beta.unsqueeze(0)
        state = torch.zeros(
            1,
            num_v_heads,
            self.head_v_dim,
            self.head_k_dim,
            device=device,
            dtype=state_dtype,
        )
        cu_seqlens = torch.tensor([0, T], device=device, dtype=torch.int32)

        try:
            self.chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=False,
            )
        except Exception:
            logger.warning(
                "GDN prefill kernel warmup (T=%d) failed for "
                "layer %s. First inference may OOM due to "
                "autotuner.",
                T,
                self.prefix,
                exc_info=True,
            )
        else:
            logger.debug(
                "GDN prefill kernel warmup (T=%d) completed for layer %s",
                T,
                self.prefix,
            )
        finally:
            del dummy_mixed_qkv, q, k, v, dummy_a, dummy_b, g, beta, state, cu_seqlens

        torch.accelerator.empty_cache()

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        if attn_metadata_raw is None:
            # V1 profile run — warm up prefill kernels so that
            # autotuning completes before KV cache allocation.
            self._warmup_prefill_kernels(mixed_qkv)
            return

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata = attn_metadata_raw[self.prefix]  # type: ignore[index]
        assert isinstance(attn_metadata, GDNAttentionMetadata)

        if (
            self.enable_packed_recurrent_decode
            and attn_metadata.spec_sequence_masks is None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes > 0
            and attn_metadata.running_state_source_indices_tensor is None
        ):
            return self._forward_core_decode_non_spec(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            )

        has_initial_state = attn_metadata.has_initial_state
        spec_query_start_loc = attn_metadata.spec_query_start_loc
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        prefill_recurrent_fallback = (
            current_platform.is_xpu()
            and os.environ.get(
                "VLLM_XPU_GDN_PREFILL_RECURRENT_FALLBACK", "1"
            ).strip().lower()
            not in ("0", "false", "no", "off")
        )
        self_kv_cache = self.kv_cache
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        trace_enabled = False
        trace_context = {}
        if current_platform.is_xpu() and os.environ.get("VLLM_XPU_GDN_TRACE_FILE"):
            try:
                from vllm._xpu_ops import _xpu_gdn_trace_enabled

                trace_enabled, trace_context = _xpu_gdn_trace_enabled(
                    forward_context, self.prefix, attn_metadata
                )
            except Exception:
                logger.exception("Failed to initialize XPU GDN fallback trace")
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_accepted_tokens = attn_metadata.num_accepted_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]
        _gdn_row_trace_write(
            stage="core_entry",
            layer_name=self.prefix,
            layer_idx=self.layer_idx,
            attn_metadata=attn_metadata,
            tensors={
                "mixed_qkv": mixed_qkv,
                "b": b,
                "a": a,
            },
            conv_state=conv_state,
            ssm_state=ssm_state,
        )
        spec_actual_query_len = None
        if (
            spec_sequence_masks is not None
            and spec_state_indices_tensor is not None
            and spec_token_indx is not None
            and attn_metadata.num_spec_decodes > 0
        ):
            spec_token_count = int(spec_token_indx.numel())
            spec_actual_query_len = min(
                int(spec_state_indices_tensor.size(-1)),
                max(1, (spec_token_count + attn_metadata.num_spec_decodes - 1)
                    // attn_metadata.num_spec_decodes),
            )

        # 1. Convolution sequence transformation
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
                _xpu_gdn_sync_trace(
                    "post_spec_non_spec_token_split",
                    self.prefix,
                    self.layer_idx,
                )
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        running_state_pair_indices = _xpu_gdn_running_state_pair_indices(
            non_spec_state_indices_tensor,
            attn_metadata.running_state_source_indices_tensor,
            num_actual_tokens,
        )
        conv_running_state_pair_indices = running_state_pair_indices
        recurrent_running_state_pair_indices = running_state_pair_indices
        if _xpu_gdn_replayssm_spec_enabled():
            conv_running_state_pair_indices = None
            recurrent_running_state_pair_indices = None

        serial_spec_decode = (
            current_platform.is_xpu()
            and os.environ.get("VLLM_XPU_GDN_SERIAL_SPEC_DECODE", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
            and spec_sequence_masks is not None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes == 0
            and attn_metadata.num_spec_decodes > 0
        )
        serial_spec_skip_draft_state = (
            serial_spec_decode
            and os.environ.get("VLLM_XPU_GDN_SERIAL_SPEC_SKIP_DRAFT_STATE", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        serial_spec_conv = (
            serial_spec_decode
            and os.environ.get("VLLM_XPU_GDN_SERIAL_SPEC_CONV", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        serial_spec_packed_decode = (
            serial_spec_decode
            and os.environ.get("VLLM_XPU_GDN_SERIAL_SPEC_PACKED_DECODE", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        serial_spec_promote_running_after_spec = (
            serial_spec_decode
            and os.environ.get(
                "VLLM_XPU_GDN_SPEC_PROMOTE_RUNNING_AFTER_SPEC", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        serial_spec_source_offset_zero = (
            serial_spec_decode
            and os.environ.get("VLLM_XPU_GDN_SERIAL_SPEC_SOURCE_OFFSET_ZERO", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        serial_spec_single_state_slot = (
            serial_spec_decode
            and os.environ.get("VLLM_XPU_GDN_SERIAL_SPEC_SINGLE_STATE_SLOT", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        xpu_sequence_spec_decode = (
            current_platform.is_xpu()
            and spec_sequence_masks is not None
            and not serial_spec_decode
            and attn_metadata.num_spec_decodes > 0
        )
        xpu_replayssm_spec_decode = (
            xpu_sequence_spec_decode and _xpu_gdn_replayssm_spec_enabled())
        spec_sequence_running_state_indices = None
        spec_sequence_max_query_len = None
        replayssm_query_spec = None
        replayssm_key_spec = None
        replayssm_value_spec = None
        replayssm_a_spec = None
        replayssm_b_spec = None
        core_attn_out_spec_serial = None
        replayssm_direct_core_out = False

        # 1.1: Process the multi-query part
        if spec_sequence_masks is not None:
            # spec_state_indices_tensor is always set when spec_sequence_masks is set
            assert spec_state_indices_tensor is not None
            if serial_spec_conv:
                assert mixed_qkv_spec is not None
                assert spec_query_start_loc is not None
                assert num_accepted_tokens is not None
                num_spec_decodes = attn_metadata.num_spec_decodes
                max_query_len = (
                    spec_actual_query_len
                    if spec_actual_query_len is not None
                    else spec_state_indices_tensor.size(-1)
                )
                query_starts = spec_query_start_loc[:num_spec_decodes]
                if serial_spec_source_offset_zero:
                    accepted_offsets = torch.zeros(
                        (num_spec_decodes,),
                        dtype=torch.long,
                        device=spec_state_indices_tensor.device,
                    )
                else:
                    offset_base = num_accepted_tokens[:num_spec_decodes].to(
                        torch.long)
                    if (
                        not serial_spec_single_state_slot
                        and not _xpu_gdn_spec_state_offset_plus_one_enabled()
                    ):
                        offset_base = offset_base - 1
                    accepted_offsets = torch.clamp(
                        offset_base,
                        min=0,
                        max=max_query_len - 1,
                    )
                accepted_state_indices = spec_state_indices_tensor[
                    :num_spec_decodes
                ].gather(1, accepted_offsets.unsqueeze(1)).squeeze(1)
                mixed_qkv_spec_conv = torch.empty_like(mixed_qkv_spec)
                for spec_pos in range(max_query_len):
                    token_indices = (query_starts + spec_pos).to(torch.long)
                    running_state_indices = spec_state_indices_tensor[
                        :num_spec_decodes, 0
                    ].to(torch.long)
                    state_indices = spec_state_indices_tensor[
                        :num_spec_decodes, spec_pos
                    ].to(torch.long)
                    work_state_indices = state_indices
                    if (
                        serial_spec_single_state_slot
                        and spec_state_indices_tensor.size(1) > 1
                    ):
                        work_state_indices = spec_state_indices_tensor[
                            :num_spec_decodes, 1
                        ].to(torch.long)
                    if spec_pos == 0:
                        if serial_spec_single_state_slot:
                            # Commit the previously accepted speculative state
                            # before starting the next speculative attempt.
                            # The new speculative state is kept in the scratch
                            # slot so a current-step reject cannot poison the
                            # running slot.
                            _xpu_gdn_promote_running_state(
                                conv_state,
                                ssm_state,
                                running_state_indices,
                                accepted_state_indices.to(torch.long),
                                num_spec_decodes,
                                promote_conv=True,
                            )
                            accepted_state_indices = running_state_indices
                        conv_state.index_copy_(
                            0,
                            work_state_indices,
                            conv_state.index_select(
                                0, accepted_state_indices.to(torch.long)
                            ).clone(),
                        )
                        conv_state_indices = work_state_indices
                        conv_num_accepted_tokens = None
                        conv_block_idx_last_scheduled_token = None
                        conv_initial_state_idx = None
                    elif serial_spec_single_state_slot:
                        conv_state_indices = work_state_indices
                        conv_num_accepted_tokens = None
                        conv_block_idx_last_scheduled_token = None
                        conv_initial_state_idx = None
                    else:
                        prev_state_indices = spec_state_indices_tensor[
                            :num_spec_decodes, spec_pos - 1
                        ].to(torch.long)
                        conv_state.index_copy_(
                            0,
                            state_indices,
                            conv_state.index_select(
                                0, prev_state_indices
                            ).clone(),
                        )
                        conv_state_indices = state_indices
                        conv_num_accepted_tokens = None
                        conv_block_idx_last_scheduled_token = None
                        conv_initial_state_idx = None
                    mixed_qkv_step = mixed_qkv_spec.index_select(
                        0, token_indices)
                    mixed_qkv_step = causal_conv1d_update(
                        mixed_qkv_step,
                        conv_state,
                        conv_weights,
                        self.conv1d.bias,
                        self.activation,
                        conv_state_indices=conv_state_indices,
                        num_accepted_tokens=conv_num_accepted_tokens,
                        block_idx_last_scheduled_token=(
                            conv_block_idx_last_scheduled_token),
                        initial_state_idx=conv_initial_state_idx,
                        validate_data=False,
                    )
                    _xpu_gdn_sync_trace(
                        f"post_serial_spec_conv_update_{spec_pos}",
                        self.prefix,
                        self.layer_idx,
                    )
                    mixed_qkv_spec_conv.index_copy_(
                        0, token_indices, mixed_qkv_step)
                    _xpu_gdn_sync_trace(
                        f"post_serial_spec_conv_index_copy_{spec_pos}",
                        self.prefix,
                        self.layer_idx,
                    )
                mixed_qkv_spec = mixed_qkv_spec_conv
            elif xpu_sequence_spec_decode:
                assert mixed_qkv_spec is not None
                assert spec_query_start_loc is not None
                assert num_accepted_tokens is not None
                num_spec_decodes = attn_metadata.num_spec_decodes
                spec_sequence_max_query_len = (
                    spec_actual_query_len
                    if spec_actual_query_len is not None
                    else spec_state_indices_tensor.size(-1)
                )
                spec_sequence_running_state_indices = (
                    spec_state_indices_tensor[:num_spec_decodes, 0].to(
                        torch.long))
                if xpu_replayssm_spec_decode:
                    with timed_region("qwen3_next.gdn.replayssm_commit"):
                        self._ensure_gdn_replayssm_spec_state(
                            conv_state, ssm_state, spec_sequence_max_query_len)
                        if _xpu_gdn_replayssm_commit_in_forward_enabled():
                            self._commit_gdn_replayssm_pending(
                                conv_state,
                                num_accepted_tokens,
                                spec_sequence_running_state_indices,
                            )
                    assert self._gdn_replayssm_conv_pending is not None
                    use_native_stage = (
                        not _gdn_row_trace_bool_env(
                            "VLLM_XPU_GDN_REPLAYSSM_STAGE_CONV_TORCH_FALLBACK",
                            False,
                        )
                        and hasattr(torch.ops._xpu_C,
                                    "gdn_replayssm_stage_conv")
                        and a.is_contiguous()
                        and b.is_contiguous()
                        and conv_weights.is_contiguous()
                        and self._gdn_replayssm_conv_pending.is_contiguous()
                        and mixed_qkv.dtype == conv_state.dtype
                    )
                    if use_native_stage:
                        assert spec_token_indx is not None
                        total_spec_tokens = int(spec_token_indx.numel())
                        local_num_k_heads = self.num_k_heads // self.tp_size
                        local_num_v_heads = self.num_v_heads // self.tp_size
                        with timed_region(
                            "qwen3_next.gdn.replayssm_stage_alloc"
                        ):
                            replayssm_query_spec = torch.empty(
                                (
                                    1,
                                    total_spec_tokens,
                                    local_num_k_heads,
                                    self.head_k_dim,
                                ),
                                dtype=mixed_qkv.dtype,
                                device=mixed_qkv.device,
                            )
                            replayssm_key_spec = torch.empty_like(
                                replayssm_query_spec)
                            replayssm_value_spec = torch.empty(
                                (
                                    1,
                                    total_spec_tokens,
                                    local_num_v_heads,
                                    self.head_v_dim,
                                ),
                                dtype=mixed_qkv.dtype,
                                device=mixed_qkv.device,
                            )
                            replayssm_a_spec = torch.empty(
                                (total_spec_tokens, local_num_v_heads),
                                dtype=a.dtype,
                                device=a.device,
                            )
                            replayssm_b_spec = torch.empty_like(
                                replayssm_a_spec)
                        with timed_region(
                            "qwen3_next.gdn.replayssm_stage_conv"
                        ):
                            torch.ops._xpu_C.gdn_replayssm_stage_conv(
                                replayssm_query_spec,
                                replayssm_key_spec,
                                replayssm_value_spec,
                                replayssm_a_spec,
                                replayssm_b_spec,
                                mixed_qkv,
                                a,
                                b,
                                conv_state,
                                conv_weights,
                                self.conv1d.bias,
                                self._gdn_replayssm_conv_pending,
                                spec_token_indx.contiguous(),
                                spec_query_start_loc[:num_spec_decodes + 1]
                                .contiguous(),
                                spec_sequence_running_state_indices.contiguous(),
                                num_spec_decodes,
                                num_actual_tokens,
                                spec_sequence_max_query_len,
                                self.activation,
                                0,
                            )
                        mixed_qkv_spec = None
                    else:
                        raw_mixed_qkv_spec = mixed_qkv_spec
                        temp_conv_state = torch.cat(
                            (
                                torch.zeros_like(conv_state[:1]),
                                conv_state.index_select(
                                    0,
                                    spec_sequence_running_state_indices).clone(),
                            ),
                            dim=0,
                        )
                        temp_conv_indices = torch.arange(
                            1,
                            num_spec_decodes + 1,
                            dtype=torch.int32,
                            device=mixed_qkv_spec.device,
                        )
                        mixed_qkv_spec = causal_conv1d_update(
                            mixed_qkv_spec.clone(),
                            temp_conv_state,
                            conv_weights,
                            self.conv1d.bias,
                            self.activation,
                            conv_state_indices=temp_conv_indices,
                            num_accepted_tokens=None,
                            query_start_loc=spec_query_start_loc[
                                : num_spec_decodes + 1],
                            max_query_len=spec_sequence_max_query_len,
                            validate_data=False,
                        )
                        raw_pad, valid_raw, _ = _xpu_gdn_gather_padded_spec(
                            raw_mixed_qkv_spec,
                            spec_query_start_loc,
                            num_spec_decodes,
                            spec_sequence_max_query_len,
                        )
                        raw_pad = torch.where(
                            valid_raw.unsqueeze(-1),
                            raw_pad,
                            torch.zeros(
                                (),
                                dtype=raw_pad.dtype,
                                device=raw_pad.device,
                            ),
                        )
                        self._gdn_replayssm_conv_pending.index_copy_(
                            0,
                            spec_sequence_running_state_indices,
                            raw_pad.to(self._gdn_replayssm_conv_pending.dtype),
                        )
                    _gdn_replayssm_commit_trace(
                        stage="replayssm_after_stage_conv",
                        layer_name=self.prefix,
                        layer_idx=self.layer_idx,
                        num_accepted_tokens=num_accepted_tokens,
                        state_indices=spec_sequence_running_state_indices,
                        conv_state=conv_state,
                        d_cache=self._gdn_replayssm_d_cache,
                        k_cache=self._gdn_replayssm_k_cache,
                        g_cache=self._gdn_replayssm_g_cache,
                        conv_pending=self._gdn_replayssm_conv_pending,
                        write_pos=self._gdn_replayssm_write_pos,
                        cache_base=self._gdn_replayssm_cache_base,
                        is_flush=self._gdn_replayssm_is_flush,
                        pending=self._gdn_replayssm_pending,
                        pending_len=self._gdn_replayssm_pending_len,
                    )
                else:
                    accepted_state_indices = _xpu_gdn_spec_accepted_state_indices(
                        spec_state_indices_tensor,
                        num_accepted_tokens,
                        num_spec_decodes,
                        spec_sequence_max_query_len,
                    )
                    _xpu_gdn_promote_running_state(
                        conv_state,
                        ssm_state,
                        spec_sequence_running_state_indices,
                        accepted_state_indices,
                        num_spec_decodes,
                        promote_conv=True,
                    )
                    base_conv_state = conv_state.index_select(
                        0, spec_sequence_running_state_indices).clone()
                    raw_mixed_qkv_spec = mixed_qkv_spec
                    mixed_qkv_spec = causal_conv1d_update(
                        mixed_qkv_spec.clone(),
                        conv_state,
                        conv_weights,
                        self.conv1d.bias,
                        self.activation,
                        conv_state_indices=(
                            spec_sequence_running_state_indices.to(torch.int32)
                            .contiguous()),
                        num_accepted_tokens=None,
                        query_start_loc=spec_query_start_loc[
                            : num_spec_decodes + 1],
                        max_query_len=spec_sequence_max_query_len,
                        validate_data=False,
                    )
                    _xpu_gdn_publish_spec_conv_states(
                        conv_state,
                        spec_state_indices_tensor,
                        raw_mixed_qkv_spec,
                        base_conv_state,
                        spec_query_start_loc,
                        num_spec_decodes,
                        spec_sequence_max_query_len,
                    )
            else:
                mixed_qkv_spec = causal_conv1d_update(
                    mixed_qkv_spec,
                    conv_state,
                    conv_weights,
                    self.conv1d.bias,
                    self.activation,
                    conv_state_indices=spec_state_indices_tensor[:, 0][  # type: ignore[index]
                        : attn_metadata.num_spec_decodes  # type: ignore[attr-defined]
                    ],
                    num_accepted_tokens=num_accepted_tokens,
                    query_start_loc=spec_query_start_loc,
                    max_query_len=(
                        spec_actual_query_len
                        if spec_actual_query_len is not None
                        else spec_state_indices_tensor.size(-1)
                    ),
                    validate_data=False,
                )
            _gdn_row_trace_write(
                stage="spec_post_conv",
                layer_name=self.prefix,
                layer_idx=self.layer_idx,
                attn_metadata=attn_metadata,
                tensors={"mixed_qkv_spec": mixed_qkv_spec},
                conv_state=conv_state,
                ssm_state=ssm_state,
            )

        # 1.2: Process the remaining part
        if attn_metadata.num_prefills > 0:
            assert mixed_qkv_non_spec is not None
            if (
                os.environ.get("VLLM_XPU_ZERO_FRESH_GDN_STATE", "0") == "1"
                and has_initial_state is not None
                and non_spec_state_indices_tensor is not None
            ):
                fresh_state_mask = ~has_initial_state
                fresh_state_indices = non_spec_state_indices_tensor[fresh_state_mask]
                conv_state[fresh_state_indices] = 0
                ssm_state[fresh_state_indices] = 0
            _xpu_gdn_prefill_fallback_trace_write(
                stage="fallback_pre_conv",
                trace_enabled=trace_enabled,
                trace_context=trace_context,
                layer_name=self.prefix,
                attn_metadata=attn_metadata,
                tensors={"mixed_qkv_non_spec": mixed_qkv_non_spec},
                conv_state=conv_state,
                ssm_state=ssm_state,
                non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            )
            mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
            # - "cache_indices" updates the conv_state cache in positions
            #   pointed to by "state_indices_tensor"
            mixed_qkv_non_spec = causal_conv1d_fn(
                mixed_qkv_non_spec_T,
                conv_weights,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_state,
                cache_indices=non_spec_state_indices_tensor,
                query_start_loc=non_spec_query_start_loc,
                metadata=attn_metadata,
            ).transpose(0, 1)
            _xpu_gdn_prefill_fallback_trace_write(
                stage="fallback_post_conv",
                trace_enabled=trace_enabled,
                trace_context=trace_context,
                layer_name=self.prefix,
                attn_metadata=attn_metadata,
                tensors={"mixed_qkv_non_spec": mixed_qkv_non_spec},
                conv_state=conv_state,
                ssm_state=ssm_state,
                non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            )
        elif attn_metadata.num_decodes > 0:
            assert mixed_qkv_non_spec is not None
            if _xpu_gdn_replayssm_spec_enabled():
                self._commit_gdn_replayssm_pending(
                    conv_state,
                    num_accepted_tokens,
                    non_spec_state_indices_tensor,
                )
                self._flush_gdn_replayssm_slots(
                    ssm_state, non_spec_state_indices_tensor)
            conv_state_indices = non_spec_state_indices_tensor[
                : attn_metadata.num_actual_tokens  # type: ignore[attr-defined]
            ]
            conv_num_accepted_tokens = None
            conv_block_idx_last_scheduled_token = None
            conv_initial_state_idx = None
            if conv_running_state_pair_indices is not None:
                conv_state_indices = conv_running_state_pair_indices.contiguous()
                conv_num_accepted_tokens = _xpu_gdn_pair_accepted_counts(
                    conv_running_state_pair_indices, num_accepted_tokens)
                conv_block_idx_last_scheduled_token = _xpu_gdn_offset_tensor(
                    conv_running_state_pair_indices, 0)
                conv_initial_state_idx = _xpu_gdn_offset_tensor(
                    conv_running_state_pair_indices, 1)
            mixed_qkv_non_spec = causal_conv1d_update(
                mixed_qkv_non_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=conv_state_indices,
                num_accepted_tokens=conv_num_accepted_tokens,
                block_idx_last_scheduled_token=conv_block_idx_last_scheduled_token,
                initial_state_idx=conv_initial_state_idx,
                validate_data=True,
            )
            _xpu_gdn_sync_trace(
                "post_non_spec_conv_update",
                self.prefix,
                self.layer_idx,
            )
        else:
            mixed_qkv_non_spec = None

        if serial_spec_decode:
            assert mixed_qkv_spec is not None
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            assert num_accepted_tokens is not None
            num_spec_decodes = attn_metadata.num_spec_decodes
            max_query_len = (
                spec_actual_query_len
                if spec_actual_query_len is not None
                else spec_state_indices_tensor.size(-1)
            )
            query_starts = spec_query_start_loc[:num_spec_decodes]
            if serial_spec_source_offset_zero:
                accepted_offsets = torch.zeros(
                    (num_spec_decodes,),
                    dtype=torch.long,
                    device=spec_state_indices_tensor.device,
                )
            else:
                offset_base = num_accepted_tokens[:num_spec_decodes].to(
                    torch.long)
                if (
                    not serial_spec_single_state_slot
                    and not _xpu_gdn_spec_state_offset_plus_one_enabled()
                ):
                    offset_base = offset_base - 1
                accepted_offsets = torch.clamp(
                    offset_base,
                    min=0,
                    max=max_query_len - 1,
                )
            accepted_state_indices = spec_state_indices_tensor[
                :num_spec_decodes
            ].gather(1, accepted_offsets.unsqueeze(1)).squeeze(1)
            single_query_start_loc = torch.arange(
                num_spec_decodes + 1,
                dtype=torch.int32,
                device=mixed_qkv_spec.device,
            )

            for spec_pos in range(max_query_len):
                token_indices = (query_starts + spec_pos).to(torch.long)
                running_state_indices = spec_state_indices_tensor[
                    :num_spec_decodes, 0
                ].to(torch.long)
                state_indices = spec_state_indices_tensor[
                    :num_spec_decodes, spec_pos
                ].to(torch.long)
                work_state_indices = state_indices
                if (
                    serial_spec_single_state_slot
                    and spec_state_indices_tensor.size(1) > 1
                ):
                    work_state_indices = spec_state_indices_tensor[
                        :num_spec_decodes, 1
                    ].to(torch.long)
                if serial_spec_skip_draft_state and spec_pos > 0:
                    assert core_attn_out_spec_serial is not None
                    core_attn_out_spec_serial.index_copy_(
                        1,
                        token_indices,
                        torch.zeros_like(
                            core_attn_out_spec_serial.index_select(
                                1, token_indices
                            )
                        ),
                    )
                    continue
                if spec_pos == 0:
                    if serial_spec_single_state_slot:
                        _xpu_gdn_promote_running_state(
                            conv_state,
                            ssm_state,
                            running_state_indices,
                            accepted_state_indices.to(torch.long),
                            num_spec_decodes,
                            promote_conv=True,
                        )
                        accepted_state_indices = running_state_indices
                    ssm_state.index_copy_(
                        0,
                        work_state_indices,
                        ssm_state.index_select(
                            0, accepted_state_indices.to(torch.long)
                        ).clone(),
                    )
                elif not serial_spec_single_state_slot:
                    prev_state_indices = spec_state_indices_tensor[
                        :num_spec_decodes, spec_pos - 1
                    ].to(torch.long)
                    ssm_state.index_copy_(
                        0,
                        work_state_indices,
                        ssm_state.index_select(0, prev_state_indices).clone(),
                    )

                mixed_qkv_step = mixed_qkv_spec.index_select(
                    0, token_indices
                )
                query_step, key_step, value_step = self.rearrange_mixed_qkv(
                    mixed_qkv_step
                )
                a_step = a.index_select(0, token_indices)
                b_step = b.index_select(0, token_indices)
                _gdn_row_trace_write(
                    stage=(
                        "spec_serial_packed_pre_recurrent"
                        if serial_spec_packed_decode
                        else "spec_serial_generic_pre_recurrent"
                    ),
                    layer_name=self.prefix,
                    layer_idx=self.layer_idx,
                    attn_metadata=attn_metadata,
                    tensors={
                        "mixed_qkv_step": mixed_qkv_step,
                        "a_step": a_step,
                        "b_step": b_step,
                    },
                    ssm_state=ssm_state,
                    state_indices=work_state_indices,
                )
                if serial_spec_packed_decode:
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
                        ssm_state_indices=work_state_indices,
                        use_qk_l2norm_in_kernel=True,
                    )
                    core_attn_out_step = core_attn_out_step_3d.unsqueeze(0)
                else:
                    core_attn_out_step, _ = fused_sigmoid_gating_delta_rule_update(
                        A_log=self.A_log,
                        a=a_step,
                        b=b_step,
                        dt_bias=self.dt_bias,
                        q=query_step,
                        k=key_step,
                        v=value_step,
                        initial_state=ssm_state,
                        inplace_final_state=True,
                        cu_seqlens=single_query_start_loc,
                        ssm_state_indices=work_state_indices,
                        use_qk_l2norm_in_kernel=True,
                    )
                _xpu_gdn_sync_trace(
                    f"post_serial_spec_recurrent_update_{spec_pos}",
                    self.prefix,
                    self.layer_idx,
                )
                _gdn_row_trace_write(
                    stage=(
                        "spec_serial_packed_post_recurrent"
                        if serial_spec_packed_decode
                        else "spec_serial_generic_post_recurrent"
                    ),
                    layer_name=self.prefix,
                    layer_idx=self.layer_idx,
                    attn_metadata=attn_metadata,
                    tensors={
                        "core_attn_out_step": core_attn_out_step,
                    },
                    ssm_state=ssm_state,
                    state_indices=work_state_indices,
                )
                if core_attn_out_spec_serial is None:
                    core_attn_out_spec_serial = torch.empty(
                        (
                            1,
                            mixed_qkv_spec.size(0),
                            *core_attn_out_step.shape[2:],
                        ),
                        dtype=core_attn_out_step.dtype,
                        device=core_attn_out_step.device,
                    )
                core_attn_out_spec_serial.index_copy_(
                    1, token_indices, core_attn_out_step
                )
                _xpu_gdn_sync_trace(
                    f"post_serial_spec_recurrent_index_copy_{spec_pos}",
                    self.prefix,
                    self.layer_idx,
                )
            if (
                serial_spec_promote_running_after_spec
                and not serial_spec_single_state_slot
            ):
                promote_accepted_counts = num_accepted_tokens[
                    :num_spec_decodes].to(torch.long)
                if (
                    serial_spec_single_state_slot
                    and spec_state_indices_tensor.size(1) > 1
                ):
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
                        os.environ.get(
                            "VLLM_XPU_GDN_SPEC_PROMOTE_RUNNING_OFFSET_PLUS_ONE",
                            "0",
                        )
                        .strip()
                        .lower()
                        in ("1", "true", "yes", "on")
                    )
                    if (
                        not promote_running_offset_plus_one
                        and not _xpu_gdn_spec_state_offset_plus_one_enabled()
                    ):
                        promote_offset_base = promote_offset_base - 1
                    promote_offsets = torch.clamp(
                        promote_offset_base,
                        min=0,
                        max=max_query_len - 1,
                    )
                    promote_source_indices = spec_state_indices_tensor[
                        :num_spec_decodes
                    ].gather(1, promote_offsets.unsqueeze(1)).squeeze(1)
                promote_dest_indices = spec_state_indices_tensor[
                    :num_spec_decodes, 0]
                _xpu_gdn_promote_running_state(
                    conv_state,
                    ssm_state,
                    promote_dest_indices,
                    promote_source_indices,
                    num_spec_decodes,
                )
                _xpu_gdn_sync_trace(
                    "post_serial_spec_promote_running",
                    self.prefix,
                    self.layer_idx,
                )
                _gdn_row_trace_write(
                    stage="spec_serial_post_promote_running",
                    layer_name=self.prefix,
                    layer_idx=self.layer_idx,
                    attn_metadata=attn_metadata,
                    tensors={},
                    conv_state=conv_state,
                    ssm_state=ssm_state,
                    state_indices=promote_dest_indices,
                )

        if replayssm_query_spec is not None:
            query_spec = replayssm_query_spec
            key_spec = replayssm_key_spec
            value_spec = replayssm_value_spec
            a_spec = replayssm_a_spec
            b_spec = replayssm_b_spec
        else:
            a_spec = a
            b_spec = b
            query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(
                None if serial_spec_decode else mixed_qkv_spec
            )
            if spec_sequence_masks is not None and not serial_spec_decode:
                assert spec_token_indx is not None
                if (
                    attn_metadata.num_prefills == 0
                    and attn_metadata.num_decodes == 0
                ):
                    a_spec = a
                    b_spec = b
                else:
                    a_spec = a.index_select(0, spec_token_indx)
                    b_spec = b.index_select(0, spec_token_indx)
        if (
            spec_sequence_masks is not None
            and not serial_spec_decode
        ):
            _gdn_row_trace_write(
                stage="spec_post_rearrange",
                layer_name=self.prefix,
                layer_idx=self.layer_idx,
                attn_metadata=attn_metadata,
                tensors={
                    "query_spec": query_spec,
                    "key_spec": key_spec,
                    "value_spec": value_spec,
                    "a": a_spec,
                    "b": b_spec,
                },
            )
        if attn_metadata.num_prefills > 0:
            assert mixed_qkv_non_spec is not None, (
                "mixed_qkv_non_spec must be provided for prefill path"
            )
            if spec_sequence_masks is not None:
                a_non_spec = a.index_select(0, non_spec_token_indx)
                b_non_spec = b.index_select(0, non_spec_token_indx)
            else:
                a_non_spec = a
                b_non_spec = b

            if prefill_recurrent_fallback:
                query_non_spec, key_non_spec, value_non_spec = (
                    self.rearrange_mixed_qkv(mixed_qkv_non_spec)
                )
                g_non_spec = None
                beta_non_spec = None
            else:
                (
                    query_non_spec,
                    key_non_spec,
                    value_non_spec,
                    g_non_spec,
                    beta_non_spec,
                ) = fused_post_conv_prep(
                    conv_output=mixed_qkv_non_spec,
                    a=a_non_spec,
                    b=b_non_spec,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    num_k_heads=self.num_k_heads // self.tp_size,
                    head_k_dim=self.head_k_dim,
                    head_v_dim=self.head_v_dim,
                    apply_l2norm=True,
                    output_g_exp=False,
                )
                query_non_spec = query_non_spec.unsqueeze(0)
                key_non_spec = key_non_spec.unsqueeze(0)
                value_non_spec = value_non_spec.unsqueeze(0)
                g_non_spec = g_non_spec.unsqueeze(0)
                beta_non_spec = beta_non_spec.unsqueeze(0)
        else:
            query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(
                mixed_qkv_non_spec
            )
            g_non_spec = None
            beta_non_spec = None

        # 2. Recurrent attention

        # 2.1: Process the multi-query part
        if core_attn_out_spec_serial is not None:
            core_attn_out_spec, last_recurrent_state = (
                core_attn_out_spec_serial,
                None,
            )
        elif spec_sequence_masks is not None:
            if xpu_replayssm_spec_decode:
                assert spec_query_start_loc is not None
                assert spec_sequence_running_state_indices is not None
                assert spec_sequence_max_query_len is not None
                assert self._gdn_replayssm_d_cache is not None
                assert self._gdn_replayssm_k_cache is not None
                assert self._gdn_replayssm_g_cache is not None
                assert self._gdn_replayssm_write_pos is not None
                assert self._gdn_replayssm_cache_base is not None
                assert self._gdn_replayssm_is_flush is not None
                assert self._gdn_replayssm_pending is not None
                assert self._gdn_replayssm_pending_len is not None
                num_spec_decodes = attn_metadata.num_spec_decodes
                fuse_pending_metadata = _gdn_row_trace_bool_env(
                    "VLLM_XPU_GDN_REPLAYSSM_FUSE_PENDING_METADATA", False)
                replayssm_direct_core_out = (
                    _gdn_row_trace_bool_env(
                        "VLLM_XPU_GDN_REPLAYSSM_DIRECT_CORE_OUT", False)
                    and attn_metadata.num_prefills == 0
                    and attn_metadata.num_decodes == 0
                    and int(query_spec.size(1)) == int(num_actual_tokens)
                )
                if replayssm_direct_core_out:
                    core_attn_out_spec = core_attn_out[
                        :num_actual_tokens].unsqueeze(0)
                else:
                    with timed_region(
                        "qwen3_next.gdn.replayssm_recurrent_alloc"
                    ):
                        core_attn_out_spec = torch.empty(
                            (1, query_spec.size(1),
                             self.num_v_heads // self.tp_size,
                             self.head_v_dim),
                            dtype=query_spec.dtype,
                            device=query_spec.device,
                        )
                with timed_region("qwen3_next.gdn.replayssm_recurrent"):
                    core_attn_out_spec = gdn_replayssm_spec_decode(
                        A_log=self.A_log,
                        a=a_spec,
                        b=b_spec,
                        dt_bias=self.dt_bias,
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        checkpoint_state=ssm_state,
                        d_cache=self._gdn_replayssm_d_cache,
                        k_cache=self._gdn_replayssm_k_cache,
                        g_cache=self._gdn_replayssm_g_cache,
                        out=core_attn_out_spec,
                        query_start_loc=spec_query_start_loc[
                            : num_spec_decodes + 1],
                        ssm_state_indices=spec_sequence_running_state_indices,
                        write_pos=self._gdn_replayssm_write_pos,
                        cache_base=self._gdn_replayssm_cache_base,
                        is_flush=self._gdn_replayssm_is_flush,
                        pending=self._gdn_replayssm_pending,
                        pending_len=self._gdn_replayssm_pending_len,
                        write_pending_metadata=fuse_pending_metadata,
                        max_cache_len=self._gdn_replayssm_spec_cache_len,
                        max_spec_len=spec_sequence_max_query_len,
                        scale=self.head_k_dim**-0.5,
                        use_qk_l2norm_in_kernel=True,
                        layer_name=self.prefix,
                        layer_idx=self.layer_idx,
                    )
                with timed_region("qwen3_next.gdn.replayssm_pending_metadata"):
                    seq_lens = None
                    if not fuse_pending_metadata:
                        seq_lens = (
                            spec_query_start_loc[1:num_spec_decodes + 1]
                            - spec_query_start_loc[:num_spec_decodes]
                        ).to(torch.int32)
                        self._gdn_replayssm_pending.index_fill_(
                            0, spec_sequence_running_state_indices, 1)
                        self._gdn_replayssm_pending_len.index_copy_(
                            0, spec_sequence_running_state_indices, seq_lens)
                _gdn_replayssm_commit_trace(
                    stage="replayssm_after_spec_decode",
                    layer_name=self.prefix,
                    layer_idx=self.layer_idx,
                    num_accepted_tokens=seq_lens,
                    state_indices=spec_sequence_running_state_indices,
                    conv_state=conv_state,
                    d_cache=self._gdn_replayssm_d_cache,
                    k_cache=self._gdn_replayssm_k_cache,
                    g_cache=self._gdn_replayssm_g_cache,
                    conv_pending=self._gdn_replayssm_conv_pending,
                    write_pos=self._gdn_replayssm_write_pos,
                    cache_base=self._gdn_replayssm_cache_base,
                    is_flush=self._gdn_replayssm_is_flush,
                    pending=self._gdn_replayssm_pending,
                    pending_len=self._gdn_replayssm_pending_len,
                )
                last_recurrent_state = None
            elif xpu_sequence_spec_decode:
                assert spec_query_start_loc is not None
                assert spec_state_indices_tensor is not None
                assert spec_sequence_running_state_indices is not None
                assert spec_sequence_max_query_len is not None
                num_spec_decodes = attn_metadata.num_spec_decodes
                initial_spec_state = ssm_state.index_select(
                    0, spec_sequence_running_state_indices).contiguous()
                core_attn_out_spec, spec_state_by_token = (
                    fused_sigmoid_gating_delta_rule_update(
                        A_log=self.A_log,
                        a=a_spec,
                        b=b_spec,
                        dt_bias=self.dt_bias,
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        initial_state=initial_spec_state,
                        inplace_final_state=False,
                        cu_seqlens=spec_query_start_loc[
                            : num_spec_decodes + 1],
                        use_qk_l2norm_in_kernel=True,
                    )
                )
                _xpu_gdn_publish_spec_recurrent_states(
                    ssm_state,
                    spec_state_indices_tensor,
                    spec_state_by_token,
                    spec_query_start_loc,
                    num_spec_decodes,
                    spec_sequence_max_query_len,
                )
                last_recurrent_state = spec_state_by_token
            else:
                core_attn_out_spec, last_recurrent_state = (
                    fused_sigmoid_gating_delta_rule_update(
                        A_log=self.A_log,
                        a=a_spec,
                        b=b_spec,
                        dt_bias=self.dt_bias,
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        initial_state=ssm_state,
                        inplace_final_state=True,
                        cu_seqlens=spec_query_start_loc[  # type: ignore[index]
                            : attn_metadata.num_spec_decodes
                            + 1  # type: ignore[attr-defined]
                        ],
                        ssm_state_indices=spec_state_indices_tensor,
                        num_accepted_tokens=num_accepted_tokens,
                        use_qk_l2norm_in_kernel=True,
                    )
                )
            _gdn_row_trace_write(
                stage="spec_post_recurrent",
                layer_name=self.prefix,
                layer_idx=self.layer_idx,
                attn_metadata=attn_metadata,
                tensors={
                    "core_attn_out_spec": core_attn_out_spec,
                    "last_recurrent_state": last_recurrent_state,
                },
                conv_state=conv_state,
                ssm_state=ssm_state,
            )
        else:
            core_attn_out_spec, last_recurrent_state = None, None

        # 2.2: Process the remaining part
        if attn_metadata.num_prefills > 0:
            assert non_spec_state_indices_tensor is not None
            initial_state = ssm_state[non_spec_state_indices_tensor].contiguous()  # type: ignore[index]
            assert has_initial_state is not None
            if current_platform.is_xpu():
                state_mask = has_initial_state.reshape(-1, 1, 1, 1)
                initial_state = torch.where(
                    state_mask, initial_state, torch.zeros_like(initial_state))
            else:
                initial_state[~has_initial_state, ...] = 0  # type: ignore[operator]
            _xpu_gdn_prefill_fallback_trace_write(
                stage="fallback_pre_recurrent",
                trace_enabled=trace_enabled,
                trace_context=trace_context,
                layer_name=self.prefix,
                attn_metadata=attn_metadata,
                tensors={
                    "mixed_qkv_non_spec": mixed_qkv_non_spec,
                    "query_non_spec": query_non_spec,
                    "key_non_spec": key_non_spec,
                    "value_non_spec": value_non_spec,
                    "a_non_spec": a_non_spec,
                    "b_non_spec": b_non_spec,
                    "initial_state": initial_state,
                },
                conv_state=conv_state,
                ssm_state=ssm_state,
                non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            )
            if prefill_recurrent_fallback:
                (
                    core_attn_out_non_spec,
                    last_recurrent_state,
                ) = fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a_non_spec,
                    b=b_non_spec,
                    dt_bias=self.dt_bias,
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    initial_state=initial_state,
                    inplace_final_state=False,
                    cu_seqlens=non_spec_query_start_loc,
                    use_qk_l2norm_in_kernel=True,
                )
                seq_lens = (
                    non_spec_query_start_loc[1:] - non_spec_query_start_loc[:-1]
                )
                non_empty_seq_mask = seq_lens > 0
                if current_platform.is_xpu():
                    end_indices = torch.clamp(
                        non_spec_query_start_loc[1:] - 1, min=0)
                    selected_final_state = last_recurrent_state.index_select(
                        0, end_indices)
                    state_mask = non_empty_seq_mask.reshape(-1, 1, 1, 1)
                    last_recurrent_state = torch.where(
                        state_mask, selected_final_state, initial_state)
                elif non_empty_seq_mask.all():
                    last_recurrent_state = last_recurrent_state.index_select(
                        0, non_spec_query_start_loc[1:] - 1
                    )
                else:
                    final_state_by_token = last_recurrent_state
                    last_recurrent_state = initial_state.clone()
                    last_recurrent_state[non_empty_seq_mask] = (
                        final_state_by_token.index_select(
                            0,
                            non_spec_query_start_loc[1:][non_empty_seq_mask] - 1,
                        )
                    )
            else:
                (
                    core_attn_out_non_spec,
                    last_recurrent_state,
                ) = self.chunk_gated_delta_rule(
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    g=g_non_spec,
                    beta=beta_non_spec,
                    initial_state=initial_state,
                    output_final_state=True,
                    cu_seqlens=non_spec_query_start_loc,
                    chunk_indices=attn_metadata.chunk_indices,
                    chunk_offsets=attn_metadata.chunk_offsets,
                    use_qk_l2norm_in_kernel=False,
                    )
            # Init cache
            _xpu_gdn_prefill_fallback_trace_write(
                stage="fallback_post_recurrent",
                trace_enabled=trace_enabled,
                trace_context=trace_context,
                layer_name=self.prefix,
                attn_metadata=attn_metadata,
                tensors={
                    "core_attn_out_non_spec": core_attn_out_non_spec,
                    "last_recurrent_state": last_recurrent_state,
                },
                conv_state=conv_state,
                ssm_state=ssm_state,
                non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            )
            prefill_final_state = last_recurrent_state.to(ssm_state.dtype)
            ssm_state[non_spec_state_indices_tensor] = prefill_final_state
            prefill_mirror_state_indices = getattr(
                attn_metadata, "prefill_mirror_state_indices_tensor", None)
            _xpu_gdn_mirror_prefill_spec_state(
                conv_state,
                ssm_state,
                prefill_mirror_state_indices,
                prefill_final_state,
            )
            if _xpu_gdn_replayssm_spec_enabled():
                self._reset_gdn_replayssm_spec_slots(
                    non_spec_state_indices_tensor)
                self._reset_gdn_replayssm_spec_slots(
                    prefill_mirror_state_indices)
            _gdn_row_trace_write(
                stage="prefill_post_mirror_spec_state",
                layer_name=self.prefix,
                layer_idx=self.layer_idx,
                attn_metadata=attn_metadata,
                tensors={},
                conv_state=conv_state,
                ssm_state=ssm_state,
                state_indices=prefill_mirror_state_indices,
            )
        elif attn_metadata.num_decodes > 0:
            recurrent_state_indices = non_spec_state_indices_tensor
            recurrent_num_accepted_tokens = None
            if recurrent_running_state_pair_indices is not None:
                recurrent_state_indices = recurrent_running_state_pair_indices
                recurrent_num_accepted_tokens = (
                    _xpu_gdn_pair_accepted_counts(
                        recurrent_running_state_pair_indices,
                        num_accepted_tokens,
                    )
                )
            core_attn_out_non_spec, last_recurrent_state = (
                fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a,
                    b=b,
                    dt_bias=self.dt_bias,
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=non_spec_query_start_loc[  # type: ignore[index]
                        : attn_metadata.num_decodes
                        + 1  # type: ignore[attr-defined]
                    ],
                    ssm_state_indices=recurrent_state_indices,
                    num_accepted_tokens=recurrent_num_accepted_tokens,
                    use_qk_l2norm_in_kernel=True,
                )
            )
            _xpu_gdn_sync_trace(
                "post_non_spec_recurrent_update",
                self.prefix,
                self.layer_idx,
            )
        else:
            core_attn_out_non_spec, last_recurrent_state = None, None

        # 3. Merge core attention output
        with timed_region("qwen3_next.gdn.core_output_merge"):
            if (
                spec_sequence_masks is not None
                and core_attn_out_non_spec is not None
            ):
                merged_out = torch.empty(
                    (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                    dtype=core_attn_out_non_spec.dtype,
                    device=core_attn_out_non_spec.device,
                )
                merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
                merged_out.index_copy_(
                    1, non_spec_token_indx, core_attn_out_non_spec)
                core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)
            elif (
                spec_sequence_masks is not None
                and not replayssm_direct_core_out
            ):
                core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
            elif spec_sequence_masks is None:
                assert core_attn_out_non_spec is not None
                core_attn_out[:num_actual_tokens] = (
                    core_attn_out_non_spec.squeeze(0))
        _xpu_gdn_touch_state_after_fallback_core(
            self.prefix,
            self.layer_idx,
            conv_state,
            ssm_state,
            (
                spec_state_indices_tensor
                if spec_state_indices_tensor is not None
                else non_spec_state_indices_tensor
            ),
        )
        _xpu_gdn_sync_after_fallback_core(self.prefix, self.layer_idx)
        _xpu_gdn_sync_trace(
            "post_core_output_merge",
            self.prefix,
            self.layer_idx,
        )
        _gdn_row_trace_write(
            stage="core_exit",
            layer_name=self.prefix,
            layer_idx=self.layer_idx,
            attn_metadata=attn_metadata,
            tensors={"core_attn_out": core_attn_out[:num_actual_tokens]},
            conv_state=conv_state,
            ssm_state=ssm_state,
        )

    def _forward_core_decode_non_spec(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ):
        """
        Core attention computation with a packed non-spec decode fast path.
        """
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]
        _gdn_row_trace_write(
            stage="decode_non_spec_entry",
            layer_name=self.prefix,
            layer_idx=self.layer_idx,
            attn_metadata=attn_metadata,
            tensors={
                "mixed_qkv": mixed_qkv,
                "b": b,
                "a": a,
            },
        )

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        if _xpu_gdn_replayssm_spec_enabled():
            self._commit_gdn_replayssm_pending(
                conv_state,
                attn_metadata.num_accepted_tokens,
                non_spec_state_indices_tensor,
            )
            self._flush_gdn_replayssm_slots(
                ssm_state, non_spec_state_indices_tensor)
        else:
            _xpu_gdn_promote_running_state(
                conv_state,
                ssm_state,
                non_spec_state_indices_tensor,
                attn_metadata.running_state_source_indices_tensor,
                attn_metadata.num_decodes,
                promote_conv=False,
            )
        mixed_qkv_non_spec = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],  # type: ignore[index]
            validate_data=False,
        )
        _gdn_row_trace_write(
            stage="decode_non_spec_post_conv",
            layer_name=self.prefix,
            layer_idx=self.layer_idx,
            attn_metadata=attn_metadata,
            tensors={"mixed_qkv_non_spec": mixed_qkv_non_spec},
        )
        _gdn_row_trace_write(
            stage="decode_non_spec_pre_recurrent",
            layer_name=self.prefix,
            layer_idx=self.layer_idx,
            attn_metadata=attn_metadata,
            tensors={
                "mixed_qkv_non_spec": mixed_qkv_non_spec,
                "a": a,
                "b": b,
            },
            ssm_state=ssm_state,
            state_indices=non_spec_state_indices_tensor[:num_actual_tokens],
        )
        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv_non_spec,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            scale=self.head_k_dim**-0.5,
            initial_state=ssm_state,
            out=out_buf,
            ssm_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],  # type: ignore[index]
            use_qk_l2norm_in_kernel=True,
        )
        _xpu_gdn_touch_state_after_fallback_core(
            self.prefix,
            self.layer_idx,
            conv_state,
            ssm_state,
            non_spec_state_indices_tensor[:num_actual_tokens],
        )
        _xpu_gdn_sync_after_fallback_core(self.prefix, self.layer_idx)
        _gdn_row_trace_write(
            stage="decode_non_spec_post_recurrent",
            layer_name=self.prefix,
            layer_idx=self.layer_idx,
            attn_metadata=attn_metadata,
            tensors={
                "core_attn_out": core_attn_out[:num_actual_tokens],
            },
            ssm_state=ssm_state,
            state_indices=non_spec_state_indices_tensor[:num_actual_tokens],
        )
        return


def gdn_attention_core(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """
    Custom op for the core attention computation.
    Only handles the convolution + recurrent attention part.
    Input/output projections are handled outside this op.
    """
    layer_name = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._forward_core(
        mixed_qkv=mixed_qkv,
        b=b,
        a=a,
        core_attn_out=core_attn_out,
    )


def gdn_attention_core_fake(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Fake implementation for torch.compile."""
    return


direct_register_custom_op(
    op_name="gdn_attention_core",
    op_func=gdn_attention_core,
    mutates_args=["core_attn_out"],
    fake_impl=gdn_attention_core_fake,
)


@triton.jit
def fused_gdn_gating_kernel(
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    seq_len,
    NUM_HEADS: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_HEADS: tl.constexpr,
):
    i_b, i_s, i_d = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)
    off = i_b * seq_len * NUM_HEADS + i_s * NUM_HEADS + head_off
    mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=mask)
    blk_a = tl.load(a + off, mask=mask)
    blk_b = tl.load(b + off, mask=mask)
    blk_bias = tl.load(dt_bias + head_off, mask=mask)
    # If the model is loaded in fp16, without the .float() here, A might be -inf
    x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
    softplus_x = tl.where(
        beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
    )
    blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
    tl.store(g + off, blk_g.to(g.dtype.element_ty), mask=mask)
    # compute beta_output = sigmoid(b)
    blk_beta_output = tl.sigmoid(blk_b.to(tl.float32))
    tl.store(
        beta_output + off, blk_beta_output.to(beta_output.dtype.element_ty), mask=mask
    )


def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused computation of g and beta for Gated Delta Net.
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    beta_output = b.sigmoid()
    TODO maybe use torch.compile to replace this triton kernel
    """
    batch, num_heads = a.shape
    seq_len = 1
    grid = (batch, seq_len, triton.cdiv(num_heads, 8))
    g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(1, batch, num_heads, dtype=b.dtype, device=b.device)
    fused_gdn_gating_kernel[grid](
        g,
        beta_output,
        A_log,
        a,
        b,
        dt_bias,
        seq_len,
        num_heads,
        beta,
        threshold,
        8,
        num_warps=1,
    )
    return g, beta_output


# The current Qwen3.5/Qwen3-Next model modules use the upstream class name,
# while the preserved XPU speculative implementation predates that rename.
# Keep one implementation and expose both names so the experimental XPU path
# remains compatible with the newer model registry on main.
QwenGatedDeltaNetAttention = GatedDeltaNetAttention
