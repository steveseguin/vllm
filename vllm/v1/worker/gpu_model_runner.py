# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import gc
import itertools
import json
import os
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from functools import reduce
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias, cast

import numpy as np
import torch
import torch.distributed
import torch.nn as nn
from tqdm import tqdm

import vllm.envs as envs
from vllm.compilation.counter import compilation_counter
from vllm.compilation.cuda_graph import CUDAGraphStat, CUDAGraphWrapper
from vllm.compilation.monitor import set_cudagraph_capturing_enabled
from vllm.config import (
    CompilationMode,
    CUDAGraphMode,
    VllmConfig,
    get_layers_from_vllm_config,
    set_current_vllm_config,
    update_config,
)
from vllm.config.cache import CacheConfig
from vllm.distributed.ec_transfer import get_ec_transfer, has_ec_transfer
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pp_group,
    get_tp_group,
    graph_capture,
    is_global_first_rank,
    prepare_communication_buffer_for_model,
)
from vllm.forward_context import (
    BatchDescriptor,
    set_forward_context,
)
from vllm.logger import init_logger
from vllm.lora.layers import LoRAMapping, LoRAMappingType
from vllm.model_executor.layers.attention import Attention, MLAAttention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
)
from vllm.model_executor.layers.fused_moe.router.route_capture import (
    pop_route_overlay_snapshot,
    reset_route_overlay_snapshot,
    route_overlay_enabled,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.layers.rotary_embedding import (
    MRotaryEmbedding,
    XDRotaryEmbedding,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
)
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsXDRoPE,
    is_mixture_of_experts,
    supports_eagle3,
    supports_mrope,
    supports_multimodal_pruning,
    supports_realtime,
    supports_transcription,
    supports_xdrope,
)
from vllm.model_executor.models.interfaces_base import (
    VllmModelForPooling,
    is_pooling_model,
    is_text_generation_model,
)
from vllm.model_executor.offloader import (
    create_offloader,
    get_offloader,
    set_offloader,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import (
    BatchedTensorInputs,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.multimodal.utils import group_and_batch_mm_kwargs
from vllm.platforms import current_platform
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingType
from vllm.sequence import IntermediateTensors
from vllm.tasks import GenerationTask, PoolingTask, SupportedTask
from vllm.tracing import instrument
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_utils import DeviceMemoryProfiler, format_gib
from vllm.utils.nvtx_pytorch_hooks import PytHooks
from vllm.utils.platform_utils import is_pin_memory_available, num_compute_units
from vllm.utils.torch_utils import (
    get_dtype_size,
    is_quantized_kv_cache,
    kv_cache_dtype_str_to_dtype,
)
from vllm.utils.xpu_decode_timing import (
    begin_timing_step,
    end_timing_step,
    timed_region,
)
from vllm.utils.xpu_finite_trace import trace_tensor
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadataBuilder
from vllm.v1.attention.backends.tree_attn import TreeAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    create_fast_prefill_custom_backend,
    get_dcp_local_seq_lens,
    reorder_batch_to_split_decodes_and_prefills,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ChunkedLocalAttentionSpec,
    CrossAttentionSpec,
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ECConnectorOutput,
    KVConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
    PoolerOutput,
    SamplerOutput,
    make_empty_encoder_model_runner_output,
)
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates
from vllm.v1.sample.logits_processor import LogitsProcessors, build_logitsprocs
from vllm.v1.sample.logits_processor.interface import LogitsProcessor
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    RejectionSampler,
)
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.dflash import DFlashProposer
from vllm.v1.spec_decode.draft_model import DraftModelProposer
from vllm.v1.spec_decode.eagle import EagleProposer
from vllm.v1.spec_decode.extract_hidden_states import ExtractHiddenStatesProposer
from vllm.v1.spec_decode.medusa import MedusaProposer
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer_gpu import (
    NgramProposerGPU,
    copy_num_valid_draft_tokens,
    update_ngram_gpu_tensors_incremental,
    update_scheduler_for_invalid_drafts,
)
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
from vllm.v1.spec_decode.utils import update_num_computed_tokens_for_batch_change
from vllm.v1.structured_output.utils import apply_grammar_bitmask
from vllm.v1.utils import CpuGpuBuffer, record_function_or_nullcontext
from vllm.v1.worker import mamba_utils
from vllm.v1.worker.cp_utils import (
    check_attention_cp_compatibility,
    get_total_cp_world_size,
)
from vllm.v1.worker.dp_utils import coordinate_batch_across_dp
from vllm.v1.worker.ec_connector_model_runner_mixin import ECConnectorModelRunnerMixin
from vllm.v1.worker.gpu.pool.late_interaction_runner import LateInteractionRunner
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.gpu_ubatch_wrapper import UBatchWrapper
from vllm.v1.worker.kv_connector_model_runner_mixin import KVConnectorModelRunnerMixin
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.ubatch_utils import (
    UBatchSlices,
    check_ubatch_thresholds,
    maybe_create_ubatch_slices,
    split_attn_metadata,
)
from vllm.v1.worker.utils import is_residual_scattered_for_sp
from vllm.v1.worker.workspace import lock_workspace

from .utils import (
    AttentionGroup,
    KVBlockZeroer,
    add_kv_sharing_layers_to_kv_cache_groups,
    bind_kv_cache,
    prepare_kernel_block_sizes,
    sanity_check_mm_encoder_outputs,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.spec_decode.ngram_proposer import NgramProposer
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

logger = init_logger(__name__)


def _select_sample_hidden_states(
    hidden_states: torch.Tensor, logits_indices: torch.Tensor
) -> torch.Tensor:
    if (
        os.environ.get("VLLM_XPU_SAFE_SAMPLE_HIDDEN_SELECT", "0") == "1"
        and hidden_states.device.type == "xpu"
    ):
        if hidden_states.shape[0] == logits_indices.numel():
            return hidden_states
        return torch.index_select(hidden_states, 0, logits_indices)
    return hidden_states[logits_indices]


def _compute_logits(
    model: nn.Module, sample_hidden_states: torch.Tensor
) -> torch.Tensor:
    chunk_rows_s = os.environ.get("VLLM_XPU_CHUNKED_COMPUTE_LOGITS_ROWS", "0")
    try:
        chunk_rows = int(chunk_rows_s)
    except ValueError:
        chunk_rows = 0
    if (
        chunk_rows <= 0
        or sample_hidden_states.device.type != "xpu"
        or sample_hidden_states.shape[0] <= chunk_rows
    ):
        logits = model.compute_logits(sample_hidden_states)
        _xpu_sync_debug_stage("after_compute_logits_direct")
        return logits

    logits: torch.Tensor | None = None
    for start in range(0, sample_hidden_states.shape[0], chunk_rows):
        end = min(start + chunk_rows, sample_hidden_states.shape[0])
        logits_chunk = model.compute_logits(sample_hidden_states[start:end])
        _xpu_sync_debug_stage(f"after_compute_logits_chunk_{start}_{end}")
        if logits is None:
            logits = torch.empty(
                (sample_hidden_states.shape[0],) + tuple(logits_chunk.shape[1:]),
                dtype=logits_chunk.dtype,
                device=logits_chunk.device,
            )
            _xpu_sync_debug_stage("after_compute_logits_alloc")
        logits[start:end].copy_(logits_chunk)
        _xpu_sync_debug_stage(f"after_compute_logits_copy_{start}_{end}")

    assert logits is not None
    return logits


def _get_top_tokens(
    model: nn.Module, sample_hidden_states: torch.Tensor
) -> torch.Tensor:
    chunk_rows_s = os.environ.get("VLLM_XPU_CHUNKED_LOCAL_ARGMAX_ROWS", "0")
    try:
        chunk_rows = int(chunk_rows_s)
    except ValueError:
        chunk_rows = 0
    if (
        chunk_rows <= 0
        or sample_hidden_states.device.type != "xpu"
        or sample_hidden_states.shape[0] <= chunk_rows
    ):
        sampled_token_ids = model.get_top_tokens(sample_hidden_states)
        _xpu_sync_debug_stage("after_local_argmax_direct")
        return sampled_token_ids

    sampled_token_ids: torch.Tensor | None = None
    for start in range(0, sample_hidden_states.shape[0], chunk_rows):
        end = min(start + chunk_rows, sample_hidden_states.shape[0])
        chunk_token_ids = model.get_top_tokens(sample_hidden_states[start:end])
        _xpu_sync_debug_stage(f"after_local_argmax_chunk_{start}_{end}")
        if sampled_token_ids is None:
            sampled_token_ids = torch.empty(
                (sample_hidden_states.shape[0],) + tuple(chunk_token_ids.shape[1:]),
                dtype=chunk_token_ids.dtype,
                device=chunk_token_ids.device,
            )
            _xpu_sync_debug_stage("after_local_argmax_alloc")
        sampled_token_ids[start:end].copy_(chunk_token_ids)
        _xpu_sync_debug_stage(f"after_local_argmax_copy_{start}_{end}")

    assert sampled_token_ids is not None
    return sampled_token_ids


def _xpu_sync_debug_stage(stage: str) -> None:
    stages = {
        item.strip()
        for item in os.environ.get("VLLM_XPU_SYNC_DEBUG_STAGES", "").split(",")
        if item.strip()
    }
    if "*" not in stages and stage not in stages:
        return
    logger.info("XPU sync debug stage begin: %s", stage)
    try:
        torch.xpu.synchronize()
    except Exception as exc:
        raise RuntimeError(f"XPU sync failed at {stage}") from exc
    logger.info("XPU sync debug stage end: %s", stage)


AttnMetadataDict: TypeAlias = dict[str, AttentionMetadata]
# list when ubatching is enabled
PerLayerAttnMetadata: TypeAlias = list[AttnMetadataDict] | AttnMetadataDict


# Wrapper for ModelRunnerOutput to support overlapped execution.
class _CompletedCopyEvent:
    def synchronize(self) -> None:
        return None


class _DeferredXpuOutputCopyEvent:
    def __init__(self, output: "AsyncGPUModelRunnerOutput") -> None:
        self.output = output

    def synchronize(self) -> None:
        self.output.finish_deferred_xpu_output_copy()


def _new_copy_stream(device_type: str):
    if device_type == "xpu" and hasattr(torch, "xpu"):
        return torch.xpu.Stream()
    return torch.cuda.Stream()


def _new_copy_event(device_type: str):
    if device_type == "xpu" and hasattr(torch, "xpu"):
        if _XPU_ASYNC_OUTPUT_DEVICE_TIMING:
            return torch.xpu.Event(enable_timing=True)
        return torch.xpu.Event()
    if _XPU_ASYNC_OUTPUT_DEVICE_TIMING:
        return torch.Event(enable_timing=True)
    return torch.Event()


def _current_copy_stream(device_type: str):
    if device_type == "xpu" and hasattr(torch, "xpu"):
        return torch.xpu.current_stream()
    return torch.cuda.current_stream()


def _copy_stream_context(stream, device_type: str):
    if device_type == "xpu" and hasattr(torch, "xpu"):
        return torch.xpu.stream(stream)
    return torch.cuda.stream(stream)


_XPU_ASYNC_OUTPUT_TIMING = os.environ.get("VLLM_XPU_ASYNC_OUTPUT_TIMING", "0") == "1"
_XPU_ASYNC_OUTPUT_TIMING_PRINT_EVERY = max(
    1, int(os.environ.get("VLLM_XPU_ASYNC_OUTPUT_TIMING_PRINT_EVERY", "1") or "1")
)
_XPU_ASYNC_OUTPUT_TIMING_SKIP_FIRST = max(
    0, int(os.environ.get("VLLM_XPU_ASYNC_OUTPUT_TIMING_SKIP_FIRST", "0") or "0")
)
_XPU_ASYNC_OUTPUT_TIMING_RANK = os.environ.get("VLLM_XPU_ASYNC_OUTPUT_TIMING_RANK")
_XPU_ASYNC_OUTPUT_SEEN = 0
_XPU_ASYNC_OUTPUT_DEVICE_TIMING = (
    os.environ.get("VLLM_XPU_ASYNC_OUTPUT_DEVICE_TIMING", "0") == "1"
)
_XPU_PRE_SAMPLER_BOUNDARY_TIMING = (
    os.environ.get("VLLM_XPU_PRE_SAMPLER_BOUNDARY_TIMING", "0") == "1"
)
_XPU_PRE_SAMPLER_BOUNDARY_DEVICE_ELAPSED = (
    os.environ.get("VLLM_XPU_PRE_SAMPLER_BOUNDARY_DEVICE_ELAPSED", "0") == "1"
)
_XPU_PRE_SAMPLER_BOUNDARY_EVENTS = {
    item.strip()
    for item in os.environ.get(
        "VLLM_XPU_PRE_SAMPLER_BOUNDARY_EVENTS",
        (
            "forward_end_event,compute_logits_end_event,"
            "sample_start_event,sample_end_event,pre_async_wrap_event"
        ),
    ).split(",")
    if item.strip()
}
_XPU_FORWARD_BOUNDARY_SYNC = (
    os.environ.get("VLLM_XPU_FORWARD_BOUNDARY_SYNC", "0") == "1"
)
_XPU_FORWARD_BOUNDARY_PRINT_EVERY = max(
    1, int(os.environ.get("VLLM_XPU_FORWARD_BOUNDARY_PRINT_EVERY", "1") or "1")
)
_XPU_FORWARD_BOUNDARY_SKIP_FIRST = max(
    0, int(os.environ.get("VLLM_XPU_FORWARD_BOUNDARY_SKIP_FIRST", "0") or "0")
)
_XPU_FORWARD_BOUNDARY_RANK = os.environ.get("VLLM_XPU_FORWARD_BOUNDARY_RANK")
_XPU_FORWARD_BOUNDARY_SEEN = 0
_XPU_STAGE_BOUNDARY_SYNC = os.environ.get("VLLM_XPU_STAGE_BOUNDARY_SYNC", "0") == "1"
_XPU_STAGE_BOUNDARY_PRINT_EVERY = max(
    1, int(os.environ.get("VLLM_XPU_STAGE_BOUNDARY_PRINT_EVERY", "1") or "1")
)
_XPU_STAGE_BOUNDARY_SKIP_FIRST = max(
    0, int(os.environ.get("VLLM_XPU_STAGE_BOUNDARY_SKIP_FIRST", "0") or "0")
)
_XPU_STAGE_BOUNDARY_RANK = os.environ.get("VLLM_XPU_STAGE_BOUNDARY_RANK")
_XPU_STAGE_BOUNDARY_SEEN = 0
_XPU_STAGE_BOUNDARY_DEVICE_ELAPSED = (
    os.environ.get("VLLM_XPU_STAGE_BOUNDARY_DEVICE_ELAPSED", "0") == "1"
)
_XPU_STAGE_BOUNDARY_EVENTS = {
    item.strip()
    for item in os.environ.get(
        "VLLM_XPU_STAGE_BOUNDARY_EVENTS",
        (
            "execute_entry_event,forward_start_event,forward_end_event,"
            "select_sample_hidden_start_event,select_sample_hidden_end_event,"
            "compute_logits_start_event,compute_logits_end_event,"
            "execute_state_ready_event,sample_start_event,sample_end_event,"
            "state_update_end_event,bookkeeping_start_event,"
            "bookkeeping_end_event,pre_async_wrap_event"
        ),
    ).split(",")
    if item.strip()
}


def _xpu_async_output_rank_label() -> str:
    for name in ("LOCAL_RANK", "RANK", "VLLM_LOCAL_RANK", "VLLM_RANK"):
        value = os.environ.get(name)
        if value is not None:
            return value
    return f"pid{os.getpid()}"


def _xpu_async_output_rank_enabled(rank: str) -> bool:
    return (
        _XPU_ASYNC_OUTPUT_TIMING_RANK is None
        or _XPU_ASYNC_OUTPUT_TIMING_RANK == ""
        or _XPU_ASYNC_OUTPUT_TIMING_RANK == rank
    )


def _xpu_async_output_should_print() -> tuple[bool, int, str]:
    global _XPU_ASYNC_OUTPUT_SEEN
    rank = _xpu_async_output_rank_label()
    if not _XPU_ASYNC_OUTPUT_TIMING or not _xpu_async_output_rank_enabled(rank):
        return False, 0, rank
    _XPU_ASYNC_OUTPUT_SEEN += 1
    event_id = _XPU_ASYNC_OUTPUT_SEEN
    should_print = (
        event_id > _XPU_ASYNC_OUTPUT_TIMING_SKIP_FIRST
        and (event_id - _XPU_ASYNC_OUTPUT_TIMING_SKIP_FIRST)
        % _XPU_ASYNC_OUTPUT_TIMING_PRINT_EVERY
        == 0
    )
    return should_print, event_id, rank


def _xpu_forward_boundary_rank_enabled(rank: str) -> bool:
    return (
        _XPU_FORWARD_BOUNDARY_RANK is None
        or _XPU_FORWARD_BOUNDARY_RANK == ""
        or _XPU_FORWARD_BOUNDARY_RANK == rank
    )


def _xpu_forward_boundary_should_print() -> tuple[bool, int, str]:
    global _XPU_FORWARD_BOUNDARY_SEEN
    rank = _xpu_async_output_rank_label()
    if not _XPU_FORWARD_BOUNDARY_SYNC or not _xpu_forward_boundary_rank_enabled(rank):
        return False, 0, rank
    _XPU_FORWARD_BOUNDARY_SEEN += 1
    event_id = _XPU_FORWARD_BOUNDARY_SEEN
    should_print = (
        event_id > _XPU_FORWARD_BOUNDARY_SKIP_FIRST
        and (event_id - _XPU_FORWARD_BOUNDARY_SKIP_FIRST)
        % _XPU_FORWARD_BOUNDARY_PRINT_EVERY
        == 0
    )
    return should_print, event_id, rank


def _xpu_forward_boundary_print(payload: dict[str, object]) -> None:
    print(
        "[vllm-xpu-forward-boundary] "
        + json.dumps(payload, sort_keys=True, separators=(",", ":")),
        flush=True,
    )


def _xpu_stage_boundary_rank_enabled(rank: str) -> bool:
    return (
        _XPU_STAGE_BOUNDARY_RANK is None
        or _XPU_STAGE_BOUNDARY_RANK == ""
        or _XPU_STAGE_BOUNDARY_RANK == rank
    )


def _xpu_stage_boundary_should_print() -> tuple[bool, int, str]:
    global _XPU_STAGE_BOUNDARY_SEEN
    rank = _xpu_async_output_rank_label()
    if not _XPU_STAGE_BOUNDARY_SYNC or not _xpu_stage_boundary_rank_enabled(rank):
        return False, 0, rank
    _XPU_STAGE_BOUNDARY_SEEN += 1
    event_id = _XPU_STAGE_BOUNDARY_SEEN
    should_print = (
        event_id > _XPU_STAGE_BOUNDARY_SKIP_FIRST
        and (event_id - _XPU_STAGE_BOUNDARY_SKIP_FIRST)
        % _XPU_STAGE_BOUNDARY_PRINT_EVERY
        == 0
    )
    return should_print, event_id, rank


def _xpu_stage_boundary_print(payload: dict[str, object]) -> None:
    print(
        "[vllm-xpu-stage-boundary] "
        + json.dumps(payload, sort_keys=True, separators=(",", ":")),
        flush=True,
    )


def _xpu_async_output_ms_since(start_ns: int) -> float:
    return (time.perf_counter_ns() - start_ns) / 1e6


def _xpu_async_output_new_timing_event(device_type: str):
    if not _XPU_ASYNC_OUTPUT_DEVICE_TIMING:
        return None
    try:
        if device_type == "xpu" and hasattr(torch, "xpu"):
            return torch.xpu.Event(enable_timing=True)
        if device_type == "cuda" and torch.cuda.is_available():
            return torch.cuda.Event(enable_timing=True)
    except Exception:
        return None
    return None


def _xpu_async_output_record_timing_event(device_type: str):
    event = _xpu_async_output_new_timing_event(device_type)
    if event is None:
        return None
    try:
        event.record()
        return event
    except Exception:
        return None


def _xpu_async_output_record_boundary_event(event_key: str, device_type: str):
    is_forward_boundary = event_key in {
        "forward_start_event",
        "forward_end_event",
    }
    record_for_pre_sampler = (
        _XPU_PRE_SAMPLER_BOUNDARY_TIMING
        and event_key in _XPU_PRE_SAMPLER_BOUNDARY_EVENTS
    )
    record_for_forward = _XPU_FORWARD_BOUNDARY_SYNC and is_forward_boundary
    record_for_stage = (
        _XPU_STAGE_BOUNDARY_SYNC and event_key in _XPU_STAGE_BOUNDARY_EVENTS
    )
    if not (record_for_pre_sampler or record_for_forward or record_for_stage):
        return None
    try:
        enable_timing = (
            _XPU_PRE_SAMPLER_BOUNDARY_DEVICE_ELAPSED
            or _XPU_STAGE_BOUNDARY_DEVICE_ELAPSED
        )
        if device_type == "xpu" and hasattr(torch, "xpu"):
            event = torch.xpu.Event(enable_timing=enable_timing)
        elif device_type == "cuda" and torch.cuda.is_available():
            event = torch.cuda.Event(enable_timing=enable_timing)
        else:
            return None
        event.record()
        return event
    except Exception:
        return None


def _xpu_async_output_record_timeline_event(event_key: str, device_type: str):
    if _XPU_ASYNC_OUTPUT_DEVICE_TIMING:
        return _xpu_async_output_record_timing_event(device_type)
    return _xpu_async_output_record_boundary_event(event_key, device_type)


def _xpu_async_output_record_timing_event_on_stream(event, stream, device_type: str):
    if event is None:
        return None
    try:
        with _copy_stream_context(stream, device_type):
            event.record()
        return event
    except Exception:
        return None


def _xpu_async_output_elapsed_ms(start_event, end_event) -> float | None:
    if start_event is None or end_event is None:
        return None
    try:
        return float(start_event.elapsed_time(end_event))
    except Exception:
        return None


def _xpu_async_output_shape(tensor: torch.Tensor | None) -> list[int] | None:
    if tensor is None:
        return None
    return [int(dim) for dim in tensor.shape]


def _xpu_async_output_is_pinned(tensor: torch.Tensor | None) -> bool | None:
    if tensor is None or tensor.device.type != "cpu":
        return None
    try:
        return bool(tensor.is_pinned())
    except RuntimeError:
        return None


def _xpu_mask_row_true(mask: torch.Tensor | None, row: int) -> bool:
    if mask is None:
        return False
    try:
        flat = mask.reshape(-1)
        if row < 0 or row >= flat.numel():
            return False
        return bool(flat[row].detach().to("cpu").item())
    except Exception:
        return False


def _xpu_mask_to_req_ids(
    mask: torch.Tensor | None,
    req_ids: Sequence[str],
) -> list[str]:
    if mask is None:
        return []
    suppressed_req_ids: list[str] = []
    try:
        mask_cpu = mask.detach().to("cpu").reshape(-1).tolist()
    except Exception:
        return suppressed_req_ids
    for idx, value in enumerate(mask_cpu):
        if idx >= len(req_ids):
            break
        if bool(value):
            suppressed_req_ids.append(req_ids[idx])
    return suppressed_req_ids


def _xpu_async_output_print(payload: dict[str, object]) -> None:
    print(
        "[vllm-xpu-async-output] "
        + json.dumps(payload, sort_keys=True, separators=(",", ":")),
        flush=True,
    )


class AsyncGPUModelRunnerOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampled_token_ids: torch.Tensor,
        logprobs_tensors: LogprobsTensors | None,
        invalid_req_indices: list[int],
        async_output_copy_stream: torch.cuda.Stream,
        vocab_size: int,
        sampled_token_ids_cpu_buffer: torch.Tensor | None = None,
        device_timeline: dict[str, object] | None = None,
        xpu_suppressed_bonus_mask: torch.Tensor | None = None,
        xpu_suppressed_replacement_mask: torch.Tensor | None = None,
    ):
        self._model_runner_output = model_runner_output
        self._invalid_req_indices = invalid_req_indices
        device_type = sampled_token_ids.device.type
        self._xpu_async_output_device_timeline = device_timeline or {}

        # Event on the copy stream so we can synchronize the non-blocking copy.
        self.async_copy_ready_event = _new_copy_event(device_type)

        # Keep a reference to the device tensor to avoid it being
        # deallocated until we finish copying it to the host.
        self._sampled_token_ids = sampled_token_ids
        self.vocab_size = vocab_size
        self._logprobs_tensors = logprobs_tensors
        self._xpu_suppressed_bonus_mask = xpu_suppressed_bonus_mask
        self._xpu_suppressed_replacement_mask = xpu_suppressed_replacement_mask
        self._deferred_xpu_output_copy = False
        self._xpu_async_output_object_id = id(self)
        self._xpu_async_output_created_ns = time.perf_counter_ns()
        self._xpu_async_output_copy_submit_start_ns: int | None = None
        self._xpu_async_output_copy_submit_end_ns: int | None = None
        self._xpu_async_output_default_before_copy_event = None
        self._xpu_async_output_copy_stream_entry_event = None
        self._xpu_async_output_copy_mode = "default_nonblocking"
        self._xpu_async_output_copy_submit_ms: float | None = None
        self._xpu_async_output_source_dtype = str(self._sampled_token_ids.dtype)
        self._xpu_async_output_source_shape = _xpu_async_output_shape(
            self._sampled_token_ids
        )
        self._xpu_async_output_reuse_buffer_available = (
            sampled_token_ids_cpu_buffer is not None
        )
        self._xpu_async_output_reuse_buffer_dtype = (
            str(sampled_token_ids_cpu_buffer.dtype)
            if sampled_token_ids_cpu_buffer is not None
            else None
        )
        self._xpu_async_output_reuse_buffer_shape = (
            _xpu_async_output_shape(sampled_token_ids_cpu_buffer)
            if sampled_token_ids_cpu_buffer is not None
            else None
        )
        self._xpu_async_output_reuse_buffer_reject_reason: str | None = None

        if (
            os.environ.get("VLLM_XPU_DEFER_ASYNC_OUTPUT_COPY", "0") == "1"
            and self._sampled_token_ids.device.type == "xpu"
            and self._logprobs_tensors is None
        ):
            copy_start_ns = time.perf_counter_ns()
            self._xpu_async_output_copy_submit_start_ns = copy_start_ns
            self._xpu_async_output_copy_mode = "deferred_xpu_copy"
            self.sampled_token_ids_cpu = torch.empty(
                self._sampled_token_ids.shape,
                dtype=self._sampled_token_ids.dtype,
                device="cpu",
            )
            self._logprobs_tensors_cpu = None
            self._deferred_xpu_output_copy = True
            self.async_copy_ready_event = _DeferredXpuOutputCopyEvent(self)
            copy_end_ns = time.perf_counter_ns()
            self._xpu_async_output_copy_submit_end_ns = copy_end_ns
            self._xpu_async_output_copy_submit_ms = (copy_end_ns - copy_start_ns) / 1e6
            return

        if (
            os.environ.get("VLLM_XPU_SYNC_ASYNC_OUTPUT_COPY", "0") == "1"
            and self._sampled_token_ids.device.type == "xpu"
        ):
            copy_start_ns = time.perf_counter_ns()
            self._xpu_async_output_copy_submit_start_ns = copy_start_ns
            self._xpu_async_output_copy_mode = "sync_copy"
            self.sampled_token_ids_cpu = self._sampled_token_ids.to("cpu")
            self._logprobs_tensors_cpu = (
                LogprobsTensors(
                    self._logprobs_tensors.logprob_token_ids.to("cpu"),
                    self._logprobs_tensors.logprobs.to("cpu"),
                    self._logprobs_tensors.selected_token_ranks.to("cpu"),
                    self._logprobs_tensors.cu_num_generated_tokens,
                )
                if self._logprobs_tensors
                else None
            )
            self.async_copy_ready_event = _CompletedCopyEvent()
            copy_end_ns = time.perf_counter_ns()
            self._xpu_async_output_copy_submit_end_ns = copy_end_ns
            self._xpu_async_output_copy_submit_ms = (copy_end_ns - copy_start_ns) / 1e6
            return

        reuse_requested = (
            os.environ.get("VLLM_XPU_REUSE_ASYNC_OUTPUT_COPY_BUFFER", "0") == "1"
        )
        reuse_allowed = True
        if not reuse_requested:
            reuse_allowed = False
            self._xpu_async_output_reuse_buffer_reject_reason = "disabled"
        elif self._sampled_token_ids.device.type != "xpu":
            reuse_allowed = False
            self._xpu_async_output_reuse_buffer_reject_reason = "not_xpu"
        elif self._logprobs_tensors is not None:
            reuse_allowed = False
            self._xpu_async_output_reuse_buffer_reject_reason = "has_logprobs"
        elif sampled_token_ids_cpu_buffer is None:
            reuse_allowed = False
            self._xpu_async_output_reuse_buffer_reject_reason = "no_buffer"
        elif sampled_token_ids_cpu_buffer.dtype != self._sampled_token_ids.dtype:
            reuse_allowed = False
            self._xpu_async_output_reuse_buffer_reject_reason = "dtype_mismatch"
        elif (
            sampled_token_ids_cpu_buffer.shape[0] < self._sampled_token_ids.shape[0]
            or sampled_token_ids_cpu_buffer.shape[1] < self._sampled_token_ids.shape[1]
        ):
            reuse_allowed = False
            self._xpu_async_output_reuse_buffer_reject_reason = "shape_mismatch"

        if reuse_allowed and sampled_token_ids_cpu_buffer is not None:
            copy_start_ns = time.perf_counter_ns()
            self._xpu_async_output_copy_submit_start_ns = copy_start_ns
            self._xpu_async_output_copy_mode = "reuse_buffer_nonblocking"
            self.sampled_token_ids_cpu = sampled_token_ids_cpu_buffer[
                : self._sampled_token_ids.shape[0],
                : self._sampled_token_ids.shape[1],
            ]
            self._logprobs_tensors_cpu = None
            default_stream = _current_copy_stream(device_type)
            self._xpu_async_output_default_before_copy_event = (
                _xpu_async_output_record_timing_event(device_type)
            )
            self._xpu_async_output_copy_stream_entry_event = (
                _xpu_async_output_new_timing_event(device_type)
            )
            with _copy_stream_context(async_output_copy_stream, device_type):
                if self._xpu_async_output_copy_stream_entry_event is not None:
                    self._xpu_async_output_copy_stream_entry_event.record()
                async_output_copy_stream.wait_stream(default_stream)
                self.sampled_token_ids_cpu.copy_(
                    self._sampled_token_ids, non_blocking=True
                )
                self.async_copy_ready_event.record()
            copy_end_ns = time.perf_counter_ns()
            self._xpu_async_output_copy_submit_end_ns = copy_end_ns
            self._xpu_async_output_copy_submit_ms = (copy_end_ns - copy_start_ns) / 1e6
            return

        # Initiate the copy on a separate stream, but do not synchronize it.
        copy_start_ns = time.perf_counter_ns()
        self._xpu_async_output_copy_submit_start_ns = copy_start_ns
        self._xpu_async_output_copy_mode = "default_nonblocking"
        default_stream = _current_copy_stream(device_type)
        self._xpu_async_output_default_before_copy_event = (
            _xpu_async_output_record_timing_event(device_type)
        )
        self._xpu_async_output_copy_stream_entry_event = (
            _xpu_async_output_new_timing_event(device_type)
        )
        with _copy_stream_context(async_output_copy_stream, device_type):
            if self._xpu_async_output_copy_stream_entry_event is not None:
                self._xpu_async_output_copy_stream_entry_event.record()
            async_output_copy_stream.wait_stream(default_stream)
            self.sampled_token_ids_cpu = self._sampled_token_ids.to(
                "cpu", non_blocking=True
            )
            self._logprobs_tensors_cpu = (
                self._logprobs_tensors.to_cpu_nonblocking()
                if self._logprobs_tensors
                else None
            )
            self.async_copy_ready_event.record()
        copy_end_ns = time.perf_counter_ns()
        self._xpu_async_output_copy_submit_end_ns = copy_end_ns
        self._xpu_async_output_copy_submit_ms = (copy_end_ns - copy_start_ns) / 1e6

    def finish_deferred_xpu_output_copy(self) -> None:
        if not self._deferred_xpu_output_copy:
            return
        with torch.inference_mode():
            if os.environ.get("VLLM_XPU_DEFERRED_COPY_SYNC_DEVICE", "1") != "0":
                torch.xpu.synchronize()
            self.sampled_token_ids_cpu.copy_(self._sampled_token_ids)
        self._deferred_xpu_output_copy = False

    def get_output(self) -> ModelRunnerOutput:
        """Copy the device tensors to the host and return a ModelRunnerOutput.

        This function blocks until the copy is finished.
        """
        should_print, event_id, rank = _xpu_async_output_should_print()
        total_start_ns = time.perf_counter_ns()
        created_ns = getattr(self, "_xpu_async_output_created_ns", None)
        copy_submit_start_ns = getattr(
            self, "_xpu_async_output_copy_submit_start_ns", None
        )
        copy_submit_end_ns = getattr(self, "_xpu_async_output_copy_submit_end_ns", None)
        created_to_get_output_ms = (
            (total_start_ns - created_ns) / 1e6 if isinstance(created_ns, int) else None
        )
        copy_start_to_get_output_ms = (
            (total_start_ns - copy_submit_start_ns) / 1e6
            if isinstance(copy_submit_start_ns, int)
            else None
        )
        copy_end_to_get_output_ms = (
            (total_start_ns - copy_submit_end_ns) / 1e6
            if isinstance(copy_submit_end_ns, int)
            else None
        )
        max_gen_len = self.sampled_token_ids_cpu.shape[-1]
        sync_start_ns = time.perf_counter_ns()
        device_timeline = getattr(self, "_xpu_async_output_device_timeline", {})
        sync_stage_split_enabled = os.environ.get(
            "VLLM_XPU_ASYNC_OUTPUT_SYNC_STAGE_SPLIT", "0"
        ) == "1" and isinstance(device_timeline, dict)
        pre_sampler_stage_sync_ms: dict[str, float] | None = None
        pre_sampler_device_elapsed_ms: dict[str, float | None] | None = None
        pre_sampler_metadata: dict[str, object] | None = None
        sync_pre_sampler_split_enabled = os.environ.get(
            "VLLM_XPU_ASYNC_OUTPUT_SYNC_PRE_SAMPLER_SPLIT", "0"
        ) == "1" and isinstance(device_timeline, dict)
        stage_sample_end_sync_ms = None
        stage_state_update_sync_ms = None
        stage_bookkeeping_sync_ms = None
        stage_pre_async_wrap_sync_ms = None
        sampler_stage_sync_ms: dict[str, float] | None = None
        sampler_device_elapsed_ms: dict[str, float | None] | None = None
        sampler_metadata: dict[str, object] | None = None
        sync_sampler_split_enabled = os.environ.get(
            "VLLM_XPU_ASYNC_OUTPUT_SYNC_SAMPLER_SPLIT", "0"
        ) == "1" and isinstance(device_timeline, dict)
        sync_split_enabled = (
            os.environ.get("VLLM_XPU_ASYNC_OUTPUT_SYNC_SPLIT", "0") == "1"
            or sync_stage_split_enabled
            or sync_sampler_split_enabled
            or sync_pre_sampler_split_enabled
        ) and (
            self._xpu_async_output_default_before_copy_event is not None
            or sync_pre_sampler_split_enabled
            or sync_sampler_split_enabled
            or sync_stage_split_enabled
        )
        default_ready_sync_ms = None
        copy_after_default_sync_ms = None
        if sync_split_enabled:
            if sync_pre_sampler_split_enabled:
                pre_sampler_events = (
                    ("execute_entry_event", "execute_entry"),
                    ("forward_start_event", "forward_start"),
                    ("forward_end_event", "forward_end"),
                    ("select_sample_hidden_start_event", "select_sample_hidden_start"),
                    ("select_sample_hidden_end_event", "select_sample_hidden_end"),
                    ("clone_sample_hidden_start_event", "clone_sample_hidden_start"),
                    ("clone_sample_hidden_end_event", "clone_sample_hidden_end"),
                    ("compute_logits_start_event", "compute_logits_start"),
                    ("compute_logits_end_event", "compute_logits_end"),
                    ("local_argmax_start_event", "local_argmax_start"),
                    ("local_argmax_end_event", "local_argmax_end"),
                    ("execute_state_ready_event", "execute_state_ready"),
                    ("sample_start_event", "sample_start"),
                    ("sampler_entry_event", "sampler_entry"),
                )
                pre_sampler_stage_sync_ms = {}
                for event_key, timing_key in pre_sampler_events:
                    event = device_timeline.get(event_key)
                    if event is None:
                        continue
                    pre_sampler_sync_start_ns = time.perf_counter_ns()
                    event.synchronize()
                    pre_sampler_stage_sync_ms[timing_key] = _xpu_async_output_ms_since(
                        pre_sampler_sync_start_ns
                    )
            if sync_sampler_split_enabled:
                sampler_events = (
                    ("sampler_entry_event", "sampler_entry"),
                    ("sampler_raw_logprobs_end_event", "sampler_raw_logprobs"),
                    ("sampler_fp32_cast_end_event", "sampler_fp32_cast"),
                    ("sampler_processors_end_event", "sampler_processors"),
                    ("sampler_greedy_start_event", "sampler_greedy_start"),
                    ("sampler_greedy_end_event", "sampler_greedy_end"),
                    ("sampler_sample_call_end_event", "sampler_sample_call"),
                    ("sampler_long_end_event", "sampler_long"),
                    (
                        "sampler_specific_logprobs_end_event",
                        "sampler_specific_logprobs",
                    ),
                    ("sampler_int32_end_event", "sampler_int32"),
                    ("sampler_output_ready_event", "sampler_output_ready"),
                )
                sampler_stage_sync_ms = {}
                for event_key, timing_key in sampler_events:
                    event = device_timeline.get(event_key)
                    if event is None:
                        continue
                    sampler_sync_start_ns = time.perf_counter_ns()
                    event.synchronize()
                    sampler_stage_sync_ms[timing_key] = _xpu_async_output_ms_since(
                        sampler_sync_start_ns
                    )
            if sync_stage_split_enabled:
                stage_events = (
                    ("sample_end_event", "sample"),
                    ("state_update_end_event", "state_update"),
                    ("bookkeeping_end_event", "bookkeeping"),
                    ("pre_async_wrap_event", "pre_async_wrap"),
                )
                stage_timings: dict[str, float] = {}
                for event_key, timing_key in stage_events:
                    event = device_timeline.get(event_key)
                    if event is None:
                        continue
                    stage_sync_start_ns = time.perf_counter_ns()
                    event.synchronize()
                    stage_timings[timing_key] = _xpu_async_output_ms_since(
                        stage_sync_start_ns
                    )
                stage_sample_end_sync_ms = stage_timings.get("sample")
                stage_state_update_sync_ms = stage_timings.get("state_update")
                stage_bookkeeping_sync_ms = stage_timings.get("bookkeeping")
                stage_pre_async_wrap_sync_ms = stage_timings.get("pre_async_wrap")
            if self._xpu_async_output_default_before_copy_event is not None:
                default_sync_start_ns = time.perf_counter_ns()
                self._xpu_async_output_default_before_copy_event.synchronize()
                default_ready_sync_ms = _xpu_async_output_ms_since(
                    default_sync_start_ns
                )
            copy_sync_start_ns = time.perf_counter_ns()
            self.async_copy_ready_event.synchronize()
            copy_after_default_sync_ms = _xpu_async_output_ms_since(copy_sync_start_ns)
        else:
            self.async_copy_ready_event.synchronize()
        sync_end_ns = time.perf_counter_ns()
        sync_ms = _xpu_async_output_ms_since(sync_start_ns)
        copy_end_to_sync_done_ms = (
            (sync_end_ns - copy_submit_end_ns) / 1e6
            if isinstance(copy_submit_end_ns, int)
            else None
        )
        device_sample_ms = _xpu_async_output_elapsed_ms(
            device_timeline.get("sample_start_event")
            if isinstance(device_timeline, dict)
            else None,
            device_timeline.get("sample_end_event")
            if isinstance(device_timeline, dict)
            else None,
        )
        device_sample_end_to_state_update_end_ms = _xpu_async_output_elapsed_ms(
            device_timeline.get("sample_end_event")
            if isinstance(device_timeline, dict)
            else None,
            device_timeline.get("state_update_end_event")
            if isinstance(device_timeline, dict)
            else None,
        )
        device_state_update_to_bookkeeping_end_ms = _xpu_async_output_elapsed_ms(
            device_timeline.get("state_update_end_event")
            if isinstance(device_timeline, dict)
            else None,
            device_timeline.get("bookkeeping_end_event")
            if isinstance(device_timeline, dict)
            else None,
        )
        device_bookkeeping_to_pre_async_wrap_ms = _xpu_async_output_elapsed_ms(
            device_timeline.get("bookkeeping_end_event")
            if isinstance(device_timeline, dict)
            else None,
            device_timeline.get("pre_async_wrap_event")
            if isinstance(device_timeline, dict)
            else None,
        )
        device_pre_async_wrap_to_default_before_copy_ms = _xpu_async_output_elapsed_ms(
            device_timeline.get("pre_async_wrap_event")
            if isinstance(device_timeline, dict)
            else None,
            self._xpu_async_output_default_before_copy_event,
        )
        device_copy_stream_entry_to_ready_ms = _xpu_async_output_elapsed_ms(
            self._xpu_async_output_copy_stream_entry_event,
            self.async_copy_ready_event,
        )
        device_default_before_copy_to_ready_ms = _xpu_async_output_elapsed_ms(
            self._xpu_async_output_default_before_copy_event,
            self.async_copy_ready_event,
        )
        device_sample_start_to_copy_ready_ms = _xpu_async_output_elapsed_ms(
            device_timeline.get("sample_start_event")
            if isinstance(device_timeline, dict)
            else None,
            self.async_copy_ready_event,
        )
        device_sample_end_to_copy_ready_ms = _xpu_async_output_elapsed_ms(
            device_timeline.get("sample_end_event")
            if isinstance(device_timeline, dict)
            else None,
            self.async_copy_ready_event,
        )
        device_pre_async_wrap_to_copy_ready_ms = _xpu_async_output_elapsed_ms(
            device_timeline.get("pre_async_wrap_event")
            if isinstance(device_timeline, dict)
            else None,
            self.async_copy_ready_event,
        )
        if isinstance(device_timeline, dict):
            pre_sampler_metadata = {
                key: value
                for key, value in device_timeline.items()
                if key.startswith("pre_sampler_") and not key.endswith("_event")
            }
            pre_sampler_device_elapsed_ms = {
                "execute_entry_to_forward_start": _xpu_async_output_elapsed_ms(
                    device_timeline.get("execute_entry_event"),
                    device_timeline.get("forward_start_event"),
                ),
                "forward_start_to_forward_end": _xpu_async_output_elapsed_ms(
                    device_timeline.get("forward_start_event"),
                    device_timeline.get("forward_end_event"),
                ),
                "forward_end_to_select_start": _xpu_async_output_elapsed_ms(
                    device_timeline.get("forward_end_event"),
                    device_timeline.get("select_sample_hidden_start_event"),
                ),
                "select_start_to_select_end": _xpu_async_output_elapsed_ms(
                    device_timeline.get("select_sample_hidden_start_event"),
                    device_timeline.get("select_sample_hidden_end_event"),
                ),
                "select_end_to_logits_start": _xpu_async_output_elapsed_ms(
                    device_timeline.get("select_sample_hidden_end_event"),
                    device_timeline.get("compute_logits_start_event"),
                ),
                "logits_start_to_logits_end": _xpu_async_output_elapsed_ms(
                    device_timeline.get("compute_logits_start_event"),
                    device_timeline.get("compute_logits_end_event"),
                ),
                "logits_end_to_execute_state_ready": _xpu_async_output_elapsed_ms(
                    device_timeline.get("compute_logits_end_event"),
                    device_timeline.get("execute_state_ready_event"),
                ),
                "execute_entry_to_logits_end": _xpu_async_output_elapsed_ms(
                    device_timeline.get("execute_entry_event"),
                    device_timeline.get("compute_logits_end_event"),
                ),
                "logits_end_to_sample_start": _xpu_async_output_elapsed_ms(
                    device_timeline.get("compute_logits_end_event"),
                    device_timeline.get("sample_start_event"),
                ),
                "logits_end_to_sampler_entry": _xpu_async_output_elapsed_ms(
                    device_timeline.get("compute_logits_end_event"),
                    device_timeline.get("sampler_entry_event"),
                ),
                "execute_state_ready_to_sample_start": (
                    _xpu_async_output_elapsed_ms(
                        device_timeline.get("execute_state_ready_event"),
                        device_timeline.get("sample_start_event"),
                    )
                ),
                "sample_start_to_sampler_entry": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sample_start_event"),
                    device_timeline.get("sampler_entry_event"),
                ),
                "forward_start_to_sampler_entry": _xpu_async_output_elapsed_ms(
                    device_timeline.get("forward_start_event"),
                    device_timeline.get("sampler_entry_event"),
                ),
            }
            sampler_metadata = {
                key: value
                for key, value in device_timeline.items()
                if key.startswith("sampler_") and not key.endswith("_event")
            }
            sampler_device_elapsed_ms = {
                "entry_to_raw_logprobs": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_entry_event"),
                    device_timeline.get("sampler_raw_logprobs_end_event"),
                ),
                "raw_logprobs_to_fp32_cast": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_raw_logprobs_end_event"),
                    device_timeline.get("sampler_fp32_cast_end_event"),
                ),
                "fp32_cast_to_processors": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_fp32_cast_end_event"),
                    device_timeline.get("sampler_processors_end_event"),
                ),
                "processors_to_greedy_start": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_processors_end_event"),
                    device_timeline.get("sampler_greedy_start_event"),
                ),
                "greedy_start_to_greedy_end": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_greedy_start_event"),
                    device_timeline.get("sampler_greedy_end_event"),
                ),
                "greedy_end_to_sample_call": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_greedy_end_event"),
                    device_timeline.get("sampler_sample_call_end_event"),
                ),
                "sample_call_to_long": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_sample_call_end_event"),
                    device_timeline.get("sampler_long_end_event"),
                ),
                "long_to_specific_logprobs": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_long_end_event"),
                    device_timeline.get("sampler_specific_logprobs_end_event"),
                ),
                "specific_logprobs_to_int32": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_specific_logprobs_end_event"),
                    device_timeline.get("sampler_int32_end_event"),
                ),
                "int32_to_output_ready": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_int32_end_event"),
                    device_timeline.get("sampler_output_ready_event"),
                ),
                "entry_to_output_ready": _xpu_async_output_elapsed_ms(
                    device_timeline.get("sampler_entry_event"),
                    device_timeline.get("sampler_output_ready_event"),
                ),
            }

        # Release the device tensors once the copy has completed.
        release_start_ns = time.perf_counter_ns()
        del self._logprobs_tensors
        del self._sampled_token_ids
        release_ms = _xpu_async_output_ms_since(release_start_ns)
        token_list_ms: float | None = None
        logprobs_ms: float | None = None
        parse_output_ms: float | None = None
        invalid_clear_ms: float | None = None
        list_mode = "none"
        if max_gen_len == 1:
            if (
                os.environ.get("VLLM_XPU_FAST_ASYNC_OUTPUT_LIST", "0") == "1"
                and self.sampled_token_ids_cpu.shape[0] == 1
                and self._logprobs_tensors_cpu is None
                and not self._invalid_req_indices
            ):
                list_mode = "fast_scalar"
                list_start_ns = time.perf_counter_ns()
                with timed_region("gpu_model_runner.async_output_fast_list"):
                    valid_sampled_token_ids = [[int(self.sampled_token_ids_cpu[0, 0])]]
                token_list_ms = _xpu_async_output_ms_since(list_start_ns)
            else:
                list_mode = "tolist"
                list_start_ns = time.perf_counter_ns()
                with timed_region("gpu_model_runner.async_output_tolist"):
                    valid_sampled_token_ids = self.sampled_token_ids_cpu.tolist()
                token_list_ms = _xpu_async_output_ms_since(list_start_ns)
            invalid_start_ns = time.perf_counter_ns()
            for i in self._invalid_req_indices:
                valid_sampled_token_ids[i].clear()
            invalid_clear_ms = _xpu_async_output_ms_since(invalid_start_ns)
            logprobs_lists = None
            if self._logprobs_tensors_cpu is not None:
                logprobs_start_ns = time.perf_counter_ns()
                logprobs_lists = self._logprobs_tensors_cpu.tolists()
                logprobs_ms = _xpu_async_output_ms_since(logprobs_start_ns)
        else:
            list_mode = "rejection_sampler_parse"
            parse_start_ns = time.perf_counter_ns()
            valid_sampled_token_ids, logprobs_lists = RejectionSampler.parse_output(
                self.sampled_token_ids_cpu,
                self.vocab_size,
                self._invalid_req_indices,
                logprobs_tensors=self._logprobs_tensors_cpu,
            )
            parse_output_ms = _xpu_async_output_ms_since(parse_start_ns)

        assign_start_ns = time.perf_counter_ns()
        output = self._model_runner_output
        output.sampled_token_ids = valid_sampled_token_ids
        output.logprobs = logprobs_lists
        output.xpu_suppressed_bonus_req_ids = _xpu_mask_to_req_ids(
            self._xpu_suppressed_bonus_mask,
            output.req_ids,
        )
        output.xpu_suppressed_replacement_req_ids = _xpu_mask_to_req_ids(
            self._xpu_suppressed_replacement_mask,
            output.req_ids,
        )
        assign_ms = _xpu_async_output_ms_since(assign_start_ns)
        total_ms = _xpu_async_output_ms_since(total_start_ns)
        if should_print:
            _xpu_async_output_print(
                {
                    "event": "get_output",
                    "event_id": event_id,
                    "rank": rank,
                    "object_id": getattr(self, "_xpu_async_output_object_id", None),
                    "copy_mode": self._xpu_async_output_copy_mode,
                    "copy_submit_ms": self._xpu_async_output_copy_submit_ms,
                    "created_to_get_output_ms": created_to_get_output_ms,
                    "copy_start_to_get_output_ms": copy_start_to_get_output_ms,
                    "copy_end_to_get_output_ms": copy_end_to_get_output_ms,
                    "copy_end_to_sync_done_ms": copy_end_to_sync_done_ms,
                    "sync_pre_sampler_split_enabled": (sync_pre_sampler_split_enabled),
                    "sync_stage_split_enabled": sync_stage_split_enabled,
                    "sync_sampler_split_enabled": sync_sampler_split_enabled,
                    "sync_split_enabled": sync_split_enabled,
                    "pre_sampler_stage_sync_ms": pre_sampler_stage_sync_ms,
                    "pre_sampler_device_elapsed_ms": pre_sampler_device_elapsed_ms,
                    "pre_sampler_metadata": pre_sampler_metadata,
                    "sampler_stage_sync_ms": sampler_stage_sync_ms,
                    "sampler_device_elapsed_ms": sampler_device_elapsed_ms,
                    "sampler_metadata": sampler_metadata,
                    "stage_sample_end_sync_ms": stage_sample_end_sync_ms,
                    "stage_state_update_sync_ms": stage_state_update_sync_ms,
                    "stage_bookkeeping_sync_ms": stage_bookkeeping_sync_ms,
                    "stage_pre_async_wrap_sync_ms": stage_pre_async_wrap_sync_ms,
                    "default_ready_sync_ms": default_ready_sync_ms,
                    "copy_after_default_sync_ms": copy_after_default_sync_ms,
                    "device_sample_ms": device_sample_ms,
                    "device_sample_end_to_state_update_end_ms": (
                        device_sample_end_to_state_update_end_ms
                    ),
                    "device_state_update_to_bookkeeping_end_ms": (
                        device_state_update_to_bookkeeping_end_ms
                    ),
                    "device_bookkeeping_to_pre_async_wrap_ms": (
                        device_bookkeeping_to_pre_async_wrap_ms
                    ),
                    "device_pre_async_wrap_to_default_before_copy_ms": (
                        device_pre_async_wrap_to_default_before_copy_ms
                    ),
                    "device_copy_stream_entry_to_ready_ms": (
                        device_copy_stream_entry_to_ready_ms
                    ),
                    "device_default_before_copy_to_ready_ms": (
                        device_default_before_copy_to_ready_ms
                    ),
                    "device_sample_start_to_copy_ready_ms": (
                        device_sample_start_to_copy_ready_ms
                    ),
                    "device_sample_end_to_copy_ready_ms": (
                        device_sample_end_to_copy_ready_ms
                    ),
                    "device_pre_async_wrap_to_copy_ready_ms": (
                        device_pre_async_wrap_to_copy_ready_ms
                    ),
                    "sync_ms": sync_ms,
                    "release_ms": release_ms,
                    "token_list_ms": token_list_ms,
                    "invalid_clear_ms": invalid_clear_ms,
                    "logprobs_ms": logprobs_ms,
                    "parse_output_ms": parse_output_ms,
                    "assign_ms": assign_ms,
                    "total_ms": total_ms,
                    "list_mode": list_mode,
                    "max_gen_len": int(max_gen_len),
                    "invalid_req_count": len(self._invalid_req_indices),
                    "has_logprobs": self._logprobs_tensors_cpu is not None,
                    "source_dtype": getattr(
                        self, "_xpu_async_output_source_dtype", None
                    ),
                    "source_shape": getattr(
                        self, "_xpu_async_output_source_shape", None
                    ),
                    "cpu_dtype": str(self.sampled_token_ids_cpu.dtype),
                    "cpu_shape": _xpu_async_output_shape(self.sampled_token_ids_cpu),
                    "cpu_is_pinned": _xpu_async_output_is_pinned(
                        self.sampled_token_ids_cpu
                    ),
                    "reuse_buffer_available": (
                        self._xpu_async_output_reuse_buffer_available
                    ),
                    "reuse_buffer_dtype": self._xpu_async_output_reuse_buffer_dtype,
                    "reuse_buffer_shape": self._xpu_async_output_reuse_buffer_shape,
                    "reuse_buffer_reject_reason": (
                        self._xpu_async_output_reuse_buffer_reject_reason
                    ),
                    "event_class": type(self.async_copy_ready_event).__name__,
                }
            )
        return output


def _copy_pooler_output_to_cpu(
    raw_pooler_output: PoolerOutput, finished_mask: list[bool]
) -> list[torch.Tensor | None]:
    num_reqs = len(finished_mask)

    if isinstance(raw_pooler_output, torch.Tensor):
        if raw_pooler_output.shape[0] != num_reqs:
            raise ValueError(
                "Pooler output batch size does not match finished mask size: "
                f"{raw_pooler_output.shape[0]} != {num_reqs}."
            )

        num_finished = sum(finished_mask)
        if num_finished == 0:
            return [None] * num_reqs
        if num_finished == num_reqs:
            return list(raw_pooler_output.to("cpu", non_blocking=True))

        # partial finished
        finished_indices = [i for i, include in enumerate(finished_mask) if include]
        index_tensor = torch.tensor(
            finished_indices, device=raw_pooler_output.device, dtype=torch.long
        )
        finished_outputs = raw_pooler_output.index_select(0, index_tensor).to(
            "cpu", non_blocking=True
        )
        partial_pooler_output: list[torch.Tensor | None] = [None] * num_reqs
        for i, out in zip(finished_indices, finished_outputs):
            partial_pooler_output[i] = out
        return partial_pooler_output

    assert isinstance(raw_pooler_output, list)
    if len(raw_pooler_output) != num_reqs:
        raise ValueError(
            "Pooler output batch size does not match finished mask size: "
            f"{len(raw_pooler_output)} != {num_reqs}."
        )

    pooler_output: list[torch.Tensor | None] = [None] * num_reqs
    for i, (out, include) in enumerate(zip(raw_pooler_output, finished_mask)):
        if include and out is not None:
            pooler_output[i] = out.to("cpu", non_blocking=True)
    return pooler_output


class AsyncGPUPoolingModelRunnerOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        raw_pooler_output: PoolerOutput,
        finished_mask: list[bool],
        async_output_copy_stream: torch.cuda.Stream,
    ):
        self._model_runner_output = model_runner_output
        device_type = (
            raw_pooler_output.device.type
            if isinstance(raw_pooler_output, torch.Tensor)
            else "cuda"
        )

        # Event on the copy stream so we can synchronize the non-blocking copy.
        self.async_copy_ready_event = _new_copy_event(device_type)

        # Keep a reference to the device tensors to avoid them being
        # deallocated until we finish copying it to the host.
        self._raw_pooler_output = raw_pooler_output

        # Initiate the copy on a separate stream, but do not synchronize it.
        default_stream = _current_copy_stream(device_type)
        with _copy_stream_context(async_output_copy_stream, device_type):
            async_output_copy_stream.wait_stream(default_stream)
            self._model_runner_output.pooler_output = _copy_pooler_output_to_cpu(
                raw_pooler_output=self._raw_pooler_output,
                finished_mask=finished_mask,
            )
            self.async_copy_ready_event.record()

    def get_output(self) -> ModelRunnerOutput:
        """Copy the device tensors to the host and return a ModelRunnerOutput.
        This function blocks until the copy is finished.
        """
        self.async_copy_ready_event.synchronize()

        # Release the device tensors once the copy has completed.
        del self._raw_pooler_output
        return self._model_runner_output


class ExecuteModelState(NamedTuple):
    """Ephemeral cached state transferred between execute_model() and
    sample_tokens(), after execute_model() returns None."""

    scheduler_output: "SchedulerOutput"
    logits: torch.Tensor
    spec_decode_metadata: SpecDecodeMetadata | None
    spec_decode_common_attn_metadata: CommonAttentionMetadata | None
    hidden_states: torch.Tensor
    sample_hidden_states: torch.Tensor
    input_ids: torch.Tensor
    positions: torch.Tensor
    logits_indices: torch.Tensor
    aux_hidden_states: list[torch.Tensor] | None
    ec_connector_output: ECConnectorOutput | None
    cudagraph_stats: CUDAGraphStat | None
    slot_mappings: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]] | None
    batch_desc: BatchDescriptor
    cudagraph_mode: CUDAGraphMode
    device_timeline: dict[str, object] | None


class GPUModelRunner(
    LoRAModelRunnerMixin, KVConnectorModelRunnerMixin, ECConnectorModelRunnerMixin
):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.offload_config = vllm_config.offload_config
        self.compilation_config = vllm_config.compilation_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.observability_config = vllm_config.observability_config

        model_config = self.model_config
        cache_config = self.cache_config
        scheduler_config = self.scheduler_config
        parallel_config = self.parallel_config
        self.device = device
        self.pin_memory = is_pin_memory_available()
        self.dtype = self.model_config.dtype

        self.kv_cache_dtype = kv_cache_dtype_str_to_dtype(
            cache_config.cache_dtype, self.model_config
        )

        self.is_pooling_model = model_config.runner_type == "pooling"
        self.enable_prompt_embeds = model_config.enable_prompt_embeds
        self.is_multimodal_raw_input_only_model = (
            model_config.is_multimodal_raw_input_only_model
        )
        # These will be overridden in load_model()
        self.is_multimodal_pruning_enabled = False
        self.requires_sequential_video_encoding = False
        # Set to True after init_routed_experts_capturer() completes.
        # Prevents routed experts code from running during profiling/dummy run.
        self.routed_experts_initialized = False
        self.max_model_len = model_config.max_model_len

        # Always set to false after the first forward pass
        self.calculate_kv_scales = self.cache_config.calculate_kv_scales
        self.dcp_world_size = self.parallel_config.decode_context_parallel_size
        self.dcp_rank = 0 if self.dcp_world_size <= 1 else get_dcp_group().rank_in_group
        self.xpu_model_input_trace_file = os.environ.get(
            "VLLM_XPU_MODEL_INPUT_TRACE_FILE"
        )
        self.xpu_model_input_trace_max_lines = int(
            os.environ.get("VLLM_XPU_MODEL_INPUT_TRACE_MAX_LINES", "0") or "0"
        )
        self.xpu_model_input_trace_lines = 0
        self.xpu_draft_fit_trace_file = os.environ.get("VLLM_XPU_DRAFT_FIT_TRACE_FILE")
        self.xpu_draft_fit_trace_max_lines = int(
            os.environ.get("VLLM_XPU_DRAFT_FIT_TRACE_MAX_LINES", "0") or "0"
        )
        self.xpu_draft_fit_trace_lines = 0
        self.xpu_model_input_trace_rank = os.environ.get(
            "VLLM_XPU_MODEL_INPUT_TRACE_RANK", ""
        ).strip()
        self.xpu_replay_microscope_file = os.environ.get(
            "VLLM_XPU_REPLAY_MICROSCOPE_FILE"
        )
        self.xpu_replay_microscope_max_lines = int(
            os.environ.get("VLLM_XPU_REPLAY_MICROSCOPE_MAX_LINES", "0") or "0"
        )
        self.xpu_replay_microscope_lines = 0
        self.xpu_replay_microscope_rank = os.environ.get(
            "VLLM_XPU_REPLAY_MICROSCOPE_RANK", ""
        ).strip()
        self.xpu_replay_microscope_req_regex = os.environ.get(
            "VLLM_XPU_REPLAY_MICROSCOPE_REQ_REGEX", ""
        ).strip()
        self.xpu_replay_microscope_tensor_limit = int(
            os.environ.get("VLLM_XPU_REPLAY_MICROSCOPE_TENSOR_LIMIT", "8") or "8"
        )
        self.xpu_replay_microscope_topk = int(
            os.environ.get("VLLM_XPU_REPLAY_MICROSCOPE_TOPK", "8") or "8"
        )
        self.xpu_replay_microscope_min_tokens_no_spec = int(
            os.environ.get("VLLM_XPU_REPLAY_MICROSCOPE_MIN_TOKENS_NO_SPEC", "0") or "0"
        )
        self.xpu_replay_microscope_max_tokens_no_spec = int(
            os.environ.get("VLLM_XPU_REPLAY_MICROSCOPE_MAX_TOKENS_NO_SPEC", "-1")
            or "-1"
        )
        self.xpu_cow_worker_trace_file = os.environ.get(
            "VLLM_XPU_COW_WORKER_TRACE_FILE"
        )
        self.xpu_cow_worker_trace_max_lines = int(
            os.environ.get("VLLM_XPU_COW_WORKER_TRACE_MAX_LINES", "0") or "0"
        )
        self.xpu_cow_worker_trace_lines = 0
        self.xpu_cow_worker_trace_rank = os.environ.get(
            "VLLM_XPU_COW_WORKER_TRACE_RANK", ""
        ).strip()
        self.xpu_spec_state_transition_trace_step_id = 0
        self._xpu_dummy_logit_indices_device: torch.Tensor | None = None
        self._xpu_dummy_logit_indices_cpu: torch.Tensor | None = None
        self._xpu_dummy_logit_indices_key: tuple[int, ...] | None = None
        self._xpu_dummy_logit_indices_cache: dict[tuple[int, ...], torch.Tensor] = {}
        self._xpu_dummy_metadata_cache: dict[
            tuple[tuple[int, ...], tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._xpu_dummy_static_graph_context = False
        try:
            self.tp_rank = get_tp_group().rank_in_group
        except Exception:
            self.tp_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
        self.xpu_eagle_data_dump_dir = os.environ.get("VLLM_XPU_EAGLE_DATA_DUMP_DIR")
        self.xpu_eagle_data_dump_rank = int(
            os.environ.get("VLLM_XPU_EAGLE_DATA_DUMP_RANK", "0") or "0"
        )
        self.xpu_eagle_data_dump_max_steps = int(
            os.environ.get("VLLM_XPU_EAGLE_DATA_DUMP_MAX_STEPS", "0") or "0"
        )
        self.xpu_eagle_data_dump_dtype = (
            os.environ.get("VLLM_XPU_EAGLE_DATA_DUMP_DTYPE", "bfloat16").strip().lower()
        )
        self.xpu_eagle_data_dump_single_token_only = (
            os.environ.get("VLLM_XPU_EAGLE_DATA_DUMP_SINGLE_TOKEN_ONLY", "1") != "0"
        )
        self.xpu_eagle_data_dump_full_context = (
            os.environ.get("VLLM_XPU_EAGLE_DATA_DUMP_FULL_CONTEXT", "0") == "1"
        )
        self.xpu_eagle_data_dump_step = 0
        self.xpu_eagle_data_dump_error_logged = False
        self.xpu_eagle_data_dump_debug_file = os.environ.get(
            "VLLM_XPU_EAGLE_DATA_DUMP_DEBUG_FILE"
        )
        self.xpu_eagle_data_dump_debug_max_lines = int(
            os.environ.get("VLLM_XPU_EAGLE_DATA_DUMP_DEBUG_MAX_LINES", "200") or "200"
        )
        aux_layer_env = os.environ.get("VLLM_XPU_EAGLE_DATA_DUMP_AUX_LAYERS", "")
        self.xpu_eagle_data_dump_aux_layers: tuple[int, ...] = ()
        if aux_layer_env.strip():
            self.xpu_eagle_data_dump_aux_layers = tuple(
                int(part.strip()) for part in aux_layer_env.split(",") if part.strip()
            )
        self.xpu_eagle_data_dump_debug_lines = 0
        self.max_num_tokens = scheduler_config.max_num_batched_tokens
        self.max_num_reqs = scheduler_config.max_num_seqs

        # Broadcast PP output for external_launcher (torchrun)
        # to make sure we are synced across pp ranks
        # TODO: Support overlapping micro-batches
        # https://github.com/vllm-project/vllm/issues/18019
        self.broadcast_pp_output = (
            self.parallel_config.distributed_executor_backend == "external_launcher"
            and len(get_pp_group().ranks) > 1
        )

        # Model-related.
        self.num_query_heads = model_config.get_num_attention_heads(parallel_config)
        self.inputs_embeds_size = model_config.get_inputs_embeds_size()
        # Only relevant for models using ALiBi (e.g, MPT)
        self.use_alibi = model_config.uses_alibi

        self.cascade_attn_enabled = not self.model_config.disable_cascade_attn
        self.is_mm_prefix_lm = self.model_config.is_mm_prefix_lm

        # Multi-modal data support
        self.mm_registry = MULTIMODAL_REGISTRY
        self.uses_mrope = model_config.uses_mrope
        self.uses_xdrope_dim = model_config.uses_xdrope_dim
        self.supports_mm_inputs = self.mm_registry.supports_multimodal_inputs(
            model_config
        )

        if self.model_config.is_encoder_decoder:
            # Maximum length of the encoder input, only for encoder-decoder
            # models.
            self.max_encoder_len = scheduler_config.max_num_encoder_input_tokens
        else:
            self.max_encoder_len = 0

        # Async scheduling
        self.use_async_scheduling = self.scheduler_config.async_scheduling

        # Sampler
        self.sampler = Sampler(logprobs_mode=self.model_config.logprobs_mode)

        self.eplb_state: EplbState | None = None
        # NOTE(yongji): flag to temporarily disable EPLB during scaling up/down
        self.eep_eplb_suppressed = False
        """
        State of the expert parallelism load balancer.

        Will be lazily initialized when the model is loaded.
        """

        # Lazy initializations
        # self.model: nn.Module  # Set after load_model
        # Initialize in initialize_kv_cache
        self.kv_caches: list[torch.Tensor] = []
        # Initialize in initialize_kv_cache_tensors
        self.cross_layers_kv_cache: torch.Tensor | None = None
        self.cross_layers_attn_backend: type[AttentionBackend] | None = None
        # indexes: [kv_cache_group_id][attn_group]
        self.attn_groups: list[list[AttentionGroup]] = []
        # self.kv_cache_config: KVCacheConfig

        # mm_hash ->  encoder_output
        self.encoder_cache: dict[str, torch.Tensor] = {}
        self.late_interaction_runner = LateInteractionRunner()

        # Encoder CUDA graph manager (initialized after model load if enabled)
        self.encoder_cudagraph_manager: EncoderCudaGraphManager | None = None

        self.use_aux_hidden_state_outputs = bool(self.xpu_eagle_data_dump_aux_layers)
        # Set up speculative decoding.
        # NOTE(Jiayi): currently we put the entire draft model on
        # the last PP rank. This is not ideal if there are many
        # layers in the draft model.
        if self.speculative_config and get_pp_group().is_last_rank:
            self.drafter: (
                NgramProposer  # noqa: F823
                | NgramProposerGPU
                | SuffixDecodingProposer
                | EagleProposer
                | DFlashProposer
                | DraftModelProposer
                | MedusaProposer
                | ExtractHiddenStatesProposer
            )
            if self.speculative_config.method == "ngram":
                from vllm.v1.spec_decode.ngram_proposer import NgramProposer

                self.drafter = NgramProposer(self.vllm_config)
            elif self.speculative_config.uses_draft_model():
                self.drafter = DraftModelProposer(
                    vllm_config=self.vllm_config,
                    device=self.device,
                    runner=self,
                )
            elif self.speculative_config.use_ngram_gpu():
                self.drafter = NgramProposerGPU(self.vllm_config, self.device, self)
                self.num_tokens_no_spec_gpu = torch.zeros(
                    self.max_num_reqs, dtype=torch.int32, device=device
                )
                self.token_ids_gpu_tensor = torch.zeros(
                    self.max_num_reqs,
                    self.max_model_len,
                    dtype=torch.int32,
                    device=device,
                )
                self._ngram_pinned_idx_buf = torch.zeros(
                    self.max_num_reqs, dtype=torch.long, pin_memory=True
                )
                self._ngram_pinned_val_buf = torch.zeros(
                    self.max_num_reqs, dtype=torch.int32, pin_memory=True
                )
            elif self.speculative_config.use_dflash():
                self.drafter = DFlashProposer(self.vllm_config, self.device, self)
                self.use_aux_hidden_state_outputs = True
            elif self.speculative_config.method == "suffix":
                self.drafter = SuffixDecodingProposer(self.vllm_config)
            elif self.speculative_config.use_eagle():
                self.drafter = EagleProposer(self.vllm_config, self.device, self)
                if self.speculative_config.method == "eagle3":
                    self.use_aux_hidden_state_outputs = (
                        self.drafter.eagle3_use_aux_hidden_state
                    )
            elif self.speculative_config.method == "medusa":
                self.drafter = MedusaProposer(
                    vllm_config=self.vllm_config, device=self.device
                )
            elif self.speculative_config.method == "extract_hidden_states":
                self.drafter = ExtractHiddenStatesProposer(
                    vllm_config=self.vllm_config, device=self.device
                )
                self.use_aux_hidden_state_outputs = True
            else:
                raise ValueError(
                    "Unknown speculative decoding method: "
                    f"{self.speculative_config.method}"
                )
            self.rejection_sampler = RejectionSampler(
                self.sampler, self.speculative_config, self.device
            )

        self.num_spec_tokens = 0
        self.valid_sampled_token_count_gpu: torch.Tensor | None = None
        if self.speculative_config:
            self.num_spec_tokens = self.speculative_config.num_speculative_tokens
            draft_config = self.speculative_config.draft_model_config
            if draft_config is not None and draft_config.max_model_len is not None:
                self.effective_drafter_max_model_len = draft_config.max_model_len
            else:
                self.effective_drafter_max_model_len = self.max_model_len
        self.use_async_spec_decode = (
            self.use_async_scheduling and self.num_spec_tokens > 0
        )

        # Request states.
        self.requests: dict[str, CachedRequestState] = {}
        # NOTE(rob): num_prompt_logprobs only includes reqs
        # that are currently in the prefill phase.
        self.num_prompt_logprobs: dict[str, int] = {}

        # Input Batch
        # NOTE(Chen): Ideally, we should initialize the input batch inside
        # `initialize_kv_cache` based on the kv cache config. However, as in
        # https://github.com/vllm-project/vllm/pull/18298, due to some unknown
        # reasons, we have to initialize the input batch before `load_model`,
        # quantization + weight offloading will fail otherwise. As a temporary
        # solution, we initialize the input batch here, and re-initialize it
        # in `initialize_kv_cache` if the block_sizes here is different from
        # the block_sizes in the kv cache config.
        logits_processors = model_config.logits_processors
        custom_logitsprocs: Sequence[str | type[LogitsProcessor]] = (
            tuple(logits_processors) if logits_processors is not None else ()
        )
        placeholder_block_size = (
            self.cache_config.block_size or CacheConfig.DEFAULT_BLOCK_SIZE
        )
        self._init_block_sizes = [placeholder_block_size]
        self._init_kernel_block_sizes = [placeholder_block_size]
        self.input_batch = InputBatch(
            max_num_reqs=self.max_num_reqs,
            # We need to use the encoder length for encoder-decoder
            # because of KV cache for cross-attention.
            max_model_len=max(self.max_model_len, self.max_encoder_len),
            max_num_batched_tokens=self.max_num_tokens,
            device=self.device,
            pin_memory=self.pin_memory,
            vocab_size=self.model_config.get_vocab_size(),
            block_sizes=[placeholder_block_size],
            kernel_block_sizes=[placeholder_block_size],
            num_spec_tokens=self.num_spec_tokens,
            logitsprocs=build_logitsprocs(
                self.vllm_config,
                self.device,
                self.pin_memory,
                self.is_pooling_model,
                custom_logitsprocs,
            ),
            # We currently don't know whether a particular custom logits processor
            # uses output token ids so we set this conservatively.
            # ThinkingTokenBudgetLogitsProcessor also needs output token ids to
            # correctly track think start/end token sequences in async scheduling.
            logitsprocs_need_output_token_ids=bool(custom_logitsprocs)
            or self.vllm_config.reasoning_config is not None,
            is_pooling_model=self.is_pooling_model,
            cp_kv_cache_interleave_size=self.parallel_config.cp_kv_cache_interleave_size,
            reasoning_config=self.vllm_config.reasoning_config,
        )

        # Separate cuda stream for overlapping transfer of sampled token ids from
        # GPU to CPU when async scheduling is enabled.
        self.async_output_copy_stream: torch.cuda.Stream | None = None
        # cuda event to synchronize use of reused CPU tensors between steps
        # when async scheduling is enabled.
        self.prepare_inputs_event: torch.Event | None = None
        if self.use_async_scheduling:
            device_type = self.device.type
            self.async_output_copy_stream = _new_copy_stream(device_type)
            self.prepare_inputs_event = _new_copy_event(device_type)

        # self.cudagraph_batch_sizes sorts in ascending order.
        if (
            self.compilation_config.cudagraph_capture_sizes
            and self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        ):
            self.cudagraph_batch_sizes = sorted(
                self.compilation_config.cudagraph_capture_sizes
            )
        else:
            self.cudagraph_batch_sizes = []

        # Cache the device properties.
        self._init_device_properties()

        # Encoder timing registry for observability
        self.encoder_timing_registry: dict[str, EncoderTimingStats] = {}
        self._encoder_timing_lock = threading.Lock()

        # Persistent buffers for CUDA graphs.
        self.input_ids = self._make_buffer(self.max_num_tokens, dtype=torch.int32)
        self.positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=self.device
        )
        self.query_start_loc = self._make_buffer(
            self.max_num_reqs + 1, dtype=torch.int32
        )
        self.seq_lens = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self.optimistic_seq_lens_cpu = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, pin_memory=self.pin_memory
        )
        self.num_computed_tokens = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self.prev_num_draft_tokens = self._make_buffer(
            self.max_num_reqs, dtype=torch.int32
        )
        self.req_indices = self._make_buffer(self.max_num_tokens, dtype=torch.int64)
        # Maps current batch position -> previous batch position (-1 for new reqs)
        self.prev_positions = self._make_buffer(self.max_num_reqs, dtype=torch.int64)
        self.num_scheduled_tokens = self._make_buffer(
            self.max_num_reqs, dtype=torch.int32
        )

        self.encoder_seq_lens = self._make_buffer(self.max_num_reqs, dtype=torch.int32)
        if self.dcp_world_size > 1:
            self.dcp_local_seq_lens = self._make_buffer(
                self.max_num_reqs, dtype=torch.int32
            )
        # Because inputs_embeds may be bfloat16 and we don't need a numpy
        # version of this tensor, avoid a RuntimeError by not creating a
        # numpy buffer.
        self.inputs_embeds = self._make_buffer(
            self.max_num_tokens, self.inputs_embeds_size, dtype=self.dtype, numpy=False
        )
        self.is_token_ids = self._make_buffer(self.max_num_tokens, dtype=torch.bool)
        self.discard_request_mask = self._make_buffer(
            self.max_num_reqs, dtype=torch.bool
        )
        self.num_decode_draft_tokens = self._make_buffer(
            self.max_num_reqs, dtype=torch.int32
        )
        self.num_accepted_tokens = self._make_buffer(
            self.max_num_reqs, dtype=torch.int32
        )

        # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
        if self.uses_mrope:
            # NOTE: `mrope_positions` is implemented with one additional dummy
            # position on purpose to make it non-contiguous so that it can work
            # with torch compile.
            # See detailed explanation in https://github.com/vllm-project/vllm/pull/12128#discussion_r1926431923

            # NOTE: When M-RoPE is enabled, position ids are 3D regardless of
            # the modality of inputs. For text-only inputs, each dimension has
            # identical position IDs, making M-RoPE functionally equivalent to
            # 1D-RoPE.
            # See page 5 of https://arxiv.org/abs/2409.12191
            self.mrope_positions = self._make_buffer(
                (3, self.max_num_tokens + 1), dtype=torch.int64
            )

        # Only relevant for models using XD-RoPE (e.g, HunYuan-VL)
        if self.uses_xdrope_dim > 0:
            # Similar to mrope but use assigned dimension number for RoPE, 4 as default.
            self.xdrope_positions = self._make_buffer(
                (self.uses_xdrope_dim, self.max_num_tokens + 1), dtype=torch.int64
            )

        # None in the first PP rank. The rest are set after load_model.
        self.intermediate_tensors: IntermediateTensors | None = None

        # OPTIMIZATION: Cache the arange tensors rather than creating them
        # every step. Keep in int64 to avoid overflow with long context.
        # - arange_np: immutable [0, 1, 2, ...] used as source for batched computation
        # - query_pos: CpuGpuBuffer for the computed batched arange result
        arange_size = max(self.max_num_reqs + 1, self.max_num_tokens)
        self.arange_np = np.arange(arange_size, dtype=np.int64)
        self.query_pos = self._make_buffer(arange_size, dtype=torch.int64)
        self._arange_scratch = np.empty(arange_size, dtype=np.int64)

        # Layer pairings for cross-layer KV sharing.
        # If an Attention layer `layer_name` is in the keys of this dict, it
        # means this layer will perform attention using the keys and values
        # from the KV cache of `shared_kv_cache_layers[layer_name]`.
        self.shared_kv_cache_layers: dict[str, str] = {}
        self.kv_sharing_fast_prefill_eligible_layers: set[str] = set()

        self.kv_sharing_fast_prefill_logits_indices = None
        if self.cache_config.kv_sharing_fast_prefill:
            self.kv_sharing_fast_prefill_logits_indices = torch.zeros(
                self.max_num_tokens, dtype=torch.int32, device=self.device
            )

        self.uniform_decode_query_len = 1 + self.num_spec_tokens

        # Cudagraph dispatcher for runtime cudagraph dispatching.
        self.cudagraph_dispatcher = CudagraphDispatcher(self.vllm_config)
        self.xpu_decode_cudagraph_replay_count = 0
        self.xpu_cudagraph_last_prefill_clear_req_key = ""
        self.xpu_decode_cudagraph_eager_request_count = 0
        self.xpu_decode_cudagraph_eager_seen_req_ids: set[str] = set()
        self.xpu_decode_cudagraph_eager_req_ids: set[str] = set()
        self.xpu_spec_decode_eager_replacement_recovery_req_ids: set[str] = set()
        self.xpu_spec_decode_eager_replacement_recovery_remaining: dict[str, int] = {}
        self.xpu_spec_decode_state_snapshots: dict[
            str, list[tuple[torch.Tensor, int, torch.Tensor]]
        ] = {}
        # Reusing fixed snapshot storage is essential for selective verifier
        # replay.  Allocating one clone for every recurrent cache tensor on
        # every packed step overwhelms the M=1 recovery it is meant to make
        # cheap.  The batch slot is part of the key so concurrent requests do
        # not overwrite one another's pre-verifier state.
        self.xpu_spec_decode_state_snapshot_buffers: dict[
            tuple[int, int], torch.Tensor
        ] = {}

        self.mm_budget = (
            MultiModalBudget(self.vllm_config, self.mm_registry)
            if self.supports_mm_inputs
            else None
        )

        self.reorder_batch_threshold: int | None = None

        # Attention layers that are only in the KVCacheConfig of the runner
        # (e.g., KV sharing, encoder-only attention), but not in the
        # KVCacheConfig of the scheduler.
        self.runner_only_attn_layers: set[str] = set()

        # Cached outputs.
        self._draft_token_ids: list[list[int]] | torch.Tensor | None = None
        # N-gram GPU path: async D2H buffer/event for per-request valid draft counts.
        self._num_valid_draft_tokens: torch.Tensor | None = None
        self._num_valid_draft_tokens_cpu: torch.Tensor | None = None
        self._num_valid_draft_tokens_event: torch.cuda.Event | None = None
        self._num_valid_draft_tokens_copy_stream: torch.cuda.Stream | None = None
        if (
            self.speculative_config is not None
            and self.speculative_config.use_ngram_gpu()
        ):
            self._num_valid_draft_tokens_cpu = torch.empty(
                self.max_num_reqs, dtype=torch.int32, pin_memory=self.pin_memory
            )
            self._num_valid_draft_tokens_event = torch.cuda.Event()
            self._num_valid_draft_tokens_copy_stream = torch.cuda.Stream()

        self._draft_token_req_ids: list[str] | None = None
        self.transfer_event = torch.Event()
        self.sampled_token_ids_pinned_cpu = torch.empty(
            (self.max_num_reqs, 1),
            dtype=torch.int64,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        self.async_sampled_token_ids_pinned_cpu_buffers: list[torch.Tensor] = []
        self.async_sampled_token_ids_pinned_cpu_buffer_index = 0
        if os.environ.get("VLLM_XPU_REUSE_ASYNC_OUTPUT_COPY_BUFFER", "0") == "1":
            num_async_output_buffers = max(
                3,
                int(os.environ.get("VLLM_XPU_ASYNC_OUTPUT_COPY_BUFFER_SLOTS", "3")),
            )
            self.async_sampled_token_ids_pinned_cpu_buffers = [
                torch.empty(
                    (self.max_num_reqs, 1),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=self.pin_memory,
                )
                for _ in range(num_async_output_buffers)
            ]

        # Pre-allocated tensor for copying valid sampled token counts to CPU,
        # with dedicated stream for overlapping and event for coordination.
        self.valid_sampled_token_count_event: torch.Event | None = None
        self.valid_sampled_token_count_copy_stream: torch.cuda.Stream | None = None
        # We also copy the drafted tokens to the CPU asynchronously,
        # in case we need them for structured outputs.
        self.draft_token_ids_event: torch.Event | None = None
        self.draft_token_ids_copy_stream: torch.cuda.Stream | None = None
        self.valid_sampled_token_count_cpu: torch.Tensor | None = None
        self.draft_token_ids_cpu: torch.Tensor | None = None
        self.num_accepted_tokens_event: torch.Event | None = None
        if self.num_spec_tokens:
            self.draft_token_ids_event = torch.Event()
            self.num_accepted_tokens_event = torch.Event()
            self.draft_token_ids_copy_stream = torch.cuda.Stream()
            self.draft_token_ids_cpu = torch.empty(
                (self.max_num_reqs, self.num_spec_tokens),
                dtype=torch.int64,
                device="cpu",
                pin_memory=self.pin_memory,
            )
            if self.use_async_scheduling:
                self.valid_sampled_token_count_event = torch.Event()
                self.valid_sampled_token_count_copy_stream = torch.cuda.Stream()
                self.valid_sampled_token_count_cpu = torch.empty(
                    self.max_num_reqs,
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=self.pin_memory,
                )

        # Model weight offloader
        # Make sure this is called before any get_offloader call
        set_offloader(create_offloader(self.offload_config))

        # Ephemeral state transferred between execute_model() and sample_tokens().
        self.execute_model_state: ExecuteModelState | None = None
        self.kv_connector_output: KVConnectorOutput | None = None
        self.mamba_state_idx: dict[str, int] = {}
        self._mamba_copy_bufs: mamba_utils.MambaCopyBuffers | None = None
        self.layerwise_nvtx_hooks_registered = False

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len
        if self.speculative_config:
            draft_config = self.speculative_config.draft_model_config
            if draft_config is None or draft_config.max_model_len is None:
                self.effective_drafter_max_model_len = self.max_model_len

    def reset_mm_cache(self) -> None:
        """
        Clear the multi-modal cache that was used during profiling,
        but no longer needed during inference.
        """
        if self.mm_budget:
            self.mm_budget.reset_cache()
        self.late_interaction_runner.clear()

    def reset_encoder_cache(self) -> None:
        """Clear the GPU-side encoder cache storing vision embeddings.

        This should be called when model weights are updated to ensure
        stale embeddings computed with old weights are not reused.
        """
        self.encoder_cache.clear()
        self.late_interaction_runner.clear()

    def post_kv_cache_wake_up(self) -> None:
        self.init_fp8_kv_scales()

    @torch.inference_mode()
    def init_fp8_kv_scales(self) -> None:
        """
        Re-initialize the KV cache and FP8 scales after waking from sleep.
        1. Zero out the KV cache tensors to remove garbage data from re-allocation.
        2. Reset Attention layer scaling factors (_k_scale, _v_scale) to 1.0.
          If these are left at 0.0 (default after wake_up), all KV cache values
          become effectively zero, causing gibberish output.
        """
        if not is_quantized_kv_cache(self.cache_config.cache_dtype):
            return

        kv_caches = getattr(self, "kv_caches", [])
        for cache_tensor in kv_caches:
            if cache_tensor is not None:
                cache_tensor.zero_()

        k_attr_names = ("_k_scale", "k_scale")
        v_attr_names = ("_v_scale", "v_scale")

        attn_layers = self.compilation_config.static_forward_context
        for name, module in attn_layers.items():
            if isinstance(module, (Attention, MLAAttention)):
                # TODO: Generally, scale is 1.0 if user uses on-the-fly fp8
                # kvcache quant. However, to get better accuracy, compression
                # frameworks like llm-compressors allow users to tune the
                # scale. We may need to restore the specific calibrated scales
                # here in the future.
                k_scale_val, v_scale_val = 1.0, 1.0

                # Processing K Scale
                for attr in k_attr_names:
                    if hasattr(module, attr):
                        param = getattr(module, attr)
                        if isinstance(param, torch.Tensor):
                            param.fill_(k_scale_val)

                # Processing V Scale
                for attr in v_attr_names:
                    if hasattr(module, attr):
                        param = getattr(module, attr)
                        if isinstance(param, torch.Tensor):
                            param.fill_(v_scale_val)

    def _get_positions(self, num_tokens: Any):
        if isinstance(num_tokens, int):
            if self.uses_mrope:
                return self.mrope_positions.gpu[:, :num_tokens]
            if self.uses_xdrope_dim > 0:
                return self.xdrope_positions.gpu[:, :num_tokens]
            return self.positions[:num_tokens]
        else:
            if self.uses_mrope:
                return self.mrope_positions.gpu[:, num_tokens]
            if self.uses_xdrope_dim > 0:
                return self.xdrope_positions.gpu[:, num_tokens]
            return self.positions[num_tokens]

    def _make_buffer(
        self, *size: int | torch.SymInt, dtype: torch.dtype, numpy: bool = True
    ) -> CpuGpuBuffer:
        return CpuGpuBuffer(
            *size,
            dtype=dtype,
            device=self.device,
            pin_memory=self.pin_memory,
            with_numpy=numpy,
        )

    def _get_mamba_copy_bufs(self) -> mamba_utils.MambaCopyBuffers:
        if self._mamba_copy_bufs is None:
            self._mamba_copy_bufs = mamba_utils.MambaCopyBuffers.create(
                self.max_num_reqs,
                self.kv_cache_config,
                self.model.get_mamba_state_copy_func(),
                self._make_buffer,
            )
        return self._mamba_copy_bufs

    def _initialize_gdn_replayssm_spec_state(self) -> None:
        if os.environ.get("VLLM_XPU_GDN_REPLAYSSM_SPEC", "").strip().lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return
        if self.num_spec_tokens <= 0:
            return
        max_spec_len = int(self.num_spec_tokens) + 1
        num_initialized = 0
        for layer in self.compilation_config.static_forward_context.values():
            ensure = getattr(layer, "_ensure_gdn_replayssm_spec_state", None)
            if ensure is None:
                continue
            kv_caches = getattr(layer, "kv_cache", None)
            if not kv_caches or len(kv_caches) < 2:
                continue
            conv_state = kv_caches[0]
            if not mamba_utils.is_conv_state_dim_first():
                conv_state = conv_state.transpose(-1, -2)
            ensure(conv_state, kv_caches[1], max_spec_len)
            num_initialized += 1
        if num_initialized > 0:
            logger.info_once(
                "Preallocated ReplaySSM spec rings for %d GDN layers (max_spec_len=%d)",
                num_initialized,
                max_spec_len,
            )

    def _clear_gdn_replayssm_spec_dummy_state(self, reason: str) -> None:
        if os.environ.get("VLLM_XPU_GDN_REPLAYSSM_SPEC", "").strip().lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return
        if self.num_spec_tokens <= 0:
            return
        num_cleared = 0
        for layer in self.compilation_config.static_forward_context.values():
            clear = getattr(layer, "_clear_gdn_replayssm_spec_state", None)
            if clear is None:
                continue
            clear()
            num_cleared += 1
        if num_cleared > 0:
            logger.info_once(
                "Cleared ReplaySSM spec dummy state for %d GDN layers (%s)",
                num_cleared,
                reason,
            )

    def _init_model_kwargs(self):
        model_kwargs = dict[str, Any]()

        if not self.is_pooling_model:
            return model_kwargs

        num_reqs = self.input_batch.num_reqs
        pooling_params = self.input_batch.get_pooling_params()

        token_type_id_requests = dict[int, Any]()
        for i, param in enumerate(pooling_params):
            if (
                param.extra_kwargs is not None
                and (token_types := param.extra_kwargs.get("compressed_token_type_ids"))
                is not None
            ):
                token_type_id_requests[i] = token_types

        if len(token_type_id_requests) == 0:
            return model_kwargs

        seq_lens = self.seq_lens[:num_reqs]
        token_type_ids = []

        for i in range(num_reqs):
            pos = token_type_id_requests.get(i, seq_lens[i])
            ids = (torch.arange(seq_lens[i]) >= pos).int()
            token_type_ids.append(ids)

        model_kwargs["token_type_ids"] = torch.concat(token_type_ids).to(
            device=self.device
        )
        return model_kwargs

    def _may_reorder_batch(self, scheduler_output: "SchedulerOutput") -> None:
        """
        Update the order of requests in the batch based on the attention
        backend's needs. For example, some attention backends (namely MLA) may
        want to separate requests based on if the attention computation will be
        compute-bound or memory-bound.

        Args:
            scheduler_output: The scheduler output.
        """
        # Attention free models have zero kv_cache_groups, however models
        # like Mamba are also attention free but use the kv_cache for
        # keeping its internal state. This is why we check the number
        # of kv_cache groups instead of solely checking
        # for self.model_config.is_attention_free.
        if len(self.kv_cache_config.kv_cache_groups) == 0:
            return

        if self.reorder_batch_threshold is not None:
            reorder_batch_to_split_decodes_and_prefills(
                self.input_batch,
                scheduler_output,
                decode_threshold=self.reorder_batch_threshold,
            )

    def _init_kv_zero_meta(self) -> None:
        """One-time precomputation for _zero_block_ids.

        Delegates to KVBlockZeroer.init_meta with the runner's state.
        Called from gpu_worker.py outside the CuMem pool context.
        """
        self._kv_block_zeroer = KVBlockZeroer(self.device, self.pin_memory)
        self._kv_block_zeroer.init_meta(
            attn_groups_iter=self._kv_cache_spec_attn_group_iterator(),
            kernel_block_sizes=self._kernel_block_sizes,
            cache_dtype=self.cache_config.cache_dtype,
            runner_only_attn_layers=self.runner_only_attn_layers,
            static_forward_context=(self.compilation_config.static_forward_context),
        )

    def _zero_block_ids(self, block_ids: list[int]) -> None:
        """Zero the KV cache memory for the given block IDs."""
        if hasattr(self, "_kv_block_zeroer"):
            self._kv_block_zeroer.zero_block_ids(block_ids)

    # Note: used for model runner override.
    def _init_device_properties(self) -> None:
        """Initialize attributes from torch.cuda.get_device_properties"""

        self.num_sms = num_compute_units(self.device.index)

    # Note: used for model runner override.
    def _sync_device(self) -> None:
        torch.accelerator.synchronize()

    def _get_or_create_async_output_copy_stream(self) -> torch.cuda.Stream:
        stream = self.async_output_copy_stream
        if stream is None:
            stream = _new_copy_stream(self.device.type)
            self.async_output_copy_stream = stream
        return stream

    def _update_states(self, scheduler_output: "SchedulerOutput") -> Callable | None:
        """Update the cached states and the persistent batch with the scheduler
        output.

        The updated states are used by the `_prepare_inputs` function to create
        the input GPU tensors for the model.

        The SamplingMetadata is updated and copied to the GPU if there is a
        new/resumed/paused/finished request in the batch.
        """
        # Remove finished requests from the cached states.
        for req_id in scheduler_output.finished_req_ids:
            self.requests.pop(req_id, None)
            self.num_prompt_logprobs.pop(req_id, None)
        self.late_interaction_runner.on_requests_finished(
            scheduler_output.finished_req_ids
        )
        # Remove the finished requests from the persistent batch.
        # NOTE(woosuk): There could be an edge case where finished_req_ids and
        # scheduled_req_ids overlap. This happens when a request is aborted and
        # then resubmitted with the same ID. In this case, we treat them as two
        # distinct requests - clearing the cached states for the first request
        # and handling the second as a new request.
        for req_id in scheduler_output.finished_req_ids:
            self.input_batch.remove_request(req_id)

        # Zero GPU memory for freshly allocated cache blocks to prevent
        # stale NaN/data from corrupting attention or SSM computation.
        if scheduler_output.new_block_ids_to_zero:
            self._zero_block_ids(scheduler_output.new_block_ids_to_zero)
            if (
                self.device.type == "xpu"
                and os.environ.get("VLLM_XPU_SYNC_AFTER_BLOCK_ZERO", "0") == "1"
            ):
                torch.xpu.synchronize()

        # Free the cached encoder outputs.
        for mm_hash in scheduler_output.free_encoder_mm_hashes:
            self.encoder_cache.pop(mm_hash, None)

        # Remove the unscheduled requests from the persistent batch.
        # NOTE(woosuk): The unscheduled requests are either preempted requests
        # or running requests that are not scheduled in this step. We remove
        # them from the persistent batch but keep their cached states since
        # they will be scheduled again sometime in the future.
        scheduled_req_ids = scheduler_output.num_scheduled_tokens.keys()
        cached_req_ids = self.input_batch.req_id_to_index.keys()
        resumed_req_ids = scheduler_output.scheduled_cached_reqs.resumed_req_ids
        # NOTE(zhuohan): cached_req_ids and resumed_req_ids are usually disjoint,
        # so `(scheduled_req_ids - resumed_req_ids) == scheduled_req_ids` holds
        # apart from the forced-preemption case in reset_prefix_cache. And in
        # that case we include the resumed_req_ids in the unscheduled set so
        # that they get cleared from the persistent batch before being re-scheduled
        # in the normal resumed request path.
        unscheduled_req_ids = cached_req_ids - (scheduled_req_ids - resumed_req_ids)
        # NOTE(woosuk): The persistent batch optimization assumes that
        # consecutive batches contain mostly the same requests. If batches
        # have low request overlap (e.g., alternating between two distinct
        # sets of requests), this optimization becomes very inefficient.
        for req_id in unscheduled_req_ids:
            self.input_batch.remove_request(req_id)

        is_ngram_gpu = (
            self.speculative_config is not None
            and self.speculative_config.use_ngram_gpu()
        )
        has_ngram_gpu_buffers = is_ngram_gpu and hasattr(self, "token_ids_gpu_tensor")
        if has_ngram_gpu_buffers:
            ngram_gpu_new_reqs: list[CachedRequestState] = []

        reqs_to_add: list[CachedRequestState] = []
        deferred_spec_decode_corrections = []

        # Add new requests to the cached states.
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id
            if req_id in self.requests:
                # For streaming case only.
                req_state = self._update_streaming_request(req_id, new_req_data)
                reqs_to_add.append(req_state)
                continue

            sampling_params = new_req_data.sampling_params
            pooling_params = new_req_data.pooling_params

            if (
                sampling_params
                and sampling_params.sampling_type == SamplingType.RANDOM_SEED
            ):
                generator = torch.Generator(device=self.device)
                generator.manual_seed(sampling_params.seed)
            else:
                generator = None

            if self.is_pooling_model:
                assert pooling_params is not None
                task = pooling_params.task
                assert task is not None, "You did not set `task` in the API"

                model = cast(VllmModelForPooling, self.get_model())
                to_update = model.pooler.get_pooling_updates(task)
                to_update.apply(pooling_params)

            req_state = CachedRequestState(
                req_id=req_id,
                prompt_token_ids=new_req_data.prompt_token_ids,
                prompt_embeds=new_req_data.prompt_embeds,
                prompt_is_token_ids=new_req_data.prompt_is_token_ids,
                mm_features=new_req_data.mm_features,
                sampling_params=sampling_params,
                pooling_params=pooling_params,
                generator=generator,
                block_ids=new_req_data.block_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                output_token_ids=[],
                lora_request=new_req_data.lora_request,
            )
            self.requests[req_id] = req_state
            self.late_interaction_runner.register_request(req_id, pooling_params)

            if sampling_params and sampling_params.prompt_logprobs is not None:
                self.num_prompt_logprobs[req_id] = (
                    self.input_batch.vocab_size
                    if sampling_params.prompt_logprobs == -1
                    else sampling_params.prompt_logprobs
                )

            # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
            if self.uses_mrope:
                self._init_mrope_positions(req_state)

            # Only relevant for models using XD-RoPE (e.g, HunYuan-VL)
            if self.uses_xdrope_dim > 0:
                self._init_xdrope_positions(req_state)

            reqs_to_add.append(req_state)
            # Track new requests for ngram_gpu full tensor copy
            if has_ngram_gpu_buffers:
                ngram_gpu_new_reqs.append(req_state)

        # Update the states of the running/resumed requests.
        is_last_rank = get_pp_group().is_last_rank
        req_data = scheduler_output.scheduled_cached_reqs
        scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        trace_cow_worker = self._xpu_cow_worker_trace_enabled()

        # Save scheduler-allocated spec lengths before trimming so
        # prev_num_draft_len keeps the optimistic count for rejection correction.
        original_num_spec_per_req: dict[str, int] = {}
        if (
            self.speculative_config is not None
            and self.speculative_config.use_ngram_gpu()
        ):
            trace_ngram_pp = os.environ.get("VLLM_XPU_TRACE_NGRAM_PP")
            original_total = scheduler_output.total_num_scheduled_tokens
            original_num_scheduled = scheduler_output.num_scheduled_tokens.copy()
            for req_id, toks in scheduled_spec_tokens.items():
                original_num_spec_per_req[req_id] = len(toks)
            update_scheduler_for_invalid_drafts(
                self._num_valid_draft_tokens_event,
                self._num_valid_draft_tokens_cpu,
                scheduler_output,
                self.input_batch.req_id_to_index,
            )
            if trace_ngram_pp:
                valid_counts: dict[str, int] = {}
                if self._num_valid_draft_tokens_cpu is not None:
                    for req_id in req_data.req_ids:
                        req_index = self.input_batch.req_id_to_index.get(req_id)
                        if req_index is not None:
                            valid_counts[req_id] = int(
                                self._num_valid_draft_tokens_cpu[req_index].item()
                            )
                logger.warning(
                    "XPU ngram trim pp_rank=%s first=%s last=%s "
                    "total=%s->%s scheduled=%s->%s spec_lens=%s->%s "
                    "valid_counts=%s cached_req_ids=%s",
                    get_pp_group().rank_in_group,
                    get_pp_group().is_first_rank,
                    get_pp_group().is_last_rank,
                    original_total,
                    scheduler_output.total_num_scheduled_tokens,
                    original_num_scheduled,
                    scheduler_output.num_scheduled_tokens,
                    original_num_spec_per_req,
                    {
                        req_id: len(toks)
                        for req_id, toks in scheduled_spec_tokens.items()
                    },
                    valid_counts,
                    req_data.req_ids,
                )
        if self.use_async_spec_decode:
            self.prev_num_draft_tokens.np.fill(0)

        for i, req_id in enumerate(req_data.req_ids):
            req_state = self.requests[req_id]
            num_computed_tokens = req_data.num_computed_tokens[i]
            new_block_ids = req_data.new_block_ids[i]
            resumed_from_preemption = req_id in req_data.resumed_req_ids
            num_output_tokens = req_data.num_output_tokens[i]
            req_index = self.input_batch.req_id_to_index.get(req_id)
            if trace_cow_worker:
                self._trace_xpu_cow_worker_event(
                    stage="before_cached_req_update",
                    scheduler_output=scheduler_output,
                    req_id=req_id,
                    req_state=req_state,
                    req_index=req_index,
                    extra={
                        "scheduled_cached_index": int(i),
                        "scheduler_num_computed_tokens": int(num_computed_tokens),
                        "scheduler_num_output_tokens": int(num_output_tokens),
                        "resumed_from_preemption": bool(resumed_from_preemption),
                        "new_block_ids_lens": None
                        if new_block_ids is None
                        else [len(ids) for ids in new_block_ids],
                        "scheduled_spec_len": len(
                            scheduled_spec_tokens.get(req_id, ())
                        ),
                    },
                )

            if req_state.prev_num_draft_len and self.use_async_scheduling:
                # prev_num_draft_len is used in async scheduling mode with
                # spec decode. it indicates if need to update num_computed_tokens
                # of the request. for example:
                # first step: num_computed_tokens = 0, spec_tokens = [],
                # prev_num_draft_len = 0.
                # second step: num_computed_tokens = 100(prompt length),
                # spec_tokens = [a,b], prev_num_draft_len = 0.
                # third step: num_computed_tokens = 100 + 2, spec_tokens = [c,d],
                # prev_num_draft_len = 2.
                # num_computed_tokens in first step and second step doesn't contain
                # the spec tokens length, but in third step it contains the
                # spec tokens length. we only need to update num_computed_tokens
                # when prev_num_draft_len > 0.
                if req_index is None:
                    req_state.prev_num_draft_len = 0
                else:
                    # Optimistically assume all accepted; queue up a correction
                    # to be called after the model forward to preserve async
                    # scheduling. Corrected on GPU in _prepare_inputs.
                    optimistic_num_accepted = req_state.prev_num_draft_len
                    req_state.output_token_ids.extend([-1] * optimistic_num_accepted)

                    deferred_spec_decode_corrections.append(
                        (req_id, optimistic_num_accepted, req_state)
                    )

                    prev_req_index = (
                        self.input_batch.prev_req_id_to_index.get(req_id)
                        if self.input_batch.prev_req_id_to_index
                        else None
                    )
                    if prev_req_index is not None:
                        self.prev_num_draft_tokens.np[prev_req_index] = (
                            optimistic_num_accepted
                        )

                    if has_ngram_gpu_buffers and optimistic_num_accepted > 0:
                        self.input_batch.num_tokens_no_spec[req_index] += (
                            optimistic_num_accepted
                        )

            # Update the cached states.
            req_state.num_computed_tokens = num_computed_tokens
            if trace_cow_worker:
                self._trace_xpu_cow_worker_event(
                    stage="after_cached_req_counter_update",
                    scheduler_output=scheduler_output,
                    req_id=req_id,
                    req_state=req_state,
                    req_index=req_index,
                    extra={
                        "scheduled_cached_index": int(i),
                        "scheduler_num_computed_tokens": int(num_computed_tokens),
                        "scheduled_spec_len": len(
                            scheduled_spec_tokens.get(req_id, ())
                        ),
                    },
                )

            if not is_last_rank:
                if not req_data.new_token_ids:
                    # Async scheduled PP: Sampled tokens propagated via GPU broadcast.
                    new_token_ids: list[int] = []
                else:
                    # Non-async scheduling with PP: The scheduler sends
                    # sampled token ids back because there's no direct communication
                    # between the first-stage worker and the last-stage worker.
                    new_token_ids = req_data.new_token_ids[i]
                    # Add the sampled token(s) from the previous step (if any).
                    # This doesn't include "unverified" tokens like spec tokens.
                    num_new_tokens = (
                        num_computed_tokens + len(new_token_ids) - req_state.num_tokens
                    )
                    if num_new_tokens > 0:
                        if os.environ.get("VLLM_XPU_TRACE_NGRAM_PP") and (
                            num_new_tokens > len(new_token_ids)
                        ):
                            logger.warning(
                                "XPU PP state update has fewer token ids than "
                                "computed delta pp_rank=%s req_id=%s "
                                "num_new_tokens=%s new_token_ids=%s "
                                "num_computed_tokens=%s req_state_num_tokens=%s "
                                "scheduled=%s spec_lens=%s",
                                get_pp_group().rank_in_group,
                                req_id,
                                num_new_tokens,
                                new_token_ids,
                                num_computed_tokens,
                                req_state.num_tokens,
                                scheduler_output.num_scheduled_tokens,
                                {
                                    spec_req_id: len(toks)
                                    for spec_req_id, toks in scheduled_spec_tokens.items()
                                },
                            )
                        if new_token_ids:
                            req_state.output_token_ids.extend(
                                new_token_ids[-num_new_tokens:]
                            )
            elif num_output_tokens < len(req_state.output_token_ids):
                # Some output tokens were discarded due to a sync-KV-load
                # failure, or output_token_ids was inflated by the optimistic
                # extend above (async spec decode). Align the cached state.
                del req_state.output_token_ids[num_output_tokens:]
                if req_index is not None:
                    end_idx = (
                        self.input_batch.num_prompt_tokens[req_index]
                        + num_output_tokens
                    )
                    self.input_batch.num_tokens_no_spec[req_index] = end_idx

            # Update the block IDs.
            if not resumed_from_preemption:
                if new_block_ids is not None:
                    # Append the new blocks to the existing block IDs.
                    for block_ids, new_ids in zip(req_state.block_ids, new_block_ids):
                        block_ids.extend(new_ids)
            else:
                assert req_index is None
                assert new_block_ids is not None
                # The request is resumed from preemption.
                # Replace the existing block IDs with the new ones.
                req_state.block_ids = new_block_ids

            if req_index is None:
                # The request is not in the persistent batch.
                # The request was either preempted and resumed later, or was not
                # scheduled in the previous step and needs to be added again.

                if self.use_async_scheduling and num_output_tokens > 0:
                    # We must recover the output token ids for resumed requests in the
                    # async scheduling case, so that correct input_ids are obtained.
                    resumed_token_ids = req_data.all_token_ids[req_id]
                    req_state.output_token_ids = resumed_token_ids[-num_output_tokens:]

                reqs_to_add.append(req_state)
                # Track resumed requests for ngram_gpu full tensor copy
                if has_ngram_gpu_buffers:
                    ngram_gpu_new_reqs.append(req_state)
                continue

            # Update the persistent batch.
            self.input_batch.num_computed_tokens_cpu[req_index] = num_computed_tokens
            if new_block_ids is not None:
                self.input_batch.block_table.append_row(new_block_ids, req_index)
            if trace_cow_worker:
                self._trace_xpu_cow_worker_event(
                    stage="after_persistent_batch_update",
                    scheduler_output=scheduler_output,
                    req_id=req_id,
                    req_state=req_state,
                    req_index=req_index,
                    extra={
                        "scheduled_cached_index": int(i),
                        "scheduler_num_computed_tokens": int(num_computed_tokens),
                        "new_block_ids_lens": None
                        if new_block_ids is None
                        else [len(ids) for ids in new_block_ids],
                    },
                )

            # For the last rank, we don't need to update the token_ids_cpu
            # because the sampled tokens are already cached.
            if not is_last_rank:
                # Add new_token_ids to token_ids_cpu.
                start_token_index = num_computed_tokens
                end_token_index = num_computed_tokens + len(new_token_ids)
                self.input_batch.token_ids_cpu[
                    req_index, start_token_index:end_token_index
                ] = new_token_ids
                self.input_batch.num_tokens_no_spec[req_index] = end_token_index

            # Add spec_token_ids to token_ids_cpu.
            spec_update_trace = self.input_batch.update_req_spec_token_ids(
                req_state, scheduled_spec_tokens, trace=trace_cow_worker
            )
            if trace_cow_worker:
                self._trace_xpu_cow_worker_event(
                    stage="after_spec_token_update",
                    scheduler_output=scheduler_output,
                    req_id=req_id,
                    req_state=req_state,
                    req_index=req_index,
                    extra={
                        "scheduled_cached_index": int(i),
                        "spec_update": spec_update_trace,
                    },
                )
            # Restore scheduler-side draft count after ngram trimming.
            if original_num_spec_per_req:
                orig = original_num_spec_per_req.get(req_id, 0)
                if orig != req_state.prev_num_draft_len:
                    req_state.prev_num_draft_len = orig

        # Add the new or resumed requests to the persistent batch.
        # The smaller empty indices are filled first.
        for request in reqs_to_add:
            self.input_batch.add_request(request)
            req_index = self.input_batch.req_id_to_index.get(request.req_id)
            spec_update_trace = self.input_batch.update_req_spec_token_ids(
                request, scheduled_spec_tokens, trace=trace_cow_worker
            )
            if trace_cow_worker:
                self._trace_xpu_cow_worker_event(
                    stage="after_new_req_add_spec_update",
                    scheduler_output=scheduler_output,
                    req_id=request.req_id,
                    req_state=request,
                    req_index=req_index,
                    extra={"spec_update": spec_update_trace},
                )

        # Condense the batched states if there are gaps left by removed requests
        self.input_batch.condense()
        # Allow attention backend to reorder the batch, potentially
        self._may_reorder_batch(scheduler_output)
        # Refresh batch metadata with any pending updates.
        self.input_batch.refresh_metadata()

        # Incrementally update ngram_gpu tensors after batch is stable
        if has_ngram_gpu_buffers:
            update_ngram_gpu_tensors_incremental(
                self.input_batch,
                self.token_ids_gpu_tensor,
                self.num_tokens_no_spec_gpu,
                ngram_gpu_new_reqs,
                self.device,
                _pinned_idx_buf=self._ngram_pinned_idx_buf,
                _pinned_val_buf=self._ngram_pinned_val_buf,
            )

        if deferred_spec_decode_corrections:

            def correct_spec_decode_token_counts():
                valid_sampled_token_count = self._get_valid_sampled_token_count()
                if not valid_sampled_token_count:
                    return
                prev_req_id_to_index = self.input_batch.prev_req_id_to_index
                if not prev_req_id_to_index:
                    return
                for (
                    req_id,
                    optimistic_num_accepted,
                    req_state,
                ) in deferred_spec_decode_corrections:
                    prev_req_index = prev_req_id_to_index.get(req_id)
                    if prev_req_index is None:
                        continue
                    if os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY", ""
                    ).strip().lower() in ("1", "true", "yes", "on"):
                        num_accepted = valid_sampled_token_count[prev_req_index]
                    else:
                        num_accepted = valid_sampled_token_count[prev_req_index] - 1
                    correction = optimistic_num_accepted - num_accepted
                    req_state.num_computed_tokens -= correction
                    cur_req_index = self.input_batch.req_id_to_index.get(req_id)
                    if cur_req_index is None:
                        continue
                    self.input_batch.num_computed_tokens_cpu[cur_req_index] -= (
                        correction
                    )
                    if has_ngram_gpu_buffers and correction > 0:
                        self.input_batch.num_tokens_no_spec[cur_req_index] -= correction
                        self.num_tokens_no_spec_gpu[cur_req_index] -= correction

            return correct_spec_decode_token_counts
        else:
            return None

    def _xpu_spec_replay_state_restore_enabled(self) -> bool:
        return os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RESTORE_REPLAYED_GDN_STATE", ""
        ).strip().lower() in ("1", "true", "yes", "on")

    def _xpu_draft_full_reject_state_restore_enabled(self) -> bool:
        return os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RESTORE_DRAFT_FULL_REJECT_GDN_STATE",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")

    def _xpu_draft_partial_reject_state_restore_enabled(self) -> bool:
        return os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RESTORE_DRAFT_PARTIAL_REJECT_GDN_STATE",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")

    def _xpu_draft_full_accept_state_restore_enabled(self) -> bool:
        return os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RESTORE_DRAFT_FULL_ACCEPT_GDN_STATE",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")

    def _xpu_mamba_snapshot_records(
        self,
        snapshots: list[tuple[torch.Tensor, int, torch.Tensor]],
        *,
        include_current: bool = False,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        if not self._xpu_cow_worker_trace_enabled():
            return []
        records: list[dict[str, Any]] = []
        for state, block_id, saved in snapshots[:limit]:
            record: dict[str, Any] = {
                "block_id": int(block_id),
                "state_shape": list(state.shape),
                "state_dtype": str(state.dtype),
                "state_device": str(state.device),
                "saved": self._cow_worker_tensor_head(saved, limit=8),
            }
            if include_current:
                try:
                    record["current"] = self._cow_worker_tensor_head(
                        state[int(block_id)], limit=8
                    )
                except Exception as exc:
                    record["current_error"] = repr(exc)
            records.append(record)
        return records

    def _xpu_mamba_block_snapshot_records(
        self,
        req_id: str,
        block_index: int,
        *,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        if not self._xpu_cow_worker_trace_enabled() or block_index < 0:
            return []
        try:
            req_state = self.requests.get(req_id)
            if req_state is None:
                return []
            copy_bufs = self._get_mamba_copy_bufs()
            forward_context = self.compilation_config.static_forward_context
            records: list[dict[str, Any]] = []
            for mamba_group_id in copy_bufs.mamba_group_ids:
                block_ids = req_state.block_ids[mamba_group_id]
                if block_index >= len(block_ids):
                    continue
                block_id = int(block_ids[block_index])
                layer_names = self.kv_cache_config.kv_cache_groups[
                    mamba_group_id
                ].layer_names
                for layer_name in layer_names:
                    attention = forward_context[layer_name]
                    for state_idx, state in enumerate(attention.kv_cache):
                        record = {
                            "mamba_group_id": int(mamba_group_id),
                            "layer_name": layer_name,
                            "state_idx": int(state_idx),
                            "block_index": int(block_index),
                            "block_id": int(block_id),
                            "state_shape": list(state.shape),
                            "state_dtype": str(state.dtype),
                            "saved": self._cow_worker_tensor_head(
                                state[block_id].detach(), limit=8
                            ),
                        }
                        records.append(record)
                        if len(records) >= limit:
                            return records
            return records
        except Exception as exc:
            return [{"error": repr(exc), "block_index": int(block_index)}]

    def _xpu_snapshot_mamba_running_states_for_spec(
        self,
        scheduler_output: "SchedulerOutput",
        num_reqs: int,
    ) -> None:
        if (
            (
                not self._xpu_spec_replay_state_restore_enabled()
                and not self._xpu_draft_full_reject_state_restore_enabled()
                and not self._xpu_draft_partial_reject_state_restore_enabled()
                and not self._xpu_draft_full_accept_state_restore_enabled()
            )
            or self.cache_config.mamba_cache_mode != "align"
            or not scheduler_output.scheduled_spec_decode_tokens
        ):
            return
        try:
            copy_bufs = self._get_mamba_copy_bufs()
            mamba_group_ids = copy_bufs.mamba_group_ids
            forward_context = self.compilation_config.static_forward_context
            self.xpu_spec_decode_state_snapshots.clear()
            for req_index, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if (
                    req_id is None
                    or not scheduler_output.scheduled_spec_decode_tokens.get(req_id)
                ):
                    continue
                req_id_str = str(req_id)
                req_state = self.requests.get(req_id)
                state_idx = self.mamba_state_idx.get(req_id)
                if req_state is None or state_idx is None or state_idx < 0:
                    continue
                snapshots: list[tuple[torch.Tensor, int, torch.Tensor]] = []
                for mamba_group_id in mamba_group_ids:
                    block_ids = req_state.block_ids[mamba_group_id]
                    if state_idx >= len(block_ids):
                        continue
                    block_id = int(block_ids[state_idx])
                    layer_names = self.kv_cache_config.kv_cache_groups[
                        mamba_group_id
                    ].layer_names
                    for layer_name in layer_names:
                        attention = forward_context[layer_name]
                        for state in attention.kv_cache:
                            state_row = state[block_id]
                            buffer_key = (id(state), int(req_index))
                            saved = self.xpu_spec_decode_state_snapshot_buffers.get(
                                buffer_key
                            )
                            if (
                                saved is None
                                or saved.shape != state_row.shape
                                or saved.dtype != state_row.dtype
                                or saved.device != state_row.device
                                or saved.stride() != state_row.stride()
                            ):
                                saved = torch.empty_like(
                                    state_row, memory_format=torch.preserve_format
                                )
                                self.xpu_spec_decode_state_snapshot_buffers[
                                    buffer_key
                                ] = saved
                            saved.copy_(state_row)
                            snapshots.append((state, block_id, saved))
                if snapshots:
                    self.xpu_spec_decode_state_snapshots[req_id_str] = snapshots
                    if self._xpu_cow_worker_trace_enabled():
                        self._trace_xpu_cow_worker_event(
                            stage="mamba_spec_snapshot",
                            scheduler_output=scheduler_output,
                            req_id=req_id_str,
                            req_state=req_state,
                            req_index=req_index,
                            extra={
                                "num_reqs": int(num_reqs),
                                "state_idx": int(state_idx),
                                "mamba_group_ids": [
                                    int(group_id) for group_id in mamba_group_ids
                                ],
                                "snapshot_count": len(snapshots),
                                "snapshots": self._xpu_mamba_snapshot_records(
                                    snapshots, include_current=False
                                ),
                            },
                        )
        except Exception:
            logger.exception("Failed to snapshot XPU speculative GDN/Mamba state")

    def _xpu_restore_mamba_running_states_for_replay(
        self,
        scheduler_output: "SchedulerOutput",
        xpu_suppressed_replacement_mask: torch.Tensor | None,
        num_reqs: int,
    ) -> None:
        if (
            not self.xpu_spec_decode_state_snapshots
            or not self._xpu_spec_replay_state_restore_enabled()
            or not scheduler_output.scheduled_spec_decode_tokens
            or xpu_suppressed_replacement_mask is None
        ):
            return
        replay_suppressed_replacement_accepted = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_REPLAY_SUPPRESSED_REPLACEMENT_ACCEPTED",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        if not replay_suppressed_replacement_accepted:
            return
        try:
            for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if (
                    req_id is None
                    or not scheduler_output.scheduled_spec_decode_tokens.get(req_id)
                    or not _xpu_mask_row_true(xpu_suppressed_replacement_mask, i)
                ):
                    continue
                snapshots = self.xpu_spec_decode_state_snapshots.pop(str(req_id), None)
                if not snapshots:
                    continue
                for state, block_id, saved in snapshots:
                    state[block_id].copy_(saved)
        except Exception:
            logger.exception("Failed to restore XPU speculative GDN/Mamba state")
        finally:
            for req_id in scheduler_output.scheduled_spec_decode_tokens:
                self.xpu_spec_decode_state_snapshots.pop(str(req_id), None)

    def _xpu_restore_mamba_running_states_for_draft_partial_reject(
        self,
        scheduler_output: "SchedulerOutput",
        output_token_ids: torch.Tensor,
        accepted_token_counts: torch.Tensor,
        num_reqs: int,
    ) -> tuple[torch.Tensor, set[str]]:
        restored_req_ids: set[str] = set()
        if (
            not self.xpu_spec_decode_state_snapshots
            or not self._xpu_draft_partial_reject_state_restore_enabled()
            or not scheduler_output.scheduled_spec_decode_tokens
        ):
            return accepted_token_counts, restored_req_ids
        try:
            corrected_counts = accepted_token_counts
            for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if req_id is None:
                    continue
                scheduled_spec_ids = scheduler_output.scheduled_spec_decode_tokens.get(
                    req_id
                )
                if not scheduled_spec_ids:
                    continue
                try:
                    accepted_count = int(accepted_token_counts[i].item())
                except Exception:
                    accepted_count = 0
                if accepted_count <= 0 or accepted_count >= len(scheduled_spec_ids):
                    continue

                accepted_row = output_token_ids[i, :accepted_count]
                shifted_full_accept = False
                if accepted_count == len(scheduled_spec_ids) - 1:
                    shifted_expected = torch.tensor(
                        scheduled_spec_ids[1:],
                        dtype=output_token_ids.dtype,
                        device=output_token_ids.device,
                    )
                    shifted_full_accept = torch.equal(
                        accepted_row,
                        shifted_expected,
                    )
                if shifted_full_accept:
                    # A lookahead-placeholder row can sample draft[1:] on a
                    # true full accept. That is not a partial reject and must
                    # keep the committed packed-row state.
                    if self._xpu_cow_worker_trace_enabled():
                        self._trace_xpu_cow_worker_event(
                            stage="mamba_draft_partial_restore_skip_shifted",
                            scheduler_output=scheduler_output,
                            req_id=str(req_id),
                            req_state=self.requests.get(req_id),
                            req_index=i,
                            extra={
                                "num_reqs": int(num_reqs),
                                "accepted_count": int(accepted_count),
                                "scheduled_spec_ids": list(scheduled_spec_ids),
                                "accepted_row": accepted_row.detach()
                                .to("cpu")
                                .tolist(),
                            },
                        )
                    continue

                snapshots = self.xpu_spec_decode_state_snapshots.pop(str(req_id), None)
                if not snapshots:
                    if self._xpu_cow_worker_trace_enabled():
                        self._trace_xpu_cow_worker_event(
                            stage="mamba_draft_partial_restore_missing_snapshot",
                            scheduler_output=scheduler_output,
                            req_id=str(req_id),
                            req_state=self.requests.get(req_id),
                            req_index=i,
                            extra={
                                "num_reqs": int(num_reqs),
                                "accepted_count": int(accepted_count),
                                "scheduled_spec_ids": list(scheduled_spec_ids),
                                "accepted_row": accepted_row.detach()
                                .to("cpu")
                                .tolist(),
                            },
                        )
                    continue
                if self._xpu_cow_worker_trace_enabled():
                    self._trace_xpu_cow_worker_event(
                        stage="mamba_draft_partial_restore_before",
                        scheduler_output=scheduler_output,
                        req_id=str(req_id),
                        req_state=self.requests.get(req_id),
                        req_index=i,
                        extra={
                            "num_reqs": int(num_reqs),
                            "accepted_count": int(accepted_count),
                            "scheduled_spec_ids": list(scheduled_spec_ids),
                            "accepted_row": accepted_row.detach().to("cpu").tolist(),
                            "snapshot_count": len(snapshots),
                            "snapshots": self._xpu_mamba_snapshot_records(
                                snapshots, include_current=True
                            ),
                        },
                    )
                for state, block_id, saved in snapshots:
                    state[block_id].copy_(saved)
                if self._xpu_cow_worker_trace_enabled():
                    self._trace_xpu_cow_worker_event(
                        stage="mamba_draft_partial_restore_after",
                        scheduler_output=scheduler_output,
                        req_id=str(req_id),
                        req_state=self.requests.get(req_id),
                        req_index=i,
                        extra={
                            "num_reqs": int(num_reqs),
                            "accepted_count": int(accepted_count),
                            "scheduled_spec_ids": list(scheduled_spec_ids),
                            "snapshot_count": len(snapshots),
                            "snapshots": self._xpu_mamba_snapshot_records(
                                snapshots, include_current=True
                            ),
                        },
                    )
                if corrected_counts is accepted_token_counts:
                    corrected_counts = accepted_token_counts.clone()
                # The restored request will skip Mamba/GDN postprocess below.
                # Keep the accepted-count buffer neutral for subsequent
                # scheduler/worker bookkeeping.
                corrected_counts[i] = 1
                restored_req_ids.add(str(req_id))
            return corrected_counts, restored_req_ids
        except Exception:
            logger.exception("Failed to restore draft partial-reject GDN/Mamba state")
            return accepted_token_counts, restored_req_ids

    def _xpu_restore_mamba_running_states_for_draft_full_accept(
        self,
        scheduler_output: "SchedulerOutput",
        output_token_ids: torch.Tensor,
        accepted_token_counts: torch.Tensor,
        num_reqs: int,
    ) -> tuple[torch.Tensor, set[str]]:
        restored_req_ids: set[str] = set()
        if (
            not self.xpu_spec_decode_state_snapshots
            or not self._xpu_draft_full_accept_state_restore_enabled()
            or not scheduler_output.scheduled_spec_decode_tokens
        ):
            return accepted_token_counts, restored_req_ids
        try:
            corrected_counts = accepted_token_counts
            for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if req_id is None:
                    continue
                scheduled_spec_ids = scheduler_output.scheduled_spec_decode_tokens.get(
                    req_id
                )
                if not scheduled_spec_ids:
                    continue
                try:
                    accepted_count = int(accepted_token_counts[i].item())
                except Exception:
                    accepted_count = 0
                if accepted_count <= 0:
                    continue
                scheduled_tensor = torch.tensor(
                    scheduled_spec_ids,
                    dtype=output_token_ids.dtype,
                    device=output_token_ids.device,
                )
                accepted_row = output_token_ids[i, :accepted_count]
                direct_full_accept = accepted_count == len(
                    scheduled_spec_ids
                ) and torch.equal(accepted_row, scheduled_tensor)
                shifted_full_accept = (
                    len(scheduled_spec_ids) > 1
                    and accepted_count == len(scheduled_spec_ids) - 1
                    and torch.equal(
                        accepted_row,
                        scheduled_tensor[1 : 1 + accepted_count],
                    )
                )
                if not direct_full_accept and not shifted_full_accept:
                    continue
                snapshots = self.xpu_spec_decode_state_snapshots.pop(str(req_id), None)
                if not snapshots:
                    if self._xpu_cow_worker_trace_enabled():
                        self._trace_xpu_cow_worker_event(
                            stage="mamba_draft_full_accept_restore_missing_snapshot",
                            scheduler_output=scheduler_output,
                            req_id=str(req_id),
                            req_state=self.requests.get(req_id),
                            req_index=i,
                            extra={
                                "num_reqs": int(num_reqs),
                                "accepted_count": int(accepted_count),
                                "scheduled_spec_ids": list(scheduled_spec_ids),
                                "accepted_row": accepted_row.detach()
                                .to("cpu")
                                .tolist(),
                                "shifted_full_accept": bool(shifted_full_accept),
                            },
                        )
                    continue
                if self._xpu_cow_worker_trace_enabled():
                    self._trace_xpu_cow_worker_event(
                        stage="mamba_draft_full_accept_restore_before",
                        scheduler_output=scheduler_output,
                        req_id=str(req_id),
                        req_state=self.requests.get(req_id),
                        req_index=i,
                        extra={
                            "num_reqs": int(num_reqs),
                            "accepted_count": int(accepted_count),
                            "scheduled_spec_ids": list(scheduled_spec_ids),
                            "accepted_row": accepted_row.detach().to("cpu").tolist(),
                            "shifted_full_accept": bool(shifted_full_accept),
                            "snapshot_count": len(snapshots),
                            "snapshots": self._xpu_mamba_snapshot_records(
                                snapshots, include_current=True
                            ),
                        },
                    )
                for state, block_id, saved in snapshots:
                    state[block_id].copy_(saved)
                if self._xpu_cow_worker_trace_enabled():
                    self._trace_xpu_cow_worker_event(
                        stage="mamba_draft_full_accept_restore_after",
                        scheduler_output=scheduler_output,
                        req_id=str(req_id),
                        req_state=self.requests.get(req_id),
                        req_index=i,
                        extra={
                            "num_reqs": int(num_reqs),
                            "accepted_count": int(accepted_count),
                            "scheduled_spec_ids": list(scheduled_spec_ids),
                            "shifted_full_accept": bool(shifted_full_accept),
                            "snapshot_count": len(snapshots),
                            "snapshots": self._xpu_mamba_snapshot_records(
                                snapshots, include_current=True
                            ),
                        },
                    )
                if corrected_counts is accepted_token_counts:
                    corrected_counts = accepted_token_counts.clone()
                corrected_counts[i] = 1
                restored_req_ids.add(str(req_id))
            return corrected_counts, restored_req_ids
        except Exception:
            logger.exception("Failed to restore draft full-accept GDN/Mamba state")
            return accepted_token_counts, restored_req_ids

    def _xpu_restore_mamba_running_states_for_draft_full_reject(
        self,
        scheduler_output: "SchedulerOutput",
        accepted_token_counts: torch.Tensor,
        num_reqs: int,
    ) -> torch.Tensor:
        if (
            not self.xpu_spec_decode_state_snapshots
            or not self._xpu_draft_full_reject_state_restore_enabled()
            or not scheduler_output.scheduled_spec_decode_tokens
        ):
            return accepted_token_counts
        try:
            corrected_counts = accepted_token_counts
            for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if (
                    req_id is None
                    or not scheduler_output.scheduled_spec_decode_tokens.get(req_id)
                ):
                    continue
                try:
                    accepted_count = int(accepted_token_counts[i].item())
                except Exception:
                    accepted_count = 1
                if accepted_count != 0:
                    continue
                snapshots = self.xpu_spec_decode_state_snapshots.pop(str(req_id), None)
                if not snapshots:
                    continue
                for state, block_id, saved in snapshots:
                    state[block_id].copy_(saved)
                if corrected_counts is accepted_token_counts:
                    corrected_counts = accepted_token_counts.clone()
                # One is the neutral accepted count for Mamba/GDN aligned
                # postprocess. Zero would leave a negative copy bias while the
                # scheduler has already decided the row produced no visible
                # tokens.
                corrected_counts[i] = 1
            return corrected_counts
        except Exception:
            logger.exception("Failed to restore draft full-reject GDN/Mamba state")
            return accepted_token_counts
        finally:
            for req_id in scheduler_output.scheduled_spec_decode_tokens:
                self.xpu_spec_decode_state_snapshots.pop(str(req_id), None)

    def _xpu_commit_ddtree_winner(
        self,
        path_indices: torch.Tensor | None,
        winner_indices: torch.Tensor | None,
    ) -> set[str]:
        if path_indices is None or winner_indices is None:
            return set()
        if len(self.input_batch.req_ids) != 1:
            raise NotImplementedError(
                "The first DDTree cache commit supports one request"
            )
        if os.environ.get("VLLM_XPU_GDN_REPLAYSSM_SPEC", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            raise ValueError("DDTree owns GDN state forks and cannot use ReplaySSM")

        valid_path = path_indices[0][path_indices[0] >= 0]
        winner = int(winner_indices[0].item())
        state_indices_by_group = self._xpu_ddtree_gdn_state_indices_by_group
        base_state_index_by_group = self._xpu_ddtree_gdn_base_state_index_by_group
        if not state_indices_by_group or not base_state_index_by_group:
            raise RuntimeError("Missing DDTree GDN state indices after target forward")

        commit_sync = os.environ.get(
            "VLLM_XPU_DDTREE_COMMIT_SYNC", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        if commit_sync:
            torch.xpu.synchronize()

        forward_context = self.compilation_config.static_forward_context
        for gid, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups):
            if not isinstance(kv_cache_group.kv_cache_spec, MambaSpec):
                continue
            state_indices = state_indices_by_group[gid]
            base_state_index = base_state_index_by_group[gid]
            source_state = int(state_indices[winner].item())
            destination_state = int(base_state_index[0].item())
            for layer_name in kv_cache_group.layer_names:
                layer = forward_context[layer_name]
                for state in layer.kv_cache:
                    state[destination_state].copy_(state[source_state])

        slot_mappings = self._xpu_ddtree_slot_mappings_by_group
        if slot_mappings is None:
            raise RuntimeError("Missing DDTree physical slot mappings")
        accepted_depth = int(valid_path.numel())
        if accepted_depth:
            native_kv_copy = os.environ.get(
                "VLLM_XPU_DDTREE_NATIVE_KV_COPY", "0"
            ).strip().lower() in ("1", "true", "yes", "on")
            for gid, attn_groups in enumerate(self.attn_groups):
                mapping = slot_mappings.get(gid)
                if mapping is None:
                    continue
                source_slots = mapping.index_select(0, valid_path.to(torch.long))
                destination_slots = mapping[1 : accepted_depth + 1]
                if not native_kv_copy:
                    source_slot_list = source_slots.detach().cpu().tolist()
                    destination_slot_list = destination_slots.detach().cpu().tolist()
                for attn_group in attn_groups:
                    if attn_group.backend.get_name() != "TREE_ATTN":
                        continue
                    for layer_name in attn_group.layer_names:
                        kv_cache = forward_context[layer_name].kv_cache
                        if native_kv_copy:
                            torch.ops._xpu_C.kv_cache_copy_slots(
                                kv_cache,
                                source_slots.to(torch.long),
                                destination_slots.to(torch.long),
                            )
                            continue
                        block_size = kv_cache.shape[2]
                        for source_slot, destination_slot in zip(
                            source_slot_list, destination_slot_list
                        ):
                            source_block, source_offset = divmod(
                                int(source_slot), block_size
                            )
                            destination_block, destination_offset = divmod(
                                int(destination_slot), block_size
                            )
                            staged = kv_cache[:, source_block, source_offset].clone()
                            kv_cache[:, destination_block, destination_offset].copy_(
                                staged
                            )

        if commit_sync:
            torch.xpu.synchronize()

        trace_file = os.environ.get("VLLM_XPU_DDTREE_COMMIT_TRACE_FILE")
        if trace_file:
            try:
                record = {
                    "ts": time.time(),
                    "req_id": str(self.input_batch.req_ids[0]),
                    "num_computed_tokens": int(
                        self.input_batch.num_computed_tokens_cpu[0]
                    ),
                    "path_indices": [
                        int(index) for index in valid_path.detach().cpu().tolist()
                    ],
                    "winner_index": winner,
                    "accepted_depth": accepted_depth,
                    "gdn_state_indices_by_group": {
                        str(gid): [
                            int(index) for index in indices.detach().cpu().tolist()
                        ]
                        for gid, indices in state_indices_by_group.items()
                    },
                    "gdn_base_state_index_by_group": {
                        str(gid): int(indices[0].item())
                        for gid, indices in base_state_index_by_group.items()
                    },
                    "slot_mappings_by_group": {
                        str(gid): [
                            int(index) for index in mapping.detach().cpu().tolist()
                        ]
                        for gid, mapping in slot_mappings.items()
                    },
                }
                with open(trace_file, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
            except Exception:
                logger.exception("Failed to write DDTree commit trace")

        return {str(self.input_batch.req_ids[0])}

    def _xpu_dump_ddtree_target_context(
        self,
        *,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        path_indices: torch.Tensor | None,
        num_rejected_tokens_gpu: torch.Tensor | None,
    ) -> None:
        """Dump the compacted target rows passed to DFlash for diagnostics."""

        dump_dir = os.environ.get("VLLM_XPU_DDTREE_TARGET_HIDDEN_DUMP_DIR")
        if not dump_dir:
            return
        try:
            os.makedirs(dump_dir, exist_ok=True)
            step = int(getattr(self, "_xpu_ddtree_target_hidden_dump_step", 0))
            self._xpu_ddtree_target_hidden_dump_step = step + 1
            payload = {
                "req_id": str(self.input_batch.req_ids[0]),
                "num_computed_tokens": int(
                    self.input_batch.num_computed_tokens_cpu[0]
                ),
                "target_token_ids": target_token_ids.detach().to("cpu"),
                "target_positions": target_positions.detach().to("cpu"),
                "target_hidden_states": target_hidden_states.detach()
                .to(torch.bfloat16)
                .to("cpu"),
                "path_indices": (
                    path_indices.detach().to("cpu")
                    if path_indices is not None
                    else None
                ),
                "num_rejected_tokens": (
                    num_rejected_tokens_gpu.detach().to("cpu")
                    if num_rejected_tokens_gpu is not None
                    else None
                ),
            }
            torch.save(
                payload,
                os.path.join(dump_dir, f"step-{os.getpid()}-{step:08d}.pt"),
            )
        except Exception:
            logger.exception("Failed to dump DDTree target context")

    def _update_states_after_model_execute(
        self,
        output_token_ids: torch.Tensor,
        scheduler_output: "SchedulerOutput",
        xpu_suppressed_bonus_mask: torch.Tensor | None = None,
        xpu_suppressed_replacement_mask: torch.Tensor | None = None,
        ddtree_path_indices: torch.Tensor | None = None,
        ddtree_winner_indices: torch.Tensor | None = None,
    ) -> None:
        """Update the cached states after model execution.

        This is used for MTP/EAGLE for hybrid models, as in linear attention,
        only the last token's state is kept. In MTP/EAGLE, for draft tokens
        the state are kept util we decide how many tokens are accepted for
        each sequence, and a shifting is done during the next iteration
        based on the number of accepted tokens.
        """
        if not self.speculative_config or not self.model_config.is_hybrid:
            return

        # TODO: Remove .cpu() sync to enable fully async for hybrid model;
        # Use num_computed_tokens.gpu instead of req.num_computed_tokens to
        # support aligned mamba cache mode.
        # Count the number of accepted tokens for each sequence.
        # Valid tokens are contiguous from position 0, so counting non-(-1)
        # tokens gives us the first -1 position (i.e., number of accepted).
        num_reqs = output_token_ids.size(0)
        accepted_token_counts = (output_token_ids != -1).sum(dim=1)
        raw_accepted_token_counts = accepted_token_counts.clone()
        ddtree_committed_req_ids = self._xpu_commit_ddtree_winner(
            ddtree_path_indices, ddtree_winner_indices
        )
        if ddtree_committed_req_ids:
            # The exact winner state is already in the running slot. Keep the
            # next Mamba preprocess neutral; the target-owned tail remains an
            # ordinary uncomputed next token.
            accepted_token_counts[: len(ddtree_committed_req_ids)] = 1
        scheduled_spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        spec_state_trace_step_id: int | None = None
        if self._xpu_cow_worker_trace_enabled():
            self.xpu_spec_state_transition_trace_step_id += 1
            spec_state_trace_step_id = self.xpu_spec_state_transition_trace_step_id
            try:
                output_rows = []
                raw_counts_cpu = raw_accepted_token_counts.detach().cpu()
                for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                    row = output_token_ids[i].detach().cpu().tolist()
                    output_rows.append(
                        {
                            "row": int(i),
                            "req_id": None if req_id is None else str(req_id),
                            "raw_accepted_count": int(raw_counts_cpu[i].item()),
                            "output_token_ids": [
                                int(tok)
                                for tok in row
                                if int(tok) != int(PLACEHOLDER_TOKEN_ID)
                            ],
                            "scheduled_spec_ids": list(
                                scheduled_spec_decode_tokens.get(req_id, ())
                                if req_id is not None
                                else ()
                            ),
                            "num_tokens_no_spec": int(
                                self.input_batch.num_tokens_no_spec[i]
                            ),
                            "num_computed_tokens_cpu": int(
                                self.input_batch.num_computed_tokens_cpu[i]
                            ),
                            "num_accepted_tokens_cpu": int(
                                self.input_batch.num_accepted_tokens_cpu[i]
                            ),
                        }
                    )
                self._trace_xpu_cow_worker_event(
                    stage="mamba_state_update_begin",
                    scheduler_output=scheduler_output,
                    extra={
                        "spec_state_trace_step_id": int(spec_state_trace_step_id),
                        "num_reqs": int(num_reqs),
                        "rows": output_rows,
                    },
                )
            except Exception:
                logger.exception("Failed to trace XPU spec state update begin")
        _xpu_sync_debug_stage("after_accepted_count")
        accepted_token_counts, draft_partial_restore_req_ids = (
            self._xpu_restore_mamba_running_states_for_draft_partial_reject(
                scheduler_output,
                output_token_ids,
                accepted_token_counts,
                num_reqs,
            )
        )
        self._xpu_restore_mamba_running_states_for_replay(
            scheduler_output,
            xpu_suppressed_replacement_mask,
            num_reqs,
        )
        accepted_token_counts, draft_full_accept_restore_req_ids = (
            self._xpu_restore_mamba_running_states_for_draft_full_accept(
                scheduler_output,
                output_token_ids,
                accepted_token_counts,
                num_reqs,
            )
        )
        accepted_token_counts = (
            self._xpu_restore_mamba_running_states_for_draft_full_reject(
                scheduler_output,
                accepted_token_counts,
                num_reqs,
            )
        )
        draft_only_full_accept_placeholder = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY_FULL_ACCEPT_PLACEHOLDER",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        draft_only_full_accept_gdn_visible_count = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY_FULL_ACCEPT_GDN_VISIBLE_COUNT",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        if (
            draft_only_full_accept_placeholder
            and scheduled_spec_decode_tokens
            and not draft_full_accept_restore_req_ids
        ):
            corrected_counts = accepted_token_counts.clone()
            for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if req_id is None:
                    continue
                if str(req_id) in draft_partial_restore_req_ids:
                    continue
                scheduled_spec_ids = scheduled_spec_decode_tokens.get(req_id)
                if not scheduled_spec_ids or len(scheduled_spec_ids) <= 1:
                    continue
                num_scheduled_spec_ids = len(scheduled_spec_ids)
                accepted_count = int(corrected_counts[i].item())
                if accepted_count <= 0 or accepted_count > num_scheduled_spec_ids:
                    continue
                full_expected = torch.tensor(
                    scheduled_spec_ids,
                    dtype=output_token_ids.dtype,
                    device=output_token_ids.device,
                )
                accepted_row = output_token_ids[i, :accepted_count]
                direct_accept = torch.equal(
                    accepted_row,
                    full_expected[:accepted_count],
                )
                shifted_accept = (
                    accepted_count < num_scheduled_spec_ids
                    and torch.equal(accepted_row, full_expected[1 : 1 + accepted_count])
                )
                if direct_accept or shifted_accept:
                    visible_accepted = (
                        accepted_count + 1 if shifted_accept else accepted_count
                    )
                    # Draft-only placeholder rows can sample the scheduled
                    # draft group directly or, after a lookahead placeholder,
                    # a shifted accepted suffix. In the shifted case the
                    # scheduler-visible output includes the held lookahead
                    # token, so account for it before promoting GDN state.
                    #
                    # postprocess_mamba converts sampler accepted counts to a
                    # running-state boundary with `accepted - 1`. Draft-only
                    # mode emits only the accepted drafts. The historical
                    # placeholder path fed visible+1 to account for the extra
                    # verifier input row. On Qwen3.6 GDN full-accept rows that
                    # can promote one state slot too far; the visible-count
                    # mode keeps scheduler placeholder accounting while asking
                    # postprocess_mamba to promote the last visible draft
                    # boundary.
                    corrected_counts[i] = (
                        visible_accepted
                        if draft_only_full_accept_gdn_visible_count
                        else min(
                            num_scheduled_spec_ids + 1,
                            visible_accepted + 1,
                        )
                    )
                    if self._xpu_cow_worker_trace_enabled():
                        visible_slot_index = min(
                            visible_accepted - 1,
                            len(scheduled_spec_ids),
                        )
                        plus_one_slot_index = min(
                            visible_accepted,
                            len(scheduled_spec_ids),
                        )
                        self._trace_xpu_cow_worker_event(
                            stage="mamba_draft_full_accept_placeholder_count",
                            scheduler_output=scheduler_output,
                            req_id=str(req_id),
                            req_state=self.requests.get(req_id),
                            req_index=i,
                            extra={
                                "accepted_count": int(accepted_count),
                                "visible_accepted": int(visible_accepted),
                                "corrected_count": int(corrected_counts[i].item()),
                                "gdn_visible_count": bool(
                                    draft_only_full_accept_gdn_visible_count
                                ),
                                "direct_accept": bool(direct_accept),
                                "shifted_accept": bool(shifted_accept),
                                "scheduled_spec_ids": list(scheduled_spec_ids),
                                "running_block_snapshots": self._xpu_mamba_block_snapshot_records(
                                    str(req_id), 0, limit=8
                                ),
                                "visible_slot_index": int(visible_slot_index),
                                "visible_slot_snapshots": self._xpu_mamba_block_snapshot_records(
                                    str(req_id), visible_slot_index, limit=8
                                ),
                                "plus_one_slot_index": int(plus_one_slot_index),
                                "plus_one_slot_snapshots": self._xpu_mamba_block_snapshot_records(
                                    str(req_id), plus_one_slot_index, limit=8
                                ),
                            },
                        )
            accepted_token_counts = corrected_counts
        replay_suppressed_replacement_accepted = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_REPLAY_SUPPRESSED_REPLACEMENT_ACCEPTED",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        if (
            os.environ.get("VLLM_XPU_SPEC_DECODE_EAGER_REPLACEMENT_RECOVERY", "")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
            and os.environ.get(
                "VLLM_XPU_SPEC_DECODE_NO_PREEMPT_SUPPRESSED_REPLACEMENT", ""
            )
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
            and xpu_suppressed_replacement_mask is not None
            and scheduled_spec_decode_tokens
        ):
            for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if (
                    req_id is not None
                    and scheduled_spec_decode_tokens.get(req_id)
                    and _xpu_mask_row_true(xpu_suppressed_replacement_mask, i)
                ):
                    self.xpu_spec_decode_eager_replacement_recovery_req_ids.add(
                        str(req_id)
                    )
                    if replay_suppressed_replacement_accepted and os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_EAGER_ALL_RECOVERY_STEPS",
                        "",
                    ).strip().lower() in ("1", "true", "yes", "on"):
                        # The scheduler will replay the accepted prefix plus
                        # the suppressed replacement as single-token decode
                        # steps. Keep every one of those recovery steps eager:
                        # mixing the first eager recovery token with compiled
                        # follow-up decode can leave GDN recurrent state
                        # inconsistent with no-spec sequential replay.
                        try:
                            accepted = int(accepted_token_counts[i].item())
                        except Exception:
                            accepted = 0
                        try:
                            extra = max(
                                0,
                                int(
                                    os.environ.get(
                                        "VLLM_XPU_SPEC_DECODE_REPLAY_SUPPRESSED_REPLACEMENT_EXTRA_STEPS",
                                        "0",
                                    )
                                    or 0
                                ),
                            )
                        except ValueError:
                            extra = 0
                        # The scheduler replays accepted draft tokens plus the
                        # target-owned replacement token. The previous counter
                        # only covered the accepted prefix, allowing the
                        # replacement recovery step itself to re-enter captured
                        # decode and recreate the partial-reject truncation.
                        remaining = accepted + 1 + extra
                        self.xpu_spec_decode_eager_replacement_recovery_remaining[
                            str(req_id)
                        ] = max(1, remaining)
        if (
            replay_suppressed_replacement_accepted
            and xpu_suppressed_replacement_mask is not None
            and scheduled_spec_decode_tokens
        ):
            corrected_counts = accepted_token_counts.clone()
            for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if (
                    req_id is not None
                    and scheduled_spec_decode_tokens.get(req_id)
                    and _xpu_mask_row_true(xpu_suppressed_replacement_mask, i)
                ):
                    # The scheduler discards this packed verifier row and
                    # replays all visible positions normally. Keep the
                    # current running state as-is. For aligned Mamba/GDN
                    # state copies, 1 is the neutral accepted count
                    # (accept_token_bias=0); 0 would create a negative copy
                    # bias and can poison the replayed recovery state.
                    corrected_counts[i] = 1
            accepted_token_counts = corrected_counts
        xpu_legacy_accepted_draft_only = os.environ.get(
            "VLLM_XPU_GDN_SPEC_ACCEPTED_DRAFT_ONLY_LEGACY_SUBTRACT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        if os.environ.get("VLLM_XPU_GDN_SPEC_ACCEPTED_DRAFT_ONLY") in (
            "1",
            "true",
            "TRUE",
        ) and os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY", ""
        ).strip().lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            # Historical diagnostic only.  Do not subtract the verifier bonus
            # here for Mamba/GDN state accounting: postprocess_mamba already
            # subtracts one when it converts the verifier row into a running
            # state boundary. Subtracting here commits zero tokens for a k=1
            # full-accept row and leaves recurrent state one token stale.
            if not xpu_legacy_accepted_draft_only:
                logger.warning_once(
                    "Ignoring VLLM_XPU_GDN_SPEC_ACCEPTED_DRAFT_ONLY; set "
                    "VLLM_XPU_GDN_SPEC_ACCEPTED_DRAFT_ONLY_LEGACY_SUBTRACT=1 "
                    "only to reproduce rejected historical diagnostics."
                )
            elif scheduled_spec_decode_tokens:
                corrected_counts = accepted_token_counts.clone()
                for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                    if scheduled_spec_decode_tokens.get(req_id):
                        suppressed_target_owned = _xpu_mask_row_true(
                            xpu_suppressed_bonus_mask, i
                        ) or _xpu_mask_row_true(xpu_suppressed_replacement_mask, i)
                        if suppressed_target_owned:
                            continue
                        corrected_counts[i] = torch.clamp(
                            corrected_counts[i] - 1, min=0
                        )
                accepted_token_counts = corrected_counts
        native_prefix_base_replacement_prefix_counts = (
            os.environ.get(
                "VLLM_XPU_GDN_NATIVE_SPEC_REPLACEMENT_PREFIX_STATE_COUNTS", ""
            )
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
            and os.environ.get("VLLM_XPU_GDN_NATIVE_SPEC_PREFIX_BASE_STATE", "")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
            and os.environ.get("VLLM_XPU_SPEC_DECODE_DRAFT_ONLY", "").strip().lower()
            not in ("1", "true", "yes", "on")
            and bool(scheduled_spec_decode_tokens)
        )
        if native_prefix_base_replacement_prefix_counts:
            corrected_counts = accepted_token_counts.clone()
            for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if req_id is None:
                    continue
                scheduled_spec_ids = scheduled_spec_decode_tokens.get(req_id)
                if not scheduled_spec_ids:
                    continue
                num_draft_tokens = len(scheduled_spec_ids)
                if num_draft_tokens <= 0:
                    continue
                try:
                    visible_count = int(accepted_token_counts[i].item())
                except Exception:
                    visible_count = 0
                if visible_count <= 0:
                    corrected_counts[i] = 0
                    continue
                if visible_count <= num_draft_tokens:
                    # Replacement row: visible tokens are accepted drafts plus
                    # one target-owned replacement. Native prefix-base GDN
                    # state columns represent the processed draft prefix; the
                    # replacement is the next input and must not select a
                    # speculative draft-state column.
                    corrected_counts[i] = max(0, visible_count - 1)
            if self._xpu_cow_worker_trace_enabled():
                try:
                    self._trace_xpu_cow_worker_event(
                        stage="mamba_native_prefix_base_replacement_prefix_counts",
                        scheduler_output=scheduler_output,
                        extra={
                            "num_reqs": int(num_reqs),
                            "raw_visible_counts": [
                                int(x)
                                for x in accepted_token_counts.detach()
                                .cpu()[:num_reqs]
                                .tolist()
                            ],
                            "corrected_state_counts": [
                                int(x)
                                for x in corrected_counts.detach()
                                .cpu()[:num_reqs]
                                .tolist()
                            ],
                        },
                    )
                except Exception:
                    logger.exception(
                        "Failed to trace native prefix-base GDN state counts"
                    )
            accepted_token_counts = corrected_counts
        self.num_accepted_tokens.gpu[:num_reqs] = accepted_token_counts
        if (
            spec_state_trace_step_id is not None
            and self._xpu_cow_worker_trace_enabled()
        ):
            try:
                final_counts_cpu = accepted_token_counts.detach().cpu()
                raw_counts_cpu = raw_accepted_token_counts.detach().cpu()
                rows = []
                for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                    scheduled_spec_ids = (
                        scheduled_spec_decode_tokens.get(req_id, ())
                        if req_id is not None
                        else ()
                    )
                    suppress_bonus = _xpu_mask_row_true(xpu_suppressed_bonus_mask, i)
                    suppress_replacement = _xpu_mask_row_true(
                        xpu_suppressed_replacement_mask, i
                    )
                    raw_count = int(raw_counts_cpu[i].item())
                    draft_prefix_count_candidate = raw_count
                    if suppress_replacement:
                        draft_prefix_count_candidate = max(0, raw_count - 1)
                    elif suppress_bonus:
                        draft_prefix_count_candidate = min(
                            raw_count, len(scheduled_spec_ids)
                        )
                    output_row = output_token_ids[i].detach().cpu().tolist()
                    rows.append(
                        {
                            "row": int(i),
                            "req_id": None if req_id is None else str(req_id),
                            "raw_accepted_count": raw_count,
                            "final_accepted_count": int(final_counts_cpu[i].item()),
                            "draft_prefix_count_candidate": int(
                                draft_prefix_count_candidate
                            ),
                            "suppressed_bonus": bool(suppress_bonus),
                            "suppressed_replacement": bool(suppress_replacement),
                            "scheduled_spec_len": int(len(scheduled_spec_ids)),
                            "scheduled_spec_ids": [
                                int(x) for x in list(scheduled_spec_ids)[:8]
                            ],
                            "output_token_ids": [
                                int(tok)
                                for tok in output_row
                                if int(tok) != int(PLACEHOLDER_TOKEN_ID)
                            ],
                            "draft_partial_restore": (
                                req_id is not None
                                and str(req_id) in draft_partial_restore_req_ids
                            ),
                            "draft_full_accept_restore": (
                                req_id is not None
                                and str(req_id) in draft_full_accept_restore_req_ids
                            ),
                        }
                    )
                self._trace_xpu_cow_worker_event(
                    stage="mamba_state_update_counts_final",
                    scheduler_output=scheduler_output,
                    extra={
                        "spec_state_trace_step_id": int(spec_state_trace_step_id),
                        "num_reqs": int(num_reqs),
                        "rows": rows,
                    },
                )
            except Exception:
                logger.exception("Failed to trace XPU spec state accepted counts")
        _xpu_sync_debug_stage("after_accepted_gpu_write")
        skip_replayssm_commit_req_ids: set[str] | None = None
        replay_ssm_enabled = os.environ.get(
            "VLLM_XPU_GDN_REPLAYSSM_SPEC", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        replayssm_commit_in_forward = replay_ssm_enabled and os.environ.get(
            "VLLM_XPU_GDN_REPLAYSSM_COMMIT_IN_FORWARD", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        replayssm_commit_token_counts = self.num_accepted_tokens.gpu[:num_reqs]
        if replay_ssm_enabled and (
            draft_partial_restore_req_ids or draft_full_accept_restore_req_ids
        ):
            replayssm_commit_counts = accepted_token_counts.clone()
            restored_req_ids = set(draft_partial_restore_req_ids)
            restored_req_ids.update(draft_full_accept_restore_req_ids)
            for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                if req_id is not None and str(req_id) in restored_req_ids:
                    replayssm_commit_counts[i] = raw_accepted_token_counts[i]
            replayssm_commit_token_counts = replayssm_commit_counts
        elif draft_partial_restore_req_ids or draft_full_accept_restore_req_ids:
            skip_replayssm_commit_req_ids = set(draft_partial_restore_req_ids)
            skip_replayssm_commit_req_ids.update(draft_full_accept_restore_req_ids)
        replayssm_skip_post_verify_commit = (
            replayssm_commit_in_forward
            and not draft_partial_restore_req_ids
            and not draft_full_accept_restore_req_ids
        )
        if not replayssm_skip_post_verify_commit:
            mamba_utils.commit_gdn_replayssm_after_verify(
                scheduler_output,
                self.kv_cache_config,
                self.input_batch,
                self.requests,
                self.mamba_state_idx,
                self.compilation_config.static_forward_context,
                replayssm_commit_token_counts,
                num_reqs,
                skip_req_ids=skip_replayssm_commit_req_ids,
            )
        if (
            spec_state_trace_step_id is not None
            and self._xpu_cow_worker_trace_enabled()
        ):
            self._trace_xpu_cow_worker_event(
                stage="mamba_state_update_after_replayssm_commit",
                scheduler_output=scheduler_output,
                extra={
                    "spec_state_trace_step_id": int(spec_state_trace_step_id),
                    "num_reqs": int(num_reqs),
                    "replay_ssm_enabled": bool(replay_ssm_enabled),
                    "replayssm_commit_in_forward": bool(replayssm_commit_in_forward),
                    "replayssm_skip_post_verify_commit": bool(
                        replayssm_skip_post_verify_commit
                    ),
                    "skip_replayssm_commit_req_ids": sorted(
                        skip_replayssm_commit_req_ids or set()
                    ),
                    "replayssm_commit_token_counts": [
                        int(x)
                        for x in replayssm_commit_token_counts.detach()
                        .cpu()[:num_reqs]
                        .tolist()
                    ],
                },
            )
        _xpu_sync_debug_stage("after_gdn_commit")

        if self.cache_config.mamba_cache_mode == "align":
            for i, num_tokens in enumerate(
                self.num_accepted_tokens.gpu[:num_reqs].cpu().numpy()
            ):
                self.input_batch.num_accepted_tokens_cpu[i] = num_tokens
            skip_mamba_postprocess_req_ids: set[str] | None = None
            if ddtree_committed_req_ids:
                skip_mamba_postprocess_req_ids = set(ddtree_committed_req_ids)
            if draft_partial_restore_req_ids:
                skip_mamba_postprocess_req_ids = set(draft_partial_restore_req_ids)
                self._trace_xpu_cow_worker_event(
                    stage="mamba_postprocess_skip_draft_partial_restore",
                    scheduler_output=scheduler_output,
                    extra={
                        "num_reqs": int(num_reqs),
                        "skip_req_ids": sorted(skip_mamba_postprocess_req_ids),
                    },
                )
            if draft_full_accept_restore_req_ids:
                if skip_mamba_postprocess_req_ids is None:
                    skip_mamba_postprocess_req_ids = set()
                skip_mamba_postprocess_req_ids.update(draft_full_accept_restore_req_ids)
                self._trace_xpu_cow_worker_event(
                    stage="mamba_postprocess_skip_draft_full_accept_restore",
                    scheduler_output=scheduler_output,
                    extra={
                        "num_reqs": int(num_reqs),
                        "skip_req_ids": sorted(draft_full_accept_restore_req_ids),
                    },
                )
            if (
                os.environ.get(
                    "VLLM_XPU_SPEC_DECODE_SKIP_REPLAYED_MAMBA_POSTPROCESS",
                    "",
                )
                .strip()
                .lower()
                in ("1", "true", "yes", "on")
                and replay_suppressed_replacement_accepted
                and xpu_suppressed_replacement_mask is not None
                and scheduled_spec_decode_tokens
            ):
                if skip_mamba_postprocess_req_ids is None:
                    skip_mamba_postprocess_req_ids = set()
                for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                    if (
                        req_id is not None
                        and scheduled_spec_decode_tokens.get(req_id)
                        and _xpu_mask_row_true(xpu_suppressed_replacement_mask, i)
                    ):
                        skip_mamba_postprocess_req_ids.add(str(req_id))
            replay_row_after_token_ids = (
                self._xpu_spec_decode_replay_row_after_token_ids()
            )
            if replay_row_after_token_ids and scheduled_spec_decode_tokens:
                if skip_mamba_postprocess_req_ids is None:
                    skip_mamba_postprocess_req_ids = set()
                for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                    if req_id is None or not scheduled_spec_decode_tokens.get(req_id):
                        continue
                    row_tokens = output_token_ids[i]
                    valid = row_tokens[row_tokens != PLACEHOLDER_TOKEN_ID]
                    if self._xpu_token_row_intersects(
                        valid.detach().to("cpu").tolist(), replay_row_after_token_ids
                    ):
                        skip_mamba_postprocess_req_ids.add(str(req_id))
            mamba_utils.postprocess_mamba(
                scheduler_output,
                self.kv_cache_config,
                self.input_batch,
                self.requests,
                self.mamba_state_idx,
                self.compilation_config.static_forward_context,
                self.model.get_mamba_state_copy_func(),
                self._get_mamba_copy_bufs(),
                skip_req_ids=skip_mamba_postprocess_req_ids,
            )
        else:
            xpu_non_align_spec_postprocess = os.environ.get(
                "VLLM_XPU_GDN_NONSPEC_POSTPROCESS_ACCEPTED_STATE", "1"
            ).strip().lower() in ("1", "true", "yes", "on")
            if os.environ.get("VLLM_XPU_GDN_REPLAYSSM_SPEC", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                xpu_non_align_spec_postprocess = False
            xpu_skip_nonspec_accepted_d2h = os.environ.get(
                "VLLM_XPU_SPEC_DECODE_SKIP_ACCEPTED_D2H_NONSPEC", ""
            ).strip().lower() in ("1", "true", "yes", "on")
            if xpu_skip_nonspec_accepted_d2h and not scheduled_spec_decode_tokens:
                # A non-spec hybrid step accepts exactly one sampled token per
                # active request.  Avoid the XPU->CPU accepted-count copy here:
                # the no-bonus oracle diagnostic can transition from a spec
                # row into this non-spec row with stale device-side state.
                self.num_accepted_tokens.gpu[:num_reqs].fill_(1)
                self.input_batch.num_accepted_tokens_cpu[:num_reqs] = 1
            elif (
                xpu_non_align_spec_postprocess
                and scheduled_spec_decode_tokens
                and self.cache_config.mamba_cache_mode != "align"
            ):
                self.input_batch.num_accepted_tokens_cpu_tensor[:num_reqs].copy_(
                    self.num_accepted_tokens.gpu[:num_reqs], non_blocking=True
                )
                # This diagnostic postprocess reads accepted counts on CPU
                # before the next scheduling pass. Keep the known-good default
                # D2H path, then wait before inspecting the CPU tensor.
                torch.xpu.synchronize()
                mamba_utils.postprocess_mamba_non_align_spec(
                    scheduler_output,
                    self.kv_cache_config,
                    self.input_batch,
                    self.requests,
                    self.compilation_config.static_forward_context,
                    self.model.get_mamba_state_copy_func(),
                    self._get_mamba_copy_bufs(),
                )
            else:
                self.input_batch.num_accepted_tokens_cpu_tensor[:num_reqs].copy_(
                    self.num_accepted_tokens.gpu[:num_reqs], non_blocking=True
                )
            assert self.num_accepted_tokens_event is not None
            self.num_accepted_tokens_event.record()

    def _xpu_sampled_token_ids_for_next_input(
        self,
        sampled_token_ids: torch.Tensor,
        scheduler_output: "SchedulerOutput",
        xpu_suppressed_bonus_mask: torch.Tensor | None = None,
        xpu_suppressed_replacement_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return sampled IDs for worker-local next-input state.

        The scheduler-facing output must remain unchanged so it can account for
        full acceptance and suppress the verifier bonus in one place.  For the
        XPU no-bonus/recompute diagnostic, however, the worker must not feed the
        suppressed bonus into the next row or the hidden context advances while
        the visible output does not.  Mark only fully accepted bonus positions
        invalid for worker-local state/proposer use.
        """
        legacy_filter_enabled = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_FILTER_SUPPRESSED_BONUS_NEXT_INPUT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        replay_suppressed_replacement_accepted = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_REPLAY_SUPPRESSED_REPLACEMENT_ACCEPTED",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        draft_only_filter_rejected = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY_FILTER_REJECTED_NEXT_INPUT",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        if (
            not legacy_filter_enabled
            and not draft_only_filter_rejected
            and xpu_suppressed_bonus_mask is None
            and xpu_suppressed_replacement_mask is None
        ):
            return sampled_token_ids

        scheduled_spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        if not scheduled_spec_decode_tokens:
            return sampled_token_ids
        if sampled_token_ids.ndim != 2 or sampled_token_ids.shape[1] <= 1:
            return sampled_token_ids

        filtered: torch.Tensor | None = None
        vocab_size = self.input_batch.vocab_size
        req_ids = self.input_batch.req_ids
        rows = min(sampled_token_ids.shape[0], len(req_ids))
        for row in range(rows):
            draft_ids = scheduled_spec_decode_tokens.get(req_ids[row])
            if not draft_ids:
                continue
            suppress_replacement = _xpu_mask_row_true(
                xpu_suppressed_replacement_mask, row
            )
            suppress_bonus = _xpu_mask_row_true(xpu_suppressed_bonus_mask, row)
            num_draft_tokens = len(draft_ids)
            if num_draft_tokens >= sampled_token_ids.shape[1]:
                continue
            row_ids = sampled_token_ids[row]
            if draft_only_filter_rejected:
                if filtered is None:
                    filtered = sampled_token_ids.clone()
                draft_tensor = torch.tensor(
                    draft_ids,
                    dtype=row_ids.dtype,
                    device=row_ids.device,
                )
                candidate_ids = row_ids[:num_draft_tokens]
                valid = (candidate_ids != PLACEHOLDER_TOKEN_ID) & (
                    candidate_ids < vocab_size
                )
                if num_draft_tokens > 1:
                    shifted_len = num_draft_tokens - 1
                    shifted_candidates = candidate_ids[:shifted_len]
                    shifted_valid = valid[:shifted_len]
                    shifted_matches = shifted_valid & (
                        shifted_candidates == draft_tensor[1:]
                    )
                    shifted_reject = torch.nonzero(
                        ~shifted_matches,
                        as_tuple=False,
                    ).flatten()
                    shifted_accepted_count = (
                        int(shifted_reject[0].item())
                        if shifted_reject.numel()
                        else shifted_len
                    )
                    if shifted_accepted_count > 0:
                        # Draft-only full-accept placeholder rows sample the
                        # shifted suffix [draft2..].  Preserve any accepted
                        # shifted prefix for state accounting; the scheduler
                        # and worker cache prepend the held lookahead draft1.
                        # Treating draft1 as a rejection at offset zero leaves
                        # GDN postprocess with zero accepted tokens and stalls
                        # no-preempt recovery.
                        filtered[row, shifted_accepted_count:] = PLACEHOLDER_TOKEN_ID
                        continue
                matches = valid & (candidate_ids == draft_tensor)
                first_reject = torch.nonzero(
                    ~matches,
                    as_tuple=False,
                ).flatten()
                accepted_count = (
                    int(first_reject[0].item())
                    if first_reject.numel()
                    else num_draft_tokens
                )
                filtered[row, accepted_count:] = PLACEHOLDER_TOKEN_ID
                continue
            if suppress_replacement:
                if filtered is None:
                    filtered = sampled_token_ids.clone()
                valid = (row_ids != PLACEHOLDER_TOKEN_ID) & (row_ids < vocab_size)
                valid_indices = torch.nonzero(valid, as_tuple=False).flatten()
                if valid_indices.numel():
                    if replay_suppressed_replacement_accepted:
                        filtered[row, valid_indices] = PLACEHOLDER_TOKEN_ID
                    else:
                        filtered[row, valid_indices[-1]] = PLACEHOLDER_TOKEN_ID
                continue
            accepted = row_ids[:num_draft_tokens]
            bonus = row_ids[num_draft_tokens]
            if not bool(
                ((accepted != PLACEHOLDER_TOKEN_ID) & (accepted < vocab_size)).all()
            ):
                continue
            if not bool((bonus != PLACEHOLDER_TOKEN_ID) and (bonus < vocab_size)):
                continue
            if legacy_filter_enabled or suppress_bonus:
                if filtered is None:
                    filtered = sampled_token_ids.clone()
                filtered[row, num_draft_tokens] = PLACEHOLDER_TOKEN_ID

        return sampled_token_ids if filtered is None else filtered

    def _xpu_clear_placeholder_only_replacement_suppression(
        self,
        sampler_output: SamplerOutput,
        scheduler_output: "SchedulerOutput",
    ) -> None:
        """Ignore replacement suppression for placeholder-only spec rows.

        DFlash schedules placeholder speculative IDs while the draft model owns
        the actual token proposal internally. Treating those rows as ordinary
        draft-token rows makes the XPU replacement-suppression recovery path
        discard the target-owned next token repeatedly, which can replay an
        already visible prefix. Keep suppression enabled for rows with concrete
        draft IDs.
        """
        if os.environ.get(
            "VLLM_XPU_SPEC_DECODE_KEEP_PLACEHOLDER_REPLACEMENT_SUPPRESSION",
            "",
        ).strip().lower() in ("1", "true", "yes", "on"):
            return
        mask = sampler_output.xpu_suppressed_replacement_mask
        if mask is None or not scheduler_output.scheduled_spec_decode_tokens:
            return
        if mask.ndim == 0:
            return

        rows_to_clear: list[int] = []
        rows = min(int(mask.numel()), len(self.input_batch.req_ids))
        for row in range(rows):
            req_id = self.input_batch.req_ids[row]
            spec_ids = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            if not spec_ids:
                continue
            if all(int(tok) == int(PLACEHOLDER_TOKEN_ID) for tok in spec_ids):
                rows_to_clear.append(row)

        if not rows_to_clear:
            return

        filtered = mask.clone()
        row_index = torch.tensor(
            rows_to_clear, dtype=torch.long, device=filtered.device
        )
        filtered[row_index] = False
        sampler_output.xpu_suppressed_replacement_mask = filtered

    @staticmethod
    def _xpu_spec_decode_replay_row_after_token_ids() -> set[int]:
        token_ids: set[int] = set()
        for token_id in (
            os.environ.get("VLLM_XPU_SPEC_DECODE_REPLAY_ROW_AFTER_TOKEN_IDS", "")
            .replace(";", ",")
            .split(",")
        ):
            token_id = token_id.strip()
            if not token_id:
                continue
            try:
                token_ids.add(int(token_id))
            except ValueError:
                continue
        return token_ids

    @staticmethod
    def _xpu_token_row_intersects(
        token_ids: Iterable[int],
        targets: set[int],
    ) -> bool:
        if not targets:
            return False
        try:
            return any(int(token_id) in targets for token_id in token_ids)
        except Exception:
            return False

    def _update_streaming_request(
        self, req_id: str, new_req_data: NewRequestData
    ) -> CachedRequestState:
        """Updates streaming session request from `scheduled_new_reqs`.

        Removes the request from InputBatch (if present), updates the cached
        state, and prepares it for re-addition to the batch.

        NOTE: prompt_token_ids includes intermediate output tokens - tokens
        previously generated but now are input context (part of the prompt).
        """
        self.input_batch.remove_request(req_id)
        req_state = self.requests[req_id]

        req_state.prompt_token_ids = new_req_data.prompt_token_ids
        req_state.mm_features = new_req_data.mm_features
        req_state.prompt_embeds = new_req_data.prompt_embeds
        req_state.sampling_params = new_req_data.sampling_params
        req_state.pooling_params = new_req_data.pooling_params
        self.late_interaction_runner.register_request(req_id, req_state.pooling_params)
        req_state.block_ids = new_req_data.block_ids
        req_state.num_computed_tokens = new_req_data.num_computed_tokens
        req_state.num_prompt_tokens = length_from_prompt_token_ids_or_embeds(
            req_state.prompt_token_ids, req_state.prompt_embeds
        )

        # Clear `output_token_ids` as previous output tokens are now part of
        # `prompt_token_ids`.
        req_state.output_token_ids.clear()

        if self.uses_mrope:
            self._init_mrope_positions(req_state)

        return req_state

    def _init_mrope_positions(self, req_state: CachedRequestState):
        model = self.get_model()
        assert supports_mrope(model), "M-RoPE support is not implemented."
        assert req_state.prompt_token_ids is not None, (
            "M-RoPE requires prompt_token_ids to be available."
        )
        mrope_model = cast(SupportsMRoPE, model)

        # `prompt_embeds` is a passthrough modality (no grid_thw), models'
        # M-RoPE code assumes per-feature grid info, so filter it out. The
        # prompt_embeds positions are treated as text positions for M-RoPE.
        mrope_features = [
            f for f in req_state.mm_features if f.modality != "prompt_embeds"
        ]
        req_state.mrope_positions, req_state.mrope_position_delta = (
            mrope_model.get_mrope_input_positions(
                req_state.prompt_token_ids,
                mrope_features,
            )
        )

    def _init_xdrope_positions(self, req_state: CachedRequestState):
        model = self.get_model()
        xdrope_model = cast(SupportsXDRoPE, model)
        assert req_state.prompt_token_ids is not None, (
            "XD-RoPE requires prompt_token_ids to be available."
        )
        assert supports_xdrope(model), "XD-RoPE support is not implemented."

        req_state.xdrope_positions = xdrope_model.get_xdrope_input_positions(
            req_state.prompt_token_ids,
            req_state.mm_features,
        )

    def _extract_mm_kwargs(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> BatchedTensorInputs:
        if not scheduler_output or not self.is_multimodal_raw_input_only_model:
            return {}

        mm_kwargs = list[tuple[str, MultiModalKwargsItem]]()
        for req in scheduler_output.scheduled_new_reqs:
            for feature in req.mm_features:
                if feature.data is not None:
                    mm_kwargs.append((feature.modality, feature.data))

        # Input all modalities at once
        mm_kwargs_combined: BatchedTensorInputs = {}
        for _, _, mm_kwargs_batch in group_and_batch_mm_kwargs(
            mm_kwargs,
            device=self.device,
            pin_memory=self.pin_memory,
        ):
            mm_kwargs_combined.update(mm_kwargs_batch)

        return mm_kwargs_combined

    def _dummy_mm_kwargs(self, num_seqs: int) -> BatchedTensorInputs:
        if not self.is_multimodal_raw_input_only_model:
            return {}

        mm_budget = self.mm_budget
        assert mm_budget is not None

        if not mm_budget.mm_max_toks_per_item:
            return {}  # No tower modalities (embed-only mode)

        dummy_modality = mm_budget.get_modality_with_max_tokens()
        return self._get_mm_dummy_batch(dummy_modality, num_seqs)

    def _get_cumsum_and_arange(
        self,
        num_tokens: np.ndarray,
        arange_out: np.ndarray,
        cumsum_dtype: np.dtype | None = None,
    ) -> np.ndarray:
        """Get the cumulative sum and batched arange of the given array.
        E.g., [2, 5, 3] -> [2, 7, 10], arange written to
        arange_out[:10] as [0, 1, 0, 1, 2, 3, 4, 0, 1, 2].
        Equivalent to but faster than:
        np.concatenate([np.arange(n) for n in num_tokens])
        """
        # Step 1. [2, 5, 3] -> [2, 7, 10]
        cu_num_tokens = np.cumsum(num_tokens, dtype=cumsum_dtype)
        total_num_tokens = cu_num_tokens[-1]
        # Step 2. [2, 7, 10] -> [0, 0, 2, 2, 2, 2, 2, 7, 7, 7]
        cumsums_offsets = np.repeat(cu_num_tokens - num_tokens, num_tokens)
        # Step 3. [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        np.subtract(
            self.arange_np[:total_num_tokens],
            cumsums_offsets,
            out=arange_out[:total_num_tokens],
        )

        return cu_num_tokens

    def _compute_prev_positions(self, num_reqs: int) -> None:
        """Build prev_positions mapping: current pos -> previous pos (-1 if new).

        Populates self.prev_positions.np[:num_reqs] with the mapping.
        """
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        prev_positions = self.prev_positions.np[:num_reqs]

        if not prev_req_id_to_index:
            prev_positions.fill(-1)
            return

        for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
            prev_positions[i] = prev_req_id_to_index.get(req_id, -1)

    def _prepare_input_ids(
        self,
        scheduler_output: "SchedulerOutput",
        num_reqs: int,
        total_num_scheduled_tokens: int,
        cu_num_tokens: np.ndarray,
    ) -> None:
        """Prepare the input IDs for the current batch.

        Carefully handles the `prev_sampled_token_ids` which can be cached
        from the previous engine iteration, in which case those tokens on the
        GPU need to be copied into the corresponding slots into input_ids.

        Uses self.prev_positions[:num_reqs] which maps current pos -> prev pos
        (-1 for new requests).
        """

        if self.input_batch.prev_sampled_token_ids is None:
            # Normal scheduling case
            self.input_ids.copy_to_gpu(total_num_scheduled_tokens)
            if self.enable_prompt_embeds:
                self.inputs_embeds.copy_to_gpu(total_num_scheduled_tokens)
                self.is_token_ids.copy_to_gpu(total_num_scheduled_tokens)
            return

        # Async scheduling case, where some decode requests from the previous
        # iteration won't have entries in input_ids_cpu and need to be copied
        # on the GPU from prev_sampled_token_ids.
        prev_positions = self.prev_positions.np[:num_reqs]
        scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        sample_flattened_indices: list[int] = []
        spec_flattened_indices: list[int] = []
        prev_draft_token_indices: list[int] = []
        prev_indices: list[int] = []
        common_indices_match = True
        max_flattened_index = -1
        total_num_spec_tokens = 0

        for cur_index in range(num_reqs):
            prev_index = prev_positions[cur_index]
            if prev_index < 0:
                continue
            prev_indices.append(prev_index)
            req_id = self.input_batch.req_ids[cur_index]
            # We need to compute the flattened input_ids index of the
            # last token in each common request.
            draft_len = len(scheduled_spec_tokens.get(req_id, ()))
            total_num_spec_tokens += draft_len
            flattened_index = cu_num_tokens[cur_index].item() - 1
            # example: cu_num_tokens = [2, 5, 8], draft_tokens = [1, 2, 2]
            # sample_flattened_indices = [0, 2, 5]
            # spec_flattened_indices = [1,   3, 4,    6, 7]
            sample_flattened_indices.append(flattened_index - draft_len)
            spec_flattened_indices.extend(
                range(flattened_index - draft_len + 1, flattened_index + 1)
            )
            start = prev_index * self.num_spec_tokens
            # prev_draft_token_indices is used to find which draft_tokens_id
            # should be copied to input_ids
            # example: prev draft_tokens_id [[1,2], [3,4], [5, 6]]
            # flatten draft_tokens_id [1,2,3,4,5,6]
            # draft_len of each request [1, 2, 1]
            # then prev_draft_token_indices is [0,   2, 3,   4]
            prev_draft_token_indices.extend(range(start, start + draft_len))
            common_indices_match &= prev_index == flattened_index
            max_flattened_index = max(max_flattened_index, flattened_index)

        num_common_tokens = len(sample_flattened_indices)
        total_without_spec = total_num_scheduled_tokens - total_num_spec_tokens
        if num_common_tokens < total_without_spec:
            # If not all requests are decodes from the last iteration,
            # we need to copy the input_ids_cpu to the GPU first.
            self.input_ids.copy_to_gpu(total_num_scheduled_tokens)
            if self.enable_prompt_embeds:
                self.inputs_embeds.copy_to_gpu(total_num_scheduled_tokens)
                self.is_token_ids.copy_to_gpu(total_num_scheduled_tokens)
        if num_common_tokens == 0:
            # No requests in common with the previous iteration
            # So input_ids.cpu will have all the input ids.
            return
        if common_indices_match and max_flattened_index == (num_common_tokens - 1):
            # Common-case optimization: the batch is unchanged
            # and no reordering happened.
            # The indices are both the same permutation of 0..N-1 so
            # we can copy directly using a single slice.
            self.input_ids.gpu[:num_common_tokens].copy_(
                self.input_batch.prev_sampled_token_ids[:num_common_tokens, 0],
                non_blocking=True,
            )
            if self.enable_prompt_embeds:
                self.is_token_ids.gpu[:num_common_tokens] = True
            if not spec_flattened_indices:
                return
        else:
            # Upload the index tensors asynchronously so the scatter can be
            # non-blocking.
            sampled_tokens_index_tensor = torch.tensor(
                sample_flattened_indices,
                dtype=torch.int64,
                pin_memory=self.pin_memory,
            ).to(self.device, non_blocking=True)
            prev_common_req_indices_tensor = torch.tensor(
                prev_indices, dtype=torch.int64, pin_memory=self.pin_memory
            ).to(self.device, non_blocking=True)
            self.input_ids.gpu.scatter_(
                dim=0,
                index=sampled_tokens_index_tensor,
                src=self.input_batch.prev_sampled_token_ids[
                    prev_common_req_indices_tensor, 0
                ],
            )

        # Scatter the draft tokens after the sampled tokens are scattered.
        if self._draft_token_ids is None or not spec_flattened_indices:
            return

        assert isinstance(self._draft_token_ids, torch.Tensor)
        draft_tokens_index_tensor = torch.tensor(
            spec_flattened_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)
        prev_draft_token_indices_tensor = torch.tensor(
            prev_draft_token_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)

        # because input_ids dtype is torch.int32,
        # so convert draft_token_ids to torch.int32 here.
        draft_token_ids = self._draft_token_ids.to(dtype=torch.int32)

        self.input_ids.gpu.scatter_(
            dim=0,
            index=draft_tokens_index_tensor,
            src=draft_token_ids.flatten()[prev_draft_token_indices_tensor],
        )

    def _get_encoder_seq_lens(
        self,
        num_scheduled_tokens: dict[str, int],
        kv_cache_spec: KVCacheSpec,
        num_reqs: int,
        for_cudagraph_capture: bool = False,
    ) -> tuple[torch.Tensor | None, np.ndarray | None]:
        if not isinstance(kv_cache_spec, CrossAttentionSpec):
            return None, None

        # Zero out buffer for padding requests that are not actually scheduled (CGs)
        self.encoder_seq_lens.np[:num_reqs] = 0

        # Build encoder_seq_lens array mapping request indices to
        # encoder lengths for inputs scheduled in this batch
        for req_id in num_scheduled_tokens:
            req_index = self.input_batch.req_id_to_index[req_id]
            req_state = self.requests[req_id]
            if req_state.mm_features is None:
                self.encoder_seq_lens.np[req_index] = 0
                continue

            # Get the total number of encoder input tokens for running encoder requests
            # whether encoding is finished or not so that cross-attention knows how
            # many encoder tokens to attend to.
            encoder_input_tokens = sum(
                feature.mm_position.length for feature in req_state.mm_features
            )
            self.encoder_seq_lens.np[req_index] = encoder_input_tokens
        if for_cudagraph_capture:
            # During CUDA graph capture, we need to use realistic encoder lengths
            # so that max_seqlen_k is captured with the correct value.
            max_encoder_len = getattr(
                self.model_config.hf_config,
                "max_source_positions",
                self.max_encoder_len,
            )
            self.encoder_seq_lens.np[:num_reqs] = max_encoder_len

        self.encoder_seq_lens.copy_to_gpu(num_reqs)
        encoder_seq_lens = self.encoder_seq_lens.gpu[:num_reqs]
        encoder_seq_lens_cpu = self.encoder_seq_lens.np[:num_reqs]

        return encoder_seq_lens, encoder_seq_lens_cpu

    def _prepare_inputs(
        self,
        scheduler_output: "SchedulerOutput",
        num_scheduled_tokens: np.ndarray,
    ) -> tuple[
        torch.Tensor,
        SpecDecodeMetadata | None,
    ]:
        """
        :return: tuple[
            logits_indices, spec_decode_metadata,
        ]
        """
        total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        assert total_num_scheduled_tokens > 0
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0

        # OPTIMIZATION: Start copying the block table first.
        # This way, we can overlap the copy with the following CPU operations.
        self.input_batch.block_table.commit_block_table(num_reqs)

        # Get request indices.
        # E.g., [2, 5, 3] -> [0, 0, 1, 1, 1, 1, 1, 2, 2, 2]
        req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)

        # cu_num_tokens: [2, 5, 3] -> [2, 7, 10]
        # self.query_pos.np[:10]: [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        cu_num_tokens = self._get_cumsum_and_arange(
            num_scheduled_tokens, self.query_pos.np
        )

        # Get positions.
        positions_np = (
            self.input_batch.num_computed_tokens_cpu[req_indices]
            + self.query_pos.np[: cu_num_tokens[-1]]
        )

        # Calculate M-RoPE positions.
        # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
        if self.uses_mrope:
            self._calc_mrope_positions(scheduler_output)

        # Calculate XD-RoPE positions.
        # Only relevant for models using XD-RoPE (e.g, HunYuan-VL)
        if self.uses_xdrope_dim > 0:
            self._calc_xdrope_positions(scheduler_output)

        # Get token indices.
        # E.g., [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        # -> [0, 1, M, M + 1, M + 2, M + 3, M + 4, 2 * M, 2 * M + 1, 2 * M + 2]
        # where M is the max_model_len.
        token_indices = (
            positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
        )
        token_indices_tensor = torch.from_numpy(token_indices)

        # NOTE(woosuk): We use torch.index_select instead of np.take here
        # because torch.index_select is much faster than np.take for large
        # tensors.
        torch.index_select(
            self.input_batch.token_ids_cpu_tensor.flatten(),
            0,
            token_indices_tensor,
            out=self.input_ids.cpu[:total_num_scheduled_tokens],
        )
        if self.enable_prompt_embeds:
            is_token_ids = self.input_batch.is_token_ids_tensor.flatten()
            torch.index_select(
                is_token_ids,
                0,
                token_indices_tensor,
                out=self.is_token_ids.cpu[:total_num_scheduled_tokens],
            )

        # Because we did not pre-allocate a massive prompt_embeds CPU tensor on
        # the InputBatch, we need to fill in the prompt embeds into the expected
        # spots in the GpuModelRunner's pre-allocated prompt_embeds tensor.
        if self.input_batch.req_prompt_embeds:
            output_idx = 0
            for req_idx in range(num_reqs):
                num_sched = num_scheduled_tokens[req_idx]

                # Skip if this request doesn't have embeddings
                if req_idx not in self.input_batch.req_prompt_embeds:
                    output_idx += num_sched
                    continue

                # Skip if no tokens scheduled
                if num_sched <= 0:
                    output_idx += num_sched
                    continue

                req_embeds = self.input_batch.req_prompt_embeds[req_idx]
                start_pos = self.input_batch.num_computed_tokens_cpu[req_idx]

                # Skip if trying to read beyond available embeddings
                if start_pos >= req_embeds.shape[0]:
                    output_idx += num_sched
                    continue

                # Copy available embeddings
                end_pos = start_pos + num_sched
                actual_end = min(end_pos, req_embeds.shape[0])
                actual_num_sched = actual_end - start_pos

                if actual_num_sched > 0:
                    self.inputs_embeds.cpu[
                        output_idx : output_idx + actual_num_sched
                    ].copy_(req_embeds[start_pos:actual_end])

                output_idx += num_sched

        # Prepare the attention metadata.
        self.query_start_loc.np[0] = 0
        self.query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens
        # Note: pad query_start_loc to be non-decreasing, as kernels
        # like FlashAttention requires that
        self.query_start_loc.np[num_reqs + 1 :].fill(cu_num_tokens[-1])
        self.query_start_loc.copy_to_gpu()
        query_start_loc = self.query_start_loc.gpu[: num_reqs + 1]

        # Compute optimistic seq_lens (assumes all draft tokens from previous
        # iteration accepted). Store in optimistic_seq_lens_cpu for use by
        # _build_attention_metadata (max_seq_len) and discard_request_mask.
        # seq_lens (GPU) will be computed later using the same optimistic values.
        torch.add(
            self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs],
            torch.from_numpy(num_scheduled_tokens),
            out=self.optimistic_seq_lens_cpu[:num_reqs],
        )
        self.optimistic_seq_lens_cpu[num_reqs:].fill_(0)

        # Build prev_positions mapping: current pos -> prev pos (-1 if new).
        # Used for gathering from previous iteration's GPU tensors.
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        self._compute_prev_positions(num_reqs)

        num_tokens = [self.requests[r].num_tokens for r in self.input_batch.req_ids]
        num_tokens_np = np.array(num_tokens, dtype=np.int32)

        # Record which requests should not be sampled,
        # so that we could clear the sampled tokens before returning
        self.discard_request_mask.np[:num_reqs] = (
            self.optimistic_seq_lens_cpu[:num_reqs].numpy() < num_tokens_np
        )
        self.discard_request_mask.copy_to_gpu(num_reqs)

        # Sync num_accepted_tokens from CPU (set by
        # _update_states_after_model_execute for hybrid models).
        if self.num_accepted_tokens_event is not None:
            self.num_accepted_tokens_event.synchronize()
            # Async mode: condense() reordered indices, use prev_positions mapping
            if self.use_async_scheduling and prev_req_id_to_index:
                prev_idx = self.prev_positions.np[:num_reqs]
                new_mask = prev_idx < 0
                self.num_accepted_tokens.np[:num_reqs] = (
                    self.input_batch.num_accepted_tokens_cpu[
                        np.where(new_mask, 0, prev_idx)
                    ]
                )
                self.num_accepted_tokens.np[:num_reqs][new_mask] = 1
                self.input_batch.num_accepted_tokens_cpu[:num_reqs] = (
                    self.num_accepted_tokens.np[:num_reqs]
                )
            else:
                # Non-async mode: use values directly
                self.num_accepted_tokens.np[:num_reqs] = (
                    self.input_batch.num_accepted_tokens_cpu[:num_reqs]
                )
            self.num_accepted_tokens.np[num_reqs:].fill(1)
            self.num_accepted_tokens.copy_to_gpu()
        else:
            self.num_accepted_tokens.np.fill(1)
            self.num_accepted_tokens.gpu.fill_(1)

        # Update num_computed_tokens on GPU. In async spec decode,
        # CPU values are optimistic (all drafts accepted). The kernel
        # corrects on GPU using the previous step's
        # valid_sampled_token_count_gpu. Otherwise, just copy from CPU.
        if (
            self.use_async_spec_decode
            and self.valid_sampled_token_count_gpu is not None
            and prev_req_id_to_index
        ):
            self.prev_positions.copy_to_gpu(num_reqs)
            self.prev_num_draft_tokens.copy_to_gpu()
            cpu_values = self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs].to(
                device=self.device, non_blocking=True
            )
            update_num_computed_tokens_for_batch_change(
                self.num_computed_tokens,
                self.num_accepted_tokens.gpu[:num_reqs],
                self.prev_positions.gpu[:num_reqs],
                self.valid_sampled_token_count_gpu,
                self.prev_num_draft_tokens.gpu,
                cpu_values,
            )
        else:
            self.num_computed_tokens[:num_reqs].copy_(
                self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs],
                non_blocking=True,
            )

        self.req_indices.np[:total_num_scheduled_tokens] = req_indices
        self.req_indices.copy_to_gpu(total_num_scheduled_tokens)
        req_indices_gpu = self.req_indices.gpu[:total_num_scheduled_tokens]

        self.query_pos.copy_to_gpu(total_num_scheduled_tokens)
        self.num_scheduled_tokens.np[:num_reqs] = num_scheduled_tokens
        self.num_scheduled_tokens.copy_to_gpu(num_reqs)
        num_scheduled_tokens_gpu = self.num_scheduled_tokens.gpu[:num_reqs]
        self.positions[:total_num_scheduled_tokens] = (
            self.num_computed_tokens[req_indices_gpu].to(torch.int64)
            + self.query_pos.gpu[:total_num_scheduled_tokens]
        )
        self.seq_lens[:num_reqs] = (
            self.num_computed_tokens[:num_reqs] + num_scheduled_tokens_gpu
        )
        self.seq_lens[num_reqs:].fill_(0)

        self.input_batch.block_table.compute_slot_mapping(
            num_reqs,
            self.query_start_loc.gpu[: num_reqs + 1],
            self.positions[:total_num_scheduled_tokens],
        )
        tree_parents = scheduler_output.scheduled_spec_decode_parents
        tree_depths = scheduler_output.scheduled_spec_decode_depths
        if tree_parents is not None or tree_depths is not None:
            if tree_parents is None or tree_depths is None:
                raise ValueError(
                    "DDTree parent and depth metadata must travel together"
                )
            for req_id, parents in tree_parents.items():
                depths = tree_depths.get(req_id)
                if depths is None:
                    raise ValueError(f"Missing DDTree depths for request {req_id}")
                req_index = self.input_batch.req_id_to_index[req_id]
                start = 0 if req_index == 0 else int(cu_num_tokens[req_index - 1])
                end = int(cu_num_tokens[req_index])
                if len(parents) != end - start or len(depths) != end - start:
                    raise ValueError(
                        f"DDTree topology length mismatch for request {req_id}: "
                        f"scheduled={end - start}, parents={len(parents)}, "
                        f"depths={len(depths)}"
                    )
                self.query_pos.np[start:end] = depths
                # M-RoPE/XD-RoPE positions were populated above as a flat
                # sequential speculative list. DDTree nodes instead share the
                # logical position of their tree depth. Remap the precomputed
                # position columns while retaining unique physical KV slots.
                depth_indices = np.asarray(depths, dtype=np.intp)
                if self.uses_mrope:
                    sequential = self.mrope_positions.np[:, start:end].copy()
                    self.mrope_positions.np[:, start:end] = sequential[
                        :, depth_indices
                    ]
                elif self.uses_xdrope_dim > 0:
                    sequential = self.xdrope_positions.np[:, start:end].copy()
                    self.xdrope_positions.np[:, start:end] = sequential[
                        :, depth_indices
                    ]
            self.query_pos.copy_to_gpu(total_num_scheduled_tokens)
            for req_id in tree_parents:
                req_index = self.input_batch.req_id_to_index[req_id]
                start = 0 if req_index == 0 else int(cu_num_tokens[req_index - 1])
                end = int(cu_num_tokens[req_index])
                self.positions[start:end] = (
                    self.num_computed_tokens[req_index].to(torch.int64)
                    + self.query_pos.gpu[start:end]
                )
        if self._xpu_cow_worker_trace_enabled():
            self._trace_xpu_cow_worker_event(
                stage="after_prepare_positions",
                scheduler_output=scheduler_output,
                extra={
                    "num_reqs": int(num_reqs),
                    "total_num_scheduled_tokens": int(total_num_scheduled_tokens),
                    "num_scheduled_tokens_head": self._cow_worker_array_head(
                        num_scheduled_tokens[:num_reqs]
                    ),
                    "req_indices_head": self._cow_worker_array_head(
                        req_indices[:total_num_scheduled_tokens]
                    ),
                    "query_pos_head": self._cow_worker_array_head(
                        self.query_pos.np[:total_num_scheduled_tokens]
                    ),
                    "num_computed_tokens_gpu_head": (
                        self._cow_worker_tensor_head(
                            self.num_computed_tokens[:num_reqs]
                        )
                    ),
                    "positions_head": self._cow_worker_tensor_head(
                        self.positions[:total_num_scheduled_tokens]
                    ),
                    "seq_lens_head": self._cow_worker_tensor_head(
                        self.seq_lens[:num_reqs]
                    ),
                    "prev_positions_head": self._cow_worker_array_head(
                        self.prev_positions.np[:num_reqs]
                    ),
                    "prev_num_draft_tokens_head": (
                        self._cow_worker_array_head(
                            self.prev_num_draft_tokens.np[:num_reqs]
                        )
                    ),
                    "request_windows": (
                        self._cow_worker_prepare_request_windows(
                            scheduler_output=scheduler_output,
                            num_reqs=num_reqs,
                            num_scheduled_tokens=num_scheduled_tokens,
                            cu_num_tokens=cu_num_tokens,
                            req_indices=req_indices,
                        )
                    ),
                },
            )

        # Copy the tensors to the GPU.
        self._prepare_input_ids(
            scheduler_output,
            num_reqs,
            total_num_scheduled_tokens,
            cu_num_tokens,
        )

        if self.uses_mrope:
            # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
            self.mrope_positions.gpu[:, :total_num_scheduled_tokens].copy_(
                self.mrope_positions.cpu[:, :total_num_scheduled_tokens],
                non_blocking=True,
            )
        elif self.uses_xdrope_dim > 0:
            # Only relevant for models using XD-RoPE (e.g, HunYuan-VL)
            self.xdrope_positions.gpu[:, :total_num_scheduled_tokens].copy_(
                self.xdrope_positions.cpu[:, :total_num_scheduled_tokens],
                non_blocking=True,
            )
        if self.use_async_spec_decode and (self.uses_mrope or self.uses_xdrope_dim > 0):
            drift = self.num_computed_tokens[req_indices_gpu].to(
                torch.int64
            ) - self.input_batch.num_computed_tokens_cpu_tensor[req_indices].to(
                device=self.device, dtype=torch.int64, non_blocking=True
            )
            target = self.mrope_positions if self.uses_mrope else self.xdrope_positions
            target.gpu[:, :total_num_scheduled_tokens] += drift

        use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
        if not use_spec_decode:
            # NOTE(woosuk): Due to chunked prefills, the batch may contain
            # partial requests. While we should not sample any token
            # from these partial requests, we do so for simplicity.
            # We will ignore the sampled tokens from the partial requests.
            # TODO: Support prompt logprobs.
            logits_indices = query_start_loc[1:] - 1
            spec_decode_metadata = None
            num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)
            # Hybrid/GDN metadata builders are still given speculative
            # bookkeeping when speculative decoding is configured so they can
            # promote accepted state after a fully accepted draft. Clear the
            # per-row draft lengths on non-spec steps; otherwise stale draft
            # counts from the previous step can make a normal decode row enter
            # the serial speculative GDN path.
            self.num_decode_draft_tokens.np[:num_reqs].fill(-1)
            self.num_decode_draft_tokens.np[num_reqs:].fill(-1)
            self.num_decode_draft_tokens.copy_to_gpu()
        else:
            # Get the number of draft tokens for each request.
            # Iterate over the dictionary rather than all requests since not all
            # requests have draft tokens.
            num_draft_tokens = np.zeros(num_reqs, dtype=np.int32)
            # For chunked prefills, use -1 as mask rather than 0, as guided
            # decoding may rollback speculative tokens.
            num_decode_draft_tokens = np.full(num_reqs, -1, dtype=np.int32)
            for (
                req_id,
                draft_token_ids,
            ) in scheduler_output.scheduled_spec_decode_tokens.items():
                req_idx = self.input_batch.req_id_to_index[req_id]
                draft_len = len(draft_token_ids)
                num_draft_tokens[req_idx] = draft_len
                if (
                    self.input_batch.num_computed_tokens_cpu[req_idx]
                    >= self.input_batch.num_prompt_tokens[req_idx]
                ):
                    num_decode_draft_tokens[req_idx] = draft_len
            spec_decode_metadata = self._calc_spec_decode_metadata(
                num_draft_tokens,
                cu_num_tokens,
                scheduler_output.scheduled_spec_decode_parents,
                scheduler_output.scheduled_spec_decode_depths,
            )
            logits_indices = spec_decode_metadata.logits_indices
            num_sampled_tokens = num_draft_tokens + 1
            # For DECODE only cuda graph of some attention backends (e.g., GDN).
            self.num_decode_draft_tokens.np[:num_reqs] = num_decode_draft_tokens
            self.num_decode_draft_tokens.np[num_reqs:].fill(-1)
            self.num_decode_draft_tokens.copy_to_gpu()

        # Hot-Swap lora model
        if self.lora_config:
            assert (
                np.sum(num_sampled_tokens)
                <= self.vllm_config.scheduler_config.max_num_batched_tokens
            )
            self.set_active_loras(
                self.input_batch, num_scheduled_tokens, num_sampled_tokens
            )

        return (
            logits_indices,
            spec_decode_metadata,
        )

    def _xpu_cow_worker_trace_enabled(self) -> bool:
        if not self.xpu_cow_worker_trace_file:
            return False
        if (
            self.xpu_cow_worker_trace_max_lines > 0
            and self.xpu_cow_worker_trace_lines >= self.xpu_cow_worker_trace_max_lines
        ):
            return False
        if self.xpu_cow_worker_trace_rank not in ("", "*", "all"):
            if str(self.tp_rank) != self.xpu_cow_worker_trace_rank:
                return False
        return True

    def _cow_worker_tensor_head(
        self, tensor: torch.Tensor | None, limit: int = 64
    ) -> dict[str, Any] | None:
        if tensor is None:
            return None
        try:
            detached = tensor.detach()
            flat = detached.reshape(-1)
            return {
                "shape": list(detached.shape),
                "dtype": str(detached.dtype),
                "device": str(detached.device),
                "head": flat[:limit].to("cpu").tolist(),
            }
        except Exception as exc:
            return {"error": repr(exc)}

    def _cow_worker_tensor_slice(
        self,
        tensor: torch.Tensor | None,
        start: int,
        end: int,
        limit: int = 64,
    ) -> dict[str, Any] | None:
        if tensor is None:
            return None
        try:
            start = max(0, int(start))
            end = max(start, int(end))
            captured_end = min(end, start + int(limit))
            detached = tensor[start:captured_end].detach()
            flat = detached.reshape(-1)
            return {
                "start": start,
                "end": end,
                "captured_end": captured_end,
                "shape": list(detached.shape),
                "dtype": str(detached.dtype),
                "device": str(detached.device),
                "head": flat.to("cpu").tolist(),
            }
        except Exception as exc:
            return {"error": repr(exc), "start": start, "end": end}

    def _cow_worker_array_head(self, array: Any, limit: int = 64) -> dict[str, Any]:
        try:
            np_array = np.asarray(array)
            flat = np_array.reshape(-1)
            return {
                "shape": list(np_array.shape),
                "dtype": str(np_array.dtype),
                "head": flat[:limit].tolist(),
            }
        except Exception as exc:
            return {"error": repr(exc)}

    def _cow_worker_request_record(
        self, req_state: CachedRequestState | None
    ) -> dict[str, Any] | None:
        if req_state is None:
            return None
        try:
            return {
                "req_id": req_state.req_id,
                "num_prompt_tokens": int(req_state.num_prompt_tokens),
                "num_output_tokens": len(req_state.output_token_ids),
                "num_tokens": int(req_state.num_tokens),
                "num_computed_tokens": int(req_state.num_computed_tokens),
                "prev_num_draft_len": int(req_state.prev_num_draft_len),
                "block_ids_lens": [len(block_ids) for block_ids in req_state.block_ids],
                "block_ids_head": [
                    list(block_ids[:8]) for block_ids in req_state.block_ids
                ],
                "output_token_ids_tail": req_state.output_token_ids[-16:],
            }
        except Exception as exc:
            return {"error": repr(exc)}

    def _cow_worker_input_row_record(
        self, req_index: int | None, token_window: int = 16
    ) -> dict[str, Any] | None:
        if req_index is None:
            return None
        try:
            record: dict[str, Any] = {
                "req_index": int(req_index),
                "req_id": self.input_batch.req_ids[req_index],
                "num_prompt_tokens": int(self.input_batch.num_prompt_tokens[req_index]),
                "num_tokens_no_spec": int(
                    self.input_batch.num_tokens_no_spec[req_index]
                ),
                "num_computed_tokens_cpu": int(
                    self.input_batch.num_computed_tokens_cpu[req_index]
                ),
                "num_accepted_tokens_cpu": int(
                    self.input_batch.num_accepted_tokens_cpu[req_index]
                ),
                "spec_token_ids_head": list(
                    self.input_batch.spec_token_ids[req_index][:16]
                ),
            }
            center = record["num_tokens_no_spec"]
            window_start = max(0, int(center) - token_window)
            window_end = min(self.max_model_len, int(center) + token_window)
            record["token_ids_window_start"] = int(window_start)
            record["token_ids_window"] = self.input_batch.token_ids_cpu[
                req_index, window_start:window_end
            ].tolist()

            block_rows: list[dict[str, Any]] = []
            for group_index, table in enumerate(
                self.input_batch.block_table.block_tables
            ):
                num_blocks = int(table.num_blocks_per_row[req_index])
                block_rows.append(
                    {
                        "group": int(group_index),
                        "num_blocks": num_blocks,
                        "head": table.block_table.np[
                            req_index, : min(num_blocks, 16)
                        ].tolist(),
                    }
                )
            record["block_table_rows"] = block_rows
            return record
        except Exception as exc:
            return {"error": repr(exc), "req_index": req_index}

    def _cow_worker_prepare_request_windows(
        self,
        *,
        scheduler_output: "SchedulerOutput",
        num_reqs: int,
        num_scheduled_tokens: np.ndarray,
        cu_num_tokens: np.ndarray,
        req_indices: np.ndarray,
        max_reqs: int = 16,
        max_tokens_per_req: int = 32,
        token_window: int = 8,
    ) -> list[dict[str, Any]]:
        windows: list[dict[str, Any]] = []
        scheduler_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        try:
            capped_reqs = min(int(num_reqs), int(max_reqs))
            for req_index in range(capped_reqs):
                req_id = self.input_batch.req_ids[req_index]
                scheduled_count = int(num_scheduled_tokens[req_index])
                batch_start = 0 if req_index == 0 else int(cu_num_tokens[req_index - 1])
                batch_end = int(cu_num_tokens[req_index])
                captured_end = min(batch_end, batch_start + max_tokens_per_req)

                scheduled_spec = scheduler_spec_tokens.get(req_id, ())
                num_tokens_no_spec = int(self.input_batch.num_tokens_no_spec[req_index])
                spec_write_start = num_tokens_no_spec if scheduled_spec else None
                spec_write_end = (
                    num_tokens_no_spec + len(scheduled_spec) if scheduled_spec else None
                )

                token_window_start = max(
                    0,
                    num_tokens_no_spec - int(token_window),
                )
                token_window_end = min(
                    self.max_model_len,
                    num_tokens_no_spec
                    + max(len(scheduled_spec), 1)
                    + int(token_window),
                )

                positions_cpu: list[int] = []
                try:
                    positions_cpu = [
                        int(pos)
                        for pos in self.positions[batch_start:captured_end]
                        .detach()
                        .to("cpu")
                        .tolist()
                    ]
                except Exception:
                    positions_cpu = []

                token_ids_at_positions: list[dict[str, Any]] = []
                for pos in positions_cpu:
                    item: dict[str, Any] = {"position": pos}
                    if 0 <= pos < self.max_model_len:
                        item["token_id"] = int(
                            self.input_batch.token_ids_cpu[req_index, pos]
                        )
                    else:
                        item["token_id"] = None
                    token_ids_at_positions.append(item)

                block_and_slot_windows: list[dict[str, Any]] = []
                for group_index, table in enumerate(
                    self.input_batch.block_table.block_tables
                ):
                    num_blocks = int(table.num_blocks_per_row[req_index])
                    block_tail_start = max(0, num_blocks - 8)
                    block_and_slot_windows.append(
                        {
                            "group": int(group_index),
                            "block_size": int(table.block_size),
                            "num_blocks": num_blocks,
                            "block_tail_start": int(block_tail_start),
                            "block_tail": table.block_table.np[
                                req_index, block_tail_start:num_blocks
                            ].tolist(),
                            "slot_mapping": self._cow_worker_tensor_slice(
                                table.slot_mapping.gpu,
                                batch_start,
                                batch_end,
                                max_tokens_per_req,
                            ),
                        }
                    )

                windows.append(
                    {
                        "req_index": int(req_index),
                        "req_id": req_id,
                        "batch_token_offset_start": int(batch_start),
                        "batch_token_offset_end": int(batch_end),
                        "batch_token_offset_captured_end": int(captured_end),
                        "num_scheduled_tokens": scheduled_count,
                        "scheduled_spec_len": int(len(scheduled_spec)),
                        "scheduled_spec_head": list(scheduled_spec[:16]),
                        "num_prompt_tokens": int(
                            self.input_batch.num_prompt_tokens[req_index]
                        ),
                        "num_computed_tokens_cpu": int(
                            self.input_batch.num_computed_tokens_cpu[req_index]
                        ),
                        "num_tokens_no_spec": num_tokens_no_spec,
                        "prev_num_draft_len": int(
                            self.requests[req_id].prev_num_draft_len
                        )
                        if req_id in self.requests
                        else None,
                        "spec_write_start": spec_write_start,
                        "spec_write_end": spec_write_end,
                        "token_window_start": int(token_window_start),
                        "token_window": self.input_batch.token_ids_cpu[
                            req_index, token_window_start:token_window_end
                        ].tolist(),
                        "req_indices": np.asarray(
                            req_indices[batch_start:captured_end]
                        ).tolist(),
                        "query_pos": np.asarray(
                            self.query_pos.np[batch_start:captured_end]
                        ).tolist(),
                        "positions": self._cow_worker_tensor_slice(
                            self.positions,
                            batch_start,
                            batch_end,
                            max_tokens_per_req,
                        ),
                        "token_ids_at_positions": token_ids_at_positions,
                        "block_and_slot_windows": block_and_slot_windows,
                    }
                )
        except Exception as exc:
            windows.append({"error": repr(exc)})
        return windows

    def _trace_xpu_cow_worker_event(
        self,
        *,
        stage: str,
        scheduler_output: "SchedulerOutput",
        req_id: str | None = None,
        req_state: CachedRequestState | None = None,
        req_index: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self._xpu_cow_worker_trace_enabled():
            return

        scheduler_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        record: dict[str, Any] = {
            "ts": time.time(),
            "pid": os.getpid(),
            "tp_rank": self.tp_rank,
            "dcp_rank": self.dcp_rank,
            "device": str(self.device),
            "stage": stage,
            "req_id": req_id,
            "request": self._cow_worker_request_record(req_state),
            "input_row": self._cow_worker_input_row_record(req_index),
            "scheduler": {
                "total_num_scheduled_tokens": int(
                    scheduler_output.total_num_scheduled_tokens
                ),
                "num_scheduled_tokens": {
                    sched_req_id: int(count)
                    for sched_req_id, count in scheduler_output.num_scheduled_tokens.items()
                },
                "scheduled_spec_decode_tokens": {
                    sched_req_id: {
                        "len": len(tokens),
                        "head": list(tokens[:16]),
                    }
                    for sched_req_id, tokens in scheduler_spec_tokens.items()
                },
            },
        }
        if extra:
            record["extra"] = extra
            num_reqs = extra.get("num_reqs")
            if isinstance(num_reqs, int):
                record["input_batch_rows"] = [
                    self._cow_worker_input_row_record(i)
                    for i in range(min(num_reqs, 16))
                ]

        try:
            with open(self.xpu_cow_worker_trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.xpu_cow_worker_trace_lines += 1
        except Exception:
            logger.exception("Failed to write XPU COW worker trace record")

    def _trace_xpu_model_inputs(
        self,
        *,
        scheduler_output: "SchedulerOutput",
        num_scheduled_tokens_np: np.ndarray,
        batch_desc: BatchDescriptor,
        cudagraph_mode: CUDAGraphMode,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
        logits_indices: torch.Tensor,
        slot_mappings_by_group: dict[int, torch.Tensor] | None,
        num_tokens_unpadded: int,
        num_tokens_padded: int,
        num_reqs: int,
        use_spec_decode: bool,
        skip_compiled: bool,
    ) -> None:
        if not self.xpu_model_input_trace_file:
            return
        if (
            self.xpu_model_input_trace_max_lines > 0
            and self.xpu_model_input_trace_lines >= self.xpu_model_input_trace_max_lines
        ):
            return
        if self.xpu_model_input_trace_rank not in ("", "*", "all"):
            if str(self.tp_rank) != self.xpu_model_input_trace_rank:
                return

        def tensor_head(
            tensor: torch.Tensor | None, limit: int = 64
        ) -> dict[str, Any] | None:
            if tensor is None:
                return None
            try:
                try:
                    limit = int(
                        os.environ.get(
                            "VLLM_XPU_MODEL_INPUT_TRACE_TENSOR_LIMIT",
                            str(limit),
                        )
                        or limit
                    )
                except ValueError:
                    pass
                limit = max(0, limit)
                detached = tensor.detach()
                flat = detached.reshape(-1)
                return {
                    "shape": list(detached.shape),
                    "dtype": str(detached.dtype),
                    "device": str(detached.device),
                    "head": flat[:limit].to("cpu").tolist(),
                    "tail": flat[-limit:].to("cpu").tolist() if limit else [],
                }
            except Exception as exc:
                return {"error": repr(exc)}

        def array_head(array: np.ndarray, limit: int = 64) -> dict[str, Any]:
            flat = array.reshape(-1)
            return {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "head": flat[:limit].tolist(),
            }

        def block_table_head(
            table: Any,
            group_index: int,
            num_reqs: int,
            limit: int = 64,
        ) -> dict[str, Any]:
            record: dict[str, Any] = {
                "group": group_index,
                "type": type(table).__name__,
            }
            if torch.is_tensor(table):
                tensor_record = tensor_head(table[:num_reqs], limit=limit)
                if tensor_record is not None:
                    record["tensor"] = tensor_record
                return record

            try:
                num_blocks = getattr(table, "num_blocks_per_row", None)
                if num_blocks is not None:
                    record["num_blocks_per_row"] = array_head(
                        np.asarray(num_blocks[:num_reqs]), limit=limit
                    )
            except Exception as exc:
                record["num_blocks_per_row_error"] = repr(exc)

            accessors = (
                ("cpu", "get_cpu_tensor", False),
                ("numpy", "get_numpy_array", False),
                ("device", "get_device_tensor", True),
                ("gpu", "get_gpu_tensor", True),
            )
            for label, accessor_name, needs_num_reqs in accessors:
                accessor = getattr(table, accessor_name, None)
                if accessor is None:
                    continue
                try:
                    value = accessor(num_reqs) if needs_num_reqs else accessor()
                    if torch.is_tensor(value):
                        record[label] = tensor_head(value[:num_reqs], limit=limit)
                    else:
                        record[label] = array_head(
                            np.asarray(value[:num_reqs]), limit=limit
                        )
                except Exception as exc:
                    record[f"{label}_error"] = repr(exc)
            return record

        def call_bool(obj: Any, name: str) -> bool | str | None:
            method = getattr(obj, name, None)
            if method is None:
                return None
            try:
                return bool(method())
            except Exception as exc:
                return f"error:{exc!r}"

        def spec_config_record() -> dict[str, Any] | None:
            spec_config = self.speculative_config
            if spec_config is None:
                return None
            return {
                "method": getattr(spec_config, "method", None),
                "num_speculative_tokens": getattr(
                    spec_config, "num_speculative_tokens", None
                ),
                "draft_model_config_present": getattr(
                    spec_config, "draft_model_config", None
                )
                is not None,
                "uses_draft_model": call_bool(spec_config, "uses_draft_model"),
                "use_ngram_gpu": call_bool(spec_config, "use_ngram_gpu"),
                "use_eagle": call_bool(spec_config, "use_eagle"),
                "use_dflash": call_bool(spec_config, "use_dflash"),
                "uses_extract_hidden_states": call_bool(
                    spec_config, "uses_extract_hidden_states"
                ),
                "enforce_eager": getattr(spec_config, "enforce_eager", None),
            }

        def cache_config_record() -> dict[str, Any]:
            record: dict[str, Any] = {
                "cache_dtype": getattr(self.cache_config, "cache_dtype", None),
                "kv_cache_dtype": str(self.kv_cache_dtype),
                "configured_block_size": getattr(self.cache_config, "block_size", None),
            }
            kv_cache_config = getattr(self, "kv_cache_config", None)
            if kv_cache_config is None:
                return record
            groups = getattr(kv_cache_config, "kv_cache_groups", []) or []
            record["num_kv_cache_groups"] = len(groups)
            group_records: list[dict[str, Any]] = []
            for group_index, group in enumerate(groups):
                group_record: dict[str, Any] = {"group": group_index}
                spec = getattr(group, "kv_cache_spec", None)
                if spec is not None:
                    group_record["spec_type"] = type(spec).__name__
                    for attr in (
                        "block_size",
                        "num_speculative_blocks",
                        "sliding_window",
                    ):
                        if hasattr(spec, attr):
                            try:
                                group_record[attr] = getattr(spec, attr)
                            except Exception as exc:
                                group_record[f"{attr}_error"] = repr(exc)
                group_records.append(group_record)
            record["groups"] = group_records
            return record

        def request_state_records(req_ids: list[str]) -> list[dict[str, Any]]:
            records: list[dict[str, Any]] = []
            for req_id in req_ids:
                state = self.requests.get(req_id)
                if state is None:
                    records.append({"req_id": req_id, "missing": True})
                    continue
                records.append(
                    {
                        "req_id": req_id,
                        "num_prompt_tokens": int(state.num_prompt_tokens),
                        "num_output_tokens": len(state.output_token_ids),
                        "num_tokens": int(state.num_tokens),
                        "num_computed_tokens": int(state.num_computed_tokens),
                        "prev_num_draft_len": int(state.prev_num_draft_len),
                        "block_ids_lens": [
                            len(block_ids) for block_ids in state.block_ids
                        ],
                        "block_ids_head": [
                            list(block_ids[:8]) for block_ids in state.block_ids
                        ],
                        "output_token_ids_head": state.output_token_ids[-16:],
                    }
                )
            return records

        block_table_records: list[dict[str, Any]] = []
        try:
            for group_index in range(len(self.kv_cache_config.kv_cache_groups)):
                table = self.input_batch.block_table[group_index]
                block_table_records.append(
                    block_table_head(table, group_index, num_reqs, limit=64)
                )
        except Exception as exc:
            block_table_records.append({"error": repr(exc)})

        slot_mapping_records: list[dict[str, Any]] = []
        if slot_mappings_by_group is not None:
            for group_index, mapping in slot_mappings_by_group.items():
                record = tensor_head(mapping, limit=64)
                if record is not None:
                    record["group"] = group_index
                    slot_mapping_records.append(record)

        req_ids = list(self.input_batch.req_ids[:num_reqs])
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "tp_rank": self.tp_rank,
            "dcp_rank": self.dcp_rank,
            "device": str(self.device),
            "cudagraph_mode": str(cudagraph_mode),
            "config": {
                "max_model_len": int(self.max_model_len),
                "max_num_tokens": int(self.max_num_tokens),
                "max_num_reqs": int(self.max_num_reqs),
                "num_spec_tokens": int(self.num_spec_tokens),
                "use_async_scheduling": bool(self.use_async_scheduling),
                "use_async_spec_decode": bool(self.use_async_spec_decode),
                "speculative": spec_config_record(),
                "cache": cache_config_record(),
            },
            "batch_desc": {
                "num_tokens": int(batch_desc.num_tokens),
                "num_reqs": None
                if batch_desc.num_reqs is None
                else int(batch_desc.num_reqs),
                "uniform": bool(batch_desc.uniform),
            },
            "scheduler": {
                "total_num_scheduled_tokens": int(
                    scheduler_output.total_num_scheduled_tokens
                ),
                "num_scheduled_tokens": {
                    req_id: int(count)
                    for req_id, count in scheduler_output.num_scheduled_tokens.items()
                },
                "scheduled_spec_decode_tokens": {
                    req_id: {
                        "len": len(tokens),
                        "head": list(tokens[:16]),
                    }
                    for req_id, tokens in spec_tokens.items()
                },
            },
            "input_batch": {
                "req_ids": req_ids,
                "num_reqs": int(num_reqs),
                "num_tokens_unpadded": int(num_tokens_unpadded),
                "num_tokens_padded": int(num_tokens_padded),
                "num_scheduled_tokens_np": array_head(
                    num_scheduled_tokens_np[:num_reqs]
                ),
                "num_tokens_no_spec": array_head(
                    self.input_batch.num_tokens_no_spec[:num_reqs]
                ),
                "num_prompt_tokens_cpu": array_head(
                    self.input_batch.num_prompt_tokens[:num_reqs]
                ),
                "num_computed_tokens_cpu": array_head(
                    self.input_batch.num_computed_tokens_cpu[:num_reqs]
                ),
                "num_accepted_tokens_cpu": array_head(
                    self.input_batch.num_accepted_tokens_cpu[:num_reqs]
                ),
                "spec_token_ids": [
                    list(tokens[:16])
                    for tokens in self.input_batch.spec_token_ids[:num_reqs]
                ],
                "request_states": request_state_records(req_ids),
                "input_ids": tensor_head(input_ids),
                "positions": tensor_head(positions),
                "logits_indices": tensor_head(logits_indices),
                "use_spec_decode": bool(use_spec_decode),
                "skip_compiled": bool(skip_compiled),
            },
            "attn": {
                "block_tables": block_table_records,
                "slot_mappings": slot_mapping_records,
            },
        }
        try:
            with open(self.xpu_model_input_trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.xpu_model_input_trace_lines += 1
        except Exception:
            logger.exception("Failed to write XPU model input trace")

    def _xpu_replay_microscope_req_ids(self, num_reqs: int | None) -> list[str]:
        try:
            count = self.input_batch.num_reqs if num_reqs is None else num_reqs
            return list(self.input_batch.req_ids[:count])
        except Exception:
            return []

    def _xpu_replay_microscope_matches(
        self, req_ids: list[str]
    ) -> tuple[bool, list[str]]:
        if not self.xpu_replay_microscope_file:
            return False, []
        if (
            self.xpu_replay_microscope_max_lines > 0
            and self.xpu_replay_microscope_lines >= self.xpu_replay_microscope_max_lines
        ):
            return False, []
        if self.xpu_replay_microscope_rank not in ("", "*", "all"):
            if str(self.tp_rank) != self.xpu_replay_microscope_rank:
                return False, []
        req_regex = self.xpu_replay_microscope_req_regex
        if not req_regex:
            matched = req_ids
        else:
            try:
                matched = [req_id for req_id in req_ids if re.search(req_regex, req_id)]
            except re.error as exc:
                matched = []
                logger.warning("Invalid VLLM_XPU_REPLAY_MICROSCOPE_REQ_REGEX: %r", exc)
        if not matched:
            return False, []
        min_tokens = self.xpu_replay_microscope_min_tokens_no_spec
        max_tokens = self.xpu_replay_microscope_max_tokens_no_spec
        if min_tokens > 0 or max_tokens >= 0:
            matched_set = set(matched)
            filtered: list[str] = []
            for req_index, req_id in enumerate(req_ids):
                if req_id not in matched_set:
                    continue
                try:
                    tokens_no_spec = int(self.input_batch.num_tokens_no_spec[req_index])
                except Exception:
                    continue
                if min_tokens > 0 and tokens_no_spec < min_tokens:
                    continue
                if max_tokens >= 0 and tokens_no_spec > max_tokens:
                    continue
                filtered.append(req_id)
            matched = filtered
        return bool(matched), matched

    @staticmethod
    def _xpu_replay_json_number(value: Any) -> int | float | str | None:
        try:
            if value is None:
                return None
            if isinstance(value, (np.integer,)):
                return int(value)
            if isinstance(value, (np.floating,)):
                value = float(value)
            if isinstance(value, bool):
                return bool(value)
            if isinstance(value, int):
                return int(value)
            if isinstance(value, float):
                if np.isfinite(value):
                    return value
                if np.isnan(value):
                    return "nan"
                if value == float("inf"):
                    return "inf"
                if value == -float("inf"):
                    return "-inf"
                return repr(value)
        except Exception:
            return repr(value)
        return value

    def _xpu_replay_tensor_record(
        self,
        tensor: torch.Tensor | None,
        *,
        include_head: bool = True,
        include_topk: bool = False,
    ) -> dict[str, Any] | None:
        if tensor is None:
            return None
        limit = max(0, int(self.xpu_replay_microscope_tensor_limit))
        topk = max(0, int(self.xpu_replay_microscope_topk))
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
                neginf_mask = stats_t == -float("inf")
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
                            "min": self._xpu_replay_json_number(
                                finite_vals.min().item()
                            ),
                            "max": self._xpu_replay_json_number(
                                finite_vals.max().item()
                            ),
                            "mean": self._xpu_replay_json_number(
                                finite_vals.mean().item()
                            ),
                            "sum": self._xpu_replay_json_number(
                                finite_vals.sum().item()
                            ),
                            "l2": self._xpu_replay_json_number(
                                torch.linalg.vector_norm(finite_vals).item()
                            ),
                        }
                    )
                if include_head and limit > 0:
                    head = t.reshape(-1)[:limit].to("cpu").tolist()
                    record["head"] = [
                        self._xpu_replay_json_number(value) for value in head
                    ]
                if include_topk and topk > 0 and t.dim() >= 2 and t.shape[-1] > 0:
                    rows = min(int(t.shape[0]), max(1, limit))
                    k = min(topk, int(t.shape[-1]))
                    row_records: list[dict[str, Any]] = []
                    for row_index in range(rows):
                        row = stats_t[row_index].reshape(-1)
                        values, indices = torch.topk(row, k=k, dim=-1)
                        row_records.append(
                            {
                                "row": int(row_index),
                                "token_ids": [
                                    int(value) for value in indices.to("cpu").tolist()
                                ],
                                "values": [
                                    self._xpu_replay_json_number(value)
                                    for value in values.to("cpu").tolist()
                                ],
                            }
                        )
                    record["topk"] = row_records
                return record
        except Exception as exc:
            return {"error": repr(exc)}

    def _xpu_replay_logit_row_records(
        self,
        *,
        logits_indices: torch.Tensor | None,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
        slot_mappings_by_group: dict[int, torch.Tensor] | None,
        sample_hidden_states: torch.Tensor | None,
        logits: torch.Tensor | None,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> list[dict[str, Any]]:
        if logits_indices is None:
            return []
        limit = max(0, int(self.xpu_replay_microscope_tensor_limit))
        if limit <= 0:
            return []

        def tensor_list(tensor: torch.Tensor | None) -> list[int]:
            if tensor is None:
                return []
            try:
                return [int(v) for v in tensor.detach().to("cpu").reshape(-1).tolist()]
            except Exception:
                return []

        def tensor_scalar(
            tensor: torch.Tensor | None,
            index: int,
        ) -> int | float | str | None:
            if tensor is None or index < 0:
                return None
            try:
                flat = tensor.detach().reshape(-1)
                if index >= int(flat.shape[0]):
                    return None
                value = flat[index].to("cpu").item()
                return self._xpu_replay_json_number(value)
            except Exception as exc:
                return f"error:{exc!r}"

        def array_scalar(array: Any, index: int) -> int | float | str | None:
            if array is None or index < 0:
                return None
            try:
                value = np.asarray(array).reshape(-1)[index]
                return self._xpu_replay_json_number(value)
            except Exception as exc:
                return f"error:{exc!r}"

        def add_if_present(
            record: dict[str, Any],
            key: str,
            value: int | float | str | None,
        ) -> None:
            if value is not None:
                record[key] = value

        def row_digest(
            tensor: torch.Tensor | None, row_index: int
        ) -> dict[str, Any] | None:
            if tensor is None:
                return None
            try:
                if row_index < 0 or row_index >= int(tensor.shape[0]):
                    return None
                row = tensor.detach()[row_index].reshape(-1)
                row_f = row.float() if not row.is_floating_point() else row.float()
                finite = torch.isfinite(row_f)
                record: dict[str, Any] = {
                    "shape": list(row.shape),
                    "dtype": str(tensor.dtype),
                    "finite": int(finite.sum().item()),
                }
                if record["finite"]:
                    finite_vals = row_f[finite]
                    record.update(
                        {
                            "min": self._xpu_replay_json_number(
                                finite_vals.min().item()
                            ),
                            "max": self._xpu_replay_json_number(
                                finite_vals.max().item()
                            ),
                            "mean": self._xpu_replay_json_number(
                                finite_vals.mean().item()
                            ),
                            "sum": self._xpu_replay_json_number(
                                finite_vals.sum().item()
                            ),
                            "l2": self._xpu_replay_json_number(
                                torch.linalg.vector_norm(finite_vals).item()
                            ),
                        }
                    )
                head = row[: min(8, int(row.numel()))].to("cpu").tolist()
                record["head"] = [self._xpu_replay_json_number(value) for value in head]
                return record
            except Exception as exc:
                return {"error": repr(exc)}

        def logit_topk(
            tensor: torch.Tensor | None,
            row_index: int,
            token_id: int | None = None,
        ) -> dict[str, Any] | None:
            if tensor is None:
                return None
            try:
                if row_index < 0 or row_index >= int(tensor.shape[0]):
                    return None
                row = tensor.detach()[row_index].reshape(-1).float()
                if row.numel() == 0:
                    return None
                k = min(max(2, int(self.xpu_replay_microscope_topk)), int(row.numel()))
                values, indices = torch.topk(row, k=k, dim=-1)
                values_cpu = values.to("cpu").tolist()
                indices_cpu = indices.to("cpu").tolist()
                record: dict[str, Any] = {
                    "token_ids": [int(value) for value in indices_cpu],
                    "values": [
                        self._xpu_replay_json_number(value) for value in values_cpu
                    ],
                    "top1_top2_margin": self._xpu_replay_json_number(
                        float(values_cpu[0]) - float(values_cpu[1])
                    ),
                }
                if token_id is not None and 0 <= token_id < int(row.numel()):
                    token_logit = row[int(token_id)]
                    record["token_id"] = int(token_id)
                    record["token_logit"] = self._xpu_replay_json_number(
                        token_logit.item()
                    )
                    record["token_rank"] = int((row > token_logit).sum().item())
                return record
            except Exception as exc:
                return {"error": repr(exc)}

        try:
            logit_rows = tensor_list(logits_indices)
            input_rows = tensor_list(input_ids)
            position_rows = tensor_list(positions)
            req_rows = (
                [int(v) for v in self.req_indices.np[: max(logit_rows) + 1].tolist()]
                if logit_rows
                else []
            )
            query_rows = (
                [int(v) for v in self.query_pos.np[: max(logit_rows) + 1].tolist()]
                if logit_rows
                else []
            )

            target_rows: dict[int, int | None] = {}
            bonus_rows: set[int] = set()
            if spec_decode_metadata is not None:
                target_indices = tensor_list(spec_decode_metadata.target_logits_indices)
                draft_token_ids = tensor_list(spec_decode_metadata.draft_token_ids)
                target_rows = {
                    int(row): (
                        int(draft_token_ids[i]) if i < len(draft_token_ids) else None
                    )
                    for i, row in enumerate(target_indices)
                }
                bonus_rows = set(tensor_list(spec_decode_metadata.bonus_logits_indices))

            records: list[dict[str, Any]] = []
            for row_index, flattened_index in enumerate(logit_rows[:limit]):
                record: dict[str, Any] = {
                    "row": int(row_index),
                    "flattened_index": int(flattened_index),
                    "role": "sample",
                }
                if row_index in target_rows:
                    record["role"] = "target"
                    record["draft_token_id"] = target_rows[row_index]
                if row_index in bonus_rows:
                    record["role"] = "bonus"
                if 0 <= flattened_index < len(input_rows):
                    record["input_id"] = int(input_rows[flattened_index])
                if 0 <= flattened_index < len(position_rows):
                    record["position"] = int(position_rows[flattened_index])
                if 0 <= flattened_index < len(req_rows):
                    req_index = int(req_rows[flattened_index])
                    record["req_index"] = req_index
                    try:
                        record["req_id"] = self.input_batch.req_ids[req_index]
                    except Exception:
                        pass
                    add_if_present(
                        record,
                        "num_scheduled_tokens_cpu",
                        array_scalar(
                            getattr(self, "num_scheduled_tokens", None).np,
                            req_index,
                        )
                        if hasattr(getattr(self, "num_scheduled_tokens", None), "np")
                        else None,
                    )
                    add_if_present(
                        record,
                        "num_tokens_no_spec_cpu",
                        array_scalar(
                            self.input_batch.num_tokens_no_spec,
                            req_index,
                        ),
                    )
                    add_if_present(
                        record,
                        "num_computed_tokens_cpu",
                        array_scalar(
                            self.input_batch.num_computed_tokens_cpu,
                            req_index,
                        ),
                    )
                    add_if_present(
                        record,
                        "num_accepted_tokens_cpu",
                        array_scalar(
                            self.input_batch.num_accepted_tokens_cpu,
                            req_index,
                        ),
                    )
                    add_if_present(
                        record,
                        "num_accepted_tokens_gpu",
                        tensor_scalar(
                            getattr(
                                getattr(self, "num_accepted_tokens", None),
                                "gpu",
                                None,
                            ),
                            req_index,
                        ),
                    )
                    add_if_present(
                        record,
                        "num_decode_draft_tokens_cpu",
                        tensor_scalar(
                            getattr(
                                getattr(self, "num_decode_draft_tokens", None),
                                "cpu",
                                None,
                            ),
                            req_index,
                        ),
                    )
                    add_if_present(
                        record,
                        "seq_len_gpu",
                        tensor_scalar(getattr(self, "seq_lens", None), req_index),
                    )
                    add_if_present(
                        record,
                        "num_computed_tokens_gpu",
                        tensor_scalar(
                            getattr(self, "num_computed_tokens", None),
                            req_index,
                        ),
                    )
                if 0 <= flattened_index < len(query_rows):
                    record["query_pos"] = int(query_rows[flattened_index])
                if slot_mappings_by_group is not None:
                    slot_record: dict[str, Any] = {}
                    for group_index, mapping in slot_mappings_by_group.items():
                        value = tensor_scalar(mapping, int(flattened_index))
                        if value is not None:
                            slot_record[str(group_index)] = value
                    if slot_record:
                        record["slot_mapping_by_group"] = slot_record
                hidden_digest = row_digest(sample_hidden_states, row_index)
                if hidden_digest is not None:
                    record["sample_hidden_digest"] = hidden_digest
                topk_record = logit_topk(
                    logits,
                    row_index,
                    record.get("draft_token_id"),
                )
                if topk_record is not None:
                    record["logits_topk"] = topk_record
                records.append(record)
            return records
        except Exception as exc:
            return [{"error": repr(exc)}]

    def _xpu_replay_request_records(
        self,
        req_ids: list[str],
        matched_req_ids: list[str],
    ) -> list[dict[str, Any]]:
        matched = set(matched_req_ids) if matched_req_ids else set(req_ids)
        records: list[dict[str, Any]] = []
        for req_index, req_id in enumerate(req_ids):
            if req_id not in matched:
                continue
            record: dict[str, Any] = {"req_index": int(req_index), "req_id": req_id}
            try:
                record["num_prompt_tokens_cpu"] = int(
                    self.input_batch.num_prompt_tokens[req_index]
                )
                record["num_computed_tokens_cpu"] = int(
                    self.input_batch.num_computed_tokens_cpu[req_index]
                )
                record["num_tokens_no_spec"] = int(
                    self.input_batch.num_tokens_no_spec[req_index]
                )
                total_tokens = record["num_tokens_no_spec"]
                start = max(0, total_tokens - 24)
                stop = min(
                    self.input_batch.token_ids_cpu.shape[1],
                    max(total_tokens + 4, start),
                )
                record["token_ids_cpu_window_start"] = int(start)
                record["token_ids_cpu_window"] = self.input_batch.token_ids_cpu[
                    req_index, start:stop
                ].tolist()
            except Exception as exc:
                record["input_batch_error"] = repr(exc)
            try:
                state = self.requests.get(req_id)
                if state is None:
                    record["request_state_missing"] = True
                else:
                    record["state_num_tokens"] = int(state.num_tokens)
                    record["state_num_computed_tokens"] = int(state.num_computed_tokens)
                    record["state_output_token_ids_tail"] = list(
                        state.output_token_ids[-24:]
                    )
                    record["state_prev_num_draft_len"] = int(state.prev_num_draft_len)
                    record["state_block_ids_tail"] = [
                        list(block_ids[-8:]) for block_ids in state.block_ids
                    ]
            except Exception as exc:
                record["request_state_error"] = repr(exc)
            records.append(record)
        return records

    def _trace_xpu_replay_microscope(
        self,
        *,
        stage: str,
        scheduler_output: "SchedulerOutput | None" = None,
        num_reqs: int | None = None,
        batch_desc: BatchDescriptor | None = None,
        cudagraph_mode: CUDAGraphMode | None = None,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        logits_indices: torch.Tensor | None = None,
        slot_mappings_by_group: dict[int, torch.Tensor] | None = None,
        hidden_states: torch.Tensor | None = None,
        sample_hidden_states: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
        sampler_output: SamplerOutput | None = None,
        spec_decode_metadata: SpecDecodeMetadata | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        req_ids = self._xpu_replay_microscope_req_ids(num_reqs)
        enabled, matched_req_ids = self._xpu_replay_microscope_matches(req_ids)
        if not enabled:
            return

        record: dict[str, Any] = {
            "ts": time.time(),
            "pid": os.getpid(),
            "tp_rank": self.tp_rank,
            "dcp_rank": self.dcp_rank,
            "device": str(self.device),
            "stage": stage,
            "req_ids": req_ids,
            "matched_req_ids": matched_req_ids,
            "requests": self._xpu_replay_request_records(req_ids, matched_req_ids),
        }
        if scheduler_output is not None:
            try:
                record["scheduler"] = {
                    "total_num_scheduled_tokens": int(
                        scheduler_output.total_num_scheduled_tokens
                    ),
                    "num_scheduled_tokens": {
                        req_id: int(count)
                        for req_id, count in scheduler_output.num_scheduled_tokens.items()
                    },
                    "scheduled_spec_decode_tokens": {
                        req_id: {
                            "len": len(tokens),
                            "head": list(tokens[:16]),
                        }
                        for req_id, tokens in scheduler_output.scheduled_spec_decode_tokens.items()
                    },
                }
            except Exception as exc:
                record["scheduler_error"] = repr(exc)
        if batch_desc is not None:
            record["batch_desc"] = {
                "num_tokens": int(batch_desc.num_tokens),
                "num_reqs": None
                if batch_desc.num_reqs is None
                else int(batch_desc.num_reqs),
                "uniform": bool(batch_desc.uniform),
            }
        if cudagraph_mode is not None:
            record["cudagraph_mode"] = str(cudagraph_mode)
        if extra:
            record["extra"] = extra

        tensor_records: dict[str, Any] = {}
        for name, tensor in (
            ("input_ids", input_ids),
            ("positions", positions),
            ("logits_indices", logits_indices),
            ("hidden_states", hidden_states),
            ("sample_hidden_states", sample_hidden_states),
            ("logits", logits),
        ):
            if tensor is not None:
                tensor_records[name] = self._xpu_replay_tensor_record(
                    tensor,
                    include_topk=(name == "logits"),
                )
        if sampler_output is not None:
            tensor_records["sampled_token_ids"] = self._xpu_replay_tensor_record(
                sampler_output.sampled_token_ids,
                include_topk=False,
            )
            if sampler_output.logprobs_tensors is not None:
                try:
                    tensor_records["logprobs_tensors"] = str(
                        type(sampler_output.logprobs_tensors)
                    )
                except Exception:
                    pass
        if slot_mappings_by_group is not None:
            slot_records: dict[str, Any] = {}
            for group_index, mapping in slot_mappings_by_group.items():
                slot_records[str(group_index)] = self._xpu_replay_tensor_record(
                    mapping,
                    include_topk=False,
                )
            tensor_records["slot_mappings_by_group"] = slot_records
        if tensor_records:
            record["tensors"] = tensor_records

        row_records = self._xpu_replay_logit_row_records(
            logits_indices=logits_indices,
            input_ids=input_ids,
            positions=positions,
            slot_mappings_by_group=slot_mappings_by_group,
            sample_hidden_states=sample_hidden_states,
            logits=logits,
            spec_decode_metadata=spec_decode_metadata,
        )
        if row_records:
            record["logit_rows"] = row_records

        try:
            with open(self.xpu_replay_microscope_file, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                )
            self.xpu_replay_microscope_lines += 1
        except Exception:
            logger.exception("Failed to write XPU replay microscope trace")

    def _xpu_eagle_data_dump_hidden_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        dtype_name = self.xpu_eagle_data_dump_dtype
        if dtype_name in ("", "native"):
            return tensor
        if dtype_name in ("bf16", "bfloat16"):
            return tensor.to(torch.bfloat16)
        if dtype_name in ("fp16", "float16", "half"):
            return tensor.to(torch.float16)
        if dtype_name in ("fp32", "float32"):
            return tensor.to(torch.float32)
        if not self.xpu_eagle_data_dump_error_logged:
            logger.warning(
                "Unknown VLLM_XPU_EAGLE_DATA_DUMP_DTYPE=%r; using native dtype",
                self.xpu_eagle_data_dump_dtype,
            )
            self.xpu_eagle_data_dump_error_logged = True
        return tensor

    def _xpu_eagle_data_dump_debug(
        self,
        reason: str,
        **fields: Any,
    ) -> None:
        debug_file = self.xpu_eagle_data_dump_debug_file
        if not debug_file:
            return
        if self.xpu_eagle_data_dump_debug_lines >= (
            self.xpu_eagle_data_dump_debug_max_lines
        ):
            return
        try:
            os.makedirs(os.path.dirname(debug_file), exist_ok=True)
            record = {
                "ts_ns": time.time_ns(),
                "reason": reason,
                "pid": os.getpid(),
                "tp_rank": int(getattr(self, "tp_rank", -1)),
                "dump_dir": self.xpu_eagle_data_dump_dir,
                "dump_step": int(self.xpu_eagle_data_dump_step),
            }
            record.update(fields)
            with open(debug_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
            self.xpu_eagle_data_dump_debug_lines += 1
        except Exception:
            if not self.xpu_eagle_data_dump_error_logged:
                logger.exception("Failed to write XPU EAGLE dump debug trace")
                self.xpu_eagle_data_dump_error_logged = True

    def _dump_xpu_eagle_training_step(
        self,
        *,
        all_hidden_states: torch.Tensor | None,
        sample_hidden_states: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
        logits_indices: torch.Tensor | None,
        valid_sampled_token_ids: list[list[int]],
        req_ids_output_copy: list[str],
        req_id_to_index_output_copy: dict[str, int],
        scheduler_output: "SchedulerOutput",
    ) -> None:
        dump_dir = self.xpu_eagle_data_dump_dir
        if not dump_dir:
            self._xpu_eagle_data_dump_debug("skip_no_dump_dir")
            return
        if sample_hidden_states is None:
            self._xpu_eagle_data_dump_debug("skip_no_sample_hidden_states")
            return
        if self.tp_rank != self.xpu_eagle_data_dump_rank:
            self._xpu_eagle_data_dump_debug(
                "skip_rank",
                expected_rank=int(self.xpu_eagle_data_dump_rank),
            )
            return
        try:
            if not get_pp_group().is_last_rank:
                self._xpu_eagle_data_dump_debug("skip_not_last_pp_rank")
                return
        except Exception:
            pass
        if (
            self.xpu_eagle_data_dump_max_steps > 0
            and self.xpu_eagle_data_dump_step >= self.xpu_eagle_data_dump_max_steps
        ):
            self._xpu_eagle_data_dump_debug(
                "skip_max_steps",
                max_steps=int(self.xpu_eagle_data_dump_max_steps),
            )
            return
        if not torch.is_tensor(sample_hidden_states):
            self._xpu_eagle_data_dump_debug(
                "skip_sample_hidden_not_tensor",
                sample_hidden_type=str(type(sample_hidden_states)),
            )
            return

        try:
            rows = min(
                int(sample_hidden_states.shape[0]),
                len(req_ids_output_copy),
                len(valid_sampled_token_ids),
            )
            if rows <= 0:
                self._xpu_eagle_data_dump_debug(
                    "skip_no_rows",
                    sample_hidden_shape=list(sample_hidden_states.shape),
                    req_ids_len=len(req_ids_output_copy),
                    valid_sampled_len=len(valid_sampled_token_ids),
                )
                return

            current_token_ids_cpu: torch.Tensor | None = None
            current_positions_cpu: torch.Tensor | None = None
            if (
                input_ids is not None
                and logits_indices is not None
                and torch.is_tensor(input_ids)
                and torch.is_tensor(logits_indices)
            ):
                gather_indices = logits_indices
                if gather_indices.device != input_ids.device:
                    gather_indices = gather_indices.to(input_ids.device)
                gather_indices = gather_indices.to(torch.long)
                current_token_ids_cpu = (
                    input_ids.index_select(0, gather_indices).detach().to("cpu")
                )
                if positions is not None and torch.is_tensor(positions):
                    position_source = positions
                    if position_source.dim() > 1:
                        position_source = position_source[0]
                    if gather_indices.device != position_source.device:
                        gather_indices_for_pos = gather_indices.to(
                            position_source.device
                        )
                    else:
                        gather_indices_for_pos = gather_indices
                    current_positions_cpu = (
                        position_source.index_select(0, gather_indices_for_pos)
                        .detach()
                        .to("cpu")
                    )

            selected_rows: list[int] = []
            selected_req_ids: list[str] = []
            selected_current_token_ids: list[int] = []
            selected_positions: list[int] = []
            selected_sampled_token_ids: list[int] = []
            selected_num_prompt_tokens: list[int | None] = []
            selected_num_tokens_no_spec: list[int | None] = []
            selected_num_computed_tokens: list[int | None] = []
            selected_num_scheduled_tokens: list[int | None] = []

            for row in range(rows):
                sampled_ids = valid_sampled_token_ids[row]
                if not sampled_ids:
                    continue
                if self.xpu_eagle_data_dump_single_token_only and len(sampled_ids) != 1:
                    continue
                req_id = req_ids_output_copy[row]
                req_index = req_id_to_index_output_copy.get(req_id, row)
                if current_token_ids_cpu is not None and row < int(
                    current_token_ids_cpu.shape[0]
                ):
                    current_token_id = int(current_token_ids_cpu[row].item())
                else:
                    current_token_id = -1
                if current_positions_cpu is not None and row < int(
                    current_positions_cpu.shape[0]
                ):
                    current_position = int(current_positions_cpu[row].item())
                else:
                    current_position = -1

                selected_rows.append(row)
                selected_req_ids.append(req_id)
                selected_current_token_ids.append(current_token_id)
                selected_positions.append(current_position)
                selected_sampled_token_ids.append(int(sampled_ids[0]))

                def safe_index(values: Any, idx: int) -> int | None:
                    try:
                        if idx < 0 or idx >= len(values):
                            return None
                        return int(values[idx])
                    except Exception:
                        return None

                selected_num_prompt_tokens.append(
                    safe_index(self.input_batch.num_prompt_tokens, req_index)
                )
                selected_num_tokens_no_spec.append(
                    safe_index(self.input_batch.num_tokens_no_spec, req_index)
                )
                selected_num_computed_tokens.append(
                    safe_index(self.input_batch.num_computed_tokens_cpu, req_index)
                )
                try:
                    scheduled = scheduler_output.num_scheduled_tokens.get(req_id)
                    selected_num_scheduled_tokens.append(
                        None if scheduled is None else int(scheduled)
                    )
                except Exception:
                    selected_num_scheduled_tokens.append(None)

            if not selected_rows:
                self._xpu_eagle_data_dump_debug(
                    "skip_no_selected_rows",
                    sample_hidden_shape=list(sample_hidden_states.shape),
                    rows=int(rows),
                    valid_lengths=[
                        len(x) for x in valid_sampled_token_ids[: min(rows, 8)]
                    ],
                    single_token_only=bool(self.xpu_eagle_data_dump_single_token_only),
                )
                return

            row_tensor = torch.tensor(
                selected_rows, dtype=torch.long, device=sample_hidden_states.device
            )
            hidden_cpu = self._xpu_eagle_data_dump_hidden_dtype(
                sample_hidden_states.index_select(0, row_tensor).detach()
            ).to("cpu")
            aux_hidden_cpu: list[torch.Tensor] | None = None
            if aux_hidden_states:
                source_rows = row_tensor
                if logits_indices is not None and torch.is_tensor(logits_indices):
                    logits_rows = logits_indices
                    if logits_rows.device != row_tensor.device:
                        logits_rows = logits_rows.to(row_tensor.device)
                    logits_rows = logits_rows.to(torch.long)
                    if int(logits_rows.numel()) >= rows:
                        source_rows = logits_rows.index_select(0, row_tensor)
                aux_hidden_cpu = []
                for aux_hidden in aux_hidden_states:
                    if not torch.is_tensor(aux_hidden):
                        continue
                    gather_rows = source_rows
                    if gather_rows.device != aux_hidden.device:
                        gather_rows = gather_rows.to(aux_hidden.device)
                    gather_rows = gather_rows.to(torch.long)
                    aux_hidden_cpu.append(
                        self._xpu_eagle_data_dump_hidden_dtype(
                            aux_hidden.index_select(0, gather_rows).detach()
                        ).to("cpu")
                    )

            scheduled_context: dict[str, Any] = {}
            if self.xpu_eagle_data_dump_full_context:
                # The full-context diagnostic is intentionally restricted to
                # one request. It captures prompt rows as well as decode rows,
                # allowing offline DFlash evaluation to use the same target
                # hidden-state context that the endpoint sees.
                if len(selected_req_ids) != 1:
                    raise RuntimeError(
                        "VLLM_XPU_EAGLE_DATA_DUMP_FULL_CONTEXT requires "
                        "MAX_NUM_SEQS=1"
                    )
                req_id = selected_req_ids[0]
                num_scheduled = int(
                    scheduler_output.num_scheduled_tokens.get(req_id, 0)
                )
                if num_scheduled <= 0:
                    raise RuntimeError(
                        f"No scheduled rows available for full-context dump {req_id}"
                    )
                if not torch.is_tensor(all_hidden_states):
                    raise RuntimeError(
                        "Full-context dump requires tensor all_hidden_states"
                    )
                position_source = (
                    positions if torch.is_tensor(positions) else self.positions
                )
                if position_source.dim() > 1:
                    position_source = position_source[0]
                input_source = (
                    input_ids
                    if torch.is_tensor(input_ids)
                    else self.input_ids.gpu
                )
                scheduled_aux: list[torch.Tensor] = []
                for aux_hidden in aux_hidden_states or []:
                    if not torch.is_tensor(aux_hidden):
                        continue
                    scheduled_aux.append(
                        self._xpu_eagle_data_dump_hidden_dtype(
                            aux_hidden[:num_scheduled].detach()
                        ).to("cpu")
                    )
                if not scheduled_aux:
                    raise RuntimeError(
                        "Full-context dump requires auxiliary hidden states"
                    )
                scheduled_context = {
                    "scheduled_req_id": req_id,
                    "scheduled_num_tokens": num_scheduled,
                    "scheduled_input_ids": (
                        input_source[:num_scheduled].detach().to("cpu")
                    ),
                    "scheduled_positions": (
                        position_source[:num_scheduled].detach().to("cpu")
                    ),
                    "scheduled_hidden_states": (
                        self._xpu_eagle_data_dump_hidden_dtype(
                            all_hidden_states[:num_scheduled].detach()
                        ).to("cpu")
                    ),
                    "scheduled_aux_hidden_states": scheduled_aux,
                }

            os.makedirs(dump_dir, exist_ok=True)
            step = self.xpu_eagle_data_dump_step
            self.xpu_eagle_data_dump_step += 1
            output_path = os.path.join(
                dump_dir,
                f"step-{os.getpid()}-{int(self.tp_rank)}-{step:08d}.pt",
            )
            torch.save(
                {
                    "format": "qwen36_eagle_hidden_step_v1",
                    "ts_ns": time.time_ns(),
                    "pid": os.getpid(),
                    "tp_rank": int(self.tp_rank),
                    "dcp_rank": int(self.dcp_rank),
                    "device": str(self.device),
                    "step": int(step),
                    "req_ids": selected_req_ids,
                    "current_token_ids": selected_current_token_ids,
                    "positions": selected_positions,
                    "sampled_token_ids": selected_sampled_token_ids,
                    "num_prompt_tokens": selected_num_prompt_tokens,
                    "num_tokens_no_spec": selected_num_tokens_no_spec,
                    "num_computed_tokens": selected_num_computed_tokens,
                    "num_scheduled_tokens": selected_num_scheduled_tokens,
                    "hidden_states": hidden_cpu,
                    "aux_hidden_states": aux_hidden_cpu,
                    "hidden_dtype": str(hidden_cpu.dtype),
                    **scheduled_context,
                },
                output_path,
            )
            self._xpu_eagle_data_dump_debug(
                "saved",
                output_path=output_path,
                selected_rows=len(selected_rows),
                hidden_shape=list(hidden_cpu.shape),
            )
        except Exception:
            if not self.xpu_eagle_data_dump_error_logged:
                logger.exception("Failed to dump XPU EAGLE training data")
                self.xpu_eagle_data_dump_error_logged = True

    def _build_attention_metadata(
        self,
        num_tokens: int,
        num_reqs: int,
        max_query_len: int,
        num_tokens_padded: int | None = None,
        num_reqs_padded: int | None = None,
        ubatch_slices: UBatchSlices | None = None,
        logits_indices: torch.Tensor | None = None,
        use_spec_decode: bool = False,
        for_cudagraph_capture: bool = False,
        is_graph_capturing: bool = False,
        xpu_cudagraph_runtime_mode: CUDAGraphMode | None = None,
        num_scheduled_tokens: dict[str, int] | None = None,
        cascade_attn_prefix_lens: list[list[int]] | None = None,
        slot_mappings: dict[int, torch.Tensor] | None = None,
        spec_decode_tree_parents: dict[str, list[int]] | None = None,
    ) -> tuple[PerLayerAttnMetadata, CommonAttentionMetadata | None]:
        """
        :return: tuple[attn_metadata, spec_decode_common_attn_metadata]
        """
        # Attention metadata is not needed for attention free models
        if len(self.kv_cache_config.kv_cache_groups) == 0:
            return {}, None

        num_tokens_padded = num_tokens_padded or num_tokens
        num_reqs_padded = num_reqs_padded or num_reqs
        assert num_reqs_padded is not None and num_tokens_padded is not None

        attn_metadata: PerLayerAttnMetadata = {}
        if ubatch_slices is not None:
            attn_metadata = [dict() for _ in range(len(ubatch_slices))]

        ddtree_budget = int(os.environ.get("VLLM_XPU_DFLASH_DDTREE_BUDGET", "0") or 0)
        if for_cudagraph_capture and ddtree_budget:
            # TreeAttention is a PIECEWISE boundary and executes eagerly at
            # replay. Its capture-time dummy cache contains only the fixed
            # query rows, so forcing max_model_len creates a 2048-wide SDPA
            # mask against 16 materialized keys.
            max_seq_len = num_tokens
        elif for_cudagraph_capture:
            # For some attention backends (e.g. FA) with sliding window models we need
            # to make sure the backend see a max_seq_len that is larger to the sliding
            # window size when capturing to make sure the correct kernel is selected.
            max_seq_len = self.max_model_len
        else:
            max_seq_len = self.optimistic_seq_lens_cpu.numpy()[:num_reqs].max().item()

        kv_cache_groups = self.kv_cache_config.kv_cache_groups
        dynamic_tree_parents = None
        self._xpu_ddtree_gdn_state_indices_by_group = None
        self._xpu_ddtree_gdn_base_state_index_by_group = None
        self._xpu_ddtree_slot_mappings_by_group = None
        if spec_decode_tree_parents:
            if num_reqs != 1:
                raise NotImplementedError(
                    "The first dynamic DDTree target endpoint supports one request"
                )
            req_id = self.input_batch.req_ids[0]
            dynamic_tree_parents = spec_decode_tree_parents.get(req_id)
            if dynamic_tree_parents is None:
                raise ValueError(f"Missing DDTree parents for active request {req_id}")
            self._xpu_ddtree_slot_mappings_by_group = {
                gid: mapping[:num_tokens] for gid, mapping in slot_mappings.items()
            }
            self._xpu_ddtree_gdn_state_indices_by_group = {}
            self._xpu_ddtree_gdn_base_state_index_by_group = {}
        elif for_cudagraph_capture and ddtree_budget:
            # The GDN builder synthesizes a fixed DDTree during dummy graph
            # capture. There is no scheduler tree in that path, but the
            # runner-side tables still need to exist while metadata is built.
            # Runtime requests replace these with their actual dynamic tree
            # and physical slot mappings before any winner is committed.
            self._xpu_ddtree_slot_mappings_by_group = {
                gid: mapping[:num_tokens]
                for gid, mapping in (slot_mappings or {}).items()
            }
            self._xpu_ddtree_gdn_state_indices_by_group = {}
            self._xpu_ddtree_gdn_base_state_index_by_group = {}

        def _get_block_table(kv_cache_gid: int):
            assert num_reqs_padded is not None and num_tokens_padded is not None
            kv_cache_spec = kv_cache_groups[kv_cache_gid].kv_cache_spec
            if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
                blk_table_tensor = torch.zeros(
                    (num_reqs_padded, 1),
                    dtype=torch.int32,
                    device=self.device,
                )
            else:
                blk_table = self.input_batch.block_table[kv_cache_gid]
                blk_table_tensor = blk_table.get_device_tensor(num_reqs_padded)

            # Fill unused block table entries with NULL_BLOCK_ID (null block)
            # for CUDAGraph padding. Block 0 is reserved for padding.
            blk_table_tensor[num_reqs:num_reqs_padded].fill_(NULL_BLOCK_ID)
            return blk_table_tensor

        assert slot_mappings is not None
        block_table_gid_0 = _get_block_table(0)
        slot_mapping_gid_0 = slot_mappings[0]

        if self.routed_experts_initialized:
            attn_gid = self.routed_experts_attn_gid
            slot_mapping_attn = slot_mappings[attn_gid]
            self.slot_mapping = slot_mapping_attn[:num_tokens].cpu().numpy()
        num_computed_tokens_cpu = self.input_batch.num_computed_tokens_cpu_tensor[
            :num_reqs_padded
        ]
        num_prompt_tokens_cpu = self.input_batch.num_prompt_tokens_cpu_tensor[
            :num_reqs_padded
        ]
        seq_lens_cpu = self.optimistic_seq_lens_cpu[:num_reqs_padded]
        seq_lens_cpu_upper_bound = seq_lens_cpu

        # is_prefilling: True if request is still in prefill phase.
        # Used by mamba backends to distinguish actual decodes from
        # short extends.
        is_prefilling = num_computed_tokens_cpu < num_prompt_tokens_cpu

        if self.use_async_spec_decode:
            # GPU tensors are authoritative in async mode.
            seq_lens_cpu = None
            num_computed_tokens_cpu = None

        cm_base = CommonAttentionMetadata(
            query_start_loc=self.query_start_loc.gpu[: num_reqs_padded + 1],
            query_start_loc_cpu=self.query_start_loc.cpu[: num_reqs_padded + 1],
            seq_lens=self.seq_lens[:num_reqs_padded],
            _seq_lens_cpu=seq_lens_cpu,
            _num_computed_tokens_cpu=num_computed_tokens_cpu,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            num_reqs=num_reqs_padded,
            num_actual_tokens=num_tokens_padded,
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            block_table_tensor=block_table_gid_0,
            slot_mapping=slot_mapping_gid_0,
            causal=True,
            is_prefilling=is_prefilling,
            positions=self.positions[:num_tokens_padded],
        )

        if self.dcp_world_size > 1:
            self.dcp_local_seq_lens.cpu[:num_reqs] = get_dcp_local_seq_lens(
                self.optimistic_seq_lens_cpu[:num_reqs],
                self.dcp_world_size,
                self.dcp_rank,
                self.parallel_config.cp_kv_cache_interleave_size,
            )
            self.dcp_local_seq_lens.cpu[num_reqs:].fill_(0)
            self.dcp_local_seq_lens.copy_to_gpu(num_reqs_padded)

            cm_base.dcp_local_seq_lens = self.dcp_local_seq_lens.gpu[:num_reqs_padded]
            cm_base.dcp_local_seq_lens_cpu = self.dcp_local_seq_lens.cpu[
                :num_reqs_padded
            ]

        if logits_indices is not None and self.cache_config.kv_sharing_fast_prefill:
            cm_base.num_logits_indices = logits_indices.size(0)
            cm_base.logits_indices_padded = self._prepare_kv_sharing_fast_prefill(
                logits_indices
            )

        # Cache attention metadata builds across hybrid KV-cache groups
        # The only thing that changes between different hybrid KV-cache groups when the
        # same metadata builder and KVCacheSpec is the same is the block table, so we
        # can cache the attention metadata builds and just update the block table using
        # `builder.update_block_table` if the builder supports it.
        cached_attn_metadata: dict[
            tuple[KVCacheSpec, type[AttentionMetadataBuilder]], AttentionMetadata
        ] = {}

        def _build_attn_group_metadata(
            kv_cache_gid: int,
            attn_gid: int,
            common_attn_metadata: CommonAttentionMetadata,
            ubid: int | None = None,
        ) -> None:
            attn_group = self.attn_groups[kv_cache_gid][attn_gid]
            builder = attn_group.get_metadata_builder(ubid or 0)
            if isinstance(builder, TreeAttentionMetadataBuilder):
                builder.set_dynamic_parents(dynamic_tree_parents)
            kv_cache_spec = kv_cache_groups[kv_cache_gid].kv_cache_spec
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                kv_cache_spec = kv_cache_spec.kv_cache_specs[attn_group.layer_names[0]]
            cache_key = (kv_cache_spec, type(builder))

            cascade_attn_prefix_len = (
                cascade_attn_prefix_lens[kv_cache_gid][attn_gid]
                if cascade_attn_prefix_lens
                else 0
            )

            extra_attn_metadata_args = {}
            if (self.speculative_config is not None) and isinstance(
                builder, (Mamba2AttentionMetadataBuilder, GDNAttentionMetadataBuilder)
            ):
                assert ubid is None, "UBatching not supported with GDN yet"
                extra_attn_metadata_args = dict(
                    num_accepted_tokens=self.num_accepted_tokens.gpu[:num_reqs_padded],
                    num_decode_draft_tokens_cpu=self.num_decode_draft_tokens.cpu[
                        :num_reqs_padded
                    ],
                )
                if isinstance(builder, GDNAttentionMetadataBuilder):
                    extra_attn_metadata_args["xpu_cudagraph_runtime_mode"] = (
                        xpu_cudagraph_runtime_mode
                    )
                    extra_attn_metadata_args["tree_parents"] = dynamic_tree_parents

            if for_cudagraph_capture:
                sentinel = object()
                previous_graph_capturing = getattr(
                    builder, "_xpu_is_graph_capturing", sentinel
                )
                setattr(builder, "_xpu_is_graph_capturing", is_graph_capturing)
                try:
                    attn_metadata_i = builder.build_for_cudagraph_capture(
                        common_attn_metadata
                    )
                finally:
                    if previous_graph_capturing is sentinel:
                        delattr(builder, "_xpu_is_graph_capturing")
                    else:
                        setattr(
                            builder, "_xpu_is_graph_capturing", previous_graph_capturing
                        )
            elif (
                cache_key in cached_attn_metadata
                and builder.supports_update_block_table
            ):
                attn_metadata_i = builder.update_block_table(
                    cached_attn_metadata[cache_key],
                    common_attn_metadata.block_table_tensor,
                    common_attn_metadata.slot_mapping,
                )
            else:
                attn_metadata_i = builder.build(
                    common_prefix_len=cascade_attn_prefix_len,
                    common_attn_metadata=common_attn_metadata,
                    **extra_attn_metadata_args,
                )
                if builder.supports_update_block_table:
                    cached_attn_metadata[cache_key] = attn_metadata_i

            if (
                isinstance(builder, GDNAttentionMetadataBuilder)
                and attn_metadata_i.num_tree_nodes > 0
            ):
                assert self._xpu_ddtree_gdn_state_indices_by_group is not None
                assert self._xpu_ddtree_gdn_base_state_index_by_group is not None
                self._xpu_ddtree_gdn_state_indices_by_group[kv_cache_gid] = (
                    attn_metadata_i.tree_state_indices
                )
                source_indices = attn_metadata_i.tree_source_state_indices
                assert source_indices is not None
                self._xpu_ddtree_gdn_base_state_index_by_group[kv_cache_gid] = (
                    source_indices[:1]
                )

            if ubid is None:
                assert isinstance(attn_metadata, dict)
                attn_metadata_dict = attn_metadata
            else:
                assert isinstance(attn_metadata, list)
                attn_metadata_dict = attn_metadata[ubid]

            for layer_name in attn_group.layer_names:
                attn_metadata_dict[layer_name] = attn_metadata_i

        # Prepare the attention metadata for each KV cache group and make layers
        # in the same group share the same metadata.
        spec_decode_common_attn_metadata = None
        draft_common_attn_metadata_by_gid: dict[int, CommonAttentionMetadata] | None
        draft_common_attn_metadata_by_gid = None
        drafter = getattr(self, "drafter", None)
        draft_kv_cache_gids = getattr(drafter, "draft_kv_cache_gids", None)
        mixed_draft_kv_metadata = bool(draft_kv_cache_gids) and (
            isinstance(drafter, DFlashProposer)
            or os.environ.get("VLLM_XPU_SPEC_DECODE_MIXED_DRAFT_KV_METADATA", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        if mixed_draft_kv_metadata:
            draft_common_attn_metadata_by_gid = {}
        for kv_cache_gid, kv_cache_group in enumerate(kv_cache_groups):
            cm = copy(cm_base)  # shallow copy

            # Basically only the encoder seq_lens, block_table and slot_mapping change
            # for each kv_cache_group.
            cm.encoder_seq_lens, cm.encoder_seq_lens_cpu = self._get_encoder_seq_lens(
                num_scheduled_tokens or {},
                kv_cache_group.kv_cache_spec,
                num_reqs_padded,
                for_cudagraph_capture=for_cudagraph_capture,
            )
            if kv_cache_gid > 0:
                cm.block_table_tensor = _get_block_table(kv_cache_gid)
                cm.slot_mapping = slot_mappings[kv_cache_gid]

            if (
                draft_common_attn_metadata_by_gid is not None
                and kv_cache_gid in draft_kv_cache_gids
            ):
                draft_common_attn_metadata_by_gid[kv_cache_gid] = cm

            if self.speculative_config and spec_decode_common_attn_metadata is None:
                if (
                    isinstance(drafter, (EagleProposer, DFlashProposer))
                    or mixed_draft_kv_metadata
                ):
                    if drafter.kv_cache_gid == kv_cache_gid:
                        spec_decode_common_attn_metadata = cm
                else:
                    spec_decode_common_attn_metadata = cm

            for attn_gid in range(len(self.attn_groups[kv_cache_gid])):
                if ubatch_slices is not None:
                    for ubid, _cm in enumerate(split_attn_metadata(ubatch_slices, cm)):
                        _build_attn_group_metadata(kv_cache_gid, attn_gid, _cm, ubid)

                else:
                    _build_attn_group_metadata(kv_cache_gid, attn_gid, cm)

        if self.is_mm_prefix_lm:
            req_doc_ranges = {}

            # Gemma4 bidi: skip ranges that exceed the sliding
            # window. When image tokens > sliding_window, bidi causes
            # early image tokens to attend to the entire image
            # (e.g. 6 → 1092 targets), degrading spatial precision.
            # Per-range filtering keeps bidi for small images/video
            # frames while skipping oversized images.
            hf_text_config = self.model_config.hf_text_config
            _bidi_sw = getattr(hf_text_config, "sliding_window", None)

            for req_id in self.input_batch.req_ids:
                image_doc_ranges = []
                req_state = self.requests[req_id]
                for mm_feature in req_state.mm_features:
                    pos_info = mm_feature.mm_position
                    img_doc_range = pos_info.extract_embeds_range()
                    for r in img_doc_range:
                        if _bidi_sw is not None and (r[1] - r[0] + 1) > _bidi_sw:
                            continue
                        image_doc_ranges.append(r)
                req_idx = self.input_batch.req_id_to_index[req_id]
                req_doc_ranges[req_idx] = image_doc_ranges

            # Set mm_prefix_range for all attention metadata
            self._set_mm_prefix_range_for_metadata(attn_metadata, req_doc_ranges)

        if spec_decode_common_attn_metadata is not None and (
            num_reqs != num_reqs_padded or num_tokens != num_tokens_padded
        ):
            # Currently the drafter still only uses piecewise cudagraphs (and modifies
            # the attention metadata in directly), and therefore does not want to use
            # padded attention metadata.
            spec_decode_common_attn_metadata = (
                spec_decode_common_attn_metadata.unpadded(num_tokens, num_reqs)
            )
            if draft_common_attn_metadata_by_gid is not None:
                draft_common_attn_metadata_by_gid = {
                    gid: cm.unpadded(num_tokens, num_reqs)
                    for gid, cm in draft_common_attn_metadata_by_gid.items()
                }

        if (
            spec_decode_common_attn_metadata is not None
            and draft_common_attn_metadata_by_gid is not None
        ):
            spec_decode_common_attn_metadata._draft_common_attn_metadata_by_gid = (  # type: ignore[attr-defined]  # noqa: E501
                draft_common_attn_metadata_by_gid
            )

        return attn_metadata, spec_decode_common_attn_metadata

    def _compute_cascade_attn_prefix_lens(
        self,
        num_scheduled_tokens: np.ndarray,
        num_computed_tokens: np.ndarray,
        num_common_prefix_blocks: list[int],
    ) -> list[list[int]] | None:
        """
        :return: Optional[cascade_attn_prefix_lens]
            cascade_attn_prefix_lens is 2D: ``[kv_cache_group_id][attn_group_idx]``,
            None if we should not use cascade attention
        """

        use_cascade_attn = False
        num_kv_cache_groups = len(self.kv_cache_config.kv_cache_groups)
        cascade_attn_prefix_lens: list[list[int]] = [
            [] for _ in range(num_kv_cache_groups)
        ]

        for kv_cache_gid in range(num_kv_cache_groups):
            for attn_group in self.attn_groups[kv_cache_gid]:
                if isinstance(attn_group.kv_cache_spec, EncoderOnlyAttentionSpec):
                    cascade_attn_prefix_len = 0
                else:
                    # 0 if cascade attention should not be used
                    cascade_attn_prefix_len = self._compute_cascade_attn_prefix_len(
                        num_scheduled_tokens,
                        num_computed_tokens,
                        num_common_prefix_blocks[kv_cache_gid],
                        attn_group.kv_cache_spec,
                        attn_group.get_metadata_builder(),
                    )
                cascade_attn_prefix_lens[kv_cache_gid].append(cascade_attn_prefix_len)
                use_cascade_attn |= cascade_attn_prefix_len > 0

        return cascade_attn_prefix_lens if use_cascade_attn else None

    def _compute_cascade_attn_prefix_len(
        self,
        num_scheduled_tokens: np.ndarray,
        num_computed_tokens: np.ndarray,
        num_common_prefix_blocks: int,
        kv_cache_spec: KVCacheSpec,
        attn_metadata_builder: AttentionMetadataBuilder,
    ) -> int:
        """Compute the length of the common prefix for cascade attention.

        NOTE(woosuk): The common prefix length returned by this function
        represents the length used specifically for cascade attention, not the
        actual number of tokens shared between requests. When cascade attention
        is disabled (use_cascade=False), this function returns 0 even if
        requests share common tokens. Additionally, the common prefix length is
        truncated to a multiple of the block size and may be further truncated
        due to implementation details explained below.

        Args:
            num_scheduled_tokens: Number of tokens scheduled per request.
            num_common_prefix_blocks: Number of shared KV cache blocks.

        Returns:
            int: Length of common prefix in tokens.
        """

        common_prefix_len = num_common_prefix_blocks * kv_cache_spec.block_size
        if common_prefix_len == 0:
            # Common case.
            return 0

        # NOTE(woosuk): Cascade attention uses two attention kernels: one
        # for the common prefix and the other for the rest. For the first
        # kernel, we concatenate all the query tokens (possibly from
        # different requests) and treat them as if they are from the same
        # request. Then, we use bi-directional attention to process the
        # common prefix in the KV cache. Importantly, this means that the
        # first kernel does not do any masking.

        # Consider the following example:
        # Request 1's input query: [D, E, X]
        # Request 1's kv cache: [A, B, C, D, E, X]
        # Request 1's num_computed_tokens: 3 (i.e., [A, B, C])
        # Request 2's input query: [E, Y]
        # Request 2's kv cache: [A, B, C, D, E, Y]
        # Request 2's num_computed_tokens: 4 (i.e., [A, B, C, D])

        # If we use [A, B, C, D, E] as the common prefix, then the
        # first kernel will compute the bi-directional attention between
        # input query [D, E, X, E, Y] and common prefix [A, B, C, D, E].
        # However, this is wrong because D in Request 1 should not attend to
        # E in the common prefix (i.e., we need masking).
        # To avoid this, [A, B, C, D] should be the common prefix.
        # That is, the common prefix should be capped by the minimum
        # num_computed_tokens among the requests, and plus one to include
        # the first token of the query.

        # In practice, we use [A, B, C] as the common prefix, instead of
        # [A, B, C, D] (i.e., the common prefix is capped by the minimum
        # num_computed_tokens, without plus one).
        # This is because of an implementation detail: We want to always
        # use two kernels for cascade attention. Let's imagine:
        # Request 3's input query: [D]
        # Request 3's kv cache: [A, B, C, D]
        # Request 3's num_computed_tokens: 3 (i.e., [A, B, C])
        # If we use [A, B, C, D] as the common prefix for Request 1-3,
        # then Request 3 will be processed only by the first kernel,
        # and the second kernel will get an empty input. While this is not
        # a fundamental problem, our current implementation does not support
        # this case.
        common_prefix_len = min(common_prefix_len, num_computed_tokens.min())
        # common_prefix_len should be a multiple of the block size.
        common_prefix_len = (
            common_prefix_len // kv_cache_spec.block_size * kv_cache_spec.block_size
        )
        use_sliding_window = isinstance(kv_cache_spec, SlidingWindowSpec) or (
            isinstance(kv_cache_spec, FullAttentionSpec)
            and kv_cache_spec.sliding_window is not None
        )
        use_local_attention = isinstance(kv_cache_spec, ChunkedLocalAttentionSpec) or (
            isinstance(kv_cache_spec, FullAttentionSpec)
            and kv_cache_spec.attention_chunk_size is not None
        )
        assert isinstance(kv_cache_spec, AttentionSpec)
        use_cascade = attn_metadata_builder.use_cascade_attention(
            common_prefix_len=common_prefix_len,
            query_lens=num_scheduled_tokens,
            num_query_heads=self.num_query_heads,
            num_kv_heads=kv_cache_spec.num_kv_heads,
            use_alibi=self.use_alibi,
            use_sliding_window=use_sliding_window,
            use_local_attention=use_local_attention,
            num_sms=self.num_sms,
            dcp_world_size=self.dcp_world_size,
        )
        return common_prefix_len if use_cascade else 0

    def _calc_mrope_positions(self, scheduler_output: "SchedulerOutput"):
        mrope_pos_ptr = 0
        for index, req_id in enumerate(self.input_batch.req_ids):
            req = self.requests[req_id]
            assert req.mrope_positions is not None

            num_computed_tokens = self.input_batch.num_computed_tokens_cpu[index]
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            num_prompt_tokens = length_from_prompt_token_ids_or_embeds(
                req.prompt_token_ids, req.prompt_embeds
            )

            if num_computed_tokens + num_scheduled_tokens > num_prompt_tokens:
                prompt_part_len = max(0, num_prompt_tokens - num_computed_tokens)
                completion_part_len = max(0, num_scheduled_tokens - prompt_part_len)
            else:
                prompt_part_len = num_scheduled_tokens
                completion_part_len = 0

            assert num_scheduled_tokens == prompt_part_len + completion_part_len

            if prompt_part_len > 0:
                # prompt's mrope_positions are pre-computed
                dst_start = mrope_pos_ptr
                dst_end = mrope_pos_ptr + prompt_part_len
                src_start = num_computed_tokens
                src_end = num_computed_tokens + prompt_part_len

                self.mrope_positions.cpu[:, dst_start:dst_end] = req.mrope_positions[
                    :, src_start:src_end
                ]
                mrope_pos_ptr += prompt_part_len

            if completion_part_len > 0:
                # compute completion's mrope_positions on-the-fly
                dst_start = mrope_pos_ptr
                dst_end = mrope_pos_ptr + completion_part_len

                assert req.mrope_position_delta is not None
                MRotaryEmbedding.get_next_input_positions_tensor(
                    out=self.mrope_positions.np,
                    out_offset=dst_start,
                    mrope_position_delta=req.mrope_position_delta,
                    context_len=num_computed_tokens + prompt_part_len,
                    num_new_tokens=completion_part_len,
                )

                mrope_pos_ptr += completion_part_len

    def _calc_xdrope_positions(self, scheduler_output: "SchedulerOutput"):
        xdrope_pos_ptr = 0
        for index, req_id in enumerate(self.input_batch.req_ids):
            req = self.requests[req_id]
            assert req.xdrope_positions is not None

            num_computed_tokens = self.input_batch.num_computed_tokens_cpu[index]
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            num_prompt_tokens = length_from_prompt_token_ids_or_embeds(
                req.prompt_token_ids, req.prompt_embeds
            )

            if num_computed_tokens + num_scheduled_tokens > num_prompt_tokens:
                prompt_part_len = max(0, num_prompt_tokens - num_computed_tokens)
                completion_part_len = max(0, num_scheduled_tokens - prompt_part_len)
            else:
                prompt_part_len = num_scheduled_tokens
                completion_part_len = 0

            assert num_scheduled_tokens == prompt_part_len + completion_part_len

            if prompt_part_len > 0:
                # prompt's xdrope_positions are pre-computed
                dst_start = xdrope_pos_ptr
                dst_end = xdrope_pos_ptr + prompt_part_len
                src_start = num_computed_tokens
                src_end = num_computed_tokens + prompt_part_len

                self.xdrope_positions.cpu[:, dst_start:dst_end] = req.xdrope_positions[
                    :, src_start:src_end
                ]
                xdrope_pos_ptr += prompt_part_len

            if completion_part_len > 0:
                # compute completion's xdrope_positions on-the-fly
                dst_start = xdrope_pos_ptr
                dst_end = xdrope_pos_ptr + completion_part_len

                XDRotaryEmbedding.get_next_input_positions_tensor(
                    out=self.xdrope_positions.np,
                    out_offset=dst_start,
                    context_len=num_computed_tokens + prompt_part_len,
                    num_new_tokens=completion_part_len,
                )

                xdrope_pos_ptr += completion_part_len

    def _calc_spec_decode_metadata(
        self,
        num_draft_tokens: np.ndarray,
        cu_num_scheduled_tokens: np.ndarray,
        tree_parent_rows: dict[str, list[int]] | None = None,
        tree_depth_rows: dict[str, list[int]] | None = None,
    ) -> SpecDecodeMetadata:
        # Inputs:
        # cu_num_scheduled_tokens:  [  4, 104, 107, 207, 209]
        # num_draft_tokens:         [  3,   0,   2,   0,   1]
        # Outputs:
        # cu_num_draft_tokens:      [  3,   3,   5,   5,   6]
        # logits_indices:           [  0,   1,   2,   3, 103, 104, 105, 106,
        #                            206, 207, 208]
        # target_logits_indices:    [  0,   1,   2,   5,   6,   9]
        # bonus_logits_indices:     [  3,   4,   7,   8,  10]

        draft_only = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        tree_parent_indices = None
        tree_depths = None
        if tree_parent_rows is not None or tree_depth_rows is not None:
            if tree_parent_rows is None or tree_depth_rows is None:
                raise ValueError(
                    "DDTree parent and depth metadata must travel together"
                )
            if len(self.input_batch.req_ids) != 1:
                raise NotImplementedError(
                    "The first DDTree sampler endpoint supports one request"
                )
            req_id = self.input_batch.req_ids[0]
            parents = tree_parent_rows.get(req_id)
            depths = tree_depth_rows.get(req_id)
            if parents is None or depths is None:
                raise ValueError(f"Missing DDTree topology for request {req_id}")
            expected_rows = int(num_draft_tokens[0]) + 1
            if len(parents) != expected_rows or len(depths) != expected_rows:
                raise ValueError(
                    f"DDTree topology mismatch for request {req_id}: "
                    f"expected={expected_rows}, parents={len(parents)}, "
                    f"depths={len(depths)}"
                )
            tree_parent_indices = torch.tensor(
                parents, dtype=torch.int32, device=self.device
            )
            tree_depths = torch.tensor(depths, dtype=torch.int32, device=self.device)

        # Compute the logits indices.
        # [4, 1, 3, 1, 2]
        scheduled_sampled_tokens = num_draft_tokens + 1

        if draft_only:
            # In draft-only verifier mode the target still executes the full
            # speculative input group, including the final draft input row so a
            # fully accepted draft has state to promote.  The sampler only
            # consumes the k verifier rows, never the target-owned bonus row.
            selected_sampled_tokens = num_draft_tokens
            cu_num_sampled_tokens = self._get_cumsum_and_arange(
                selected_sampled_tokens,
                self._arange_scratch,
                cumsum_dtype=np.int32,
            )
            group_starts = cu_num_scheduled_tokens - scheduled_sampled_tokens
            logits_indices = np.repeat(group_starts, selected_sampled_tokens)
            if cu_num_sampled_tokens[-1] > 0:
                logits_indices += self._arange_scratch[: cu_num_sampled_tokens[-1]]
            bonus_logits_indices = np.empty((0,), dtype=np.int32)

            cu_num_draft_tokens = self._get_cumsum_and_arange(
                num_draft_tokens, self._arange_scratch, cumsum_dtype=np.int32
            )
            target_logits_indices = np.repeat(
                cu_num_sampled_tokens - selected_sampled_tokens,
                num_draft_tokens,
            )
            if cu_num_draft_tokens[-1] > 0:
                target_logits_indices += self._arange_scratch[: cu_num_draft_tokens[-1]]

            # The draft token verified by a target row is the next input token
            # in the scheduled group, including the last draft token whose
            # logits are deliberately not sampled as a bonus.
            draft_token_indices = logits_indices + 1

            cu_num_draft_tokens_t = torch.from_numpy(cu_num_draft_tokens).to(
                self.device, non_blocking=True
            )
            cu_num_sampled_tokens_t = torch.from_numpy(cu_num_sampled_tokens).to(
                self.device, non_blocking=True
            )
            logits_indices_t = torch.from_numpy(logits_indices).to(
                self.device, non_blocking=True
            )
            target_logits_indices_t = torch.from_numpy(target_logits_indices).to(
                self.device, non_blocking=True
            )
            bonus_logits_indices_t = torch.from_numpy(bonus_logits_indices).to(
                self.device, non_blocking=True
            )
            draft_token_ids = self.input_ids.gpu[draft_token_indices]

            return SpecDecodeMetadata(
                draft_token_ids=draft_token_ids,
                num_draft_tokens=num_draft_tokens.tolist(),
                cu_num_draft_tokens=cu_num_draft_tokens_t,
                cu_num_sampled_tokens=cu_num_sampled_tokens_t,
                target_logits_indices=target_logits_indices_t,
                bonus_logits_indices=bonus_logits_indices_t,
                logits_indices=logits_indices_t,
                tree_parent_indices=tree_parent_indices,
                tree_depths=tree_depths,
            )

        num_sampled_tokens = scheduled_sampled_tokens

        # Step 1.
        # cu_num_sampled_tokens: [4, 5, 8, 9, 11]
        # _arange_scratch[:11]: [0, 1, 2, 3, 0, 0, 1, 2, 0, 0, 1]
        cu_num_sampled_tokens = self._get_cumsum_and_arange(
            num_sampled_tokens, self._arange_scratch, cumsum_dtype=np.int32
        )
        # Step 2. [0, 0, 0, 0, 103, 104, 104, 104, 206, 207, 207]
        logits_indices = np.repeat(
            cu_num_scheduled_tokens - num_sampled_tokens, num_sampled_tokens
        )
        # Step 3. [0, 1, 2, 3, 103, 104, 105, 106, 206, 207, 208]
        logits_indices += self._arange_scratch[: cu_num_sampled_tokens[-1]]

        # Compute the bonus logits indices.
        bonus_logits_indices = cu_num_sampled_tokens - 1

        # Compute the draft logits indices.
        # cu_num_draft_tokens: [3, 3, 5, 5, 6]
        # _arange_scratch[:6]: [0, 1, 2, 0, 1, 0]
        cu_num_draft_tokens = self._get_cumsum_and_arange(
            num_draft_tokens, self._arange_scratch, cumsum_dtype=np.int32
        )
        # [0, 0, 0, 5, 5, 9]
        target_logits_indices = np.repeat(
            cu_num_sampled_tokens - num_sampled_tokens, num_draft_tokens
        )
        # [0, 1, 2, 5, 6, 9]
        target_logits_indices += self._arange_scratch[: cu_num_draft_tokens[-1]]

        # TODO: Optimize the CPU -> GPU copy.
        cu_num_draft_tokens = torch.from_numpy(cu_num_draft_tokens).to(
            self.device, non_blocking=True
        )
        cu_num_sampled_tokens = torch.from_numpy(cu_num_sampled_tokens).to(
            self.device, non_blocking=True
        )
        logits_indices = torch.from_numpy(logits_indices).to(
            self.device, non_blocking=True
        )
        target_logits_indices = torch.from_numpy(target_logits_indices).to(
            self.device, non_blocking=True
        )
        bonus_logits_indices = torch.from_numpy(bonus_logits_indices).to(
            self.device, non_blocking=True
        )

        # Compute the draft token ids.
        # draft_token_indices:      [  1,   2,   3, 105, 106, 208]
        draft_token_ids = self.input_ids.gpu[logits_indices]
        draft_token_ids = draft_token_ids[target_logits_indices + 1]

        return SpecDecodeMetadata(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens.tolist(),
            cu_num_draft_tokens=cu_num_draft_tokens,
            cu_num_sampled_tokens=cu_num_sampled_tokens,
            target_logits_indices=target_logits_indices,
            bonus_logits_indices=bonus_logits_indices,
            logits_indices=logits_indices,
            tree_parent_indices=tree_parent_indices,
            tree_depths=tree_depths,
        )

    def _prepare_kv_sharing_fast_prefill(
        self,
        logits_indices: torch.Tensor,
    ) -> torch.Tensor:
        assert self.kv_sharing_fast_prefill_logits_indices is not None
        num_logits = logits_indices.shape[0]
        assert num_logits > 0
        self.kv_sharing_fast_prefill_logits_indices[:num_logits].copy_(logits_indices)
        # There might have leftover indices in logits_indices[num_logits:]
        # from previous iterations, whose values may be greater than the
        # batch size in the current iteration. To ensure indices are always
        # valid, we fill the padded indices with the last index.
        self.kv_sharing_fast_prefill_logits_indices[num_logits:].fill_(
            logits_indices[-1].item()
        )
        # Dispatch for the decoder portion of the model.
        _, batch_desc = self.cudagraph_dispatcher.dispatch(
            num_logits, invalid_modes={CUDAGraphMode.FULL}
        )
        num_logits_padded = batch_desc.num_tokens
        logits_indices_padded = self.kv_sharing_fast_prefill_logits_indices[
            :num_logits_padded
        ]
        return logits_indices_padded

    def _batch_mm_inputs_from_scheduler(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> tuple[
        list[str],
        list[tuple[str, MultiModalKwargsItem]],
        list[tuple[str, PlaceholderRange]],
    ]:
        """Batch multimodal inputs from scheduled encoder inputs.

        Args:
            scheduler_output: The scheduler output containing scheduled encoder
                inputs.

        Returns:
            A tuple of (mm_hashes, mm_kwargs, mm_lora_refs) where:
            - mm_hashes: List of multimodal hashes for each item
            - mm_kwargs: List of multimodal kwargs for each item
            - mm_lora_refs: List of (req_id, placeholder_range) for each item
        """
        scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
        if not scheduled_encoder_inputs:
            return [], [], []

        mm_hashes = list[str]()
        mm_kwargs = list[tuple[str, MultiModalKwargsItem]]()
        # Multimodal LoRA reference info to map each multimodal item
        # back to its request & position
        mm_lora_refs = list[tuple[str, PlaceholderRange]]()
        for req_id, encoder_input_ids in scheduled_encoder_inputs.items():
            req_state = self.requests[req_id]

            for mm_input_id in encoder_input_ids:
                mm_feature = req_state.mm_features[mm_input_id]
                if mm_feature.data is None:
                    continue

                mm_hashes.append(mm_feature.identifier)
                mm_kwargs.append((mm_feature.modality, mm_feature.data))
                mm_lora_refs.append((req_id, mm_feature.mm_position))

        return mm_hashes, mm_kwargs, mm_lora_refs

    def _execute_mm_encoder(
        self, scheduler_output: "SchedulerOutput"
    ) -> list[torch.Tensor]:
        mm_hashes, mm_kwargs, mm_lora_refs = self._batch_mm_inputs_from_scheduler(
            scheduler_output
        )

        if not mm_kwargs:
            return []

        # `prompt_embeds` is a passthrough modality, the tensor is already in
        # the model embedding space, so no encoder runs. Inject each
        # `prompt_embeds` tensor directly into the encoder cache here so that
        # `_gather_mm_embeddings` can splice it via the standard `is_mm_embed`
        # path.
        pe_indices = [
            i
            for i, (modality, _) in enumerate(mm_kwargs)
            if modality == "prompt_embeds"
        ]
        if pe_indices:
            for i in pe_indices:
                pe_tensor = mm_kwargs[i][1]["embedding"].data
                assert isinstance(pe_tensor, torch.Tensor)

                self.encoder_cache[mm_hashes[i]] = pe_tensor.to(self.device)
                self.maybe_save_ec_to_connector(self.encoder_cache, mm_hashes[i])
            # Filter out `prompt_embeds` items from mm_kwargs/mm_hashes/mm_lora_refs
            # since they don't require further encoder processing.
            mm_hashes = [h for i, h in enumerate(mm_hashes) if i not in pe_indices]
            mm_kwargs = [k for i, k in enumerate(mm_kwargs) if i not in pe_indices]
            mm_lora_refs = [
                r for i, r in enumerate(mm_lora_refs) if i not in pe_indices
            ]
            if not mm_kwargs:
                return []  # nothing left to encode after filtering out `prompt_embeds`

        should_time = bool(
            self.observability_config
            and self.observability_config.enable_mm_processor_stats
            and scheduler_output.scheduled_encoder_inputs
        )

        # Batch mm inputs as much as we can: if a request in the batch has
        # multiple modalities or a different modality than the previous one,
        # we process it separately to preserve item order.
        # FIXME(ywang96): This is a hacky way to deal with multiple modalities
        # in the same batch while still being able to benefit from batching
        # multimodal inputs. The proper solution should be reordering the
        # encoder outputs.
        model = cast(SupportsMultiModal, self.model)

        if self.lora_config and self.lora_manager.supports_tower_connector_lora():
            # Build LoRA mappings independently for encoder inputs
            # (encoder batch structure is different from main batch)
            prompt_lora_mapping = []
            token_lora_mapping = []
            lora_requests = set()
            encoder_token_counts = []

            for req_id, pos_info in mm_lora_refs:
                req_idx = self.input_batch.req_id_to_index[req_id]
                lora_id = int(self.input_batch.request_lora_mapping[req_idx])

                # Prefer pos_info.get_num_embeds to count precise MM embedding tokens.
                num_tokens = self.model.get_num_mm_encoder_tokens(  # type: ignore[attr-defined]
                    pos_info.get_num_embeds()
                )
                prompt_lora_mapping.append(lora_id)
                token_lora_mapping.extend([lora_id] * num_tokens)
                encoder_token_counts.append(num_tokens)

                if lora_id > 0:
                    lora_request = self.input_batch.lora_id_to_lora_request.get(lora_id)
                    if lora_request is not None:
                        lora_requests.add(lora_request)

            # Set tower adapter mapping
            tower_mapping = LoRAMapping(
                tuple(token_lora_mapping),
                tuple(prompt_lora_mapping),
                is_prefill=True,
                type=LoRAMappingType.TOWER,
            )
            self.lora_manager.set_active_adapters(lora_requests, tower_mapping)

            # Only set connector mapping if the model actually has a connector.
            # Some multimodal models inherit a stub `get_num_mm_connector_tokens`
            # from `SupportsMultiModal`, which returns None and should not be
            # treated as a signal that connector LoRA is supported.
            mm_mapping = (
                self.model.get_mm_mapping()  # type: ignore[attr-defined]
                if hasattr(self.model, "get_mm_mapping")
                else None
            )
            if (
                mm_mapping is not None
                and mm_mapping.connector
                and hasattr(self.model, "get_num_mm_connector_tokens")
            ):
                post_op_counts = [
                    self.model.get_num_mm_connector_tokens(num_tokens)  # type: ignore[attr-defined]
                    for num_tokens in encoder_token_counts
                ]

                connector_token_mapping = np.repeat(
                    np.array(prompt_lora_mapping, dtype=np.int32),
                    np.array(post_op_counts, dtype=np.int32),
                )
                connector_mapping = LoRAMapping(
                    index_mapping=tuple(connector_token_mapping.tolist()),
                    prompt_mapping=tuple(prompt_lora_mapping),
                    is_prefill=True,
                    type=LoRAMappingType.CONNECTOR,
                )

                self.lora_manager.set_active_adapters(
                    lora_requests,
                    connector_mapping,
                )

        encoder_outputs: list[torch.Tensor] = []
        # Track the current index in mm_kwargs/mm_lora_refs to map groups to request IDs
        current_item_idx = 0
        for modality, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(
            mm_kwargs,
            device=self.device,
            pin_memory=self.pin_memory,
        ):
            batch_outputs: MultiModalEmbeddings

            # EVS and dynamic res video related change.
            # (ekhvedchenia): Temporary hack to limit peak memory usage when
            # processing multimodal data. This solves the issue with scheduler
            # putting too many video samples into a single batch. Scheduler
            # uses pruned vision tokens count to compare it versus compute
            # budget which is incorrect (Either input media size or non-pruned
            # output vision tokens count should be considered)
            # dynamic res video for nemotron temporarily uses this hack via
            # requires_sequential_video_encoding
            # because it doesn't yet support video batching.
            # TODO(ywang96): Fix memory profiling to take EVS into account and
            # remove this hack.
            if (
                (
                    self.is_multimodal_pruning_enabled
                    or self.requires_sequential_video_encoding
                )
                and modality == "video"
                and num_items > 1
            ):
                batch_outputs_lst = list[torch.Tensor]()
                for video_idx in range(num_items):
                    video_mm_kwargs_item = mm_kwargs[current_item_idx + video_idx]
                    with self.timed_encoder_operation(
                        should_time, mm_lora_refs, current_item_idx + video_idx, 1
                    ):
                        _, _, micro_batch_mm_inputs = next(
                            group_and_batch_mm_kwargs(
                                [video_mm_kwargs_item],
                                device=self.device,
                                pin_memory=self.pin_memory,
                            )
                        )

                        micro_batch_outputs = model.embed_multimodal(
                            **micro_batch_mm_inputs
                        )

                        batch_outputs_lst.extend(micro_batch_outputs)

                batch_outputs = batch_outputs_lst
            else:
                # Run the encoder.
                # `batch_outputs` is either of the following:
                # 1. A tensor of shape (num_items, feature_size, hidden_size)
                # in case feature_size is fixed across all multimodal items.
                # 2. A list or tuple (length: num_items) of tensors,
                # each of shape (feature_size, hidden_size) in case the feature
                # size is dynamic depending on the input multimodal items.

                with self.timed_encoder_operation(
                    should_time, mm_lora_refs, current_item_idx, num_items
                ):
                    cudagraph_output = None
                    if (
                        self.encoder_cudagraph_manager is not None
                        and self.encoder_cudagraph_manager.supports_modality(modality)
                    ):
                        cudagraph_output = self.encoder_cudagraph_manager.execute(
                            mm_kwargs_batch,
                        )

                    if cudagraph_output is not None:
                        batch_outputs = cudagraph_output
                    else:
                        batch_outputs = model.embed_multimodal(**mm_kwargs_batch)

            sanity_check_mm_encoder_outputs(batch_outputs, expected_num_items=num_items)
            encoder_outputs.extend(batch_outputs)

            current_item_idx += num_items

        # Cache the encoder outputs by mm_hash
        for mm_hash, output in zip(mm_hashes, encoder_outputs):
            self.encoder_cache[mm_hash] = output
            logger.debug("Finish execute for mm hash %s", mm_hash)
            self.maybe_save_ec_to_connector(self.encoder_cache, mm_hash)

        return encoder_outputs

    def _gather_mm_embeddings(
        self,
        scheduler_output: "SchedulerOutput",
        shift_computed_tokens: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens

        mm_embeds = list[torch.Tensor]()
        is_mm_embed = torch.zeros(
            total_num_scheduled_tokens, dtype=torch.bool, device="cpu"
        )

        req_start_idx = 0
        should_sync_mrope_positions = False
        should_sync_xdrope_positions = False

        for req_id in self.input_batch.req_ids:
            mm_embeds_req: list[torch.Tensor] = []

            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            req_state = self.requests[req_id]
            num_computed_tokens = req_state.num_computed_tokens + shift_computed_tokens

            for mm_feature in req_state.mm_features:
                pos_info = mm_feature.mm_position
                start_pos = pos_info.offset
                num_encoder_tokens = pos_info.length

                # The encoder output is needed if the two ranges overlap:
                # [num_computed_tokens,
                #  num_computed_tokens + num_scheduled_tokens) and
                # [start_pos, start_pos + num_encoder_tokens)
                if start_pos >= num_computed_tokens + num_scheduled_tokens:
                    # The encoder output is not needed in this step.
                    break
                if start_pos + num_encoder_tokens <= num_computed_tokens:
                    # The encoder output is already processed and stored
                    # in the decoder's KV cache.
                    continue

                start_idx = max(num_computed_tokens - start_pos, 0)
                end_idx = min(
                    num_computed_tokens - start_pos + num_scheduled_tokens,
                    num_encoder_tokens,
                )
                assert start_idx < end_idx
                curr_embeds_start, curr_embeds_end = (
                    pos_info.get_embeds_indices_in_range(start_idx, end_idx)
                )
                # If there are no embeddings in the current range, we skip
                # gathering the embeddings.
                if curr_embeds_start == curr_embeds_end:
                    continue

                mm_hash = mm_feature.identifier
                encoder_output = self.encoder_cache.get(mm_hash, None)
                assert encoder_output is not None, f"Encoder cache miss for {mm_hash}."

                if (is_embed := pos_info.is_embed) is not None:
                    is_embed = is_embed[start_idx:end_idx]
                    mm_embeds_item = encoder_output[curr_embeds_start:curr_embeds_end]
                else:
                    mm_embeds_item = encoder_output[start_idx:end_idx]

                req_start_pos = req_start_idx + start_pos - num_computed_tokens
                # OR mask for overlapping mm_features (use_audio_in_video)
                if is_embed is None:
                    is_mm_embed[req_start_pos + start_idx : req_start_pos + end_idx] = (
                        True
                    )
                else:
                    is_mm_embed[
                        req_start_pos + start_idx : req_start_pos + end_idx
                    ] |= is_embed
                mm_embeds_req.append(mm_embeds_item)

            if self.is_multimodal_pruning_enabled and self.uses_mrope:
                assert req_state.mrope_positions is not None
                should_sync_mrope_positions = True
                mm_embeds_req, new_mrope_positions, new_delta = (
                    self.model.recompute_mrope_positions(
                        input_ids=req_state.prompt_token_ids,
                        multimodal_embeddings=mm_embeds_req,
                        mrope_positions=req_state.mrope_positions,
                        num_computed_tokens=req_state.num_computed_tokens,
                    )
                )
                req_state.mrope_positions.copy_(new_mrope_positions)
                req_state.mrope_position_delta = new_delta

            mm_embeds.extend(mm_embeds_req)
            req_start_idx += num_scheduled_tokens

        if should_sync_mrope_positions:
            self._calc_mrope_positions(scheduler_output)
            self.mrope_positions.copy_to_gpu(total_num_scheduled_tokens)

        if should_sync_xdrope_positions:
            self._calc_xdrope_positions(scheduler_output)
            self.xdrope_positions.copy_to_gpu(total_num_scheduled_tokens)

        return mm_embeds, is_mm_embed

    def get_model(self) -> nn.Module:
        if not hasattr(self, "model"):
            raise ValueError("Cannot get model before model has been initialized")
        if isinstance(self.model, (CUDAGraphWrapper, UBatchWrapper)):
            # get raw model out of the cudagraph wrapper.
            return self.model.unwrap()
        return self.model

    def get_supported_generation_tasks(self) -> list[GenerationTask]:
        model = self.get_model()
        supported_tasks = list[GenerationTask]()

        if is_text_generation_model(model):
            supported_tasks.append("generate")

        if supports_transcription(model):
            if model.supports_transcription_only:
                return ["transcription"]

            supported_tasks.append("transcription")

        if supports_realtime(model):
            supported_tasks.append("realtime")

        return supported_tasks

    def get_supported_pooling_tasks(self) -> list[PoolingTask]:
        model = self.get_model()
        if not is_pooling_model(model):
            return []

        return list(model.pooler.get_supported_tasks())

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks = list[SupportedTask]()

        if self.model_config.runner_type == "generate":
            tasks.extend(self.get_supported_generation_tasks())
        if self.model_config.runner_type == "pooling":
            tasks.extend(self.get_supported_pooling_tasks())

        return tuple(tasks)

    def sync_and_slice_intermediate_tensors(
        self,
        num_tokens: int,
        intermediate_tensors: IntermediateTensors | None,
        sync_self: bool,
    ) -> IntermediateTensors:
        assert self.intermediate_tensors is not None

        tp = self.vllm_config.parallel_config.tensor_parallel_size
        is_rs = is_residual_scattered_for_sp(self.vllm_config, num_tokens)

        # When sequence parallelism is enabled, the "residual" tensor is sharded
        # across tensor parallel ranks, so each rank only needs its own slice.
        if sync_self:
            assert intermediate_tensors is not None
            for k, v in intermediate_tensors.items():
                is_scattered = k == "residual" and is_rs
                copy_len = num_tokens // tp if is_scattered else num_tokens
                self.intermediate_tensors[k][:copy_len].copy_(
                    v[:copy_len], non_blocking=True
                )

        return IntermediateTensors(
            {
                k: v[: num_tokens // tp]
                if k == "residual" and is_rs
                else v[:num_tokens]
                for k, v in self.intermediate_tensors.items()
            }
        )

    def eplb_step(self, is_dummy: bool = False, is_profile: bool = False) -> None:
        """
        Step for the EPLB (Expert Parallelism Load Balancing) state.
        """
        if not self.parallel_config.enable_eplb or self.eep_eplb_suppressed:
            return

        assert self.eplb_state is not None
        model = self.get_model()
        assert is_mixture_of_experts(model)
        self.eplb_state.step(
            is_dummy,
            is_profile,
            log_stats=self.parallel_config.eplb_config.log_balancedness,
        )

    def setup_eplb_from_mapping(
        self,
        expanded_physical_to_logical: torch.Tensor,
        old_num_physical_experts: int,
    ) -> None:
        model = self.get_model()
        assert is_mixture_of_experts(model)

        self.eplb_state = EplbState.from_mapping(
            model=model,
            model_config=self.model_config,
            device=self.device,
            parallel_config=self.parallel_config,
            expanded_physical_to_logical=expanded_physical_to_logical,
            num_valid_physical_experts=old_num_physical_experts,
        )

    def _pool(
        self,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: int,
        num_scheduled_tokens_np: np.ndarray,
        kv_connector_output: KVConnectorOutput | None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        num_reqs = self.input_batch.num_reqs
        assert num_reqs == len(self.input_batch.pooling_params), (
            "Either all or none of the requests in a batch must be pooling request"
        )

        hidden_states = hidden_states[:num_scheduled_tokens]
        seq_lens_cpu = self.optimistic_seq_lens_cpu[:num_reqs]

        pooling_metadata = self.input_batch.get_pooling_metadata()
        pooling_metadata.build_pooling_cursor(
            num_scheduled_tokens_np,
            seq_lens_cpu,
            device=hidden_states.device,
            query_start_loc_gpu=self.query_start_loc.gpu[: num_reqs + 1],
        )

        model = cast(VllmModelForPooling, self.model)
        raw_pooler_output: PoolerOutput = model.pooler(
            hidden_states=hidden_states, pooling_metadata=pooling_metadata
        )

        finished_mask = [
            seq_len == prompt_len
            for seq_len, prompt_len in zip(seq_lens_cpu, pooling_metadata.prompt_lens)
        ]
        raw_pooler_output = self.late_interaction_runner.postprocess_pooler_output(
            raw_pooler_output=raw_pooler_output,
            pooling_params=pooling_metadata.pooling_params,
            req_ids=self.input_batch.req_ids,
            finished_mask=finished_mask,
        )

        model_runner_output = ModelRunnerOutput(
            req_ids=self.input_batch.req_ids.copy(),
            req_id_to_index=self.input_batch.req_id_to_index.copy(),
            kv_connector_output=kv_connector_output,
        )

        if raw_pooler_output is None or not any(finished_mask):
            model_runner_output.pooler_output = [None] * num_reqs
            return model_runner_output

        if not current_platform.is_cuda_alike():
            # cpu/xpu runners cannot use the CUDA stream/event-based wrapper.
            model_runner_output.pooler_output = _copy_pooler_output_to_cpu(
                raw_pooler_output=raw_pooler_output,
                finished_mask=finished_mask,
            )
            self._sync_device()
            return model_runner_output

        return AsyncGPUPoolingModelRunnerOutput(
            model_runner_output=model_runner_output,
            raw_pooler_output=raw_pooler_output,
            finished_mask=finished_mask,
            async_output_copy_stream=self._get_or_create_async_output_copy_stream(),
        )

    def _pad_for_sequence_parallelism(self, num_scheduled_tokens: int) -> int:
        # Pad tokens to multiple of tensor_parallel_size when
        # enabled collective fusion for SP
        tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        if self.compilation_config.pass_config.enable_sp and tp_size > 1:
            return round_up(num_scheduled_tokens, tp_size)
        return num_scheduled_tokens

    def _prepare_mm_inputs(
        self, num_tokens: int
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if self.model.requires_raw_input_tokens:
            input_ids = self.input_ids.gpu[:num_tokens]
        else:
            input_ids = None

        inputs_embeds = self.inputs_embeds.gpu[:num_tokens]
        return input_ids, inputs_embeds

    def _preprocess(
        self,
        scheduler_output: "SchedulerOutput",
        num_input_tokens: int,  # Padded
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        IntermediateTensors | None,
        dict[str, Any],
        ECConnectorOutput | None,
    ]:
        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        is_first_rank = get_pp_group().is_first_rank
        is_encoder_decoder = self.model_config.is_encoder_decoder

        # _prepare_inputs may reorder the batch, so we must gather multi
        # modal outputs after that to ensure the correct order
        ec_connector_output = None

        if self.supports_mm_inputs and is_first_rank and not is_encoder_decoder:
            # Run the multimodal encoder if any.
            with self.maybe_get_ec_connector_output(
                scheduler_output,
                encoder_cache=self.encoder_cache,
            ) as ec_connector_output:
                self._execute_mm_encoder(scheduler_output)
                mm_embeds, is_mm_embed = self._gather_mm_embeddings(scheduler_output)

            # NOTE(woosuk): To unify token ids and soft tokens (vision
            # embeddings), we always use embeddings (rather than token ids)
            # as input to the multimodal model, even when the input is text.
            inputs_embeds_scheduled = self.model.embed_input_ids(
                self.input_ids.gpu[:num_scheduled_tokens],
                multimodal_embeddings=mm_embeds,
                is_multimodal=is_mm_embed,
            )

            # TODO(woosuk): Avoid the copy. Optimize.
            self.inputs_embeds.gpu[:num_scheduled_tokens].copy_(inputs_embeds_scheduled)

            input_ids, inputs_embeds = self._prepare_mm_inputs(num_input_tokens)
            model_kwargs = {
                **self._init_model_kwargs(),
                **self._extract_mm_kwargs(scheduler_output),
            }
        elif self.enable_prompt_embeds and is_first_rank:
            # Get the input embeddings for the tokens that are not input embeds,
            # then put them into the appropriate positions.
            # TODO(qthequartermasterman): Since even when prompt embeds are
            # enabled, (a) not all requests will use prompt embeds, and (b)
            # after the initial prompt is processed, the rest of the generated
            # tokens will be token ids, it is not desirable to have the
            # embedding layer outside of the CUDA graph all the time. The v0
            # engine avoids this by "double compiling" the CUDA graph, once
            # with input_ids and again with inputs_embeds, for all num_tokens.
            # If a batch only has token ids, then including the embedding layer
            # in the CUDA graph will be more performant (like in the else case
            # below).
            token_ids_idx = (
                self.is_token_ids.gpu[:num_scheduled_tokens]
                .nonzero(as_tuple=False)
                .squeeze(1)
            )
            # Some tokens ids may need to become embeds
            if token_ids_idx.numel() > 0:
                token_ids = self.input_ids.gpu[token_ids_idx]
                tokens_to_embeds = self.model.embed_input_ids(input_ids=token_ids)
                self.inputs_embeds.gpu[token_ids_idx] = tokens_to_embeds

            inputs_embeds = self.inputs_embeds.gpu[:num_input_tokens]
            model_kwargs = self._init_model_kwargs()
            input_ids = None
        else:
            # For text-only models, we use token ids as input.
            # While it is possible to use embeddings as input just like the
            # multimodal models, it is not desirable for performance since
            # then the embedding layer is not included in the CUDA graph.
            input_ids = self.input_ids.gpu[:num_input_tokens]
            inputs_embeds = None
            model_kwargs = self._init_model_kwargs()

        if self.uses_mrope:
            positions = self.mrope_positions.gpu[:, :num_input_tokens]
        elif self.uses_xdrope_dim > 0:
            positions = self.xdrope_positions.gpu[:, :num_input_tokens]
        else:
            positions = self.positions[:num_input_tokens]
            if num_input_tokens > num_scheduled_tokens:
                self.positions[num_scheduled_tokens:num_input_tokens].zero_()

        if is_first_rank:
            intermediate_tensors = None
        else:
            assert intermediate_tensors is not None
            intermediate_tensors = self.sync_and_slice_intermediate_tensors(
                num_input_tokens, intermediate_tensors, True
            )

        if is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
            # Run the encoder, just like we do with other multimodal inputs.
            # For an encoder-decoder model, our processing here is a bit
            # simpler, because the outputs are just passed to the decoder.
            # We are not doing any prompt replacement. We also will only
            # ever have a single encoder input.
            encoder_outputs = self._execute_mm_encoder(scheduler_output)
            model_kwargs.update({"encoder_outputs": encoder_outputs})

        return (
            input_ids,
            inputs_embeds,
            positions,
            intermediate_tensors,
            model_kwargs,
            ec_connector_output,
        )

    def _xpu_local_argmax_debug(self, message: str) -> None:
        if os.environ.get("VLLM_XPU_LOCAL_ARGMAX_DEBUG", "0") != "1":
            return
        count = getattr(self, "_xpu_local_argmax_debug_count", 0)
        limit = int(os.environ.get("VLLM_XPU_LOCAL_ARGMAX_DEBUG_LIMIT", "24"))
        if count >= limit:
            return
        self._xpu_local_argmax_debug_count = count + 1
        rank = -1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        logger.info("XPU local argmax rank=%s: %s", rank, message)

    def _sync_xpu_sampled_token_ids_across_tp(
        self,
        sampled_token_ids: torch.Tensor,
        *,
        env_name: str,
        default: str,
        timing_label: str,
        strict_env_name: str,
    ) -> torch.Tensor:
        if os.environ.get(env_name, default) != "1":
            return sampled_token_ids
        if sampled_token_ids.device.type != "xpu":
            return sampled_token_ids
        if (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
        ):
            return sampled_token_ids
        try:
            tp_group = get_tp_group()
            if tp_group.world_size <= 1:
                return sampled_token_ids
            synced = sampled_token_ids.contiguous()
            with timed_region(timing_label):
                torch.distributed.broadcast(
                    synced,
                    src=tp_group.first_rank,
                    group=tp_group.device_group,
                )
            self._xpu_local_argmax_debug(
                f"synced sampled_token_ids from TP first rank via {env_name}"
            )
            return synced
        except Exception as exc:
            if os.environ.get(strict_env_name, "0") == "1":
                raise
            self._xpu_local_argmax_debug(f"{env_name} skipped: {exc!r}")
            return sampled_token_ids

    def _sync_xpu_local_argmax_sampled_token_ids(
        self,
        sampled_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self._sync_xpu_sampled_token_ids_across_tp(
            sampled_token_ids,
            env_name="VLLM_XPU_LOCAL_ARGMAX_SYNC_TOKENS",
            default="1",
            timing_label="gpu_model_runner.local_argmax_sync_tokens",
            strict_env_name="VLLM_XPU_LOCAL_ARGMAX_SYNC_STRICT",
        )

    def _sync_xpu_spec_top_token_ids(
        self,
        top_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self._sync_xpu_sampled_token_ids_across_tp(
            top_token_ids,
            env_name="VLLM_XPU_SPEC_GREEDY_TOP_IDS_SYNC_TOKENS",
            default="1",
            timing_label="gpu_model_runner.spec_top_ids_sync_tokens",
            strict_env_name="VLLM_XPU_SPEC_GREEDY_TOP_IDS_SYNC_STRICT",
        )

    def _sample(
        self,
        logits: torch.Tensor | None,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> SamplerOutput:
        precomputed_sampled_token_ids = getattr(
            self, "_xpu_local_argmax_sampled_token_ids", None
        )
        if logits is None and precomputed_sampled_token_ids is not None:
            self._xpu_local_argmax_sampled_token_ids = None
            self._xpu_local_argmax_debug("using precomputed sampled_token_ids")
            return SamplerOutput(
                sampled_token_ids=precomputed_sampled_token_ids,
                logprobs_tensors=None,
            )

        # Sample the next token and get logprobs if needed.
        sampling_metadata = self.input_batch.sampling_metadata
        # Update output token ids with tokens sampled in last step
        # if async scheduling and required by current sampling params.
        self.input_batch.update_async_output_token_ids()
        if spec_decode_metadata is None:
            with timed_region("gpu_model_runner.sampler"):
                return self.sampler(
                    logits=logits,
                    sampling_metadata=sampling_metadata,
                )

        # Update spec_token_ids with real draft tokens from pre step only when
        # output_token_ids is needed (penalties or bad_words are in use).
        if self.use_async_scheduling and self._draft_token_req_ids is not None:
            draft_token_ids_cpu, _ = self._get_draft_token_ids_cpu()
            self.input_batch.update_async_spec_token_ids(draft_token_ids_cpu)

        precomputed_spec_top_token_ids = getattr(self, "_xpu_spec_top_token_ids", None)
        if logits is None and precomputed_spec_top_token_ids is not None:
            self._xpu_spec_top_token_ids = None
            self._xpu_local_argmax_debug("using precomputed spec top_token_ids")
            with timed_region("gpu_model_runner.rejection_sampler_top_ids"):
                return self.rejection_sampler.forward_from_top_token_ids(
                    spec_decode_metadata,
                    precomputed_spec_top_token_ids,
                    sampling_metadata,
                )

        with timed_region("gpu_model_runner.rejection_sampler"):
            sampler_output = self.rejection_sampler(
                spec_decode_metadata,
                None,  # draft_probs
                logits,
                sampling_metadata,
            )
        return sampler_output

    def _can_use_xpu_local_argmax(
        self,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> bool:
        def disabled(reason: str) -> bool:
            self._xpu_local_argmax_debug(f"disabled: {reason}")
            return False

        if os.environ.get("VLLM_XPU_LOCAL_ARGMAX_DECODE", "0") != "1":
            return disabled("env flag is not enabled")
        if os.environ.get("VLLM_XPU_DETERMINISTIC_GREEDY_MARGIN", "0") not in (
            "",
            "0",
            "0.0",
        ):
            return disabled("deterministic greedy margin needs dense logits")
        if (
            spec_decode_metadata is None
            and os.environ.get("VLLM_XPU_LOCAL_ARGMAX_SPEC_ONLY", "0") == "1"
        ):
            return disabled("spec-only local argmax is enabled")
        if spec_decode_metadata is not None:
            return disabled("spec decode metadata is present")
        if os.environ.get("VLLM_XPU_LOCAL_ARGMAX_ASSUME_SAFE", "0") == "1":
            if not hasattr(self.model, "get_top_tokens"):
                return disabled("model has no get_top_tokens method")
            self._xpu_local_argmax_debug("enabled by assume-safe override")
            return True
        sampling_metadata = self.input_batch.sampling_metadata
        if not sampling_metadata.all_greedy:
            return disabled("not all requests are greedy")
        if sampling_metadata.max_num_logprobs is not None:
            return disabled("logprobs requested")
        if sampling_metadata.logprob_token_ids:
            return disabled("specific logprob token IDs requested")
        if not sampling_metadata.no_penalties:
            return disabled("sampling penalties are active")
        if sampling_metadata.allowed_token_ids_mask is not None:
            return disabled("allowed-token mask is active")
        if sampling_metadata.bad_words_token_ids:
            return disabled("bad-word filtering is active")
        active_processors: list[str] = []
        for processor in sampling_metadata.logitsprocs.non_argmax_invariant:
            name = processor.__class__.__name__
            if name == "LogitBiasLogitsProcessor":
                if getattr(processor, "biases", None):
                    active_processors.append(name)
            elif name == "MinTokensLogitsProcessor":
                if getattr(processor, "min_toks", None):
                    active_processors.append(name)
            elif name == "ThinkingTokenBudgetLogitsProcessor":
                if getattr(processor, "is_enabled", False) and getattr(
                    processor, "_state", None
                ):
                    active_processors.append(name)
            else:
                active_processors.append(name)
        if active_processors:
            return disabled(
                "active non-argmax logits processors: " + ",".join(active_processors)
            )
        holder = sampling_metadata.thinking_budget_state_holder
        if holder is not None and holder.has_tracked_requests():
            return disabled("thinking-budget tracking is active")
        if not hasattr(self.model, "get_top_tokens"):
            return disabled("model has no get_top_tokens method")
        self._xpu_local_argmax_debug("enabled")
        return True

    def _can_use_xpu_spec_greedy_top_ids(
        self,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> bool:
        def disabled(reason: str) -> bool:
            self._xpu_local_argmax_debug(f"spec top-token IDs disabled: {reason}")
            return False

        if os.environ.get("VLLM_XPU_SPEC_GREEDY_TOP_IDS", "0") != "1":
            return disabled("env flag is not enabled")
        if os.environ.get("VLLM_XPU_DETERMINISTIC_GREEDY_MARGIN", "0") not in (
            "",
            "0",
            "0.0",
        ):
            return disabled("deterministic greedy margin needs dense logits")
        try:
            verify_trace_topk = int(
                os.environ.get(
                    "VLLM_XPU_SPEC_DECODE_VERIFY_TRACE_TOPK", "1"
                )
                or "1"
            )
        except ValueError:
            verify_trace_topk = 1
        if verify_trace_topk > 1:
            return disabled("verifier trace top-k needs dense logits")
        if spec_decode_metadata is None:
            return disabled("spec decode metadata is absent")
        if os.environ.get("VLLM_XPU_SPEC_DECODE_DRAFT_ONLY", "0") == "1":
            return disabled("draft-only diagnostic is active")
        if os.environ.get("VLLM_XPU_SPEC_DECODE_SYNTHETIC_ACCEPTANCE_RATES"):
            return disabled("synthetic acceptance is active")
        if os.environ.get("VLLM_XPU_SPEC_DECODE_BONUS_MIN_MARGIN", "0") not in (
            "",
            "0",
            "0.0",
        ) or os.environ.get("VLLM_XPU_SPEC_DECODE_REPLACEMENT_MIN_MARGIN", "0") not in (
            "",
            "0",
            "0.0",
        ):
            return disabled("margin gating needs logits")
        if os.environ.get("VLLM_XPU_SPEC_DECODE_ACCEPT_MIN_MARGIN", "0") not in (
            "",
            "0",
            "0.0",
        ):
            return disabled("accepted-draft margin gating needs logits")
        sampling_metadata = self.input_batch.sampling_metadata
        if not sampling_metadata.all_greedy:
            return disabled("not all requests are greedy")
        if sampling_metadata.max_num_logprobs is not None:
            return disabled("logprobs requested")
        if sampling_metadata.logprob_token_ids:
            return disabled("specific logprob token IDs requested")
        if not sampling_metadata.no_penalties:
            return disabled("sampling penalties are active")
        if sampling_metadata.allowed_token_ids_mask is not None:
            return disabled("allowed-token mask is active")
        if sampling_metadata.bad_words_token_ids:
            return disabled("bad-word filtering is active")
        active_processors: list[str] = []
        for processor in sampling_metadata.logitsprocs.non_argmax_invariant:
            name = processor.__class__.__name__
            if name == "LogitBiasLogitsProcessor":
                if getattr(processor, "biases", None):
                    active_processors.append(name)
            elif name == "MinTokensLogitsProcessor":
                if getattr(processor, "min_toks", None):
                    active_processors.append(name)
            elif name == "ThinkingTokenBudgetLogitsProcessor":
                if getattr(processor, "is_enabled", False) and getattr(
                    processor, "_state", None
                ):
                    active_processors.append(name)
            else:
                active_processors.append(name)
        if active_processors:
            return disabled(
                "active non-argmax logits processors: " + ",".join(active_processors)
            )
        holder = sampling_metadata.thinking_budget_state_holder
        if holder is not None and holder.has_tracked_requests():
            return disabled("thinking-budget tracking is active")
        if not hasattr(self.model, "get_top_tokens"):
            return disabled("model has no get_top_tokens method")
        self._xpu_local_argmax_debug("spec top-token IDs enabled")
        return True

    def _bookkeeping_sync(
        self,
        scheduler_output: "SchedulerOutput",
        sampler_output: SamplerOutput,
        logits: torch.Tensor | None,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: int,
    ) -> tuple[
        dict[str, int],
        LogprobsLists | None,
        list[list[int]],
        dict[str, LogprobsTensors | None],
        list[str],
        dict[str, int],
        list[int],
    ]:
        num_nans_in_logits = {}
        if envs.VLLM_COMPUTE_NANS_IN_LOGITS:
            num_nans_in_logits = self._get_nans_in_logits(logits)

        num_reqs = self.input_batch.num_reqs
        discard_sampled_tokens_req_indices = np.nonzero(
            self.discard_request_mask.np[:num_reqs]
        )[0]
        for i in discard_sampled_tokens_req_indices:
            gen = self.input_batch.generators.get(int(i))
            if gen is not None:
                gen.set_offset(gen.get_offset() - 4)

        # Copy some objects so they don't get modified after returning.
        # This is important when using async scheduling.
        req_ids_output_copy = self.input_batch.req_ids.copy()
        req_id_to_index_output_copy = self.input_batch.req_id_to_index.copy()

        num_sampled_tokens = sampler_output.sampled_token_ids.shape[0]
        sampled_token_ids = sampler_output.sampled_token_ids
        logprobs_tensors = sampler_output.logprobs_tensors
        invalid_req_indices = []
        logprobs_lists = None
        if not self.use_async_scheduling:
            # Get the valid generated tokens.
            max_gen_len = sampled_token_ids.shape[-1]
            if max_gen_len == 1:
                # No spec decode tokens.
                with timed_region("gpu_model_runner.bookkeeping_to_list"):
                    valid_sampled_token_ids = self._to_list(sampled_token_ids)
                # Mask out the sampled tokens that should not be sampled.
                with timed_region("gpu_model_runner.bookkeeping_invalid_clear"):
                    for i in discard_sampled_tokens_req_indices:
                        valid_sampled_token_ids[int(i)].clear()

                if logprobs_tensors is not None:
                    with timed_region("gpu_model_runner.bookkeeping_logprobs_tolist"):
                        logprobs_lists = logprobs_tensors.tolists()
            else:
                # Includes spec decode tokens.
                sampled_token_ids_for_parse = sampled_token_ids
                scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
                # A padded/spec-width sampler row can exist even when a
                # particular request did not schedule draft tokens this step.
                # In that case only the first column is a real normal-decode
                # sample; later columns are stale verifier slots and must not
                # be committed to the request output/cache.
                rows_without_spec = [
                    i
                    for i, req_id in enumerate(req_ids_output_copy[:num_sampled_tokens])
                    if not scheduled_spec_tokens.get(req_id)
                ]
                if rows_without_spec:
                    sampled_token_ids_for_parse = sampled_token_ids.clone()
                    row_indices = torch.tensor(
                        rows_without_spec,
                        dtype=torch.long,
                        device=sampled_token_ids_for_parse.device,
                    )
                    sampled_token_ids_for_parse[row_indices, 1:] = PLACEHOLDER_TOKEN_ID

                with timed_region("gpu_model_runner.bookkeeping_rejection_parse"):
                    valid_sampled_token_ids, logprobs_lists = (
                        RejectionSampler.parse_output(
                            sampled_token_ids_for_parse,
                            self.input_batch.vocab_size,
                            discard_sampled_tokens_req_indices,
                            logprobs_tensors=logprobs_tensors,
                        )
                    )
        else:
            valid_sampled_token_ids = []
            invalid_req_indices = discard_sampled_tokens_req_indices.tolist()
            invalid_req_indices_set = set(invalid_req_indices)

            # Cache the sampled tokens on the GPU and avoid CPU sync.
            # These will be copied into input_ids in the next step
            # when preparing inputs.
            # With spec decoding, this is done in propose_draft_token_ids().
            if (
                self.input_batch.prev_sampled_token_ids is None
                or os.environ.get("VLLM_XPU_ASYNC_REFRESH_PREV_SAMPLED_TOKEN_IDS", "0")
                == "1"
            ):
                assert sampled_token_ids.shape[-1] == 1
                self.input_batch.prev_sampled_token_ids = sampled_token_ids
            self.input_batch.prev_req_id_to_index = {
                req_id: i
                for i, req_id in enumerate(self.input_batch.req_ids)
                if i not in invalid_req_indices_set
            }

        # Cache the sampled tokens in the model runner, so that the scheduler
        # doesn't need to send them back.
        # NOTE(woosuk): As an exception, when using PP, the scheduler sends
        # the sampled tokens back, because there's no direct communication
        # between the first-stage worker and the last-stage worker.
        req_ids = self.input_batch.req_ids
        xpu_filter_suppressed_bonus_cache = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_FILTER_SUPPRESSED_BONUS_CACHE", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        xpu_disable_full_accept_bonus = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DISABLE_FULL_ACCEPT_BONUS", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        xpu_recover_suppressed_replacement = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RECOVER_SUPPRESSED_REPLACEMENT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        xpu_no_preempt_suppressed_replacement = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_NO_PREEMPT_SUPPRESSED_REPLACEMENT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        xpu_replay_suppressed_replacement_accepted = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_REPLAY_SUPPRESSED_REPLACEMENT_ACCEPTED",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        xpu_recompute_verifier_row = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RECOMPUTE_VERIFIER_ROW", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        xpu_draft_only_full_accept_placeholder = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY_FULL_ACCEPT_PLACEHOLDER",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        xpu_restore_draft_full_accept_gdn_state = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RESTORE_DRAFT_FULL_ACCEPT_GDN_STATE",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        xpu_replay_row_after_token_ids = (
            self._xpu_spec_decode_replay_row_after_token_ids()
        )
        scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        trace_cow_worker = self._xpu_cow_worker_trace_enabled()
        for req_idx in range(num_sampled_tokens):
            if self.use_async_scheduling:
                sampled_ids = [-1] if req_idx not in invalid_req_indices_set else None
            else:
                sampled_ids = valid_sampled_token_ids[req_idx]

            if not sampled_ids:
                continue

            req_id = req_ids[req_idx]
            sampled_ids_for_cache = sampled_ids
            scheduled_spec_ids = scheduled_spec_tokens.get(req_id, ())
            if (
                scheduled_spec_ids
                and sampled_ids
                and self._xpu_token_row_intersects(
                    sampled_ids, xpu_replay_row_after_token_ids
                )
            ):
                # The scheduler will discard and replay this packed row. Keep
                # the worker-local token cache at the canonical visible prefix.
                sampled_ids_for_cache = []
                if trace_cow_worker:
                    self._trace_xpu_cow_worker_event(
                        stage="after_sampled_cache_replay_row_skip",
                        scheduler_output=scheduler_output,
                        req_id=req_id,
                        req_state=self.requests.get(req_id),
                        req_index=req_idx,
                        extra={
                            "scheduled_spec_token_ids": list(scheduled_spec_ids),
                            "sampled_token_ids": list(sampled_ids),
                            "replay_row_after_token_ids": sorted(
                                xpu_replay_row_after_token_ids
                            ),
                        },
                    )
                continue
            suppress_bonus_for_cache = _xpu_mask_row_true(
                sampler_output.xpu_suppressed_bonus_mask, req_idx
            )
            suppress_replacement_for_cache = _xpu_mask_row_true(
                sampler_output.xpu_suppressed_replacement_mask, req_idx
            )
            if (
                xpu_restore_draft_full_accept_gdn_state
                and scheduled_spec_ids
                and sampled_ids
            ):
                direct_full_accept = sampled_ids == list(scheduled_spec_ids)
                shifted_full_accept = (
                    len(scheduled_spec_ids) > 1
                    and sampled_ids
                    == list(scheduled_spec_ids[1 : 1 + len(sampled_ids)])
                    and len(sampled_ids) == len(scheduled_spec_ids) - 1
                )
                if direct_full_accept or shifted_full_accept:
                    # The scheduler rolls this row back and replays the visible
                    # accepted tokens normally. Do not advance worker-local token
                    # caches with the speculative row, or the replay starts from
                    # a different prefix than the scheduler request state.
                    sampled_ids_for_cache = []
                    if trace_cow_worker:
                        self._trace_xpu_cow_worker_event(
                            stage="after_sampled_cache_full_accept_restore_skip",
                            scheduler_output=scheduler_output,
                            req_id=req_id,
                            req_state=self.requests.get(req_id),
                            req_index=req_idx,
                            extra={
                                "scheduled_spec_token_ids": list(scheduled_spec_ids),
                                "sampled_token_ids": list(sampled_ids),
                                "direct_full_accept": bool(direct_full_accept),
                                "shifted_full_accept": bool(shifted_full_accept),
                            },
                        )
                    continue
            if (
                xpu_draft_only_full_accept_placeholder
                and scheduled_spec_ids
                and 0 < len(sampled_ids) < len(scheduled_spec_ids)
                and sampled_ids == list(scheduled_spec_ids[1 : 1 + len(sampled_ids)])
            ):
                # Keep worker-side request context aligned with the scheduler:
                # the scheduler prepends the one-token lookahead placeholder
                # for visible output, so the local token cache used by the next
                # proposer or recovery prefill must receive that token too.
                # This applies to shifted partial accepts as well as full
                # accepts; otherwise preemption rebuilds a one-token-short
                # prefix and computes the rejected draft from the wrong state.
                sampled_ids_for_cache = [
                    scheduled_spec_ids[0],
                    *sampled_ids,
                ]
            if suppress_replacement_for_cache and scheduled_spec_ids:
                if xpu_recover_suppressed_replacement and (
                    not xpu_no_preempt_suppressed_replacement
                    or xpu_replay_suppressed_replacement_accepted
                ):
                    # The scheduler's recovery path discards the whole packed
                    # row and replays it as normal decode. Do not keep accepted
                    # drafts in the worker-side request cache; doing so advances
                    # the worker ahead of the scheduler and corrupts the replay.
                    sampled_ids_for_cache = []
                else:
                    sampled_ids_for_cache = sampled_ids[:-1]
            if (
                (
                    suppress_bonus_for_cache
                    or (
                        xpu_filter_suppressed_bonus_cache
                        and xpu_disable_full_accept_bonus
                    )
                )
                and scheduled_spec_ids
                and len(sampled_ids) == len(scheduled_spec_ids) + 1
            ):
                if xpu_recompute_verifier_row:
                    # The scheduler discards the entire packed verifier row
                    # and preempts the request for clean replay. Caching
                    # accepted drafts here would leave the worker ahead of the
                    # scheduler after replay.
                    sampled_ids_for_cache = []
                else:
                    # Diagnostic mode: the scheduler receives the full sampler
                    # result for acceptance accounting, but it suppresses the
                    # verifier bonus token from user-visible output. Keep the
                    # worker-side token cache aligned with the emitted sequence
                    # so the next draft/proposer step does not advance one
                    # token ahead.
                    sampled_ids_for_cache = sampled_ids[:-1]

            num_sampled_ids: int = (
                len(sampled_ids_for_cache) if sampled_ids_for_cache else 0
            )
            if not sampled_ids_for_cache:
                continue

            start_idx = self.input_batch.num_tokens_no_spec[req_idx]
            end_idx = start_idx + num_sampled_ids
            assert end_idx <= self.max_model_len, (
                "Sampled token IDs exceed the max model length. "
                f"Total number of tokens: {end_idx} > max_model_len: "
                f"{self.max_model_len}"
            )

            self.input_batch.token_ids_cpu[req_idx, start_idx:end_idx] = (
                sampled_ids_for_cache
            )
            self.input_batch.is_token_ids[req_idx, start_idx:end_idx] = True
            self.input_batch.num_tokens_no_spec[req_idx] = end_idx

            req_state = self.requests[req_id]
            req_state.output_token_ids.extend(sampled_ids_for_cache)
            if trace_cow_worker and sampled_ids_for_cache is not sampled_ids:
                self._trace_xpu_cow_worker_event(
                    stage="after_sampled_cache_bonus_suppression",
                    scheduler_output=scheduler_output,
                    req_id=req_id,
                    req_state=req_state,
                    req_index=req_idx,
                    extra={
                        "scheduled_spec_token_ids": list(scheduled_spec_ids),
                        "sampled_token_ids": list(sampled_ids),
                        "cached_token_ids": list(sampled_ids_for_cache),
                        "cache_start": int(start_idx),
                        "cache_end": int(end_idx),
                    },
                )

        # Compute prompt logprobs if needed.
        prompt_logprobs_dict = self._get_prompt_logprobs_dict(
            hidden_states[:num_scheduled_tokens],
            scheduler_output.num_scheduled_tokens,
        )

        return (
            num_nans_in_logits,
            logprobs_lists,
            valid_sampled_token_ids,
            prompt_logprobs_dict,
            req_ids_output_copy,
            req_id_to_index_output_copy,
            invalid_req_indices,
        )

    @contextmanager
    def synchronize_input_prep(self):
        if self.prepare_inputs_event is None:
            yield
            return

        # Ensure prior step has finished with reused CPU tensors.
        # This is required in the async scheduling case because
        # the CPU->GPU transfer happens async.
        self.prepare_inputs_event.synchronize()
        try:
            yield
        finally:
            self.prepare_inputs_event.record()

    def _model_forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **model_kwargs: dict[str, Any],
    ) -> Any:
        """Helper method to call the model forward pass.

        This method can be overridden by subclasses for model execution.
        Motivation: We can inspect only this method versus
        the whole execute_model, which has additional logic.

        Args:
            input_ids: Input token IDs
            positions: Token positions
            intermediate_tensors: Tensors from previous pipeline stages
            inputs_embeds: Input embeddings (alternative to input_ids)
            **model_kwargs: Additional model arguments

        Returns:
            Model output tensor
        """
        with timed_region("gpu_model_runner.model_forward"):
            return self.model(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **model_kwargs,
            )

    def _finish_xpu_timing_step(self, status: str = "ok") -> None:
        if getattr(self, "_xpu_timing_step_active", False):
            end_timing_step(status)
            self._xpu_timing_step_active = False

    @staticmethod
    def _is_uniform_decode(
        max_num_scheduled_tokens: int,
        uniform_decode_query_len: int,
        num_tokens: int,
        num_reqs: int,
        force_uniform_decode: bool | None = None,
    ) -> bool:
        """
        Checks if it's a decode batch with same amount scheduled tokens
        across all requests.
        """
        return (
            (
                (max_num_scheduled_tokens == uniform_decode_query_len)
                and (num_tokens == max_num_scheduled_tokens * num_reqs)
            )
            if force_uniform_decode is None
            else force_uniform_decode
        )

    def _determine_batch_execution_and_padding(
        self,
        num_tokens: int,
        num_reqs: int,
        num_scheduled_tokens_np: np.ndarray,
        max_num_scheduled_tokens: int,
        use_cascade_attn: bool,
        allow_microbatching: bool = True,
        force_eager: bool = False,
        # For cudagraph capture TODO(lucas): Refactor how we capture cudagraphs (will
        # be improved in model runner v2)
        force_uniform_decode: bool | None = None,
        force_has_lora: bool | None = None,
        force_num_active_loras: int | None = None,
        num_encoder_reqs: int = 0,
    ) -> tuple[
        CUDAGraphMode,
        BatchDescriptor,
        bool,
        torch.Tensor | None,
        CUDAGraphStat | None,
    ]:
        uniform_decode = self._is_uniform_decode(
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            uniform_decode_query_len=self.uniform_decode_query_len,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            force_uniform_decode=force_uniform_decode,
        )
        # Encoder-decoder models only support CG for decoder_step > 0 (no enc_output
        # is present). Also, chunked-prefill is disabled, so batch are uniform.
        has_encoder_output = (
            self.model_config.is_encoder_decoder and num_encoder_reqs > 0
        )

        # Compute LoRA state for cudagraph dispatch
        num_active_loras = (
            force_num_active_loras
            if force_num_active_loras is not None
            else len(self.input_batch.lora_id_to_lora_request)
        )
        has_lora = num_active_loras > 0 if force_has_lora is None else force_has_lora

        num_tokens_padded = self._pad_for_sequence_parallelism(num_tokens)

        def dispatch_cudagraph(num_tokens, disable_full=False, valid_modes=None):
            return self.cudagraph_dispatcher.dispatch(
                num_tokens=num_tokens,
                has_lora=has_lora,
                uniform_decode=uniform_decode,
                num_active_loras=num_active_loras,
                valid_modes={CUDAGraphMode.NONE} if force_eager else valid_modes,
                invalid_modes={CUDAGraphMode.FULL} if disable_full else None,
            )

        cudagraph_mode, batch_descriptor = dispatch_cudagraph(
            num_tokens_padded, disable_full=use_cascade_attn or has_encoder_output
        )
        num_tokens_padded = batch_descriptor.num_tokens
        if self.compilation_config.pass_config.enable_sp:
            assert (
                batch_descriptor.num_tokens
                % self.vllm_config.parallel_config.tensor_parallel_size
                == 0
            ), (
                "Sequence parallelism requires num_tokens to be "
                "a multiple of tensor parallel size"
            )

        # Extra coordination when running data-parallel since we need to coordinate
        # across ranks
        should_ubatch, num_tokens_across_dp = False, None
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            should_ubatch, num_tokens_across_dp, synced_cudagraph_mode = (
                coordinate_batch_across_dp(
                    num_tokens_unpadded=num_tokens,
                    parallel_config=self.parallel_config,
                    allow_microbatching=allow_microbatching,
                    num_tokens_padded=num_tokens_padded,
                    uniform_decode=uniform_decode,
                    cudagraph_mode=cudagraph_mode.value,
                )
            )

            # Extract DP-synced values
            if num_tokens_across_dp is not None:
                dp_rank = self.parallel_config.data_parallel_rank
                num_tokens_padded = int(num_tokens_across_dp[dp_rank].item())
                # Re-dispatch with DP padding so we have the correct batch_descriptor
                cudagraph_mode, batch_descriptor = dispatch_cudagraph(
                    num_tokens_padded,
                    valid_modes={CUDAGraphMode(synced_cudagraph_mode)},
                )
                # Assert to make sure the agreed upon token count is correct otherwise
                # num_tokens_across_dp will no-longer be valid
                assert batch_descriptor.num_tokens == num_tokens_padded

        eager_every_n_requests_raw = os.environ.get(
            "VLLM_XPU_DECODE_CUDAGRAPH_REPLAY_EAGER_EVERY_N_REQUESTS", "0"
        )
        try:
            eager_every_n_requests = max(0, int(eager_every_n_requests_raw or "0"))
        except Exception:
            eager_every_n_requests = 0
        if (
            eager_every_n_requests > 0
            and force_uniform_decode is None
            and not force_eager
        ):
            try:
                req_ids_cpu = self.input_batch.req_ids
                num_reqs_cpu = min(
                    int(getattr(self.input_batch, "num_reqs", len(req_ids_cpu))),
                    len(req_ids_cpu),
                    len(self.input_batch.num_prompt_tokens),
                    len(self.input_batch.num_computed_tokens_cpu),
                )
                active_req_ids = [
                    str(req_ids_cpu[i])
                    for i in range(num_reqs_cpu)
                    if req_ids_cpu[i] is not None
                ]
            except Exception:
                active_req_ids = []

            if not uniform_decode:
                for req_id in active_req_ids:
                    if req_id in self.xpu_decode_cudagraph_eager_seen_req_ids:
                        continue
                    self.xpu_decode_cudagraph_eager_seen_req_ids.add(req_id)
                    self.xpu_decode_cudagraph_eager_request_count += 1
                    if (
                        self.xpu_decode_cudagraph_eager_request_count
                        % eager_every_n_requests
                        == 0
                    ):
                        self.xpu_decode_cudagraph_eager_req_ids.add(req_id)
                if len(self.xpu_decode_cudagraph_eager_seen_req_ids) > 4096:
                    active_set = set(active_req_ids)
                    self.xpu_decode_cudagraph_eager_seen_req_ids.intersection_update(
                        active_set
                    )
                    self.xpu_decode_cudagraph_eager_req_ids.intersection_update(
                        active_set
                    )
            elif cudagraph_mode == CUDAGraphMode.PIECEWISE and any(
                req_id in self.xpu_decode_cudagraph_eager_req_ids
                for req_id in active_req_ids
            ):
                cudagraph_mode = CUDAGraphMode.NONE

        if (
            os.environ.get("VLLM_XPU_DISABLE_PREFILL_CUDAGRAPH_REPLAY", "0") == "1"
            and force_uniform_decode is None
            and not force_eager
            and not uniform_decode
            and cudagraph_mode == CUDAGraphMode.PIECEWISE
        ):
            # Qwen3.6/Quark W8A8 on XPU can produce different first-decode
            # logits for identical fresh prompts when prefill executes through
            # PIECEWISE replay. Keep decode replay intact and bypass only the
            # non-uniform prefill graph boundary.
            cudagraph_mode = CUDAGraphMode.NONE
        elif (
            os.environ.get(
                "VLLM_XPU_DISABLE_INITIAL_DECODE_CUDAGRAPH_REPLAY_STEPS", "0"
            )
            not in ("", "0")
            and uniform_decode
            and cudagraph_mode == CUDAGraphMode.PIECEWISE
        ):
            try:
                initial_decode_steps = int(
                    os.environ.get(
                        "VLLM_XPU_DISABLE_INITIAL_DECODE_CUDAGRAPH_REPLAY_STEPS",
                        "0",
                    )
                    or "0"
                )
            except Exception:
                initial_decode_steps = 0
            if initial_decode_steps > 0:
                try:
                    req_ids_cpu = self.input_batch.req_ids
                    num_reqs_cpu = min(
                        int(getattr(self.input_batch, "num_reqs", len(req_ids_cpu))),
                        len(req_ids_cpu),
                        len(self.input_batch.num_prompt_tokens),
                        len(self.input_batch.num_computed_tokens_cpu),
                    )
                    prompt_tokens_cpu = self.input_batch.num_prompt_tokens
                    computed_tokens_cpu = self.input_batch.num_computed_tokens_cpu
                    in_initial_decode_window = any(
                        req_ids_cpu[i] is not None
                        and 0
                        <= int(computed_tokens_cpu[i]) - int(prompt_tokens_cpu[i])
                        < initial_decode_steps
                        for i in range(num_reqs_cpu)
                    )
                except Exception:
                    in_initial_decode_window = False
                if in_initial_decode_window:
                    # Bypass the unstable request boundary for the first few
                    # decode tokens, then re-enter PIECEWISE replay for the
                    # long steady-state decode tail.
                    cudagraph_mode = CUDAGraphMode.NONE
        elif (
            os.environ.get("VLLM_XPU_DISABLE_SPEC_DECODE_CUDAGRAPH_REPLAY", "0") == "1"
            and uniform_decode
            and max_num_scheduled_tokens == self.uniform_decode_query_len
            and self.num_spec_tokens > 0
            and cudagraph_mode == CUDAGraphMode.PIECEWISE
        ):
            # XPU GDN speculative verifier rows mutate recurrent state across
            # target, draft, and bonus slots. PIECEWISE replay can make the
            # replacement row after a draft rejection diverge from the eager
            # verifier path. Bypass replay only for speculative verifier rows;
            # ordinary one-token decode remains graph eligible.
            cudagraph_mode = CUDAGraphMode.NONE
        elif (
            os.environ.get("VLLM_XPU_DISABLE_DECODE_CUDAGRAPH_REPLAY", "0") == "1"
            and uniform_decode
            and cudagraph_mode == CUDAGraphMode.PIECEWISE
        ):
            # Diagnostic guard for XPU graph replay corruption: keep the same
            # compiled runnable and padding decision, but bypass decode replay.
            cudagraph_mode = CUDAGraphMode.NONE
        elif (
            os.environ.get("VLLM_XPU_DISABLE_FIRST_DECODE_CUDAGRAPH_REPLAY", "0") == "1"
            and uniform_decode
            and cudagraph_mode == CUDAGraphMode.PIECEWISE
        ):
            try:
                req_ids_cpu = self.input_batch.req_ids
                num_reqs_cpu = min(
                    int(getattr(self.input_batch, "num_reqs", len(req_ids_cpu))),
                    len(req_ids_cpu),
                    len(self.input_batch.num_prompt_tokens),
                    len(self.input_batch.num_computed_tokens_cpu),
                )
                prompt_tokens_cpu = self.input_batch.num_prompt_tokens
                computed_tokens_cpu = self.input_batch.num_computed_tokens_cpu
                first_decode_replay = any(
                    req_ids_cpu[i] is not None
                    and int(computed_tokens_cpu[i]) == int(prompt_tokens_cpu[i])
                    for i in range(num_reqs_cpu)
                )
            except Exception:
                first_decode_replay = False
            if first_decode_replay:
                # The Qwen3.6 XPU replay microscope showed identical eager
                # prefill inputs diverging on the first PIECEWISE decode step.
                # Bypass only that boundary to test whether replay is consuming
                # stale/misaligned prefill state without paying the full
                # no-decode-replay cost.
                cudagraph_mode = CUDAGraphMode.NONE
        elif uniform_decode and cudagraph_mode == CUDAGraphMode.PIECEWISE:
            eager_every = int(
                os.environ.get("VLLM_XPU_DECODE_CUDAGRAPH_REPLAY_EAGER_EVERY", "0")
                or "0"
            )
            if eager_every > 0:
                self.xpu_decode_cudagraph_replay_count += 1
                if self.xpu_decode_cudagraph_replay_count % eager_every == 0:
                    cudagraph_mode = CUDAGraphMode.NONE

        cudagraph_stats = None
        if self.vllm_config.observability_config.cudagraph_metrics:
            cudagraph_stats = CUDAGraphStat(
                num_unpadded_tokens=num_tokens,
                num_padded_tokens=batch_descriptor.num_tokens,
                num_paddings=batch_descriptor.num_tokens - num_tokens,
                runtime_mode=str(cudagraph_mode),
            )

        return (
            cudagraph_mode,
            batch_descriptor,
            should_ubatch,
            num_tokens_across_dp,
            cudagraph_stats,
        )

    def _register_layerwise_nvtx_hooks(self) -> None:
        """
        Register layerwise NVTX hooks if --enable-layerwise-nvtx-tracing is enabled
        to trace detailed information of each layer or module in the model.
        """

        if (
            self.vllm_config.observability_config.enable_layerwise_nvtx_tracing
            and not self.layerwise_nvtx_hooks_registered
        ):
            if self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
                logger.debug_once(
                    "layerwise NVTX tracing is not supported when CUDA graph is "
                    "turned off; you may observe part or all of the model "
                    "missing NVTX markers"
                )

            # In STOCK_TORCH_COMPILE mode, after registering hooks here,
            # the __call__ function of nn.module will be recompiled with
            # fullgraph=True. Since nvtx.range_push/pop are not traceable
            # by torch dynamo, we can't register hook functions here
            # because hook functions will also be traced by torch dynamo.
            if (
                self.vllm_config.compilation_config.mode
                == CompilationMode.STOCK_TORCH_COMPILE
            ):
                logger.debug_once(
                    "layerwise NVTX tracing is not supported when "
                    "CompilationMode is STOCK_TORCH_COMPILE, skipping "
                    "function hooks registration"
                )
            else:
                pyt_hooks = PytHooks()
                pyt_hooks.register_hooks(self.model, self.model.__class__.__name__)
                self.layerwise_nvtx_hooks_registered = True

    def _get_slot_mappings(
        self,
        num_tokens_padded: int,
        num_reqs_padded: int,
        num_tokens_unpadded: int,
        ubatch_slices: "UBatchSlices | None" = None,
    ) -> tuple[
        dict[int, torch.Tensor] | None,
        dict[str, torch.Tensor] | list[dict[str, torch.Tensor]] | None,
    ]:
        """
        Build slot mappings in both formats needed by the system.

        Args:
            num_tokens_padded: Total number of tokens (padded)
            num_reqs_padded: Total number of requests (padded)
            num_tokens_unpadded: Actual number of tokens (unpadded)
            ubatch_slices: Optional ubatch slicing info for DBO

        Returns:
            A tuple of:
            - slot_mappings_by_gid: dict[int, torch.Tensor] for attention metadata
            - slot_mappings_by_layer: dict[str, torch.Tensor] or list for ForwardContext
        """
        if not (
            hasattr(self, "kv_cache_config")
            and self.kv_cache_config is not None
            and len(self.kv_cache_config.kv_cache_groups) > 0
        ):
            return None, None

        def _get_slot_mapping(kv_cache_gid: int):
            assert num_reqs_padded is not None and num_tokens_padded is not None
            kv_cache_spec = self.kv_cache_config.kv_cache_groups[
                kv_cache_gid
            ].kv_cache_spec
            if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
                slot_mapping = torch.zeros(
                    (num_tokens_padded,),
                    dtype=torch.int64,
                    device=self.device,
                )
            else:
                blk_table = self.input_batch.block_table[kv_cache_gid]
                slot_mapping = blk_table.slot_mapping.gpu[:num_tokens_padded]

            # Fill unused with -1. Needed for reshape_and_cache in full cuda
            # graph mode. `blk_table_tensor` -1 to match mamba PAD_SLOT_ID
            slot_mapping[num_tokens_unpadded:num_tokens_padded].fill_(-1)

            return slot_mapping

        slot_mappings_by_gid = {
            gid: _get_slot_mapping(gid)
            for gid, _ in enumerate(self.kv_cache_config.kv_cache_groups)
        }

        slot_mappings_by_layer: dict[str, torch.Tensor] = {}
        for gid, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups):
            slot_mapping = slot_mappings_by_gid[gid]
            for layer_name in kv_cache_group.layer_names:
                slot_mappings_by_layer[layer_name] = slot_mapping

        if ubatch_slices is not None:
            result: list[dict[str, torch.Tensor]] = []
            for ubatch in ubatch_slices:
                sliced_mappings: dict[str, torch.Tensor] = {}
                for layer_name, slot_mapping in slot_mappings_by_layer.items():
                    sliced_mappings[layer_name] = slot_mapping[ubatch.token_slice]
                result.append(sliced_mappings)
            return slot_mappings_by_gid, result

        return slot_mappings_by_gid, slot_mappings_by_layer

    def _is_all_reqs_chunked_prefill(self) -> bool:
        """Check if all scheduled requests are marked to discard sampled tokens.

        This is true when `discard_request_mask` is set for every scheduled
        request (e.g., for chunked prefill requests that are not the last
        prefill chunk)."""
        num_reqs = self.input_batch.num_reqs
        return bool(self.discard_request_mask.np[:num_reqs].all())

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        if self.execute_model_state is not None:
            raise RuntimeError(
                "State error: sample_tokens() must be called "
                "after execute_model() returns None."
            )
        if os.environ.get("VLLM_XPU_CUDAGRAPH_MARK_STEP_BEGIN", "0") == "1":
            torch.compiler.cudagraph_mark_step_begin()

        if self.routed_experts_initialized:
            capturer = RoutedExpertsCapturer.get_instance()
            if capturer is not None:
                capturer.clear_buffer()  # noqa
            else:
                logger.error("RoutedExpertsCapturer not initialized.")

        # If ngram_gpu is used, we need to copy the scheduler_output to avoid
        # the modification has influence on the scheduler_output in engine core process.
        # The replace is much faster than deepcopy.
        if (
            self.speculative_config is not None
            and self.speculative_config.use_ngram_gpu()
        ):
            num_scheduled_tokens_copy = scheduler_output.num_scheduled_tokens.copy()
            spec_decode_tokens_copy = (
                scheduler_output.scheduled_spec_decode_tokens.copy()
            )
            scheduler_output = replace(
                scheduler_output,
                num_scheduled_tokens=num_scheduled_tokens_copy,
                scheduled_spec_decode_tokens=spec_decode_tokens_copy,
            )

        if has_kv_transfer_group():
            kv_connector_metadata = scheduler_output.kv_connector_metadata
            assert kv_connector_metadata is not None
            get_kv_transfer_group().handle_preemptions(kv_connector_metadata)

        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        with (
            record_function_or_nullcontext("gpu_model_runner: preprocess"),
            timed_region("gpu_model_runner.preprocess_total"),
            self.synchronize_input_prep(),
        ):
            # Update persistent batch states.
            deferred_state_corrections_fn = self._update_states(scheduler_output)
            if os.environ.get("VLLM_XPU_TRACE_NGRAM_PP"):
                logger.warning(
                    "XPU ngram post-update pp_rank=%s first=%s last=%s "
                    "pre_update_total=%s post_update_total=%s scheduled=%s "
                    "spec_lens=%s req_ids=%s",
                    get_pp_group().rank_in_group,
                    get_pp_group().is_first_rank,
                    get_pp_group().is_last_rank,
                    num_scheduled_tokens,
                    scheduler_output.total_num_scheduled_tokens,
                    scheduler_output.num_scheduled_tokens,
                    {
                        req_id: len(toks)
                        for req_id, toks in scheduler_output.scheduled_spec_decode_tokens.items()
                    },
                    self.input_batch.req_ids,
                )

            if has_ec_transfer() and not get_ec_transfer().is_consumer:
                with self.maybe_get_ec_connector_output(
                    scheduler_output,
                    encoder_cache=self.encoder_cache,
                ) as ec_connector_output:
                    self._execute_mm_encoder(scheduler_output)
                    return make_empty_encoder_model_runner_output(scheduler_output)

            if not num_scheduled_tokens:
                if (
                    self.parallel_config.distributed_executor_backend
                    == "external_launcher"
                    and self.parallel_config.data_parallel_size > 1
                ):
                    # this is a corner case when both external launcher
                    # and DP are enabled, num_scheduled_tokens could be
                    # 0, and has_unfinished_requests in the outer loop
                    # returns True. before returning early here we call
                    # dummy run to ensure coordinate_batch_across_dp
                    # is called into to avoid out of sync issues.
                    self._dummy_run(1)
                if not has_kv_transfer_group():
                    # Return empty ModelRunnerOutput if no work to do.
                    return EMPTY_MODEL_RUNNER_OUTPUT
                return self.kv_connector_no_forward(scheduler_output, self.vllm_config)

            if self.cache_config.kv_sharing_fast_prefill:
                assert not self.num_prompt_logprobs, (
                    "--kv-sharing-fast-prefill produces incorrect "
                    "logprobs for prompt tokens, tokens, please disable "
                    "it when the requests need prompt logprobs"
                )

            num_reqs = self.input_batch.num_reqs
            req_ids = self.input_batch.req_ids
            tokens = [scheduler_output.num_scheduled_tokens[i] for i in req_ids]
            num_scheduled_tokens_np = np.array(tokens, dtype=np.int32)
            max_num_scheduled_tokens = int(num_scheduled_tokens_np.max())
            num_tokens_unpadded = scheduler_output.total_num_scheduled_tokens
            use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
            force_xpu_spec_decode_eager = (
                os.environ.get("VLLM_XPU_SPEC_DECODE_FORCE_EAGER", "").strip().lower()
                in ("1", "true", "yes", "on")
                and use_spec_decode
            )
            force_xpu_replacement_recovery_eager = False
            if (
                os.environ.get("VLLM_XPU_SPEC_DECODE_EAGER_REPLACEMENT_RECOVERY", "")
                .strip()
                .lower()
                in ("1", "true", "yes", "on")
                and self.xpu_spec_decode_eager_replacement_recovery_req_ids
                and not use_spec_decode
                and max_num_scheduled_tokens == 1
            ):
                active_recovery_req_ids = {
                    str(req_id)
                    for req_id in req_ids[:num_reqs]
                    if req_id is not None
                    and str(req_id)
                    in self.xpu_spec_decode_eager_replacement_recovery_req_ids
                }
                if active_recovery_req_ids:
                    force_xpu_replacement_recovery_eager = True
                    keep_active_recovery_req_ids: set[str] = set()
                    eager_all_recovery_steps = os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_EAGER_ALL_RECOVERY_STEPS",
                        "",
                    ).strip().lower() in ("1", "true", "yes", "on")
                    if eager_all_recovery_steps:
                        for active_req_id in active_recovery_req_ids:
                            remaining = self.xpu_spec_decode_eager_replacement_recovery_remaining.get(
                                active_req_id, 1
                            )
                            remaining -= 1
                            if remaining > 0:
                                self.xpu_spec_decode_eager_replacement_recovery_remaining[
                                    active_req_id
                                ] = remaining
                                keep_active_recovery_req_ids.add(active_req_id)
                            else:
                                self.xpu_spec_decode_eager_replacement_recovery_remaining.pop(
                                    active_req_id, None
                                )
                    stale_recovery_req_ids = (
                        active_recovery_req_ids - keep_active_recovery_req_ids
                    )
                    self.xpu_spec_decode_eager_replacement_recovery_req_ids.difference_update(
                        stale_recovery_req_ids
                    )
            force_xpu_draft_reject_recovery_eager = False
            if (
                os.environ.get("VLLM_XPU_SPEC_DECODE_EAGER_DRAFT_REJECT_RECOVERY", "")
                .strip()
                .lower()
                in ("1", "true", "yes", "on")
                and not use_spec_decode
                and max_num_scheduled_tokens == 1
            ):
                for req_id in req_ids[:num_reqs]:
                    if req_id is None:
                        continue
                    req_state = self.requests.get(req_id)
                    if req_state is None:
                        continue
                    try:
                        force_steps = int(
                            getattr(req_state, "xpu_force_single_steps_remaining", 0)
                            or 0
                        )
                    except Exception:
                        force_steps = 0
                    if force_steps > 0 or bool(
                        getattr(req_state, "xpu_skip_next_spec_decode", False)
                    ):
                        # XPU GDN draft-reject recovery recomputes the
                        # rejected replacement as an ordinary one-token decode.
                        # Mixing eager/raw packed verifier rows with compiled
                        # recovery decode has produced token drift, while
                        # global enforce-eager stays exact. Keep this bypass
                        # scoped to the forced recovery token.
                        force_xpu_draft_reject_recovery_eager = True
                        break

            logits_indices, spec_decode_metadata = self._prepare_inputs(
                scheduler_output,
                num_scheduled_tokens_np,
            )

            cascade_attn_prefix_lens = None
            # Disable cascade attention when using microbatching (DBO)
            if self.cascade_attn_enabled and not self.parallel_config.use_ubatching:
                # Pre-compute cascade attention prefix lengths
                cascade_attn_prefix_lens = self._compute_cascade_attn_prefix_lens(
                    num_scheduled_tokens_np,
                    self.input_batch.num_computed_tokens_cpu[:num_reqs],
                    scheduler_output.num_common_prefix_blocks,
                )

            (
                cudagraph_mode,
                batch_desc,
                should_ubatch,
                num_tokens_across_dp,
                cudagraph_stats,
            ) = self._determine_batch_execution_and_padding(
                num_tokens=num_tokens_unpadded,
                num_reqs=num_reqs,
                num_scheduled_tokens_np=num_scheduled_tokens_np,
                max_num_scheduled_tokens=max_num_scheduled_tokens,
                use_cascade_attn=cascade_attn_prefix_lens is not None,
                force_eager=(
                    force_xpu_replacement_recovery_eager
                    or force_xpu_spec_decode_eager
                    or force_xpu_draft_reject_recovery_eager
                ),
                num_encoder_reqs=len(scheduler_output.scheduled_encoder_inputs),
            )

            logger.debug(
                "Running batch with cudagraph_mode: %s, batch_descriptor: %s, "
                "should_ubatch: %s, num_tokens_across_dp: %s",
                cudagraph_mode,
                batch_desc,
                should_ubatch,
                num_tokens_across_dp,
            )

            num_tokens_padded = batch_desc.num_tokens
            num_reqs_padded = (
                batch_desc.num_reqs if batch_desc.num_reqs is not None else num_reqs
            )
            ubatch_slices, ubatch_slices_padded = maybe_create_ubatch_slices(
                should_ubatch,
                num_scheduled_tokens_np,
                num_tokens_padded,
                num_reqs_padded,
                self.parallel_config.num_ubatches,
            )

            logger.debug(
                "ubatch_slices: %s, ubatch_slices_padded: %s",
                ubatch_slices,
                ubatch_slices_padded,
            )

            # True if any attention backend handles KV cache update separately
            # from forward() (i.e., forward_includes_kv_cache_update=False). When true,
            # slot_mappings must use padded dimensions to match the key/value tensors.
            has_separate_kv_update = not all(
                all(
                    g.backend.forward_includes_kv_cache_update
                    for g in self.attn_groups[id]
                )
                for id, spec in enumerate(self.kv_cache_config.kv_cache_groups)
                if not isinstance(spec.kv_cache_spec, EncoderOnlyAttentionSpec)
            )
            pad_attn = cudagraph_mode == CUDAGraphMode.FULL

            if self.cache_config.mamba_cache_mode == "align":
                # preprocess_mamba reads req_state.num_computed_tokens (CPU)
                # to decide copy operations, so we must apply deferred
                # corrections before it runs.
                if deferred_state_corrections_fn:
                    deferred_state_corrections_fn()
                    deferred_state_corrections_fn = None
                mamba_utils.preprocess_mamba(
                    scheduler_output,
                    self.kv_cache_config,
                    self.cache_config,
                    self.mamba_state_idx,
                    self.input_batch,
                    self.requests,
                    self.compilation_config.static_forward_context,
                    self.model.get_mamba_state_copy_func(),
                    self._get_mamba_copy_bufs(),
                )
                # preprocess_mamba resets num_accepted_tokens_cpu to 1
                # for requests whose state was copied to a new block.
                # Re-sync to GPU so the mamba kernel reads from the
                # correct initial state slot (init_token_idx = 0).
                self.num_accepted_tokens.np[:num_reqs] = (
                    self.input_batch.num_accepted_tokens_cpu[:num_reqs]
                )
                self.num_accepted_tokens.copy_to_gpu(num_reqs)
                self._xpu_snapshot_mamba_running_states_for_spec(
                    scheduler_output, num_reqs
                )

            ubatch_slices_attn = ubatch_slices_padded if pad_attn else ubatch_slices

            slot_mappings_by_group, slot_mappings = self._get_slot_mappings(
                num_tokens_padded=num_tokens_padded
                if pad_attn or has_separate_kv_update
                else num_tokens_unpadded,
                num_reqs_padded=(
                    num_reqs_padded if pad_attn or has_separate_kv_update else num_reqs
                ),
                num_tokens_unpadded=num_tokens_unpadded,
                ubatch_slices=ubatch_slices_padded,
            )

            attn_metadata, spec_decode_common_attn_metadata = (
                self._build_attention_metadata(
                    num_tokens=num_tokens_unpadded,
                    num_tokens_padded=num_tokens_padded if pad_attn else None,
                    num_reqs=num_reqs,
                    num_reqs_padded=num_reqs_padded if pad_attn else None,
                    max_query_len=max_num_scheduled_tokens,
                    ubatch_slices=ubatch_slices_attn,
                    logits_indices=logits_indices,
                    use_spec_decode=use_spec_decode,
                    num_scheduled_tokens=scheduler_output.num_scheduled_tokens,
                    cascade_attn_prefix_lens=cascade_attn_prefix_lens,
                    slot_mappings=slot_mappings_by_group,
                    xpu_cudagraph_runtime_mode=cudagraph_mode,
                    spec_decode_tree_parents=(
                        scheduler_output.scheduled_spec_decode_parents
                    ),
                )
            )

            (
                input_ids,
                inputs_embeds,
                positions,
                intermediate_tensors,
                model_kwargs,
                ec_connector_output,
            ) = self._preprocess(
                scheduler_output, num_tokens_padded, intermediate_tensors
            )

        # Set cudagraph mode to none if calc_kv_scales is true.
        # KV scales calculation involves dynamic operations that are incompatible
        # with CUDA graph capture.
        if self.calculate_kv_scales:
            cudagraph_mode = CUDAGraphMode.NONE
            # Mark KV scales as calculated after the first forward pass
            self.calculate_kv_scales = False

        # Encoder-decoder models can only compile the pure decode steps where no
        # encoder inputs are present. Use eager for the first pass.
        num_encoder_reqs = len(scheduler_output.scheduled_encoder_inputs)
        has_encoder_input = (
            self.model_config.is_encoder_decoder and num_encoder_reqs > 0
        )
        skip_compiled = has_encoder_input or (
            os.environ.get("VLLM_XPU_SKIP_COMPILED_PREFILL", "0") == "1"
            and num_tokens_padded > 1
        )
        if (
            os.environ.get("VLLM_XPU_SKIP_COMPILED_SPEC_DECODE", "0") == "1"
            and use_spec_decode
        ):
            # Qwen3.6 GDN speculative verifier rows are recurrent-state
            # sensitive. Eager TP2 is token-exact, while PIECEWISE graph runs
            # still diverge on the replacement token after a reject even when
            # cudagraph replay is bypassed. Keep ordinary decode compiled, but
            # route packed verifier rows through the raw forward for parity.
            skip_compiled = True
        if force_xpu_replacement_recovery_eager:
            # The one normal decode after a suppressed verifier replacement
            # must observe the accepted GDN state that was just promoted out of
            # the packed speculative row. Keep the bypass to that recovery
            # token so steady-state one-token decode can still use graphs.
            skip_compiled = True
        if force_xpu_draft_reject_recovery_eager:
            # Same constraint for ordinary recovery after a draft reject: the
            # replacement token is recomputed as a non-spec decode, but its GDN
            # state follows a packed verifier row.
            skip_compiled = True
        self._trace_xpu_model_inputs(
            scheduler_output=scheduler_output,
            num_scheduled_tokens_np=num_scheduled_tokens_np,
            batch_desc=batch_desc,
            cudagraph_mode=cudagraph_mode,
            input_ids=input_ids,
            positions=positions,
            logits_indices=logits_indices,
            slot_mappings_by_group=slot_mappings_by_group,
            num_tokens_unpadded=num_tokens_unpadded,
            num_tokens_padded=num_tokens_padded,
            num_reqs=num_reqs,
            use_spec_decode=use_spec_decode,
            skip_compiled=skip_compiled,
        )
        self._trace_xpu_replay_microscope(
            stage="inputs",
            scheduler_output=scheduler_output,
            num_reqs=num_reqs,
            batch_desc=batch_desc,
            cudagraph_mode=cudagraph_mode,
            input_ids=input_ids,
            positions=positions,
            logits_indices=logits_indices,
            slot_mappings_by_group=slot_mappings_by_group,
            spec_decode_metadata=spec_decode_metadata,
            extra={
                "num_tokens_unpadded": int(num_tokens_unpadded),
                "num_tokens_padded": int(num_tokens_padded),
                "max_num_scheduled_tokens": int(max_num_scheduled_tokens),
                "use_spec_decode": bool(use_spec_decode),
                "skip_compiled": bool(skip_compiled),
                "force_xpu_spec_decode_eager": bool(force_xpu_spec_decode_eager),
                "force_xpu_replacement_recovery_eager": bool(
                    force_xpu_replacement_recovery_eager
                ),
                "force_xpu_draft_reject_recovery_eager": bool(
                    force_xpu_draft_reject_recovery_eager
                ),
            },
        )

        scheduled_token_counts = [
            int(value) for value in num_scheduled_tokens_np[:num_reqs]
        ]
        scheduled_token_histogram: dict[str, int] = {}
        for count in scheduled_token_counts:
            key = str(count)
            scheduled_token_histogram[key] = scheduled_token_histogram.get(key, 0) + 1

        spec_tokens_by_req = scheduler_output.scheduled_spec_decode_tokens
        scheduled_spec_lengths = [
            int(len(spec_tokens_by_req.get(req_id, ())))
            for req_id in req_ids[:num_reqs]
        ]
        scheduled_spec_histogram: dict[str, int] = {}
        for count in scheduled_spec_lengths:
            key = str(count)
            scheduled_spec_histogram[key] = scheduled_spec_histogram.get(key, 0) + 1
        max_scheduled_spec_tokens = (
            max(scheduled_spec_lengths) if scheduled_spec_lengths else 0
        )

        computed_token_counts = [
            int(value) for value in self.input_batch.num_computed_tokens_cpu[:num_reqs]
        ]
        decode_req_count = sum(1 for count in computed_token_counts if count > 0)
        prefill_req_count = int(num_reqs - decode_req_count)
        is_pure_decode = prefill_req_count == 0 and num_reqs > 0
        decode_bucket = int(max_num_scheduled_tokens) if is_pure_decode else None
        num_tokens_across_dp_metadata = (
            None if num_tokens_across_dp is None else int(num_tokens_across_dp)
        )
        if (
            os.environ.get("VLLM_XPU_CUDAGRAPH_CLEAR_ON_PREFILL", "0") == "1"
            and num_reqs > 0
            and prefill_req_count == num_reqs
        ):
            req_key = "|".join(str(req_id) for req_id in req_ids[:num_reqs])
            if req_key and req_key != self.xpu_cudagraph_last_prefill_clear_req_key:
                if hasattr(torch, "xpu"):
                    torch.xpu.synchronize()
                CUDAGraphWrapper.clear_all_graphs()
                set_cudagraph_capturing_enabled(True)
                self.xpu_decode_cudagraph_replay_count = 0
                self.xpu_cudagraph_last_prefill_clear_req_key = req_key

        self._xpu_timing_step_active = begin_timing_step(
            {
                "num_reqs": int(num_reqs),
                "num_tokens_unpadded": int(num_tokens_unpadded),
                "num_tokens_padded": int(num_tokens_padded),
                "max_num_scheduled_tokens": int(max_num_scheduled_tokens),
                "scheduled_token_counts": scheduled_token_counts,
                "scheduled_token_histogram": scheduled_token_histogram,
                "scheduled_spec_lengths": scheduled_spec_lengths,
                "scheduled_spec_histogram": scheduled_spec_histogram,
                "max_scheduled_spec_tokens": int(max_scheduled_spec_tokens),
                "computed_token_counts": computed_token_counts,
                "decode_req_count": int(decode_req_count),
                "prefill_req_count": int(prefill_req_count),
                "is_pure_decode": bool(is_pure_decode),
                "decode_bucket": decode_bucket,
                "cudagraph_mode": str(cudagraph_mode),
                "batch_desc_num_tokens": int(batch_desc.num_tokens),
                "batch_desc_num_reqs": None
                if batch_desc.num_reqs is None
                else int(batch_desc.num_reqs),
                "num_tokens_across_dp": num_tokens_across_dp_metadata,
                "skip_compiled": bool(skip_compiled),
                "use_spec_decode": bool(use_spec_decode),
                "force_xpu_spec_decode_eager": bool(force_xpu_spec_decode_eager),
                "force_xpu_replacement_recovery_eager": bool(
                    force_xpu_replacement_recovery_eager
                ),
                "force_xpu_draft_reject_recovery_eager": bool(
                    force_xpu_draft_reject_recovery_eager
                ),
                "should_ubatch": bool(should_ubatch),
            }
        )
        device_type = getattr(self.device, "type", "cuda")
        execute_device_timeline: dict[str, object] | None = None
        if (
            _XPU_ASYNC_OUTPUT_DEVICE_TIMING
            or _XPU_PRE_SAMPLER_BOUNDARY_TIMING
            or _XPU_FORWARD_BOUNDARY_SYNC
            or _XPU_STAGE_BOUNDARY_SYNC
        ) and (
            self.use_async_scheduling
            or _XPU_PRE_SAMPLER_BOUNDARY_TIMING
            or _XPU_FORWARD_BOUNDARY_SYNC
            or _XPU_STAGE_BOUNDARY_SYNC
        ):
            execute_device_timeline = {
                "execute_entry_event": _xpu_async_output_record_timeline_event(
                    "execute_entry_event", device_type
                ),
                "host_execute_entry_ns": time.perf_counter_ns(),
                "pre_sampler_device_type": device_type,
                "pre_sampler_num_reqs": int(num_reqs),
                "pre_sampler_num_tokens_unpadded": int(num_tokens_unpadded),
                "pre_sampler_num_tokens_padded": int(num_tokens_padded),
                "pre_sampler_is_pure_decode": bool(is_pure_decode),
                "pre_sampler_decode_bucket": decode_bucket,
                "pre_sampler_cudagraph_mode": str(cudagraph_mode),
                "pre_sampler_use_local_argmax": False,
                "pre_sampler_broadcast_pp_output": bool(self.broadcast_pp_output),
            }

        # Run the model.
        # Use persistent buffers for CUDA graphs.
        # When spec decode is enabled, defer connector finalization
        # (wait_for_save + clear metadata) until after draft model runs.
        defer_kv_connector_finalize = self.speculative_config is not None
        with (
            timed_region("gpu_model_runner.forward_total"),
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens_padded,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_mode,
                batch_descriptor=batch_desc,
                ubatch_slices=ubatch_slices_padded,
                slot_mapping=slot_mappings,
                skip_compiled=skip_compiled,
                additional_kwargs={
                    "xpu_req_ids": list(req_ids[:num_reqs]),
                    "xpu_num_prompt_tokens": [
                        int(v) for v in self.input_batch.num_prompt_tokens[:num_reqs]
                    ],
                    "xpu_num_computed_tokens": [
                        int(v)
                        for v in self.input_batch.num_computed_tokens_cpu[:num_reqs]
                    ],
                    "xpu_cudagraph_mode": str(cudagraph_mode),
                    "xpu_num_tokens_unpadded": int(num_tokens_unpadded),
                    "xpu_num_tokens_padded": int(num_tokens_padded),
                },
            ),
            record_function_or_nullcontext("gpu_model_runner: forward"),
            self.maybe_get_kv_connector_output(
                scheduler_output,
                defer_finalize=defer_kv_connector_finalize,
            ) as kv_connector_output,
        ):
            if execute_device_timeline is not None:
                execute_device_timeline["forward_start_event"] = (
                    _xpu_async_output_record_timeline_event(
                        "forward_start_event", device_type
                    )
                )
                execute_device_timeline["host_forward_start_ns"] = (
                    time.perf_counter_ns()
                )
            if route_overlay_enabled():
                reset_route_overlay_snapshot()
            _xpu_sync_debug_stage("before_model_forward")
            model_output = self._model_forward(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **model_kwargs,
            )
            _xpu_sync_debug_stage("after_model_forward")
            if execute_device_timeline is not None:
                execute_device_timeline["forward_end_event"] = (
                    _xpu_async_output_record_timeline_event(
                        "forward_end_event", device_type
                    )
                )
                execute_device_timeline["host_forward_end_ns"] = time.perf_counter_ns()
            route_overlay_snapshot = (
                pop_route_overlay_snapshot() if route_overlay_enabled() else None
            )
            should_print_forward, forward_event_id, forward_rank = (
                _xpu_forward_boundary_should_print()
            )
            if should_print_forward and execute_device_timeline is not None:
                forward_start_event = execute_device_timeline.get("forward_start_event")
                forward_end_event = execute_device_timeline.get("forward_end_event")
                forward_sync_total_start_ns = time.perf_counter_ns()
                forward_start_sync_ms = None
                forward_end_after_start_sync_ms = None
                if forward_start_event is not None:
                    forward_start_sync_start_ns = time.perf_counter_ns()
                    forward_start_event.synchronize()
                    forward_start_sync_ms = _xpu_async_output_ms_since(
                        forward_start_sync_start_ns
                    )
                if forward_end_event is not None:
                    forward_end_sync_start_ns = time.perf_counter_ns()
                    forward_end_event.synchronize()
                    forward_end_after_start_sync_ms = _xpu_async_output_ms_since(
                        forward_end_sync_start_ns
                    )
                forward_payload = {
                    "event_id": forward_event_id,
                    "rank": forward_rank,
                    "pid": os.getpid(),
                    "device_type": device_type,
                    "device": str(self.device),
                    "local_rank": os.environ.get("LOCAL_RANK"),
                    "global_rank": os.environ.get("RANK"),
                    "num_reqs": int(num_reqs),
                    "num_tokens_unpadded": int(num_tokens_unpadded),
                    "num_tokens_padded": int(num_tokens_padded),
                    "max_num_scheduled_tokens": int(max_num_scheduled_tokens),
                    "is_pure_decode": bool(is_pure_decode),
                    "decode_bucket": decode_bucket,
                    "cudagraph_mode": str(cudagraph_mode),
                    "batch_desc_num_tokens": int(batch_desc.num_tokens),
                    "batch_desc_num_reqs": None
                    if batch_desc.num_reqs is None
                    else int(batch_desc.num_reqs),
                    "skip_compiled": bool(skip_compiled),
                    "use_spec_decode": bool(use_spec_decode),
                    "should_ubatch": bool(should_ubatch),
                    "forward_start_sync_ms": forward_start_sync_ms,
                    "forward_end_after_start_sync_ms": (
                        forward_end_after_start_sync_ms
                    ),
                    "forward_sync_total_ms": _xpu_async_output_ms_since(
                        forward_sync_total_start_ns
                    ),
                }
                if route_overlay_snapshot is not None:
                    forward_payload["route_overlay"] = route_overlay_snapshot
                _xpu_forward_boundary_print(forward_payload)
            if (
                os.environ.get("VLLM_XPU_SYNC_AFTER_MODEL_FORWARD", "0") == "1"
                and torch.xpu.is_available()
            ):
                torch.xpu.synchronize()

        with (
            record_function_or_nullcontext("gpu_model_runner: postprocess"),
            timed_region("gpu_model_runner.postprocess_total"),
        ):
            if self.use_aux_hidden_state_outputs:
                # True when EAGLE 3 is used.
                hidden_states, aux_hidden_states = model_output
            else:
                # Common case.
                hidden_states = model_output
                aux_hidden_states = None
            self._trace_xpu_replay_microscope(
                stage="hidden_after_forward",
                scheduler_output=scheduler_output,
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                cudagraph_mode=cudagraph_mode,
                hidden_states=hidden_states if torch.is_tensor(hidden_states) else None,
            )

            if not self.broadcast_pp_output:
                # Common case.
                if not get_pp_group().is_last_rank:
                    # Return the intermediate tensors.
                    assert isinstance(hidden_states, IntermediateTensors)
                    hidden_states.kv_connector_output = kv_connector_output
                    self.kv_connector_output = kv_connector_output
                    self._finish_xpu_timing_step("intermediate")
                    return hidden_states

                if self.is_pooling_model:
                    # Return the pooling output.
                    output = self._pool(
                        hidden_states,
                        num_scheduled_tokens,
                        num_scheduled_tokens_np,
                        kv_connector_output,
                    )
                    self._finish_xpu_timing_step("pool")
                    return output

                trace_tensor(
                    "gpu_model_runner.hidden_states_before_logits_index",
                    hidden_states,
                )
                trace_tensor("gpu_model_runner.logits_indices", logits_indices)
                if execute_device_timeline is not None:
                    execute_device_timeline["select_sample_hidden_start_event"] = (
                        _xpu_async_output_record_timeline_event(
                            "select_sample_hidden_start_event", device_type
                        )
                    )
                    execute_device_timeline["host_select_sample_hidden_start_ns"] = (
                        time.perf_counter_ns()
                    )
                _xpu_sync_debug_stage("before_select_sample_hidden")
                with timed_region("gpu_model_runner.select_sample_hidden"):
                    sample_hidden_states = _select_sample_hidden_states(
                        hidden_states, logits_indices
                    )
                _xpu_sync_debug_stage("after_select_sample_hidden")
                self._trace_xpu_replay_microscope(
                    stage="sample_hidden",
                    scheduler_output=scheduler_output,
                    num_reqs=num_reqs,
                    batch_desc=batch_desc,
                    cudagraph_mode=cudagraph_mode,
                    input_ids=input_ids,
                    positions=positions,
                    logits_indices=logits_indices,
                    sample_hidden_states=sample_hidden_states,
                    spec_decode_metadata=spec_decode_metadata,
                )
                if execute_device_timeline is not None:
                    execute_device_timeline["select_sample_hidden_end_event"] = (
                        _xpu_async_output_record_timeline_event(
                            "select_sample_hidden_end_event", device_type
                        )
                    )
                    execute_device_timeline["host_select_sample_hidden_end_ns"] = (
                        time.perf_counter_ns()
                    )
                if (
                    os.environ.get("VLLM_XPU_CLONE_SAMPLE_HIDDEN", "0") == "1"
                    and sample_hidden_states.device.type == "xpu"
                ):
                    if execute_device_timeline is not None:
                        execute_device_timeline["clone_sample_hidden_start_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "clone_sample_hidden_start_event", device_type
                            )
                        )
                        execute_device_timeline["host_clone_sample_hidden_start_ns"] = (
                            time.perf_counter_ns()
                        )
                    with timed_region("gpu_model_runner.clone_sample_hidden"):
                        sample_hidden_states = sample_hidden_states.contiguous().clone()
                    if execute_device_timeline is not None:
                        execute_device_timeline["clone_sample_hidden_end_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "clone_sample_hidden_end_event", device_type
                            )
                        )
                        execute_device_timeline["host_clone_sample_hidden_end_ns"] = (
                            time.perf_counter_ns()
                        )
                trace_tensor(
                    "gpu_model_runner.sample_hidden_states", sample_hidden_states
                )
                if self._can_use_xpu_local_argmax(spec_decode_metadata):
                    self._xpu_spec_top_token_ids = None
                    if execute_device_timeline is not None:
                        execute_device_timeline["pre_sampler_use_local_argmax"] = True
                        execute_device_timeline["local_argmax_start_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "local_argmax_start_event", device_type
                            )
                        )
                        execute_device_timeline["host_local_argmax_start_ns"] = (
                            time.perf_counter_ns()
                        )
                    sampled_token_ids = _get_top_tokens(
                        self.model, sample_hidden_states
                    )
                    _xpu_sync_debug_stage("after_local_argmax")
                    if execute_device_timeline is not None:
                        execute_device_timeline["local_argmax_end_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "local_argmax_end_event", device_type
                            )
                        )
                        execute_device_timeline["host_local_argmax_end_ns"] = (
                            time.perf_counter_ns()
                        )
                    sampled_token_ids_i32 = (
                        self._sync_xpu_local_argmax_sampled_token_ids(
                            sampled_token_ids.to(torch.int32)
                        )
                    )
                    self._xpu_local_argmax_sampled_token_ids = (
                        sampled_token_ids_i32.unsqueeze(-1)
                    )
                    trace_tensor(
                        "gpu_model_runner.local_argmax_sampled_token_ids",
                        self._xpu_local_argmax_sampled_token_ids,
                    )
                    self._trace_xpu_replay_microscope(
                        stage="local_argmax_sampled",
                        scheduler_output=scheduler_output,
                        num_reqs=num_reqs,
                        batch_desc=batch_desc,
                        cudagraph_mode=cudagraph_mode,
                        input_ids=input_ids,
                        positions=positions,
                        logits_indices=logits_indices,
                        sample_hidden_states=sample_hidden_states,
                        spec_decode_metadata=spec_decode_metadata,
                        extra={
                            "sampled_token_ids": sampled_token_ids_i32.detach()
                            .to("cpu")
                            .tolist()
                        },
                    )
                    logits = None
                elif self._can_use_xpu_spec_greedy_top_ids(spec_decode_metadata):
                    self._xpu_local_argmax_sampled_token_ids = None
                    if execute_device_timeline is not None:
                        execute_device_timeline["pre_sampler_use_spec_top_ids"] = True
                        execute_device_timeline["spec_top_ids_start_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "spec_top_ids_start_event", device_type
                            )
                        )
                        execute_device_timeline["host_spec_top_ids_start_ns"] = (
                            time.perf_counter_ns()
                        )
                    with timed_region("gpu_model_runner.spec_top_ids"):
                        top_token_ids = _get_top_tokens(
                            self.model, sample_hidden_states
                        )
                    top_token_ids_i32 = self._sync_xpu_spec_top_token_ids(
                        top_token_ids.to(torch.int32)
                    )
                    self._xpu_spec_top_token_ids = top_token_ids_i32
                    _xpu_sync_debug_stage("after_spec_top_ids")
                    if execute_device_timeline is not None:
                        execute_device_timeline["spec_top_ids_end_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "spec_top_ids_end_event", device_type
                            )
                        )
                        execute_device_timeline["host_spec_top_ids_end_ns"] = (
                            time.perf_counter_ns()
                        )
                    self._trace_xpu_replay_microscope(
                        stage="spec_top_ids",
                        scheduler_output=scheduler_output,
                        num_reqs=num_reqs,
                        batch_desc=batch_desc,
                        cudagraph_mode=cudagraph_mode,
                        input_ids=input_ids,
                        positions=positions,
                        logits_indices=logits_indices,
                        sample_hidden_states=sample_hidden_states,
                        spec_decode_metadata=spec_decode_metadata,
                        extra={
                            "top_token_ids": top_token_ids_i32.detach()
                            .to("cpu")
                            .tolist()
                        },
                    )
                    logits = None
                else:
                    self._xpu_local_argmax_sampled_token_ids = None
                    self._xpu_spec_top_token_ids = None
                    if execute_device_timeline is not None:
                        execute_device_timeline["compute_logits_start_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "compute_logits_start_event", device_type
                            )
                        )
                        execute_device_timeline["host_compute_logits_start_ns"] = (
                            time.perf_counter_ns()
                        )
                    with timed_region("gpu_model_runner.compute_logits"):
                        logits = _compute_logits(self.model, sample_hidden_states)
                    _xpu_sync_debug_stage("after_compute_logits")
                    if execute_device_timeline is not None:
                        execute_device_timeline["compute_logits_end_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "compute_logits_end_event", device_type
                            )
                        )
                        execute_device_timeline["host_compute_logits_end_ns"] = (
                            time.perf_counter_ns()
                        )
                    self._trace_xpu_replay_microscope(
                        stage="logits_after_compute",
                        scheduler_output=scheduler_output,
                        num_reqs=num_reqs,
                        batch_desc=batch_desc,
                        cudagraph_mode=cudagraph_mode,
                        input_ids=input_ids,
                        positions=positions,
                        logits_indices=logits_indices,
                        sample_hidden_states=sample_hidden_states,
                        logits=logits,
                        spec_decode_metadata=spec_decode_metadata,
                    )
                    trace_tensor("gpu_model_runner.logits_after_compute", logits)
            else:
                # Rare case.
                assert not self.is_pooling_model

                trace_tensor(
                    "gpu_model_runner.hidden_states_before_logits_index",
                    hidden_states,
                )
                trace_tensor("gpu_model_runner.logits_indices", logits_indices)
                if execute_device_timeline is not None:
                    execute_device_timeline["select_sample_hidden_start_event"] = (
                        _xpu_async_output_record_timeline_event(
                            "select_sample_hidden_start_event", device_type
                        )
                    )
                    execute_device_timeline["host_select_sample_hidden_start_ns"] = (
                        time.perf_counter_ns()
                    )
                with timed_region("gpu_model_runner.select_sample_hidden"):
                    sample_hidden_states = _select_sample_hidden_states(
                        hidden_states, logits_indices
                    )
                if execute_device_timeline is not None:
                    execute_device_timeline["select_sample_hidden_end_event"] = (
                        _xpu_async_output_record_timeline_event(
                            "select_sample_hidden_end_event", device_type
                        )
                    )
                    execute_device_timeline["host_select_sample_hidden_end_ns"] = (
                        time.perf_counter_ns()
                    )
                if (
                    os.environ.get("VLLM_XPU_CLONE_SAMPLE_HIDDEN", "0") == "1"
                    and sample_hidden_states.device.type == "xpu"
                ):
                    if execute_device_timeline is not None:
                        execute_device_timeline["clone_sample_hidden_start_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "clone_sample_hidden_start_event", device_type
                            )
                        )
                        execute_device_timeline["host_clone_sample_hidden_start_ns"] = (
                            time.perf_counter_ns()
                        )
                    with timed_region("gpu_model_runner.clone_sample_hidden"):
                        sample_hidden_states = sample_hidden_states.contiguous().clone()
                    if execute_device_timeline is not None:
                        execute_device_timeline["clone_sample_hidden_end_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "clone_sample_hidden_end_event", device_type
                            )
                        )
                        execute_device_timeline["host_clone_sample_hidden_end_ns"] = (
                            time.perf_counter_ns()
                        )
                if not get_pp_group().is_last_rank:
                    all_gather_tensors = {
                        "residual": not is_residual_scattered_for_sp(
                            self.vllm_config, num_tokens_padded
                        )
                    }
                    get_pp_group().send_tensor_dict(
                        hidden_states.tensors,
                        all_gather_group=get_tp_group(),
                        all_gather_tensors=all_gather_tensors,
                    )
                    logits = None
                else:
                    if execute_device_timeline is not None:
                        execute_device_timeline["compute_logits_start_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "compute_logits_start_event", device_type
                            )
                        )
                        execute_device_timeline["host_compute_logits_start_ns"] = (
                            time.perf_counter_ns()
                        )
                    with timed_region("gpu_model_runner.compute_logits"):
                        logits = _compute_logits(self.model, sample_hidden_states)
                    _xpu_sync_debug_stage("after_compute_logits")
                    if execute_device_timeline is not None:
                        execute_device_timeline["compute_logits_end_event"] = (
                            _xpu_async_output_record_timeline_event(
                                "compute_logits_end_event", device_type
                            )
                        )
                        execute_device_timeline["host_compute_logits_end_ns"] = (
                            time.perf_counter_ns()
                        )
                    trace_tensor("gpu_model_runner.logits_after_compute", logits)

                model_output_broadcast_data: dict[str, Any] = {}
                if logits is not None:
                    model_output_broadcast_data["logits"] = logits.contiguous()

                broadcasted = get_pp_group().broadcast_tensor_dict(
                    model_output_broadcast_data, src=len(get_pp_group().ranks) - 1
                )
                assert broadcasted is not None
                logits = broadcasted["logits"]

        self.execute_model_state = ExecuteModelState(
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            sample_hidden_states,
            input_ids,
            positions,
            logits_indices,
            aux_hidden_states,
            ec_connector_output,
            cudagraph_stats,
            slot_mappings,
            batch_desc,
            cudagraph_mode,
            execute_device_timeline,
        )
        if execute_device_timeline is not None:
            execute_device_timeline["execute_state_ready_event"] = (
                _xpu_async_output_record_timeline_event(
                    "execute_state_ready_event", device_type
                )
            )
            execute_device_timeline["host_execute_state_ready_ns"] = (
                time.perf_counter_ns()
            )
        self.kv_connector_output = kv_connector_output

        # Now the batch has been launched we can wait for corrections from the
        # previous model forward without breaking async scheduling.
        if deferred_state_corrections_fn:
            deferred_state_corrections_fn()

        return None

    @torch.inference_mode
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors:
        if self.execute_model_state is None:
            kv_connector_output = self.kv_connector_output
            self.kv_connector_output = None
            # receive sampled token ids from the last PP rank.
            if self.use_async_scheduling and get_pp_group().world_size > 1:
                self._pp_receive_prev_sampled_token_ids_to_input_batch()
            if not kv_connector_output:
                return None  # type: ignore[return-value]

            # In case of PP with kv transfer, we need to pass through the
            # kv_connector_output
            if kv_connector_output.is_empty():
                return EMPTY_MODEL_RUNNER_OUTPUT

            output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
            output.kv_connector_output = kv_connector_output
            return output

        # Unpack ephemeral state.
        (
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            sample_hidden_states,
            input_ids,
            positions,
            logits_indices,
            aux_hidden_states,
            ec_connector_output,
            cudagraph_stats,
            slot_mappings,
            batch_desc,
            cudagraph_mode,
            device_timeline,
        ) = self.execute_model_state
        # Clear ephemeral state.
        self.execute_model_state = None

        # Apply structured output bitmasks if present.
        if grammar_output is not None:
            apply_grammar_bitmask(
                scheduler_output, grammar_output, self.input_batch, logits
            )

        device_type = getattr(self.device, "type", "cuda")
        if (
            _XPU_ASYNC_OUTPUT_DEVICE_TIMING
            or _XPU_PRE_SAMPLER_BOUNDARY_TIMING
            or _XPU_STAGE_BOUNDARY_SYNC
        ) and (
            self.use_async_scheduling
            or _XPU_PRE_SAMPLER_BOUNDARY_TIMING
            or _XPU_STAGE_BOUNDARY_SYNC
        ):
            if device_timeline is None:
                device_timeline = {}
            device_timeline["sample_start_event"] = (
                _xpu_async_output_record_timeline_event(
                    "sample_start_event", device_type
                )
            )
            device_timeline["host_sample_start_ns"] = time.perf_counter_ns()
        else:
            device_timeline = None

        self._trace_xpu_replay_microscope(
            stage="pre_sample",
            scheduler_output=scheduler_output,
            num_reqs=self.input_batch.num_reqs,
            batch_desc=batch_desc,
            cudagraph_mode=cudagraph_mode,
            input_ids=input_ids,
            positions=positions,
            logits_indices=logits_indices,
            sample_hidden_states=sample_hidden_states,
            logits=logits,
            spec_decode_metadata=spec_decode_metadata,
        )
        with (
            record_function_or_nullcontext("gpu_model_runner: sample"),
            timed_region("gpu_model_runner.sample_total"),
        ):
            sampler_output = self._sample(logits, spec_decode_metadata)
        _xpu_sync_debug_stage("after_sample")
        sampler_output.sampled_token_ids = self._sync_xpu_sampled_token_ids_across_tp(
            sampler_output.sampled_token_ids,
            env_name="VLLM_XPU_SYNC_SAMPLER_TOKENS",
            default="0",
            timing_label="gpu_model_runner.sampler_sync_tokens",
            strict_env_name="VLLM_XPU_SYNC_SAMPLER_TOKENS_STRICT",
        )
        self._xpu_clear_placeholder_only_replacement_suppression(
            sampler_output, scheduler_output
        )
        self._trace_xpu_replay_microscope(
            stage="sampler_output",
            scheduler_output=scheduler_output,
            num_reqs=self.input_batch.num_reqs,
            batch_desc=batch_desc,
            cudagraph_mode=cudagraph_mode,
            input_ids=input_ids,
            positions=positions,
            logits_indices=logits_indices,
            sample_hidden_states=sample_hidden_states,
            logits=logits,
            sampler_output=sampler_output,
            spec_decode_metadata=spec_decode_metadata,
        )
        if device_timeline is not None:
            sampler_timeline = getattr(sampler_output, "_xpu_sampler_timeline", None)
            if isinstance(sampler_timeline, dict):
                device_timeline.update(sampler_timeline)
            device_timeline["sample_end_event"] = (
                _xpu_async_output_record_timeline_event("sample_end_event", device_type)
            )
            device_timeline["host_sample_end_ns"] = time.perf_counter_ns()

        if (
            self.use_async_scheduling
            and os.environ.get("VLLM_XPU_ASYNC_CLONE_SAMPLED_TOKEN_IDS", "0") == "1"
            and sampler_output.sampled_token_ids.device.type == "xpu"
        ):
            # XPU async scheduling reuses the sampled-token tensor both as the
            # next decode input and for an overlapped D2H output copy. Keep a
            # private device allocation to avoid sampler-buffer lifetime/order
            # issues while staying on the GPU fast path.
            sampler_output.sampled_token_ids = sampler_output.sampled_token_ids.clone()

        sampled_token_ids_for_next_input = self._xpu_sampled_token_ids_for_next_input(
            sampler_output.sampled_token_ids,
            scheduler_output,
            sampler_output.xpu_suppressed_bonus_mask,
            sampler_output.xpu_suppressed_replacement_mask,
        )

        self._update_states_after_model_execute(
            sampled_token_ids_for_next_input,
            scheduler_output,
            sampler_output.xpu_suppressed_bonus_mask,
            sampler_output.xpu_suppressed_replacement_mask,
            sampler_output.xpu_ddtree_path_indices,
            sampler_output.xpu_ddtree_winner_indices,
        )
        if device_timeline is not None:
            device_timeline["state_update_end_event"] = (
                _xpu_async_output_record_timeline_event(
                    "state_update_end_event", device_type
                )
            )
            device_timeline["host_state_update_end_ns"] = time.perf_counter_ns()
        if self.use_async_scheduling:
            pp = get_pp_group()
            # For torchrun external_launcher PP mode with broadcast_pp_output=True,
            # PP outputs have been broadcasted to all ranks at logits computation.
            # Therefore, here is no need to send sampled token ids again in this case.
            if not self.broadcast_pp_output and pp.world_size > 1 and pp.is_last_rank:
                self._pp_broadcast_prev_sampled_token_ids(
                    sampler_output.sampled_token_ids
                )

        self._draft_token_ids = None
        self._draft_token_req_ids = None
        self.valid_sampled_token_count_gpu = None
        self.input_batch.prev_sampled_token_ids = None

        def propose_draft_token_ids(sampled_token_ids):
            assert spec_decode_common_attn_metadata is not None
            with (
                record_function_or_nullcontext("gpu_model_runner: draft"),
                timed_region("gpu_model_runner.draft_total"),
            ):
                self._draft_token_ids = self.propose_draft_token_ids(
                    scheduler_output,
                    sampled_token_ids,
                    self.input_batch.sampling_metadata,
                    hidden_states,
                    sample_hidden_states,
                    aux_hidden_states,
                    spec_decode_metadata,
                    spec_decode_common_attn_metadata,
                    slot_mappings,
                    sampler_output.xpu_ddtree_path_indices,
                )
                if (
                    os.environ.get("VLLM_XPU_DRAFT_ORACLE_TRACE", "").strip().lower()
                    in ("1", "true", "yes", "on")
                    and self._xpu_cow_worker_trace_enabled()
                ):
                    try:
                        rows = []
                        if torch.is_tensor(self._draft_token_ids):
                            draft_rows = self._draft_token_ids.detach().cpu().tolist()
                        else:
                            draft_rows = list(self._draft_token_ids)
                        if torch.is_tensor(sampled_token_ids):
                            sampled_rows = sampled_token_ids.detach().cpu().tolist()
                        else:
                            sampled_rows = sampled_token_ids
                        for row_idx, req_id in enumerate(self.input_batch.req_ids):
                            draft_ids = (
                                draft_rows[row_idx] if row_idx < len(draft_rows) else []
                            )
                            sampled_ids = (
                                sampled_rows[row_idx]
                                if isinstance(sampled_rows, list)
                                and row_idx < len(sampled_rows)
                                else []
                            )
                            rows.append(
                                {
                                    "row": int(row_idx),
                                    "req_id": str(req_id),
                                    "draft_token_ids": [int(tok) for tok in draft_ids],
                                    "sampled_token_ids": [
                                        int(tok) for tok in sampled_ids
                                    ]
                                    if isinstance(sampled_ids, list)
                                    else [],
                                    "num_tokens_no_spec": int(
                                        self.input_batch.num_tokens_no_spec[row_idx]
                                    ),
                                    "num_computed_tokens_cpu": int(
                                        self.input_batch.num_computed_tokens_cpu[
                                            row_idx
                                        ]
                                    ),
                                    "num_accepted_tokens_cpu": int(
                                        self.input_batch.num_accepted_tokens_cpu[
                                            row_idx
                                        ]
                                    ),
                                }
                            )
                        self._trace_xpu_cow_worker_event(
                            stage="draft_oracle_proposed_tokens",
                            scheduler_output=scheduler_output,
                            extra={
                                "num_reqs": len(rows),
                                "rows": rows,
                                "trace_only": True,
                            },
                        )
                    except Exception:
                        logger.exception(
                            "Failed to trace XPU draft oracle proposed tokens"
                        )
                if os.environ.get("VLLM_XPU_TRACE_NGRAM_PP"):
                    if torch.is_tensor(self._draft_token_ids):
                        draft_summary = {
                            "shape": tuple(self._draft_token_ids.shape),
                            "dtype": str(self._draft_token_ids.dtype),
                        }
                    else:
                        draft_summary = [
                            len(toks) for toks in self._draft_token_ids[:4]
                        ]
                    if torch.is_tensor(sampled_token_ids):
                        sampled_summary = {
                            "shape": tuple(sampled_token_ids.shape),
                            "dtype": str(sampled_token_ids.dtype),
                        }
                    else:
                        sampled_summary = [len(toks) for toks in sampled_token_ids[:4]]
                    logger.warning(
                        "XPU ngram proposed pp_rank=%s first=%s last=%s "
                        "method=%s sampled=%s draft=%s req_ids=%s",
                        get_pp_group().rank_in_group,
                        get_pp_group().is_first_rank,
                        get_pp_group().is_last_rank,
                        spec_config.method,
                        sampled_summary,
                        draft_summary,
                        self.input_batch.req_ids,
                    )
                self._copy_draft_token_ids_to_cpu(scheduler_output)

        spec_config = self.speculative_config
        propose_drafts_after_bookkeeping = False
        if spec_config is not None:
            # Decide whether to run the drafter or zero out draft tokens.
            input_fits_in_drafter = spec_decode_common_attn_metadata is not None and (
                spec_decode_common_attn_metadata.max_seq_len + self.num_spec_tokens
                <= self.effective_drafter_max_model_len
            )
            if self.xpu_draft_fit_trace_file and (
                self.xpu_draft_fit_trace_max_lines <= 0
                or self.xpu_draft_fit_trace_lines < self.xpu_draft_fit_trace_max_lines
            ):
                try:
                    payload = {
                        "ts": time.time(),
                        "input_fits_in_drafter": bool(input_fits_in_drafter),
                        "has_spec_decode_metadata": (
                            spec_decode_common_attn_metadata is not None
                        ),
                        "max_seq_len": (
                            None
                            if spec_decode_common_attn_metadata is None
                            else int(spec_decode_common_attn_metadata.max_seq_len)
                        ),
                        "num_spec_tokens": int(self.num_spec_tokens),
                        "effective_drafter_max_model_len": int(
                            self.effective_drafter_max_model_len
                        ),
                        "num_reqs": len(self.input_batch.req_ids),
                        "req_ids": list(self.input_batch.req_ids),
                    }
                    with open(
                        self.xpu_draft_fit_trace_file, "a", encoding="utf-8"
                    ) as handle:
                        handle.write(json.dumps(payload, sort_keys=True) + "\n")
                    self.xpu_draft_fit_trace_lines += 1
                except Exception:
                    logger.exception("Failed to write XPU draft-fit trace")
            use_gpu_toks = (
                spec_config.use_eagle()
                or spec_config.uses_draft_model()
                or spec_config.uses_extract_hidden_states()
            ) and not spec_config.disable_padded_drafter_batch
            if use_gpu_toks:
                # EAGLE/DraftModel speculative decoding can use the GPU sampled tokens
                # as inputs, and does not need to wait for bookkeeping to finish.
                assert isinstance(
                    self.drafter,
                    EagleProposer
                    | DFlashProposer
                    | DraftModelProposer
                    | ExtractHiddenStatesProposer,
                )
                sampled_token_ids = sampled_token_ids_for_next_input
                if input_fits_in_drafter:
                    propose_draft_token_ids(sampled_token_ids)
                elif self.valid_sampled_token_count_event is not None:
                    assert spec_decode_common_attn_metadata is not None
                    next_token_ids, valid_sampled_tokens_count = (
                        self.drafter.prepare_next_token_ids_padded(
                            sampled_token_ids,
                            self.requests,
                            self.input_batch,
                            self.discard_request_mask.gpu,
                        )
                    )
                    self._copy_valid_sampled_token_count(
                        next_token_ids, valid_sampled_tokens_count
                    )
            elif (
                spec_config.use_ngram_gpu()
                and not spec_config.disable_padded_drafter_batch
            ):
                assert isinstance(self.drafter, NgramProposerGPU)
                sampled_token_ids = sampled_token_ids_for_next_input
                if input_fits_in_drafter:
                    propose_draft_token_ids(sampled_token_ids)
                elif self.valid_sampled_token_count_event is not None:
                    assert spec_decode_common_attn_metadata is not None
                    next_token_ids, valid_sampled_tokens_count, _ = (
                        self.drafter.update_token_ids_ngram(
                            sampled_token_ids,
                            self.input_batch,
                            self.token_ids_gpu_tensor,
                            self.num_tokens_no_spec_gpu,
                            self.discard_request_mask.gpu,
                        )
                    )
                    self._copy_valid_sampled_token_count(
                        next_token_ids, valid_sampled_tokens_count
                    )
            else:
                propose_drafts_after_bookkeeping = input_fits_in_drafter

            if not input_fits_in_drafter:
                # Zero out draft tokens so the scheduler doesn't schedule
                # stale drafts from the previous step.
                # For Nemotron-H: it is necessary to zero out the draft tokens,
                # otherwise the stale tokens will corrupt Mamba recurrent
                # state and logprobs for sequences near max_model_len.
                self._draft_token_ids = torch.zeros(
                    1, device=self.device, dtype=torch.int32
                ).expand(len(self.input_batch.req_ids), self.num_spec_tokens)
                self._copy_draft_token_ids_to_cpu(scheduler_output, zeros_only=True)

        if device_timeline is not None:
            device_timeline["bookkeeping_start_event"] = (
                _xpu_async_output_record_timeline_event(
                    "bookkeeping_start_event", device_type
                )
            )
            device_timeline["host_bookkeeping_start_ns"] = time.perf_counter_ns()

        with record_function_or_nullcontext("gpu_model_runner: bookkeep"):
            with timed_region("gpu_model_runner.bookkeeping_sync"):
                (
                    num_nans_in_logits,
                    logprobs_lists,
                    valid_sampled_token_ids,
                    prompt_logprobs_dict,
                    req_ids_output_copy,
                    req_id_to_index_output_copy,
                    invalid_req_indices,
                ) = self._bookkeeping_sync(
                    scheduler_output,
                    sampler_output,
                    logits,
                    hidden_states,
                    scheduler_output.total_num_scheduled_tokens,
                )
        dump_valid_sampled_token_ids = valid_sampled_token_ids
        if (
            self.xpu_eagle_data_dump_dir
            and not dump_valid_sampled_token_ids
            and torch.is_tensor(sampler_output.sampled_token_ids)
        ):
            try:
                sampled_for_dump = sampler_output.sampled_token_ids
                if sampled_for_dump.shape[-1] == 1:
                    dump_valid_sampled_token_ids = self._to_list(sampled_for_dump)
                    for i in invalid_req_indices:
                        dump_valid_sampled_token_ids[int(i)].clear()
                else:
                    dump_valid_sampled_token_ids, _ = RejectionSampler.parse_output(
                        sampled_for_dump,
                        self.input_batch.vocab_size,
                        invalid_req_indices,
                        logprobs_tensors=None,
                    )
            except Exception as exc:
                self._xpu_eagle_data_dump_debug(
                    "fallback_sampled_ids_failed",
                    error=repr(exc),
                )
        self._dump_xpu_eagle_training_step(
            all_hidden_states=(
                hidden_states if torch.is_tensor(hidden_states) else None
            ),
            sample_hidden_states=sample_hidden_states,
            aux_hidden_states=aux_hidden_states,
            input_ids=input_ids,
            positions=positions,
            logits_indices=logits_indices,
            valid_sampled_token_ids=dump_valid_sampled_token_ids,
            req_ids_output_copy=req_ids_output_copy,
            req_id_to_index_output_copy=req_id_to_index_output_copy,
            scheduler_output=scheduler_output,
        )
        if device_timeline is not None:
            device_timeline["bookkeeping_end_event"] = (
                _xpu_async_output_record_timeline_event(
                    "bookkeeping_end_event", device_type
                )
            )
            device_timeline["host_bookkeeping_end_ns"] = time.perf_counter_ns()

        if propose_drafts_after_bookkeeping:
            # ngram and other speculative decoding methods use the sampled
            # tokens on the CPU, so they are run after bookkeeping.
            propose_draft_token_ids(valid_sampled_token_ids)

        # Finalize KV connector (wait_for_save + clear metadata) after
        # draft model runs. Deferred from target model forward to allow
        # draft model to also save its KV cache.
        if spec_config is not None:
            self.finalize_kv_connector()

        with record_function_or_nullcontext("gpu_model_runner: eplb"):
            self.eplb_step()

        # self.kv_connector_output may be modified during drafting
        kv_connector_output = self.kv_connector_output
        self.kv_connector_output = None

        with record_function_or_nullcontext("gpu_model_runner: ModelRunnerOutput"):
            if self.routed_experts_initialized:
                capturer = RoutedExpertsCapturer.get_instance()
                if capturer is not None:
                    capturer.save_captured_experts(indices=self.slot_mapping)  # noqa
                else:
                    logger.error("RoutedExpertsCapturer not initialized.")

            output = ModelRunnerOutput(
                req_ids=req_ids_output_copy,
                req_id_to_index=req_id_to_index_output_copy,
                sampled_token_ids=valid_sampled_token_ids,
                xpu_suppressed_bonus_req_ids=_xpu_mask_to_req_ids(
                    sampler_output.xpu_suppressed_bonus_mask,
                    req_ids_output_copy,
                ),
                xpu_suppressed_replacement_req_ids=_xpu_mask_to_req_ids(
                    sampler_output.xpu_suppressed_replacement_mask,
                    req_ids_output_copy,
                ),
                logprobs=logprobs_lists,
                prompt_logprobs_dict=prompt_logprobs_dict,
                kv_connector_output=kv_connector_output,
                ec_connector_output=ec_connector_output
                if self.supports_mm_inputs
                else None,
                num_nans_in_logits=num_nans_in_logits,
                cudagraph_stats=cudagraph_stats,
            )
        if device_timeline is not None:
            device_timeline["pre_async_wrap_event"] = (
                _xpu_async_output_record_timeline_event(
                    "pre_async_wrap_event", device_type
                )
            )
            device_timeline["host_pre_async_wrap_ns"] = time.perf_counter_ns()

        should_print_stage, stage_event_id, stage_rank = (
            _xpu_stage_boundary_should_print()
        )
        if should_print_stage and device_timeline is not None:
            stage_events = (
                ("execute_entry_event", "execute_entry", "host_execute_entry_ns"),
                ("forward_start_event", "forward_start", "host_forward_start_ns"),
                ("forward_end_event", "forward_end", "host_forward_end_ns"),
                (
                    "select_sample_hidden_start_event",
                    "select_sample_hidden_start",
                    "host_select_sample_hidden_start_ns",
                ),
                (
                    "select_sample_hidden_end_event",
                    "select_sample_hidden_end",
                    "host_select_sample_hidden_end_ns",
                ),
                (
                    "compute_logits_start_event",
                    "compute_logits_start",
                    "host_compute_logits_start_ns",
                ),
                (
                    "compute_logits_end_event",
                    "compute_logits_end",
                    "host_compute_logits_end_ns",
                ),
                (
                    "execute_state_ready_event",
                    "execute_state_ready",
                    "host_execute_state_ready_ns",
                ),
                ("sample_start_event", "sample_start", "host_sample_start_ns"),
                ("sample_end_event", "sample_end", "host_sample_end_ns"),
                (
                    "state_update_end_event",
                    "state_update_end",
                    "host_state_update_end_ns",
                ),
                (
                    "bookkeeping_start_event",
                    "bookkeeping_start",
                    "host_bookkeeping_start_ns",
                ),
                (
                    "bookkeeping_end_event",
                    "bookkeeping_end",
                    "host_bookkeeping_end_ns",
                ),
                (
                    "pre_async_wrap_event",
                    "pre_async_wrap",
                    "host_pre_async_wrap_ns",
                ),
            )
            stage_sync_ms: dict[str, float] = {}
            host_since_execute_entry_ms: dict[str, float] = {}
            host_delta_ms: dict[str, float] = {}
            prev_host_ns: int | None = None
            execute_entry_host_ns = device_timeline.get("host_execute_entry_ns")
            for event_key, timing_key, host_key in stage_events:
                event = device_timeline.get(event_key)
                if event is not None:
                    sync_start_ns = time.perf_counter_ns()
                    event.synchronize()
                    stage_sync_ms[timing_key] = _xpu_async_output_ms_since(
                        sync_start_ns
                    )
                host_ns = device_timeline.get(host_key)
                if isinstance(host_ns, int):
                    if isinstance(execute_entry_host_ns, int):
                        host_since_execute_entry_ms[timing_key] = (
                            host_ns - execute_entry_host_ns
                        ) / 1e6
                    if prev_host_ns is not None:
                        host_delta_ms[timing_key] = (host_ns - prev_host_ns) / 1e6
                    prev_host_ns = host_ns
            device_elapsed_ms: dict[str, float | None] = {}
            if _XPU_STAGE_BOUNDARY_DEVICE_ELAPSED:
                for start_key, end_key, timing_key in (
                    (
                        "execute_entry_event",
                        "forward_start_event",
                        "execute_to_forward_start",
                    ),
                    ("forward_start_event", "forward_end_event", "forward"),
                    (
                        "forward_end_event",
                        "compute_logits_start_event",
                        "forward_to_logits_start",
                    ),
                    (
                        "compute_logits_start_event",
                        "compute_logits_end_event",
                        "compute_logits",
                    ),
                    (
                        "compute_logits_end_event",
                        "sample_start_event",
                        "logits_to_sample_start",
                    ),
                    ("sample_start_event", "sample_end_event", "sample"),
                    (
                        "sample_end_event",
                        "state_update_end_event",
                        "sample_to_state_update_end",
                    ),
                    (
                        "state_update_end_event",
                        "bookkeeping_start_event",
                        "state_update_to_bookkeeping_start",
                    ),
                    (
                        "bookkeeping_start_event",
                        "bookkeeping_end_event",
                        "bookkeeping",
                    ),
                    (
                        "bookkeeping_end_event",
                        "pre_async_wrap_event",
                        "bookkeeping_to_pre_async_wrap",
                    ),
                ):
                    device_elapsed_ms[timing_key] = _xpu_async_output_elapsed_ms(
                        device_timeline.get(start_key),
                        device_timeline.get(end_key),
                    )
            _xpu_stage_boundary_print(
                {
                    "event_id": stage_event_id,
                    "rank": stage_rank,
                    "pid": os.getpid(),
                    "device_type": device_type,
                    "device": str(self.device),
                    "local_rank": os.environ.get("LOCAL_RANK"),
                    "global_rank": os.environ.get("RANK"),
                    "num_reqs": int(self.input_batch.num_reqs),
                    "num_tokens": int(scheduler_output.total_num_scheduled_tokens),
                    "cudagraph_mode": str(cudagraph_mode),
                    "batch_desc_num_tokens": int(batch_desc.num_tokens),
                    "batch_desc_num_reqs": None
                    if batch_desc.num_reqs is None
                    else int(batch_desc.num_reqs),
                    "use_async_scheduling": bool(self.use_async_scheduling),
                    "stage_sync_ms": stage_sync_ms,
                    "host_delta_ms": host_delta_ms,
                    "host_since_execute_entry_ms": host_since_execute_entry_ms,
                    "device_elapsed_ms": device_elapsed_ms,
                }
            )

        if not self.use_async_scheduling:
            self._finish_xpu_timing_step("ok")
            return output

        with (
            record_function_or_nullcontext(
                "gpu_model_runner: AsyncGPUModelRunnerOutput"
            ),
            timed_region("gpu_model_runner.async_output_wrap"),
        ):
            async_output = AsyncGPUModelRunnerOutput(
                model_runner_output=output,
                sampled_token_ids=sampler_output.sampled_token_ids,
                logprobs_tensors=sampler_output.logprobs_tensors,
                invalid_req_indices=invalid_req_indices,
                async_output_copy_stream=self._get_or_create_async_output_copy_stream(),
                vocab_size=self.input_batch.vocab_size,
                sampled_token_ids_cpu_buffer=(
                    self._get_async_sampled_token_ids_cpu_buffer(
                        sampler_output.sampled_token_ids
                    )
                ),
                device_timeline=device_timeline,
                xpu_suppressed_bonus_mask=(sampler_output.xpu_suppressed_bonus_mask),
                xpu_suppressed_replacement_mask=(
                    sampler_output.xpu_suppressed_replacement_mask
                ),
            )
        with record_function_or_nullcontext(
            "gpu_model_runner: set_async_sampled_token_ids"
        ):
            # Save ref of sampled_token_ids CPU tensor if the batch contains
            # any requests with sampling params that require output ids.
            self.input_batch.set_async_sampled_token_ids(
                async_output.sampled_token_ids_cpu,
                async_output.async_copy_ready_event,
            )

        if (
            self.device.type == "xpu"
            and os.environ.get("VLLM_XPU_SYNC_BEFORE_ASYNC_OUTPUT_RETURN", "0") == "1"
        ):
            torch.xpu.synchronize()

        self._finish_xpu_timing_step("ok")
        return async_output

    def _pp_broadcast_prev_sampled_token_ids(
        self, sampled_token_ids: torch.Tensor
    ) -> None:
        """Broadcast sampled token ids (GPU) from last PP stage"""
        pp = get_pp_group()
        assert pp.is_last_rank
        # `prev_sampled_token_ids` is expected to have shape [num_reqs, 1].
        assert sampled_token_ids.dim() == 2 and sampled_token_ids.shape[-1] == 1, (
            "PP+async expects sampled_token_ids to have shape [num_reqs, 1]"
        )
        # Skip for chunked prefill: sampled tokens are dummy
        # and will be discarded, no need to broadcast.
        if not self._is_all_reqs_chunked_prefill():
            torch.distributed.broadcast(
                sampled_token_ids, src=pp.rank, group=pp.device_group
            )

    def _pp_receive_prev_sampled_token_ids_to_input_batch(self) -> None:
        """Receive sampled token ids broadcast from last PP stage"""
        pp = get_pp_group()
        assert not pp.is_last_rank
        num_reqs = self.input_batch.num_reqs
        # `prev_sampled_token_ids` is expected to have shape [num_reqs, 1].
        recv = torch.empty((num_reqs, 1), dtype=torch.int32, device=self.device)
        # skip for chunked prefill.
        if not self._is_all_reqs_chunked_prefill():
            torch.distributed.broadcast(recv, src=pp.last_rank, group=pp.device_group)
        self.input_batch.prev_sampled_token_ids = recv

        # construct `prev_req_id_to_index` here so `_prepare_input_ids`
        # can map req_id -> previous batch row
        discard_req_indices = np.nonzero(self.discard_request_mask.np[:num_reqs])[0]
        discard_req_indices_set = set(discard_req_indices)
        prev_req_id_to_index: dict[str, int] = {}
        for i, req_id in enumerate(self.input_batch.req_ids):
            if i in discard_req_indices_set:
                continue
            prev_req_id_to_index[req_id] = i
            # PP+async scheduling: advance per-request local cached output length by
            # appending a placeholder (-1) token id.
            if (req_state := self.requests.get(req_id)) is not None:
                req_state.output_token_ids.append(-1)
        self.input_batch.prev_req_id_to_index = prev_req_id_to_index

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        if not self.num_spec_tokens or not self._draft_token_req_ids:
            if os.environ.get("VLLM_XPU_TRACE_NGRAM_PP"):
                logger.warning(
                    "XPU ngram take_draft none pp_rank=%s first=%s last=%s "
                    "num_spec_tokens=%s has_req_ids=%s",
                    get_pp_group().rank_in_group,
                    get_pp_group().is_first_rank,
                    get_pp_group().is_last_rank,
                    self.num_spec_tokens,
                    bool(self._draft_token_req_ids),
                )
            return None
        draft_token_ids, req_ids = self._get_draft_token_ids_cpu()
        if os.environ.get("VLLM_XPU_TRACE_NGRAM_PP"):
            logger.warning(
                "XPU ngram take_draft pp_rank=%s first=%s last=%s "
                "req_ids=%s draft_lens=%s",
                get_pp_group().rank_in_group,
                get_pp_group().is_first_rank,
                get_pp_group().is_last_rank,
                req_ids,
                [len(toks) for toks in draft_token_ids[:4]],
            )
        tree_metadata = None
        if isinstance(self.drafter, DFlashProposer):
            tree_metadata = self.drafter.take_last_ddtree_metadata()
        elif isinstance(self.drafter, EagleProposer | DraftModelProposer):
            tree_metadata = self.drafter.get_fixed_tree_metadata(len(req_ids))
        if tree_metadata is None:
            return DraftTokenIds(req_ids, draft_token_ids)
        parents, depths = tree_metadata
        if len(parents) != len(req_ids) or len(depths) != len(req_ids):
            raise RuntimeError(
                "Speculative tree metadata batch does not match copied draft IDs: "
                f"requests={len(req_ids)}, parents={len(parents)}, "
                f"depths={len(depths)}"
            )
        return DraftTokenIds(
            req_ids,
            draft_token_ids,
            draft_parent_indices=parents,
            draft_depths=depths,
        )

    def _copy_draft_token_ids_to_cpu(
        self, scheduler_output: "SchedulerOutput", zeros_only: bool = False
    ) -> None:
        # Check if we need to copy draft tokens to CPU. In async scheduling,
        # we only copy when needed for structured output, penalties or bad_words.
        if self.use_async_scheduling and not (
            scheduler_output.has_structured_output_requests
            or self.input_batch.sampling_metadata.output_token_ids
        ):
            return
        # We must also set the corresponding request ids.
        self._draft_token_req_ids = self.input_batch.req_ids.copy()

        draft_token_ids: torch.Tensor = self._draft_token_ids
        if not torch.is_tensor(draft_token_ids):
            return
        assert self.draft_token_ids_event is not None
        assert self.draft_token_ids_copy_stream is not None
        assert self.draft_token_ids_cpu is not None
        default_stream = torch.cuda.current_stream()
        num_reqs = draft_token_ids.shape[0]
        with timed_region("gpu_model_runner.draft_copy_to_cpu_launch"):
            with torch.cuda.stream(self.draft_token_ids_copy_stream):
                if not zeros_only:
                    # Trigger async copy of draft token ids to cpu.
                    self.draft_token_ids_copy_stream.wait_stream(default_stream)
                    self.draft_token_ids_cpu[:num_reqs].copy_(
                        draft_token_ids, non_blocking=True
                    )
                else:
                    # No copy needed, just zero-out cpu tensor.
                    self.draft_token_ids_cpu[:num_reqs] = 0
                self.draft_token_ids_event.record()

    def _get_draft_token_ids_cpu(self) -> tuple[list[list[int]], list[str]]:
        if isinstance(self._draft_token_ids, list):
            return self._draft_token_ids, self.input_batch.req_ids
        req_ids = self._draft_token_req_ids
        if req_ids is None:
            return [], []
        assert self.draft_token_ids_event is not None
        assert self.draft_token_ids_cpu is not None
        with timed_region("gpu_model_runner.draft_cpu_event_wait"):
            self.draft_token_ids_event.synchronize()
        with timed_region("gpu_model_runner.draft_cpu_tolist"):
            draft_token_ids = self.draft_token_ids_cpu[
                : len(req_ids), : self.num_spec_tokens
            ].tolist()
        return draft_token_ids, req_ids

    def _copy_valid_sampled_token_count(
        self, next_token_ids: torch.Tensor, valid_sampled_tokens_count: torch.Tensor
    ) -> None:
        if self.valid_sampled_token_count_event is None:
            return

        default_stream = torch.cuda.current_stream()
        # Initialize a new stream to overlap the copy operation with
        # prepare_input of draft model.
        with timed_region("gpu_model_runner.valid_count_copy_to_cpu_launch"):
            with torch.cuda.stream(self.valid_sampled_token_count_copy_stream):
                self.valid_sampled_token_count_copy_stream.wait_stream(default_stream)  # type: ignore
                counts = valid_sampled_tokens_count
                counts_cpu = self.valid_sampled_token_count_cpu
                assert counts_cpu is not None
                counts_cpu[: counts.shape[0]].copy_(counts, non_blocking=True)
                self.valid_sampled_token_count_event.record()

        if self.use_async_spec_decode:
            # Stash for GPU-side correction in _prepare_inputs.
            self.valid_sampled_token_count_gpu = valid_sampled_tokens_count
        self.input_batch.prev_sampled_token_ids = next_token_ids.unsqueeze(1)

    def _get_valid_sampled_token_count(self) -> list[int]:
        # Wait until valid_sampled_tokens_count is copied to cpu,
        prev_sampled_token_ids = self.input_batch.prev_sampled_token_ids
        sampled_count_event = self.valid_sampled_token_count_event
        if sampled_count_event is None or prev_sampled_token_ids is None:
            return []

        counts_cpu = self.valid_sampled_token_count_cpu
        assert counts_cpu is not None
        with timed_region("gpu_model_runner.valid_count_cpu_event_wait"):
            sampled_count_event.synchronize()
        with timed_region("gpu_model_runner.valid_count_cpu_tolist"):
            return counts_cpu[: prev_sampled_token_ids.shape[0]].tolist()

    def _xpu_trace_branch_regen_candidates(
        self,
        *,
        scheduler_output: "SchedulerOutput",
        sampled_token_ids: torch.Tensor,
        valid_sampled_tokens_count: torch.Tensor,
        next_token_ids: torch.Tensor,
    ) -> None:
        if (
            os.environ.get("VLLM_XPU_BRANCH_REGEN_TRACE", "").strip().lower()
            not in ("1", "true", "yes", "on")
            or not self._xpu_cow_worker_trace_enabled()
        ):
            return

        try:
            raw_counts = valid_sampled_tokens_count.detach().to("cpu")
            next_ids = next_token_ids.detach().to("cpu")
            sampled_rows = sampled_token_ids.detach().to("cpu")
            scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
            draft_only = os.environ.get(
                "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY", ""
            ).strip().lower() in ("1", "true", "yes", "on")
            rows: list[dict[str, Any]] = []
            num_reqs = min(int(raw_counts.shape[0]), len(self.input_batch.req_ids))
            for row in range(num_reqs):
                req_id = self.input_batch.req_ids[row]
                scheduled = (
                    scheduled_spec_tokens.get(req_id, ()) if req_id is not None else ()
                )
                scheduled_len = len(scheduled)
                raw_visible_count = int(raw_counts[row].item())
                if draft_only:
                    draft_prefix_count = min(max(raw_visible_count, 0), scheduled_len)
                else:
                    # Normal verifier rows emit accepted draft tokens plus one
                    # target-owned replacement/bonus token.  A legal branch
                    # candidate can only start from the accepted draft prefix,
                    # never from the replacement/bonus tail.
                    draft_prefix_count = min(
                        max(raw_visible_count - 1, 0), scheduled_len
                    )
                partial_reject = (
                    scheduled_len > 0 and draft_prefix_count < scheduled_len
                )
                full_accept = (
                    scheduled_len > 0
                    and draft_prefix_count == scheduled_len
                    and raw_visible_count > 0
                )
                rows.append(
                    {
                        "row": int(row),
                        "req_id": None if req_id is None else str(req_id),
                        "raw_visible_count": raw_visible_count,
                        "draft_prefix_count": int(draft_prefix_count),
                        "scheduled_spec_len": int(scheduled_len),
                        "first_reject_index": (
                            int(draft_prefix_count) if partial_reject else None
                        ),
                        "partial_reject": bool(partial_reject),
                        "full_accept": bool(full_accept),
                        "draft_only": bool(draft_only),
                        "next_token_id": int(next_ids[row].item()),
                        "scheduled_spec_ids_head": [
                            int(tok) for tok in list(scheduled)[:8]
                        ],
                        "sampled_token_ids_head": [
                            int(tok)
                            for tok in sampled_rows[row].reshape(-1)[:8].tolist()
                        ],
                        "num_tokens_no_spec": int(
                            self.input_batch.num_tokens_no_spec[row]
                        ),
                        "num_computed_tokens_cpu": int(
                            self.input_batch.num_computed_tokens_cpu[row]
                        ),
                        "num_accepted_tokens_cpu": int(
                            self.input_batch.num_accepted_tokens_cpu[row]
                        ),
                    }
                )

            self._trace_xpu_cow_worker_event(
                stage="branch_regen_candidates",
                scheduler_output=scheduler_output,
                extra={
                    "num_reqs": int(num_reqs),
                    "rows": rows,
                    "trace_only": True,
                    "note": (
                        "normal rows use max(raw_visible_count - 1, 0) "
                        "clamped to scheduled_spec_len as accepted draft "
                        "prefix; target-owned replacement/bonus is excluded"
                    ),
                },
            )
        except Exception:
            logger.exception("Failed to trace XPU branch/regenerate candidates")

    def propose_draft_token_ids(
        self,
        scheduler_output: "SchedulerOutput",
        sampled_token_ids: torch.Tensor | list[list[int]],
        sampling_metadata: SamplingMetadata,
        hidden_states: torch.Tensor,
        sample_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        spec_decode_metadata: SpecDecodeMetadata | None,
        common_attn_metadata: CommonAttentionMetadata,
        slot_mappings: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]] | None,
        ddtree_path_indices: torch.Tensor | None = None,
    ) -> list[list[int]] | torch.Tensor:
        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        spec_config = self.speculative_config
        assert spec_config is not None
        if spec_config.method == "ngram":
            from vllm.v1.spec_decode.ngram_proposer import NgramProposer

            assert isinstance(sampled_token_ids, list)
            assert isinstance(self.drafter, NgramProposer)
            draft_token_ids = self.drafter.propose(
                sampled_token_ids,
                self.input_batch.num_tokens_no_spec,
                self.input_batch.token_ids_cpu,
                slot_mappings=slot_mappings,
            )
        elif spec_config.use_ngram_gpu():
            assert isinstance(self.drafter, NgramProposerGPU)
            (
                next_token_ids,
                valid_sampled_tokens_count,
                valid_sampled_token_ids_gpu,
            ) = self.drafter.update_token_ids_ngram(
                sampled_token_ids,
                self.input_batch,
                self.token_ids_gpu_tensor,
                self.num_tokens_no_spec_gpu,
                self.discard_request_mask.gpu,
            )
            self._copy_valid_sampled_token_count(
                next_token_ids, valid_sampled_tokens_count
            )

            batch_size = next_token_ids.shape[0]

            draft_token_ids, num_valid_draft_tokens = self.drafter.propose(
                self.num_tokens_no_spec_gpu[:batch_size],
                self.token_ids_gpu_tensor[:batch_size],
                valid_sampled_token_ids_gpu,
                valid_sampled_tokens_count,
            )

            # Cache valid draft counts for scheduler-side trimming.
            self._num_valid_draft_tokens = num_valid_draft_tokens

            # Async D2H copy on a dedicated stream.
            copy_num_valid_draft_tokens(
                self._num_valid_draft_tokens_cpu,
                self._num_valid_draft_tokens_copy_stream,
                self._num_valid_draft_tokens_event,
                self._num_valid_draft_tokens,
                self.input_batch.num_reqs,
            )
        elif spec_config.method == "suffix":
            assert isinstance(sampled_token_ids, list)
            assert isinstance(self.drafter, SuffixDecodingProposer)
            draft_token_ids = self.drafter.propose(
                self.input_batch, sampled_token_ids, slot_mappings=slot_mappings
            )
        elif spec_config.method == "medusa":
            assert isinstance(sampled_token_ids, list)
            assert isinstance(self.drafter, MedusaProposer)

            if sample_hidden_states.shape[0] == len(sampled_token_ids):
                # The input to the target model does not include draft tokens.
                hidden_states = sample_hidden_states
            else:
                indices = []
                offset = 0
                assert spec_decode_metadata is not None, (
                    "No spec decode metadata for medusa"
                )
                for num_draft, tokens in zip(
                    spec_decode_metadata.num_draft_tokens, sampled_token_ids
                ):
                    indices.append(offset + len(tokens) - 1)
                    offset += num_draft + 1
                indices = torch.tensor(indices, device=self.device)
                hidden_states = sample_hidden_states[indices]

            draft_token_ids = self.drafter.propose(
                target_hidden_states=hidden_states,
                sampling_metadata=sampling_metadata,
                slot_mappings=slot_mappings,
            )
        elif spec_config.uses_extract_hidden_states():
            assert isinstance(self.drafter, ExtractHiddenStatesProposer)
            assert isinstance(sampled_token_ids, torch.Tensor), (
                "sampled_token_ids should be a torch.Tensor for "
                "extract_hidden_states method."
            )
            if not self.use_aux_hidden_state_outputs or aux_hidden_states is None:
                raise ValueError(
                    "aux_hidden_states are required when using `extract_hidden_states`"
                )
            target_hidden_states = [h[:num_scheduled_tokens] for h in aux_hidden_states]

            draft_token_ids = self.drafter.propose(
                sampled_token_ids=sampled_token_ids,
                target_hidden_states=target_hidden_states,
                common_attn_metadata=common_attn_metadata,
                slot_mappings=slot_mappings,
            )
            next_token_ids, valid_sampled_tokens_count = (
                self.drafter.prepare_next_token_ids_padded(
                    sampled_token_ids,
                    self.requests,
                    self.input_batch,
                    self.discard_request_mask.gpu,
                )
            )
            self._copy_valid_sampled_token_count(
                next_token_ids, valid_sampled_tokens_count
            )
            self._xpu_trace_branch_regen_candidates(
                scheduler_output=scheduler_output,
                sampled_token_ids=sampled_token_ids,
                valid_sampled_tokens_count=valid_sampled_tokens_count,
                next_token_ids=next_token_ids,
            )

        elif (
            spec_config.use_eagle()
            or spec_config.use_dflash()
            or spec_config.uses_draft_model()
        ):
            assert isinstance(
                self.drafter, EagleProposer | DFlashProposer | DraftModelProposer
            )
            ddtree_compaction_indices = None
            if (
                spec_decode_metadata is not None
                and spec_decode_metadata.tree_parent_indices is not None
            ):
                if ddtree_path_indices is None or ddtree_path_indices.shape[0] != 1:
                    raise RuntimeError("Missing single-request DDTree winner path")
                root = torch.zeros(
                    (1,), dtype=ddtree_path_indices.dtype, device=self.device
                )
                ddtree_compaction_indices = (
                    torch.cat((root, ddtree_path_indices[0]), dim=0)
                    .clamp_min_(0)
                    .to(torch.long)
                )

            if spec_config.disable_padded_drafter_batch:
                # When padded-batch is disabled, the sampled_token_ids should be
                # the cpu-side list[list[int]] of valid sampled tokens for each
                # request, with invalid requests having empty lists.
                assert isinstance(sampled_token_ids, list), (
                    "sampled_token_ids should be a python list when"
                    "padded-batch is disabled."
                )
                next_token_ids = self.drafter.prepare_next_token_ids_cpu(
                    sampled_token_ids,
                    self.requests,
                    self.input_batch,
                    scheduler_output.num_scheduled_tokens,
                )
            else:
                # When using padded-batch, the sampled_token_ids should be
                # the gpu tensor of sampled tokens for each request, of shape
                # (num_reqs, num_spec_tokens + 1) with rejected tokens having
                # value -1.
                assert isinstance(sampled_token_ids, torch.Tensor), (
                    "sampled_token_ids should be a torch.Tensor when"
                    "padded-batch is enabled."
                )
                with timed_region("gpu_model_runner.draft_prepare_next_token_ids"):
                    next_token_ids, valid_sampled_tokens_count = (
                        self.drafter.prepare_next_token_ids_padded(
                            sampled_token_ids,
                            self.requests,
                            self.input_batch,
                            self.discard_request_mask.gpu,
                        )
                    )
                with timed_region("gpu_model_runner.draft_copy_valid_count"):
                    self._copy_valid_sampled_token_count(
                        next_token_ids, valid_sampled_tokens_count
                    )
                self._xpu_trace_branch_regen_candidates(
                    scheduler_output=scheduler_output,
                    sampled_token_ids=sampled_token_ids,
                    valid_sampled_tokens_count=valid_sampled_tokens_count,
                    next_token_ids=next_token_ids,
                )

            # Let the target override the hidden state fed to the drafter
            # (e.g. DeepSeek V4 MTP needs the pre-hc_head residual). Safe to
            # rebind here: hidden_states was already consumed for sampling
            # above and is not used again in this branch.
            alt = getattr(
                self.get_model(), "get_mtp_target_hidden_states", lambda: None
            )()
            if alt is not None:
                hidden_states = alt

            num_rejected_tokens_gpu = None
            if spec_decode_metadata is None:
                token_indices_to_sample = None
                # input_ids can be None for multimodal models.
                target_token_ids = self.input_ids.gpu[:num_scheduled_tokens]
                target_positions = self._get_positions(num_scheduled_tokens)
                if self.use_aux_hidden_state_outputs:
                    assert aux_hidden_states is not None
                    target_hidden_states = torch.cat(
                        [h[:num_scheduled_tokens] for h in aux_hidden_states], dim=-1
                    )
                else:
                    target_hidden_states = hidden_states[:num_scheduled_tokens]
            else:
                if spec_config.disable_padded_drafter_batch:
                    token_indices_to_sample = None
                    common_attn_metadata, token_indices = self.drafter.prepare_inputs(
                        common_attn_metadata,
                        sampled_token_ids,
                        spec_decode_metadata.num_draft_tokens,
                    )
                    target_token_ids = self.input_ids.gpu[token_indices]
                    target_positions = self._get_positions(token_indices)
                    if self.use_aux_hidden_state_outputs:
                        assert aux_hidden_states is not None
                        target_hidden_states = torch.cat(
                            [h[token_indices] for h in aux_hidden_states], dim=-1
                        )
                    else:
                        target_hidden_states = hidden_states[token_indices]
                else:
                    with timed_region("gpu_model_runner.draft_prepare_inputs"):
                        (
                            common_attn_metadata,
                            token_indices_to_sample,
                            num_rejected_tokens_gpu,
                        ) = self.drafter.prepare_inputs_padded(
                            common_attn_metadata,
                            spec_decode_metadata,
                            valid_sampled_tokens_count,
                        )
                    total_num_tokens = common_attn_metadata.num_actual_tokens
                    # When padding the batch, token_indices is just a range
                    token_indices = (
                        ddtree_compaction_indices[:total_num_tokens]
                        if ddtree_compaction_indices is not None
                        else slice(0, total_num_tokens)
                    )
                    target_token_ids = self.input_ids.gpu[token_indices]
                    target_positions = self._get_positions(token_indices)
                    if self.use_aux_hidden_state_outputs:
                        assert aux_hidden_states is not None
                        target_hidden_states = torch.cat(
                            [h[token_indices] for h in aux_hidden_states], dim=-1
                        )
                    else:
                        target_hidden_states = hidden_states[token_indices]

            if self.supports_mm_inputs and self.drafter.supports_mm_inputs:
                mm_embed_inputs = self._gather_mm_embeddings(
                    scheduler_output,
                    shift_computed_tokens=1,
                )
            else:
                mm_embed_inputs = None

            if isinstance(self.drafter, DFlashProposer):
                self._xpu_dump_ddtree_target_context(
                    target_token_ids=target_token_ids,
                    target_positions=target_positions,
                    target_hidden_states=target_hidden_states,
                    path_indices=ddtree_path_indices,
                    num_rejected_tokens_gpu=num_rejected_tokens_gpu,
                )

            with timed_region("gpu_model_runner.draft_proposer_call"):
                draft_token_ids = self.drafter.propose(
                    target_token_ids=target_token_ids,
                    target_positions=target_positions,
                    target_hidden_states=target_hidden_states,
                    next_token_ids=next_token_ids,
                    token_indices_to_sample=token_indices_to_sample,
                    sampling_metadata=sampling_metadata,
                    common_attn_metadata=common_attn_metadata,
                    mm_embed_inputs=mm_embed_inputs,
                    num_rejected_tokens_gpu=num_rejected_tokens_gpu,
                    slot_mappings=slot_mappings,
                )

        return draft_token_ids

    def update_config(self, overrides: dict[str, Any]) -> None:
        allowed_config_names = {"load_config", "model_config"}
        for config_name, config_overrides in overrides.items():
            assert config_name in allowed_config_names, (
                f"Config `{config_name}` not supported. "
                f"Allowed configs: {allowed_config_names}"
            )
            config = getattr(self, config_name)
            new_config = update_config(config, config_overrides)
            setattr(self, config_name, new_config)

    @instrument(span_name="Loading (GPU)")
    def load_model(self, load_dummy_weights: bool = False) -> None:
        """
        Args:
            load_dummy_weights: load dummy weights instead of real weights.
        """
        logger.info_once(
            "Starting to load model %s...",
            self.model_config.model,
            scope="global",
        )

        if self.parallel_config.enable_eplb:
            self.eplb_state = EplbState(self.parallel_config, self.device)
            eplb_models = 0

        try:
            with DeviceMemoryProfiler() as m:
                time_before_load = time.perf_counter()
                if load_dummy_weights:
                    self.load_config.load_format = "dummy"
                model_loader = get_model_loader(self.load_config)
                self.model = model_loader.load_model(
                    vllm_config=self.vllm_config, model_config=self.model_config
                )
                if self.lora_config:
                    self.model = self.load_lora_model(
                        self.model, self.vllm_config, self.device
                    )
                if hasattr(self, "drafter"):
                    logger.info_once("Loading drafter model...")
                    self.drafter.load_model(self.model)
                    if (
                        hasattr(self.drafter, "model")
                        and is_mixture_of_experts(self.drafter.model)
                        and self.parallel_config.enable_eplb
                    ):
                        assert not self.parallel_config.enable_elastic_ep, (
                            "Elastic EP is not supported with drafter model."
                        )
                        spec_config = self.vllm_config.speculative_config
                        assert spec_config is not None
                        assert spec_config.draft_model_config is not None
                        logger.info_once(
                            "EPLB is enabled for drafter model %s.",
                            spec_config.draft_model_config.model,
                        )
                        if self.eplb_state is None:
                            self.eplb_state = EplbState(
                                self.parallel_config, self.device
                            )
                        self.eplb_state.add_model(
                            self.drafter.model,
                            spec_config.draft_model_config,
                        )
                        eplb_models += 1

                if self.use_aux_hidden_state_outputs:
                    if not supports_eagle3(self.get_model()):
                        raise RuntimeError(
                            "Model does not support EAGLE3 interface but "
                            "aux_hidden_state_outputs was requested"
                        )

                    # The dump-only override lets us collect EAGLE3 training
                    # corpora from target-owned no-spec generations without
                    # loading an external drafter. Otherwise use the
                    # speculative config or the model default.
                    aux_layers = self.xpu_eagle_data_dump_aux_layers
                    if aux_layers:
                        logger.info(
                            "Using auxiliary layers from XPU EAGLE dump env: %s",
                            aux_layers,
                        )
                    else:
                        aux_layers = self._get_eagle3_aux_layers_from_config()
                        if aux_layers:
                            logger.info(
                                "Using auxiliary layers from speculative config: %s",
                                aux_layers,
                            )
                        else:
                            aux_layers = (
                                self.model.get_eagle3_default_aux_hidden_state_layers()
                            )

                    self.model.set_aux_hidden_state_layers(aux_layers)

                if (
                    is_mixture_of_experts(self.model)
                    and self.parallel_config.enable_eplb
                    and not load_dummy_weights
                ):
                    logger.info_once(
                        "EPLB is enabled for model %s.",
                        self.model_config.model,
                    )
                    assert self.eplb_state is not None
                    self.eplb_state.add_model(
                        self.model,
                        self.model_config,
                    )
                    eplb_models += 1

                time_after_load = time.perf_counter()
            self.model_memory_usage = m.consumed_memory
        except torch.cuda.OutOfMemoryError as e:
            msg = (
                "Failed to load model - not enough GPU memory. "
                "Try lowering --gpu-memory-utilization to free memory for weights, "
                "increasing --tensor-parallel-size, or using --quantization. "
                "See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ "
                "for more tips."
            )
            combined_msg = f"{msg} (original error: {e})"
            logger.error(combined_msg)
            raise e
        logger.info_once(
            "Model loading took %s GiB memory and %.6f seconds",
            format_gib(self.model_memory_usage),
            time_after_load - time_before_load,
        )
        if not load_dummy_weights:
            prepare_communication_buffer_for_model(self.model)
            if (drafter := getattr(self, "drafter", None)) and (
                drafter_model := getattr(drafter, "model", None)
            ):
                prepare_communication_buffer_for_model(drafter_model)
        mm_config = self.model_config.multimodal_config
        self.is_multimodal_pruning_enabled = (
            supports_multimodal_pruning(self.get_model())
            and mm_config is not None
            and mm_config.is_multimodal_pruning_enabled()
        )
        self.requires_sequential_video_encoding = hasattr(
            self.get_model(), "requires_sequential_video_encoding"
        )  # Temporary hack for dynamic res video w/o support for bs>1 yet

        if (
            is_mixture_of_experts(self.model)
            and self.parallel_config.enable_eplb
            and not load_dummy_weights
            and self.eplb_state is not None
            and self.eplb_state.is_async
        ):
            self.eplb_state.start_async_loop()

        if (
            self.vllm_config.compilation_config.mode
            == CompilationMode.STOCK_TORCH_COMPILE
        ):
            from vllm.env_override import _apply_constrain_to_fx_strides_patch

            _apply_constrain_to_fx_strides_patch()
            backend = self.vllm_config.compilation_config.init_backend(self.vllm_config)
            compilation_counter.stock_torch_compile_count += 1
            self.model.compile(fullgraph=True, backend=backend)
            return
        # for other compilation modes, cudagraph behavior is controlled by
        # CudagraphWrapper and CudagraphDispatcher of vllm.

        # wrap the model with full cudagraph wrapper if needed.
        cudagraph_mode = self.compilation_config.cudagraph_mode
        assert cudagraph_mode is not None
        if (
            cudagraph_mode.has_full_cudagraphs()
            and not self.parallel_config.use_ubatching
        ):
            self.model = CUDAGraphWrapper(
                self.model, self.vllm_config, runtime_mode=CUDAGraphMode.FULL
            )
        elif self.parallel_config.use_ubatching:
            if cudagraph_mode.has_full_cudagraphs():
                self.model = UBatchWrapper(
                    self.model, self.vllm_config, CUDAGraphMode.FULL, self.device
                )
            else:
                self.model = UBatchWrapper(
                    self.model, self.vllm_config, CUDAGraphMode.NONE, self.device
                )

        get_offloader().post_init()

    def _get_eagle3_aux_layers_from_config(self) -> tuple[int, ...] | None:
        """Extract Eagle3 auxiliary layer indices from speculative config.

        These indices specify which hidden states from the base model should
        be used as auxiliary inputs for the Eagle3 drafter model during
        speculative decoding.

        Returns:
            Tuple of layer indices if found in draft model config,
            None otherwise.
        """
        if not (self.speculative_config and self.speculative_config.draft_model_config):
            return None

        hf_config = self.speculative_config.draft_model_config.hf_config

        layer_ids = getattr(hf_config, "eagle_aux_hidden_state_layer_ids", None)
        if not layer_ids:
            eagle_config = getattr(hf_config, "eagle_config", None)
            if eagle_config and isinstance(eagle_config, dict):
                layer_ids = eagle_config.get("eagle_aux_hidden_state_layer_ids")
        if not layer_ids:
            dflash_config = getattr(hf_config, "dflash_config", None)
            if dflash_config and isinstance(dflash_config, dict):
                # DFlash stores pre-layer IDs; auxiliary captures are emitted
                # after each target layer.
                layer_ids = [
                    i + 1 for i in (dflash_config.get("target_layer_ids") or [])
                ]

        if layer_ids and isinstance(layer_ids, (list, tuple)):
            return tuple(layer_ids)

        return None

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """
        Reload weights from a weights iterator or from disk

        :param weights_iterator: weights to load into model
        :param weights_path: path to load weights from if weights_iterator is not
            provided. Use path of original model if neither is provided.
        :param is_checkpoint_format: set to False if weights have already been processed
            into kernel format (repacking, renaming, etc.)
        """
        # TODO(@kylesayrs): generalize to all runners and loaders
        # argument validation
        if weights_iterator is None and not is_checkpoint_format:
            logger.warning(
                "Reloading from disk means that weights will be in checkpoint format. "
                "Please use `is_checkpoint_format=True` "
                "to avoid weight reloading errors"
            )

        model = self.get_model()
        weights_to_load = {name for name, _ in model.named_parameters()}
        counter_before_reloading = time.perf_counter()

        # load weights from disk if none are provided
        if weights_iterator is None:
            model_loader = get_model_loader(self.load_config)
            if not hasattr(model_loader, "get_all_weights"):
                raise NotImplementedError(
                    f"Model reloading with `{self.load_config.load_format}` format"
                )

            if weights_path is not None:
                self.model_config.model = weights_path
            weights_iterator = model_loader.get_all_weights(self.model_config, model)
            weights_iterator = cast(
                Iterable[tuple[str, torch.Tensor]], weights_iterator
            )

        # begin loading weights
        logger.info_once("Reloading weights inplace...")
        if is_checkpoint_format:
            # load weights from checkpoint/ original model format
            initialize_layerwise_reload(model)
            loaded_weights = model.load_weights(weights_iterator)
            finalize_layerwise_reload(model, self.model_config)

        else:
            # load weights from kernel format
            logger.warning_once(
                "Reloading with `is_checkpoint_format=True` requires that "
                "weights be in kernel format and already sharded",
            )
            loaded_weights = set()
            for name, loaded_weight in weights_iterator:
                param = model.get_parameter(name)  # TODO: buffers?
                param.copy_(loaded_weight)
                loaded_weights.add(name)

        # logging and validation
        counter_after_reloading = time.perf_counter()
        diff_seconds = counter_after_reloading - counter_before_reloading
        logger.info_once(
            "Reloading and processing weights took %.2f seconds",
            diff_seconds,
        )
        if self.model_config.quantization is None and loaded_weights is not None:
            weights_not_loaded = weights_to_load - loaded_weights
            if weights_not_loaded:
                logger.warning(
                    "Following weights were not loaded from checkpoint: %s",
                    weights_not_loaded,
                )

    def _get_prompt_logprobs_dict(
        self,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: dict[str, int],
    ) -> dict[str, LogprobsTensors | None]:
        num_prompt_logprobs_dict = self.num_prompt_logprobs
        if not num_prompt_logprobs_dict:
            return {}

        in_progress_dict = self.input_batch.in_progress_prompt_logprobs_cpu
        prompt_logprobs_dict: dict[str, LogprobsTensors | None] = {}

        # Since prompt logprobs are a rare feature, prioritize simple,
        # maintainable loop over optimal performance.
        completed_prefill_reqs = []
        for req_id, num_prompt_logprobs in num_prompt_logprobs_dict.items():
            num_tokens = num_scheduled_tokens.get(req_id)
            if num_tokens is None:
                # This can happen if the request was preempted in prefill stage.
                continue

            # Get metadata for this request.
            request = self.requests[req_id]
            if request.prompt_token_ids is None:
                # Prompt logprobs is incompatible with prompt embeddings
                continue

            num_prompt_tokens = len(request.prompt_token_ids)
            prompt_token_ids = torch.tensor(request.prompt_token_ids).to(
                self.device, non_blocking=True
            )

            # Set up target LogprobsTensors object.
            logprobs_tensors = in_progress_dict.get(req_id)
            if not logprobs_tensors:
                # Create empty logprobs CPU tensors for the entire prompt.
                # If chunked, we'll copy in slice by slice.
                logprobs_tensors = LogprobsTensors.empty_cpu(
                    num_prompt_tokens - 1, num_prompt_logprobs + 1
                )
                in_progress_dict[req_id] = logprobs_tensors

            # Determine number of logits to retrieve.
            start_idx = request.num_computed_tokens
            start_tok = start_idx + 1
            num_remaining_tokens = num_prompt_tokens - start_tok
            if num_tokens <= num_remaining_tokens:
                # This is a chunk, more tokens remain.
                # In the == case, there are no more prompt logprobs to produce
                # but we want to defer returning them to the next step where we
                # have new generated tokens to return.
                num_logits = num_tokens
            else:
                # This is the last chunk of prompt tokens to return.
                num_logits = num_remaining_tokens
                completed_prefill_reqs.append(req_id)
                prompt_logprobs_dict[req_id] = logprobs_tensors

            if num_logits <= 0:
                # This can happen for the final chunk if we prefilled exactly
                # (num_prompt_tokens - 1) tokens for this request in the prior
                # step. There are no more prompt logprobs to produce.
                continue

            # Get the logits corresponding to this req's prompt tokens.
            # If this is a partial request (i.e. chunked prefill),
            # then there is prompt logprob generated for each index.
            req_idx = self.input_batch.req_id_to_index[req_id]
            offset = self.query_start_loc.np[req_idx].item()
            prompt_hidden_states = hidden_states[offset : offset + num_logits]
            logits = self.model.compute_logits(prompt_hidden_states)

            # Get the "target" tokens for each index. For prompt at index i,
            # the token at prompt index i+1 is the "sampled" token we want
            # to gather the logprob for.
            tgt_token_ids = prompt_token_ids[start_tok : start_tok + num_logits]

            # Compute prompt logprobs.
            logprobs = self.sampler.compute_logprobs(logits)
            token_ids, logprobs, ranks, _ = self.sampler.gather_logprobs(
                logprobs, num_prompt_logprobs, tgt_token_ids
            )

            # Transfer GPU->CPU async.
            chunk_slice = slice(start_idx, start_idx + num_logits)
            logprobs_tensors.logprob_token_ids[chunk_slice].copy_(
                token_ids, non_blocking=True
            )
            logprobs_tensors.logprobs[chunk_slice].copy_(logprobs, non_blocking=True)
            logprobs_tensors.selected_token_ranks[chunk_slice].copy_(
                ranks, non_blocking=True
            )

        # Remove requests that have completed prefill from the batch
        # num_prompt_logprobs_dict.
        for req_id in completed_prefill_reqs:
            del num_prompt_logprobs_dict[req_id]
            del in_progress_dict[req_id]

        # Must synchronize the non-blocking GPU->CPU transfers.
        if prompt_logprobs_dict:
            self._sync_device()

        return prompt_logprobs_dict

    def _get_nans_in_logits(
        self,
        logits: torch.Tensor | None,
    ) -> dict[str, int]:
        try:
            if logits is None:
                return {req_id: 0 for req_id in self.input_batch.req_ids}

            num_nans_in_logits = {}
            num_nans_for_index = logits.isnan().sum(dim=-1).cpu().numpy()
            for req_id in self.input_batch.req_ids:
                req_index = self.input_batch.req_id_to_index[req_id]
                num_nans_in_logits[req_id] = (
                    int(num_nans_for_index[req_index])
                    if num_nans_for_index is not None and req_index < logits.shape[0]
                    else 0
                )
            return num_nans_in_logits
        except IndexError:
            return {}

    @contextmanager
    def maybe_randomize_inputs(
        self, input_ids: torch.Tensor | None, inputs_embeds: torch.Tensor | None
    ):
        """
        Randomize input_ids if VLLM_RANDOMIZE_DP_DUMMY_INPUTS is set.
        This is to help balance expert-selection
         - during profile_run
         - during DP rank dummy run
        """

        dp_size = self.vllm_config.parallel_config.data_parallel_size
        randomize_inputs = envs.VLLM_RANDOMIZE_DP_DUMMY_INPUTS and dp_size > 1
        if not randomize_inputs:
            yield
        elif input_ids is not None:

            @functools.cache
            def rand_input_ids() -> torch.Tensor:
                return torch.randint_like(
                    self.input_ids.gpu,
                    low=0,
                    high=self.model_config.get_vocab_size(),
                )

            logger.debug_once("Randomizing dummy input_ids for DP Rank")
            input_ids.copy_(rand_input_ids()[: input_ids.size(0)], non_blocking=True)
            yield
            input_ids.fill_(0)
        else:

            @functools.cache
            def rand_inputs_embeds() -> torch.Tensor:
                return torch.randn_like(
                    self.inputs_embeds.gpu,
                )

            assert inputs_embeds is not None
            logger.debug_once("Randomizing dummy inputs_embeds for DP Rank")
            inputs_embeds.copy_(
                rand_inputs_embeds()[: inputs_embeds.size(0)], non_blocking=True
            )
            yield
            inputs_embeds.fill_(0)

    def _get_mm_dummy_batch(
        self,
        modality: str,
        max_items_per_batch: int,
    ) -> BatchedTensorInputs:
        """Dummy data for profiling and precompiling multimodal models."""
        assert self.mm_budget is not None

        # Don't use `max_items_per_batch` here to avoid redundant computation
        dummy_mm_inputs = self.mm_registry.get_dummy_mm_inputs(
            self.model_config,
            mm_counts={modality: 1},
            cache=self.mm_budget.cache,
        )
        dummy_mm_item = dummy_mm_inputs["mm_kwargs"][modality][0]

        # We use the cache so that the item is saved to the cache,
        # but not read from the cache
        assert dummy_mm_item is not None, "Item should not already be cached"

        return next(
            mm_kwargs_batch
            for _, _, mm_kwargs_batch in group_and_batch_mm_kwargs(
                [(modality, dummy_mm_item)] * max_items_per_batch,
                device=self.device,
                pin_memory=self.pin_memory,
            )
        )

    def _xpu_static_dummy_logit_indices_enabled(self) -> bool:
        return (
            os.environ.get("VLLM_XPU_DUMMY_LOGIT_INDICES_STATIC", "0") == "1"
            and self.device.type == "xpu"
        )

    def _xpu_dummy_schedule_for_shape(
        self,
        num_tokens: int,
        uniform_decode: bool,
        create_mixed_batch: bool = False,
    ) -> tuple[np.ndarray, int]:
        max_query_len = self.uniform_decode_query_len if uniform_decode else num_tokens
        max_num_reqs = self.scheduler_config.max_num_seqs
        if create_mixed_batch:
            assert not uniform_decode
            num_decode_tokens = min(max_num_reqs - 1, num_tokens // 2)
            num_prefill_tokens = num_tokens - num_decode_tokens
            num_scheduled_tokens_list = [1] * num_decode_tokens + [num_prefill_tokens]
            max_query_len = num_prefill_tokens
        elif uniform_decode:
            num_reqs = min(max_num_reqs, cdiv(num_tokens, max_query_len))
            num_scheduled_tokens_list = [max_query_len] * num_reqs
            if num_tokens % max_query_len != 0:
                num_scheduled_tokens_list[-1] = num_tokens % max_query_len
        else:
            num_reqs = min(num_tokens, max_num_reqs)
            min_tokens_per_req = num_tokens // num_reqs
            num_scheduled_tokens_list = [min_tokens_per_req] * num_reqs
            num_scheduled_tokens_list[-1] += num_tokens % num_reqs

        num_scheduled_tokens = np.array(num_scheduled_tokens_list, dtype=np.int32)
        return num_scheduled_tokens, max_query_len

    def _xpu_dummy_logit_indices_key_for_shape(
        self,
        num_tokens: int,
        uniform_decode: bool,
        create_mixed_batch: bool = False,
    ) -> tuple[int, ...] | None:
        num_scheduled_tokens, _ = self._xpu_dummy_schedule_for_shape(
            num_tokens, uniform_decode, create_mixed_batch
        )
        if np.all(num_scheduled_tokens == 1):
            return None
        logit_indices = np.cumsum(num_scheduled_tokens) - 1
        return tuple(int(index) for index in logit_indices)

    def _xpu_dummy_metadata_key_for_shape(
        self,
        num_tokens: int,
        uniform_decode: bool,
        create_mixed_batch: bool = False,
        profile_seq_lens: int | None = None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        num_scheduled_tokens, max_query_len = self._xpu_dummy_schedule_for_shape(
            num_tokens, uniform_decode, create_mixed_batch
        )
        num_reqs = len(num_scheduled_tokens)
        if profile_seq_lens is not None:
            seq_lens = np.full(num_reqs, profile_seq_lens, dtype=np.int32)
        elif create_mixed_batch:
            num_decode_tokens = num_reqs - 1
            num_prefill_tokens = int(num_scheduled_tokens[-1])
            seq_lens = np.array(
                [1] * num_decode_tokens + [num_prefill_tokens + 1],
                dtype=np.int32,
            )
        else:
            seq_lens = np.full(num_reqs, max_query_len, dtype=np.int32)

        query_start_loc = np.empty(num_reqs + 1, dtype=np.int32)
        query_start_loc[0] = 0
        query_start_loc[1:] = np.cumsum(num_scheduled_tokens)
        return (
            tuple(int(seq_len) for seq_len in seq_lens),
            tuple(int(loc) for loc in query_start_loc),
        )

    @torch.inference_mode()
    def _xpu_get_dummy_metadata_device(
        self, metadata_key: tuple[tuple[int, ...], tuple[int, ...]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._xpu_dummy_metadata_cache.get(metadata_key)
        if cached is not None:
            return cached

        seq_lens_key, query_start_loc_key = metadata_key
        seq_lens_device = torch.zeros_like(self.seq_lens)
        query_start_loc_device = torch.zeros_like(self.query_start_loc.gpu)
        seq_lens_cpu = torch.tensor(seq_lens_key, dtype=self.seq_lens.dtype)
        query_start_loc_cpu = torch.tensor(
            query_start_loc_key, dtype=self.query_start_loc.cpu.dtype
        )
        seq_lens_device[: len(seq_lens_key)].copy_(seq_lens_cpu)
        query_start_loc_device[: len(query_start_loc_key)].copy_(query_start_loc_cpu)
        if len(query_start_loc_key) < query_start_loc_device.numel():
            query_start_loc_device[len(query_start_loc_key) :].fill_(
                query_start_loc_key[-1]
            )
        self._xpu_dummy_metadata_cache[metadata_key] = (
            seq_lens_device,
            query_start_loc_device,
        )
        return seq_lens_device, query_start_loc_device

    def _xpu_restore_dummy_metadata_from_cache(
        self, metadata_key: tuple[tuple[int, ...], tuple[int, ...]]
    ) -> None:
        cached = self._xpu_dummy_metadata_cache.get(metadata_key)
        if cached is None:
            if self._xpu_dummy_static_graph_context:
                raise RuntimeError(
                    "VLLM_XPU_DUMMY_LOGIT_INDICES_STATIC requires preseeded "
                    "dummy metadata before XPU graph capture."
                )
            cached = self._xpu_get_dummy_metadata_device(metadata_key)
        seq_lens_device, query_start_loc_device = cached
        self.seq_lens.copy_(seq_lens_device, non_blocking=True)
        self.query_start_loc.gpu.copy_(query_start_loc_device, non_blocking=True)

    @torch.inference_mode()
    def _xpu_get_dummy_logit_indices_device(
        self, logit_indices_key: tuple[int, ...]
    ) -> torch.Tensor:
        cached = self._xpu_dummy_logit_indices_cache.get(logit_indices_key)
        if cached is not None:
            return cached

        num_reqs = len(logit_indices_key)
        if (
            self._xpu_dummy_logit_indices_cpu is None
            or self._xpu_dummy_logit_indices_cpu.numel() < num_reqs
        ):
            self._xpu_dummy_logit_indices_cpu = torch.empty(
                self.max_num_reqs, dtype=torch.long, pin_memory=self.pin_memory
            )
        device_indices = torch.empty(
            self.max_num_reqs, dtype=torch.long, device=self.device
        )
        self._xpu_dummy_logit_indices_cpu[:num_reqs].copy_(
            torch.tensor(logit_indices_key, dtype=torch.long)
        )
        device_indices[:num_reqs].copy_(self._xpu_dummy_logit_indices_cpu[:num_reqs])
        self._xpu_dummy_logit_indices_cache[logit_indices_key] = device_indices
        self._xpu_dummy_logit_indices_device = device_indices
        self._xpu_dummy_logit_indices_key = logit_indices_key
        return device_indices

    def _xpu_prepare_dummy_logit_indices_for_cudagraphs(
        self, batch_descriptors: list[BatchDescriptor]
    ) -> None:
        if not self._xpu_static_dummy_logit_indices_enabled():
            return

        prepared = False
        for desc in batch_descriptors:
            logit_indices_key = self._xpu_dummy_logit_indices_key_for_shape(
                desc.num_tokens, desc.uniform
            )
            if logit_indices_key is None:
                continue
            self._xpu_get_dummy_logit_indices_device(logit_indices_key)
            prepared = True
        if prepared:
            torch.accelerator.synchronize()

    def _xpu_prepare_dummy_static_tensors_for_cudagraphs(
        self,
        capture_descs: list[tuple[CUDAGraphMode, list[BatchDescriptor]]],
        profile_seq_lens_by_desc: dict[BatchDescriptor, int] | None = None,
    ) -> None:
        if not self._xpu_static_dummy_logit_indices_enabled():
            return

        prepared = False
        for _, descs in capture_descs:
            for desc in descs:
                logit_indices_key = self._xpu_dummy_logit_indices_key_for_shape(
                    desc.num_tokens, desc.uniform
                )
                if logit_indices_key is not None:
                    self._xpu_get_dummy_logit_indices_device(logit_indices_key)
                    prepared = True

                metadata_key = self._xpu_dummy_metadata_key_for_shape(
                    desc.num_tokens, desc.uniform
                )
                self._xpu_get_dummy_metadata_device(metadata_key)
                prepared = True

                profile_seq_lens = (
                    profile_seq_lens_by_desc.get(desc)
                    if profile_seq_lens_by_desc is not None
                    else None
                )
                if profile_seq_lens is not None:
                    metadata_key = self._xpu_dummy_metadata_key_for_shape(
                        desc.num_tokens, desc.uniform, profile_seq_lens=profile_seq_lens
                    )
                    self._xpu_get_dummy_metadata_device(metadata_key)
                    prepared = True

        self.input_batch.block_table.commit_block_table(self.max_num_reqs)
        prepared = True
        if prepared:
            torch.accelerator.synchronize()

    @torch.inference_mode()
    def _dummy_run(
        self,
        num_tokens: int,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        force_attention: bool = False,
        uniform_decode: bool = False,
        allow_microbatching: bool = True,
        skip_eplb: bool = False,
        is_profile: bool = False,
        create_mixed_batch: bool = False,
        remove_lora: bool = True,
        is_graph_capturing: bool = False,
        num_active_loras: int = 0,
        profile_seq_lens: int | None = None,
        xpu_static_dummy_metadata: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run a dummy forward pass to warm up/profile run or capture the
        CUDA graph for the model.

        Args:
            num_tokens: Number of tokens to run the dummy forward pass.
            cudagraph_runtime_mode: used to control the behavior.
                - if not set will determine the cudagraph mode based on using
                    the self.cudagraph_dispatcher.
                - CUDAGraphMode.NONE: No cudagraph, for warm up and profile run
                - CUDAGraphMode.PIECEWISE: Piecewise cudagraph.
                - CUDAGraphMode.FULL: Full cudagraph, attention metadata is
                    needed.
            force_attention: If True, always create attention metadata. Used to
                warm up attention backend when mode is NONE.
            uniform_decode: If True, the batch is a uniform decode batch.
            skip_eplb: If True, skip EPLB state update.
            is_profile: If True, this is a profile run.
            create_mixed_batch: If True, create a mixed batch with both decode
                (1 token) and prefill (multiple tokens) requests.
            remove_lora: If False, dummy LoRAs are not destroyed after the run
            num_active_loras: Number of distinct active LoRAs to capture for.
                LoRA is activated when num_active_loras > 0.
            profile_seq_lens: If provided, use this value for seq_lens instead
                of max_query_len. Used to profile attention workspace that
                scales with context length.
        """
        mm_config = self.vllm_config.model_config.multimodal_config
        if mm_config and mm_config.mm_encoder_only:
            # The current dummy run only covers LM execution, so we can skip it.
            # mm encoder dummy run may need to add in the future.
            return torch.tensor([]), torch.tensor([])

        assert (
            cudagraph_runtime_mode is None
            or cudagraph_runtime_mode.is_valid_runtime_mode()
        )

        # If cudagraph_mode.decode_mode() == FULL and
        # cudagraph_mode.separate_routine(). This means that we are using
        # different graphs and/or modes for mixed prefill-decode batches vs.
        # uniform decode batches. A uniform decode batch means that all
        # requests have identical query length, except a potential virtual
        # request (shorter) in the batch account for padding.
        # Uniform decode batch could either be common pure decode, where
        # max_query_len == 1, or speculative decode, where
        # max_query_len == 1 + num_spec_decode_tokens.

        # When setting max_query_len = 1, we switch to and capture the optimized
        # routine of FA2 for pure decode, i.e., Flashdecode + an optimization
        # for GQA/MQA.
        max_query_len = self.uniform_decode_query_len if uniform_decode else num_tokens

        # Set num_scheduled_tokens based on num_tokens and max_num_seqs
        # for dummy run with LoRA so that the num_reqs collectively
        # has num_tokens in total.
        assert num_tokens <= self.max_num_tokens
        max_num_reqs = self.scheduler_config.max_num_seqs
        if create_mixed_batch:
            assert not uniform_decode
            # Create mixed batch:
            # first half decode tokens, second half one prefill
            num_decode_tokens = min(max_num_reqs - 1, num_tokens // 2)
            num_prefill_tokens = num_tokens - num_decode_tokens
            num_reqs = num_decode_tokens + 1

            # Create decode requests (1 token each) followed by prefill request
            num_scheduled_tokens_list = [1] * num_decode_tokens + [num_prefill_tokens]
            # Note: Overriding max_query_len to be the prefill tokens
            max_query_len = num_prefill_tokens
        elif uniform_decode:
            assert not create_mixed_batch
            num_reqs = min(max_num_reqs, cdiv(num_tokens, max_query_len))
            num_scheduled_tokens_list = [max_query_len] * num_reqs
            if num_tokens % max_query_len != 0:
                num_scheduled_tokens_list[-1] = num_tokens % max_query_len
        else:
            num_reqs = min(num_tokens, max_num_reqs)
            min_tokens_per_req = num_tokens // num_reqs
            num_scheduled_tokens_list = [min_tokens_per_req] * num_reqs
            num_scheduled_tokens_list[-1] += num_tokens % num_reqs

        assert sum(num_scheduled_tokens_list) == num_tokens
        assert len(num_scheduled_tokens_list) == num_reqs
        num_scheduled_tokens = np.array(num_scheduled_tokens_list, dtype=np.int32)
        num_tokens_unpadded = int(num_scheduled_tokens.sum())

        num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)

        _cudagraph_mode, batch_desc, should_ubatch, num_tokens_across_dp, _ = (
            self._determine_batch_execution_and_padding(
                num_tokens=num_tokens_unpadded,
                num_reqs=num_reqs,
                num_scheduled_tokens_np=num_scheduled_tokens,
                max_num_scheduled_tokens=max_query_len,
                use_cascade_attn=False,
                allow_microbatching=allow_microbatching,
                force_eager=is_profile
                or (cudagraph_runtime_mode == CUDAGraphMode.NONE),
                # `force_uniform_decode` is used for cudagraph capture; because for
                # capturing mixed prefill-decode batches, we sometimes use
                # num_tokens == num_reqs which looks like a uniform decode batch to the
                # dispatcher; but we actually want to capture a piecewise cudagraph
                force_uniform_decode=uniform_decode,
                # `force_has_lora` is used for cudagraph capture; because LoRA is
                # activated later in the context manager, but we need to know the
                # LoRA state when determining the batch descriptor for capture
                force_has_lora=num_active_loras > 0,
                # `force_num_active_loras` is used for cudagraph capture; because we
                # need to capture graphs for specific num_active_loras counts
                force_num_active_loras=num_active_loras,
            )
        )

        if cudagraph_runtime_mode is None:
            cudagraph_runtime_mode = _cudagraph_mode
        else:
            assert cudagraph_runtime_mode == _cudagraph_mode, (
                f"Cudagraph runtime mode mismatch in dummy_run. "
                f"Expected {_cudagraph_mode}, but got {cudagraph_runtime_mode}."
            )

        num_tokens_padded = batch_desc.num_tokens
        num_reqs_padded = (
            batch_desc.num_reqs if batch_desc.num_reqs is not None else num_reqs
        )
        ubatch_slices, ubatch_slices_padded = maybe_create_ubatch_slices(
            should_ubatch,
            num_scheduled_tokens,
            num_tokens_padded,
            num_reqs_padded,
            self.vllm_config.parallel_config.num_ubatches,
        )
        logger.debug(
            "ubatch_slices: %s, ubatch_slices_padded: %s",
            ubatch_slices,
            ubatch_slices_padded,
        )

        attn_metadata: PerLayerAttnMetadata | None = None

        slot_mappings_by_group, slot_mappings = self._get_slot_mappings(
            num_tokens_padded=num_tokens_padded,
            num_reqs_padded=num_reqs_padded,
            num_tokens_unpadded=num_tokens_unpadded,
            ubatch_slices=ubatch_slices_padded,
        )

        # Dummy runs have no real slot assignments — fill with -1 so
        # concat_and_cache kernels skip the KV write.
        if slot_mappings_by_group is not None:
            for sm in slot_mappings_by_group.values():
                sm.fill_(-1)

        spec_decode_capture_shape = (
            self.speculative_config is not None
            and self.num_spec_tokens > 0
            and uniform_decode
            and max_query_len == self.uniform_decode_query_len
            and cudagraph_runtime_mode
            in (
                CUDAGraphMode.NONE,
                CUDAGraphMode.PIECEWISE,
            )
        )

        # _dummy_run shares pinned CPU buffers (seq_lens, query_start_loc,
        # etc.) with execute_model.  It must participate in the same event
        # protocol so that back-to-back dummy/real steps don't overwrite
        # pinned memory while a prior non_blocking H2D DMA is still reading.
        with self.synchronize_input_prep():
            # If force_attention is True, we always capture attention.
            # Otherwise, it only happens for cudagraph_runtime_mode=FULL.
            if (
                force_attention
                or cudagraph_runtime_mode == CUDAGraphMode.FULL
                or spec_decode_capture_shape
            ):
                use_static_metadata = (
                    xpu_static_dummy_metadata
                    and self._xpu_static_dummy_logit_indices_enabled()
                )
                if profile_seq_lens is not None:
                    seq_lens = profile_seq_lens  # type: ignore[assignment]
                elif create_mixed_batch:
                    # In the mixed batch mode (used for FI warmup), we use
                    # shorter sequence lengths to run faster.
                    # TODO(luka) better system for describing dummy batches
                    seq_lens = torch.tensor(  # type: ignore[assignment]
                        [1] * num_decode_tokens + [num_prefill_tokens + 1],
                        dtype=torch.int,
                    )
                else:
                    seq_lens = max_query_len  # type: ignore[assignment]
                self.optimistic_seq_lens_cpu[:num_reqs] = seq_lens
                self.optimistic_seq_lens_cpu[num_reqs:].fill_(0)

                cum_num_tokens = self._get_cumsum_and_arange(
                    num_scheduled_tokens, self.query_pos.np
                )
                self.query_start_loc.np[0] = 0
                self.query_start_loc.np[1 : num_reqs + 1] = cum_num_tokens
                if num_reqs_padded > num_reqs:
                    self.query_start_loc.np[num_reqs + 1 : num_reqs_padded + 1].fill_(
                        cum_num_tokens[-1]
                    )

                if use_static_metadata:
                    metadata_key = self._xpu_dummy_metadata_key_for_shape(
                        num_tokens,
                        uniform_decode,
                        create_mixed_batch,
                        profile_seq_lens,
                    )
                    if not is_graph_capturing:
                        self._xpu_restore_dummy_metadata_from_cache(metadata_key)
                else:
                    self.seq_lens.copy_(self.optimistic_seq_lens_cpu, non_blocking=True)
                    self.query_start_loc.copy_to_gpu()

                    # Sync block table CPU->GPU so cleared rows from
                    # remove_request() are visible to the attention metadata
                    # builder. Without this, stale block IDs from finished
                    # requests can corrupt Mamba state.
                    self.input_batch.block_table.commit_block_table(num_reqs_padded)

                pad_attn = cudagraph_runtime_mode == CUDAGraphMode.FULL
                attn_metadata, _ = self._build_attention_metadata(
                    num_tokens=num_tokens_unpadded,
                    num_tokens_padded=num_tokens_padded if pad_attn else None,
                    num_reqs=num_reqs_padded,
                    max_query_len=max_query_len,
                    ubatch_slices=(ubatch_slices_padded if pad_attn else ubatch_slices),
                    for_cudagraph_capture=(
                        is_graph_capturing or spec_decode_capture_shape
                    ),
                    is_graph_capturing=is_graph_capturing,
                    xpu_cudagraph_runtime_mode=cudagraph_runtime_mode,
                    slot_mappings=slot_mappings_by_group,
                    use_spec_decode=self.speculative_config is not None,
                )

        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens,
            num_sampled_tokens,
            remove_lora,
            num_active_loras,
        ):
            # Make sure padding doesn't exceed max_num_tokens
            assert num_tokens_padded <= self.max_num_tokens
            model_kwargs = self._init_model_kwargs()
            if self.supports_mm_inputs and not self.model_config.is_encoder_decoder:
                input_ids, inputs_embeds = self._prepare_mm_inputs(num_tokens_padded)

                model_kwargs = {
                    **model_kwargs,
                    **self._dummy_mm_kwargs(num_reqs),
                }
            elif self.enable_prompt_embeds:
                input_ids = None
                inputs_embeds = self.inputs_embeds.gpu[:num_tokens_padded]
                model_kwargs = self._init_model_kwargs()
            else:
                input_ids = self.input_ids.gpu[:num_tokens_padded]
                inputs_embeds = None

            if self.uses_mrope:
                positions = self.mrope_positions.gpu[:, :num_tokens_padded]
            elif self.uses_xdrope_dim > 0:
                positions = self.xdrope_positions.gpu[:, :num_tokens_padded]
            else:
                positions = self.positions[:num_tokens_padded]

            if get_pp_group().is_first_rank:
                intermediate_tensors = None
            else:
                if self.intermediate_tensors is None:
                    self.intermediate_tensors = (
                        self.model.make_empty_intermediate_tensors(
                            batch_size=self.max_num_tokens,
                            dtype=self.model_config.dtype,
                            device=self.device,
                        )
                    )

                intermediate_tensors = self.sync_and_slice_intermediate_tensors(
                    num_tokens_padded, None, False
                )

            if ubatch_slices_padded is not None:
                # Adjust values to reflect a single ubatch.
                # TODO(sage,lucas): this is cruft that should be addressed in
                #  the padding refactor.
                num_tokens_padded = ubatch_slices_padded[0].num_tokens
                if num_tokens_across_dp is not None:
                    num_tokens_across_dp[:] = num_tokens_padded

            with (
                self.maybe_randomize_inputs(input_ids, inputs_embeds),
                set_forward_context(
                    attn_metadata,
                    self.vllm_config,
                    num_tokens=num_tokens_padded,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    batch_descriptor=batch_desc,
                    ubatch_slices=ubatch_slices_padded,
                    slot_mapping=slot_mappings,
                    # Keep profiling/capture on the normal compiled path. The
                    # XPU prefill bypass is a live-runtime repair knob; applying
                    # it here can feed synthetic max_tokens + 1 profile shapes
                    # into the piecewise backend before those ranges exist.
                    skip_compiled=False,
                ),
            ):
                outputs = self.model(
                    input_ids=input_ids,
                    positions=positions,
                    intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds,
                    **model_kwargs,
                )

            if self.use_aux_hidden_state_outputs:
                hidden_states, _ = outputs
            else:
                hidden_states = outputs

            if self.speculative_config and (
                self.speculative_config.use_eagle()
                or self.speculative_config.uses_draft_model()
                or self.speculative_config.uses_extract_hidden_states()
            ):
                assert isinstance(
                    self.drafter,
                    EagleProposer
                    | DFlashProposer
                    | DraftModelProposer
                    | ExtractHiddenStatesProposer,
                )
                assert self.speculative_config is not None
                # Eagle currently only supports PIECEWISE cudagraphs.
                # Therefore only use cudagraphs if the main model uses PIECEWISE
                # NOTE(lucas): this is a hack, need to clean up.
                use_cudagraphs = (
                    (
                        is_graph_capturing
                        and cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
                    )
                    or (
                        not is_graph_capturing
                        and cudagraph_runtime_mode != CUDAGraphMode.NONE
                    )
                ) and not self.speculative_config.enforce_eager

                # Note(gnovack) - We need to disable cudagraphs for one of the two
                # lora cases when cudagraph_specialize_lora is enabled. This is a
                # short term mitigation for issue mentioned in
                # https://github.com/vllm-project/vllm/issues/28334
                if (
                    self.compilation_config.cudagraph_specialize_lora
                    and num_active_loras > 0
                ):
                    use_cudagraphs = False

                if (
                    os.environ.get("VLLM_XPU_DRAFT_DISABLE_CUDAGRAPHS", "0")
                    == "1"
                ):
                    use_cudagraphs = False

                self.drafter.dummy_run(
                    num_tokens,
                    use_cudagraphs=use_cudagraphs,
                    is_graph_capturing=is_graph_capturing,
                    slot_mappings=slot_mappings,
                )

        # We register layerwise NVTX hooks here after the first dynamo tracing is
        # done to avoid nvtx operations in hook functions being traced by
        # torch dynamo and causing graph breaks.
        # Note that for DYNAMO_ONCE and VLLM_COMPILE mode,
        # compiled model's dynamo tracing is only done once and the compiled model's
        # __call__ function is replaced by calling the compiled function.
        # So it's safe to register hooks here. Hooks will be registered to
        # both compiled and uncompiled models but they will never
        # be called on the compiled model execution path.
        self._register_layerwise_nvtx_hooks()

        # This is necessary to avoid blocking DP.
        # For dummy runs, we typically skip EPLB since we don't have any real
        # requests to process.
        # However, in DP settings, there may be cases when some DP ranks do
        # not have any requests to process, so they're executing dummy batches.
        # In such cases, we still have to trigger EPLB to make sure
        # ranks execute the rearrangement in synchronization.
        if not skip_eplb:
            self.eplb_step(is_dummy=True, is_profile=is_profile)

        logit_indices = np.cumsum(num_scheduled_tokens) - 1
        if self._xpu_static_dummy_logit_indices_enabled():
            if np.all(num_scheduled_tokens == 1):
                return hidden_states, hidden_states[:num_reqs]
            logit_indices_key = tuple(int(index) for index in logit_indices)
            cached_device = self._xpu_dummy_logit_indices_cache.get(logit_indices_key)
            if cached_device is not None:
                logit_indices_device = cached_device[:num_reqs]
                return hidden_states, hidden_states[logit_indices_device]
            if is_graph_capturing:
                raise RuntimeError(
                    "VLLM_XPU_DUMMY_LOGIT_INDICES_STATIC requires preseeded "
                    "dummy logit indices before XPU graph capture."
                )
            logit_indices_device = self._xpu_get_dummy_logit_indices_device(
                logit_indices_key
            )[:num_reqs]
        else:
            logit_indices_device = torch.from_numpy(logit_indices).to(
                self.device, non_blocking=True
            )
        return hidden_states, hidden_states[logit_indices_device]

    def _dummy_greedy_sampling_metadata(self, num_reqs: int) -> SamplingMetadata:
        zeros = torch.zeros((num_reqs,), device=self.device)
        return SamplingMetadata(
            temperature=zeros,
            all_greedy=True,
            all_random=False,
            top_p=None,
            top_k=None,
            generators={},
            max_num_logprobs=None,
            logprob_token_ids=None,
            no_penalties=True,
            prompt_token_ids=None,
            frequency_penalties=zeros,
            presence_penalties=zeros,
            repetition_penalties=torch.ones((num_reqs,), device=self.device),
            output_token_ids=[[] for _ in range(num_reqs)],
            spec_token_ids=[[] for _ in range(num_reqs)],
            allowed_token_ids_mask=None,
            bad_words_token_ids={},
            logitsprocs=LogitsProcessors(),
        )

    def _dummy_spec_decode_metadata(
        self,
        num_reqs: int,
        num_spec_tokens: int | None = None,
    ) -> SpecDecodeMetadata:
        num_spec_tokens = int(num_spec_tokens or self.num_spec_tokens or 1)
        num_draft = num_reqs * num_spec_tokens
        num_sampled_tokens = num_spec_tokens + 1
        num_sampled = num_reqs * num_sampled_tokens

        group_starts = torch.arange(
            0,
            num_sampled,
            num_sampled_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        offsets = torch.arange(num_spec_tokens, dtype=torch.int32, device=self.device)
        target_logits_indices = (
            group_starts.unsqueeze(1) + offsets.unsqueeze(0)
        ).reshape(-1)
        bonus_logits_indices = group_starts + num_spec_tokens

        return SpecDecodeMetadata(
            draft_token_ids=torch.zeros(
                (num_draft,), dtype=torch.int32, device=self.device
            ),
            num_draft_tokens=[num_spec_tokens] * num_reqs,
            cu_num_draft_tokens=torch.arange(
                num_spec_tokens,
                num_draft + 1,
                num_spec_tokens,
                dtype=torch.int32,
                device=self.device,
            ),
            cu_num_sampled_tokens=torch.arange(
                num_sampled_tokens,
                num_sampled + 1,
                num_sampled_tokens,
                dtype=torch.int32,
                device=self.device,
            ),
            target_logits_indices=target_logits_indices.contiguous(),
            bonus_logits_indices=bonus_logits_indices.contiguous(),
            logits_indices=torch.arange(
                num_sampled, dtype=torch.int32, device=self.device
            ),
        )

    @torch.inference_mode()
    def _dummy_sampler_run(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # The dummy hidden states may contain special values,
        # like `inf` or `nan`.
        # To avoid breaking the sampler, we use a random tensor here instead.

        mm_config = self.vllm_config.model_config.multimodal_config
        if mm_config and mm_config.mm_encoder_only:
            # MM Encoder only model no need to run sampler.
            return torch.tensor([])

        hidden_states = torch.rand_like(hidden_states)

        logits = self.model.compute_logits(hidden_states)
        num_reqs = logits.size(0)

        dummy_tensors = lambda v: torch.full((num_reqs,), v, device=self.device)

        dummy_metadata = SamplingMetadata(
            temperature=dummy_tensors(0.5),
            all_greedy=False,
            all_random=False,
            top_p=dummy_tensors(0.9),
            top_k=dummy_tensors(logits.size(1) - 1),
            generators={},
            max_num_logprobs=None,
            logprob_token_ids=None,
            no_penalties=True,
            prompt_token_ids=None,
            frequency_penalties=dummy_tensors(0.1),
            presence_penalties=dummy_tensors(0.1),
            repetition_penalties=dummy_tensors(0.1),
            output_token_ids=[[] for _ in range(num_reqs)],
            spec_token_ids=[[] for _ in range(num_reqs)],
            allowed_token_ids_mask=None,
            bad_words_token_ids={},
            logitsprocs=LogitsProcessors(),
        )
        try:
            sampler_output = self.sampler(
                logits=logits, sampling_metadata=dummy_metadata
            )
            # Also warm forward_native (taken when generators dict is non-empty),
            # but skip the extra call in 'processed_logits' / 'processed_logprobs'
            # modes — there TopKTopPSampler binds forward = forward_native at
            # init time, so the warmup call is redundant and only inflates peak
            # memory during profile_run.
            # No .clone() of logits: warmup output is discarded, so any in-place
            # mutation by forward_native does not affect correctness.
            if self.sampler.logprobs_mode not in (
                "processed_logits",
                "processed_logprobs",
            ):
                self.sampler(
                    logits=logits,
                    sampling_metadata=replace(
                        dummy_metadata,
                        generators={
                            0: torch.Generator(device=self.device).manual_seed(0)
                        },
                    ),
                )
        except RuntimeError as e:
            if "out of memory" in str(e):
                raise RuntimeError(
                    "CUDA out of memory occurred when warming up sampler with "
                    f"{num_reqs} dummy requests. Please try lowering "
                    "`max_num_seqs` or `gpu_memory_utilization` when "
                    "initializing the engine."
                ) from e
            else:
                raise e
        if self.speculative_config:
            # Touch only sampler-side speculative kernels with one realistic
            # packed verifier row. The target/draft forward path is captured by
            # the normal PIECEWISE cudagraph sweep.
            spec_num_reqs = 1
            dummy_spec_decode_metadata = self._dummy_spec_decode_metadata(spec_num_reqs)
            num_logits = int(dummy_spec_decode_metadata.logits_indices.numel())
            # draft_probs = torch.randn(
            #     num_tokens, logits.shape[-1], device=self.device,
            #     dtype=logits.dtype)
            draft_probs = None
            spec_logits = torch.randn(
                num_logits,
                logits.shape[-1],
                device=self.device,
                dtype=logits.dtype,
            )
            self.rejection_sampler(
                dummy_spec_decode_metadata,
                draft_probs,
                spec_logits,
                self._dummy_greedy_sampling_metadata(spec_num_reqs),
            )
        return sampler_output

    def _dummy_pooler_run_task(
        self,
        hidden_states: torch.Tensor,
        task: PoolingTask,
    ) -> PoolerOutput:
        num_tokens = hidden_states.shape[0]
        max_num_reqs = self.scheduler_config.max_num_seqs
        num_reqs = min(num_tokens, max_num_reqs)
        min_tokens_per_req = num_tokens // num_reqs
        num_scheduled_tokens_np = np.full(num_reqs, min_tokens_per_req)
        num_scheduled_tokens_np[-1] += num_tokens % num_reqs
        assert np.sum(num_scheduled_tokens_np) == num_tokens
        assert len(num_scheduled_tokens_np) == num_reqs

        req_num_tokens = num_tokens // num_reqs

        dummy_prompt_lens = torch.from_numpy(num_scheduled_tokens_np)
        dummy_token_ids = torch.zeros(
            (num_reqs, req_num_tokens), dtype=torch.int32, device=self.device
        )

        model = cast(VllmModelForPooling, self.get_model())
        dummy_pooling_params = PoolingParams(task=task)
        dummy_pooling_params.verify(self.model_config)
        to_update = model.pooler.get_pooling_updates(task)
        to_update.apply(dummy_pooling_params)

        dummy_metadata = PoolingMetadata(
            prompt_lens=dummy_prompt_lens,
            prompt_token_ids=dummy_token_ids,
            prompt_token_ids_cpu=dummy_token_ids.cpu(),
            pooling_params=[dummy_pooling_params] * num_reqs,
            pooling_states=[PoolingStates() for i in range(num_reqs)],
        )

        dummy_metadata.build_pooling_cursor(
            num_scheduled_tokens_np,
            seq_lens_cpu=dummy_prompt_lens,
            device=hidden_states.device,
        )

        try:
            return model.pooler(
                hidden_states=hidden_states, pooling_metadata=dummy_metadata
            )
        except RuntimeError as e:
            if "out of memory" in str(e):
                raise RuntimeError(
                    "CUDA out of memory occurred when warming up pooler "
                    f"({task=}) with {num_reqs} dummy requests. Please try "
                    "lowering `max_num_seqs` or `gpu_memory_utilization` when "
                    "initializing the engine."
                ) from e
            else:
                raise e

    @torch.inference_mode()
    def _dummy_pooler_run(
        self,
        hidden_states: torch.Tensor,
    ) -> PoolerOutput:
        mm_config = self.vllm_config.model_config.multimodal_config
        if mm_config and mm_config.mm_encoder_only:
            # MM Encoder only model not need to run pooler.
            return torch.tensor([])

        # Find the task that has the largest output for subsequent steps
        supported_pooling_tasks = self.get_supported_pooling_tasks()

        if not supported_pooling_tasks:
            raise RuntimeError(
                f"Model {self.model_config.model} does not support "
                "any pooling tasks. See "
                "https://docs.vllm.ai/en/latest/models/pooling_models.html "
                "to learn more."
            )

        output_size = dict[PoolingTask, float]()
        for task in supported_pooling_tasks:
            # Run a full batch with each task to ensure none of them OOMs
            output = self._dummy_pooler_run_task(hidden_states, task)
            output_size[task] = sum(o.nbytes for o in output if o is not None)
            del output  # Allow GC

        max_task = max(output_size.items(), key=lambda x: x[1])[0]
        return self._dummy_pooler_run_task(hidden_states, max_task)

    def profile_run(self) -> None:
        # Profile with multimodal encoder & encoder cache.
        if self.supports_mm_inputs:
            mm_config = self.model_config.multimodal_config
            if mm_config is not None and mm_config.skip_mm_profiling:
                logger.info(
                    "Skipping memory profiling for multimodal encoder and "
                    "encoder cache."
                )
            else:
                mm_budget = self.mm_budget
                assert mm_budget is not None

                if (encoder_budget := mm_budget.get_encoder_budget()) > 0:
                    if not mm_budget.mm_max_toks_per_item:
                        # All modality limits are 0 — embedding-only mode.
                        # Budget is non-zero for embedding storage, but
                        # there's no encoder to profile.
                        logger.info(
                            "Skipping encoder profiling for embedding-only "
                            "mode (all modality limits=0 with "
                            "enable_mm_embeds=True).",
                        )
                    else:
                        # NOTE: Currently model is profiled with a single
                        # non-text modality with the max possible input
                        # tokens even when it supports multiple.
                        dummy_modality = mm_budget.get_modality_with_max_tokens()
                        max_mm_items_per_batch = mm_budget.mm_max_items_per_batch[
                            dummy_modality
                        ]

                        logger.info_once(
                            "Encoder cache will be initialized with a "
                            "budget of %s tokens, and profiled with "
                            "%s %s items of the maximum feature size.",
                            encoder_budget,
                            max_mm_items_per_batch,
                            dummy_modality,
                        )

                        # Create dummy batch of multimodal inputs.
                        batched_dummy_mm_inputs = self._get_mm_dummy_batch(
                            dummy_modality,
                            max_mm_items_per_batch,
                        )

                        # Run multimodal encoder.
                        dummy_encoder_outputs = self.model.embed_multimodal(
                            **batched_dummy_mm_inputs
                        )

                        sanity_check_mm_encoder_outputs(
                            dummy_encoder_outputs,
                            expected_num_items=max_mm_items_per_batch,
                        )
                        for i, output in enumerate(dummy_encoder_outputs):
                            self.encoder_cache[f"tmp_{i}"] = output

        # Add `is_profile` here to pre-allocate communication buffers
        hidden_states, last_hidden_states = self._dummy_run(
            self.max_num_tokens, is_profile=True
        )
        if get_pp_group().is_last_rank:
            if self.is_pooling_model:
                output = self._dummy_pooler_run(hidden_states)
            else:
                output = self._dummy_sampler_run(last_hidden_states)
        else:
            output = None
        self._clear_gdn_replayssm_spec_dummy_state("profile run")
        self._sync_device()
        del hidden_states, output
        self.encoder_cache.clear()
        gc.collect()

    def _init_minimal_kv_cache_for_profiling(self) -> None:
        from vllm.v1.core.kv_cache_utils import (
            get_kv_cache_config_from_groups,
            get_kv_cache_groups,
        )

        kv_cache_spec = self.get_kv_cache_spec()
        kv_cache_groups = get_kv_cache_groups(self.vllm_config, kv_cache_spec)
        min_blocks = self.compilation_config.max_cudagraph_capture_size or 1

        # Temporarily change num_gpu_blocks_override to allocate a minimal KV cache
        saved_override = self.cache_config.num_gpu_blocks_override
        self.cache_config.num_gpu_blocks_override = min_blocks
        minimal_config = get_kv_cache_config_from_groups(
            self.vllm_config, kv_cache_groups, available_memory=0
        )
        self.cache_config.num_gpu_blocks_override = saved_override

        self.initialize_kv_cache(minimal_config, is_profiling=True)
        self.cache_config.num_gpu_blocks = minimal_config.num_blocks

        logger.debug("Initialized minimal KV cache for CUDA graph profiling")

    @staticmethod
    @contextmanager
    def _freeze_gc():
        gc.collect()
        should_freeze = not envs.VLLM_ENABLE_CUDAGRAPH_GC
        if should_freeze:
            gc.freeze()
        try:
            yield
        finally:
            if should_freeze:
                gc.unfreeze()
                gc.collect()

    def shutdown(self) -> None:
        """Release GPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT
        from vllm.v1.worker.workspace import reset_workspace_manager

        # Calls torch.accelerator.synchronize()
        self._cleanup_profiling_kv_cache()
        self.compilation_config.static_forward_context.clear()
        self.model = None  # type: ignore[assignment]
        _ROPE_DICT.clear()

        reset_workspace_manager()

    def _cleanup_profiling_kv_cache(self) -> None:
        torch.accelerator.synchronize()
        if hasattr(self, "kv_caches") and self.kv_caches:
            for i in range(len(self.kv_caches)):
                self.kv_caches[i] = None  # type: ignore
            self.kv_caches.clear()
        if hasattr(self, "cross_layers_kv_cache"):
            self.cross_layers_kv_cache = None
            self.cross_layers_attn_backend = None
        if hasattr(self, "attn_groups"):
            self.attn_groups.clear()
        if hasattr(self, "kv_cache_config"):
            delattr(self, "kv_cache_config")
        self.cache_config.num_gpu_blocks = None

        for layer in self.compilation_config.static_forward_context.values():
            if hasattr(layer, "kv_cache"):
                kv_cache = layer.kv_cache
                layer.kv_cache = (
                    torch.tensor([]) if isinstance(kv_cache, torch.Tensor) else []
                )
            # Clean up quantized KV cache scale views
            # (int8_per_token_head, fp8_per_token_head)
            if hasattr(layer, "impl"):
                if hasattr(layer.impl, "_k_scale_cache"):
                    layer.impl._k_scale_cache = None
                if hasattr(layer.impl, "_v_scale_cache"):
                    layer.impl._v_scale_cache = None

        gc.collect()
        torch.accelerator.empty_cache()

        logger.debug("Cleaned up profiling KV cache and CUDA graphs")

    def _xpu_filter_cudagraph_capture_descs(
        self,
        capture_descs: list[tuple[CUDAGraphMode, list[BatchDescriptor]]],
    ) -> list[tuple[CUDAGraphMode, list[BatchDescriptor]]]:
        if self.device.type != "xpu":
            return capture_descs

        skip_prefill = (
            os.environ.get("VLLM_XPU_DISABLE_PREFILL_CUDAGRAPH_REPLAY", "0") == "1"
        )
        skip_spec_decode = (
            os.environ.get("VLLM_XPU_DISABLE_SPEC_DECODE_CUDAGRAPH_REPLAY", "0") == "1"
            and self.num_spec_tokens > 0
        )
        skip_decode = (
            os.environ.get("VLLM_XPU_DISABLE_DECODE_CUDAGRAPH_REPLAY", "0") == "1"
        )
        if not (skip_prefill or skip_spec_decode or skip_decode):
            return capture_descs

        filtered: list[tuple[CUDAGraphMode, list[BatchDescriptor]]] = []
        skipped_prefill = 0
        skipped_spec_decode = 0
        skipped_decode = 0
        for mode, descs in capture_descs:
            kept_descs: list[BatchDescriptor] = []
            for desc in descs:
                if (
                    mode == CUDAGraphMode.PIECEWISE
                    and skip_prefill
                    and not desc.uniform
                ):
                    skipped_prefill += 1
                    continue
                if mode == CUDAGraphMode.PIECEWISE and desc.uniform:
                    if skip_decode:
                        skipped_decode += 1
                        continue
                    if skip_spec_decode:
                        skipped_spec_decode += 1
                        continue
                kept_descs.append(desc)
            if kept_descs:
                filtered.append((mode, kept_descs))

        if skipped_prefill:
            logger.info_once(
                "Skipping %d non-uniform PIECEWISE CUDA graph captures "
                "because VLLM_XPU_DISABLE_PREFILL_CUDAGRAPH_REPLAY=1.",
                skipped_prefill,
            )
        if skipped_spec_decode:
            logger.info_once(
                "Skipping %d uniform PIECEWISE speculative decode CUDA graph "
                "captures because "
                "VLLM_XPU_DISABLE_SPEC_DECODE_CUDAGRAPH_REPLAY=1.",
                skipped_spec_decode,
            )
        if skipped_decode:
            logger.info_once(
                "Skipping %d uniform PIECEWISE decode CUDA graph captures "
                "because VLLM_XPU_DISABLE_DECODE_CUDAGRAPH_REPLAY=1.",
                skipped_decode,
            )
        return filtered

    @torch.inference_mode()
    def profile_cudagraph_memory(self) -> int:
        with set_current_vllm_config(self.vllm_config):
            self._init_minimal_kv_cache_for_profiling()

        saved_num_cudagraph_captured = compilation_counter.num_cudagraph_captured

        capture_descs = self._xpu_filter_cudagraph_capture_descs(
            self.cudagraph_dispatcher.get_capture_descs()
        )

        total_graphs = sum(len(descs) for _, descs in capture_descs)
        if total_graphs == 0:
            logger.debug("No CUDA graphs will be captured, skipping profiling")
            self._cleanup_profiling_kv_cache()
            return 0

        logger.info(
            "Profiling CUDA graph memory: %s",
            ", ".join(
                f"{mode.name}={len(descs)} (largest={descs[0].num_tokens})"
                for mode, descs in capture_descs
                if descs
            ),
        )

        # Use a temporary pool for profiling to avoid fragmentation in the main pool.
        profiling_pool = current_platform.graph_pool_handle()
        original_pools: dict[int, Any] = {}
        for instance in list(CUDAGraphWrapper._all_instances):
            original_pools[id(instance)] = instance.graph_pool
            instance.graph_pool = profiling_pool

        profile_seq_lens_by_desc: dict[BatchDescriptor, int] = {}
        for mode, descs in capture_descs:
            if mode == CUDAGraphMode.FULL and descs:
                desc = descs[0]
                profile_seq_lens_by_desc[desc] = min(
                    self.max_model_len,
                    self.max_num_tokens // desc.num_tokens,
                )
        self._xpu_prepare_dummy_static_tensors_for_cudagraphs(
            capture_descs, profile_seq_lens_by_desc
        )

        set_cudagraph_capturing_enabled(True)
        self._xpu_dummy_static_graph_context = (
            self._xpu_static_dummy_logit_indices_enabled()
        )
        try:
            with self._freeze_gc(), graph_capture(device=self.device):
                shared_memory_estimate = {}
                per_graph_estimate = {}
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()

                for mode, descs in capture_descs:
                    profile_descs = descs[:2]
                    mem_samples: list[int] = []

                    for i, desc in enumerate(profile_descs):
                        mem_before = torch.cuda.mem_get_info()[0]
                        self._warmup_and_capture(
                            desc,
                            cudagraph_runtime_mode=mode,
                            profile_seq_lens=(
                                profile_seq_lens_by_desc[desc]
                                if mode == CUDAGraphMode.FULL and i == 0
                                else None
                            ),
                        )
                        torch.accelerator.synchronize()
                        free_after = torch.cuda.mem_get_info()[0]
                        mem_samples.append(mem_before - free_after)

                    first_capture = mem_samples[0]
                    # Use at least 1 MiB per graph for driver overhead
                    per_graph = max(
                        mem_samples[1] if len(mem_samples) > 1 else 0, 1 << 20
                    )

                    shared_memory_estimate[mode] = first_capture
                    per_graph_estimate[mode] = per_graph * (len(descs) - 1)

                    logger.debug(
                        "Estimated %s CUDA graph memory: "
                        "%.2f MiB first-capture + (%d-1) × %.2f MiB per-graph",
                        mode.name,
                        first_capture / (1 << 20),
                        len(descs),
                        per_graph / (1 << 20),
                    )
        finally:
            self._xpu_dummy_static_graph_context = False

        set_cudagraph_capturing_enabled(False)
        CUDAGraphWrapper.clear_all_graphs()
        for instance in list(CUDAGraphWrapper._all_instances):
            if id(instance) in original_pools:
                instance.graph_pool = original_pools[id(instance)]
        for key_set in self.cudagraph_dispatcher.cudagraph_keys.values():
            key_set.clear()
        self.cudagraph_dispatcher.keys_initialized = False
        self.maybe_remove_all_loras(self.lora_config)
        self._cleanup_profiling_kv_cache()
        compilation_counter.num_cudagraph_captured = saved_num_cudagraph_captured

        # FULL and PIECEWISE graphs share the global pool at runtime and are
        # never replayed concurrently, so the pool overlays their memory.
        # Take the max to avoid double-counting the overlap.
        total_estimate = max(shared_memory_estimate.values()) + sum(
            per_graph_estimate.values()
        )
        logger.info(
            "Estimated CUDA graph memory: %.2f GiB total",
            total_estimate / (1 << 30),
        )

        return int(total_estimate)

    @instrument(span_name="Capture model")
    def capture_model(self) -> int:
        if self.compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
            logger.warning(
                "Skipping CUDA graph capture. To turn on CUDA graph capture, "
                "ensure `cudagraph_mode` was not manually set to `NONE`"
            )
            return 0

        # Initialize encoder CUDA graph manager if enabled.
        # Use get_model() to unwrap CUDAGraphWrapper/UBatchWrapper,
        # because @runtime_checkable Protocol isinstance() checks do not
        # work through __getattr__ forwarding.
        if (
            self.compilation_config.cudagraph_mm_encoder
            and self.supports_mm_inputs
            and self.encoder_cudagraph_manager is None
        ):
            from vllm.model_executor.models.interfaces import (
                SupportsEncoderCudaGraph,
                supports_encoder_cudagraph,
            )
            from vllm.v1.worker.encoder_cudagraph import (
                EncoderCudaGraphManager,
            )

            raw_model = self.get_model()
            if supports_encoder_cudagraph(raw_model):
                self.encoder_cudagraph_manager = EncoderCudaGraphManager(
                    vllm_config=self.vllm_config,
                    device=self.device,
                    dtype=self.dtype,
                    model=cast(SupportsEncoderCudaGraph, raw_model),
                )
                logger.info("Initialized EncoderCudaGraphManager for vision encoder")

        compilation_counter.num_gpu_runner_capture_triggers += 1

        start_time = time.perf_counter()

        if os.environ.get("VLLM_MINIMAX_QK_NORM_PRECAPTURE_SANITIZE", "0") == "1":
            raw_model = self.get_model()
            sanitize_qk_norms = getattr(
                raw_model, "sanitize_qk_norm_weights_for_capture", None
            )
            if callable(sanitize_qk_norms):
                stats = sanitize_qk_norms()
                torch.accelerator.synchronize()
                logger.info("MiniMax q/k RMSNorm pre-capture sanitize: %s", stats)

        # Trigger CUDA graph capture for specific shapes.
        # Capture the large shapes first so that the smaller shapes
        # can reuse the memory pool allocated for the large shapes.
        capture_descs = self._xpu_filter_cudagraph_capture_descs(
            self.cudagraph_dispatcher.get_capture_descs()
        )
        self._xpu_prepare_dummy_static_tensors_for_cudagraphs(capture_descs)

        set_cudagraph_capturing_enabled(True)
        self._xpu_dummy_static_graph_context = (
            self._xpu_static_dummy_logit_indices_enabled()
        )
        try:
            with self._freeze_gc(), graph_capture(device=self.device):
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()
                start_free_gpu_memory = torch.cuda.mem_get_info()[0]

                for (
                    runtime_mode,
                    batch_descs,
                ) in capture_descs:
                    self._capture_cudagraphs(
                        batch_descriptors=batch_descs,
                        cudagraph_runtime_mode=runtime_mode,
                    )
                    torch.accelerator.synchronize()

                # Capture encoder CUDA graphs if enabled
                if self.encoder_cudagraph_manager is not None:
                    self.encoder_cudagraph_manager.capture()

                torch.accelerator.synchronize()
                end_free_gpu_memory = torch.cuda.mem_get_info()[0]
        finally:
            self._xpu_dummy_static_graph_context = False

        # Disable cudagraph capturing globally, so any unexpected cudagraph
        # capturing will be detected and raise an error after here.
        # Note: We don't put it into graph_capture context manager because
        # we may do lazy capturing in future that still allows capturing
        # after here.
        set_cudagraph_capturing_enabled(False)

        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        self._clear_gdn_replayssm_spec_dummy_state("graph capture")
        torch.accelerator.synchronize()

        # Lock workspace to prevent resizing during execution.
        # Max workspace sizes should have been captured during warmup/profiling.
        lock_workspace()

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        # This usually takes 5~20 seconds.
        logger.info_once(
            "Graph capturing finished in %.0f secs, took %.2f GiB",
            elapsed_time,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size

    def _warmup_and_capture(
        self,
        desc: BatchDescriptor,
        cudagraph_runtime_mode: CUDAGraphMode,
        profile_seq_lens: int | None = None,
        allow_microbatching: bool = False,
        num_warmups: int | None = None,
    ):
        if num_warmups is None:
            num_warmups = self.compilation_config.cudagraph_num_of_warmups
        force_attention = cudagraph_runtime_mode == CUDAGraphMode.FULL
        xpu_static_dummy_metadata = self._xpu_dummy_static_graph_context
        for _ in range(num_warmups):
            self._dummy_run(
                desc.num_tokens,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                force_attention=force_attention,
                uniform_decode=desc.uniform,
                allow_microbatching=allow_microbatching,
                skip_eplb=True,
                remove_lora=False,
                num_active_loras=desc.num_active_loras,
                profile_seq_lens=profile_seq_lens,
                xpu_static_dummy_metadata=xpu_static_dummy_metadata,
            )
        if os.environ.get("VLLM_XPU_SYNC_AFTER_CUDAGRAPH_WARMUP", "0") == "1":
            # XPU partition boundaries may enqueue raw SYCL work which is not
            # represented by the following command graph. Finish that
            # startup-only warmup work before beginning capture.
            torch.accelerator.synchronize()
            logger.info_once(
                "VLLM_XPU_SYNC_AFTER_CUDAGRAPH_WARMUP reached before graph "
                "capture"
            )
        self._dummy_run(
            desc.num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            uniform_decode=desc.uniform,
            allow_microbatching=allow_microbatching,
            skip_eplb=True,
            remove_lora=False,
            num_active_loras=desc.num_active_loras,
            is_graph_capturing=True,
            profile_seq_lens=profile_seq_lens,
            xpu_static_dummy_metadata=xpu_static_dummy_metadata,
        )

    def _capture_cudagraphs(
        self,
        batch_descriptors: list[BatchDescriptor],
        cudagraph_runtime_mode: CUDAGraphMode,
    ):
        assert (
            cudagraph_runtime_mode != CUDAGraphMode.NONE
            and cudagraph_runtime_mode.is_valid_runtime_mode()
        ), f"Invalid cudagraph runtime mode: {cudagraph_runtime_mode}"

        if not batch_descriptors:
            return

        self._xpu_prepare_dummy_logit_indices_for_cudagraphs(batch_descriptors)

        uniform_decode = batch_descriptors[0].uniform

        # Only rank 0 should print progress bar during capture
        if is_global_first_rank():
            batch_descriptors = tqdm(
                batch_descriptors,
                disable=not self.load_config.use_tqdm_on_load,
                desc="Capturing CUDA graphs ({}, {})".format(
                    "decode" if uniform_decode else "mixed prefill-decode",
                    cudagraph_runtime_mode.name,
                ),
            )

        # We skip EPLB here since we don't want to record dummy metrics
        for batch_desc in batch_descriptors:
            # We currently only capture ubatched graphs when its a FULL
            # cudagraph, a uniform decode batch, and the number of tokens
            # is above the threshold. Otherwise we just capture a non-ubatched
            # version of the graph
            allow_microbatching = (
                self.parallel_config.use_ubatching
                and cudagraph_runtime_mode == CUDAGraphMode.FULL
                and uniform_decode
                and check_ubatch_thresholds(
                    config=self.vllm_config.parallel_config,
                    num_tokens=batch_desc.num_tokens,
                    uniform_decode=uniform_decode,
                )
            )
            profile_seq_lens = None
            if (
                cudagraph_runtime_mode == CUDAGraphMode.FULL
                and os.environ.get("VLLM_XPU_DDTREE_FULL_GRAPH", "0") == "1"
                and (
                    os.environ.get("VLLM_XPU_DDTREE_NATIVE_TREE_ATTN", "0") == "1"
                    or os.environ.get("VLLM_XPU_TREE_ATTN_BOOL_SDPA", "0") == "1"
                )
            ):
                profile_seq_lens = int(
                    os.environ.get(
                        "VLLM_XPU_DDTREE_GRAPH_SEQ_CAPACITY",
                        str(
                            self.kv_cache_config.kv_cache_groups[
                                0
                            ].kv_cache_spec.block_size
                        ),
                    )
                )
            self._warmup_and_capture(
                batch_desc,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                allow_microbatching=allow_microbatching,
                profile_seq_lens=profile_seq_lens,
            )
            torch.accelerator.synchronize()
        self.maybe_remove_all_loras(self.lora_config)

    def initialize_attn_backend(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
    ) -> None:
        """
        Initialize the attention backends and attention metadata builders.
        """
        assert len(self.attn_groups) == 0, "Attention backends are already initialized"

        class AttentionGroupKey(NamedTuple):
            attn_backend: type[AttentionBackend]
            kv_cache_spec: KVCacheSpec

        def get_attn_backends_for_group(
            kv_cache_group_spec: KVCacheGroupSpec,
        ) -> tuple[dict[AttentionGroupKey, list[str]], set[type[AttentionBackend]]]:
            layer_type = cast(type[Any], AttentionLayerBase)
            layers = get_layers_from_vllm_config(
                self.vllm_config, layer_type, kv_cache_group_spec.layer_names
            )
            attn_backends = {}
            attn_backend_layers = defaultdict(list)
            # Dedupe based on full class name; this is a bit safer than
            # using the class itself as the key because when we create dynamic
            # attention backend subclasses (e.g. ChunkedLocalAttention) unless
            # they are cached correctly, there will be different objects per
            # layer.
            for layer_name in kv_cache_group_spec.layer_names:
                attn_backend = layers[layer_name].get_attn_backend()

                if layer_name in self.kv_sharing_fast_prefill_eligible_layers:
                    attn_backend = create_fast_prefill_custom_backend(
                        "FastPrefill",
                        attn_backend,  # type: ignore[arg-type]
                    )

                full_cls_name = attn_backend.full_cls_name()
                layer_kv_cache_spec = kv_cache_group_spec.kv_cache_spec
                if isinstance(layer_kv_cache_spec, UniformTypeKVCacheSpecs):
                    layer_kv_cache_spec = layer_kv_cache_spec.kv_cache_specs[layer_name]
                key = (full_cls_name, layer_kv_cache_spec)
                attn_backends[key] = AttentionGroupKey(
                    attn_backend, layer_kv_cache_spec
                )
                attn_backend_layers[key].append(layer_name)
            return (
                {attn_backends[k]: v for k, v in attn_backend_layers.items()},
                set(group_key.attn_backend for group_key in attn_backends.values()),
            )

        def create_attn_groups(
            attn_backends_map: dict[AttentionGroupKey, list[str]],
            kv_cache_group_id: int,
        ) -> list[AttentionGroup]:
            attn_groups: list[AttentionGroup] = []
            for (attn_backend, kv_cache_spec), layer_names in attn_backends_map.items():
                attn_group = AttentionGroup(
                    attn_backend,
                    layer_names,
                    kv_cache_spec,
                    kv_cache_group_id,
                )

                attn_groups.append(attn_group)
            return attn_groups

        attention_backend_maps = []
        attention_backend_list = []
        for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
            attn_backends = get_attn_backends_for_group(kv_cache_group_spec)
            attention_backend_maps.append(attn_backends[0])
            attention_backend_list.append(attn_backends[1])

        # Resolve cudagraph_mode before actually initialize metadata_builders
        self._check_and_update_cudagraph_mode(
            attention_backend_list,
            kv_cache_config.kv_cache_groups,
            is_profiling=is_profiling,
        )

        # Check if attention backend supports PCP&DCP and related features.
        check_attention_cp_compatibility(self.vllm_config)

        for i, attn_backend_map in enumerate(attention_backend_maps):
            self.attn_groups.append(create_attn_groups(attn_backend_map, i))

    def initialize_metadata_builders(
        self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]
    ) -> None:
        """
        Create the metadata builders for all KV cache groups and attn groups.
        """
        for kv_cache_group_id in range(len(kv_cache_config.kv_cache_groups)):
            for attn_group in self.attn_groups[kv_cache_group_id]:
                attn_group.create_metadata_builders(
                    self.vllm_config,
                    self.device,
                    kernel_block_sizes[kv_cache_group_id]
                    if kv_cache_group_id < len(kernel_block_sizes)
                    else None,
                    num_metadata_builders=1
                    if not self.parallel_config.use_ubatching
                    else self.parallel_config.num_ubatches,
                )
        # Calculate reorder batch threshold (if needed)
        # Note (tdoublep): do this *after* constructing builders,
        # because some of them change the threshold at init time.
        self.calculate_reorder_batch_threshold()

        # Initialize drafter attention backend
        if self.speculative_config and (
            self.speculative_config.use_eagle()
            or self.speculative_config.uses_draft_model()
        ):
            assert isinstance(
                self.drafter, EagleProposer | DFlashProposer | DraftModelProposer
            )
            self.drafter.initialize_attn_backend(kv_cache_config, kernel_block_sizes)

    def _check_and_update_cudagraph_mode(
        self,
        attention_backends: list[set[type[AttentionBackend]]],
        kv_cache_groups: list[KVCacheGroupSpec],
        is_profiling: bool = False,
    ) -> None:
        """
        Resolve the cudagraph_mode when there are multiple attention
        groups with potential conflicting CUDA graph support.
        Then initialize the cudagraph_dispatcher based on the resolved
        cudagraph_mode.
        """
        min_cg_support = AttentionCGSupport.ALWAYS
        min_cg_attn_backend = None
        drafter = getattr(self, "drafter", None)
        draft_attn_layer_names = set(
            getattr(drafter, "_draft_attn_layer_names", ())
        )
        trace_ddtree_graph_support = (
            os.environ.get("VLLM_XPU_DDTREE_GRAPH_CAPABILITY_TRACE", "0") == "1"
        )
        if trace_ddtree_graph_support:
            logger.warning(
                "DDTree graph capability trace: requested_mode=%s "
                "uniform_decode_query_len=%s draft_layers=%s",
                self.compilation_config.cudagraph_mode,
                self.uniform_decode_query_len,
                sorted(draft_attn_layer_names),
            )

        for group_index, (attn_backend_set, kv_cache_group) in enumerate(
            zip(attention_backends, kv_cache_groups)
        ):
            skip_draft_group = os.environ.get(
                "VLLM_XPU_DDTREE_FULL_GRAPH", "0"
            ) == "1" and (
                kv_cache_group.is_eagle_group
                or (
                    bool(kv_cache_group.layer_names)
                    and all(
                        name in draft_attn_layer_names
                        for name in kv_cache_group.layer_names
                    )
                )
            )
            if trace_ddtree_graph_support:
                logger.warning(
                    "DDTree graph capability group=%d eagle=%s skip_draft=%s "
                    "layers=%s backends=%s kv_spec=%s",
                    group_index,
                    kv_cache_group.is_eagle_group,
                    skip_draft_group,
                    kv_cache_group.layer_names,
                    sorted(backend.__name__ for backend in attn_backend_set),
                    type(kv_cache_group.kv_cache_spec).__name__,
                )
            if skip_draft_group:
                # The DFlash model owns a separate PIECEWISE dispatcher. Its
                # FlashAttention backend must not downgrade the target
                # verifier's independently captured full decode graph.
                continue
            for attn_backend in attn_backend_set:
                builder_cls = attn_backend.get_builder_cls()

                cg_support = builder_cls.get_cudagraph_support(
                    self.vllm_config, kv_cache_group.kv_cache_spec
                )
                if trace_ddtree_graph_support:
                    logger.warning(
                        "DDTree graph capability group=%d backend=%s "
                        "builder=%s support=%s",
                        group_index,
                        attn_backend.__name__,
                        builder_cls.__name__,
                        cg_support,
                    )
                if cg_support.value < min_cg_support.value:
                    min_cg_support = cg_support
                    min_cg_attn_backend = attn_backend.__name__
        if trace_ddtree_graph_support:
            logger.warning(
                "DDTree graph capability result: min_backend=%s min_support=%s",
                min_cg_attn_backend,
                min_cg_support,
            )
        cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
            min_cg_support,
            min_cg_attn_backend,
            self.uniform_decode_query_len,
            self.parallel_config.tensor_parallel_size,
            self.kv_cache_config,
            self.max_num_reqs,
            is_profiling=is_profiling,
        )
        # Trigger cudagraph dispatching keys initialization after
        # resolved cudagraph mode.
        self.cudagraph_dispatcher.initialize_cudagraph_keys(
            cudagraph_mode, self.uniform_decode_query_len
        )

        # Initialize drafter's cudagraph dispatcher if using spec decode.
        if self.speculative_config and (
            self.speculative_config.use_eagle()
            or self.speculative_config.uses_draft_model()
            or self.speculative_config.uses_extract_hidden_states()
        ):
            assert isinstance(
                self.drafter,
                EagleProposer
                | DFlashProposer
                | DraftModelProposer
                | ExtractHiddenStatesProposer,
            )
            drafter_cudagraph_mode = cudagraph_mode
            if (
                self.device.type == "xpu"
                and os.environ.get("VLLM_XPU_DISABLE_SPEC_DECODE_CUDAGRAPH_REPLAY", "0")
                == "1"
                and drafter_cudagraph_mode != CUDAGraphMode.NONE
            ):
                logger.info_once(
                    "Disabling speculative drafter CUDA graph keys on XPU "
                    "because VLLM_XPU_DISABLE_SPEC_DECODE_CUDAGRAPH_REPLAY=1."
                )
                drafter_cudagraph_mode = CUDAGraphMode.NONE
            self.drafter.initialize_cudagraph_keys(drafter_cudagraph_mode)

    def calculate_reorder_batch_threshold(self) -> None:
        """
        Choose the minimum reorder batch threshold from all attention groups.
        Backends should be able to support lower threshold then what they request
        just may have a performance penalty due to that backend treating decodes
        as prefills.
        """
        min_none_high = lambda a, b: a if b is None else b if a is None else min(a, b)

        reorder_batch_thresholds: list[int | None] = [
            group.get_metadata_builder().reorder_batch_threshold
            for group in self._attn_group_iterator()
        ]
        # If there are no attention groups (attention-free model) or no backend
        # reports a threshold, leave reordering disabled.
        if len(reorder_batch_thresholds) == 0:
            self.reorder_batch_threshold = None
            return
        self.reorder_batch_threshold = reduce(min_none_high, reorder_batch_thresholds)  # type: ignore[assignment]

    def _set_mm_prefix_range_for_metadata(
        self,
        attn_metadata: Any,
        req_doc_ranges: dict[int, list[tuple[int, int]]],
    ) -> None:
        """Set mm_prefix_range for all attention metadata objects.

        This method handles both list and non-list attention metadata,
        computing mm_prefix_range_tensor once and sharing it across all
        metadata objects to avoid redundant host-to-device transfers.
        """
        from vllm.v1.attention.backends.triton_attn import (
            TritonAttentionMetadata,
        )

        # Get all metadata objects from either list or dict structure
        metadata_list = []
        if isinstance(attn_metadata, list):
            for ub_metadata in attn_metadata:
                metadata_list.extend(ub_metadata.values())
        else:
            metadata_list.extend(attn_metadata.values())

        # Set mm_prefix_range for all metadata and compute tensor once
        shared_tensor = None
        for metadata in metadata_list:
            metadata.mm_prefix_range = req_doc_ranges  # type: ignore[attr-defined]

            # Only compute tensor for TritonAttentionMetadata
            if isinstance(metadata, TritonAttentionMetadata):
                if shared_tensor is None:
                    shared_tensor = (
                        TritonAttentionMetadata.compute_mm_prefix_range_tensor(
                            req_doc_ranges,
                            metadata.seq_lens.shape[0],  # type: ignore[attr-defined]
                            metadata.seq_lens.device,  # type: ignore[attr-defined]
                        )
                    )
                metadata.mm_prefix_range_tensor = shared_tensor

    def may_reinitialize_input_batch(
        self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]
    ) -> None:
        """
        Re-initialize the input batch if the block sizes are different from
        what it was originally created with. This happens when the final
        block size (determined after model loading) differs from the
        placeholder used during __init__, or when there are multiple
        KV cache groups.

        Args:
            kv_cache_config: The KV cache configuration.
            kernel_block_sizes: The kernel block sizes for each KV cache group.
        """
        block_sizes = []
        max_num_blocks = []
        max_model_len = max(self.max_model_len, self.max_encoder_len)
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            if isinstance(kv_cache_group.kv_cache_spec, EncoderOnlyAttentionSpec):
                continue
            block_size = kv_cache_group.kv_cache_spec.block_size
            block_sizes.append(block_size)
            max_num_blocks_per_req = cdiv(
                max_model_len, block_size * get_total_cp_world_size()
            )
            if isinstance(kv_cache_group.kv_cache_spec, MambaSpec):
                max_num_blocks_per_req = (
                    max_num_blocks_per_req
                    if self.cache_config.enable_prefix_caching
                    else 1
                ) + kv_cache_group.kv_cache_spec.num_speculative_blocks
            max_num_blocks.append(max_num_blocks_per_req)

        if (
            block_sizes != self._init_block_sizes
            or kernel_block_sizes != self._init_kernel_block_sizes
        ):
            self._init_block_sizes = block_sizes
            self._init_kernel_block_sizes = kernel_block_sizes
            self.input_batch = InputBatch(
                max_num_reqs=self.max_num_reqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=self.max_num_tokens,
                device=self.device,
                pin_memory=self.pin_memory,
                vocab_size=self.model_config.get_vocab_size(),
                block_sizes=block_sizes,
                kernel_block_sizes=kernel_block_sizes,
                max_num_blocks_per_req=max_num_blocks,
                num_spec_tokens=self.num_spec_tokens,
                logitsprocs=self.input_batch.logitsprocs,
                logitsprocs_need_output_token_ids=self.input_batch.logitsprocs_need_output_token_ids,
                is_pooling_model=self.is_pooling_model,
                reasoning_config=self.vllm_config.reasoning_config,
            )

        assert self._init_block_sizes == block_sizes, (
            f"InputBatch block_sizes {self._init_block_sizes} != "
            f"kv_cache block_sizes {block_sizes}"
        )
        assert self._init_kernel_block_sizes == kernel_block_sizes, (
            f"InputBatch kernel_block_sizes {self._init_kernel_block_sizes} "
            f"!= kv_cache kernel_block_sizes {kernel_block_sizes}"
        )

    def _allocate_kv_cache_tensors(
        self, kv_cache_config: KVCacheConfig
    ) -> dict[str, torch.Tensor]:
        """
        Initializes the KV cache buffer with the correct size. The buffer needs
        to be reshaped to the desired shape before being used by the models.

        Args:
            kv_cache_config: The KV cache config
        Returns:
            dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
        for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
            tensor = torch.zeros(
                kv_cache_tensor.size, dtype=torch.int8, device=self.device
            )
            for layer_name in kv_cache_tensor.shared_by:
                kv_cache_raw_tensors[layer_name] = tensor

        layer_names = set()
        for group in kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                layer_names.add(layer_name)
        assert layer_names == set(kv_cache_raw_tensors.keys()), (
            "Some layers are not correctly initialized"
        )
        return kv_cache_raw_tensors

    def _attn_group_iterator(self) -> Iterator[AttentionGroup]:
        return itertools.chain.from_iterable(self.attn_groups)

    def _kv_cache_spec_attn_group_iterator(self) -> Iterator[AttentionGroup]:
        if not self.kv_cache_config.kv_cache_groups:
            return
        for attn_groups in self.attn_groups:
            yield from attn_groups

    def _reshape_kv_cache_tensors(
        self,
        kv_cache_raw_tensors: dict[str, torch.Tensor],
        kernel_block_sizes: list[int],
    ) -> dict[str, torch.Tensor]:
        """
        Reshape the KV cache tensors to the desired shape and dtype.

        Args:
            kv_cache_raw_tensors: The KV cache buffer of each layer, with
                correct size but uninitialized shape.
            kernel_block_sizes: The kernel block sizes for each KV cache group.
        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        kv_caches: dict[str, torch.Tensor] = {}
        has_attn, has_mamba = False, False
        for group in self._kv_cache_spec_attn_group_iterator():
            kv_cache_spec = group.kv_cache_spec
            attn_backend = group.backend
            if group.kv_cache_group_id == len(kernel_block_sizes):
                # There may be a last group for layers without kv cache.
                continue
            kernel_block_size = kernel_block_sizes[group.kv_cache_group_id]
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                raw_tensor = kv_cache_raw_tensors[layer_name]
                assert raw_tensor.numel() % kv_cache_spec.page_size_bytes == 0
                num_blocks = raw_tensor.numel() // kv_cache_spec.page_size_bytes
                if isinstance(kv_cache_spec, AttentionSpec):
                    has_attn = True
                    num_blocks_per_kv_block = (
                        kv_cache_spec.block_size // kernel_block_size
                    )
                    kernel_num_blocks = num_blocks * num_blocks_per_kv_block

                    # For MLA with compression, storage_block_size != block_size
                    if kv_cache_spec.storage_block_size != kv_cache_spec.block_size:
                        shape_block_size = kv_cache_spec.storage_block_size
                    else:
                        shape_block_size = kernel_block_size

                    kv_cache_shape = attn_backend.get_kv_cache_shape(
                        kernel_num_blocks,
                        shape_block_size,
                        kv_cache_spec.num_kv_heads,
                        kv_cache_spec.head_size,
                        cache_dtype_str=self.cache_config.cache_dtype,
                    )
                    dtype = kv_cache_spec.dtype
                    try:
                        kv_cache_stride_order = attn_backend.get_kv_cache_stride_order()
                        assert len(kv_cache_stride_order) == len(kv_cache_shape)
                    except (AttributeError, NotImplementedError):
                        kv_cache_stride_order = tuple(range(len(kv_cache_shape)))
                    # The allocation respects the backend-defined stride order
                    # to ensure the semantic remains consistent for each
                    # backend. We first obtain the generic kv cache shape and
                    # then permute it according to the stride order which could
                    # result in a non-contiguous tensor.
                    kv_cache_shape = tuple(
                        kv_cache_shape[i] for i in kv_cache_stride_order
                    )
                    # Maintain original KV shape view.
                    inv_order = [
                        kv_cache_stride_order.index(i)
                        for i in range(len(kv_cache_stride_order))
                    ]

                    raw_tensor = kv_cache_raw_tensors[layer_name].view(dtype)
                    if kv_cache_spec.page_size_padded is not None:
                        # Use strided view to handle page_size_bytes that
                        # include padding. This follows
                        # the same pattern as MambaSpec handling below.
                        # NOTE: This assumes kv_cache_shape[0] == num_blocks
                        # (i.e. the first physical dimension is the block
                        # index), which holds for MLA backends but NOT for
                        # standard attention backends whose shape starts with
                        # a K/V dimension of size 2.
                        dtype_size = get_dtype_size(dtype)
                        page_stride = kv_cache_spec.page_size_bytes // dtype_size
                        strides = list(torch.empty(kv_cache_shape).stride())
                        strides[inv_order[0]] = page_stride
                        kv_cache = torch.as_strided(
                            raw_tensor,
                            size=kv_cache_shape,
                            stride=tuple(strides),
                        )
                    else:
                        # No padding — safe to use a contiguous view.
                        kv_cache = raw_tensor.view(kv_cache_shape)
                    kv_caches[layer_name] = kv_cache.permute(*inv_order)

                elif isinstance(kv_cache_spec, MambaSpec):
                    has_mamba = True
                    raw_tensor = kv_cache_raw_tensors[layer_name]
                    state_tensors = []
                    storage_offset_bytes = 0
                    for shape, dtype in zip(kv_cache_spec.shapes, kv_cache_spec.dtypes):
                        dtype_size = get_dtype_size(dtype)
                        num_element_per_page = (
                            kv_cache_spec.page_size_bytes // dtype_size
                        )
                        target_shape = (num_blocks, *shape)
                        stride = torch.empty(target_shape).stride()
                        target_stride = (num_element_per_page, *stride[1:])
                        assert storage_offset_bytes % dtype_size == 0
                        tensor = torch.as_strided(
                            raw_tensor.view(dtype),
                            size=target_shape,
                            stride=target_stride,
                            storage_offset=storage_offset_bytes // dtype_size,
                        )
                        state_tensors.append(tensor)
                        storage_offset_bytes += stride[0] * dtype_size

                    kv_caches[layer_name] = state_tensors
                else:
                    raise NotImplementedError

        if has_attn and has_mamba:
            self._update_hybrid_attention_mamba_layout(kv_caches, kernel_block_sizes)

        return kv_caches

    def _update_hybrid_attention_mamba_layout(
        self, kv_caches: dict[str, torch.Tensor], kernel_block_sizes: list[int]
    ) -> None:
        """
        Update the layout of attention layers from (2, num_blocks, ...) to
        (num_blocks, 2, ...).

        Args:
            kv_caches: The KV cache buffer of each layer.
            kernel_block_sizes: The kernel block sizes for each KV cache group.
        """

        for group in self._kv_cache_spec_attn_group_iterator():
            kv_cache_spec = group.kv_cache_spec
            if not isinstance(kv_cache_spec, AttentionSpec):
                continue
            block_dim = group.backend.get_kv_cache_block_dim(
                kernel_block_sizes[group.kv_cache_group_id],
                kv_cache_spec.num_kv_heads,
                kv_cache_spec.head_size,
                cache_dtype_str=self.cache_config.cache_dtype,
            )
            # block_dim: 0 means (num_blocks, 2, ...); 1 means (2, num_blocks, ...).
            if block_dim == 0:
                continue
            assert block_dim == 1
            for layer_name in group.layer_names:
                kv_cache = kv_caches[layer_name]
                hidden_size = kv_cache.shape[2:].numel()
                kv_cache.as_strided_(
                    size=kv_cache.shape,
                    stride=(hidden_size, 2 * hidden_size, *kv_cache.stride()[2:]),
                )

    def initialize_kv_cache_tensors(
        self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]
    ) -> dict[str, torch.Tensor]:
        """
        Initialize the memory buffer for KV cache.

        Args:
            kv_cache_config: The KV cache config
            kernel_block_sizes: The kernel block sizes for each KV cache group.

        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """

        # Try creating KV caches optimized for kv-connector transfers
        cache_dtype = self.cache_config.cache_dtype
        if self.use_uniform_kv_cache(self.attn_groups, cache_dtype):
            kv_caches, cross_layers_kv_cache, attn_backend = (
                self.allocate_uniform_kv_caches(
                    kv_cache_config,
                    self.attn_groups,
                    cache_dtype,
                    self.device,
                    kernel_block_sizes,
                )
            )
            self.cross_layers_kv_cache = cross_layers_kv_cache
            self.cross_layers_attn_backend = attn_backend
        else:
            # Fallback to the general case
            # Initialize the memory buffer for KV cache
            kv_cache_raw_tensors = self._allocate_kv_cache_tensors(kv_cache_config)

            # Change the memory buffer to the desired shape
            kv_caches = self._reshape_kv_cache_tensors(
                kv_cache_raw_tensors, kernel_block_sizes
            )

        # Set up cross-layer KV cache sharing
        for layer_name, target_layer_name in self.shared_kv_cache_layers.items():
            logger.debug("%s reuses KV cache of %s", layer_name, target_layer_name)
            kv_caches[layer_name] = kv_caches[target_layer_name]

        num_attn_module = (
            2 if self.model_config.hf_config.model_type == "longcat_flash" else 1
        )
        bind_kv_cache(
            kv_caches,
            self.compilation_config.static_forward_context,
            self.kv_caches,
            num_attn_module,
        )
        return kv_caches

    def maybe_add_kv_sharing_layers_to_kv_cache_groups(
        self, kv_cache_config: KVCacheConfig
    ) -> None:
        """
        Add layers that re-use KV cache to KV cache group of its target layer.
        Mapping of KV cache tensors happens in `initialize_kv_cache_tensors()`
        """
        if not self.shared_kv_cache_layers:
            # No cross-layer KV sharing, return
            return

        add_kv_sharing_layers_to_kv_cache_groups(
            self.shared_kv_cache_layers,
            kv_cache_config.kv_cache_groups,
            self.runner_only_attn_layers,
        )

        if self.cache_config.kv_sharing_fast_prefill:
            # In You Only Cache Once (https://arxiv.org/abs/2405.05254) or other
            # similar KV sharing setups, only the layers that generate KV caches
            # are involved in the prefill phase, enabling prefill to early exit.
            attn_layers = get_layers_from_vllm_config(self.vllm_config, Attention)
            for layer_name in reversed(attn_layers):
                if layer_name in self.shared_kv_cache_layers:
                    self.kv_sharing_fast_prefill_eligible_layers.add(layer_name)
                else:
                    break

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
    ) -> None:
        """
        Initialize KV cache based on `kv_cache_config`.
        Args:
            kv_cache_config: Configuration for the KV cache, including the KV
            cache size of each layer
        """
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config
        self._mamba_copy_bufs = None
        self.may_add_encoder_only_layers_to_kv_cache_config()
        self.maybe_add_kv_sharing_layers_to_kv_cache_groups(kv_cache_config)
        self.initialize_attn_backend(kv_cache_config, is_profiling=is_profiling)
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config, self.kv_cache_config
        )
        # The kernel block size for all KV cache groups. For example, if
        # kv_cache_manager uses block_size 256 for a given group, but the attention
        # backends for that group only supports block_size 64, we will return
        # kernel_block_size 64 and split the 256-token-block to 4 blocks with 64
        # tokens each.
        kernel_block_sizes = prepare_kernel_block_sizes(
            kv_cache_config, self.attn_groups
        )
        self._kernel_block_sizes = kernel_block_sizes

        # create metadata builders
        self.initialize_metadata_builders(kv_cache_config, kernel_block_sizes)

        # Reinitialize need to after initialize_attn_backend
        self.may_reinitialize_input_batch(kv_cache_config, kernel_block_sizes)
        kv_caches = self.initialize_kv_cache_tensors(
            kv_cache_config, kernel_block_sizes
        )
        self._initialize_gdn_replayssm_spec_state()

        if (
            self.speculative_config
            and self.speculative_config.uses_extract_hidden_states()
        ):
            assert isinstance(self.drafter, ExtractHiddenStatesProposer)
            # validate all draft model layers belong to the same kv cache
            # group
            self.drafter.validate_same_kv_cache_group(kv_cache_config)

        if has_kv_transfer_group() and not is_profiling:
            kv_transfer_group = get_kv_transfer_group()
            if self.cross_layers_kv_cache is not None:
                assert self.cross_layers_attn_backend is not None
                kv_transfer_group.register_cross_layers_kv_cache(
                    self.cross_layers_kv_cache, self.cross_layers_attn_backend
                )
            else:
                kv_transfer_group.register_kv_caches(kv_caches)
            kv_transfer_group.set_host_xfer_buffer_ops(copy_kv_blocks)

    def _get_attention_kv_cache_gid(self) -> int:
        """Find the KV cache group index for attention layers."""
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            if isinstance(group.kv_cache_spec, AttentionSpec):
                return gid
        return 0

    def init_routed_experts_capturer(self):
        logger.info(
            "Initializing routed experts capturer, enable_return_routed_experts: %s",
            self.model_config.enable_return_routed_experts,
        )
        routed_experts_capturer = RoutedExpertsCapturer.create()
        self.routed_experts_attn_gid = self._get_attention_kv_cache_gid()
        min_block_size = min(
            [
                group.kv_cache_spec.block_size
                for group in self.kv_cache_config.kv_cache_groups
            ]
        )
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        self.max_num_kv_tokens = (
            self.kv_cache_config.num_blocks // num_groups
        ) * min_block_size
        dcp_size = self.vllm_config.parallel_config.decode_context_parallel_size
        pcp_size = self.vllm_config.parallel_config.prefill_context_parallel_size
        if pcp_size * dcp_size > 1:
            self.max_num_kv_tokens *= pcp_size * dcp_size

        routed_experts_capturer.init_buffer(
            max_num_batched_tokens=self.scheduler_config.max_num_batched_tokens,
            max_num_kv_tokens=self.max_num_kv_tokens,
            vllm_config=self.vllm_config,
        )
        self._bind_routed_experts_capturer(routed_experts_capturer)
        self.routed_experts_initialized = True

    def _bind_routed_experts_capturer(self, capturer: RoutedExpertsCapturer) -> None:
        from vllm.model_executor.layers.fused_moe.layer import FusedMoE
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            BaseRouter,
        )

        for module in self.compilation_config.static_forward_context.values():
            if isinstance(module, FusedMoE) and isinstance(module.router, BaseRouter):
                layer_id = module.layer_id

                def _capture_fn(topk_ids, _layer_id=layer_id, _capturer=capturer):
                    _capturer.capture(_layer_id, topk_ids)

                module.router.set_capture_fn(_capture_fn)

    def may_add_encoder_only_layers_to_kv_cache_config(self) -> None:
        """
        Add encoder-only layers to the KV cache config.
        """
        block_size = self.vllm_config.cache_config.block_size
        encoder_only_attn_specs: dict[AttentionSpec, list[str]] = defaultdict(list)
        attn_layers = get_layers_from_vllm_config(self.vllm_config, Attention)
        for layer_name, attn_module in attn_layers.items():
            if attn_module.attn_type == AttentionType.ENCODER_ONLY:
                attn_spec: AttentionSpec = EncoderOnlyAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=attn_module.num_kv_heads,
                    head_size=attn_module.head_size,
                    dtype=self.kv_cache_dtype,
                )
                encoder_only_attn_specs[attn_spec].append(layer_name)
                self.runner_only_attn_layers.add(layer_name)
        if len(encoder_only_attn_specs) > 0:
            assert len(encoder_only_attn_specs) == 1, (
                "Only support one encoder-only attention spec now"
            )
            spec, layer_names = encoder_only_attn_specs.popitem()
            self.kv_cache_config.kv_cache_groups.append(
                KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)
            )

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """
        Generates the KVCacheSpec by parsing the kv cache format from each
        Attention module in the static forward context.
        Returns:
            KVCacheSpec: A dictionary mapping layer names to their KV cache
            format. Layers that do not need KV cache are not included.
        """
        if has_ec_transfer() and not get_ec_transfer().is_consumer:
            return {}
        kv_cache_spec: dict[str, KVCacheSpec] = {}
        layer_type = cast(type[Any], AttentionLayerBase)
        attn_layers = get_layers_from_vllm_config(self.vllm_config, layer_type)
        for layer_name, attn_module in attn_layers.items():
            if isinstance(attn_module, Attention) and (
                kv_tgt_layer := attn_module.kv_sharing_target_layer_name
            ):
                # The layer doesn't need its own KV cache and will use that of
                # the target layer. We skip creating a KVCacheSpec for it, so
                # that KV cache management logic will act as this layer does
                # not exist, and doesn't allocate KV cache for the layer. This
                # enables the memory saving of cross-layer kv sharing, allowing
                # a given amount of memory to accommodate longer context lengths
                # or enable more requests to be processed simultaneously.
                self.shared_kv_cache_layers[layer_name] = kv_tgt_layer
                continue
            # Skip modules that don't need KV cache (eg encoder-only attention)
            if spec := attn_module.get_kv_cache_spec(self.vllm_config):
                kv_cache_spec[layer_name] = spec

        return kv_cache_spec

    def _to_list(self, sampled_token_ids: torch.Tensor) -> list[list[int]]:
        # This is a short term mitigation for issue mentioned in
        # https://github.com/vllm-project/vllm/issues/22754.
        # `tolist` would trigger a cuda wise stream sync, which
        # would block other copy ops from other cuda streams.
        # A cuda event sync would avoid such a situation. Since
        # this is in the critical path of every single model
        # forward loop, this has caused perf issue for a disagg
        # setup.
        if (
            sampled_token_ids.device.type == "xpu"
            and os.environ.get("VLLM_XPU_SYNC_TO_LIST", "0") == "1"
        ):
            if os.environ.get("VLLM_XPU_SYNC_TO_LIST_BEFORE_COPY", "1") != "0":
                torch.xpu.synchronize()
            return sampled_token_ids.to("cpu").tolist()
        pinned = self.sampled_token_ids_pinned_cpu[: sampled_token_ids.shape[0]]
        pinned.copy_(sampled_token_ids, non_blocking=True)
        self.transfer_event.record()
        self.transfer_event.synchronize()
        return pinned.tolist()

    def _get_async_sampled_token_ids_cpu_buffer(
        self, sampled_token_ids: torch.Tensor
    ) -> torch.Tensor | None:
        if os.environ.get("VLLM_XPU_REUSE_ASYNC_OUTPUT_COPY_BUFFER", "0") != "1":
            return None
        buffers = self.async_sampled_token_ids_pinned_cpu_buffers
        if not buffers or sampled_token_ids.device.type != "xpu":
            return None
        next_index = self.async_sampled_token_ids_pinned_cpu_buffer_index
        self.async_sampled_token_ids_pinned_cpu_buffer_index = (next_index + 1) % len(
            buffers
        )
        buffer = buffers[next_index]
        if buffer.dtype != sampled_token_ids.dtype:
            return None
        if (
            buffer.shape[0] < sampled_token_ids.shape[0]
            or buffer.shape[1] < sampled_token_ids.shape[1]
        ):
            return None
        return buffer

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        """
        Get encoder timing stats for all requests and clear the registry.

        Returns:
            Dictionary mapping request_id to stats dict.
        """
        with self._encoder_timing_lock:
            stats = {
                req_id: stats_obj.to_dict()
                for req_id, stats_obj in self.encoder_timing_registry.items()
            }
            self.encoder_timing_registry.clear()
            return stats

    @contextmanager
    def timed_encoder_operation(
        self,
        should_time: bool,
        group_lora_refs: list[tuple[str, Any]],
        current_item_idx: int,
        num_items: int,
    ):
        """
        Context manager to time encoder forward operations.

        Args:
            should_time: Whether timing is enabled
            group_lora_refs: Full list of (request_id, pos_info) tuples
            current_item_idx: Starting index for this group
            num_items: Number of items in this group
        """
        if not should_time:
            yield
            return

        group_refs = group_lora_refs[current_item_idx : current_item_idx + num_items]
        group_request_ids = {req_id for req_id, _ in group_refs}

        torch.accelerator.synchronize()
        start_time = time.perf_counter()

        try:
            yield
        finally:
            torch.accelerator.synchronize()
            elapsed = time.perf_counter() - start_time

            per_request_time = elapsed / max(len(group_request_ids), 1)

            with self._encoder_timing_lock:
                for req_id in group_request_ids:
                    if req_id not in self.encoder_timing_registry:
                        self.encoder_timing_registry[req_id] = EncoderTimingStats()

                    stats = self.encoder_timing_registry[req_id]
                    stats.encoder_forward_secs += per_request_time
                    stats.num_encoder_calls += 1


@dataclass
class EncoderTimingStats:
    """Per-request timing statistics for encoder forward pass."""

    encoder_forward_secs: float = 0.0
    """Time spent in vision encoder forward pass (seconds)."""

    num_encoder_calls: int = 0
    """Number of times encoder was called for this request."""

    def to_dict(self) -> dict[str, float | int]:
        return {
            "encoder_forward_secs": self.encoder_forward_secs,
            "num_encoder_calls": self.num_encoder_calls,
        }
