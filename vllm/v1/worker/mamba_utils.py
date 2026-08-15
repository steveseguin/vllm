# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import dataclasses
import itertools
import json
import os
import time
from collections.abc import Callable
from typing import Any

import torch

from vllm.config import CacheConfig
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    is_conv_state_dim_first,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu_input_batch import CachedRequestState
from vllm.v1.worker.lora_model_runner_mixin import GPUInputBatch


_XPU_MAMBA_COPY_TRACE_LINES = 0


def _xpu_mamba_copy_trace_enabled() -> bool:
    trace_file = os.environ.get("VLLM_XPU_MAMBA_COPY_TRACE_FILE")
    if not trace_file:
        return False
    try:
        max_lines = int(
            os.environ.get("VLLM_XPU_MAMBA_COPY_TRACE_MAX_LINES", "2000")
            or "2000")
    except ValueError:
        max_lines = 2000
    return max_lines <= 0 or _XPU_MAMBA_COPY_TRACE_LINES < max_lines


def _xpu_mamba_copy_trace(record: dict[str, Any]) -> None:
    global _XPU_MAMBA_COPY_TRACE_LINES
    if not _xpu_mamba_copy_trace_enabled():
        return
    trace_file = os.environ["VLLM_XPU_MAMBA_COPY_TRACE_FILE"]
    trace_dir = os.path.dirname(trace_file)
    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
    layer_filter = os.environ.get("VLLM_XPU_MAMBA_COPY_TRACE_LAYER_FILTER", "")
    if layer_filter:
        wanted = {part.strip() for part in layer_filter.split(",")
                  if part.strip()}
        layer_name = str(record.get("layer_name", ""))
        if layer_name and layer_name not in wanted:
            return
    record.setdefault("ts", time.time())
    record.setdefault("pid", os.getpid())
    try:
        with open(trace_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        _XPU_MAMBA_COPY_TRACE_LINES += 1
    except Exception:
        return


def _xpu_gdn_replayssm_spec_enabled() -> bool:
    return os.environ.get("VLLM_XPU_GDN_REPLAYSSM_SPEC", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _reset_gdn_replayssm_cow_slot(
    attention: Any,
    dest_block_id: int,
    *,
    req_id: str | None,
    layer_name: str,
) -> None:
    if not _xpu_gdn_replayssm_spec_enabled():
        return
    reset = getattr(attention, "_reset_gdn_replayssm_spec_slots", None)
    if reset is None:
        return
    kv_cache = getattr(attention, "kv_cache", None)
    if not kv_cache:
        return
    try:
        device = kv_cache[1].device
        state_indices = torch.tensor(
            [dest_block_id],
            dtype=torch.long,
            device=device,
        )
        reset(state_indices)
        _xpu_mamba_copy_trace({
            "stage": "replayssm_cow_reset",
            "req_id": req_id,
            "layer_name": layer_name,
            "dest_block_id": int(dest_block_id),
        })
    except Exception:
        _xpu_mamba_copy_trace({
            "stage": "replayssm_cow_reset_failed",
            "req_id": req_id,
            "layer_name": layer_name,
            "dest_block_id": int(dest_block_id),
        })


def _copy_gdn_replayssm_cow_slot(
    attention: Any,
    src_block_id: int | None,
    dest_block_id: int,
    *,
    req_id: str | None,
    layer_name: str,
) -> None:
    if not _xpu_gdn_replayssm_spec_enabled():
        return
    if src_block_id is None:
        _reset_gdn_replayssm_cow_slot(
            attention,
            dest_block_id,
            req_id=req_id,
            layer_name=layer_name,
        )
        return
    copy_slot = getattr(attention, "_copy_gdn_replayssm_spec_slot", None)
    if copy_slot is None:
        _reset_gdn_replayssm_cow_slot(
            attention,
            dest_block_id,
            req_id=req_id,
            layer_name=layer_name,
        )
        return
    try:
        copy_slot(int(src_block_id), int(dest_block_id))
        _xpu_mamba_copy_trace({
            "stage": "replayssm_cow_copy",
            "req_id": req_id,
            "layer_name": layer_name,
            "src_block_id": int(src_block_id),
            "dest_block_id": int(dest_block_id),
        })
    except Exception:
        _reset_gdn_replayssm_cow_slot(
            attention,
            dest_block_id,
            req_id=req_id,
            layer_name=layer_name,
        )
        _xpu_mamba_copy_trace({
            "stage": "replayssm_cow_copy_failed",
            "req_id": req_id,
            "layer_name": layer_name,
            "src_block_id": int(src_block_id),
            "dest_block_id": int(dest_block_id),
        })


@triton.jit
def batch_memcpy_kernel(src_ptrs, dst_ptrs, sizes, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)

    src_ptr = tl.load(src_ptrs + pid)
    dst_ptr = tl.load(dst_ptrs + pid)
    size = tl.load(sizes + pid)

    offsets = tl.arange(0, BLOCK_SIZE)
    for i in range(0, size, BLOCK_SIZE):
        mask = (i + offsets) < size

        curr_src_ptr = (src_ptr + i + offsets).to(tl.pointer_type(tl.uint8))
        curr_dst_ptr = (dst_ptr + i + offsets).to(tl.pointer_type(tl.uint8))

        data = tl.load(curr_src_ptr, mask=mask)
        tl.store(curr_dst_ptr, data, mask=mask)


def batch_memcpy(src_ptrs, dst_ptrs, sizes):
    batch = src_ptrs.shape[0]
    assert dst_ptrs.shape[0] == batch
    assert sizes.shape[0] == batch

    grid = (batch,)
    BLOCK_SIZE = 1024
    batch_memcpy_kernel[grid](src_ptrs, dst_ptrs, sizes, BLOCK_SIZE=BLOCK_SIZE)


def get_mamba_groups(kv_cache_config: KVCacheConfig) -> tuple[list[int], MambaSpec]:
    mamba_group_ids: list[int] = []
    mamba_specs: list[MambaSpec] = []
    for i in range(len(kv_cache_config.kv_cache_groups)):
        kv_cache_spec = kv_cache_config.kv_cache_groups[i].kv_cache_spec
        if isinstance(kv_cache_spec, MambaSpec):
            mamba_group_ids.append(i)
            mamba_specs.append(kv_cache_spec)
    assert len(mamba_group_ids) > 0, "no mamba layers in the model"
    assert all(mamba_specs[0] == spec for spec in mamba_specs)
    return mamba_group_ids, mamba_specs[0]


@dataclasses.dataclass
class MambaCopyBuffers:
    src_ptrs: CpuGpuBuffer
    dst_ptrs: CpuGpuBuffer
    sizes: CpuGpuBuffer
    mamba_group_ids: list[int]
    mamba_spec: MambaSpec
    offset: int = 0

    @classmethod
    def create(
        cls,
        max_num_reqs: int,
        kv_cache_config: KVCacheConfig,
        copy_funcs: tuple[MambaStateCopyFunc, ...],
        make_buffer: Callable[..., CpuGpuBuffer],
    ) -> "MambaCopyBuffers":
        mamba_group_ids, mamba_spec = get_mamba_groups(kv_cache_config)
        entries_per_req = sum(
            len(kv_cache_config.kv_cache_groups[gid].layer_names)
            for gid in mamba_group_ids
        ) * len(copy_funcs)
        n = max_num_reqs * entries_per_req
        return cls(
            # XPU device pointers may legitimately use addresses above the
            # signed int64 range. Store pointer values as uint64 host/GPU
            # metadata and cast to byte pointers inside the Triton copy kernel.
            src_ptrs=make_buffer(n, dtype=torch.uint64),
            dst_ptrs=make_buffer(n, dtype=torch.uint64),
            sizes=make_buffer(n, dtype=torch.int32),
            mamba_group_ids=mamba_group_ids,
            mamba_spec=mamba_spec,
        )


def collect_mamba_copy_meta(
    copy_bufs: MambaCopyBuffers,
    kv_cache_config: KVCacheConfig,
    mamba_state_copy_funcs: tuple[MambaStateCopyFunc, ...],
    mamba_group_ids: list[int],
    src_block_idx: int,
    dest_block_idx: int,
    accept_token_bias: int,
    req_state: CachedRequestState,
    forward_context: dict[str, Any],
) -> None:
    trace_req_id = getattr(req_state, "req_id", None)
    _xpu_mamba_copy_trace({
        "stage": "collect_begin",
        "req_id": trace_req_id,
        "src_block_idx": int(src_block_idx),
        "dest_block_idx": int(dest_block_idx),
        "accept_token_bias": int(accept_token_bias),
        "effective_num_accepted_tokens": int(accept_token_bias + 1),
    })
    if src_block_idx == dest_block_idx and accept_token_bias == 0:
        _xpu_mamba_copy_trace({
            "stage": "collect_skip_same_block",
            "req_id": trace_req_id,
            "src_block_idx": int(src_block_idx),
            "dest_block_idx": int(dest_block_idx),
            "accept_token_bias": int(accept_token_bias),
        })
        return

    src_ptrs_np = copy_bufs.src_ptrs.np
    dst_ptrs_np = copy_bufs.dst_ptrs.np
    sizes_np = copy_bufs.sizes.np
    offset = copy_bufs.offset

    for mamba_group_id in mamba_group_ids:
        block_ids = req_state.block_ids[mamba_group_id]
        dest_block_id = block_ids[dest_block_idx]
        try:
            replayssm_src_block_id = block_ids[src_block_idx]
        except Exception:
            replayssm_src_block_id = None
        layer_names = kv_cache_config.kv_cache_groups[mamba_group_id].layer_names
        for layer_name in layer_names:
            attention = forward_context[layer_name]
            kv_caches: list[torch.Tensor] = attention.kv_cache
            for state, state_copy_func in zip(kv_caches, mamba_state_copy_funcs):
                trace_offset = offset
                copy_spec = state_copy_func(
                    state, block_ids, src_block_idx, accept_token_bias + 1
                )

                src_ptrs_np[offset] = copy_spec.start_addr
                dst_ptrs_np[offset] = state[dest_block_id].data_ptr()
                sizes_np[offset] = copy_spec.num_elements * state.element_size()
                try:
                    src_block_id = block_ids[
                        src_block_idx + accept_token_bias]
                except Exception:
                    src_block_id = None
                _xpu_mamba_copy_trace({
                    "stage": "collect_entry",
                    "req_id": trace_req_id,
                    "mamba_group_id": int(mamba_group_id),
                    "layer_name": layer_name,
                    "copy_func": getattr(
                        state_copy_func, "__name__", str(state_copy_func)),
                    "copy_entry": int(trace_offset),
                    "src_block_idx": int(src_block_idx),
                    "dest_block_idx": int(dest_block_idx),
                    "src_block_id": (
                        None if src_block_id is None else int(src_block_id)),
                    "dest_block_id": int(dest_block_id),
                    "accept_token_bias": int(accept_token_bias),
                    "effective_num_accepted_tokens": int(
                        accept_token_bias + 1),
                    "state_shape": list(state.shape),
                    "state_dtype": str(state.dtype),
                    "copy_num_elements": int(copy_spec.num_elements),
                    "copy_num_bytes": int(sizes_np[offset]),
                    "src_ptr": int(copy_spec.start_addr),
                    "dst_ptr": int(state[dest_block_id].data_ptr()),
                })
                offset += 1
            _copy_gdn_replayssm_cow_slot(
                attention,
                None if replayssm_src_block_id is None else int(
                    replayssm_src_block_id),
                dest_block_id,
                req_id=trace_req_id,
                layer_name=layer_name,
            )

    copy_bufs.offset = offset


def commit_gdn_replayssm_after_verify(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig,
    input_batch: GPUInputBatch,
    requests: dict[str, CachedRequestState],
    mamba_state_idx: dict[str, int],
    forward_context: dict[str, Any],
    num_accepted_tokens_gpu: torch.Tensor,
    num_reqs: int,
    skip_req_ids: set[str] | None = None,
) -> None:
    if not _xpu_gdn_replayssm_spec_enabled():
        return
    scheduled_spec_decode_tokens_dict = (
        scheduler_output.scheduled_spec_decode_tokens)
    if not scheduled_spec_decode_tokens_dict:
        return
    try:
        mamba_group_ids, _ = get_mamba_groups(kv_cache_config)
    except AssertionError:
        return

    active_rows: list[int] = []
    active_req_ids: list[str] = []
    for row, req_id in enumerate(input_batch.req_ids[:num_reqs]):
        if req_id is None or not scheduled_spec_decode_tokens_dict.get(req_id):
            continue
        if skip_req_ids is not None and str(req_id) in skip_req_ids:
            continue
        if req_id not in requests:
            continue
        active_rows.append(row)
        active_req_ids.append(req_id)
    if not active_rows:
        return

    device = num_accepted_tokens_gpu.device
    for mamba_group_id in mamba_group_ids:
        state_slots: list[int] = []
        valid_rows: list[int] = []
        for row, req_id in zip(active_rows, active_req_ids):
            req_state = requests[req_id]
            block_idx = (
                mamba_state_idx.get(req_id)
                if req_id in mamba_state_idx
                else 0
            )
            if block_idx is None:
                continue
            block_ids = req_state.block_ids[mamba_group_id]
            if block_idx < 0 or block_idx >= len(block_ids):
                continue
            valid_rows.append(row)
            state_slots.append(int(block_ids[block_idx]))
        if not state_slots:
            continue

        row_indices = torch.tensor(valid_rows, dtype=torch.long, device=device)
        state_indices = torch.tensor(
            state_slots, dtype=torch.long, device=device)
        accepted = num_accepted_tokens_gpu.index_select(
            0, row_indices).to(torch.int32).contiguous()
        trace_rows = []
        if _xpu_mamba_copy_trace_enabled():
            try:
                accepted_cpu = accepted.detach().cpu().tolist()
            except Exception:
                accepted_cpu = []
            for local_i, (row, req_id, slot) in enumerate(
                zip(valid_rows, active_req_ids, state_slots)
            ):
                scheduled = scheduled_spec_decode_tokens_dict.get(req_id, ())
                trace_rows.append({
                    "row": int(row),
                    "req_id": str(req_id),
                    "state_slot": int(slot),
                    "scheduled_spec_len": int(len(scheduled)),
                    "scheduled_spec_ids": [int(x) for x in list(scheduled)[:8]],
                    "commit_count": (
                        None
                        if local_i >= len(accepted_cpu)
                        else int(accepted_cpu[local_i])
                    ),
                })
        layer_names = kv_cache_config.kv_cache_groups[mamba_group_id].layer_names
        for layer_name in layer_names:
            attention = forward_context[layer_name]
            commit = getattr(attention, "_commit_gdn_replayssm_pending", None)
            if commit is None:
                continue
            kv_caches = getattr(attention, "kv_cache", None)
            if not kv_caches or len(kv_caches) < 2:
                continue
            conv_state = kv_caches[0]
            if not is_conv_state_dim_first():
                conv_state = conv_state.transpose(-1, -2)
            commit(conv_state, accepted, state_indices)
        _xpu_mamba_copy_trace({
            "stage": "replayssm_post_verify_commit",
            "mamba_group_id": int(mamba_group_id),
            "num_rows": int(len(state_slots)),
            "state_slots": [int(slot) for slot in state_slots[:8]],
            "rows": trace_rows,
        })


def do_mamba_copy_block(copy_bufs: MambaCopyBuffers):
    n = copy_bufs.offset
    if n == 0:
        _xpu_mamba_copy_trace({"stage": "copy_skip_empty"})
        return
    _xpu_mamba_copy_trace({"stage": "copy_launch", "entries": int(n)})
    batch_memcpy(
        copy_bufs.src_ptrs.copy_to_gpu(n),
        copy_bufs.dst_ptrs.copy_to_gpu(n),
        copy_bufs.sizes.copy_to_gpu(n),
    )
    _xpu_mamba_copy_trace({"stage": "copy_done", "entries": int(n)})


def preprocess_mamba(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig,
    cache_config: CacheConfig,
    mamba_state_idx: dict[str, int],
    input_batch: GPUInputBatch,
    requests: dict[str, CachedRequestState],
    forward_context: dict[str, Any],
    mamba_state_copy_funcs: tuple[MambaStateCopyFunc, ...],
    copy_bufs: MambaCopyBuffers,
):
    """
    Copy the mamba state of previous step to the last
    (1 + num_speculative_blocks) block.
    """
    mamba_group_ids = copy_bufs.mamba_group_ids
    mamba_spec = copy_bufs.mamba_spec
    num_speculative_blocks = mamba_spec.num_speculative_blocks
    # TODO(Chen): we need to optimize this function a lot
    assert cache_config.enable_prefix_caching
    block_size = mamba_spec.block_size
    finished_req_ids = scheduler_output.finished_req_ids
    preempted_req_ids = scheduler_output.preempted_req_ids or set()
    # We need to clear mamba_state_idx for resumed requests. When requests are
    # force-preempted (e.g., during reset_prefix_cache / KV cache flush),
    # they appear in resumed_req_ids without a corresponding entry in
    # preempted_req_ids, leaving stale mamba_state_idx entries that can
    # point to block indices beyond the new (smaller) block allocation.
    resumed_req_ids = scheduler_output.scheduled_cached_reqs.resumed_req_ids
    for req_id in itertools.chain(finished_req_ids, preempted_req_ids, resumed_req_ids):
        mamba_state_idx.pop(req_id, None)

    copy_bufs.offset = 0
    for i, req_id in enumerate(input_batch.req_ids):
        req_state = requests[req_id]
        prev_state_idx = mamba_state_idx.get(req_id)
        prev_state_idx_before_default = prev_state_idx
        if prev_state_idx is None:
            # new / resumed request, no previous state
            # if num_computed_tokens is 0, prev_state_idx will be -1
            prev_state_idx = (req_state.num_computed_tokens - 1) // block_size

        num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
        num_blocks: int = (
            cdiv(req_state.num_computed_tokens + num_scheduled_tokens, block_size)
            + num_speculative_blocks
        )

        # We always save the current running state at the last
        # (1 + num_speculative_blocks) block.
        # A corner case worth mention here: assume we have block_size = 4 and
        # num_speculative_tokens = 2. The request is [A, B, C] and contains 2 draft
        # tokens [draft 1, draft 2]. Then we will have:
        # Block 0: [A, B, C, draft 1]
        # Block 1: [draft 2, TOFILL, TOFILL, TOFILL]
        # Block 2: speculative block
        # Block 3: speculative block
        # And use block 1 to save the running state.
        curr_state_idx = num_blocks - 1 - num_speculative_blocks
        mamba_state_idx[req_id] = curr_state_idx
        _xpu_mamba_copy_trace({
            "stage": "preprocess_req",
            "req_id": req_id,
            "input_batch_index": int(i),
            "num_computed_tokens": int(req_state.num_computed_tokens),
            "num_scheduled_tokens": int(num_scheduled_tokens),
            "num_blocks": int(num_blocks),
            "prev_state_idx_raw": (
                None if prev_state_idx_before_default is None
                else int(prev_state_idx_before_default)),
            "prev_state_idx": int(prev_state_idx),
            "curr_state_idx": int(curr_state_idx),
            "num_accepted_tokens_cpu": int(
                input_batch.num_accepted_tokens_cpu[i]),
            "block_ids_tail": [
                int(x) for x in req_state.block_ids[mamba_group_ids[0]][
                    max(0, len(req_state.block_ids[mamba_group_ids[0]]) - 6):
                ]
            ],
        })
        raw_num_accepted_tokens = int(input_batch.num_accepted_tokens_cpu[i])
        copy_num_accepted_tokens = max(1, raw_num_accepted_tokens)
        accept_token_bias = copy_num_accepted_tokens - 1
        should_copy_state = (
            prev_state_idx != -1
            and (prev_state_idx != curr_state_idx or accept_token_bias > 0)
        )
        if should_copy_state:
            _xpu_mamba_copy_trace({
                "stage": "preprocess_copy",
                "req_id": req_id,
                "input_batch_index": int(i),
                "prev_state_idx": int(prev_state_idx),
                "curr_state_idx": int(curr_state_idx),
                "raw_num_accepted_tokens_cpu": int(raw_num_accepted_tokens),
                "copy_num_accepted_tokens": int(copy_num_accepted_tokens),
                "accept_token_bias": int(accept_token_bias),
            })
            collect_mamba_copy_meta(
                copy_bufs,
                kv_cache_config,
                mamba_state_copy_funcs,
                mamba_group_ids,
                prev_state_idx,
                curr_state_idx,
                accept_token_bias,
                req_state,
                forward_context,
            )
            input_batch.num_accepted_tokens_cpu[i] = 1
            _xpu_mamba_copy_trace({
                "stage": "preprocess_reset_accepted",
                "req_id": req_id,
                "input_batch_index": int(i),
                "num_accepted_tokens_cpu": int(
                    input_batch.num_accepted_tokens_cpu[i]),
            })
    do_mamba_copy_block(copy_bufs)


def postprocess_mamba(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig,
    input_batch: GPUInputBatch,
    requests: dict[str, CachedRequestState],
    mamba_state_idx: dict[str, int],
    forward_context: dict[str, Any],
    mamba_state_copy_funcs: tuple[MambaStateCopyFunc, ...],
    copy_bufs: MambaCopyBuffers,
    skip_req_ids: set[str] | None = None,
):
    """
    If a blocks is converted from partial block to full block in this step, copy the
    state from the block for running state to the new full block.
    """
    num_scheduled_tokens_dict = scheduler_output.num_scheduled_tokens
    scheduled_spec_decode_tokens_dict = scheduler_output.scheduled_spec_decode_tokens
    num_accepted_tokens_cpu = input_batch.num_accepted_tokens_cpu
    mamba_group_ids = copy_bufs.mamba_group_ids
    mamba_spec = copy_bufs.mamba_spec
    copy_bufs.offset = 0
    for i, req_id in enumerate(input_batch.req_ids):
        if skip_req_ids is not None and str(req_id) in skip_req_ids:
            _xpu_mamba_copy_trace({
                "stage": "postprocess_skip_req",
                "req_id": req_id,
                "input_batch_index": int(i),
            })
            num_accepted_tokens_cpu[i] = 1
            continue
        req_state = requests[req_id]
        num_computed_tokens = req_state.num_computed_tokens
        num_draft_tokens = len(scheduled_spec_decode_tokens_dict.get(req_id, []))
        num_scheduled_tokens = num_scheduled_tokens_dict[req_id]
        num_accepted_tokens = num_accepted_tokens_cpu[i]
        num_tokens_running_state = (
            num_computed_tokens + num_scheduled_tokens - num_draft_tokens
        )
        new_num_computed_tokens = num_tokens_running_state + num_accepted_tokens - 1
        aligned_new_computed_tokens = (
            new_num_computed_tokens // mamba_spec.block_size * mamba_spec.block_size
        )
        # TODO: how to ensure all blocks that cache_blocks called are cached here?
        if aligned_new_computed_tokens >= num_tokens_running_state:
            accept_token_bias = aligned_new_computed_tokens - num_tokens_running_state
            src_block_idx = mamba_state_idx[req_id]
            dest_block_idx = aligned_new_computed_tokens // mamba_spec.block_size - 1
            _xpu_mamba_copy_trace({
                "stage": "postprocess_req",
                "req_id": req_id,
                "input_batch_index": int(i),
                "num_computed_tokens": int(num_computed_tokens),
                "num_scheduled_tokens": int(num_scheduled_tokens),
                "num_draft_tokens": int(num_draft_tokens),
                "num_accepted_tokens_cpu": int(num_accepted_tokens),
                "num_tokens_running_state": int(num_tokens_running_state),
                "new_num_computed_tokens": int(new_num_computed_tokens),
                "aligned_new_computed_tokens": int(
                    aligned_new_computed_tokens),
                "src_block_idx": int(src_block_idx),
                "dest_block_idx": int(dest_block_idx),
                "accept_token_bias": int(accept_token_bias),
                "block_ids_tail": [
                    int(x) for x in req_state.block_ids[mamba_group_ids[0]][
                        max(0, len(req_state.block_ids[mamba_group_ids[0]]) - 6):
                    ]
                ],
            })
            collect_mamba_copy_meta(
                copy_bufs,
                kv_cache_config,
                mamba_state_copy_funcs,
                mamba_group_ids,
                src_block_idx,
                dest_block_idx,
                accept_token_bias,
                req_state,
                forward_context,
            )
            if src_block_idx == dest_block_idx:
                num_accepted_tokens_cpu[i] = 1
                _xpu_mamba_copy_trace({
                    "stage": "postprocess_reset_accepted",
                    "req_id": req_id,
                    "input_batch_index": int(i),
                    "num_accepted_tokens_cpu": int(
                        num_accepted_tokens_cpu[i]),
                })
    do_mamba_copy_block(copy_bufs)


def postprocess_mamba_non_align_spec(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig,
    input_batch: GPUInputBatch,
    requests: dict[str, CachedRequestState],
    forward_context: dict[str, Any],
    mamba_state_copy_funcs: tuple[MambaStateCopyFunc, ...],
    copy_bufs: MambaCopyBuffers,
) -> None:
    """Commit accepted speculative GDN/Mamba state in non-align mode.

    In ``mamba_cache_mode=none`` the block table already exposes the running
    state block followed by speculative state blocks. The GDN verifier mutates
    those speculative columns during the packed target forward, but unlike
    align mode there is no post-sampler copy. This opt-in helper copies the
    sampler-selected accepted boundary back to the running state block after
    the accepted count is known.
    """
    scheduled_spec_decode_tokens_dict = scheduler_output.scheduled_spec_decode_tokens
    if not scheduled_spec_decode_tokens_dict:
        return

    mamba_group_ids = copy_bufs.mamba_group_ids
    if not mamba_group_ids:
        return

    zero_accept_uses_backup_state = (
        os.environ.get(
            "VLLM_XPU_GDN_NONSPEC_POSTPROCESS_ZERO_ACCEPT_BACKUP", "")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    )
    copy_full_accept_state = (
        os.environ.get(
            "VLLM_XPU_GDN_NONSPEC_POSTPROCESS_FULL_ACCEPT", "1")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    )
    native_exact_state_offset_plus_one = (
        os.environ.get(
            "VLLM_XPU_GDN_NATIVE_SPEC_PREFILL_EXACT_STATE_OFFSET_PLUS_ONE", "")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    )
    trace_backup = (
        os.environ.get("VLLM_XPU_GDN_NONSPEC_POSTPROCESS_TRACE", "")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    )

    copy_bufs.offset = 0
    num_accepted_tokens_cpu = input_batch.num_accepted_tokens_cpu
    for i, req_id in enumerate(input_batch.req_ids):
        scheduled_spec_ids = scheduled_spec_decode_tokens_dict.get(req_id)
        if not scheduled_spec_ids:
            continue
        req_state = requests.get(req_id)
        if req_state is None:
            continue

        num_draft_tokens = len(scheduled_spec_ids)
        if num_draft_tokens <= 0:
            continue
        try:
            accepted_count = int(num_accepted_tokens_cpu[i])
        except Exception:
            accepted_count = 1

        source_block_idx = (
            accepted_count if native_exact_state_offset_plus_one
            else accepted_count - 1)
        if accepted_count <= 0:
            if not zero_accept_uses_backup_state:
                _xpu_mamba_copy_trace({
                    "stage": "non_align_postprocess_skip_zero_accept",
                    "req_id": req_id,
                    "input_batch_index": int(i),
                    "num_draft_tokens": int(num_draft_tokens),
                    "num_accepted_tokens_cpu": int(accepted_count),
                })
                continue
            source_block_idx = (
                0 if native_exact_state_offset_plus_one else num_draft_tokens)
        elif source_block_idx <= 0:
            _xpu_mamba_copy_trace({
                "stage": "non_align_postprocess_skip_no_accepted_draft",
                "req_id": req_id,
                "input_batch_index": int(i),
                "num_draft_tokens": int(num_draft_tokens),
                "num_accepted_tokens_cpu": int(accepted_count),
                "source_block_idx": int(source_block_idx),
            })
            continue
        elif accepted_count >= num_draft_tokens and not copy_full_accept_state:
            _xpu_mamba_copy_trace({
                "stage": "non_align_postprocess_skip_full_accept",
                "req_id": req_id,
                "input_batch_index": int(i),
                "num_draft_tokens": int(num_draft_tokens),
                "num_accepted_tokens_cpu": int(accepted_count),
            })
            continue

        first_group_block_ids = req_state.block_ids[mamba_group_ids[0]]
        max_source_block_idx = min(
            num_draft_tokens,
            len(first_group_block_ids) - 1,
        )
        if max_source_block_idx <= 0:
            _xpu_mamba_copy_trace({
                "stage": "non_align_postprocess_skip_no_source",
                "req_id": req_id,
                "input_batch_index": int(i),
                "num_draft_tokens": int(num_draft_tokens),
                "num_accepted_tokens_cpu": int(accepted_count),
                "block_count": int(len(first_group_block_ids)),
            })
            continue

        source_block_idx = max(0, min(source_block_idx, max_source_block_idx))
        dest_block_idx = 0
        _xpu_mamba_copy_trace({
            "stage": "non_align_postprocess_req",
            "req_id": req_id,
            "input_batch_index": int(i),
            "num_draft_tokens": int(num_draft_tokens),
            "num_accepted_tokens_cpu": int(accepted_count),
            "source_block_idx": int(source_block_idx),
            "dest_block_idx": int(dest_block_idx),
            "block_ids_tail": [
                int(x) for x in first_group_block_ids[
                    max(0, len(first_group_block_ids) - 10):
                ]
            ],
            "copy_full_accept_state": bool(copy_full_accept_state),
            "native_exact_state_offset_plus_one": bool(
                native_exact_state_offset_plus_one),
            "trace_backup": bool(trace_backup),
        })
        collect_mamba_copy_meta(
            copy_bufs,
            kv_cache_config,
            mamba_state_copy_funcs,
            mamba_group_ids,
            source_block_idx,
            dest_block_idx,
            0,
            req_state,
            forward_context,
        )
        num_accepted_tokens_cpu[i] = 1

    do_mamba_copy_block(copy_bufs)
