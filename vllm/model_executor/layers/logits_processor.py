# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A layer that compute logits from hidden_stats."""

import os

import torch
import torch.distributed as dist

from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.platforms import current_platform
from vllm.utils.xpu_decode_timing import timed_region
from vllm.utils.xpu_finite_trace import trace_tensor

logger = init_logger(__name__)


def _xpu_logits_sync_debug_stage(stage: str) -> None:
    stages = {
        item.strip()
        for item in os.environ.get("VLLM_XPU_LOGITS_SYNC_DEBUG_STAGES", "").split(",")
        if item.strip()
    }
    if "*" not in stages and stage not in stages:
        return
    logger.info("XPU logits sync debug stage begin: %s", stage)
    try:
        torch.xpu.synchronize()
    except Exception as exc:
        raise RuntimeError(f"XPU logits sync failed at {stage}") from exc
    logger.info("XPU logits sync debug stage end: %s", stage)


# --8<-- [start:logits_processor]
@PluggableLayer.register("logits_processor")
class LogitsProcessor(PluggableLayer):
    """Process logits and apply logits processors from sampling metadata.

    This layer does the following:
    1. Gather logits from model hidden_states.
    2. Scale logits if needed.
    3. Apply logits processors (if any).
    """

    # --8<-- [end:logits_processor]

    def __init__(
        self,
        vocab_size: int,
        org_vocab_size: int | None = None,
        scale: float = 1.0,
        logits_as_input: bool = False,
        soft_cap: float | None = None,
    ) -> None:
        """
        Args:
            scale: A scaling factor to apply to the logits.
        """
        super().__init__()
        self.scale = scale
        self.vocab_size = vocab_size
        # Whether the input is logits (default is hidden states).
        self.logits_as_input = logits_as_input
        # original vocabulary size (without LoRA).
        self.org_vocab_size = org_vocab_size or vocab_size
        # Soft cap the logits. Used in Gemma 2.
        self.soft_cap = soft_cap
        # Whether to use gather or all-gather to gather the logits.
        self.use_all_gather = current_platform.use_all_gather()

    def forward(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.logits_as_input:
            logits = hidden_states
        else:
            # Get the logits for the next tokens.
            logits = self._get_logits(hidden_states, lm_head, embedding_bias)
        if logits is not None:
            if self.soft_cap is not None:
                logits = logits / self.soft_cap
                logits = torch.tanh(logits)
                logits = logits * self.soft_cap

            if self.scale != 1.0:
                logits *= self.scale
            if (
                os.environ.get("VLLM_XPU_SANITIZE_LOGITS_NAN", "0") == "1"
                and logits.device.type == "xpu"
            ):
                # Diagnostic guard for XPU decode graph replay corruption:
                # NaN logits can win sampling even when finite logits still
                # contain the correct argmax. Treat invalid logits as masked.
                logits = torch.nan_to_num(
                    logits,
                    nan=-float("inf"),
                    posinf=torch.finfo(logits.dtype).max,
                    neginf=-float("inf"),
                )
        return logits

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """gather/all-gather the logits tensor across model parallel group."""
        if (
            os.environ.get("VLLM_XPU_GATHER_LOGITS_FP32", "0") == "1"
            and logits.device.type == "xpu"
            and logits.dtype != torch.float32
        ):
            logits = logits.float()
        if self.use_all_gather:
            # Gather is not supported for some devices such as TPUs.
            # Use all-gather instead.
            # NOTE(woosuk): Here, the outputs of every device should not be None
            # because XLA requires strict SPMD among all devices. Every device
            # should execute the same operations after gathering the logits.
            chunk_size = int(os.environ.get("VLLM_XPU_LOGITS_CHUNKED_GATHER", "0"))
            if (
                chunk_size > 0
                and logits.device.type == "xpu"
                and logits.dim() >= 2
                and logits.shape[-1] > chunk_size
            ):
                tp_size = get_tensor_model_parallel_world_size()
                gathered_chunks = []
                for chunk in torch.split(logits, chunk_size, dim=-1):
                    gathered = tensor_model_parallel_all_gather(chunk)
                    gathered = gathered.reshape(
                        *logits.shape[:-1], tp_size, chunk.shape[-1]
                    )
                    gathered_chunks.append(gathered)
                logits = torch.cat(gathered_chunks, dim=-1)
                logits = logits.reshape(*logits.shape[:-2], tp_size * logits.shape[-1])
                return logits
            logits = tensor_model_parallel_all_gather(logits)
        else:
            # None may be returned for rank > 0
            logits = tensor_model_parallel_gather(logits)
        return logits

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # Get the logits for the next tokens.
        trace_tensor("logits_processor.hidden_states", hidden_states)
        with timed_region("logits.local_argmax_lm_head"):
            logits = lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )
        trace_tensor("logits_processor.local_logits", logits)

        # Gather logits for TP
        logits = self._gather_logits(logits)
        trace_tensor("logits_processor.gathered_logits", logits)

        # Remove paddings in vocab (if any).
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
            trace_tensor("logits_processor.trimmed_logits", logits)
        return logits

    def get_top_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Vocab-parallel argmax without all-gathering full logits.

        Each TP rank computes local argmax, then only the (value, index) pairs
        are gathered and reduced. Communication: O(batch * 2 * tp_size) vs
        O(batch * vocab_size).
        """
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local argmax reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )
        tp_size = get_tensor_model_parallel_world_size()
        _xpu_logits_sync_debug_stage("before_local_argmax_lm_head")
        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
        trace_tensor("logits_processor.local_argmax_logits", logits)
        _xpu_logits_sync_debug_stage("after_local_argmax_lm_head")
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits = logits * self.scale

        if (
            os.environ.get("VLLM_XPU_SANITIZE_LOGITS_NAN", "0") == "1"
            and logits.device.type == "xpu"
        ):
            logits = torch.nan_to_num(
                logits,
                nan=-float("inf"),
                posinf=torch.finfo(logits.dtype).max,
                neginf=-float("inf"),
            )
        _xpu_logits_sync_debug_stage("after_local_argmax_transform")

        # Mask out padding entries beyond org_vocab_size on this shard.
        num_pad = lm_head.shard_indices.num_org_vocab_padding
        if num_pad > 0:
            logits[..., -num_pad:] = -float("inf")
        _xpu_logits_sync_debug_stage("after_local_argmax_padding")

        if (
            os.environ.get("VLLM_XPU_LOCAL_ARGMAX_CPU_REDUCE", "0") == "1"
            and logits.device.type == "xpu"
        ):
            with timed_region("logits.local_argmax_cpu_reduce"):
                _xpu_logits_sync_debug_stage("before_local_argmax_cpu_copy")
                local_logits_cpu = logits.detach().float().cpu()
                _xpu_logits_sync_debug_stage("after_local_argmax_cpu_copy")
                local_max_vals_cpu, local_max_indices_cpu = local_logits_cpu.max(
                    dim=-1
                )
                vocab_start = lm_head.shard_indices.org_vocab_start_index
                global_indices_cpu = local_max_indices_cpu.to(torch.int64) + vocab_start
                local_vals = local_max_vals_cpu.reshape(-1).tolist()
                local_indices = global_indices_cpu.reshape(-1).tolist()
                local_obj = [
                    (float(value), int(index))
                    for value, index in zip(local_vals, local_indices, strict=True)
                ]
                gathered_obj: list[list[tuple[float, int]] | None] = [None] * tp_size
                dist.all_gather_object(
                    gathered_obj, local_obj, group=get_tp_group().cpu_group
                )
                top_tokens: list[int] = []
                for batch_idx in range(len(local_obj)):
                    best_value = None
                    best_token = 0
                    for rank_obj in gathered_obj:
                        if rank_obj is None:
                            continue
                        value, token = rank_obj[batch_idx]
                        if best_value is None or value > best_value:
                            best_value = value
                            best_token = token
                    top_tokens.append(best_token)
                result = torch.tensor(
                    top_tokens, dtype=torch.int64, device=hidden_states.device
                )
            trace_tensor(
                "logits_processor.local_argmax_cpu_reduce_top_tokens",
                result,
            )
            return result

        with timed_region("logits.local_argmax_local_max"):
            local_max_vals, local_max_indices = logits.max(dim=-1)

        # Convert shard-local indices to global vocab indices.
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        global_indices = local_max_indices + vocab_start

        if tp_size == 1:
            return global_indices

        if os.environ.get("VLLM_XPU_LOCAL_ARGMAX_ALLREDUCE", "0") == "1":
            with timed_region("logits.local_argmax_allreduce_values"):
                global_max_vals = local_max_vals.float().clone()
                dist.all_reduce(
                    global_max_vals,
                    op=dist.ReduceOp.MAX,
                    group=get_tp_group().device_group,
                )
            # Ties are not expected for the quality gates or random benchmark
            # path; exact gates must pass before this mode is promoted.
            with timed_region("logits.local_argmax_allreduce_indices"):
                local_winner_indices = torch.where(
                    local_max_vals.float() == global_max_vals,
                    global_indices.float(),
                    torch.full_like(global_indices, -1, dtype=torch.float32),
                )
                dist.all_reduce(
                    local_winner_indices,
                    op=dist.ReduceOp.MAX,
                    group=get_tp_group().device_group,
                )
            top_tokens = local_winner_indices.to(torch.int64)
            trace_tensor("logits_processor.local_argmax_allreduce_top_tokens", top_tokens)
            return top_tokens

        if os.environ.get("VLLM_XPU_LOCAL_ARGMAX_PACKED_ALLREDUCE", "0") == "1":
            with timed_region("logits.local_argmax_packed_key"):
                value_bits = local_max_vals.float().view(torch.int32).to(torch.int64)
                value_bits = value_bits & 0xFFFFFFFF
                ordered_bits = torch.where(
                    (value_bits & 0x80000000) != 0,
                    (~value_bits) & 0xFFFFFFFF,
                    value_bits ^ 0x80000000,
                )
                signed_value_key = ordered_bits - 0x80000000
                # Match torch.argmax tie behavior by preferring lower token ids.
                tie_key = (0xFFFFFFFF - global_indices.to(torch.int64)) & 0xFFFFFFFF
                packed = (signed_value_key << 32) | tie_key
            with timed_region("logits.local_argmax_packed_allreduce"):
                dist.all_reduce(
                    packed,
                    op=dist.ReduceOp.MAX,
                    group=get_tp_group().device_group,
                )
            with timed_region("logits.local_argmax_packed_unpack"):
                top_tokens = (0xFFFFFFFF - (packed & 0xFFFFFFFF)).to(torch.int64)
            trace_tensor("logits_processor.local_argmax_packed_top_tokens", top_tokens)
            return top_tokens

        if (
            os.environ.get("VLLM_XPU_LOCAL_ARGMAX_PACKED_GATHER", "0") == "1"
            and logits.device.type == "xpu"
        ):
            with timed_region("logits.local_argmax_packed_gather_key"):
                value_bits = local_max_vals.float().view(torch.int32).to(torch.int64)
                value_bits = value_bits & 0xFFFFFFFF
                ordered_bits = torch.where(
                    (value_bits & 0x80000000) != 0,
                    (~value_bits) & 0xFFFFFFFF,
                    value_bits ^ 0x80000000,
                )
                signed_value_key = ordered_bits - 0x80000000
                # Match torch.argmax tie behavior by preferring lower token ids.
                tie_key = (0xFFFFFFFF - global_indices.to(torch.int64)) & 0xFFFFFFFF
                packed = ((signed_value_key << 32) | tie_key).contiguous()
            with timed_region("logits.local_argmax_packed_gather_collective"):
                gathered = torch.empty(
                    (tp_size,) + tuple(packed.shape),
                    dtype=packed.dtype,
                    device=packed.device,
                )
                dist.all_gather_into_tensor(
                    gathered, packed, group=get_tp_group().device_group
                )
            with timed_region("logits.local_argmax_packed_gather_reduce"):
                top_packed = gathered.max(dim=0).values
                top_tokens = (0xFFFFFFFF - (top_packed & 0xFFFFFFFF)).to(torch.int64)
            trace_tensor(
                "logits_processor.local_argmax_packed_gather_top_tokens",
                top_tokens,
            )
            return top_tokens

        if (
            os.environ.get("VLLM_XPU_LOCAL_ARGMAX_PAIR_REUSE", "0") == "1"
            and logits.device.type == "xpu"
        ):
            with timed_region("logits.local_argmax_pair_reuse_fill"):
                pair_shape = tuple(local_max_vals.shape) + (2,)
                cache_key = (str(logits.device), torch.float32, pair_shape)
                cached = getattr(self, "_xpu_local_argmax_pair_reuse_cache", None)
                if cached is None or cached[0] != cache_key:
                    local_pair = torch.empty(
                        pair_shape, dtype=torch.float32, device=logits.device
                    )
                    gathered = torch.empty(
                        (tp_size,) + pair_shape,
                        dtype=torch.float32,
                        device=logits.device,
                    )
                    self._xpu_local_argmax_pair_reuse_cache = (
                        cache_key,
                        local_pair,
                        gathered,
                    )
                else:
                    local_pair = cached[1]
                    gathered = cached[2]
                local_pair[..., 0].copy_(local_max_vals.float())
                local_pair[..., 1].copy_(global_indices.float())
            trace_tensor("logits_processor.local_argmax_pair_reuse_pair", local_pair)
            with timed_region("logits.local_argmax_pair_reuse_collective"):
                dist.all_gather_into_tensor(
                    gathered, local_pair, group=get_tp_group().device_group
                )
            trace_tensor(
                "logits_processor.local_argmax_pair_reuse_gathered",
                gathered,
            )
            with timed_region("logits.local_argmax_pair_reuse_reduce"):
                gathered_view = gathered.movedim(0, 1)
                max_rank_idx = gathered_view[:, :, 0].argmax(dim=-1, keepdim=True)
                top_tokens = gathered_view[:, :, 1].gather(
                    dim=-1, index=max_rank_idx
                )
                top_tokens = top_tokens.squeeze(-1).to(torch.int64)
            trace_tensor(
                "logits_processor.local_argmax_pair_reuse_top_tokens",
                top_tokens,
            )
            return top_tokens

        # All-gather (value, index) pairs, then reduce to global argmax.
        # Use float32 to avoid bf16 precision loss on large vocab indices.
        with timed_region("logits.local_argmax_pair_stack"):
            local_pair = torch.stack(
                [local_max_vals.float(), global_indices.float()], dim=-1
            )
        trace_tensor("logits_processor.local_argmax_pair", local_pair)
        if os.environ.get("VLLM_XPU_LOCAL_ARGMAX_CPU_GATHER", "0") == "1":
            if local_pair.device.type == "xpu":
                torch.xpu.synchronize()
            local_vals = local_max_vals.detach().float().cpu().tolist()
            local_indices = global_indices.detach().to(torch.int64).cpu().tolist()
            local_obj = [
                (float(value), int(index))
                for value, index in zip(local_vals, local_indices, strict=True)
            ]
            gathered_obj: list[list[tuple[float, int]] | None] = [None] * tp_size
            torch.distributed.all_gather_object(
                gathered_obj, local_obj, group=get_tp_group().cpu_group
            )
            top_tokens: list[int] = []
            for batch_idx in range(hidden_states.shape[0]):
                best_value = None
                best_token = 0
                for rank_obj in gathered_obj:
                    if rank_obj is None:
                        continue
                    value, token = rank_obj[batch_idx]
                    if best_value is None or value > best_value:
                        best_value = value
                        best_token = token
                top_tokens.append(best_token)
            result = torch.tensor(
                top_tokens, dtype=torch.int64, device=hidden_states.device
            )
            trace_tensor("logits_processor.local_argmax_cpu_top_tokens", result)
            return result
        if (
            os.environ.get("VLLM_XPU_LOCAL_ARGMAX_GATHER_BROADCAST", "0") == "1"
            and local_pair.device.type == "xpu"
        ):
            tp_group = get_tp_group()
            root_rank = tp_group.ranks[0]
            is_root = tp_group.rank == root_rank
            with timed_region("logits.local_argmax_pair_gather"):
                gather_list = (
                    [
                        torch.empty_like(local_pair)
                        for _ in range(tp_group.world_size)
                    ]
                    if is_root
                    else None
                )
                dist.gather(
                    local_pair.contiguous(),
                    gather_list=gather_list,
                    dst=root_rank,
                    group=tp_group.device_group,
                )
            top_tokens_i32 = torch.empty(
                (hidden_states.shape[0],),
                dtype=torch.int32,
                device=hidden_states.device,
            )
            if is_root:
                assert gather_list is not None
                with timed_region("logits.local_argmax_gather_root_reduce"):
                    gathered = torch.stack(gather_list, dim=0).movedim(0, 1)
                    max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
                    top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
                    top_tokens_i32.copy_(top_tokens.squeeze(-1).to(torch.int32))
            with timed_region("logits.local_argmax_broadcast_token"):
                dist.broadcast(top_tokens_i32, src=root_rank, group=tp_group.device_group)
            top_tokens = top_tokens_i32.to(torch.int64)
            trace_tensor(
                "logits_processor.local_argmax_gather_broadcast_top_tokens",
                top_tokens,
            )
            return top_tokens
        if (
            os.environ.get("VLLM_XPU_LOCAL_ARGMAX_DIRECT_GATHER_REUSE", "0") == "1"
            and local_pair.device.type == "xpu"
        ):
            with timed_region("logits.local_argmax_pair_direct_gather_reuse"):
                input_pair = local_pair.contiguous()
                gathered_shape = (tp_size,) + tuple(input_pair.shape)
                cache_key = (
                    str(input_pair.device),
                    input_pair.dtype,
                    gathered_shape,
                )
                cached = getattr(
                    self, "_xpu_local_argmax_direct_gather_reuse_cache", None
                )
                if cached is None or cached[0] != cache_key:
                    gathered = torch.empty(
                        gathered_shape,
                        dtype=input_pair.dtype,
                        device=input_pair.device,
                    )
                    self._xpu_local_argmax_direct_gather_reuse_cache = (
                        cache_key,
                        gathered,
                    )
                else:
                    gathered = cached[1]
                dist.all_gather_into_tensor(
                    gathered, input_pair, group=get_tp_group().device_group
                )
            trace_tensor(
                "logits_processor.local_argmax_direct_gather_reuse_gathered",
                gathered,
            )
            with timed_region("logits.local_argmax_direct_gather_reuse_reduce"):
                gathered_view = gathered.movedim(0, 1)
                max_rank_idx = gathered_view[:, :, 0].argmax(dim=-1, keepdim=True)
                top_tokens = gathered_view[:, :, 1].gather(
                    dim=-1, index=max_rank_idx
                )
                top_tokens = top_tokens.squeeze(-1).to(torch.int64)
            trace_tensor(
                "logits_processor.local_argmax_direct_gather_reuse_top_tokens",
                top_tokens,
            )
            return top_tokens
        if (
            os.environ.get("VLLM_XPU_LOCAL_ARGMAX_DIRECT_GATHER", "0") == "1"
            and local_pair.device.type == "xpu"
        ):
            with timed_region("logits.local_argmax_pair_direct_gather"):
                gathered = torch.empty(
                    (tp_size,) + tuple(local_pair.shape),
                    dtype=local_pair.dtype,
                    device=local_pair.device,
                )
                dist.all_gather_into_tensor(
                    gathered, local_pair.contiguous(), group=get_tp_group().device_group
                )
                gathered = gathered.movedim(0, 1).contiguous()
            trace_tensor("logits_processor.local_argmax_direct_gathered", gathered)
            with timed_region("logits.local_argmax_direct_reduce"):
                max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
                top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
                top_tokens = top_tokens.squeeze(-1).to(torch.int64)
            trace_tensor("logits_processor.local_argmax_direct_top_tokens", top_tokens)
            return top_tokens
        # [batch, 2] -> [batch, 2 * tp_size]
        with timed_region("logits.local_argmax_pair_all_gather"):
            gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        trace_tensor("logits_processor.local_argmax_gathered", gathered)
        if (
            os.environ.get("VLLM_XPU_LOCAL_ARGMAX_XPU_REDUCE", "0") == "1"
            and gathered.device.type == "xpu"
        ):
            with timed_region("logits.local_argmax_xpu_reduce"):
                reducer = getattr(self, "_xpu_local_argmax_reduce_flat_pairs", None)
                if reducer is None:
                    import minimax_pair_argmax_xpu

                    reducer = minimax_pair_argmax_xpu.reduce_flat_pairs
                    self._xpu_local_argmax_reduce_flat_pairs = reducer
                top_tokens = reducer(gathered.contiguous(), tp_size)
            trace_tensor("logits_processor.local_argmax_xpu_reduce_top_tokens", top_tokens)
            return top_tokens
        # [batch, tp_size, 2] where [:, :, 0]=values, [:, :, 1]=indices
        with timed_region("logits.local_argmax_reduce"):
            gathered = gathered.view(hidden_states.shape[0], tp_size, 2)
            max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
            top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
            top_tokens = top_tokens.squeeze(-1).to(torch.int64)
        trace_tensor("logits_processor.local_argmax_top_tokens", top_tokens)
        return top_tokens

    def get_hot_vocab_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        hot_token_ids: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Approximate greedy IDs over a fixed hot vocabulary.

        This is intended only for speculative draft generation, where proposal
        quality affects speed but not final correctness. Target verification
        must still use the full target vocabulary.
        """
        if embedding_bias is not None:
            raise ValueError("hot-vocab draft head does not support bias")
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size != 1:
            raise ValueError("hot-vocab draft head currently supports TP1 only")
        if self.soft_cap is not None:
            raise ValueError("hot-vocab draft head does not support soft cap")
        if hot_token_ids.device != hidden_states.device:
            hot_token_ids = hot_token_ids.to(hidden_states.device)
        hot_token_ids = hot_token_ids.to(torch.long).contiguous()

        cached_ids = getattr(lm_head, "_xpu_draft_hot_vocab_token_ids", None)
        cached_weight = getattr(lm_head, "_xpu_draft_hot_vocab_weight", None)
        if (
            cached_ids is None
            or cached_weight is None
            or cached_ids.device != hot_token_ids.device
            or cached_ids.shape != hot_token_ids.shape
            or not torch.equal(cached_ids, hot_token_ids)
        ):
            if hot_token_ids.numel() == 0:
                raise ValueError("hot-vocab draft head got an empty vocabulary")
            if int(hot_token_ids.min().item()) < 0:
                raise ValueError("hot-vocab token IDs must be non-negative")
            if int(hot_token_ids.max().item()) >= lm_head.weight.shape[0]:
                raise ValueError(
                    "hot-vocab token ID exceeds local TP1 lm_head rows")
            with torch.no_grad():
                cached_ids = hot_token_ids.clone()
                cached_weight = lm_head.weight.index_select(0, cached_ids)
                cached_weight = cached_weight.contiguous()
            for name, tensor in (
                ("_xpu_draft_hot_vocab_token_ids", cached_ids),
                ("_xpu_draft_hot_vocab_weight", cached_weight),
            ):
                if name in lm_head._buffers:
                    lm_head._buffers[name] = tensor
                else:
                    lm_head.register_buffer(name, tensor, persistent=False)
            logger.info(
                "Prepared XPU draft hot-vocab head: rows=%d hidden=%d dtype=%s",
                cached_weight.shape[0],
                cached_weight.shape[1],
                cached_weight.dtype,
            )

        with timed_region("logits.hot_vocab_lm_head"):
            logits = torch.nn.functional.linear(hidden_states, cached_weight)
        if self.scale != 1.0:
            logits = logits * self.scale
        with timed_region("logits.hot_vocab_argmax"):
            hot_indices = logits.argmax(dim=-1)
        return cached_ids[hot_indices]

    def extra_repr(self) -> str:
        s = f"vocab_size={self.vocab_size}"
        s += f", org_vocab_size={self.org_vocab_size}"
        s += f", scale={self.scale}, logits_as_input={self.logits_as_input}"
        return s
