# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import heapq
import os
from copy import copy
from dataclasses import replace
from typing import Any

import torch
from typing_extensions import override

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.triton_utils import triton
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
from vllm.v1.kv_cache_interface import KVCacheConfig, UniformTypeKVCacheSpecs
from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
from vllm.v1.spec_decode.utils import (
    PADDING_SLOT_ID,
    copy_and_expand_dflash_inputs_kernel,
)
from vllm.v1.worker.utils import AttentionGroup
from vllm.utils.xpu_decode_timing import timed_region

logger = init_logger(__name__)


class DFlashProposer(SpecDecodeBaseProposer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        runner=None,
    ):
        assert vllm_config.speculative_config is not None
        assert vllm_config.speculative_config.method == "dflash"
        super().__init__(
            vllm_config=vllm_config,
            device=device,
            pass_hidden_states_to_model=True,
            runner=runner,
        )

        # Only next_token_ids and mask tokens are query tokens, all other context is K/V
        self.max_query_tokens = self.max_batch_size * (1 + self.num_speculative_tokens)
        # Positions covers both context states + query states
        self.max_positions = self.max_num_tokens + self.max_query_tokens

        # Separate context buffers to keep query buffer addresses stable for CUDA graphs
        self._context_slot_mapping_buffer = torch.zeros(
            self.max_num_tokens,
            dtype=torch.int64,
            device=device,
        )
        self._slot_mapping_buffer = torch.zeros(
            self.max_query_tokens,
            dtype=torch.int64,
            device=device,
        )
        self._context_positions_buffer = torch.zeros(
            self.max_num_tokens,
            dtype=torch.int64,
            device=device,
        )
        self.positions = torch.zeros(
            self.max_query_tokens,
            dtype=torch.int64,
            device=device,
        )

        self.arange = torch.arange(
            self.max_positions + 1, device=device, dtype=torch.int32
        )

        # For DFlash we use the input embeddings to embed the mask token
        self.parallel_drafting_hidden_state_tensor = None
        self.draft_kv_cache_gids: list[int] = []
        self.draft_layer_to_kv_cache_gid: dict[str, int] = {}
        self._context_slot_mapping_buffers_by_gid: dict[int, torch.Tensor] = {}
        self._slot_mapping_buffers_by_gid: dict[int, torch.Tensor] = {}
        self._last_ddtree_parents: list[list[int]] | None = None
        self._last_ddtree_depths: list[list[int]] | None = None
        self._xpu_rebuild_context_hidden: torch.Tensor | None = None
        self._xpu_rebuild_context_positions: torch.Tensor | None = None

    def _xpu_maybe_rebuild_full_context(
        self,
        target_hidden_states: torch.Tensor,
        target_positions: torch.Tensor,
        cad: CommonAttentionMetadata,
        num_rejected_tokens_gpu: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, CommonAttentionMetadata]:
        """Diagnostic-only full DFlash context-K/V reconstruction.

        The production path incrementally inserts accepted target hidden rows.
        This slow single-request oracle retains every canonical row and rebuilds
        all draft context K/V each step, isolating incremental cache bugs from
        target-hidden numerical drift.
        """

        if os.environ.get("VLLM_XPU_DFLASH_REBUILD_CONTEXT", "0") != "1":
            return target_hidden_states, target_positions, cad
        if cad.batch_size() != 1:
            raise NotImplementedError(
                "VLLM_XPU_DFLASH_REBUILD_CONTEXT supports one request"
            )

        num_rows = int(target_hidden_states.shape[0])
        if num_rejected_tokens_gpu is not None:
            num_rows -= int(num_rejected_tokens_gpu[0].item())
        num_rows = max(0, min(num_rows, int(target_hidden_states.shape[0])))
        position_source = (
            target_positions[0] if target_positions.dim() > 1 else target_positions
        )
        current_hidden = target_hidden_states[:num_rows].detach().clone()
        current_positions = position_source[:num_rows].detach().clone()
        reset = (
            self._xpu_rebuild_context_positions is None
            or (
                num_rows > 0
                and int(current_positions[0].item()) == 0
            )
        )
        if reset:
            self._xpu_rebuild_context_hidden = current_hidden
            self._xpu_rebuild_context_positions = current_positions
        elif num_rows:
            assert self._xpu_rebuild_context_hidden is not None
            assert self._xpu_rebuild_context_positions is not None
            self._xpu_rebuild_context_hidden = torch.cat(
                (self._xpu_rebuild_context_hidden, current_hidden), dim=0
            )
            self._xpu_rebuild_context_positions = torch.cat(
                (self._xpu_rebuild_context_positions, current_positions), dim=0
            )

        assert self._xpu_rebuild_context_hidden is not None
        assert self._xpu_rebuild_context_positions is not None
        rebuilt_hidden = self._xpu_rebuild_context_hidden
        rebuilt_positions = self._xpu_rebuild_context_positions
        context_len = int(rebuilt_hidden.shape[0])
        query_start_loc = cad.query_start_loc.new_tensor(
            [0, context_len], dtype=torch.int32
        )
        query_start_loc_cpu = torch.tensor([0, context_len], dtype=torch.int32)

        def rebuild_cad(source: CommonAttentionMetadata) -> CommonAttentionMetadata:
            result = copy(source)
            result.query_start_loc = query_start_loc
            result.query_start_loc_cpu = query_start_loc_cpu
            result.seq_lens = source.seq_lens.new_tensor(
                [context_len], dtype=torch.int32
            )
            result.seq_lens_cpu_upper_bound = context_len
            result.num_actual_tokens = context_len
            result.max_query_len = context_len
            result.max_seq_len = context_len
            return result

        rebuilt_cad = rebuild_cad(cad)
        cad_by_gid: dict[int, CommonAttentionMetadata] | None = getattr(
            cad, "_draft_common_attn_metadata_by_gid", None
        )
        if cad_by_gid:
            rebuilt_cad._draft_common_attn_metadata_by_gid = {  # type: ignore[attr-defined]
                gid: rebuild_cad(group_cad)
                for gid, group_cad in cad_by_gid.items()
            }
        return rebuilt_hidden, rebuilt_positions, rebuilt_cad

    @staticmethod
    def _build_ddtree_row(
        top_log_probs: list[list[float]],
        top_token_ids: list[list[int]],
        budget: int,
    ) -> tuple[list[int], list[int], list[int]]:
        """Build one best-first DDTree from per-position top-k marginals."""

        first_weight = float(top_log_probs[0][0])
        heap: list[tuple[float, tuple[int, ...], int, int, int, float]] = [
            (-first_weight, (0,), 0, 1, 0, first_weight)
        ]
        token_ids: list[int] = []
        depths: list[int] = [0]
        parents: list[int] = [-1]
        while heap and len(token_ids) < budget:
            _, ranks, parent, depth, rank, log_weight = heapq.heappop(heap)
            current = len(token_ids) + 1
            token_ids.append(int(top_token_ids[depth - 1][rank]))
            depths.append(depth)
            parents.append(parent)

            if rank + 1 < budget:
                sibling_ranks = ranks[:-1] + (rank + 1,)
                sibling_weight = (
                    log_weight
                    - float(top_log_probs[depth - 1][rank])
                    + float(top_log_probs[depth - 1][rank + 1])
                )
                heapq.heappush(
                    heap,
                    (
                        -sibling_weight,
                        sibling_ranks,
                        parent,
                        depth,
                        rank + 1,
                        sibling_weight,
                    ),
                )
            if depth < len(top_log_probs):
                child_ranks = ranks + (0,)
                child_weight = log_weight + float(top_log_probs[depth][0])
                heapq.heappush(
                    heap,
                    (-child_weight, child_ranks, current, depth + 1, 0, child_weight),
                )
        return token_ids, parents, depths

    def _ddtree_budget(self) -> int:
        raw = os.environ.get("VLLM_XPU_DFLASH_DDTREE_BUDGET", "0")
        try:
            budget = int(raw or "0")
        except ValueError as exc:
            raise ValueError(f"Invalid VLLM_XPU_DFLASH_DDTREE_BUDGET={raw!r}") from exc
        if budget < 0:
            raise ValueError("VLLM_XPU_DFLASH_DDTREE_BUDGET must be non-negative")
        if budget and budget != self.num_speculative_tokens:
            raise ValueError(
                "The first DDTree endpoint requires budget == "
                f"num_speculative_tokens, got {budget} and "
                f"{self.num_speculative_tokens}"
            )
        return budget

    @override
    def _sample_parallel_drafts(
        self,
        hidden_states: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        budget = self._ddtree_budget()
        if budget == 0:
            self._last_ddtree_parents = None
            self._last_ddtree_depths = None
            return super()._sample_parallel_drafts(hidden_states, batch_size)

        with torch.inference_mode():
            with timed_region("spec_decode.dflash_ddtree.compute_logits"):
                logits = self.model.compute_logits(hidden_states).view(
                    batch_size, self.num_speculative_tokens, -1
                )
            with torch.profiler.record_function("dflash_ddtree_topk"):
                with timed_region("spec_decode.dflash_ddtree.topk"):
                    top_values, top_ids = torch.topk(logits, budget, dim=-1)
                with timed_region("spec_decode.dflash_ddtree.logsumexp"):
                    log_normalizers = torch.logsumexp(logits.float(), dim=-1)
                    top_log_probs = (
                        top_values.float() - log_normalizers.unsqueeze(-1)
                    )
            with timed_region("spec_decode.dflash_ddtree.copy_to_cpu"):
                top_log_probs_cpu = top_log_probs.cpu().tolist()
                top_ids_cpu = top_ids.cpu().tolist()

        draft_rows: list[list[int]] = []
        parent_rows: list[list[int]] = []
        depth_rows: list[list[int]] = []
        force_chain = (
            os.environ.get("VLLM_XPU_DFLASH_DDTREE_FORCE_CHAIN", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        with timed_region("spec_decode.dflash_ddtree.build_tree_cpu"):
            for row in range(batch_size):
                if force_chain:
                    token_ids = [
                        int(top_ids_cpu[row][depth][0]) for depth in range(budget)
                    ]
                    parents = [-1, *range(budget)]
                    depths = list(range(budget + 1))
                else:
                    token_ids, parents, depths = self._build_ddtree_row(
                        top_log_probs_cpu[row], top_ids_cpu[row], budget
                    )
                if len(token_ids) != budget:
                    raise RuntimeError(
                        f"DDTree produced {len(token_ids)} nodes, expected {budget}"
                    )
                draft_rows.append(token_ids)
                parent_rows.append(parents)
                depth_rows.append(depths)
        self._last_ddtree_parents = parent_rows
        self._last_ddtree_depths = depth_rows
        with timed_region("spec_decode.dflash_ddtree.copy_to_device"):
            return torch.tensor(
                draft_rows, dtype=torch.int64, device=hidden_states.device
            )

    def take_last_ddtree_metadata(
        self,
    ) -> tuple[list[list[int]], list[list[int]]] | None:
        if self._last_ddtree_parents is None or self._last_ddtree_depths is None:
            return None
        result = (self._last_ddtree_parents, self._last_ddtree_depths)
        self._last_ddtree_parents = None
        self._last_ddtree_depths = None
        return result

    @override
    def _create_draft_vllm_config(self) -> VllmConfig:
        base = super()._create_draft_vllm_config()
        draft_compilation_config = replace(base.compilation_config)
        # Attention/GDN modules from both target and draft are registered in
        # this runtime lookup. dataclasses.replace() intentionally does not
        # copy init=False fields, so share the registry explicitly while
        # leaving mutable graph-mode settings independent.
        draft_compilation_config.static_forward_context = (
            base.compilation_config.static_forward_context
        )
        draft_config = replace(
            base,
            attention_config=replace(
                base.attention_config,
                use_non_causal=True,
            ),
            # Platform validation may downgrade the draft's FlashAttention
            # graph mode to PIECEWISE. Keep that mutation local to the draft;
            # otherwise the shallow VllmConfig copy also downgrades a target
            # verifier configured for FULL_DECODE_ONLY.
            compilation_config=draft_compilation_config,
        )
        self._dflash_runtime_vllm_config = draft_config
        return draft_config

    @override
    def _get_model(self):
        target_compilation_config = self.compilation_config
        target_cudagraph_mode = target_compilation_config.cudagraph_mode
        model = super()._get_model()
        draft_config = self._dflash_runtime_vllm_config
        if (
            os.environ.get("VLLM_XPU_DDTREE_FULL_GRAPH", "0") == "1"
            and target_compilation_config.cudagraph_mode != target_cudagraph_mode
        ):
            logger.warning(
                "DFlash draft loading changed the target cudagraph mode from "
                "%s to %s; restoring the target mode while retaining the "
                "draft's isolated %s mode",
                target_cudagraph_mode,
                target_compilation_config.cudagraph_mode,
                draft_config.compilation_config.cudagraph_mode,
            )
            target_compilation_config.cudagraph_mode = target_cudagraph_mode
        self.vllm_config = draft_config
        self.compilation_config = draft_config.compilation_config
        self.cudagraph_dispatcher = CudagraphDispatcher(draft_config)
        return model

    @override
    def _raise_if_multimodal(self):
        # Override to allow multimodal inputs since DFlash supports Qwen3.5 models
        # Support for multimodal inputs has not been tested.
        pass

    @override
    def set_inputs_first_pass(
        self,
        target_token_ids: torch.Tensor,
        next_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor | None,
        cad: CommonAttentionMetadata,
        num_rejected_tokens_gpu: torch.Tensor | None,
    ) -> tuple[int, torch.Tensor, CommonAttentionMetadata]:
        target_hidden_states, target_positions, cad = (
            self._xpu_maybe_rebuild_full_context(
                target_hidden_states,
                target_positions,
                cad,
                num_rejected_tokens_gpu,
            )
        )
        if os.environ.get("VLLM_XPU_DFLASH_REBUILD_CONTEXT", "0") == "1":
            num_rejected_tokens_gpu = None

        # DFlash cross-attention: context K/V from target hidden states,
        # Q from query embeddings (bonus + mask tokens).
        batch_size = cad.batch_size()
        # Hidden-state rows are the context source of truth. They normally
        # match target_token_ids, while the diagnostic rebuild path supplies
        # the full accumulated context and only current-step token IDs.
        num_context = target_hidden_states.shape[0]
        num_query_per_req = 1 + self.num_speculative_tokens
        num_query_total = batch_size * num_query_per_req

        # Store for build_model_inputs_first_pass to use
        self._dflash_num_context = num_context
        self._dflash_num_query_total = num_query_total

        # We don't need to copy into a buffer here since the context preprocessing
        # does not run in a CUDA graph
        self._dflash_hidden_states = target_hidden_states

        token_indices_to_sample = torch.empty(
            batch_size * self.num_speculative_tokens,
            dtype=torch.int32,
            device=self.device,
        )

        common_attn_metadata_by_gid: dict[int, CommonAttentionMetadata]
        common_attn_metadata_by_gid = getattr(
            cad, "_draft_common_attn_metadata_by_gid", None
        ) or {self.kv_cache_gid: cad}

        if not self.draft_kv_cache_gids:
            self.draft_kv_cache_gids = [self.kv_cache_gid]

        # Launch fused triton kernel for input_ids, positions, slot_mapping,
        # and token_indices_to_sample.  Mixed full/sliding DFlash needs the
        # same query/context tokens, but a different block table and slot
        # mapping per draft KV group.
        max_ctx_per_req = cad.max_query_len
        max_tokens_per_req = max_ctx_per_req + num_query_per_req
        BLOCK_SIZE = min(256, triton.next_power_of_2(max_tokens_per_req))
        num_blocks = triton.cdiv(max_tokens_per_req, BLOCK_SIZE)
        grid = (batch_size, num_blocks)

        has_num_rejected = num_rejected_tokens_gpu is not None
        new_common_attn_metadata_by_gid: dict[int, CommonAttentionMetadata] = {}
        for gid in self.draft_kv_cache_gids:
            group_cad = common_attn_metadata_by_gid.get(gid, cad)
            context_slot_buffer = self._context_slot_mapping_buffers_by_gid.get(
                gid, self._context_slot_mapping_buffer
            )
            query_slot_buffer = self._slot_mapping_buffers_by_gid.get(
                gid, self._slot_mapping_buffer
            )
            copy_and_expand_dflash_inputs_kernel[grid](
                # Inputs
                next_token_ids_ptr=next_token_ids,
                target_positions_ptr=target_positions,
                # Outputs
                out_input_ids_ptr=self.input_ids,
                out_context_positions_ptr=self._context_positions_buffer,
                out_query_positions_ptr=self.positions,
                out_context_slot_mapping_ptr=context_slot_buffer,
                out_query_slot_mapping_ptr=query_slot_buffer,
                out_token_indices_ptr=token_indices_to_sample,
                # Block table
                block_table_ptr=group_cad.block_table_tensor,
                block_table_stride=group_cad.block_table_tensor.stride(0),
                # Metadata
                query_start_loc_ptr=group_cad.query_start_loc,
                num_rejected_tokens_ptr=(
                    num_rejected_tokens_gpu if has_num_rejected else 0
                ),
                # Scalars
                parallel_drafting_token_id=self.parallel_drafting_token_id,
                block_size=self.block_size,
                num_query_per_req=num_query_per_req,
                num_speculative_tokens=self.num_speculative_tokens,
                total_input_tokens=num_context,
                BLOCK_SIZE=BLOCK_SIZE,
                HAS_NUM_REJECTED=has_num_rejected,
            )

            query_slot_mapping = query_slot_buffer[:num_query_total]
            new_common_attn_metadata_by_gid[gid] = CommonAttentionMetadata(
                query_start_loc=self.arange[: batch_size + 1] * num_query_per_req,
                seq_lens=(
                    group_cad.seq_lens - num_rejected_tokens_gpu
                    if has_num_rejected
                    else group_cad.seq_lens
                )
                + num_query_per_req,
                query_start_loc_cpu=(
                    torch.from_numpy(self.token_arange_np[: batch_size + 1]).clone()
                    * num_query_per_req
                ),
                _seq_lens_cpu=None,
                _num_computed_tokens_cpu=None,
                seq_lens_cpu_upper_bound=(
                    group_cad.seq_lens_cpu_upper_bound + num_query_per_req
                    if group_cad.seq_lens_cpu_upper_bound is not None
                    else None
                ),
                num_reqs=group_cad.num_reqs,
                num_actual_tokens=num_query_total,
                max_query_len=num_query_per_req,
                max_seq_len=group_cad.max_seq_len + num_query_per_req,
                block_table_tensor=group_cad.block_table_tensor,
                slot_mapping=query_slot_mapping,
                causal=False,  # Non-causal attention is required for DFlash
            )

        query_slot_mapping = self._slot_mapping_buffer[:num_query_total]
        new_query_start_loc = self.arange[: batch_size + 1] * num_query_per_req

        # In padded mode, cad.seq_lens includes rejected tokens. Subtract
        # them so attention only sees the valid prefix of context states.
        effective_seq_lens = cad.seq_lens
        if has_num_rejected:
            effective_seq_lens = effective_seq_lens - num_rejected_tokens_gpu

        # Skip num_rejected_tokens (GPU-only); overestimating is fine here.
        new_seq_lens_cpu_upper_bound = (
            cad.seq_lens_cpu_upper_bound + num_query_per_req
            if cad.seq_lens_cpu_upper_bound is not None
            else None
        )
        new_cad = CommonAttentionMetadata(
            query_start_loc=new_query_start_loc,
            seq_lens=effective_seq_lens + num_query_per_req,
            query_start_loc_cpu=(
                torch.from_numpy(self.token_arange_np[: batch_size + 1]).clone()
                * num_query_per_req
            ),
            _seq_lens_cpu=None,
            _num_computed_tokens_cpu=None,
            seq_lens_cpu_upper_bound=new_seq_lens_cpu_upper_bound,
            num_reqs=cad.num_reqs,
            num_actual_tokens=num_query_total,
            max_query_len=num_query_per_req,
            max_seq_len=cad.max_seq_len + num_query_per_req,
            block_table_tensor=cad.block_table_tensor,
            slot_mapping=query_slot_mapping,
            causal=False,  # Non-causal attention is required for DFlash
        )
        new_cad._draft_common_attn_metadata_by_gid = (  # type: ignore[attr-defined]
            new_common_attn_metadata_by_gid
        )

        return num_query_total, token_indices_to_sample, new_cad

    @override
    @torch.inference_mode()
    def dummy_run(
        self,
        num_tokens: int,
        use_cudagraphs: bool = True,
        is_graph_capturing: bool = False,
        slot_mappings: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """
        Key differences to default dummy_run:
        - Only one forward pass due to parallel drafting
        - DFlash uses context states as unpadded metadata, so hidden_states will
        use the unpadded num_tokens instead of num_input_tokens
        - max_query_tokens is quite small, DFlash only sees spec tokens as queries
        - Multimodal inputs are not currently supported
        """
        num_query_tokens = min(num_tokens, self.max_query_tokens)
        cudagraph_runtime_mode, num_input_tokens, num_tokens_across_dp = (
            self._determine_batch_execution_and_padding(
                num_query_tokens, use_cudagraphs=use_cudagraphs
            )
        )

        # Slot mapping sized to num_input_tokens (query only), matching
        # the K/V tensor size from the model forward.  Context KVs are
        # pre-inserted separately and don't flow through the model.
        if (
            self._draft_attn_layer_names
            and slot_mappings is not None
            and next(iter(self._draft_attn_layer_names)) in slot_mappings
        ):
            slot_mapping_dict = self._get_slot_mapping(num_input_tokens)
        else:
            slot_mapping_dict = slot_mappings or {}

        # Context and query positions use separate buffers; no copy needed.
        context_positions = self._context_positions_buffer[:num_tokens]
        # Context states will be passed directly to the precomputation without
        # going through the buffer, since no CUDA graph is used for the precomputation.
        # For the dummy run, we use the dummy buffer.
        context_states = self.hidden_states[:num_tokens]

        # Run the KV projection (GEMM + norms + RoPE) for memory profiling,
        self.model.precompute_and_store_context_kv(context_states, context_positions)
        with set_forward_context(
            None,
            self.vllm_config,
            num_tokens=num_input_tokens,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            slot_mapping=slot_mapping_dict,
        ):
            self.model(
                input_ids=self.input_ids[:num_input_tokens],
                positions=self._get_positions(num_input_tokens),
                inputs_embeds=None,
            )

    @override
    def build_model_inputs_first_pass(
        self,
        num_tokens: int,
        num_input_tokens: int,
        mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None,
    ) -> tuple[dict[str, Any], int]:
        # Context and query positions/slots were written to separate
        # buffers by the kernel — no copy needed.
        num_context = self._dflash_num_context

        # Pre-insert context KVs directly into cache
        context_slot_mapping: torch.Tensor | dict[str, torch.Tensor]
        if self.draft_layer_to_kv_cache_gid:
            context_slot_mapping = {
                layer_name: self._context_slot_mapping_buffers_by_gid[
                    self.draft_layer_to_kv_cache_gid[layer_name]
                ][:num_context]
                for layer_name in self._draft_attn_layer_names
            }
        else:
            context_slot_mapping = self._context_slot_mapping_buffer[:num_context]
        self.model.precompute_and_store_context_kv(
            self._dflash_hidden_states,  # Shape is already [num_context, hidden_size]
            self._context_positions_buffer[:num_context],
            context_slot_mapping,
        )
        return (
            dict(
                input_ids=self.input_ids[:num_input_tokens],
                positions=self._get_positions(num_input_tokens),
                inputs_embeds=None,
            ),
            num_input_tokens,
        )

    @override
    def _get_slot_mapping(
        self,
        num_tokens: int,
        slot_mapping: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if not self._slot_mapping_buffers_by_gid:
            return super()._get_slot_mapping(num_tokens, slot_mapping)

        actual = min(
            int(getattr(self, "_dflash_num_query_total", num_tokens)),
            num_tokens,
        )
        result: dict[str, torch.Tensor] = {}
        for layer_name in self._draft_attn_layer_names:
            gid = self.draft_layer_to_kv_cache_gid.get(layer_name, self.kv_cache_gid)
            buffer = self._slot_mapping_buffers_by_gid.get(
                gid, self._slot_mapping_buffer
            )
            if num_tokens > actual:
                buffer[actual:num_tokens].fill_(PADDING_SLOT_ID)
            result[layer_name] = buffer[:num_tokens]
        return result

    @override
    def build_per_group_and_layer_attn_metadata(
        self, cad: CommonAttentionMetadata, draft_index: int = 0
    ) -> tuple[list[object], dict[str, object]]:
        sliding_layer_names: set[str] = getattr(
            self.model, "sliding_attention_layer_names", set()
        )
        cad_by_gid: dict[int, CommonAttentionMetadata] | None = getattr(
            cad, "_draft_common_attn_metadata_by_gid", None
        )
        if not cad_by_gid:
            per_group, per_layer = super().build_per_group_and_layer_attn_metadata(
                cad, draft_index
            )
        else:
            per_group = []
            per_layer = {}
            for attn_group in self.draft_attn_groups:
                group_cad = cad_by_gid.get(attn_group.kv_cache_group_id, cad)
                attn_metadata = attn_group.get_metadata_builder().build_for_drafting(
                    common_attn_metadata=group_cad,
                    draft_index=draft_index,
                )
                per_group.append(attn_metadata)
                for layer_name in attn_group.layer_names:
                    per_layer[layer_name] = attn_metadata
                causal_layers = sliding_layer_names & set(attn_group.layer_names)
                if causal_layers:
                    causal_attn_metadata = (
                        attn_group.get_metadata_builder().build_for_drafting(
                            common_attn_metadata=group_cad.replace(causal=True),
                            draft_index=draft_index,
                        )
                    )
                    for layer_name in causal_layers:
                        per_layer[layer_name] = causal_attn_metadata
        for layer_name, attn_metadata in per_layer.items():
            expected_causal = layer_name in sliding_layer_names
            assert getattr(attn_metadata, "causal", None) is expected_causal, (
                f"Attention metadata for DFlash layer {layer_name} has "
                f"causal={getattr(attn_metadata, 'causal', None)!r}; expected "
                f"{expected_causal!r}. Sliding layers need causal SWA metadata, "
                "while full-attention DFlash layers remain non-causal."
            )
        return per_group, per_layer

    @override
    def _get_eagle3_use_aux_hidden_state_from_config(self):
        use_aux_hidden_state = True
        dflash_config = getattr(
            self.draft_model_config.hf_config, "dflash_config", None
        )
        if dflash_config is not None:
            use_aux_hidden_state = dflash_config.get("use_aux_hidden_state", True)
        return use_aux_hidden_state

    @override
    def initialize_attn_backend(
        self,
        kv_cache_config: KVCacheConfig,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        """Initialize DFlash draft attention metadata per KV cache group.

        DFlash mixed full/sliding attention can place draft layers in multiple
        KV cache groups.  The base EAGLE/MTP path intentionally assumes one
        group; DFlash needs per-group block tables and slot mappings because it
        writes context K/V directly before the parallel query pass.
        """
        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )

        self.draft_layer_to_kv_cache_gid = {}
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            for layer_name in self._draft_attn_layer_names & set(group.layer_names):
                self.draft_layer_to_kv_cache_gid[layer_name] = gid

        missing = self._draft_attn_layer_names - set(self.draft_layer_to_kv_cache_gid)
        if missing:
            raise ValueError(
                f"DFlash draft layers missing from KV cache groups: {sorted(missing)}"
            )

        self.draft_kv_cache_gids = sorted(
            set(self.draft_layer_to_kv_cache_gid.values())
        )
        if not self.draft_kv_cache_gids:
            return
        self.kv_cache_gid = self.draft_kv_cache_gids[0]

        attention_groups: dict[tuple[int, tuple[str, str], object], AttentionGroup] = {}
        block_sizes: set[int] = set()
        for layer_name in sorted(self._draft_attn_layer_names):
            gid = self.draft_layer_to_kv_cache_gid[layer_name]
            kv_cache_spec = kv_cache_config.kv_cache_groups[gid].kv_cache_spec
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                kv_cache_spec = kv_cache_spec.kv_cache_specs[layer_name]
            attn_backend = all_attn_layers[layer_name].get_attn_backend()
            backend_key = attn_backend.full_cls_name()
            group_key = (gid, backend_key, kv_cache_spec)
            if group_key not in attention_groups:
                kernel_block_size = (
                    kernel_block_sizes[gid]
                    if kernel_block_sizes is not None and gid < len(kernel_block_sizes)
                    else None
                )
                attn_group = AttentionGroup(
                    backend=attn_backend,
                    layer_names=[layer_name],
                    kv_cache_spec=kv_cache_spec,
                    kv_cache_group_id=gid,
                )
                attn_group.create_metadata_builders(
                    self.vllm_config,
                    self.device,
                    kernel_block_size=kernel_block_size,
                )
                attention_groups[group_key] = attn_group
                block_sizes.add(
                    attn_group.get_metadata_builder().kv_cache_spec.block_size
                )
            else:
                attention_groups[group_key].layer_names.append(layer_name)

        if len(block_sizes) != 1:
            raise ValueError(
                "DFlash mixed KV groups with different block sizes are not "
                f"supported by this first patch: {sorted(block_sizes)}"
            )

        self.draft_attn_groups = list(attention_groups.values())
        self.block_size = block_sizes.pop()

        self._context_slot_mapping_buffers_by_gid = {}
        self._slot_mapping_buffers_by_gid = {}
        for gid in self.draft_kv_cache_gids:
            if gid == self.kv_cache_gid:
                self._context_slot_mapping_buffers_by_gid[gid] = (
                    self._context_slot_mapping_buffer
                )
                self._slot_mapping_buffers_by_gid[gid] = self._slot_mapping_buffer
            else:
                self._context_slot_mapping_buffers_by_gid[gid] = torch.zeros(
                    self.max_num_tokens,
                    dtype=torch.int64,
                    device=self.device,
                )
                self._slot_mapping_buffers_by_gid[gid] = torch.zeros(
                    self.max_query_tokens,
                    dtype=torch.int64,
                    device=self.device,
                )

        set_layer_gid = getattr(self.model, "set_dflash_layer_to_kv_cache_gid", None)
        if set_layer_gid is not None:
            set_layer_gid(self.draft_layer_to_kv_cache_gid)

        logger.info(
            "Initialized DFlash draft attention over KV groups %s",
            self.draft_kv_cache_gids,
        )
