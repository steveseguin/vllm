# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend for GatedDeltaNet attention."""

import json
import os
import time
from dataclasses import dataclass

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    compute_causal_conv1d_metadata,
    mamba_get_block_table_tensor,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec


_GDN_METADATA_TRACE_LINES = 0


def _tensor_head_for_trace(t: torch.Tensor | None,
                           limit: int = 8) -> dict | None:
    if t is None:
        return None
    try:
        flat = t.detach().flatten()
        return {
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "device": str(t.device),
            "head": flat[:limit].cpu().tolist(),
        }
    except Exception as exc:
        return {"error": repr(exc)}


def _gdn_metadata_trace(record: dict) -> None:
    global _GDN_METADATA_TRACE_LINES
    path = os.environ.get("VLLM_XPU_GDN_METADATA_TRACE_FILE")
    if not path:
        return
    try:
        max_lines = int(
            os.environ.get("VLLM_XPU_GDN_METADATA_TRACE_MAX_LINES", "2000")
            or "2000")
    except ValueError:
        max_lines = 2000
    if max_lines > 0 and _GDN_METADATA_TRACE_LINES >= max_lines:
        return
    rank_filter = os.environ.get("VLLM_XPU_GDN_METADATA_TRACE_RANK", "")
    if rank_filter:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank

            rank = get_tensor_model_parallel_rank()
        except Exception:
            rank = int(os.environ.get("RANK", "0") or "0")
        if str(rank) != rank_filter:
            return
        record["tp_rank"] = rank
    record.setdefault("ts", time.time())
    record.setdefault("pid", os.getpid())
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        _GDN_METADATA_TRACE_LINES += 1
    except Exception:
        return


class GDNAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDN_ATTN"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # The production-shaped exact-native guard verifies every packed GDN
        # row and restart count against ordered one-token execution. Keep the
        # broad batch-invariance contract fail-closed for every other GDN path.
        return (
            os.environ.get(
                "VLLM_XPU_GDN_NATIVE_SPEC_RECURRENT_SERIAL_EXACT", "0"
            ).strip().lower()
            in ("1", "true", "yes", "on")
        )

    @staticmethod
    def get_builder_cls() -> type["GDNAttentionMetadataBuilder"]:
        return GDNAttentionMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True


@dataclass
class GDNAttentionMetadata:
    num_prefills: int
    num_prefill_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_spec_decodes: int
    num_spec_decode_tokens: int
    num_actual_tokens: int

    has_initial_state: torch.Tensor | None = None

    spec_query_start_loc: torch.Tensor | None = None  # shape: [num_spec_decodes + 1,]
    non_spec_query_start_loc: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes + 1,]
    )

    spec_state_indices_tensor: torch.Tensor | None = None  # shape: [batch, num_spec]
    non_spec_state_indices_tensor: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes,]
    )
    prefill_mirror_state_indices_tensor: torch.Tensor | None = None
    running_state_source_indices_tensor: torch.Tensor | None = None
    spec_sequence_masks: torch.Tensor | None = None  # shape: [batch,]
    spec_token_indx: torch.Tensor | None = None
    non_spec_token_indx: torch.Tensor | None = None

    num_accepted_tokens: torch.Tensor | None = None  # shape: [batch,]

    # Dynamic DDTree verifier metadata. Row 0 is the target-owned root and
    # every later row reads the state published by its recorded parent.
    tree_token_indices: torch.Tensor | None = None
    tree_state_indices: torch.Tensor | None = None
    tree_source_state_indices: torch.Tensor | None = None
    num_tree_nodes: int = 0

    # Pre-computed FLA chunk metadata (avoids GPU->CPU sync in prepare_chunk_indices)
    chunk_indices: torch.Tensor | None = None
    chunk_offsets: torch.Tensor | None = None

    # The following attributes are for triton implementation of causal_conv1d
    nums_dict: dict | None = None
    batch_ptr: torch.Tensor | None = None
    token_chunk_offset_ptr: torch.Tensor | None = None


class GDNAttentionMetadataBuilder(AttentionMetadataBuilder[GDNAttentionMetadata]):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    reorder_batch_threshold: int = 1

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        assert isinstance(kv_cache_spec, MambaSpec)
        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config
        self.speculative_config = vllm_config.speculative_config
        self.kv_cache_spec = kv_cache_spec

        if self.speculative_config:
            assert self.speculative_config.num_speculative_tokens is not None
            self.num_spec: int = self.speculative_config.num_speculative_tokens
        else:
            self.num_spec = 0
        self.use_spec_decode: bool = self.num_spec > 0
        self.prefix_base_spec_state: bool = (
            os.environ.get("VLLM_XPU_GDN_NATIVE_SPEC_PREFIX_BASE_STATE", "0")
            .strip().lower() in ("1", "true", "yes", "on")
        )
        self.spec_state_cols: int = (
            self.num_spec + 1 + (1 if self.prefix_base_spec_state else 0)
        )
        self._init_reorder_batch_threshold(1, self.use_spec_decode)

        self.use_full_cuda_graph: bool = (
            self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )

        self.decode_cudagraph_max_bs: int = (
            self.vllm_config.scheduler_config.max_num_seqs * (self.num_spec + 1)
        )
        if self.compilation_config.max_cudagraph_capture_size is not None:
            self.decode_cudagraph_max_bs = min(
                self.decode_cudagraph_max_bs,
                self.compilation_config.max_cudagraph_capture_size,
            )

        self.spec_state_indices_tensor: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs, self.spec_state_cols),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_state_indices_tensor: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
        self.running_state_source_indices_tensor: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
        self.spec_sequence_masks: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.bool,
            device=device,
        )
        self.spec_token_indx: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs * (self.num_spec + 1),),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_token_indx: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs * (self.num_spec + 1),),
            dtype=torch.int32,
            device=device,
        )
        self.cudagraph_spec_token_indx: torch.Tensor = torch.arange(
            self.decode_cudagraph_max_bs * (self.num_spec + 1),
            dtype=torch.int32,
            device=device,
        )
        self.cudagraph_non_spec_token_indx: torch.Tensor = torch.empty(
            0,
            dtype=torch.int32,
            device=device,
        )
        self.spec_query_start_loc: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs + 1,),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_query_start_loc: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs + 1,),
            dtype=torch.int32,
            device=device,
        )
        self.num_accepted_tokens: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
        self.cudagraph_num_accepted_tokens: torch.Tensor = torch.full(
            (self.decode_cudagraph_max_bs,),
            self.num_spec + 1 if self.use_spec_decode else 1,
            dtype=torch.int32,
            device=device,
        )
        self.cudagraph_spec_sequence_masks: torch.Tensor = torch.ones(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.bool,
            device=device,
        )
        self.tree_token_indices = torch.arange(
            self.num_spec + 1, dtype=torch.int32, device=device
        )
        self.tree_state_indices = torch.empty(
            (self.num_spec + 1,), dtype=torch.int32, device=device
        )
        self.tree_source_state_indices = torch.empty_like(self.tree_state_indices)

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        is_cudagraph_capture: bool = False,
        xpu_cudagraph_runtime_mode: CUDAGraphMode | None = None,
        tree_parents: list[int] | None = None,
    ) -> GDNAttentionMetadata:
        m = common_attn_metadata

        query_start_loc = m.query_start_loc
        query_start_loc_cpu = m.query_start_loc_cpu
        context_lens_tensor: torch.Tensor | None = None
        nums_dict, batch_ptr, token_chunk_offset_ptr = None, None, None
        block_table_tensor = mamba_get_block_table_tensor(
            m.block_table_tensor,
            m.seq_lens,
            self.kv_cache_spec,
            self.vllm_config.cache_config.mamba_cache_mode,
        )
        spec_state_cols = min(self.spec_state_cols, int(block_table_tensor.size(1)))

        spec_sequence_masks_cpu: torch.Tensor | None = None
        active_spec_sequence_masks_cpu = (
            None if num_decode_draft_tokens_cpu is None
            else num_decode_draft_tokens_cpu > 0
        )
        if (
            not self.use_spec_decode
            or active_spec_sequence_masks_cpu is None
            or active_spec_sequence_masks_cpu.sum().item() == 0
        ):
            spec_sequence_masks = None
            num_spec_decodes = 0
        else:
            spec_sequence_masks_cpu = active_spec_sequence_masks_cpu
            num_spec_decodes = spec_sequence_masks_cpu.sum().item()
            if num_spec_decodes == 0:
                spec_sequence_masks = None
                spec_sequence_masks_cpu = None
            else:
                if num_accepted_tokens is not None:
                    if is_cudagraph_capture:
                        spec_sequence_masks = self.cudagraph_spec_sequence_masks[
                            : spec_sequence_masks_cpu.size(0)
                        ]
                    elif (
                        os.environ.get("VLLM_XPU_GDN_REPLAYSSM_SPEC", "")
                        .strip()
                        .lower()
                        in ("1", "true", "yes", "on")
                        or os.environ.get(
                            "VLLM_XPU_GDN_NATIVE_SPEC_RECURRENT_SERIAL_EXACT",
                            "",
                        )
                        .strip()
                        .lower()
                        in ("1", "true", "yes", "on")
                    ):
                        # A scheduled spec row must stay on the spec path even
                        # when the sampler emits only one token (zero accepted
                        # drafts plus the target replacement). Demoting
                        # accepted_count == 1 rows to the non-spec path lets
                        # GDN advance through the rejected verifier tail,
                        # corrupting state for arbitrary drafter patterns.
                        # ReplaySSM and the exact native recurrent path both
                        # need this for their verify-row transaction.
                        spec_sequence_masks = spec_sequence_masks_cpu.to(
                            query_start_loc.device, non_blocking=True)
                    else:
                        spec_sequence_masks = (
                            num_accepted_tokens[: spec_sequence_masks_cpu.size(0)] > 1
                        )
                else:
                    spec_sequence_masks = spec_sequence_masks_cpu.to(
                        query_start_loc.device, non_blocking=True
                    )

        if spec_sequence_masks is None:
            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
                split_decodes_and_prefills(m, decode_threshold=1)
            )
            num_spec_decode_tokens = 0
            spec_token_indx = None
            non_spec_token_indx = None
            spec_state_indices_tensor = None
            non_spec_state_indices_tensor = block_table_tensor[:, 0]
            prefill_mirror_state_indices_tensor = None
            if (
                self.use_spec_decode
                and block_table_tensor.size(1) > 1
            ):
                prefill_mirror_state_indices_tensor = block_table_tensor[
                    :, : spec_state_cols
                ]
            running_state_source_indices_tensor = None
            if (
                os.environ.get(
                    "VLLM_XPU_GDN_PROMOTE_ACCEPTED_SPEC_STATE", ""
                ).strip().lower()
                in ("1", "true", "yes", "on")
                and self.use_spec_decode
                and num_accepted_tokens is not None
                and block_table_tensor.size(1) > 1
                and num_decodes > 0
                and num_prefills == 0
            ):
                max_state_offset = min(
                    spec_state_cols - 1, block_table_tensor.size(1) - 1)
                accepted_offsets = num_accepted_tokens[
                    :block_table_tensor.size(0)].to(torch.long)
                zero_accept_uses_backup_state = (
                    os.environ.get(
                        "VLLM_XPU_GDN_ZERO_ACCEPT_USES_BACKUP_STATE", "")
                    .strip()
                    .lower()
                    in ("1", "true", "yes", "on")
                )
                spec_offset_plus_one = (
                    os.environ.get(
                        "VLLM_XPU_GDN_SPEC_STATE_OFFSET_PLUS_ONE", "0")
                    .strip().lower() in ("1", "true", "yes", "on")
                    or os.environ.get(
                        "VLLM_XPU_GDN_NATIVE_SPEC_PREFIX_BASE_STATE", "0")
                    .strip().lower() in ("1", "true", "yes", "on")
                )
                if not spec_offset_plus_one:
                    accepted_offsets = accepted_offsets - 1
                if zero_accept_uses_backup_state:
                    accepted_offsets = torch.where(
                        num_accepted_tokens[:block_table_tensor.size(0)].to(
                            torch.long) <= 0,
                        torch.full_like(accepted_offsets, max_state_offset),
                        accepted_offsets,
                    )
                accepted_offsets = torch.clamp(
                    accepted_offsets,
                    min=0,
                    max=max_state_offset,
                )
                running_state_source_indices_tensor = block_table_tensor.gather(
                    1, accepted_offsets.unsqueeze(1)).squeeze(1)
            spec_query_start_loc = None
            non_spec_query_start_loc = query_start_loc
            non_spec_query_start_loc_cpu = query_start_loc_cpu
            keep_replayssm_accepted = (
                os.environ.get("VLLM_XPU_GDN_REPLAYSSM_SPEC", "")
                .strip()
                .lower()
                in ("1", "true", "yes", "on")
                and self.use_spec_decode
                and num_accepted_tokens is not None
                and num_decodes > 0
                and num_prefills == 0
            )
            if keep_replayssm_accepted:
                num_accepted_tokens = num_accepted_tokens[
                    :block_table_tensor.size(0)]
            else:
                num_accepted_tokens = None
        else:
            query_lens: torch.Tensor | None = None
            assert spec_sequence_masks_cpu is not None
            query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]

            # Use CPU tensors to avoid CPU-GPU sync
            non_spec_query_lens_cpu = query_lens_cpu[~spec_sequence_masks_cpu]
            num_decodes = (non_spec_query_lens_cpu == 1).sum().item()
            # Exclude zero-length padded sequences from prefill count.
            num_zero_len = (non_spec_query_lens_cpu == 0).sum().item()
            num_prefills = non_spec_query_lens_cpu.size(0) - num_decodes - num_zero_len
            num_decode_tokens = num_decodes
            num_prefill_tokens = (
                non_spec_query_lens_cpu.sum().item() - num_decode_tokens
            )
            num_spec_decode_tokens = (
                query_lens_cpu.sum().item() - num_prefill_tokens - num_decode_tokens
            )

            if num_prefills == 0 and num_decodes == 0:
                spec_token_size = min(
                    num_spec_decodes * (self.num_spec + 1),
                    query_start_loc_cpu[-1].item(),
                )
                if is_cudagraph_capture:
                    spec_token_indx = self.cudagraph_spec_token_indx[:spec_token_size]
                    non_spec_token_indx = self.cudagraph_non_spec_token_indx
                else:
                    spec_token_indx = torch.arange(
                        spec_token_size,
                        dtype=torch.int32,
                        device=query_start_loc.device,
                    )
                    non_spec_token_indx = torch.empty(
                        0, dtype=torch.int32, device=query_start_loc.device
                    )
                # Padded sequences are at the back in this decode-only
                # capture path, so avoid CPU-mask indexing into an XPU tensor.
                spec_state_indices_tensor = block_table_tensor[
                    :num_spec_decodes, : spec_state_cols
                ]
                non_spec_state_indices_tensor = None
                prefill_mirror_state_indices_tensor = None
                running_state_source_indices_tensor = None
                # Padded sequences are always at the back, so the first
                # num_spec_decodes + 1 entries of query_start_loc already
                # contain the correct cumulative token counts.
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = None
                non_spec_query_start_loc_cpu = None
            else:
                query_lens = query_start_loc[1:] - query_start_loc[:-1]
                spec_token_masks = torch.repeat_interleave(
                    spec_sequence_masks,
                    query_lens,
                    output_size=query_start_loc_cpu[-1].item(),
                )
                index = torch.argsort(spec_token_masks, stable=True)
                num_non_spec_tokens = num_prefill_tokens + num_decode_tokens
                non_spec_token_indx = index[:num_non_spec_tokens]
                spec_token_indx = index[num_non_spec_tokens:]

                spec_state_indices_tensor = block_table_tensor[
                    spec_sequence_masks_cpu, : spec_state_cols
                ]
                non_spec_state_indices_tensor = block_table_tensor[
                    ~spec_sequence_masks_cpu, 0
                ]
                prefill_mirror_state_indices_tensor = None
                running_state_source_indices_tensor = None

                spec_query_start_loc = torch.zeros(
                    num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    query_lens[spec_sequence_masks_cpu],
                    dim=0,
                    out=spec_query_start_loc[1:],
                )
                non_spec_query_start_loc = torch.zeros(
                    query_lens.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    query_lens[~spec_sequence_masks_cpu],
                    dim=0,
                    out=non_spec_query_start_loc[1:],
                )
                non_spec_query_start_loc_cpu = torch.zeros(
                    query_lens_cpu.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                )
                torch.cumsum(
                    query_lens_cpu[~spec_sequence_masks_cpu],
                    dim=0,
                    out=non_spec_query_start_loc_cpu[1:],
                )

            assert num_accepted_tokens is not None
            if num_prefills == 0 and num_decodes == 0:
                num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
            else:
                num_accepted_tokens = num_accepted_tokens[spec_sequence_masks_cpu]

        chunk_indices: torch.Tensor | None = None
        chunk_offsets: torch.Tensor | None = None
        if num_prefills > 0:
            # Only prefill batches use FLA chunk ops.
            # Pre-compute on CPU and async-copy to GPU to avoid
            # GPU→CPU sync (.tolist()) in prepare_chunk_indices.
            from vllm.model_executor.layers.fla.ops.index import (
                prepare_chunk_indices,
                prepare_chunk_offsets,
            )
            from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE

            gpu_device = query_start_loc.device
            chunk_indices = prepare_chunk_indices(
                non_spec_query_start_loc_cpu, FLA_CHUNK_SIZE
            ).to(device=gpu_device, non_blocking=True)
            chunk_offsets = prepare_chunk_offsets(
                non_spec_query_start_loc_cpu, FLA_CHUNK_SIZE
            ).to(device=gpu_device, non_blocking=True)

        if num_prefills > 0:
            context_lens_tensor = m.compute_num_computed_tokens()
            has_initial_state = context_lens_tensor > 0
            if spec_sequence_masks_cpu is not None:
                has_initial_state = has_initial_state[~spec_sequence_masks_cpu]
                assert non_spec_query_start_loc_cpu is not None
            nums_dict, batch_ptr, token_chunk_offset_ptr = (
                compute_causal_conv1d_metadata(
                    non_spec_query_start_loc_cpu,
                    device=query_start_loc.device,
                )
            )
        else:
            has_initial_state = None

        # Prepare tensors for cudagraph
        # Note: m.num_actual_tokens is already padded by the model runner for CUDAGraph
        batch_size = m.num_actual_tokens

        disable_spec_static_graph_metadata = (
            os.environ.get(
                "VLLM_XPU_GDN_DISABLE_SPEC_STATIC_GRAPH_METADATA", "")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        native_spec_recurrent_serial_exact = (
            os.environ.get(
                "VLLM_XPU_GDN_NATIVE_SPEC_RECURRENT_SERIAL_EXACT", "")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        # The exact recurrent op is intentionally an eager graph break.  The
        # global PIECEWISE mode does not make its metadata graph-captured, so
        # staging into one reusable builder buffer introduces an unsafe second
        # asynchronous publication path across requests.  Consume the model
        # runner's authoritative block/accept/query buffers directly instead.
        disable_spec_static_graph_metadata |= native_spec_recurrent_serial_exact

        use_static_spec_graph_metadata = (
            self.use_full_cuda_graph
            or (
                xpu_cudagraph_runtime_mode is None
                and self.compilation_config.cudagraph_mode
                == CUDAGraphMode.PIECEWISE
            )
            or xpu_cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        )

        if (
            use_static_spec_graph_metadata
            and num_prefills == 0
            and num_decodes == 0
            and num_spec_decodes <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.decode_cudagraph_max_bs
            and not disable_spec_static_graph_metadata
        ):
            assert spec_sequence_masks is not None
            assert non_spec_token_indx is not None and spec_token_indx is not None
            if not is_cudagraph_capture:
                self.spec_state_indices_tensor[
                    :num_spec_decodes, :spec_state_cols
                ].copy_(
                    spec_state_indices_tensor, non_blocking=True
                )
                spec_state_indices_tensor = self.spec_state_indices_tensor[
                    :batch_size, :spec_state_cols
                ]
                spec_state_indices_tensor[num_spec_decodes:].fill_(NULL_BLOCK_ID)

                self.spec_sequence_masks[:num_spec_decodes].copy_(
                    spec_sequence_masks[:num_spec_decodes], non_blocking=True
                )
                spec_sequence_masks = self.spec_sequence_masks[:batch_size]
                spec_sequence_masks[num_spec_decodes:].fill_(False)

                self.non_spec_token_indx[: non_spec_token_indx.size(0)].copy_(
                    non_spec_token_indx, non_blocking=True
                )
                non_spec_token_indx = self.non_spec_token_indx[
                    : non_spec_token_indx.size(0)
                ]

                self.spec_token_indx[: spec_token_indx.size(0)].copy_(
                    spec_token_indx, non_blocking=True
                )
                spec_token_indx = self.spec_token_indx[: spec_token_indx.size(0)]

                self.spec_query_start_loc[: num_spec_decodes + 1].copy_(
                    spec_query_start_loc, non_blocking=True
                )
                spec_num_query_tokens = spec_query_start_loc[-1]  # type: ignore[index]
                spec_query_start_loc = self.spec_query_start_loc[: batch_size + 1]
                spec_query_start_loc[num_spec_decodes + 1 :].fill_(
                    spec_num_query_tokens)

                self.num_accepted_tokens[:num_spec_decodes].copy_(
                    num_accepted_tokens, non_blocking=True
                )
                num_accepted_tokens = self.num_accepted_tokens[:batch_size]
                num_accepted_tokens[num_spec_decodes:].fill_(1)
            else:
                spec_state_indices_tensor = self.spec_state_indices_tensor[
                    :batch_size, :spec_state_cols
                ]
                spec_sequence_masks = self.spec_sequence_masks[:batch_size]
                non_spec_token_indx = self.non_spec_token_indx[
                    : non_spec_token_indx.size(0)
                ]
                spec_token_indx = self.spec_token_indx[: spec_token_indx.size(0)]
                spec_query_start_loc = self.spec_query_start_loc[: batch_size + 1]
                num_accepted_tokens = self.num_accepted_tokens[:batch_size]

        if (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_spec_decodes == 0
            and num_decodes <= self.decode_cudagraph_max_bs
        ):
            self.non_spec_state_indices_tensor[:num_decodes].copy_(
                non_spec_state_indices_tensor, non_blocking=True
            )
            non_spec_state_indices_tensor = self.non_spec_state_indices_tensor[
                :batch_size
            ]
            non_spec_state_indices_tensor[num_decodes:].fill_(NULL_BLOCK_ID)
            if running_state_source_indices_tensor is not None:
                self.running_state_source_indices_tensor[:num_decodes].copy_(
                    running_state_source_indices_tensor, non_blocking=True
                )
                running_state_source_indices_tensor = (
                    self.running_state_source_indices_tensor[:batch_size]
                )
                running_state_source_indices_tensor[num_decodes:].fill_(
                    NULL_BLOCK_ID)

            self.non_spec_query_start_loc[: num_decodes + 1].copy_(
                non_spec_query_start_loc, non_blocking=True
            )
            non_spec_num_query_tokens = non_spec_query_start_loc[-1]  # type: ignore[index]
            non_spec_query_start_loc = self.non_spec_query_start_loc[: batch_size + 1]
            non_spec_query_start_loc[num_decodes + 1 :].fill_(non_spec_num_query_tokens)

        tree_token_indices = None
        tree_state_indices = None
        tree_source_state_indices = None
        num_tree_nodes = 0
        ddtree_budget = int(os.environ.get("VLLM_XPU_DFLASH_DDTREE_BUDGET", "0") or 0)
        if ddtree_budget:
            expected_nodes = ddtree_budget + 1
            if tree_parents is None and is_cudagraph_capture:
                # Capture the same native branch-aware code path and stable
                # buffers; runtime requests overwrite the source indices.
                tree_parents = [-1, *range(expected_nodes - 1)]
            if tree_parents is not None:
                if not self.prefix_base_spec_state:
                    raise ValueError(
                        "DDTree GDN execution requires "
                        "VLLM_XPU_GDN_NATIVE_SPEC_PREFIX_BASE_STATE=1"
                    )
                if len(tree_parents) != expected_nodes:
                    raise ValueError(
                        "DDTree node count does not match configured budget: "
                        f"parents={len(tree_parents)}, budget={ddtree_budget}"
                    )
                if num_spec_decodes != 1 or num_prefills or num_decodes:
                    raise NotImplementedError(
                        "The first DDTree GDN endpoint supports one decode request"
                    )
                if (
                    spec_state_indices_tensor is None
                    or spec_state_indices_tensor.shape[1] < expected_nodes + 1
                ):
                    raise ValueError(
                        "DDTree GDN execution needs one base state plus one state "
                        f"per node; got {None if spec_state_indices_tensor is None else spec_state_indices_tensor.shape}"
                    )
                source_columns = []
                for row, parent in enumerate(tree_parents):
                    if row == 0:
                        if parent != -1:
                            raise ValueError("DDTree root parent must be -1")
                        source_columns.append(0)
                    else:
                        if parent < 0 or parent >= row:
                            raise ValueError(
                                "DDTree parents must be topologically ordered: "
                                f"row={row}, parent={parent}"
                            )
                        source_columns.append(parent + 1)
                state_columns = spec_state_indices_tensor[0, : expected_nodes + 1]
                source_column_tensor = torch.tensor(
                    source_columns,
                    dtype=torch.long,
                    device=state_columns.device,
                )
                self.tree_state_indices[:expected_nodes].copy_(
                    state_columns[1:], non_blocking=True
                )
                self.tree_source_state_indices[:expected_nodes].copy_(
                    state_columns.index_select(0, source_column_tensor),
                    non_blocking=True,
                )
                tree_token_indices = self.tree_token_indices[:expected_nodes]
                tree_state_indices = self.tree_state_indices[:expected_nodes]
                tree_source_state_indices = self.tree_source_state_indices[
                    :expected_nodes
                ]
                num_tree_nodes = expected_nodes

        attn_metadata = GDNAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            has_initial_state=has_initial_state,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            spec_query_start_loc=spec_query_start_loc,
            non_spec_query_start_loc=non_spec_query_start_loc,
            spec_state_indices_tensor=spec_state_indices_tensor,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            prefill_mirror_state_indices_tensor=(
                prefill_mirror_state_indices_tensor),
            running_state_source_indices_tensor=running_state_source_indices_tensor,
            spec_sequence_masks=spec_sequence_masks,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            num_accepted_tokens=num_accepted_tokens,
            tree_token_indices=tree_token_indices,
            tree_state_indices=tree_state_indices,
            tree_source_state_indices=tree_source_state_indices,
            num_tree_nodes=num_tree_nodes,
            nums_dict=nums_dict,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=token_chunk_offset_ptr,
        )
        _gdn_metadata_trace({
            "num_prefills": num_prefills,
            "num_prefill_tokens": num_prefill_tokens,
            "num_decodes": num_decodes,
            "num_decode_tokens": num_decode_tokens,
            "num_spec_decodes": num_spec_decodes,
            "num_spec_decode_tokens": num_spec_decode_tokens,
            "num_actual_tokens": m.num_actual_tokens,
            "max_query_len": m.max_query_len,
            "use_spec_decode": self.use_spec_decode,
            "has_spec_sequence_masks": spec_sequence_masks is not None,
            "has_running_state_source": (
                running_state_source_indices_tensor is not None
            ),
            "num_decode_draft_tokens_cpu": _tensor_head_for_trace(
                num_decode_draft_tokens_cpu),
            "num_accepted_tokens": _tensor_head_for_trace(
                num_accepted_tokens),
            "block_table_tensor": _tensor_head_for_trace(block_table_tensor),
            "spec_state_cols": spec_state_cols,
            "non_spec_state_indices_tensor": _tensor_head_for_trace(
                non_spec_state_indices_tensor),
            "prefill_mirror_state_indices_tensor": _tensor_head_for_trace(
                prefill_mirror_state_indices_tensor),
            "running_state_source_indices_tensor": _tensor_head_for_trace(
                running_state_source_indices_tensor),
            "spec_sequence_masks": _tensor_head_for_trace(spec_sequence_masks),
        })
        return attn_metadata

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ):
        """
        This method builds the metadata for full cudagraph capture.
        Currently, only decode is supported for full cudagraphs with Mamba.
        """
        m = common_attn_metadata

        assert (
            m.num_reqs <= self.decode_cudagraph_max_bs
            and m.num_actual_tokens <= self.decode_cudagraph_max_bs
        ), (
            f"GDN only supports decode-only full CUDAGraph capture. "
            f"Make sure batch size ({m.num_reqs}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs}), "
            f"and number of tokens ({m.num_actual_tokens}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs})."
        )

        num_accepted_tokens = self.cudagraph_num_accepted_tokens[: m.num_reqs]
        num_decode_draft_tokens_cpu = (
            m.query_start_loc_cpu[1 : m.num_reqs + 1]
            - m.query_start_loc_cpu[: m.num_reqs]
            - 1
        )

        is_graph_capturing = bool(
            getattr(self, "_xpu_is_graph_capturing", False))
        tree_parents = None
        ddtree_budget = int(os.environ.get("VLLM_XPU_DFLASH_DDTREE_BUDGET", "0") or 0)
        if ddtree_budget:
            # Full-graph warmup and capture must exercise the same native
            # branch-aware GDN path. Real requests replace this deterministic
            # chain with the live DDTree parent table in build().
            tree_parents = [-1, *range(ddtree_budget)]
        return self.build(
            0,
            m,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            is_cudagraph_capture=is_graph_capturing,
            tree_parents=tree_parents,
        )
