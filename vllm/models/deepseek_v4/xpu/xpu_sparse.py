# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU DeepSeek-V4 attention subclass.

Subclasses the shared ``DeepseekV4Attention`` ABC and provides XPU-native
Triton kernels for decode (FP8 dequant + BF16 attention) and prefill
(BF16 gathered KV + sparse attention).
"""

import os
from typing import TYPE_CHECKING, cast

import torch

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v4.attention import DeepseekV4Attention
from vllm.models.deepseek_v4.common.ops import (
    combine_topk_swa_indices,
    compute_global_topk_indices_and_lens,
    dequantize_and_gather_k_cache,
)
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLABackend,
    DeepseekV4FlashMLAMetadata,
)
from vllm.models.deepseek_v4.xpu.divergence_capture import (
    CAPTURE_STAGES,
    RECORDER as DIVERGENCE_RECORDER,
)
from vllm.models.deepseek_v4.xpu.xpu_sparse_decode_fp8 import (
    xpu_sparse_decode_fp8,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.xpu_mla_sparse import triton_bf16_mla_sparse_interface
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata


USE_FP8_WO_A = os.getenv("VLLM_XPU_V4_FP8_WO_A", "0") == "1"


def _xpu_fp8_wo_a(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_local_groups: int,
    o_lora_rank: int,
    nope_head_dim: int,
    rope_head_dim: int,
    wo_a: torch.nn.Module,
) -> torch.Tensor:
    """Run inverse RoPE and grouped WO_A without BF16 weight expansion.

    The checkpoint stores WO_A as 128x128 block-scaled FP8.  The former XPU
    path cached a BF16 expansion and reread twice as many weight bytes during
    every decode step.  The XPU extension already provides both halves of the
    native path: fused inverse-RoPE/UE8M0 activation quantization and block-FP8
    batched matmul.  Keep cached weight/scale views address-stable for XPU graph
    replay.
    """
    if not hasattr(wo_a, "weight_scale_inv"):
        raise ValueError("FP8 WO_A requires block scale tensor weight_scale_inv")

    num_tokens, num_heads, head_dim = o.shape
    assert num_heads % n_local_groups == 0
    heads_per_group = num_heads // n_local_groups
    hidden_dim = heads_per_group * head_dim
    assert hidden_dim % 128 == 0 and o_lora_rank % 128 == 0

    cached = getattr(wo_a, "_dsv4_xpu_fp8_bmm", None)
    if cached is None:
        weight = wo_a.weight
        weight_scale = wo_a.weight_scale_inv
        assert weight.shape == (n_local_groups * o_lora_rank, hidden_dim)
        assert weight_scale.shape == (
            n_local_groups * o_lora_rank // 128,
            hidden_dim // 128,
        )
        # fp8_bmm consumes [G,K,N] weights and [G,K/128,N/128] scales.
        # Weight remains an NT view; only the tiny scale table is materialized.
        weight_bmm = weight.view(
            n_local_groups, o_lora_rank, hidden_dim
        ).transpose(1, 2)
        weight_scale_bmm = (
            weight_scale.view(
                n_local_groups, o_lora_rank // 128, hidden_dim // 128
            )
            .transpose(1, 2)
            .contiguous()
        )
        cached = (weight_bmm, weight_scale_bmm)
        wo_a._dsv4_xpu_fp8_bmm = cached

    o_fp8, o_scale = torch.ops._xpu_C.deepseek_inv_rope_fp8_quant(
        o,
        positions,
        cos_sin_cache,
        n_local_groups,
        heads_per_group,
        nope_head_dim,
        rope_head_dim,
    )
    z_grouped = torch.ops._xpu_C.fp8_bmm(
        o_fp8,
        cached[0],
        torch.bfloat16,
        o_scale,
        cached[1],
        None,
    )
    # [G,T,R] is already the desired flattened order when T=1.  Multi-token
    # prefill/verifier shapes need the explicit [T,G,R] transform.
    if num_tokens == 1:
        return z_grouped.view(1, n_local_groups * o_lora_rank)
    return z_grouped.permute(1, 0, 2).contiguous().view(num_tokens, -1)


@triton.jit
def _build_full_compressed_indices_kernel(
    out_ptr,
    out_stride,
    positions_ptr,
    compress_ratio: tl.constexpr,
    width: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    position = tl.load(positions_ptr + token_idx)
    num_compressed = (position + 1) // compress_ratio
    values = tl.where(offsets < num_compressed, offsets, -1)
    tl.store(
        out_ptr + token_idx * out_stride + offsets,
        values,
        mask=offsets < width,
    )


def _build_full_compressed_indices(
    out: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
) -> None:
    """Select every compressed token when configured top-k covers the context."""
    assert out.shape[0] == positions.shape[0]
    width = out.shape[1]
    block_size = triton.next_power_of_2(width)
    _build_full_compressed_indices_kernel[(positions.shape[0],)](
        out,
        out.stride(0),
        positions,
        compress_ratio=compress_ratio,
        width=width,
        BLOCK_SIZE=block_size,
    )


class DeepseekV4XPUSparseBackend(DeepseekV4FlashMLABackend):
    @staticmethod
    def get_name() -> str:
        return "XPU_V4_MLA_SPARSE"


class DeepseekV4XPUAttention(DeepseekV4Attention):
    """XPU sparse MLA attention layer for DeepSeek V4."""

    backend_cls = DeepseekV4XPUSparseBackend
    use_flashmla_fp8_layout = True

    def __init__(self, *args, **kwargs) -> None:
        # torch.cuda.Event() raises RuntimeError on XPU ("dummy base class").
        # The Base and DeepseekV4Indexer both create cuda Events in __init__, so
        # we temporarily redirect torch.cuda.Event → torch.xpu.Event.
        _orig_event = torch.cuda.Event
        torch.cuda.Event = torch.xpu.Event  # type: ignore[misc]
        try:
            super().__init__(*args, **kwargs)
        finally:
            torch.cuda.Event = _orig_event  # type: ignore[misc]

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        from typing import cast

        if not isinstance(attn_metadata, dict):
            # Profile run: no-op, just return q (no padding needed on XPU).
            return q

        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        from vllm.models.deepseek_v4.xpu.xpu_qnorm_rope_kv_fp8_insert import (
            xpu_qnorm_rope_kv_fp8_insert,
        )

        xpu_qnorm_rope_kv_fp8_insert(
            q,
            kv,
            self.swa_cache_layer.kv_cache,
            swa_metadata.slot_mapping,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.eps,
            swa_metadata.block_size,
        )
        if "attn_cache_raw" in CAPTURE_STAGES:
            slots = swa_metadata.slot_mapping
            block_size = swa_metadata.block_size
            cache_2d = self.swa_cache_layer.kv_cache.view(
                self.swa_cache_layer.kv_cache.shape[0], -1
            )
            safe_slots = slots.clamp_min(0)
            blocks = safe_slots // block_size
            offsets = safe_slots % block_size
            data_indices = offsets[:, None] * 576 + torch.arange(
                576, device=slots.device
            )
            scale_indices = block_size * 576 + offsets[:, None] * 8 + torch.arange(
                8, device=slots.device
            )
            raw = torch.cat(
                [
                    cache_2d[blocks[:, None], data_indices],
                    cache_2d[blocks[:, None], scale_indices],
                ],
                dim=1,
            )
            DIVERGENCE_RECORDER.record(
                self.layer_id,
                "attn_cache_raw",
                slot_mapping=slots,
                raw=raw,
            )
        return q

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads

    def _o_proj(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if USE_FP8_WO_A:
            z = _xpu_fp8_wo_a(
                o,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.n_local_groups,
                self.o_lora_rank,
                self.nope_head_dim,
                self.rope_head_dim,
                self.wo_a,
            )
            DIVERGENCE_RECORDER.record(self.layer_id, "attn_wo_a", z=z)
            output = self._wo_b(z)
            DIVERGENCE_RECORDER.record(
                self.layer_id, "attn_wo_b", output=output
            )
            return output

        # XPU uses BF16 reference wo_a path (same as ROCm).
        from vllm.models.deepseek_v4.amd.rocm import rocm_inv_rope_einsum

        z = rocm_inv_rope_einsum(
            self.rotary_emb,
            o,
            positions,
            self.rope_head_dim,
            self.n_local_groups,
            self.o_lora_rank,
            self.wo_a,
        )
        DIVERGENCE_RECORDER.record(self.layer_id, "attn_wo_a", z=z)
        output = self._wo_b(z.flatten(1))
        DIVERGENCE_RECORDER.record(self.layer_id, "attn_wo_b", output=output)
        return output

    def _wo_b(self, z: torch.Tensor) -> torch.Tensor:
        if "attn_wo_b_local" not in CAPTURE_STAGES:
            return self.wo_b(z)

        # Diagnostic equivalent of RowParallelLinear.forward that exposes the
        # producer result immediately before its TP allreduce.
        local = self.wo_b.quant_method.apply(self.wo_b, z, None)
        DIVERGENCE_RECORDER.record(
            self.layer_id, "attn_wo_b_local", output=local
        )
        if self.wo_b.reduce_results and self.wo_b.tp_size > 1:
            output = tensor_model_parallel_all_reduce(local)
        else:
            output = local
        DIVERGENCE_RECORDER.record(
            self.layer_id, "attn_wo_b_reduced", output=output
        )
        return output

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert output.shape == q.shape, (
            f"output buffer shape {output.shape} must match q shape {q.shape}"
        )
        assert output.dtype == q.dtype, (
            f"output buffer dtype {output.dtype} must match q dtype {q.dtype}"
        )
        DIVERGENCE_RECORDER.record(
            self.layer_id,
            "attn_mqa_inputs",
            q=q,
            kv=kv,
            positions=positions,
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:
            # Warmup dummy run: reserve workspace, skip actual kernels.
            swa_only = self.compress_ratio <= 1
            N = (
                0
                if swa_only
                else (self.max_model_len + self.compress_ratio - 1)
                // self.compress_ratio
            )
            M = N + self.window_size + self.max_num_batched_tokens
            current_workspace_manager().get_simultaneous(
                ((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16),
            )
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None, attn_metadata.get(self.prefix)
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio <= 1
        self_kv_cache = self.kv_cache if not swa_only else None
        swa_kv_cache = self.swa_cache_layer.kv_cache

        # Split prefill and decode
        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens

        if num_prefills > 0:
            self._forward_prefill(
                q=q[num_decode_tokens:],
                positions=positions[num_decode_tokens:],
                compressed_k_cache=self_kv_cache,
                swa_k_cache=swa_kv_cache,
                output=output[num_decode_tokens:],
                attn_metadata=flashmla_metadata,
                swa_metadata=swa_metadata,
            )
        if num_decodes > 0:
            self._forward_decode(
                q=q[:num_decode_tokens],
                positions=positions[:num_decode_tokens],
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=flashmla_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
            )

    def _forward_decode(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        topk_indices = None
        topk_lens = None
        if not swa_only:
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            block_size = attn_metadata.block_size // self.compress_ratio
            is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
            if self.compress_ratio == 4:
                # C4A: local indices differ per layer (filled by Indexer).
                assert self.topk_indices_buffer is not None
                assert self.indexer is not None
                local_indices = self.topk_indices_buffer[
                    :num_decode_tokens, : self.indexer.topk_tokens
                ]
                if self.xpu_c4a_full_selection:
                    _build_full_compressed_indices(
                        local_indices, positions, self.compress_ratio
                    )
                global_indices, topk_lens = compute_global_topk_indices_and_lens(
                    local_indices,
                    swa_metadata.token_to_req_indices,
                    attn_metadata.block_table[:num_decodes],
                    block_size,
                    is_valid,
                )
                topk_indices = global_indices.view(num_decode_tokens, 1, -1)
            else:
                # C128A: pre-computed during metadata build.
                c128a_indices = attn_metadata.c128a_global_decode_topk_indices
                assert c128a_indices is not None
                max_compressed = self.max_model_len // self.compress_ratio
                topk_indices = c128a_indices[..., :max_compressed]
                topk_lens = attn_metadata.c128a_decode_topk_lens

        swa_indices = swa_metadata.decode_swa_indices
        swa_lens = swa_metadata.decode_swa_lens

        assert swa_indices is not None and swa_lens is not None
        xpu_sparse_decode_fp8(
            q=q,
            kv_cache=kv_cache,
            swa_kv_cache=self.swa_cache_layer.kv_cache,
            swa_only=swa_only,
            topk_indices=topk_indices,
            topk_lens=topk_lens,
            swa_indices=swa_indices,
            swa_lens=swa_lens,
            attn_sink=self.attn_sink,
            softmax_scale=self.scale,
            head_dim=self.head_dim,
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            out=output,
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
    ) -> None:
        swa_only = attn_metadata is None

        num_prefills = swa_metadata.num_prefills
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        # Use pre-computed prefill metadata.
        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        assert seq_lens is not None
        assert gather_lens is not None

        # Derive prefill-local token offsets from the full query_start_loc_cpu.
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        query_start_loc = swa_metadata.query_start_loc
        assert query_start_loc_cpu is not None
        assert query_start_loc is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]

        if not swa_only:
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                assert self.indexer is not None
                topk_indices = self.topk_indices_buffer[
                    num_decode_tokens:, : self.indexer.topk_tokens
                ]
                topk_indices = topk_indices[:num_prefill_tokens]
                if self.xpu_c4a_full_selection:
                    _build_full_compressed_indices(
                        topk_indices, positions, self.compress_ratio
                    )
            else:
                # C128A: pre-computed during metadata build.
                assert attn_metadata is not None
                c128a_indices = attn_metadata.c128a_prefill_topk_indices
                assert c128a_indices is not None
                max_compressed = self.max_model_len // self.compress_ratio
                topk_indices = c128a_indices[..., :max_compressed]
            top_k = topk_indices.shape[-1]
            N = (self.max_model_len + self.compress_ratio - 1) // self.compress_ratio
        else:
            assert self.topk_indices_buffer is not None
            topk_indices = self.topk_indices_buffer[num_decode_tokens:]
            top_k = 0
            N = 0

        M = N + self.window_size + self.max_num_batched_tokens
        chunk_size_const = self.PREFILL_CHUNK_SIZE
        num_chunks = (num_prefills + chunk_size_const - 1) // chunk_size_const

        workspace_manager = current_workspace_manager()
        kv = workspace_manager.get_simultaneous(
            ((chunk_size_const, M, q.shape[-1]), torch.bfloat16),
        )[0]
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * chunk_size_const
            chunk_end = min(chunk_start + chunk_size_const, num_prefills)
            chunk_size = chunk_end - chunk_start
            if not swa_only:
                # Gather compressed KV
                assert attn_metadata is not None
                block_table = attn_metadata.block_table[num_decodes:]
                dequantize_and_gather_k_cache(
                    kv[:chunk_size],
                    compressed_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                )

            # Gather SWA KV
            swa_block_table = swa_metadata.block_table[num_decodes:]
            dequantize_and_gather_k_cache(
                kv[:chunk_size],
                swa_k_cache,
                seq_lens=seq_lens[chunk_start:chunk_end],
                gather_lens=gather_lens[chunk_start:chunk_end],
                block_table=swa_block_table[chunk_start:chunk_end],
                block_size=swa_metadata.block_size,
                offset=N,
            )
            # The layer-0 diagnostic uses one fresh prefill request. Its used
            # SWA rows are the first query-length rows of the gathered region;
            # avoid hashing the intentionally uninitialized workspace tail.
            DIVERGENCE_RECORDER.record(
                self.layer_id,
                "attn_prefill_gather",
                kv=kv[:chunk_size, N : N + q.shape[0]],
            )

            # Combine the topk indices and SWA indices for gathered KV cache
            query_start = (
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = (
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )

            combined_indices, combined_lens = combine_topk_swa_indices(
                topk_indices[query_start:query_end],
                query_start_loc[
                    num_decodes + chunk_start : num_decodes + chunk_end + 1
                ],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                M,
                N,
            )
            DIVERGENCE_RECORDER.record(
                self.layer_id,
                "attn_prefill_indices",
                combined_indices=combined_indices,
                combined_lens=combined_lens,
            )

            kv_ws = kv[:chunk_size].reshape(-1, 1, q.shape[-1])
            out, _, _ = triton_bf16_mla_sparse_interface(
                q=q[query_start:query_end],
                kv=kv_ws,
                indices=combined_indices.unsqueeze(1),
                sm_scale=self.scale,
                d_v=q.shape[-1],
                block_dpe=0,
            )
            DIVERGENCE_RECORDER.record(
                self.layer_id, "attn_prefill_kernel_out", out=out
            )
            output[query_start:query_end] = out
