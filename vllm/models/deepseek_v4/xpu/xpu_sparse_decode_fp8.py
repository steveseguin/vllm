# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU sparse decode for DeepSeek V4 with FP8 KV cache.

Strategy: dequantize FP8 UE8M0 KV cache pages to BF16 on the fly,
then reuse the BF16 sparse MLA attention kernel (xpu_sparse_mla_bf16).
This keeps the external KV cache layout identical to CUDA/ROCm.
"""

import os

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.xpu_mla_sparse import (
    triton_bf16_mla_sparse_interface,
)

# FP8 DS MLA cache layout constants
TOKEN_FP8_DIM = 448  # NoPE portion in FP8
TOKEN_BF16_DIM = 64  # RoPE portion in BF16
TOKEN_SCALE_DIM = 8  # UE8M0 scales per token
QUANT_BLOCK_SIZE = 64  # Elements per quant block
OUTPUT_DIM = 512  # = TOKEN_FP8_DIM + TOKEN_BF16_DIM after dequant
TOKEN_DATA_SIZE = TOKEN_FP8_DIM + TOKEN_BF16_DIM * 2  # 576 bytes per token
USE_DIRECT_FP8_ATTENTION = os.getenv("VLLM_XPU_V4_DIRECT_FP8_ATTN", "0") == "1"
USE_SPLIT_FP8_ATTENTION = os.getenv("VLLM_XPU_V4_SPLIT_FP8_ATTN", "0") == "1"
DIRECT_FP8_BLOCK_H = int(os.getenv("VLLM_XPU_V4_DIRECT_FP8_BLOCK_H", "16"))
DIRECT_FP8_NUM_WARPS = int(os.getenv("VLLM_XPU_V4_DIRECT_FP8_NUM_WARPS", "8"))
SPLIT_FP8_BLOCK_H = int(os.getenv("VLLM_XPU_V4_SPLIT_FP8_BLOCK_H", "16"))
SPLIT_FP8_QK_NUM_WARPS = int(
    os.getenv("VLLM_XPU_V4_SPLIT_FP8_QK_NUM_WARPS", "8")
)
SPLIT_FP8_PV_NUM_WARPS = int(
    os.getenv("VLLM_XPU_V4_SPLIT_FP8_PV_NUM_WARPS", "4")
)


@triton.jit
def _fp8_sparse_attn_decode_kernel(
    q_ptr,
    compressed_cache_ptr,
    compressed_indices_ptr,
    compressed_lens_ptr,
    swa_cache_ptr,
    swa_indices_ptr,
    swa_lens_ptr,
    attn_sink_ptr,
    out_ptr,
    q_token_stride: tl.int64,
    q_head_stride: tl.int64,
    compressed_cache_block_stride: tl.int64,
    compressed_indices_token_stride: tl.int64,
    compressed_indices_slot_stride: tl.int64,
    swa_cache_block_stride: tl.int64,
    swa_indices_token_stride: tl.int64,
    swa_indices_slot_stride: tl.int64,
    out_token_stride: tl.int64,
    out_head_stride: tl.int64,
    compressed_num_rows,
    swa_num_rows,
    compressed_block_size,
    swa_block_size,
    sm_scale,
    num_heads,
    HAS_COMPRESSED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Decode directly from paged UE8M0 FP8 caches at runtime valid lengths."""
    token_idx = tl.program_id(0)
    head_block = tl.program_id(1)

    head_offsets = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head_offsets < num_heads
    nope_offsets = tl.arange(0, 512)
    nope_mask = nope_offsets < 448
    rope_offsets = tl.arange(0, 64)

    q_row_ptr = (
        q_ptr + token_idx * q_token_stride + head_offsets[:, None] * q_head_stride
    )
    q_nope = tl.load(
        q_row_ptr + nope_offsets[None, :],
        mask=head_mask[:, None] & nope_mask[None, :],
        other=0.0,
    )
    q_rope = tl.load(
        q_row_ptr + 448 + rope_offsets[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )

    neg_large = -1.0e30
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_nope = tl.zeros((BLOCK_H, 512), dtype=tl.float32)
    acc_rope = tl.zeros((BLOCK_H, 64), dtype=tl.float32)
    k_offsets = tl.arange(0, BLOCK_K)
    zero_nope = tl.zeros((BLOCK_K, 512), dtype=tl.bfloat16)
    zero_rope = tl.zeros((BLOCK_K, 64), dtype=tl.bfloat16)

    swa_len = tl.load(swa_lens_ptr + token_idx)
    for k_start in tl.range(0, swa_len, BLOCK_K):
        k_pos = k_start + k_offsets
        in_range = k_pos < swa_len
        slots = tl.load(
            swa_indices_ptr
            + token_idx * swa_indices_token_stride
            + k_pos * swa_indices_slot_stride,
            mask=in_range,
            other=-1,
        )
        valid = in_range & (slots >= 0) & (slots < swa_num_rows)
        safe_slots = tl.where(valid, slots, 0).to(tl.int64)
        block_idx = safe_slots // swa_block_size
        pos_in_block = safe_slots % swa_block_size
        cache_block_ptr = swa_cache_ptr + block_idx * swa_cache_block_stride
        token_data_ptr = cache_block_ptr + pos_in_block * 576
        token_scale_ptr = cache_block_ptr + swa_block_size * 576 + pos_in_block * 8

        x_uint8 = tl.load(
            token_data_ptr[:, None] + nope_offsets[None, :],
            mask=valid[:, None] & nope_mask[None, :],
            other=0,
        )
        x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
        encoded_scales = tl.load(
            token_scale_ptr[:, None] + nope_offsets[None, :] // 64,
            mask=valid[:, None] & nope_mask[None, :],
            other=127,
        )
        scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)
        k_nope = x_fp8.to(tl.bfloat16) * scales.to(tl.bfloat16)
        k_nope = tl.where(valid[:, None] & nope_mask[None, :], k_nope, zero_nope)
        k_nope = tl.where(k_nope == k_nope, k_nope, zero_nope)

        rope_ptr = (token_data_ptr + 448).to(tl.pointer_type(tl.bfloat16))
        k_rope = tl.load(
            rope_ptr[:, None] + rope_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k_rope = tl.where(valid[:, None], k_rope, zero_rope)
        k_rope = tl.where(k_rope == k_rope, k_rope, zero_rope)

        scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_rope, tl.trans(k_rope))
        scores *= sm_scale * 1.4426950408889634
        scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)
        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_nope = acc_nope * alpha[:, None] + tl.dot(p.to(k_nope.dtype), k_nope)
        acc_rope = acc_rope * alpha[:, None] + tl.dot(p.to(k_rope.dtype), k_rope)
        m_i = m_new

    if HAS_COMPRESSED:
        compressed_len = tl.load(compressed_lens_ptr + token_idx)
        for k_start in tl.range(0, compressed_len, BLOCK_K):
            k_pos = k_start + k_offsets
            in_range = k_pos < compressed_len
            slots = tl.load(
                compressed_indices_ptr
                + token_idx * compressed_indices_token_stride
                + k_pos * compressed_indices_slot_stride,
                mask=in_range,
                other=-1,
            )
            valid = in_range & (slots >= 0) & (slots < compressed_num_rows)
            safe_slots = tl.where(valid, slots, 0).to(tl.int64)
            block_idx = safe_slots // compressed_block_size
            pos_in_block = safe_slots % compressed_block_size
            cache_block_ptr = (
                compressed_cache_ptr + block_idx * compressed_cache_block_stride
            )
            token_data_ptr = cache_block_ptr + pos_in_block * 576
            token_scale_ptr = (
                cache_block_ptr + compressed_block_size * 576 + pos_in_block * 8
            )

            x_uint8 = tl.load(
                token_data_ptr[:, None] + nope_offsets[None, :],
                mask=valid[:, None] & nope_mask[None, :],
                other=0,
            )
            x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
            encoded_scales = tl.load(
                token_scale_ptr[:, None] + nope_offsets[None, :] // 64,
                mask=valid[:, None] & nope_mask[None, :],
                other=127,
            )
            scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)
            k_nope = x_fp8.to(tl.bfloat16) * scales.to(tl.bfloat16)
            k_nope = tl.where(valid[:, None] & nope_mask[None, :], k_nope, zero_nope)
            k_nope = tl.where(k_nope == k_nope, k_nope, zero_nope)

            rope_ptr = (token_data_ptr + 448).to(tl.pointer_type(tl.bfloat16))
            k_rope = tl.load(
                rope_ptr[:, None] + rope_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            k_rope = tl.where(valid[:, None], k_rope, zero_rope)
            k_rope = tl.where(k_rope == k_rope, k_rope, zero_rope)

            scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_rope, tl.trans(k_rope))
            scores *= sm_scale * 1.4426950408889634
            scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)
            m_block = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(scores - m_new[:, None])
            p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_nope = acc_nope * alpha[:, None] + tl.dot(p.to(k_nope.dtype), k_nope)
            acc_rope = acc_rope * alpha[:, None] + tl.dot(p.to(k_rope.dtype), k_rope)
            m_i = m_new

    sink = tl.load(attn_sink_ptr + head_offsets, mask=head_mask, other=neg_large)
    sink = sink.to(tl.float32) * 1.4426950408889634
    m_final = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - m_final)
    l_final = l_i * alpha + tl.exp2(sink - m_final)
    denom = tl.maximum(l_final, 1.0e-30)
    out_nope = (acc_nope * alpha[:, None]) / denom[:, None]
    out_rope = (acc_rope * alpha[:, None]) / denom[:, None]

    out_row_ptr = (
        out_ptr + token_idx * out_token_stride + head_offsets[:, None] * out_head_stride
    )
    tl.store(
        out_row_ptr + nope_offsets[None, :],
        out_nope,
        mask=head_mask[:, None] & nope_mask[None, :],
    )
    tl.store(
        out_row_ptr + 448 + rope_offsets[None, :],
        out_rope,
        mask=head_mask[:, None],
    )


@triton.jit
def _fp8_sparse_qk_lse_kernel(
    q_ptr,
    q_positions_ptr,
    q_cos_sin_cache_ptr,
    compressed_cache_ptr,
    compressed_indices_ptr,
    compressed_lens_ptr,
    swa_cache_ptr,
    swa_indices_ptr,
    swa_lens_ptr,
    attn_sink_ptr,
    scores_ptr,
    lse_ptr,
    q_token_stride: tl.int64,
    q_head_stride: tl.int64,
    compressed_cache_block_stride: tl.int64,
    compressed_indices_token_stride: tl.int64,
    compressed_indices_slot_stride: tl.int64,
    swa_cache_block_stride: tl.int64,
    swa_indices_token_stride: tl.int64,
    swa_indices_slot_stride: tl.int64,
    scores_token_stride: tl.int64,
    scores_head_stride: tl.int64,
    lse_token_stride: tl.int64,
    compressed_num_rows,
    swa_num_rows,
    compressed_block_size,
    swa_block_size,
    compressed_width,
    swa_width,
    sm_scale,
    qnorm_eps: tl.constexpr,
    num_heads,
    QNORM_IN_QK: tl.constexpr,
    HAS_COMPRESSED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Stage 1: materialize log2 QK scores and per-head sink-aware LSE."""
    token_idx = tl.program_id(0)
    head_block = tl.program_id(1)
    head_offsets = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head_offsets < num_heads
    nope_offsets = tl.arange(0, 512)
    nope_mask = nope_offsets < 448
    rope_offsets = tl.arange(0, 64)
    q_row_ptr = (
        q_ptr + token_idx * q_token_stride + head_offsets[:, None] * q_head_stride
    )
    if QNORM_IN_QK:
        q_raw = tl.load(
            q_row_ptr + nope_offsets[None, :],
            mask=head_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        sq_sum = tl.sum(q_raw * q_raw, axis=1)
        rms = tl.rsqrt(sq_sum / 512 + qnorm_eps)
        q_nope = (q_raw * rms[:, None]).to(tl.bfloat16)
        q_nope = tl.where(nope_mask[None, :], q_nope, 0.0)

        pos = tl.load(q_positions_ptr + token_idx).to(tl.int64)
        rope_pair_idx = tl.arange(0, 32)
        cos_val = tl.load(q_cos_sin_cache_ptr + pos * 64 + rope_pair_idx).to(
            tl.float32
        )
        sin_val = tl.load(
            q_cos_sin_cache_ptr + pos * 64 + 32 + rope_pair_idx
        ).to(tl.float32)
        q_even = tl.load(
            q_row_ptr + (448 + rope_pair_idx * 2)[None, :],
            mask=head_mask[:, None],
            other=0.0,
        ).to(tl.float32) * rms[:, None]
        q_odd = tl.load(
            q_row_ptr + (448 + rope_pair_idx * 2 + 1)[None, :],
            mask=head_mask[:, None],
            other=0.0,
        ).to(tl.float32) * rms[:, None]
        q_new_even = q_even * cos_val[None, :] - q_odd * sin_val[None, :]
        q_new_odd = q_even * sin_val[None, :] + q_odd * cos_val[None, :]
        q_rope = tl.interleave(q_new_even, q_new_odd).to(tl.bfloat16)
    else:
        q_nope = tl.load(
            q_row_ptr + nope_offsets[None, :],
            mask=head_mask[:, None] & nope_mask[None, :],
            other=0.0,
        )
        q_rope = tl.load(
            q_row_ptr + 448 + rope_offsets[None, :],
            mask=head_mask[:, None],
            other=0.0,
        )
    neg_large = -1.0e30
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    k_offsets = tl.arange(0, BLOCK_K)
    zero_nope = tl.zeros((BLOCK_K, 512), dtype=tl.bfloat16)
    zero_rope = tl.zeros((BLOCK_K, 64), dtype=tl.bfloat16)

    swa_len = tl.minimum(tl.load(swa_lens_ptr + token_idx), swa_width)
    for k_start in tl.range(0, swa_len, BLOCK_K):
        k_pos = k_start + k_offsets
        in_range = k_pos < swa_len
        slots = tl.load(
            swa_indices_ptr
            + token_idx * swa_indices_token_stride
            + k_pos * swa_indices_slot_stride,
            mask=in_range,
            other=-1,
        )
        valid = in_range & (slots >= 0) & (slots < swa_num_rows)
        safe_slots = tl.where(valid, slots, 0).to(tl.int64)
        block_idx = safe_slots // swa_block_size
        pos_in_block = safe_slots % swa_block_size
        cache_block_ptr = swa_cache_ptr + block_idx * swa_cache_block_stride
        token_data_ptr = cache_block_ptr + pos_in_block * 576
        token_scale_ptr = cache_block_ptr + swa_block_size * 576 + pos_in_block * 8
        x_uint8 = tl.load(
            token_data_ptr[:, None] + nope_offsets[None, :],
            mask=valid[:, None] & nope_mask[None, :],
            other=0,
        )
        x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
        encoded_scales = tl.load(
            token_scale_ptr[:, None] + nope_offsets[None, :] // 64,
            mask=valid[:, None] & nope_mask[None, :],
            other=127,
        )
        scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)
        k_nope = x_fp8.to(tl.bfloat16) * scales.to(tl.bfloat16)
        k_nope = tl.where(valid[:, None] & nope_mask[None, :], k_nope, zero_nope)
        k_nope = tl.where(k_nope == k_nope, k_nope, zero_nope)
        rope_ptr = (token_data_ptr + 448).to(tl.pointer_type(tl.bfloat16))
        k_rope = tl.load(
            rope_ptr[:, None] + rope_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k_rope = tl.where(valid[:, None], k_rope, zero_rope)
        k_rope = tl.where(k_rope == k_rope, k_rope, zero_rope)
        scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_rope, tl.trans(k_rope))
        scores *= sm_scale * 1.4426950408889634
        scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)
        tl.store(
            scores_ptr
            + token_idx * scores_token_stride
            + head_offsets[:, None] * scores_head_stride
            + compressed_width
            + k_pos[None, :],
            scores,
            mask=head_mask[:, None] & valid[None, :],
        )
        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    if HAS_COMPRESSED:
        compressed_len = tl.minimum(
            tl.load(compressed_lens_ptr + token_idx), compressed_width
        )
        for k_start in tl.range(0, compressed_len, BLOCK_K):
            k_pos = k_start + k_offsets
            in_range = k_pos < compressed_len
            slots = tl.load(
                compressed_indices_ptr
                + token_idx * compressed_indices_token_stride
                + k_pos * compressed_indices_slot_stride,
                mask=in_range,
                other=-1,
            )
            valid = in_range & (slots >= 0) & (slots < compressed_num_rows)
            safe_slots = tl.where(valid, slots, 0).to(tl.int64)
            block_idx = safe_slots // compressed_block_size
            pos_in_block = safe_slots % compressed_block_size
            cache_block_ptr = (
                compressed_cache_ptr + block_idx * compressed_cache_block_stride
            )
            token_data_ptr = cache_block_ptr + pos_in_block * 576
            token_scale_ptr = (
                cache_block_ptr + compressed_block_size * 576 + pos_in_block * 8
            )
            x_uint8 = tl.load(
                token_data_ptr[:, None] + nope_offsets[None, :],
                mask=valid[:, None] & nope_mask[None, :],
                other=0,
            )
            x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
            encoded_scales = tl.load(
                token_scale_ptr[:, None] + nope_offsets[None, :] // 64,
                mask=valid[:, None] & nope_mask[None, :],
                other=127,
            )
            scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)
            k_nope = x_fp8.to(tl.bfloat16) * scales.to(tl.bfloat16)
            k_nope = tl.where(valid[:, None] & nope_mask[None, :], k_nope, zero_nope)
            k_nope = tl.where(k_nope == k_nope, k_nope, zero_nope)
            rope_ptr = (token_data_ptr + 448).to(tl.pointer_type(tl.bfloat16))
            k_rope = tl.load(
                rope_ptr[:, None] + rope_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            k_rope = tl.where(valid[:, None], k_rope, zero_rope)
            k_rope = tl.where(k_rope == k_rope, k_rope, zero_rope)
            scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_rope, tl.trans(k_rope))
            scores *= sm_scale * 1.4426950408889634
            scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)
            tl.store(
                scores_ptr
                + token_idx * scores_token_stride
                + head_offsets[:, None] * scores_head_stride
                + k_pos[None, :],
                scores,
                mask=head_mask[:, None] & valid[None, :],
            )
            m_block = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(scores - m_new[:, None])
            p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

    sink = tl.load(attn_sink_ptr + head_offsets, mask=head_mask, other=neg_large)
    sink = sink.to(tl.float32) * 1.4426950408889634
    m_final = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - m_final)
    l_final = l_i * alpha + tl.exp2(sink - m_final)
    lse = m_final + tl.log2(tl.maximum(l_final, 1.0e-30))
    tl.store(
        lse_ptr + token_idx * lse_token_stride + head_offsets,
        lse,
        mask=head_mask,
    )


@triton.jit
def _fp8_sparse_pv_kernel(
    compressed_cache_ptr,
    compressed_indices_ptr,
    compressed_lens_ptr,
    swa_cache_ptr,
    swa_indices_ptr,
    swa_lens_ptr,
    scores_ptr,
    lse_ptr,
    out_ptr,
    compressed_cache_block_stride: tl.int64,
    compressed_indices_token_stride: tl.int64,
    compressed_indices_slot_stride: tl.int64,
    swa_cache_block_stride: tl.int64,
    swa_indices_token_stride: tl.int64,
    swa_indices_slot_stride: tl.int64,
    scores_token_stride: tl.int64,
    scores_head_stride: tl.int64,
    lse_token_stride: tl.int64,
    out_token_stride: tl.int64,
    out_head_stride: tl.int64,
    compressed_num_rows,
    swa_num_rows,
    compressed_block_size,
    swa_block_size,
    compressed_width,
    swa_width,
    num_heads,
    HAS_COMPRESSED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Stage 2: consume saved probabilities with a small tiled PV accumulator."""
    token_idx = tl.program_id(0)
    head_block = tl.program_id(1)
    d_block = tl.program_id(2)
    head_offsets = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head_offsets < num_heads
    d_offsets = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    k_offsets = tl.arange(0, BLOCK_K)
    lse = tl.load(
        lse_ptr + token_idx * lse_token_stride + head_offsets,
        mask=head_mask,
        other=0.0,
    )
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

    swa_len = tl.minimum(tl.load(swa_lens_ptr + token_idx), swa_width)
    for k_start in tl.range(0, swa_len, BLOCK_K):
        k_pos = k_start + k_offsets
        in_range = k_pos < swa_len
        slots = tl.load(
            swa_indices_ptr
            + token_idx * swa_indices_token_stride
            + k_pos * swa_indices_slot_stride,
            mask=in_range,
            other=-1,
        )
        valid = in_range & (slots >= 0) & (slots < swa_num_rows)
        safe_slots = tl.where(valid, slots, 0).to(tl.int64)
        block_idx = safe_slots // swa_block_size
        pos_in_block = safe_slots % swa_block_size
        cache_block_ptr = swa_cache_ptr + block_idx * swa_cache_block_stride
        token_data_ptr = cache_block_ptr + pos_in_block * 576
        token_scale_ptr = cache_block_ptr + swa_block_size * 576 + pos_in_block * 8
        scores = tl.load(
            scores_ptr
            + token_idx * scores_token_stride
            + head_offsets[:, None] * scores_head_stride
            + compressed_width
            + k_pos[None, :],
            mask=head_mask[:, None] & valid[None, :],
            other=-1.0e30,
        )
        p = tl.exp2(scores - lse[:, None])
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        if d_block < 7:
            x_uint8 = tl.load(
                token_data_ptr[:, None] + d_offsets[None, :],
                mask=valid[:, None],
                other=0,
            )
            x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
            encoded_scale = tl.load(token_scale_ptr + d_block, mask=valid, other=127)
            scale = tl.exp2(encoded_scale.to(tl.float32) - 127.0)
            v = x_fp8.to(tl.bfloat16) * scale[:, None].to(tl.bfloat16)
        else:
            rope_ptr = (token_data_ptr + 448).to(tl.pointer_type(tl.bfloat16))
            v = tl.load(
                rope_ptr[:, None] + (d_offsets - 448)[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        v = tl.where(valid[:, None], v, 0.0)
        v = tl.where(v == v, v, 0.0)
        acc += tl.dot(p.to(v.dtype), v)

    if HAS_COMPRESSED:
        compressed_len = tl.minimum(
            tl.load(compressed_lens_ptr + token_idx), compressed_width
        )
        for k_start in tl.range(0, compressed_len, BLOCK_K):
            k_pos = k_start + k_offsets
            in_range = k_pos < compressed_len
            slots = tl.load(
                compressed_indices_ptr
                + token_idx * compressed_indices_token_stride
                + k_pos * compressed_indices_slot_stride,
                mask=in_range,
                other=-1,
            )
            valid = in_range & (slots >= 0) & (slots < compressed_num_rows)
            safe_slots = tl.where(valid, slots, 0).to(tl.int64)
            block_idx = safe_slots // compressed_block_size
            pos_in_block = safe_slots % compressed_block_size
            cache_block_ptr = (
                compressed_cache_ptr + block_idx * compressed_cache_block_stride
            )
            token_data_ptr = cache_block_ptr + pos_in_block * 576
            token_scale_ptr = (
                cache_block_ptr + compressed_block_size * 576 + pos_in_block * 8
            )
            scores = tl.load(
                scores_ptr
                + token_idx * scores_token_stride
                + head_offsets[:, None] * scores_head_stride
                + k_pos[None, :],
                mask=head_mask[:, None] & valid[None, :],
                other=-1.0e30,
            )
            p = tl.exp2(scores - lse[:, None])
            p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
            if d_block < 7:
                x_uint8 = tl.load(
                    token_data_ptr[:, None] + d_offsets[None, :],
                    mask=valid[:, None],
                    other=0,
                )
                x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
                encoded_scale = tl.load(
                    token_scale_ptr + d_block, mask=valid, other=127
                )
                scale = tl.exp2(encoded_scale.to(tl.float32) - 127.0)
                v = x_fp8.to(tl.bfloat16) * scale[:, None].to(tl.bfloat16)
            else:
                rope_ptr = (token_data_ptr + 448).to(tl.pointer_type(tl.bfloat16))
                v = tl.load(
                    rope_ptr[:, None] + (d_offsets - 448)[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
            v = tl.where(valid[:, None], v, 0.0)
            v = tl.where(v == v, v, 0.0)
            acc += tl.dot(p.to(v.dtype), v)

    tl.store(
        out_ptr
        + token_idx * out_token_stride
        + head_offsets[:, None] * out_head_stride
        + d_offsets[None, :],
        acc,
        mask=head_mask[:, None],
    )


def split_fp8_sparse_attention(
    q: torch.Tensor,
    compressed_cache: torch.Tensor | None,
    compressed_indices: torch.Tensor | None,
    compressed_lens: torch.Tensor | None,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    attn_sink: torch.Tensor,
    sm_scale: float,
    out: torch.Tensor,
    block_h: int | None = None,
    qk_num_warps: int | None = None,
    pv_num_warps: int | None = None,
    raw_q_positions: torch.Tensor | None = None,
    q_cos_sin_cache: torch.Tensor | None = None,
    qnorm_eps: float | None = None,
    scores_out: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
) -> None:
    """Run direct FP8 QK followed by a 64-wide tiled PV stage."""
    assert q.ndim == 3 and q.shape[-1] == OUTPUT_DIM
    assert q.stride(-1) == 1
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert out.stride(-1) == 1
    assert swa_cache.ndim == 3 and swa_cache.dtype == torch.uint8
    assert swa_indices.ndim == 2 and swa_indices.dtype == torch.int32
    assert swa_indices.shape[0] == q.shape[0]
    assert swa_lens.ndim == 1 and swa_lens.shape[0] == q.shape[0]
    assert attn_sink.ndim == 1 and attn_sink.shape[0] >= q.shape[1]
    assert attn_sink.is_contiguous()
    has_compressed = compressed_cache is not None
    if has_compressed:
        assert compressed_indices is not None and compressed_lens is not None
        assert compressed_indices.ndim == 2 and compressed_indices.dtype == torch.int32
        assert compressed_indices.shape[0] == q.shape[0]
        assert compressed_lens.ndim == 1
        assert compressed_lens.shape[0] == q.shape[0]
        assert compressed_cache.ndim == 3
        assert compressed_cache.dtype == torch.uint8
        compressed_width = compressed_indices.shape[1]
    else:
        compressed_cache = swa_cache
        compressed_indices = swa_indices
        compressed_lens = swa_lens
        compressed_width = 0
    assert compressed_cache is not None
    assert compressed_indices is not None
    assert compressed_lens is not None

    total_width = compressed_width + swa_indices.shape[1]
    qnorm_in_qk = raw_q_positions is not None
    assert qnorm_in_qk == (q_cos_sin_cache is not None)
    assert qnorm_in_qk == (qnorm_eps is not None)
    if qnorm_in_qk:
        assert raw_q_positions is not None and q_cos_sin_cache is not None
        assert raw_q_positions.shape == (q.shape[0],)
        assert raw_q_positions.dtype == torch.int64
        assert q_cos_sin_cache.ndim == 2 and q_cos_sin_cache.shape[1] == 64
    else:
        raw_q_positions = q.new_empty((1,), dtype=torch.int64)
        q_cos_sin_cache = q.new_empty((1, 64))
        qnorm_eps = 0.0

    expected_scores_shape = (q.shape[0], q.shape[1], total_width)
    if scores_out is None:
        scores = torch.empty(
            expected_scores_shape, dtype=torch.float32, device=q.device
        )
    else:
        assert scores_out.shape == expected_scores_shape
        assert scores_out.dtype == torch.float32
        scores = scores_out
    if lse_out is None:
        lse = torch.empty(
            (q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device
        )
    else:
        assert lse_out.shape == (q.shape[0], q.shape[1])
        assert lse_out.dtype == torch.float32
        lse = lse_out
    block_h = SPLIT_FP8_BLOCK_H if block_h is None else block_h
    qk_num_warps = (
        SPLIT_FP8_QK_NUM_WARPS if qk_num_warps is None else qk_num_warps
    )
    pv_num_warps = (
        SPLIT_FP8_PV_NUM_WARPS if pv_num_warps is None else pv_num_warps
    )
    assert block_h in (4, 8, 16)
    assert qk_num_warps in (4, 8, 16)
    assert pv_num_warps in (4, 8, 16)
    block_k = 16
    head_blocks = triton.cdiv(q.shape[1], block_h)
    common = dict(
        compressed_cache_block_stride=compressed_cache.stride(0),
        compressed_indices_token_stride=compressed_indices.stride(0),
        compressed_indices_slot_stride=compressed_indices.stride(1),
        swa_cache_block_stride=swa_cache.stride(0),
        swa_indices_token_stride=swa_indices.stride(0),
        swa_indices_slot_stride=swa_indices.stride(1),
        scores_token_stride=scores.stride(0),
        scores_head_stride=scores.stride(1),
        lse_token_stride=lse.stride(0),
        compressed_num_rows=compressed_cache.shape[0] * compressed_cache.shape[1],
        swa_num_rows=swa_cache.shape[0] * swa_cache.shape[1],
        compressed_block_size=compressed_cache.shape[1],
        swa_block_size=swa_cache.shape[1],
        compressed_width=compressed_width,
        swa_width=swa_indices.shape[1],
        num_heads=q.shape[1],
        HAS_COMPRESSED=has_compressed,
        BLOCK_H=block_h,
        BLOCK_K=block_k,
    )
    _fp8_sparse_qk_lse_kernel[(q.shape[0], head_blocks)](
        q,
        raw_q_positions,
        q_cos_sin_cache,
        compressed_cache,
        compressed_indices,
        compressed_lens,
        swa_cache,
        swa_indices,
        swa_lens,
        attn_sink,
        scores,
        lse,
        q_token_stride=q.stride(0),
        q_head_stride=q.stride(1),
        sm_scale=sm_scale,
        qnorm_eps=qnorm_eps,
        QNORM_IN_QK=qnorm_in_qk,
        **common,
        num_warps=qk_num_warps,
    )
    _fp8_sparse_pv_kernel[(q.shape[0], head_blocks, 8)](
        compressed_cache,
        compressed_indices,
        compressed_lens,
        swa_cache,
        swa_indices,
        swa_lens,
        scores,
        lse,
        out,
        out_token_stride=out.stride(0),
        out_head_stride=out.stride(1),
        **common,
        BLOCK_D=64,
        num_warps=pv_num_warps,
    )


def direct_fp8_sparse_attention(
    q: torch.Tensor,
    compressed_cache: torch.Tensor | None,
    compressed_indices: torch.Tensor | None,
    compressed_lens: torch.Tensor | None,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    attn_sink: torch.Tensor,
    sm_scale: float,
    out: torch.Tensor,
    block_h: int | None = None,
    num_warps: int | None = None,
) -> None:
    """Run sparse MLA directly from FP8 caches without a BF16 workspace."""
    assert q.ndim == 3 and q.shape[-1] == OUTPUT_DIM
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert swa_indices.ndim == 2 and swa_indices.shape[0] == q.shape[0]
    assert swa_indices.dtype == torch.int32
    assert swa_lens.ndim == 1 and swa_lens.shape[0] == q.shape[0]
    assert attn_sink.ndim == 1 and attn_sink.shape[0] >= q.shape[1]
    assert attn_sink.is_contiguous()

    has_compressed = compressed_cache is not None
    if has_compressed:
        assert compressed_indices is not None and compressed_lens is not None
        assert compressed_indices.ndim == 2
        assert compressed_indices.shape[0] == q.shape[0]
        assert compressed_indices.dtype == torch.int32
        assert compressed_lens.ndim == 1
        assert compressed_lens.shape[0] == q.shape[0]
    else:
        compressed_cache = swa_cache
        compressed_indices = swa_indices
        compressed_lens = swa_lens

    assert compressed_cache is not None
    assert compressed_indices is not None
    assert compressed_lens is not None
    block_h = DIRECT_FP8_BLOCK_H if block_h is None else block_h
    num_warps = DIRECT_FP8_NUM_WARPS if num_warps is None else num_warps
    assert block_h in (4, 8, 16)
    assert num_warps in (4, 8, 16)
    block_k = 16
    _fp8_sparse_attn_decode_kernel[(q.shape[0], triton.cdiv(q.shape[1], block_h))](
        q,
        compressed_cache,
        compressed_indices,
        compressed_lens,
        swa_cache,
        swa_indices,
        swa_lens,
        attn_sink,
        out,
        q_token_stride=q.stride(0),
        q_head_stride=q.stride(1),
        compressed_cache_block_stride=compressed_cache.stride(0),
        compressed_indices_token_stride=compressed_indices.stride(0),
        compressed_indices_slot_stride=compressed_indices.stride(1),
        swa_cache_block_stride=swa_cache.stride(0),
        swa_indices_token_stride=swa_indices.stride(0),
        swa_indices_slot_stride=swa_indices.stride(1),
        out_token_stride=out.stride(0),
        out_head_stride=out.stride(1),
        compressed_num_rows=compressed_cache.shape[0] * compressed_cache.shape[1],
        swa_num_rows=swa_cache.shape[0] * swa_cache.shape[1],
        compressed_block_size=compressed_cache.shape[1],
        swa_block_size=swa_cache.shape[1],
        sm_scale=sm_scale,
        num_heads=q.shape[1],
        HAS_COMPRESSED=has_compressed,
        BLOCK_H=block_h,
        BLOCK_K=block_k,
        num_warps=num_warps,
    )


@triton.jit
def _dequant_gather_slots_kernel(
    # Output workspace: [total_slots, OUTPUT_DIM] bf16
    out_ptr,
    # FP8 paged cache base pointer (uint8 flat)
    cache_ptr,
    # Global slot indices: [total_slots] int32
    indices_ptr,
    # Output layout in BF16 elements. Programs are logically arranged as
    # [num_tokens, slots_per_token] and may write into a subrange of a wider
    # per-token workspace.
    out_token_stride: tl.int64,
    out_slot_stride: tl.int64,
    slots_per_token: tl.constexpr,
    out_slot_offset: tl.constexpr,
    indices_token_stride: tl.int64,
    indices_slot_stride: tl.int64,
    # Cache geometry
    cache_block_size: tl.constexpr,
    token_data_size: tl.constexpr,  # 576
    block_stride: tl.int64,  # k_cache.stride(0) — total uint8 per block
    fp8_dim: tl.constexpr,  # 448
    bf16_dim: tl.constexpr,  # 64
    scale_dim: tl.constexpr,  # 8
    quant_block: tl.constexpr,  # 64
    output_dim: tl.constexpr,  # 512
    n_quant_blocks: tl.constexpr,  # 7
):
    """Dequantize scattered FP8 slots into a flat BF16 workspace.

    Grid: [total_slots] — one program per slot to gather.

    Cache block layout (block_size tokens):
      [0, block_size*576): Token data, each token 448 FP8 + 128 BF16
      [block_size*576, block_size*576 + block_size*8): Scales
    """
    pid = tl.program_id(0)
    token_idx = pid // slots_per_token
    slot_in_token = pid % slots_per_token

    # Load global slot index
    slot_idx = tl.load(
        indices_ptr
        + token_idx * indices_token_stride
        + slot_in_token * indices_slot_stride
    ).to(tl.int64)

    out_row_ptr = (
        out_ptr
        + token_idx * out_token_stride
        + (out_slot_offset + slot_in_token) * out_slot_stride
    )

    # Handle invalid slots (index < 0): write zeros
    if slot_idx < 0:
        zero = tl.zeros([quant_block], dtype=tl.bfloat16)
        for i in tl.static_range(0, 512, 64):
            offsets = i + tl.arange(0, quant_block)
            mask = offsets < output_dim
            tl.store(out_row_ptr + offsets, zero, mask=mask)
        return

    # Compute block and position within block
    block_idx = slot_idx // cache_block_size
    pos_in_block = slot_idx % cache_block_size

    # Block base pointer
    block_base = cache_ptr + block_idx * block_stride

    # Token data: at offset pos_in_block * token_data_size within block
    token_data_ptr = block_base + pos_in_block * token_data_size

    # Scale: after all token data, at offset
    # cache_block_size * token_data_size + pos_in_block * scale_dim
    scale_region_offset = tl.cast(cache_block_size, tl.int64) * token_data_size
    token_scale_ptr = block_base + scale_region_offset + pos_in_block * scale_dim

    # ========== Dequantize FP8 portion (448 elements) ==========
    for qblock_idx in tl.static_range(n_quant_blocks):
        qblock_start = qblock_idx * quant_block
        offsets = qblock_start + tl.arange(0, quant_block)
        mask = offsets < fp8_dim

        # Load FP8 as uint8 and bitcast
        x_uint8 = tl.load(token_data_ptr + offsets, mask=mask, other=0)
        x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
        x_float = x_fp8.to(tl.float32)

        # Load UE8M0 scale: scale = 2^(stored_value - 127)
        encoded_scale = tl.load(token_scale_ptr + qblock_idx)
        exponent = encoded_scale.to(tl.float32) - 127.0
        scale = tl.exp2(exponent)

        # Dequantize and store as bf16
        x_dequant = x_float * scale
        tl.store(out_row_ptr + offsets, x_dequant.to(tl.bfloat16), mask=mask)

    # ========== Copy BF16 portion (64 elements) directly ==========
    bf16_src_ptr = (token_data_ptr + fp8_dim).to(tl.pointer_type(tl.bfloat16))
    bf16_out_ptr = (out_row_ptr + fp8_dim).to(tl.pointer_type(tl.bfloat16))

    for j in tl.static_range(bf16_dim // 16):
        chunk_offsets = j * 16 + tl.arange(0, 16)
        bf16_vals = tl.load(bf16_src_ptr + chunk_offsets)
        tl.store(bf16_out_ptr + chunk_offsets, bf16_vals)


def dequant_gather_slots(
    out: torch.Tensor,  # [total_slots, 512] bf16, pre-allocated
    cache: torch.Tensor,  # [num_blocks, block_size, head_bytes] uint8
    indices: torch.Tensor,  # [total_slots] int32, global slot IDs
    cache_block_size: int,  # block_size for this cache
) -> None:
    """Dequantize FP8 UE8M0 pages at scattered slot indices into bf16."""
    total_slots = indices.shape[0]
    if total_slots == 0:
        return

    block_stride = cache.stride(0)

    _dequant_gather_slots_kernel[(total_slots,)](
        out,
        cache,
        indices,
        out_token_stride=out.stride(0) * total_slots,
        out_slot_stride=out.stride(0),
        slots_per_token=total_slots,
        out_slot_offset=0,
        indices_token_stride=indices.stride(0) * total_slots,
        indices_slot_stride=indices.stride(0),
        cache_block_size=cache_block_size,
        token_data_size=TOKEN_DATA_SIZE,
        block_stride=block_stride,
        fp8_dim=TOKEN_FP8_DIM,
        bf16_dim=TOKEN_BF16_DIM,
        scale_dim=TOKEN_SCALE_DIM,
        quant_block=QUANT_BLOCK_SIZE,
        output_dim=OUTPUT_DIM,
        n_quant_blocks=7,
    )


def dequant_gather_slots_into_workspace(
    workspace: torch.Tensor,  # [num_tokens, total_width, 512] bf16
    cache: torch.Tensor,
    indices: torch.Tensor,  # [num_tokens, slots_per_token] int32
    cache_block_size: int,
    out_slot_offset: int,
) -> None:
    """Dequantize scattered cache slots directly into a workspace subrange."""
    assert (
        workspace.dim() == 3
        and workspace.shape[-1] == OUTPUT_DIM
        and workspace.stride(-1) == 1
    )
    assert indices.dim() == 2 and indices.shape[0] == workspace.shape[0]
    assert indices.dtype == torch.int32
    slots_per_token = indices.shape[1]
    total_slots = indices.numel()
    if total_slots == 0:
        return
    assert out_slot_offset + slots_per_token <= workspace.shape[1]

    _dequant_gather_slots_kernel[(total_slots,)](
        workspace,
        cache,
        indices,
        out_token_stride=workspace.stride(0),
        out_slot_stride=workspace.stride(1),
        slots_per_token=slots_per_token,
        out_slot_offset=out_slot_offset,
        indices_token_stride=indices.stride(0),
        indices_slot_stride=indices.stride(1),
        cache_block_size=cache_block_size,
        token_data_size=TOKEN_DATA_SIZE,
        block_stride=cache.stride(0),
        fp8_dim=TOKEN_FP8_DIM,
        bf16_dim=TOKEN_BF16_DIM,
        scale_dim=TOKEN_SCALE_DIM,
        quant_block=QUANT_BLOCK_SIZE,
        output_dim=OUTPUT_DIM,
        n_quant_blocks=7,
    )


def _pack_workspace_indices(
    num_tokens: int,
    max_topk: int,
    max_swa: int,
    topk_lens: torch.Tensor | None,
    swa_lens: torch.Tensor,
) -> torch.Tensor:
    """Build sentinel-padded indices into the per-token KV workspace."""
    block_n = 16
    k_total = max_topk + max_swa
    padded_k_total = (k_total + block_n - 1) // block_n * block_n
    device = swa_lens.device
    combined_indices = torch.full(
        (num_tokens, padded_k_total),
        fill_value=-1,
        dtype=torch.int32,
        device=device,
    )
    token_offsets = torch.arange(num_tokens, device=device, dtype=torch.int32)
    token_offsets *= k_total

    if topk_lens is not None:
        topk_range = torch.arange(max_topk, device=device, dtype=torch.int32)
        topk_range = topk_range.unsqueeze(0)
        topk_valid = topk_range < topk_lens.unsqueeze(1)
        topk_indices = token_offsets.unsqueeze(1) + topk_range
        combined_indices[:, :max_topk] = torch.where(topk_valid, topk_indices, -1)

        swa_range = torch.arange(max_swa, device=device, dtype=torch.int32)
        swa_range = swa_range.unsqueeze(0)
        swa_valid = swa_range < swa_lens.unsqueeze(1)
        swa_indices = token_offsets.unsqueeze(1) + max_topk + swa_range
        swa_indices = torch.where(swa_valid, swa_indices, -1)
        swa_positions = topk_lens.unsqueeze(1) + swa_range
        combined_indices.scatter_(1, swa_positions.to(torch.int64), swa_indices)
    else:
        swa_range = torch.arange(max_swa, device=device, dtype=torch.int32)
        swa_range = swa_range.unsqueeze(0)
        swa_valid = swa_range < swa_lens.unsqueeze(1)
        swa_indices = token_offsets.unsqueeze(1) + swa_range
        combined_indices[:, :max_swa] = torch.where(swa_valid, swa_indices, -1)

    return combined_indices


def xpu_sparse_decode_fp8(
    q: torch.Tensor,  # [num_tokens, num_heads, head_dim]
    kv_cache: torch.Tensor | None,  # [num_blocks, block_size, head_bytes] uint8
    swa_kv_cache: torch.Tensor,  # [num_blocks, swa_block_size, head_bytes] uint8
    swa_only: bool,
    topk_indices: torch.Tensor | None,  # [num_tokens, 1, topk] global slot IDs
    topk_lens: torch.Tensor | None,
    swa_indices: torch.Tensor,  # [num_tokens, 1, swa_k] global slot IDs
    swa_lens: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    out: torch.Tensor,  # [num_tokens, num_heads, head_dim]
) -> None:
    """XPU decode: dequant FP8 pages to BF16, then BF16 sparse MLA attention.

    Keeps external FP8 KV cache layout identical to CUDA/ROCm.
    Performance is slower due to on-the-fly dequant, but correctness is
    guaranteed by reusing the validated BF16 attention kernel.
    """
    num_tokens = q.shape[0]
    device = q.device

    # Determine max topk and swa widths
    if not swa_only and topk_indices is not None:
        topk_idx_2d = (
            topk_indices.squeeze(1) if topk_indices.dim() == 3 else topk_indices
        )
        max_topk = topk_idx_2d.shape[1]
    else:
        topk_idx_2d = None
        max_topk = 0

    swa_idx_2d = swa_indices.squeeze(1) if swa_indices.dim() == 3 else swa_indices
    max_swa = swa_idx_2d.shape[1]

    if USE_SPLIT_FP8_ATTENTION or USE_DIRECT_FP8_ATTENTION:
        topk_indices_i32 = None if topk_idx_2d is None else topk_idx_2d.to(torch.int32)
        swa_indices_i32 = swa_idx_2d.to(torch.int32)
        attention_fn = (
            split_fp8_sparse_attention
            if USE_SPLIT_FP8_ATTENTION
            else direct_fp8_sparse_attention
        )
        attention_fn(
            q=q,
            compressed_cache=kv_cache if not swa_only else None,
            compressed_indices=topk_indices_i32,
            compressed_lens=topk_lens if not swa_only else None,
            swa_cache=swa_kv_cache,
            swa_indices=swa_indices_i32,
            swa_lens=swa_lens,
            attn_sink=attn_sink,
            sm_scale=softmax_scale,
            out=out,
        )
        return

    K_total = max_topk + max_swa

    # Allocate flat workspace: [num_tokens * K_total, 512] bf16
    workspace = torch.empty(
        (num_tokens * K_total, OUTPUT_DIM), dtype=torch.bfloat16, device=device
    )
    ws_3d = workspace.view(num_tokens, K_total, OUTPUT_DIM)

    # Dequant+gather topk slots from compressed cache
    if not swa_only and topk_idx_2d is not None and kv_cache is not None:
        topk_indices_i32 = topk_idx_2d.to(torch.int32)
        compressed_block_size = kv_cache.shape[1]
        dequant_gather_slots_into_workspace(
            ws_3d,
            kv_cache,
            topk_indices_i32,
            compressed_block_size,
            out_slot_offset=0,
        )

    # Dequant+gather SWA slots
    swa_indices_i32 = swa_idx_2d.to(torch.int32)
    swa_block_size = swa_kv_cache.shape[1]
    dequant_gather_slots_into_workspace(
        ws_3d,
        swa_kv_cache,
        swa_indices_i32,
        swa_block_size,
        out_slot_offset=max_topk,
    )

    # Build combined indices into the flat workspace.
    # Workspace layout per token t: [topk_0..topk_{max_topk-1}, swa_0..swa_{max_swa-1}]
    # Flat index for token t, position p = t * K_total + p
    #
    # Build packed index table with a static, BLOCK_N-aligned capacity.
    # Each token t: [topk_0..topk_{tlen-1}, swa_0..swa_{slen-1}, -1 padding]
    combined_indices = _pack_workspace_indices(
        num_tokens=num_tokens,
        max_topk=max_topk,
        max_swa=max_swa,
        topk_lens=topk_lens if not swa_only else None,
        swa_lens=swa_lens,
    )

    # Call BF16 sparse MLA kernel
    out_attn, _, _ = triton_bf16_mla_sparse_interface(
        q=q,
        kv=workspace.unsqueeze(1),
        indices=combined_indices.unsqueeze(1),
        sm_scale=softmax_scale,
        d_v=q.shape[-1],
        block_dpe=0,
    )
    out.copy_(out_attn)
