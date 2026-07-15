# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.deepseek_v4.common.ops.cache_utils import (
    quantize_and_insert_k_cache,
)
from vllm.models.deepseek_v4.xpu.xpu_sparse_decode_fp8 import (
    _pack_workspace_indices,
    dequant_gather_slots,
    dequant_gather_slots_into_workspace,
    direct_fp8_sparse_attention,
    split_fp8_sparse_attention,
)
from vllm.v1.attention.ops.xpu_mla_sparse import triton_bf16_mla_sparse_interface


# https://github.com/deepseek-ai/FlashMLA/blob/main/tests/ref.py#L7
def _merge_two_lse(
    lse0: torch.Tensor, lse1: torch.Tensor | None, s_q: int, h_q: int
) -> torch.Tensor:
    if lse1 is None:
        return lse0
    else:
        return torch.logsumexp(
            torch.stack([lse0.view(s_q, h_q), lse1.broadcast_to(s_q, h_q)], dim=0),
            dim=0,
        )


# Adapted from https://github.com/deepseek-ai/FlashMLA/blob/main/tests/ref.py#L19
def reference_mla_sparse_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int,
    topk_length: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
    - o: [s_q, h_q, dv]
    - o_fp32: [s_q, h_q, dv]
    - max_logits: [s_q, h_q]
    - lse: [s_q, h_q]
    """
    s_q, h_q, d_qk = q.shape
    s_kv, _, _ = kv.shape
    _, _, topk = indices.shape

    indices = indices.clone().squeeze(1)
    if topk_length is not None:
        mask = torch.arange(topk, device=topk_length.device).unsqueeze(0).broadcast_to(
            s_q, topk
        ) >= topk_length.unsqueeze(1)  # [s_q, topk]
        indices[mask] = -1
    invalid_mask = (indices < 0) | (indices >= s_kv)  # [s_q, topk]
    indices[invalid_mask] = 0

    q = q.float()
    gathered_kv = (
        kv.index_select(dim=0, index=indices.flatten()).reshape(s_q, topk, d_qk).float()
    )  # [s_q, topk, d_qk]
    P = q @ gathered_kv.transpose(1, 2)  # [s_q, h_q, topk]
    P *= sm_scale
    P[invalid_mask.unsqueeze(1).broadcast_to(P.shape)] = float("-inf")

    orig_lse = torch.logsumexp(P, dim=-1)  # [s_q, h_q]
    max_logits = P.max(dim=-1).values  # [s_q, h_q]

    lse_for_o = _merge_two_lse(orig_lse, attn_sink, s_q, h_q)
    if not torch.is_inference_mode_enabled():
        lse_for_o = lse_for_o.clone()
    lse_for_o[lse_for_o == float("-inf")] = float(
        "+inf"
    )  # So that corresponding O will be 0
    s_for_o = torch.exp(P - lse_for_o.unsqueeze(-1))
    out = s_for_o @ gathered_kv[..., :d_v]  # [s_q, h_q, dv]

    lonely_q_mask = orig_lse == float("-inf")  # [s_q, h_q]
    orig_lse[lonely_q_mask] = float("+inf")
    return (out.to(kv.dtype), out, max_logits, orig_lse)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
def test_pack_sparse_decode_workspace_indices():
    device = torch.device("xpu")
    topk_lens = torch.tensor([2, 0, 3], dtype=torch.int32, device=device)
    swa_lens = torch.tensor([1, 2, 0], dtype=torch.int32, device=device)

    actual = _pack_workspace_indices(
        num_tokens=3,
        max_topk=4,
        max_swa=3,
        topk_lens=topk_lens,
        swa_lens=swa_lens,
    )

    expected = torch.full((3, 16), -1, dtype=torch.int32, device=device)
    expected[0, :3] = torch.tensor([0, 1, 4], dtype=torch.int32, device=device)
    expected[1, :2] = torch.tensor([11, 12], dtype=torch.int32, device=device)
    expected[2, :3] = torch.tensor([14, 15, 16], dtype=torch.int32, device=device)
    torch.testing.assert_close(actual, expected)

    swa_only = _pack_workspace_indices(
        num_tokens=3,
        max_topk=0,
        max_swa=3,
        topk_lens=None,
        swa_lens=torch.tensor([1, 3, 0], dtype=torch.int32, device=device),
    )
    expected_swa_only = torch.full((3, 16), -1, dtype=torch.int32, device=device)
    expected_swa_only[0, 0] = 0
    expected_swa_only[1, :3] = torch.tensor([3, 4, 5], dtype=torch.int32, device=device)
    torch.testing.assert_close(swa_only, expected_swa_only)

    # Command graph replay must read the current device-side lengths instead
    # of retaining the dummy values used during capture.
    graph_topk_lens = torch.tensor([0, 1], dtype=torch.int32, device=device)
    graph_swa_lens = torch.tensor([0, 2], dtype=torch.int32, device=device)
    _pack_workspace_indices(2, 4, 3, graph_topk_lens, graph_swa_lens)  # warmup
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        captured = _pack_workspace_indices(2, 4, 3, graph_topk_lens, graph_swa_lens)
    graph.replay()
    torch.xpu.synchronize()

    expected_captured = torch.full((2, 16), -1, dtype=torch.int32, device=device)
    expected_captured[1, :3] = torch.tensor(
        [7, 11, 12], dtype=torch.int32, device=device
    )
    torch.testing.assert_close(captured, expected_captured)

    graph_topk_lens.copy_(torch.tensor([3, 0], dtype=torch.int32, device=device))
    graph_swa_lens.copy_(torch.tensor([1, 3], dtype=torch.int32, device=device))
    graph.replay()
    torch.xpu.synchronize()
    expected_captured.fill_(-1)
    expected_captured[0, :4] = torch.tensor(
        [0, 1, 2, 4], dtype=torch.int32, device=device
    )
    expected_captured[1, :3] = torch.tensor(
        [11, 12, 13], dtype=torch.int32, device=device
    )
    torch.testing.assert_close(captured, expected_captured)
    graph.reset()
    torch.xpu.synchronize()


@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
def test_dequant_gather_writes_workspace_subranges_and_replays():
    device = torch.device("xpu")
    num_tokens = 2
    topk_width = 3
    swa_width = 2
    block_size = 4
    # FP8-DS-MLA cache block: 4 * (576 data + 8 scale) bytes.
    cache = torch.randint(
        0,
        255,
        (3, block_size, 584),
        dtype=torch.uint8,
        device=device,
    )
    # Mirror the C128A narrowed decode view: logical rows are short slices of
    # wider persistent buffers and therefore are not row-contiguous.
    topk_backing = torch.full((num_tokens, 128), -1, dtype=torch.int32, device=device)
    topk_indices = topk_backing[:, :topk_width]
    topk_indices.copy_(
        torch.tensor([[0, 5, -1], [7, 2, 9]], dtype=torch.int32, device=device)
    )
    swa_backing = torch.full((num_tokens, 128), -1, dtype=torch.int32, device=device)
    swa_indices = swa_backing[:, :swa_width]
    swa_indices.copy_(torch.tensor([[3, 8], [-1, 4]], dtype=torch.int32, device=device))

    expected_topk = torch.empty(
        (num_tokens * topk_width, 512), dtype=torch.bfloat16, device=device
    )
    expected_swa = torch.empty(
        (num_tokens * swa_width, 512), dtype=torch.bfloat16, device=device
    )
    dequant_gather_slots(expected_topk, cache, topk_indices.flatten(), block_size)
    dequant_gather_slots(expected_swa, cache, swa_indices.flatten(), block_size)

    workspace = torch.empty(
        (num_tokens, topk_width + swa_width, 512),
        dtype=torch.bfloat16,
        device=device,
    )
    dequant_gather_slots_into_workspace(
        workspace, cache, topk_indices, block_size, out_slot_offset=0
    )
    dequant_gather_slots_into_workspace(
        workspace, cache, swa_indices, block_size, out_slot_offset=topk_width
    )
    torch.testing.assert_close(
        workspace[:, :topk_width],
        expected_topk.view(num_tokens, topk_width, 512),
        equal_nan=True,
    )
    torch.testing.assert_close(
        workspace[:, topk_width:],
        expected_swa.view(num_tokens, swa_width, 512),
        equal_nan=True,
    )

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        dequant_gather_slots_into_workspace(
            workspace, cache, topk_indices, block_size, out_slot_offset=0
        )
        dequant_gather_slots_into_workspace(
            workspace, cache, swa_indices, block_size, out_slot_offset=topk_width
        )
    topk_indices.copy_(
        torch.tensor([[1, -1, 6], [8, 0, 3]], dtype=torch.int32, device=device)
    )
    swa_indices.copy_(torch.tensor([[2, 7], [5, -1]], dtype=torch.int32, device=device))
    graph.replay()
    torch.xpu.synchronize()
    dequant_gather_slots(expected_topk, cache, topk_indices.flatten(), block_size)
    dequant_gather_slots(expected_swa, cache, swa_indices.flatten(), block_size)
    torch.testing.assert_close(
        workspace[:, :topk_width],
        expected_topk.view(num_tokens, topk_width, 512),
        equal_nan=True,
    )
    torch.testing.assert_close(
        workspace[:, topk_width:],
        expected_swa.view(num_tokens, swa_width, 512),
        equal_nan=True,
    )
    graph.reset()
    torch.xpu.synchronize()


@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
def test_direct_fp8_sparse_attention_matches_workspace_and_replays():
    device = torch.device("xpu")
    torch.manual_seed(1234)
    num_tokens = 2
    num_heads = 64
    block_size = 4
    num_rows = 12
    num_blocks = num_rows // block_size

    compressed_values = torch.randn(
        (num_rows, 512), dtype=torch.bfloat16, device=device
    )
    swa_values = torch.randn((num_rows, 512), dtype=torch.bfloat16, device=device)
    compressed_cache = torch.zeros(
        (num_blocks, block_size, 584), dtype=torch.uint8, device=device
    )
    swa_cache = torch.zeros_like(compressed_cache)
    slots = torch.arange(num_rows, dtype=torch.int64, device=device)
    quantize_and_insert_k_cache(
        compressed_values, compressed_cache.view(num_blocks, -1), slots, block_size
    )
    quantize_and_insert_k_cache(
        swa_values, swa_cache.view(num_blocks, -1), slots, block_size
    )

    # Match production's short logical views into wider persistent buffers.
    compressed_backing = torch.full(
        (num_tokens, 128), -1, dtype=torch.int32, device=device
    )
    compressed_indices = compressed_backing[:, :3]
    compressed_indices.copy_(
        torch.tensor([[1, 7, 5], [10, 3, 8]], dtype=torch.int32, device=device)
    )
    swa_backing = torch.full((num_tokens, 128), -1, dtype=torch.int32, device=device)
    swa_indices = swa_backing[:, :4]
    swa_indices.copy_(
        torch.tensor([[2, 9, 4, 6], [11, 0, 5, 7]], dtype=torch.int32, device=device)
    )
    compressed_lens = torch.tensor([2, 3], dtype=torch.int32, device=device)
    swa_lens = torch.tensor([3, 2], dtype=torch.int32, device=device)
    q = torch.randn((num_tokens, num_heads, 512), dtype=torch.bfloat16, device=device)
    attn_sink = torch.linspace(-1.0, 1.0, num_heads, dtype=torch.float32, device=device)
    out = torch.empty_like(q)

    def reference() -> torch.Tensor:
        workspace = torch.empty(
            (num_tokens, 7, 512), dtype=torch.bfloat16, device=device
        )
        dequant_gather_slots_into_workspace(
            workspace,
            compressed_cache,
            compressed_indices,
            block_size,
            out_slot_offset=0,
        )
        dequant_gather_slots_into_workspace(
            workspace,
            swa_cache,
            swa_indices,
            block_size,
            out_slot_offset=3,
        )
        packed = _pack_workspace_indices(num_tokens, 3, 4, compressed_lens, swa_lens)
        ref, _, lse = triton_bf16_mla_sparse_interface(
            q,
            workspace.view(-1, 1, 512),
            packed.unsqueeze(1),
            512**-0.5,
            d_v=512,
            block_dpe=0,
        )
        return (ref * torch.sigmoid(lse - attn_sink.unsqueeze(0)).unsqueeze(-1)).to(
            ref.dtype
        )

    direct_fp8_sparse_attention(
        q,
        compressed_cache,
        compressed_indices,
        compressed_lens,
        swa_cache,
        swa_indices,
        swa_lens,
        attn_sink,
        512**-0.5,
        out,
    )
    expected = reference()
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)

    split_out = torch.empty_like(q)
    split_fp8_sparse_attention(
        q,
        compressed_cache,
        compressed_indices,
        compressed_lens,
        swa_cache,
        swa_indices,
        swa_lens,
        attn_sink,
        512**-0.5,
        split_out,
    )
    torch.testing.assert_close(split_out, expected, atol=3e-2, rtol=3e-2)

    tuned_split_out = torch.empty_like(q)
    split_fp8_sparse_attention(
        q,
        compressed_cache,
        compressed_indices,
        compressed_lens,
        swa_cache,
        swa_indices,
        swa_lens,
        attn_sink,
        512**-0.5,
        tuned_split_out,
        block_h=4,
        qk_num_warps=16,
        pv_num_warps=4,
    )
    torch.testing.assert_close(tuned_split_out, split_out, atol=0, rtol=0)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        split_fp8_sparse_attention(
            q,
            compressed_cache,
            compressed_indices,
            compressed_lens,
            swa_cache,
            swa_indices,
            swa_lens,
            attn_sink,
            512**-0.5,
            split_out,
        )
    q.copy_(torch.randn_like(q))
    compressed_indices.copy_(
        torch.tensor([[4, 0, 6], [2, 9, 1]], dtype=torch.int32, device=device)
    )
    swa_indices.copy_(
        torch.tensor([[8, 3, 10, 1], [7, 5, 0, 11]], dtype=torch.int32, device=device)
    )
    compressed_lens.copy_(torch.tensor([3, 1], dtype=torch.int32, device=device))
    swa_lens.copy_(torch.tensor([2, 4], dtype=torch.int32, device=device))
    graph.replay()
    torch.xpu.synchronize()
    expected = reference()
    torch.testing.assert_close(split_out, expected, atol=3e-2, rtol=3e-2)
    graph.reset()
    torch.xpu.synchronize()

    swa_only_lens = torch.tensor([0, 2], dtype=torch.int32, device=device)
    swa_only_out = torch.empty_like(q)
    direct_fp8_sparse_attention(
        q,
        None,
        None,
        None,
        swa_cache,
        swa_indices,
        swa_only_lens,
        attn_sink,
        512**-0.5,
        swa_only_out,
    )
    assert torch.isfinite(swa_only_out).all()
    torch.testing.assert_close(swa_only_out[0], torch.zeros_like(swa_only_out[0]))

    swa_workspace = torch.empty(
        (num_tokens, 4, 512), dtype=torch.bfloat16, device=device
    )
    dequant_gather_slots_into_workspace(
        swa_workspace, swa_cache, swa_indices, block_size, out_slot_offset=0
    )
    swa_packed = _pack_workspace_indices(num_tokens, 0, 4, None, swa_only_lens)
    swa_ref, _, swa_lse = triton_bf16_mla_sparse_interface(
        q,
        swa_workspace.view(-1, 1, 512),
        swa_packed.unsqueeze(1),
        512**-0.5,
        d_v=512,
        block_dpe=0,
    )
    swa_ref = (
        swa_ref * torch.sigmoid(swa_lse - attn_sink.unsqueeze(0)).unsqueeze(-1)
    ).to(swa_ref.dtype)
    torch.testing.assert_close(swa_only_out[1], swa_ref[1], atol=3e-2, rtol=3e-2)
    split_fp8_sparse_attention(
        q,
        None,
        None,
        None,
        swa_cache,
        swa_indices,
        swa_only_lens,
        attn_sink,
        512**-0.5,
        split_out,
    )
    assert torch.isfinite(split_out).all()
    torch.testing.assert_close(split_out[0], torch.zeros_like(split_out[0]))
    torch.testing.assert_close(split_out[1], swa_ref[1], atol=3e-2, rtol=3e-2)

    # Cross the BLOCK_K=16 boundary and ensure active invalid slots are
    # excluded identically by the one-stage and split kernels.
    long_backing = torch.full((num_tokens, 32), -1, dtype=torch.int32, device=device)
    long_indices = long_backing[:, :20]
    repeated = torch.arange(20, dtype=torch.int32, device=device) % num_rows
    long_indices.copy_(repeated.unsqueeze(0).expand(num_tokens, -1))
    long_indices[0, 5] = -1
    long_indices[1, 3] = num_rows + 7
    long_lens = torch.tensor([20, 17], dtype=torch.int32, device=device)
    direct_fp8_sparse_attention(
        q,
        None,
        None,
        None,
        swa_cache,
        long_indices,
        long_lens,
        attn_sink,
        512**-0.5,
        swa_only_out,
    )
    split_fp8_sparse_attention(
        q,
        None,
        None,
        None,
        swa_cache,
        long_indices,
        long_lens,
        attn_sink,
        512**-0.5,
        split_out,
    )
    torch.testing.assert_close(split_out, swa_only_out, atol=3e-2, rtol=3e-2)

    long_indices.fill_(-1)
    no_sink = torch.full_like(attn_sink, -float("inf"))
    direct_fp8_sparse_attention(
        q,
        None,
        None,
        None,
        swa_cache,
        long_indices,
        long_lens,
        no_sink,
        512**-0.5,
        swa_only_out,
    )
    split_fp8_sparse_attention(
        q,
        None,
        None,
        None,
        swa_cache,
        long_indices,
        long_lens,
        no_sink,
        512**-0.5,
        split_out,
    )
    assert torch.isfinite(split_out).all()
    torch.testing.assert_close(split_out, torch.zeros_like(split_out))
    torch.testing.assert_close(split_out, swa_only_out)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
def test_bf16_triton_sparse_mla_masked_chunks():
    device = torch.device("xpu")
    dtype = torch.bfloat16
    q = torch.randn((2, 64, 576), dtype=dtype, device=device)
    kv = torch.randn((4, 1, 576), dtype=dtype, device=device)
    indices = torch.full((2, 1, 32), -1, dtype=torch.int32, device=device)
    indices[0, 0, 16:18] = torch.tensor([1, 3], dtype=torch.int32, device=device)

    out, _, _ = triton_bf16_mla_sparse_interface(q, kv, indices, 576**-0.5, d_v=512)
    reference, _, _, _ = reference_mla_sparse_prefill(
        q, kv, indices, 576**-0.5, d_v=512
    )

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0], reference[0], atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out[1], torch.zeros_like(out[1]))


@pytest.mark.parametrize("device_str", ["xpu"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(
    not torch.xpu.is_available(),
    reason="XPU is required",
)
def test_bf16_triton_sparse_mla(device_str, dtype):
    device = torch.device(device_str)
    s_q = 1
    s_kv = 256
    h_q = 64  # kernel expects multiple of 64
    h_kv = 1
    d_qk = 576
    d_v = 512
    topk = 128

    torch.random.manual_seed(1234)

    q = torch.randn((s_q, h_q, d_qk), dtype=dtype, device=device)
    kv = torch.randn((s_kv, h_kv, d_qk), dtype=dtype, device=device)
    indices = torch.full((s_q, h_kv, topk), -1, dtype=torch.int32, device=device)
    for t in range(s_q):
        for h in range(h_kv):
            i_i = torch.randperm(max(1, t))[:topk]
            indices[t, h, : len(i_i)] = i_i

    sm_scale = d_qk**-0.5

    out, max_logits, lse = triton_bf16_mla_sparse_interface(
        q, kv, indices, sm_scale, d_v
    )
    assert out.shape == (s_q, h_q, d_v)
    assert max_logits.shape == (s_q, h_q)
    assert lse.shape == (s_q, h_q)

    ref_out, ref_out_fp32, ref_max_logits, ref_lse = reference_mla_sparse_prefill(
        q, kv, indices, sm_scale, d_v
    )
    assert torch.allclose(out, ref_out, atol=1e-2, rtol=1e-2)
    assert torch.allclose(max_logits, ref_max_logits, atol=1e-3, rtol=1e-3)
    assert torch.allclose(lse, ref_lse, atol=1e-3, rtol=1e-3)
