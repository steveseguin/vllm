# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side packing for Laguna's signed-INT4/BF16 tile records."""

from __future__ import annotations

import sys

import torch

LAGUNA_INT4_TILE_N = 64
LAGUNA_INT4_GROUP_SIZE = 32
LAGUNA_INT4_WEIGHT_BYTES_PER_RECORD = 1024
LAGUNA_INT4_SCALE_BYTES_PER_RECORD = 128
LAGUNA_INT4_RECORD_BYTES = 1152
LAGUNA_INT4_TILE_RECORD_LAYOUT = "laguna_int4_tile_record_v1"


def uint4b8_to_signed_bytes(packed: torch.Tensor) -> torch.Tensor:
    """Match ``vllm_xpu_kernels.fused_moe_interface.implement_zp``.

    The kernel's compact signed-nibble representation is exactly a high-bit
    flip in each nibble. The caller must apply this only to weight bytes,
    never to the BF16 scale sidecar in a completed record.
    """
    if packed.dtype != torch.uint8:
        raise ValueError("Laguna signed-nibble input must be uint8")
    return torch.bitwise_xor(packed, 0x88)


def pack_gptq_int4_tile_records(
    qweight: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack GPTQ-layout INT4 weights and BF16 group32 scales into records.

    Inputs use the checkpoint/load-time shapes ``[E,K/8,N]`` int32 and
    ``[E,K/32,N]`` BF16. The two outputs alias one exact-size allocation:
    an int8 owner shaped ``[E,N,18*K/32]`` and a BF16 ABI alias shaped
    ``[E,N,9*K/32]``. Each physical record contains 1024 signed INT4 bytes
    for one N64/K32 tile followed by its 128 untouched BF16 scale bytes.

    Packing writes one expert at a time and never materializes a conventional
    full-projection ``[E,N,K/2]`` weight or ``[E,N,K/32]`` scale tensor.
    """
    if sys.byteorder != "little":
        raise NotImplementedError(
            "Laguna GPTQ tile-record packing requires a little-endian host"
        )
    if qweight.dtype != torch.int32:
        raise ValueError("Laguna tile-record qweight must be int32")
    if scales.dtype != torch.bfloat16:
        raise ValueError("Laguna tile-record scales must be bfloat16")
    if qweight.ndim != 3 or scales.ndim != 3:
        raise ValueError("Laguna tile-record inputs must be rank 3")
    if not qweight.is_contiguous() or not scales.is_contiguous():
        raise ValueError("Laguna tile-record inputs must be contiguous")
    if qweight.device != scales.device:
        raise ValueError("Laguna tile-record inputs must share one device")

    experts, packed_k_words, output_size = qweight.shape
    logical_k = packed_k_words * 8
    if output_size % LAGUNA_INT4_TILE_N != 0:
        raise ValueError("Laguna tile-record N must be divisible by 64")
    if logical_k % LAGUNA_INT4_GROUP_SIZE != 0:
        raise ValueError("Laguna tile-record K must be divisible by 32")

    group_count = logical_k // LAGUNA_INT4_GROUP_SIZE
    expected_scales = (experts, group_count, output_size)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(
            "Laguna tile-record scale shape mismatch: "
            f"expected {expected_scales}, got {tuple(scales.shape)}"
        )

    n_tiles = output_size // LAGUNA_INT4_TILE_N
    records = torch.empty(
        (experts, n_tiles, group_count, LAGUNA_INT4_RECORD_BYTES),
        dtype=torch.uint8,
        device=qweight.device,
    )
    record_weights = records[..., :LAGUNA_INT4_WEIGHT_BYTES_PER_RECORD].reshape(
        experts,
        n_tiles,
        group_count,
        LAGUNA_INT4_TILE_N,
        LAGUNA_INT4_GROUP_SIZE // 8,
        4,
    )
    record_scales = records[..., LAGUNA_INT4_WEIGHT_BYTES_PER_RECORD:].view(
        torch.bfloat16
    )

    for expert in range(experts):
        source_weight_bytes = (
            qweight[expert]
            .view(torch.uint8)
            .reshape(packed_k_words, output_size, 4)
            .reshape(group_count, 4, n_tiles, LAGUNA_INT4_TILE_N, 4)
            .permute(2, 0, 3, 1, 4)
        )
        torch.bitwise_xor(
            source_weight_bytes,
            0x88,
            out=record_weights[expert],
        )
        source_scales = scales[expert].reshape(
            group_count,
            n_tiles,
            LAGUNA_INT4_TILE_N,
        )
        record_scales[expert].copy_(source_scales.permute(1, 0, 2))

    packed_record_weights = records.view(torch.int8).reshape(
        experts,
        output_size,
        group_count * 18,
    )
    packed_record_scales = records.view(torch.bfloat16).reshape(
        experts,
        output_size,
        group_count * 9,
    )
    if (
        packed_record_weights.untyped_storage().data_ptr()
        != packed_record_scales.untyped_storage().data_ptr()
    ):
        raise RuntimeError("Laguna tile-record weight and scale views must alias")
    return packed_record_weights, packed_record_scales
