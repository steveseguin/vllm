# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
from pathlib import Path

import pytest
import torch

MODULE_PATH = (
    Path(__file__).parents[3]
    / "vllm"
    / "model_executor"
    / "layers"
    / "fused_moe"
    / "oracle"
    / "xpu_int4_tile_record.py"
)
SPEC = importlib.util.spec_from_file_location(
    "xpu_int4_tile_record_host_test", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
tile_records = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tile_records)


def _to_gptq_layout(weight: torch.Tensor) -> torch.Tensor:
    experts, output_size, packed_k = weight.shape
    return (
        weight.reshape(experts, output_size, packed_k // 4, 4)
        .view(torch.int32)
        .reshape(experts, output_size, packed_k // 4)
        .transpose(1, 2)
        .contiguous()
    )


def _reference_records(
    weight: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    experts, output_size, packed_k = weight.shape
    groups = packed_k // 16
    records = torch.empty(
        (experts, output_size // 64, groups, 1152),
        dtype=torch.uint8,
    )
    for expert in range(experts):
        for n_tile in range(output_size // 64):
            n_start = n_tile * 64
            for group in range(groups):
                k_start = group * 16
                records[expert, n_tile, group, :1024].copy_(
                    (
                        weight[expert, n_start : n_start + 64, k_start : k_start + 16]
                        ^ 0x88
                    ).reshape(-1)
                )
                records[expert, n_tile, group, 1024:].copy_(
                    scales[
                        expert,
                        n_start : n_start + 64,
                        group,
                    ]
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(-1)
                )
    return records


def test_signed_byte_conversion_exhausts_uint8_domain() -> None:
    packed = torch.arange(256, dtype=torch.uint8)
    original = packed.clone()

    actual = tile_records.uint4b8_to_signed_bytes(packed)

    torch.testing.assert_close(actual, packed ^ 0x88, rtol=0, atol=0)
    torch.testing.assert_close(packed, original, rtol=0, atol=0)


def test_pack_gptq_tile_records_matches_explicit_reference() -> None:
    generator = torch.Generator().manual_seed(20260803)
    unsigned_weight = torch.randint(
        0,
        256,
        (2, 128, 32),
        dtype=torch.uint8,
        generator=generator,
    )
    scale_bits = (
        torch.tensor(
            [
                0x0000,
                0x8000,
                0x7F80,
                0xFF80,
                0x7FC1,
                0xFFC1,
                0x0001,
                0x8001,
            ],
            dtype=torch.uint16,
        )
        .repeat(64)
        .reshape(2, 128, 2)
    )
    scales = scale_bits.view(torch.bfloat16)
    qweight = _to_gptq_layout(unsigned_weight)
    gptq_scales = scales.transpose(1, 2).contiguous()
    qweight_before = qweight.clone()
    scales_before = gptq_scales.clone()

    packed_weight, packed_scales = tile_records.pack_gptq_int4_tile_records(
        qweight,
        gptq_scales,
    )

    expected = _reference_records(unsigned_weight, scales)
    actual = packed_weight.view(torch.uint8).reshape_as(expected)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(qweight, qweight_before, rtol=0, atol=0)
    torch.testing.assert_close(
        gptq_scales.view(torch.uint16),
        scales_before.view(torch.uint16),
        rtol=0,
        atol=0,
    )
    assert packed_weight.shape == (2, 128, 36)
    assert packed_weight.dtype == torch.int8
    assert packed_weight.is_contiguous()
    assert packed_scales.shape == (2, 128, 18)
    assert packed_scales.dtype == torch.bfloat16
    assert packed_scales.is_contiguous()
    assert (
        packed_weight.untyped_storage().data_ptr()
        == packed_scales.untyped_storage().data_ptr()
    )
    assert packed_weight.data_ptr() == packed_scales.data_ptr()
    assert packed_weight.untyped_storage().nbytes() == (
        qweight.nbytes + gptq_scales.nbytes
    )


@pytest.mark.parametrize(
    ("qweight", "scales", "message"),
    [
        (
            torch.empty((1, 4, 64), dtype=torch.uint8),
            torch.empty((1, 1, 64), dtype=torch.bfloat16),
            "qweight must be int32",
        ),
        (
            torch.empty((1, 4, 64), dtype=torch.int32),
            torch.empty((1, 1, 64), dtype=torch.float16),
            "scales must be bfloat16",
        ),
        (
            torch.empty((1, 4, 32), dtype=torch.int32),
            torch.empty((1, 1, 32), dtype=torch.bfloat16),
            "N must be divisible by 64",
        ),
        (
            torch.empty((1, 8, 64), dtype=torch.int32),
            torch.empty((1, 1, 64), dtype=torch.bfloat16),
            "scale shape mismatch",
        ),
    ],
)
def test_pack_gptq_tile_records_rejects_contract_drift(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        tile_records.pack_gptq_int4_tile_records(qweight, scales)
