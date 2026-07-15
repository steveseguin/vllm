# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.distributed.device_communicators import xpu_communicator


def test_xpu_all_reduce_aliasing(monkeypatch: pytest.MonkeyPatch) -> None:
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.device_group = None
    input_ = torch.ones(4)

    monkeypatch.setattr(
        xpu_communicator.dist, "all_reduce", lambda *_args, **_kwargs: None
    )

    output = communicator.all_reduce(input_)

    assert output is not input_


def test_xpu_all_reduce_inplace_aliasing(monkeypatch: pytest.MonkeyPatch) -> None:
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.device_group = None
    input_ = torch.ones(4)
    reduced = []

    monkeypatch.setattr(
        xpu_communicator.dist,
        "all_reduce",
        lambda tensor, **_kwargs: reduced.append(tensor),
    )

    output = communicator.all_reduce_inplace(input_)

    assert output is None
    assert reduced == [input_]


def test_xpu_all_gatherv_equal_sizes_uses_tensor_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.device_group = None
    communicator.world_size = 2
    communicator.rank_in_group = 0
    input_ = torch.arange(6).reshape(2, 3)
    calls = []

    def fake_all_gather_into_tensor(output, source, **_kwargs) -> None:
        calls.append((output.shape, source.shape))
        output[: source.shape[0]].copy_(source)
        output[source.shape[0] :].copy_(source + 10)

    monkeypatch.setattr(
        xpu_communicator.dist,
        "all_gather_into_tensor",
        fake_all_gather_into_tensor,
    )

    output = communicator.all_gatherv(input_, sizes=[2, 2])

    assert calls == [(torch.Size([4, 3]), torch.Size([2, 3]))]
    torch.testing.assert_close(output[:2], input_)
    torch.testing.assert_close(output[2:], input_ + 10)


def test_xpu_all_gatherv_unequal_sizes_pads_tensor_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.device_group = None
    communicator.world_size = 2
    communicator.rank_in_group = 1
    input_ = torch.tensor([[20, 21, 22]])
    calls = []

    def fake_all_gather_into_tensor(output, source, **_kwargs) -> None:
        calls.append((output.shape, source.shape))
        output[:2].copy_(torch.tensor([[10, 11, 12], [13, 14, 15]]))
        output[2:].copy_(source)

    monkeypatch.setattr(
        xpu_communicator.dist,
        "all_gather_into_tensor",
        fake_all_gather_into_tensor,
    )

    output = communicator.all_gatherv(input_, sizes=[2, 1])

    assert calls == [(torch.Size([4, 3]), torch.Size([2, 3]))]
    torch.testing.assert_close(
        output,
        torch.tensor([[10, 11, 12], [13, 14, 15], [20, 21, 22]]),
    )


def test_xpu_all_gatherv_syncs_then_packs_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.device_group = None
    communicator.world_size = 2
    communicator.rank_in_group = 0
    hidden = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    weights = torch.arange(4, dtype=torch.float32).reshape(2, 2) / 10
    expert_ids = torch.arange(4, dtype=torch.int32).reshape(2, 2)
    remote = (hidden + 10, weights + 0.5, expert_ids + 3)
    calls = []
    synchronizations = []

    def pack_metadata(tensors) -> torch.Tensor:
        rows = tensors[0].shape[0]
        packed = torch.cat(
            [
                tensor.contiguous()
                .view(torch.uint8)
                .reshape(rows, -1)
                .view(torch.float32)
                for tensor in tensors
            ],
            dim=1,
        )
        return torch.cat(
            [packed, packed.new_zeros((rows, 16 - packed.shape[1]))], dim=1
        )

    def fake_all_gather_into_tensor(output, source, **_kwargs) -> None:
        calls.append((output.shape, source.shape, source.dtype))
        output[:2].copy_(source)
        if source.dtype == torch.bfloat16:
            output[2:].copy_(remote[0])
        else:
            output[2:].copy_(pack_metadata(remote[1:]))

    monkeypatch.setattr(
        xpu_communicator.dist,
        "all_gather_into_tensor",
        fake_all_gather_into_tensor,
    )
    monkeypatch.setattr(
        xpu_communicator.torch.xpu,
        "synchronize",
        lambda: synchronizations.append(True),
    )

    gathered = communicator.all_gatherv(
        [hidden, weights, expert_ids], sizes=[2, 2]
    )

    assert synchronizations == [True]
    assert calls == [
        (torch.Size([4, 4]), torch.Size([2, 4]), torch.bfloat16),
        (torch.Size([4, 16]), torch.Size([2, 16]), torch.float32),
    ]
    for output, local, other in zip(gathered, (hidden, weights, expert_ids), remote):
        torch.testing.assert_close(output[:2], local)
        torch.testing.assert_close(output[2:], other)
