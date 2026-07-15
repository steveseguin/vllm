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


def test_xpu_all_gatherv_list_uses_cpu_group_and_preserves_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.cpu_group = "cpu-group"
    communicator.device_group = "device-group"
    communicator.world_size = 2
    communicator.rank_in_group = 0
    hidden = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    weights = torch.arange(4, dtype=torch.float32).reshape(2, 2) / 10
    expert_ids = torch.arange(4, dtype=torch.int32).reshape(2, 2)
    remote = (hidden + 10, weights + 0.5, expert_ids + 3)
    calls = []

    def pack(tensors) -> torch.Tensor:
        rows = tensors[0].shape[0]
        return torch.cat(
            [
                tensor.contiguous()
                .view(torch.uint8)
                .reshape(rows, -1)
                for tensor in tensors
            ],
            dim=1,
        )

    def fake_all_gather_into_tensor(output, source, **kwargs) -> None:
        calls.append((output.shape, source.shape, source.device, kwargs["group"]))
        output[:2].copy_(source)
        output[2:].copy_(pack(remote))

    monkeypatch.setattr(
        xpu_communicator.dist,
        "all_gather_into_tensor",
        fake_all_gather_into_tensor,
    )

    gathered = communicator.all_gatherv(
        [hidden, weights, expert_ids], sizes=[2, 2]
    )

    assert calls == [
        (torch.Size([4, 24]), torch.Size([2, 24]), torch.device("cpu"), "cpu-group")
    ]
    for output, local, other in zip(gathered, (hidden, weights, expert_ids), remote):
        torch.testing.assert_close(output[:2], local)
        torch.testing.assert_close(output[2:], other)


def test_xpu_reduce_scatterv_sizes_uses_cpu_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.cpu_group = "cpu-group"
    communicator.device_group = "device-group"
    communicator.world_size = 2
    communicator.rank_in_group = 1
    input_ = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    expected = input_[2:].clone() + 10
    calls = []

    def fake_all_reduce(tensor, **kwargs) -> None:
        calls.append((tensor.device, kwargs["group"]))
        tensor.add_(10)

    monkeypatch.setattr(xpu_communicator.dist, "all_reduce", fake_all_reduce)

    output = communicator.reduce_scatterv(input_, dim=0, sizes=[2, 1])

    assert calls == [(torch.device("cpu"), "cpu-group")]
    torch.testing.assert_close(output, expected)


def test_xpu_all_gatherv_list_allreduce_emulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_XPU_DPEP_ALLREDUCE", "1")
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.cpu_group = "cpu-group"
    communicator.device_group = "device-group"
    communicator.world_size = 2
    communicator.rank_in_group = 1
    hidden = torch.tensor([[20.0, 21.0]])
    expert_ids = torch.tensor([[3, 4]], dtype=torch.int32)
    calls = []

    def fake_all_reduce(tensor, **kwargs) -> None:
        calls.append((tensor.dtype, kwargs["group"]))
        if tensor.dtype == torch.float32:
            tensor[:2].copy_(torch.tensor([[10.0, 11.0], [12.0, 13.0]]))
        else:
            tensor[:2].copy_(torch.tensor([[0, 1], [1, 2]], dtype=torch.int32))

    monkeypatch.setattr(xpu_communicator.dist, "all_reduce", fake_all_reduce)

    gathered = communicator.all_gatherv(
        [hidden, expert_ids], sizes=[2, 1]
    )

    assert calls == [
        (torch.float32, "device-group"),
        (torch.int32, "device-group"),
    ]
    torch.testing.assert_close(
        gathered[0], torch.tensor([[10.0, 11.0], [12.0, 13.0], [20.0, 21.0]])
    )
    torch.testing.assert_close(
        gathered[1], torch.tensor([[0, 1], [1, 2], [3, 4]], dtype=torch.int32)
    )


def test_xpu_reduce_scatterv_allreduce_emulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_XPU_DPEP_ALLREDUCE", "1")
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.cpu_group = "cpu-group"
    communicator.device_group = "device-group"
    communicator.world_size = 2
    communicator.rank_in_group = 1
    input_ = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    expected = input_[2:].clone() + 10
    calls = []

    def fake_all_reduce(tensor, **kwargs) -> None:
        calls.append((tensor.device, kwargs["group"]))
        tensor.add_(10)

    monkeypatch.setattr(xpu_communicator.dist, "all_reduce", fake_all_reduce)

    output = communicator.reduce_scatterv(input_, dim=0, sizes=[2, 1])

    assert calls == [(torch.device("cpu"), "device-group")]
    torch.testing.assert_close(output, expected)


def test_xpu_all_gatherv_native_uses_device_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_XPU_DPEP_NATIVE", "1")
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.cpu_group = "cpu-group"
    communicator.device_group = "device-group"
    communicator.world_size = 2
    communicator.rank_in_group = 0
    local = torch.tensor([[1.0, 2.0]])
    calls = []

    def fake_all_gather_into_tensor(output, source, **kwargs) -> None:
        calls.append(kwargs["group"])
        output[0].copy_(source[0])
        output[1].copy_(torch.tensor([3.0, 4.0]))

    monkeypatch.setattr(
        xpu_communicator.dist,
        "all_gather_into_tensor",
        fake_all_gather_into_tensor,
    )

    output = communicator.all_gatherv([local], sizes=[1, 1])

    assert calls == ["device-group"]
    torch.testing.assert_close(output[0], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))


def test_xpu_reduce_scatterv_native_uses_device_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_XPU_DPEP_NATIVE", "1")
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.cpu_group = "cpu-group"
    communicator.device_group = "device-group"
    communicator.world_size = 2
    communicator.rank_in_group = 0
    input_ = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    calls = []

    def fake_reduce_scatter_tensor(output, source, **kwargs) -> None:
        calls.append(kwargs["group"])
        output.copy_(source[:1] + 10)

    monkeypatch.setattr(
        xpu_communicator.dist,
        "reduce_scatter_tensor",
        fake_reduce_scatter_tensor,
    )

    output = communicator.reduce_scatterv(input_, dim=0, sizes=[1, 1])

    assert calls == ["device-group"]
    torch.testing.assert_close(output, input_[:1] + 10)


def test_xpu_all_gatherv_switch_sync_uses_native_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_XPU_DPEP_SWITCH_SYNC", "1")
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.cpu_group = "cpu-group"
    communicator.device_group = "device-group"
    communicator.world_size = 2
    communicator.rank_in_group = 0
    local = torch.tensor([[1.0, 2.0]])
    synchronizations = []
    barriers = []
    calls = []

    def fake_all_gather_into_tensor(output, source, **kwargs) -> None:
        calls.append(kwargs["group"])
        output[0].copy_(source[0])
        output[1].copy_(torch.tensor([3.0, 4.0]))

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
    monkeypatch.setattr(
        xpu_communicator,
        "_dpep_global_cpu_barrier",
        lambda: barriers.append(True),
    )

    output = communicator.all_gatherv([local], sizes=[1, 1])

    assert synchronizations == [True]
    assert barriers == [True]
    assert calls == ["device-group"]
    torch.testing.assert_close(output[0], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))


def test_xpu_reduce_scatterv_switch_sync_uses_native_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_XPU_DPEP_SWITCH_SYNC", "1")
    communicator = object.__new__(xpu_communicator.XpuCommunicator)
    communicator.cpu_group = "cpu-group"
    communicator.device_group = "device-group"
    communicator.world_size = 2
    communicator.rank_in_group = 0
    input_ = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    synchronizations = []
    barriers = []
    calls = []

    def fake_reduce_scatter_tensor(output, source, **kwargs) -> None:
        calls.append(kwargs["group"])
        output.copy_(source[:1] + 10)

    monkeypatch.setattr(
        xpu_communicator.dist,
        "reduce_scatter_tensor",
        fake_reduce_scatter_tensor,
    )
    monkeypatch.setattr(
        xpu_communicator.torch.xpu,
        "synchronize",
        lambda: synchronizations.append(True),
    )
    monkeypatch.setattr(
        xpu_communicator,
        "_dpep_global_cpu_barrier",
        lambda: barriers.append(True),
    )

    output = communicator.reduce_scatterv(input_, dim=0, sizes=[1, 1])

    assert calls == ["device-group"]
    assert synchronizations == [True]
    assert barriers == [True]
    torch.testing.assert_close(output, input_[:1] + 10)
