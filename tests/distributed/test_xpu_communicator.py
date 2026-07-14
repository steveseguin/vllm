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
