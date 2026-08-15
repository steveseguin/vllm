# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_XPU_CUDAGRAPH_SCRATCH_KEY: ContextVar[tuple[Any, ...] | None] = ContextVar(
    "xpu_cudagraph_scratch_key", default=None)


def current_xpu_cudagraph_scratch_key() -> tuple[Any, ...] | None:
    return _XPU_CUDAGRAPH_SCRATCH_KEY.get()


@contextmanager
def xpu_cudagraph_scratch_context(
    identity: dict[str, Any],
    batch_descriptor: Any,
    phase: str,
) -> Iterator[None]:
    key = (
        phase,
        identity.get("wrapper_id"),
        identity.get("submod_name"),
        identity.get("piecewise_index"),
        identity.get("total_piecewise_compiles"),
        None if batch_descriptor is None else str(batch_descriptor),
    )
    token = _XPU_CUDAGRAPH_SCRATCH_KEY.set(key)
    try:
        yield
    finally:
        _XPU_CUDAGRAPH_SCRATCH_KEY.reset(token)
