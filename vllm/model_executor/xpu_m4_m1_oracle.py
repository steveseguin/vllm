"""One-shot device-side M4-versus-M1 diagnostic state for Qwen/XPU.

The oracle is intentionally inert unless ``VLLM_XPU_M4_M1_ORACLE_FILE`` is
set.  It is also disabled while Dynamo is compiling.  A raw four-row verifier
forward can record any number of device scalar comparisons and flush them with
one host transfer at the end of that forward.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import torch


_lock = threading.Lock()
_active = False
_forward_index = 0
_active_forward_index: int | None = None
_records: list[tuple[str, torch.Tensor]] = []


def _output_path() -> Path | None:
    raw = os.environ.get("VLLM_XPU_M4_M1_ORACLE_FILE", "").strip()
    if not raw:
        return None
    rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    raw = raw.replace("{rank}", rank)
    return Path(raw).expanduser()


def _selected_forward(index: int) -> bool:
    raw = os.environ.get("VLLM_XPU_M4_M1_ORACLE_FORWARD", "all").strip().lower()
    if raw in ("", "all", "*"):
        return True
    try:
        return index == int(raw)
    except ValueError as exc:
        raise ValueError(
            "VLLM_XPU_M4_M1_ORACLE_FORWARD must be an integer or 'all'"
        ) from exc


def begin(num_rows: int) -> bool:
    """Start one raw four-row model-forward report when selected."""
    global _active, _active_forward_index, _forward_index, _records
    if _output_path() is None or torch.compiler.is_compiling() or num_rows != 4:
        return False
    with _lock:
        index = _forward_index
        _forward_index += 1
        if not _selected_forward(index):
            return False
        if _active:
            raise RuntimeError("nested VLLM_XPU_M4_M1_ORACLE forward")
        _active = True
        _active_forward_index = index
        _records = []
    return True


def is_active() -> bool:
    return _active and not torch.compiler.is_compiling()


def component_enabled(name: str) -> bool:
    """Return whether the selected live oracle component should run."""
    raw = os.environ.get(
        "VLLM_XPU_M4_M1_ORACLE_COMPONENTS", "int4"
    ).strip().lower()
    selected = {part.strip() for part in raw.split(",") if part.strip()}
    return is_active() and ("all" in selected or name.lower() in selected)


def record(name: str, packed: torch.Tensor, serial: torch.Tensor) -> None:
    """Queue an exact comparison without synchronizing the host."""
    if not is_active():
        return
    if packed.shape != serial.shape or packed.dtype != serial.dtype:
        raise RuntimeError(
            f"oracle shape/dtype mismatch for {name}: "
            f"{packed.shape}/{packed.dtype} != {serial.shape}/{serial.dtype}"
        )
    mismatch = packed != serial
    diff = (packed.float() - serial.float()).abs()
    stats = torch.stack(
        (
            mismatch.sum(dtype=torch.int64).to(torch.float64),
            diff.amax().to(torch.float64),
            packed.float().sum().to(torch.float64),
            serial.float().sum().to(torch.float64),
        )
    )
    _records.append((name, stats))


def finish() -> dict[str, Any] | None:
    """Flush the selected forward with its sole device-to-host transfer."""
    global _active, _active_forward_index, _records
    if not is_active():
        return None
    path = _output_path()
    assert path is not None
    index = _active_forward_index
    names = [name for name, _ in _records]
    if _records:
        host_stats = torch.stack([stats for _, stats in _records]).cpu().tolist()
    else:
        host_stats = []
    rows = []
    first_mismatch = None
    for name, values in zip(names, host_stats, strict=True):
        mismatch_count = int(values[0])
        row = {
            "name": name,
            "mismatch_count": mismatch_count,
            "max_abs": float(values[1]),
            "packed_sum_fp32": float(values[2]),
            "serial_sum_fp32": float(values[3]),
            "bit_exact": mismatch_count == 0,
        }
        rows.append(row)
        if first_mismatch is None and mismatch_count:
            first_mismatch = row
    report = {
        "schema_version": 1,
        "classification": "diagnostic_live_m4_vs_four_m1_oracle",
        "rank": int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))),
        "m4_forward_index": index,
        "comparisons": len(rows),
        "all_bit_exact": first_mismatch is None,
        "first_mismatch": first_mismatch,
        "rows": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(report, separators=(",", ":")) + "\n")
    with _lock:
        _active = False
        _active_forward_index = None
        _records = []
    return report
