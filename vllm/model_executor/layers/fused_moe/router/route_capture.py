# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in MoE router capture for shape-exact kernel tuning.

This module is intentionally diagnostic-only. It is disabled unless
VLLM_MOE_ROUTE_CAPTURE_FILE is set, and it records logical expert ids before
EPLB mapping so route histograms can be replayed in grouped-GEMM microbenches.
"""

from __future__ import annotations

import json
import os
import re
import hashlib
import threading
import time
from collections import Counter
from pathlib import Path

import torch

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_write_lock = threading.Lock()
_overlay_lock = threading.Lock()
_warned_capture_error = False
_warned_overlay_error = False
_route_overlay_registered_layers: set[str] = set()

_ROUTE_OVERLAY_ENABLED = os.environ.get("VLLM_XPU_ROUTE_OVERLAY", "0") == "1"
_ROUTE_OVERLAY_STAGE_PATTERN = re.compile(
    os.environ.get(
        "VLLM_XPU_ROUTE_OVERLAY_STAGE_REGEX",
        r"^(quark_int8_apply|modular_apply|runner_pre_monolithic)$",
    )
)
_ROUTE_OVERLAY_LAYER_REGEX = os.environ.get(
    "VLLM_XPU_ROUTE_OVERLAY_LAYER_REGEX", ""
)
_ROUTE_OVERLAY_LAYER_PATTERN = (
    re.compile(_ROUTE_OVERLAY_LAYER_REGEX)
    if _ROUTE_OVERLAY_LAYER_REGEX
    else None
)
_ROUTE_OVERLAY_MIN_NUM_TOKENS = max(
    0, int(os.environ.get("VLLM_XPU_ROUTE_OVERLAY_MIN_NUM_TOKENS", "1") or "1")
)
_ROUTE_OVERLAY_MAX_NUM_TOKENS = max(
    0, int(os.environ.get("VLLM_XPU_ROUTE_OVERLAY_MAX_NUM_TOKENS", "1") or "1")
)
_ROUTE_OVERLAY_TOP_EXPERTS = max(
    0, int(os.environ.get("VLLM_XPU_ROUTE_OVERLAY_TOP_EXPERTS", "8") or "8")
)
_ROUTE_OVERLAY_MAX_LAYER_SUMMARIES = max(
    0,
    int(
        os.environ.get(
            "VLLM_XPU_ROUTE_OVERLAY_MAX_LAYER_SUMMARIES", "96"
        )
        or "96"
    ),
)
_ROUTE_OVERLAY_INCLUDE_LAYER_SUMMARIES = (
    os.environ.get("VLLM_XPU_ROUTE_OVERLAY_INCLUDE_LAYER_SUMMARIES", "1") == "1"
)


def _new_overlay_state() -> dict[str, object]:
    return {
        "registered_layers": sorted(_route_overlay_registered_layers),
        "capture_calls": 0,
        "overlay_candidates": 0,
        "file_candidates": 0,
        "skipped_stream_capture": 0,
        "captures": 0,
        "assignments_total": 0,
        "active_experts_total": 0,
        "max_rows_per_expert_max": 0,
        "stage_counts": Counter(),
        "expert_counts": Counter(),
        "layer_stats": {},
        "records": [],
        "hash_parts": [],
    }


_route_overlay_state: dict[str, object] = _new_overlay_state()


def route_overlay_enabled() -> bool:
    return _ROUTE_OVERLAY_ENABLED


def reset_route_overlay_snapshot() -> None:
    if not _ROUTE_OVERLAY_ENABLED:
        return
    global _route_overlay_state
    with _overlay_lock:
        _route_overlay_state = _new_overlay_state()


def _top_items(counter: Counter, limit: int) -> list[dict[str, int]]:
    if limit <= 0:
        return []
    return [
        {"id": int(item), "count": int(count)}
        for item, count in counter.most_common(limit)
    ]


def _layer_index(layer_name: str) -> int | None:
    match = re.search(r"\.layers\.(\d+)\.", layer_name)
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def pop_route_overlay_snapshot() -> dict[str, object] | None:
    if not _ROUTE_OVERLAY_ENABLED:
        return None
    global _route_overlay_state
    with _overlay_lock:
        state = _route_overlay_state
        _route_overlay_state = _new_overlay_state()

    captures = int(state["captures"])
    if captures <= 0:
        return {
            "enabled": True,
            "captures": 0,
            "registered_layers": state.get("registered_layers", []),
            "registered_layer_count": len(state.get("registered_layers", [])),
            "capture_calls": int(state.get("capture_calls", 0)),
            "overlay_candidates": int(state.get("overlay_candidates", 0)),
            "file_candidates": int(state.get("file_candidates", 0)),
            "skipped_stream_capture": int(
                state.get("skipped_stream_capture", 0)
            ),
        }

    hash_parts = state["hash_parts"]
    route_hash = hashlib.sha1(
        "|".join(str(part) for part in hash_parts).encode("utf-8")
    ).hexdigest()[:16]
    layer_stats = state["layer_stats"]
    layer_summaries: list[dict[str, object]] = []
    if _ROUTE_OVERLAY_INCLUDE_LAYER_SUMMARIES:
        values = list(layer_stats.values())
        values.sort(
            key=lambda item: (
                item.get("layer_index") is None,
                item.get("layer_index")
                if item.get("layer_index") is not None
                else 10**9,
                item.get("layer", ""),
            )
        )
        for item in values[:_ROUTE_OVERLAY_MAX_LAYER_SUMMARIES]:
            expert_counts = item.get("expert_counts", Counter())
            layer_summaries.append(
                {
                    "layer": item.get("layer"),
                    "layer_index": item.get("layer_index"),
                    "captures": int(item.get("captures", 0)),
                    "assignments": int(item.get("assignments", 0)),
                    "active_experts_total": int(
                        item.get("active_experts_total", 0)
                    ),
                    "max_rows_per_expert": int(
                        item.get("max_rows_per_expert", 0)
                    ),
                    "stages": dict(item.get("stage_counts", Counter())),
                    "top_experts": _top_items(
                        expert_counts, _ROUTE_OVERLAY_TOP_EXPERTS
                    ),
                }
            )

    return {
        "enabled": True,
        "captures": captures,
        "registered_layers": state.get("registered_layers", []),
        "registered_layer_count": len(state.get("registered_layers", [])),
        "capture_calls": int(state.get("capture_calls", 0)),
        "overlay_candidates": int(state.get("overlay_candidates", 0)),
        "file_candidates": int(state.get("file_candidates", 0)),
        "skipped_stream_capture": int(state.get("skipped_stream_capture", 0)),
        "layers": len(layer_stats),
        "assignments_total": int(state["assignments_total"]),
        "active_experts_total": int(state["active_experts_total"]),
        "max_rows_per_expert_max": int(state["max_rows_per_expert_max"]),
        "stages": dict(state["stage_counts"]),
        "top_experts": _top_items(
            state["expert_counts"], _ROUTE_OVERLAY_TOP_EXPERTS
        ),
        "route_hash": route_hash,
        "layer_summaries": layer_summaries,
    }


def _is_stream_capturing() -> bool:
    try:
        if torch.xpu.is_available():
            return bool(torch.xpu.is_current_stream_capturing())
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        pass
    return False


def _rank_field(name: str) -> str:
    return os.environ.get(name, "")


def _format_capture_path(raw_path: str) -> str:
    fields = {
        "pid": os.getpid(),
        "rank": _rank_field("RANK"),
        "local_rank": _rank_field("LOCAL_RANK"),
        "worker": _rank_field("VLLM_WORKER_ID"),
    }
    try:
        return raw_path.format(**fields)
    except Exception:
        return raw_path


def _route_overlay_matches(
    *, layer_name: str, stage: str, num_tokens: int
) -> bool:
    if not _ROUTE_OVERLAY_ENABLED:
        return False
    if (
        _ROUTE_OVERLAY_LAYER_PATTERN is not None
        and not _ROUTE_OVERLAY_LAYER_PATTERN.search(layer_name)
    ):
        return False
    if not _ROUTE_OVERLAY_STAGE_PATTERN.search(stage):
        return False
    if _ROUTE_OVERLAY_MIN_NUM_TOKENS and num_tokens < _ROUTE_OVERLAY_MIN_NUM_TOKENS:
        return False
    if _ROUTE_OVERLAY_MAX_NUM_TOKENS and num_tokens > _ROUTE_OVERLAY_MAX_NUM_TOKENS:
        return False
    return True


def _summarize_topk_ids(
    topk_ids: torch.Tensor,
    *,
    num_experts: int,
    need_counts_list: bool,
) -> dict[str, object]:
    with torch.no_grad():
        ids = topk_ids.detach().to("cpu", non_blocking=False).to(torch.int64)
        shape = list(ids.shape)
        flat_values = [int(value) for value in ids.reshape(-1).tolist()]
        valid_values = [
            value for value in flat_values if value >= 0 and value < num_experts
        ]
        counts = Counter(valid_values)
        max_rows = max(counts.values()) if counts else 0
        counts_list = None
        if need_counts_list:
            counts_list = [0] * num_experts
            for expert_id, count in counts.items():
                counts_list[int(expert_id)] = int(count)
    return {
        "ids": ids,
        "shape": shape,
        "valid_values": valid_values,
        "counts": counts,
        "counts_list": counts_list,
        "nonzero": len(counts),
        "max_rows": int(max_rows),
    }


def _record_route_overlay(
    *,
    layer_name: str,
    stage: str,
    top_k: int,
    num_experts: int,
    summary: dict[str, object],
) -> None:
    global _warned_overlay_error
    try:
        valid_values = summary["valid_values"]
        counts: Counter = summary["counts"]  # type: ignore[assignment]
        shape = summary["shape"]
        nonzero = int(summary["nonzero"])
        max_rows = int(summary["max_rows"])
        layer_index = _layer_index(layer_name)
        hash_payload = json.dumps(
            {
                "layer": layer_name,
                "stage": stage,
                "shape": shape,
                "ids": valid_values,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        hash_part = hashlib.sha1(hash_payload.encode("utf-8")).hexdigest()[:16]

        with _overlay_lock:
            state = _route_overlay_state
            state["captures"] = int(state["captures"]) + 1
            state["assignments_total"] = (
                int(state["assignments_total"]) + len(valid_values)
            )
            state["active_experts_total"] = (
                int(state["active_experts_total"]) + nonzero
            )
            state["max_rows_per_expert_max"] = max(
                int(state["max_rows_per_expert_max"]), max_rows
            )
            state["stage_counts"][stage] += 1
            state["expert_counts"].update(counts)
            state["hash_parts"].append(hash_part)

            layer_stats = state["layer_stats"]
            item = layer_stats.get(layer_name)
            if item is None:
                item = {
                    "layer": layer_name,
                    "layer_index": layer_index,
                    "captures": 0,
                    "assignments": 0,
                    "active_experts_total": 0,
                    "max_rows_per_expert": 0,
                    "stage_counts": Counter(),
                    "expert_counts": Counter(),
                }
                layer_stats[layer_name] = item
            item["captures"] = int(item["captures"]) + 1
            item["assignments"] = int(item["assignments"]) + len(valid_values)
            item["active_experts_total"] = (
                int(item["active_experts_total"]) + nonzero
            )
            item["max_rows_per_expert"] = max(
                int(item["max_rows_per_expert"]), max_rows
            )
            item["stage_counts"][stage] += 1
            item["expert_counts"].update(counts)

            records = state["records"]
            if len(records) < _ROUTE_OVERLAY_MAX_LAYER_SUMMARIES:
                records.append(
                    {
                        "layer": layer_name,
                        "layer_index": layer_index,
                        "stage": stage,
                        "shape": shape,
                        "top_k": int(top_k),
                        "num_experts": int(num_experts),
                        "assignments": len(valid_values),
                        "nonzero_experts": nonzero,
                        "max_rows_per_expert": max_rows,
                        "top_experts": _top_items(
                            counts, _ROUTE_OVERLAY_TOP_EXPERTS
                        ),
                    }
                )
    except Exception as exc:
        if not _warned_overlay_error:
            logger.warning(
                "MoE route overlay failed once; disabling warning spam: %s",
                exc,
            )
            _warned_overlay_error = True


class MoERouteCapture:
    """Callable router hook that emits one JSONL record per sampled MoE call."""

    def __init__(self, *, layer_name: str, num_experts: int, top_k: int):
        self.layer_name = layer_name
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.calls = 0
        self.writes = 0
        self.capture_file = (
            _format_capture_path(envs.VLLM_MOE_ROUTE_CAPTURE_FILE)
            if envs.VLLM_MOE_ROUTE_CAPTURE_FILE
            else ""
        )
        self.max_lines = max(0, int(envs.VLLM_MOE_ROUTE_CAPTURE_MAX_LINES))
        self.every_n = max(1, int(envs.VLLM_MOE_ROUTE_CAPTURE_EVERY_N))
        self.include_ids = bool(envs.VLLM_MOE_ROUTE_CAPTURE_INCLUDE_IDS)
        stage_regex = envs.VLLM_MOE_ROUTE_CAPTURE_STAGE_REGEX
        self.stage_pattern = re.compile(stage_regex) if stage_regex else None
        self.min_num_tokens = max(
            0, int(envs.VLLM_MOE_ROUTE_CAPTURE_MIN_NUM_TOKENS)
        )
        self.max_num_tokens = max(
            0, int(envs.VLLM_MOE_ROUTE_CAPTURE_MAX_NUM_TOKENS)
        )

        if self.capture_file:
            path = Path(self.capture_file)
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, topk_ids: torch.Tensor) -> None:
        self.capture(topk_ids, stage="router")

    def capture(self, topk_ids: torch.Tensor, *, stage: str) -> None:
        global _warned_capture_error

        num_tokens = int(topk_ids.shape[0]) if len(topk_ids.shape) > 0 else 0
        file_candidate = bool(self.capture_file)
        if file_candidate:
            if (
                self.stage_pattern is not None
                and not self.stage_pattern.search(stage)
            ):
                file_candidate = False
            if self.min_num_tokens and num_tokens < self.min_num_tokens:
                file_candidate = False
            if self.max_num_tokens and num_tokens > self.max_num_tokens:
                file_candidate = False
        overlay_candidate = _route_overlay_matches(
            layer_name=self.layer_name,
            stage=stage,
            num_tokens=num_tokens,
        )
        if _ROUTE_OVERLAY_ENABLED:
            with _overlay_lock:
                state = _route_overlay_state
                state["capture_calls"] = int(state["capture_calls"]) + 1
                if overlay_candidate:
                    state["overlay_candidates"] = (
                        int(state["overlay_candidates"]) + 1
                    )
                if file_candidate:
                    state["file_candidates"] = int(state["file_candidates"]) + 1
        if not file_candidate and not overlay_candidate:
            return

        self.calls += 1
        file_should_write = file_candidate
        if file_should_write and self.calls % self.every_n:
            file_should_write = False
        if file_should_write and self.max_lines and self.writes >= self.max_lines:
            file_should_write = False
        if not file_should_write and not overlay_candidate:
            return
        if _is_stream_capturing():
            if overlay_candidate:
                with _overlay_lock:
                    state = _route_overlay_state
                    state["skipped_stream_capture"] = (
                        int(state["skipped_stream_capture"]) + 1
                    )
            return

        try:
            summary = _summarize_topk_ids(
                topk_ids,
                num_experts=self.num_experts,
                need_counts_list=file_should_write,
            )
            if overlay_candidate:
                _record_route_overlay(
                    layer_name=self.layer_name,
                    stage=stage,
                    top_k=self.top_k,
                    num_experts=self.num_experts,
                    summary=summary,
                )

            if file_should_write:
                record = {
                    "ts": time.time(),
                    "pid": os.getpid(),
                    "rank": _rank_field("RANK"),
                    "local_rank": _rank_field("LOCAL_RANK"),
                    "layer": self.layer_name,
                    "stage": stage,
                    "call": self.calls,
                    "shape": summary["shape"],
                    "num_tokens": int(summary["shape"][0])
                    if summary["shape"]
                    else 0,
                    "top_k": self.top_k,
                    "num_experts": self.num_experts,
                    "assignments": len(summary["valid_values"]),
                    "nonzero_experts": int(summary["nonzero"]),
                    "max_rows_per_expert": int(summary["max_rows"]),
                    "counts": summary["counts_list"],
                }
                if self.include_ids:
                    record["topk_ids"] = summary["ids"].tolist()

                line = json.dumps(record, separators=(",", ":"))
                with _write_lock:
                    with open(self.capture_file, "a", encoding="utf-8") as out:
                        out.write(line + "\n")
                self.writes += 1
        except Exception as exc:
            if not _warned_capture_error:
                logger.warning("MoE route capture failed once; disabling warning spam: %s", exc)
                _warned_capture_error = True


def maybe_create_route_capture(
    *,
    layer_name: str,
    num_experts: int,
    top_k: int,
) -> MoERouteCapture | None:
    capture_file = envs.VLLM_MOE_ROUTE_CAPTURE_FILE
    if not capture_file and not _ROUTE_OVERLAY_ENABLED:
        return None

    layer_regex = envs.VLLM_MOE_ROUTE_CAPTURE_LAYER_REGEX
    file_matches = bool(capture_file) and (
        not layer_regex or re.search(layer_regex, layer_name)
    )
    overlay_matches = (
        _ROUTE_OVERLAY_ENABLED
        and (
            _ROUTE_OVERLAY_LAYER_PATTERN is None
            or _ROUTE_OVERLAY_LAYER_PATTERN.search(layer_name)
        )
    )
    if not file_matches and not overlay_matches:
        return None

    if overlay_matches:
        with _overlay_lock:
            _route_overlay_registered_layers.add(layer_name)

    capture = MoERouteCapture(
        layer_name=layer_name,
        num_experts=num_experts,
        top_k=top_k,
    )
    if capture_file:
        logger.warning(
            "MoE route capture enabled for %s. This diagnostic path can perturb "
            "compiled graph performance and should not be used for speed claims.",
            layer_name,
        )
    if _ROUTE_OVERLAY_ENABLED:
        logger.warning(
            "MoE route overlay enabled for %s. This diagnostic path can perturb "
            "compiled graph performance and should not be used for speed claims.",
            layer_name,
        )
    return capture
