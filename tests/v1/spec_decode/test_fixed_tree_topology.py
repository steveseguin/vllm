# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.spec_decode.llm_base_proposer import (
    _adjust_rejected_seq_lens,
    _build_rooted_tree_topology,
)


@pytest.mark.parametrize(
    ("choices", "parents", "depths", "branching"),
    [
        ([(0,)], [-1, 0], [0, 1], False),
        (
            [(0,), (0, 0), (0, 0, 0)],
            [-1, 0, 1, 2],
            [0, 1, 2, 3],
            False,
        ),
        (
            [(0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)],
            [-1, 0, 0, 1, 1, 2, 2],
            [0, 1, 1, 2, 2, 2, 2],
            True,
        ),
    ],
)
def test_build_rooted_tree_topology(choices, parents, depths, branching):
    assert _build_rooted_tree_topology(choices) == (parents, depths, branching)


@pytest.mark.parametrize(
    "choices",
    [
        [],
        [()],
        [(0,), (0,)],
        [(0, 0), (0,)],
        [(0,), (0, 0), (1,)],
        [(0,), (1,), (0, 0)],
        [(1,), (0,)],
        [(0,), (1,), (0, 0), (1, 0), (0, 1), (1, 1)],
    ],
)
def test_build_rooted_tree_topology_rejects_invalid_choices(choices):
    with pytest.raises(ValueError):
        _build_rooted_tree_topology(choices)


def test_adjust_rejected_seq_lens_deduplicates_aliased_views():
    seq_lens = torch.tensor([12, 20], dtype=torch.int32)
    primary = SimpleNamespace(
        seq_lens=seq_lens,
        _seq_lens_cpu=object(),
        _num_computed_tokens_cpu=object(),
    )
    alias = SimpleNamespace(
        seq_lens=seq_lens.view_as(seq_lens),
        _seq_lens_cpu=object(),
        _num_computed_tokens_cpu=object(),
    )
    primary._draft_common_attn_metadata_by_gid = {3: alias}

    _adjust_rejected_seq_lens(primary, torch.tensor([2, 3], dtype=torch.int32))

    assert seq_lens.tolist() == [10, 17]
    assert primary._seq_lens_cpu is None
    assert alias._seq_lens_cpu is None
