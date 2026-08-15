# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import operator
import os

import torch
from torch import fx

from vllm.logger import init_logger

from ..fx_utils import is_func
from ..vllm_inductor_pass import VllmInductorPass

logger = init_logger(__name__)


class XpuDedupInt8QuantPass(VllmInductorPass):
    """Reuse duplicate dynamic INT8 activation quantization on XPU.

    Qwen3.6 A3B has several adjacent INT8 GEMMs fed by the same normalized
    activation. The default graph quantizes that same activation separately for
    each GEMM. Since _xpu_C.per_token_quant_int8_xpu is pure and its output
    depends only on the activation tensor, later identical quant calls can reuse
    the first tuple exactly.
    """

    def _strip_view_ops(self, node: fx.Node) -> fx.Node:
        while isinstance(node, fx.Node):
            if node.op == "call_method" and node.target == "contiguous":
                node = node.args[0]
                continue
            if node.op == "call_method" and node.target in ("view", "reshape"):
                node = node.args[0]
                continue
            if is_func(node, torch.ops.aten.contiguous.default):
                node = node.args[0]
                continue
            if is_func(node, torch.ops.aten.view.default) or is_func(
                node, torch.ops.aten.reshape.default
            ):
                node = node.args[0]
                continue
            break
        return node

    def _quant_input_key(self, node: fx.Node) -> tuple[fx.Node, str, str] | None:
        if not node.args or not isinstance(node.args[0], fx.Node):
            return None
        input_node = node.args[0]
        meta_val = input_node.meta.get("val")
        if meta_val is None or not hasattr(meta_val, "shape"):
            return None
        base = self._strip_view_ops(input_node)
        shape = ",".join(str(dim) for dim in meta_val.shape)
        dtype = str(getattr(meta_val, "dtype", ""))
        return base, shape, dtype

    def _is_xpu_int8_quant(self, node: fx.Node) -> bool:
        if node.op != "call_function":
            return False
        try:
            packet = torch.ops._xpu_C.per_token_quant_int8_xpu
            default = packet.default
        except AttributeError:
            return False
        if node.target == packet or node.target == default:
            return True
        return "per_token_quant_int8_xpu" in str(node.target)

    def _is_getitem(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target == operator.getitem

    def _replace_duplicate_with_cloned_prev(
        self, graph: fx.Graph, node: fx.Node, prev: fx.Node
    ) -> int:
        cloned_outputs = 0
        for user in list(node.users):
            if not self._is_getitem(user):
                continue
            if len(user.args) < 2 or user.args[1] not in (0, 1):
                continue
            with graph.inserting_after(user):
                cloned = graph.call_function(torch.ops.aten.clone.default,
                                             args=(user,))
            for consumer in list(user.users):
                if consumer is not cloned:
                    consumer.replace_input_with(user, cloned)
            cloned_outputs += 1

        if cloned_outputs:
            node.replace_all_uses_with(prev)
        return cloned_outputs

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        seen: dict[tuple[fx.Node, str, str], fx.Node] = {}
        count = 0
        cloned = 0
        candidates = 0
        mode = os.getenv("VLLM_XPU_DEDUP_INT8_QUANT", "0").strip().lower()
        clone_reuse = mode == "clone"
        for node in list(graph.nodes):
            if not self._is_xpu_int8_quant(node):
                continue
            candidates += 1
            key = self._quant_input_key(node)
            if key is None:
                continue
            prev = seen.get(key)
            if prev is None:
                seen[key] = node
                continue
            if clone_reuse:
                cloned += self._replace_duplicate_with_cloned_prev(
                    graph, node, prev)
            else:
                node.replace_all_uses_with(prev)
            count += 1

        if count:
            graph.eliminate_dead_code()
            graph.lint()
        logger.info(
            "XPU INT8 quant dedup mode=%s saw %s quant nodes, removed %s "
            "duplicates, and inserted %s cloned tuple outputs",
            mode,
            candidates,
            count,
            cloned,
        )
