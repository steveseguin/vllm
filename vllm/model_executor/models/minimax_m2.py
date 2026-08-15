# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2025 The MiniMax AI team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only MiniMaxM2 model."""

import os
from collections.abc import Iterable
from itertools import islice
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from transformers import PretrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoE,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.linear_attn import MiniMaxText01RMSNormTP
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import (
    _USE_LAYERNAME,
    LayerName,
    direct_register_custom_op,
)
from vllm.utils.xpu_decode_timing import timed_region
from vllm.utils.xpu_finite_trace import trace_tensor_graph

from .interfaces import EagleModelMixin, SupportsEagle3, SupportsLoRA, SupportsPP
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)


_MINIMAX_M2_FP16_ROUTER = (
    os.environ.get("VLLM_MINIMAX_M2_FP16_ROUTER", "0") == "1"
)
_MINIMAX_M2_FP16_ROUTER_AUDIT = (
    os.environ.get("VLLM_MINIMAX_M2_FP16_ROUTER_AUDIT", "0") == "1"
)
_MINIMAX_M2_CANDIDATE_ROUTER_TOPM = int(
    os.environ.get("VLLM_MINIMAX_M2_CANDIDATE_ROUTER_TOPM", "0")
)
_MINIMAX_M2_CANDIDATE_ROUTER_MAX_TOKENS = int(
    os.environ.get("VLLM_MINIMAX_M2_CANDIDATE_ROUTER_MAX_TOKENS", "4")
)
_MINIMAX_M2_CANDIDATE_ROUTER_XPU_REPAIR = (
    os.environ.get("VLLM_MINIMAX_M2_CANDIDATE_ROUTER_XPU_REPAIR", "0") == "1"
)
_MINIMAX_M2_ATTN_DELAY_ALLREDUCE = (
    os.environ.get("VLLM_MINIMAX_M2_ATTN_DELAY_ALLREDUCE", "0") == "1"
)
_MINIMAX_AR_FUSED_RMS_XPU = (
    os.environ.get("VLLM_MINIMAX_AR_FUSED_RMS_XPU", "0") == "1"
)
_MINIMAX_AR_RMS_XPU = (
    os.environ.get("VLLM_MINIMAX_AR_RMS_XPU", "0") == "1"
)
_MINIMAX_M2_MOE_DELAY_ALLREDUCE = (
    os.environ.get("VLLM_MINIMAX_MOE_DELAY_ALLREDUCE", "0") == "1"
)
_MINIMAX_M2_MOE_FULL_FORWARD_CUSTOM_OP = (
    os.environ.get("VLLM_MINIMAX_MOE_FULL_FORWARD_CUSTOM_OP", "0") == "1"
)
_MINIMAX_M2_MOE_FULL_FORWARD_CUSTOM_OP_MAX_TOKENS = int(
    os.environ.get("VLLM_MINIMAX_MOE_FULL_FORWARD_CUSTOM_OP_MAX_TOKENS", "4")
)
_MINIMAX_M2_MOE_FULL_FORWARD_INDEX_CUSTOM_OP = (
    os.environ.get("VLLM_MINIMAX_MOE_FULL_FORWARD_INDEX_CUSTOM_OP", "0") == "1"
)
_MINIMAX_M2_POST_ATTN_NORM_MOE_CUSTOM_OP = (
    os.environ.get("VLLM_MINIMAX_POST_ATTN_NORM_MOE_CUSTOM_OP", "0") == "1"
)
_MINIMAX_M2_POST_ATTN_NORM_MOE_CUSTOM_OP_MAX_TOKENS = int(
    os.environ.get("VLLM_MINIMAX_POST_ATTN_NORM_MOE_CUSTOM_OP_MAX_TOKENS", "4")
)
_MINIMAX_M2_DIST_RESIDUAL_ALLREDUCE = (
    os.environ.get("VLLM_MINIMAX_M2_DIST_RESIDUAL_ALLREDUCE", "0") == "1"
)
_MINIMAX_QK_RMS_XPU_HELPER = (
    os.environ.get("VLLM_MINIMAX_QK_RMS_XPU_HELPER", "0") == "1"
)
_MINIMAX_QK_RMS_XPU_HELPER_MAX_TOKENS = int(
    os.environ.get("VLLM_MINIMAX_QK_RMS_XPU_HELPER_MAX_TOKENS", "4")
)
_MINIMAX_QK_RMS_DIRECT_INPLACE_SCALE = (
    os.environ.get("VLLM_MINIMAX_QK_RMS_DIRECT_INPLACE_SCALE", "0") == "1"
)
_MINIMAX_QK_RMS_APPLY_TP_SCALE = (
    os.environ.get("VLLM_MINIMAX_QK_RMS_APPLY_TP_SCALE", "0") == "1"
)
_MINIMAX_QK_RMS_POST_AR_APPLY_CUSTOM_OP = (
    os.environ.get("VLLM_MINIMAX_QK_RMS_POST_AR_APPLY_CUSTOM_OP", "0") == "1"
)
_MINIMAX_QK_NORM_EAGER = (
    os.environ.get("VLLM_MINIMAX_QK_NORM_EAGER", "0") == "1"
)
_MINIMAX_QKV_NARROW_SPLIT = (
    os.environ.get("VLLM_MINIMAX_QKV_NARROW_SPLIT", "0") == "1"
)
_minimax_qk_rms_xpu = None
if _MINIMAX_QK_RMS_XPU_HELPER:
    try:
        import minimax_qk_rms_xpu as _minimax_qk_rms_xpu

        try:
            torch.library.register_fake("minimax_qk_rms_xpu::var")(
                lambda qkv, qk_var, q_size, kv_size: None
            )
            torch.library.register_fake("minimax_qk_rms_xpu::var_return")(
                lambda qkv, qk_var, q_size, kv_size: qk_var
            )
            torch.library.register_fake("minimax_qk_rms_xpu::var_alloc")(
                lambda qkv, q_size, kv_size: qkv.new_empty(
                    (qkv.shape[0], 2), dtype=torch.float32
                )
            )
            torch.library.register_fake("minimax_qk_rms_xpu::apply")(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_out,
                k_out,
                q_size,
                kv_size,
                eps: None
            )
            torch.library.register_fake("minimax_qk_rms_xpu::apply_return")(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_out,
                k_out,
                q_size,
                kv_size,
                eps: (q_out, k_out)
            )
            torch.library.register_fake("minimax_qk_rms_xpu::apply_alloc")(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_size,
                kv_size,
                eps: (
                    qkv.new_empty((qkv.shape[0], q_size)),
                    qkv.new_empty((qkv.shape[0], kv_size)),
                )
            )
            torch.library.register_fake("minimax_qk_rms_xpu::apply_scaled")(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_out,
                k_out,
                q_size,
                kv_size,
                eps,
                var_scale: None
            )
            torch.library.register_fake(
                "minimax_qk_rms_xpu::apply_scaled_return"
            )(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_out,
                k_out,
                q_size,
                kv_size,
                eps,
                var_scale: (q_out, k_out)
            )
            torch.library.register_fake(
                "minimax_qk_rms_xpu::apply_scaled_alloc"
            )(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_size,
                kv_size,
                eps,
                var_scale: (
                    qkv.new_empty((qkv.shape[0], q_size)),
                    qkv.new_empty((qkv.shape[0], kv_size)),
                )
            )
            torch.library.register_fake("minimax_qk_rms_xpu::apply_f32_weight")(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_out,
                k_out,
                q_size,
                kv_size,
                eps: None
            )
            torch.library.register_fake(
                "minimax_qk_rms_xpu::apply_f32_weight_return"
            )(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_out,
                k_out,
                q_size,
                kv_size,
                eps: (q_out, k_out)
            )
            torch.library.register_fake(
                "minimax_qk_rms_xpu::apply_f32_weight_alloc"
            )(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_size,
                kv_size,
                eps: (
                    qkv.new_empty((qkv.shape[0], q_size)),
                    qkv.new_empty((qkv.shape[0], kv_size)),
                )
            )
            torch.library.register_fake(
                "minimax_qk_rms_xpu::apply_f32_weight_scaled"
            )(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_out,
                k_out,
                q_size,
                kv_size,
                eps,
                var_scale: None
            )
            torch.library.register_fake(
                "minimax_qk_rms_xpu::apply_f32_weight_scaled_return"
            )(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_out,
                k_out,
                q_size,
                kv_size,
                eps,
                var_scale: (q_out, k_out)
            )
            torch.library.register_fake(
                "minimax_qk_rms_xpu::apply_f32_weight_scaled_alloc"
            )(
                lambda qkv,
                qk_var,
                q_weight,
                k_weight,
                q_size,
                kv_size,
                eps,
                var_scale: (
                    qkv.new_empty((qkv.shape[0], q_size)),
                    qkv.new_empty((qkv.shape[0], kv_size)),
                )
            )
        except RuntimeError:
            pass
    except Exception:
        _minimax_qk_rms_xpu = None

_minimax_ar_fused_rms_xpu = None
if _MINIMAX_AR_FUSED_RMS_XPU or _MINIMAX_AR_RMS_XPU:
    try:
        import minimax_ar_fused_rms_xpu as _minimax_ar_fused_rms_xpu
    except Exception:
        _minimax_ar_fused_rms_xpu = None
_MINIMAX_AR_FUSED_RMS_XPU_AVAILABLE = (
    _MINIMAX_AR_FUSED_RMS_XPU and _minimax_ar_fused_rms_xpu is not None
)
_MINIMAX_AR_RMS_XPU_AVAILABLE = (
    _MINIMAX_AR_RMS_XPU and _minimax_ar_fused_rms_xpu is not None
)

_minimax_m2_candidate_repair_topk = None
_minimax_m2_candidate_repair_import_failed = False
_MINIMAX_M2_MOE_LAYER_REGISTRY: dict[str, "MiniMaxM2MoE"] = {}
_MINIMAX_M2_MOE_LAYER_INDEX_REGISTRY: list["MiniMaxM2MoE"] = []
_MINIMAX_M2_ATTN_LAYER_INDEX_REGISTRY: list["MiniMaxM2Attention"] = []
_MINIMAX_M2_DECODER_LAYER_REGISTRY: dict[str, "MiniMaxM2DecoderLayer"] = {}

if TYPE_CHECKING:
    from typing import TypeAlias

    _minimax_layer_name_type: TypeAlias = str | LayerName
else:
    _minimax_layer_name_type = LayerName if _USE_LAYERNAME else str


@torch.compiler.assume_constant_result
def _resolve_minimax_moe_layer_name(layer_name: _minimax_layer_name_type) -> str:
    from torch._library.fake_class_registry import FakeScriptObject

    if isinstance(layer_name, LayerName):
        return layer_name.value
    if isinstance(layer_name, FakeScriptObject):
        return layer_name.real_obj.value
    return layer_name


def _minimax_m2_moe_forward_custom(
    hidden_states: torch.Tensor,
    layer_name: _minimax_layer_name_type,
) -> torch.Tensor:
    layer = _MINIMAX_M2_MOE_LAYER_REGISTRY[
        _resolve_minimax_moe_layer_name(layer_name)
    ]
    return layer._forward_impl_flat(hidden_states)


def _minimax_m2_moe_forward_custom_fake(
    hidden_states: torch.Tensor,
    layer_name: _minimax_layer_name_type,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="minimax_m2_moe_forward",
    op_func=_minimax_m2_moe_forward_custom,
    fake_impl=_minimax_m2_moe_forward_custom_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _minimax_m2_moe_forward_index_custom(
    hidden_states: torch.Tensor,
    layer_index: int,
) -> torch.Tensor:
    layer = _MINIMAX_M2_MOE_LAYER_INDEX_REGISTRY[layer_index]
    return layer._forward_impl_flat(hidden_states)


def _minimax_m2_moe_forward_index_custom_fake(
    hidden_states: torch.Tensor,
    layer_index: int,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="minimax_m2_moe_forward_index",
    op_func=_minimax_m2_moe_forward_index_custom,
    fake_impl=_minimax_m2_moe_forward_index_custom_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _minimax_m2_post_attn_norm_moe_custom(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_name: _minimax_layer_name_type,
) -> tuple[torch.Tensor, torch.Tensor]:
    layer = _MINIMAX_M2_DECODER_LAYER_REGISTRY[
        _resolve_minimax_moe_layer_name(layer_name)
    ]
    return layer._post_attention_norm_and_moe_impl(hidden_states, residual)


def _minimax_m2_post_attn_norm_moe_custom_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_name: _minimax_layer_name_type,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(residual)


direct_register_custom_op(
    op_name="minimax_m2_post_attn_norm_moe",
    op_func=_minimax_m2_post_attn_norm_moe_custom,
    fake_impl=_minimax_m2_post_attn_norm_moe_custom_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _minimax_m2_qk_rms_post_ar_apply_index_custom(
    qkv: torch.Tensor,
    qk_var: torch.Tensor,
    layer_index: int,
    q_size: int,
    kv_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    layer = _MINIMAX_M2_ATTN_LAYER_INDEX_REGISTRY[layer_index]
    if layer.q_norm.tp_world > 1:
        qk_var.mul_(1.0 / layer.q_norm.tp_world)
    q_weight = MiniMaxText01RMSNormTP._guard_weight(
        layer.q_norm, f"{layer.layer_name}.q_norm", qkv.shape[0]
    )
    k_weight = MiniMaxText01RMSNormTP._guard_weight(
        layer.k_norm, f"{layer.layer_name}.k_norm", qkv.shape[0]
    )
    if q_weight.dtype == qkv.dtype and k_weight.dtype == qkv.dtype:
        return torch.ops.minimax_qk_rms_xpu.apply_alloc(
            qkv,
            qk_var,
            q_weight,
            k_weight,
            q_size,
            kv_size,
            layer.q_norm.variance_epsilon,
        )
    return torch.ops.minimax_qk_rms_xpu.apply_f32_weight_alloc(
        qkv,
        qk_var,
        q_weight,
        k_weight,
        q_size,
        kv_size,
        layer.q_norm.variance_epsilon,
    )


def _minimax_m2_qk_rms_post_ar_apply_index_custom_fake(
    qkv: torch.Tensor,
    qk_var: torch.Tensor,
    layer_index: int,
    q_size: int,
    kv_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        qkv.new_empty((qkv.shape[0], q_size)),
        qkv.new_empty((qkv.shape[0], kv_size)),
    )


direct_register_custom_op(
    op_name="minimax_m2_qk_rms_post_ar_apply_index",
    op_func=_minimax_m2_qk_rms_post_ar_apply_index_custom,
    mutates_args=["qk_var"],
    fake_impl=_minimax_m2_qk_rms_post_ar_apply_index_custom_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


@torch.compiler.disable
def _minimax_forward_qk_eager(
    q_norm: MiniMaxText01RMSNormTP,
    k_norm: MiniMaxText01RMSNormTP,
    q: torch.Tensor,
    k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return MiniMaxText01RMSNormTP.forward_qk(q_norm, k_norm, q, k)


def _get_minimax_m2_candidate_repair_topk():
    global _minimax_m2_candidate_repair_topk
    global _minimax_m2_candidate_repair_import_failed
    if (
        not _MINIMAX_M2_CANDIDATE_ROUTER_XPU_REPAIR
        or _minimax_m2_candidate_repair_import_failed
    ):
        return None
    if _minimax_m2_candidate_repair_topk is not None:
        return _minimax_m2_candidate_repair_topk
    try:
        from custom_esimd_kernels_vllm import (
            minimax_m2_candidate_repair_topk as repair_topk,
        )
        if not hasattr(torch.ops.moe_int4_ops, "minimax_m2_candidate_repair_topk"):
            _minimax_m2_candidate_repair_import_failed = True
            return None
    except Exception:
        _minimax_m2_candidate_repair_import_failed = True
        return None
    _minimax_m2_candidate_repair_topk = repair_topk
    return repair_topk


class MiniMaxM2MoE(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.layer_name = prefix
        self._encoded_layer_name = LayerName(prefix) if _USE_LAYERNAME else prefix
        self._fp16_router_audit_printed: set[str] = set()
        self._layer_registry_index = len(_MINIMAX_M2_MOE_LAYER_INDEX_REGISTRY)
        _MINIMAX_M2_MOE_LAYER_REGISTRY[prefix] = self
        _MINIMAX_M2_MOE_LAYER_INDEX_REGISTRY.append(self)

        if self.tp_size > config.num_local_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_local_experts}."
            )
        self.use_routing_bias = getattr(config, "use_routing_bias", False)
        if self.use_routing_bias:
            self.e_score_correction_bias = nn.Parameter(
                torch.empty(config.num_local_experts, dtype=torch.float32)
            )
            self.e_score_correction_bias.weight_loader = (
                MiniMaxM2MoE.ebias_weight_loader
            )
        else:
            self.e_score_correction_bias = None

        self.experts = FusedMoE(
            num_experts=config.num_local_experts,
            top_k=config.num_experts_per_tok,
            scoring_func=config.scoring_func,
            e_score_correction_bias=self.e_score_correction_bias,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            renormalize=True,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            router_logits_dtype=torch.float32,
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            params_dtype=torch.float32,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )

    @staticmethod
    def ebias_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight.to(torch.float32))

    def _audit_fp16_router(
        self,
        router_logits_fp32: torch.Tensor,
        router_logits_fp16: torch.Tensor,
        num_tokens: int,
    ) -> None:
        audit_key = "decode" if num_tokens == 1 else "prefill"
        if audit_key in self._fp16_router_audit_printed:
            return
        self._fp16_router_audit_printed.add(audit_key)

        top_k = int(getattr(self.experts, "top_k", 8))
        with torch.no_grad():
            fp32_choice_scores = self._router_choice_scores(router_logits_fp32)
            fp16_choice_scores = self._router_choice_scores(router_logits_fp16)
            _, fp32_idx = torch.topk(fp32_choice_scores, k=top_k, dim=-1)
            _, fp16_idx = torch.topk(fp16_choice_scores, k=top_k, dim=-1)
            ordered_mismatch = (fp32_idx != fp16_idx).any(dim=-1).sum().item()
            set_mismatch = (
                torch.sort(fp32_idx, dim=-1).values
                != torch.sort(fp16_idx, dim=-1).values
            ).any(dim=-1).sum().item()
            max_abs_logit_delta = (
                router_logits_fp32 - router_logits_fp16
            ).abs().max().item()
            candidate_misses: list[tuple[int, int]] = []
            max_candidates = router_logits_fp16.shape[-1]
            for candidate_count in (12, 16, 32):
                if candidate_count > max_candidates:
                    continue
                _, fp16_candidates = torch.topk(
                    fp16_choice_scores, k=candidate_count, dim=-1
                )
                covered = (
                    fp32_idx.unsqueeze(-1) == fp16_candidates.unsqueeze(-2)
                ).any(dim=-1).all(dim=-1)
                candidate_misses.append(
                    (candidate_count, (~covered).sum().item())
                )
            max_abs_choice_delta = (
                fp32_choice_scores - fp16_choice_scores
            ).abs().max().item()

        print(
            "[minimax-fp16-router-audit] "
            f"layer={self.layer_name} phase={audit_key} tokens={num_tokens} "
            f"top_k={top_k} ordered_mismatch={ordered_mismatch} "
            f"set_mismatch={set_mismatch} "
            f"max_abs_logit_delta={max_abs_logit_delta:.6g} "
            f"max_abs_choice_delta={max_abs_choice_delta:.6g} "
            + " ".join(
                f"top{candidate_count}_candidate_miss={miss_count}"
                for candidate_count, miss_count in candidate_misses
            ),
            flush=True,
        )

    def _router_choice_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        scoring_func = getattr(self.experts, "scoring_func", "softmax")
        if scoring_func == "sigmoid":
            scores = router_logits.sigmoid()
        elif scoring_func == "softmax":
            scores = router_logits.softmax(dim=-1)
        elif scoring_func == "sqrtsoftplus":
            scores = torch.nn.functional.softplus(router_logits).sqrt()
        else:
            scores = router_logits
        if self.e_score_correction_bias is not None:
            scores = scores + self.e_score_correction_bias.to(
                scores.dtype
            ).unsqueeze(0)
        return scores

    def _candidate_router_topk(
        self, hidden_states: torch.Tensor, candidate_count: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        top_k = int(getattr(self.experts, "top_k", 8))
        candidate_count = max(top_k, candidate_count)
        gate_weight_fp32 = getattr(self.gate, "weight", None)
        if gate_weight_fp32 is None:
            raise RuntimeError("MiniMax candidate router requires gate.weight")
        if getattr(self.experts, "scoring_func", "softmax") != "sigmoid":
            raise RuntimeError(
                "MiniMax candidate router currently expects sigmoid routing"
            )
        if self.e_score_correction_bias is None:
            raise RuntimeError("MiniMax candidate router expects correction bias")

        router_logits_fp16 = torch.nn.functional.linear(
            hidden_states.to(torch.float16), self._gate_weight_fp16
        ).to(torch.float32)
        choice_scores_fp16 = self._router_choice_scores(router_logits_fp16)
        _, candidate_ids = torch.topk(
            choice_scores_fp16, k=candidate_count, dim=-1
        )

        repair_topk = _get_minimax_m2_candidate_repair_topk()
        if repair_topk is not None and hidden_states.device.type == "xpu":
            topk_weights, topk_ids = repair_topk(
                hidden_states,
                candidate_ids,
                gate_weight_fp32,
                self.e_score_correction_bias,
                top_k,
                getattr(self.experts, "renormalize", True),
            )
            return topk_weights.contiguous(), topk_ids.contiguous(), router_logits_fp16

        candidate_weights = gate_weight_fp32[candidate_ids.long()]
        exact_logits = (
            candidate_weights * hidden_states.to(torch.float32).unsqueeze(1)
        ).sum(dim=-1)
        exact_scores = exact_logits.sigmoid()
        exact_choice_scores = exact_scores + self.e_score_correction_bias[
            candidate_ids.long()
        ].to(exact_scores.dtype)
        _, local_topk = torch.topk(exact_choice_scores, k=top_k, dim=-1)
        topk_ids = candidate_ids.gather(1, local_topk).to(torch.int32)
        topk_weights = exact_scores.gather(1, local_topk).to(torch.float32)
        if getattr(self.experts, "renormalize", True):
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        return topk_weights.contiguous(), topk_ids.contiguous(), router_logits_fp16

    def _can_use_candidate_router(
        self, hidden_states: torch.Tensor, num_tokens: int
    ) -> bool:
        if (
            _MINIMAX_M2_CANDIDATE_ROUTER_TOPM <= 0
            or not hasattr(self, "_gate_weight_fp16")
            or num_tokens > _MINIMAX_M2_CANDIDATE_ROUTER_MAX_TOKENS
        ):
            return False
        runner = self.experts.runner
        if getattr(runner, "do_naive_dispatch_combine", False):
            return False
        if getattr(runner.moe_config, "pcp_size", 1) != 1:
            return False
        quant_method = getattr(runner, "_quant_method", None)
        if quant_method is None or getattr(quant_method, "is_monolithic", False):
            return False
        should_apply_decode_monolithic = getattr(
            quant_method, "should_apply_decode_monolithic", None
        )
        if (
            should_apply_decode_monolithic is not None
            and should_apply_decode_monolithic(self.experts, hidden_states)
        ):
            return False
        return True

    def _forward_impl_flat(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if self._can_use_candidate_router(hidden_states, num_tokens):
            with timed_region("minimax.moe.router_linear"):
                topk_weights, topk_ids, router_logits = self._candidate_router_topk(
                    hidden_states, _MINIMAX_M2_CANDIDATE_ROUTER_TOPM
                )
                if _MINIMAX_M2_FP16_ROUTER_AUDIT:
                    router_logits_fp32, _ = self.gate(hidden_states.to(torch.float32))
                    self._audit_fp16_router(
                        router_logits_fp32, router_logits, num_tokens
                    )
                self.experts.router._precomputed_topk = (topk_weights, topk_ids)
            with timed_region("minimax.moe.experts_total"):
                try:
                    final_hidden_states = self.experts(
                        hidden_states=hidden_states, router_logits=router_logits
                    )
                finally:
                    if (
                        getattr(self.experts.router, "_precomputed_topk", None)
                        is not None
                    ):
                        self.experts.router._precomputed_topk = None
            return final_hidden_states

        # router_logits: (num_tokens, n_experts)
        with timed_region("minimax.moe.router_linear"):
            if _MINIMAX_M2_FP16_ROUTER and hasattr(self, "_gate_weight_fp16"):
                router_logits_fp16 = torch.nn.functional.linear(
                    hidden_states.to(torch.float16), self._gate_weight_fp16
                ).to(torch.float32)
                if _MINIMAX_M2_FP16_ROUTER_AUDIT:
                    router_logits_fp32, _ = self.gate(hidden_states.to(torch.float32))
                    self._audit_fp16_router(
                        router_logits_fp32, router_logits_fp16, num_tokens
                    )
                router_logits = router_logits_fp16
            else:
                router_logits, _ = self.gate(hidden_states.to(torch.float32))
                if (
                    _MINIMAX_M2_FP16_ROUTER_AUDIT
                    and hasattr(self, "_gate_weight_fp16")
                ):
                    router_logits_fp16 = torch.nn.functional.linear(
                        hidden_states.to(torch.float16), self._gate_weight_fp16
                    ).to(torch.float32)
                    self._audit_fp16_router(
                        router_logits, router_logits_fp16, num_tokens
                    )
        with timed_region("minimax.moe.experts_total"):
            final_hidden_states = self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )

        return final_hidden_states

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if (
            _MINIMAX_M2_MOE_FULL_FORWARD_CUSTOM_OP
            and hidden_states.device.type == "xpu"
            and hidden_states.shape[0]
            <= _MINIMAX_M2_MOE_FULL_FORWARD_CUSTOM_OP_MAX_TOKENS
            and hidden_states.is_contiguous()
        ):
            if _MINIMAX_M2_MOE_FULL_FORWARD_INDEX_CUSTOM_OP:
                final_hidden_states = torch.ops.vllm.minimax_m2_moe_forward_index(
                    hidden_states, self._layer_registry_index
                )
            else:
                final_hidden_states = torch.ops.vllm.minimax_m2_moe_forward(
                    hidden_states, self._encoded_layer_name
                )
        else:
            final_hidden_states = self._forward_impl_flat(hidden_states)

        return final_hidden_states.view(num_tokens, hidden_dim)


class MiniMaxM2Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rotary_dim: int,
        rope_parameters: dict[str, Any] | None = None,
        attn_window_size: int | None = None,
        max_position_embeddings: int = 8192,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_name = prefix
        self._layer_registry_index = len(_MINIMAX_M2_ATTN_LAYER_INDEX_REGISTRY)
        _MINIMAX_M2_ATTN_LAYER_INDEX_REGISTRY.append(self)
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or (hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
            reduce_results=not (
                _MINIMAX_M2_ATTN_DELAY_ALLREDUCE
                or _MINIMAX_AR_FUSED_RMS_XPU_AVAILABLE
                or _MINIMAX_AR_RMS_XPU_AVAILABLE
            ),
        )

        if (
            rope_parameters is not None
            and "partial_rotary_factor" not in rope_parameters
        ):
            rope_parameters["partial_rotary_factor"] = rotary_dim / self.head_dim
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position_embeddings,
            rope_parameters=rope_parameters,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            per_layer_sliding_window=attn_window_size,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

        self.q_norm = MiniMaxText01RMSNormTP(
            self.head_dim * self.total_num_heads, eps=rms_norm_eps
        )
        self.q_norm.trace_name = f"{prefix}.q_norm"
        self.k_norm = MiniMaxText01RMSNormTP(
            self.head_dim * self.total_num_kv_heads, eps=rms_norm_eps
        )
        self.k_norm.trace_name = f"{prefix}.k_norm"

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        with timed_region("minimax.attn.qkv"):
            qkv, _ = self.qkv_proj(hidden_states)
        trace_tensor_graph(f"{self.layer_name}.qkv", qkv)
        use_qk_helper = (
            _MINIMAX_QK_RMS_XPU_HELPER
            and qkv.shape[0] <= _MINIMAX_QK_RMS_XPU_HELPER_MAX_TOKENS
            and qkv.is_xpu
            and qkv.is_contiguous()
            and qkv.dtype in (torch.float16, torch.bfloat16)
            and _minimax_qk_rms_xpu is not None
            and hasattr(torch.ops, "minimax_qk_rms_xpu")
            and hasattr(torch.ops.minimax_qk_rms_xpu, "var_alloc")
            and (
                (
                    self.q_norm.weight.dtype == qkv.dtype
                    and self.k_norm.weight.dtype == qkv.dtype
                    and hasattr(torch.ops.minimax_qk_rms_xpu, "apply_alloc")
                    and (
                        not _MINIMAX_QK_RMS_APPLY_TP_SCALE
                        or hasattr(
                            torch.ops.minimax_qk_rms_xpu,
                            "apply_scaled_alloc",
                        )
                    )
                )
                or (
                    self.q_norm.weight.dtype == torch.float32
                    and self.k_norm.weight.dtype == torch.float32
                    and hasattr(
                        torch.ops.minimax_qk_rms_xpu,
                        "apply_f32_weight_alloc",
                    )
                    and (
                        not _MINIMAX_QK_RMS_APPLY_TP_SCALE
                        or hasattr(
                            torch.ops.minimax_qk_rms_xpu,
                            "apply_f32_weight_scaled_alloc",
                        )
                    )
                )
            )
        )
        if use_qk_helper:
            with timed_region("minimax.attn.qk_norm"):
                qk_post_ar_apply_custom = False
                qk_var = torch.ops.minimax_qk_rms_xpu.var_alloc(
                    qkv, self.q_size, self.kv_size
                )
                qk_var_scale = 1.0
                if self.q_norm.tp_world > 1:
                    if (
                        _MINIMAX_QK_RMS_DIRECT_INPLACE_SCALE
                        and qk_var.dtype == torch.float32
                        and qk_var.numel() <= 2
                        and hasattr(torch.ops, "vllm")
                        and hasattr(torch.ops.vllm, "all_reduce_inplace")
                    ):
                        torch.ops.vllm.all_reduce_inplace(
                            qk_var, group_name=get_tp_group().unique_name
                        )
                        if (
                            _MINIMAX_QK_RMS_POST_AR_APPLY_CUSTOM_OP
                            and not _MINIMAX_QK_RMS_APPLY_TP_SCALE
                            and hasattr(
                                torch.ops.vllm,
                                "minimax_m2_qk_rms_post_ar_apply_index",
                            )
                        ):
                            q, k = (
                                torch.ops.vllm
                                .minimax_m2_qk_rms_post_ar_apply_index(
                                    qkv,
                                    qk_var,
                                    self._layer_registry_index,
                                    self.q_size,
                                    self.kv_size,
                                )
                            )
                            qk_post_ar_apply_custom = True
                        elif _MINIMAX_QK_RMS_APPLY_TP_SCALE:
                            qk_var_scale = 1.0 / self.q_norm.tp_world
                        else:
                            qk_var.mul_(1.0 / self.q_norm.tp_world)
                    else:
                        qk_var = (
                            tensor_model_parallel_all_reduce(qk_var)
                            / self.q_norm.tp_world
                        )
                if not qk_post_ar_apply_custom:
                    q_weight = MiniMaxText01RMSNormTP._guard_weight(
                        self.q_norm, f"{self.layer_name}.q_norm", qkv.shape[0]
                    )
                    k_weight = MiniMaxText01RMSNormTP._guard_weight(
                        self.k_norm, f"{self.layer_name}.k_norm", qkv.shape[0]
                    )
                    if q_weight.dtype == qkv.dtype and k_weight.dtype == qkv.dtype:
                        if qk_var_scale != 1.0:
                            q, k = torch.ops.minimax_qk_rms_xpu.apply_scaled_alloc(
                                qkv,
                                qk_var,
                                q_weight,
                                k_weight,
                                self.q_size,
                                self.kv_size,
                                self.q_norm.variance_epsilon,
                                qk_var_scale,
                            )
                        else:
                            q, k = torch.ops.minimax_qk_rms_xpu.apply_alloc(
                                qkv,
                                qk_var,
                                q_weight,
                                k_weight,
                                self.q_size,
                                self.kv_size,
                                self.q_norm.variance_epsilon,
                            )
                    else:
                        if qk_var_scale != 1.0:
                            q, k = (
                                torch.ops.minimax_qk_rms_xpu
                                .apply_f32_weight_scaled_alloc(
                                    qkv,
                                    qk_var,
                                    q_weight,
                                    k_weight,
                                    self.q_size,
                                    self.kv_size,
                                    self.q_norm.variance_epsilon,
                                    qk_var_scale,
                                )
                            )
                        else:
                            q, k = (
                                torch.ops.minimax_qk_rms_xpu
                                .apply_f32_weight_alloc(
                                    qkv,
                                    qk_var,
                                    q_weight,
                                    k_weight,
                                    self.q_size,
                                    self.kv_size,
                                    self.q_norm.variance_epsilon,
                                )
                            )
            if _MINIMAX_QKV_NARROW_SPLIT:
                v = qkv.narrow(-1, self.q_size + self.kv_size, self.kv_size)
            else:
                v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)[2]
        else:
            if _MINIMAX_QKV_NARROW_SPLIT:
                q = qkv.narrow(-1, 0, self.q_size)
                k = qkv.narrow(-1, self.q_size, self.kv_size)
                v = qkv.narrow(-1, self.q_size + self.kv_size, self.kv_size)
            else:
                q, k, v = qkv.split(
                    [self.q_size, self.kv_size, self.kv_size], dim=-1
                )
            with timed_region("minimax.attn.qk_norm"):
                if _MINIMAX_QK_NORM_EAGER:
                    q, k = _minimax_forward_qk_eager(
                        self.q_norm, self.k_norm, q, k
                    )
                else:
                    q, k = MiniMaxText01RMSNormTP.forward_qk(
                        self.q_norm, self.k_norm, q, k
                    )
        trace_tensor_graph(f"{self.layer_name}.q_after_qk_norm", q)
        trace_tensor_graph(f"{self.layer_name}.k_after_qk_norm", k)
        trace_tensor_graph(f"{self.layer_name}.v", v)
        with timed_region("minimax.attn.rope"):
            q, k = self.rotary_emb(positions, q, k)
        trace_tensor_graph(f"{self.layer_name}.q_after_rope", q)
        trace_tensor_graph(f"{self.layer_name}.k_after_rope", k)
        with timed_region("minimax.attn.kv_attention"):
            attn_output = self.attn(q, k, v)
        trace_tensor_graph(f"{self.layer_name}.attn_output", attn_output)
        with timed_region("minimax.attn.o_proj"):
            output, _ = self.o_proj(attn_output)
        trace_tensor_graph(f"{self.layer_name}.o_proj_output", output)
        return output


class MiniMaxM2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        prefix: str,
        model_config: ModelConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        if hasattr(config, "max_model_len") and isinstance(config.max_model_len, int):
            max_position_embeddings = max(
                config.max_position_embeddings, config.max_model_len
            )
        # DecoderLayers are created with `make_layers` which passes the prefix
        # with the layer's index.
        layer_idx = int(prefix.split(sep=".")[-1])

        self.layer_idx = layer_idx
        self.layer_name = prefix
        self._encoded_layer_name = LayerName(prefix) if _USE_LAYERNAME else prefix
        _MINIMAX_M2_DECODER_LAYER_REGISTRY[prefix] = self
        self.self_attn = MiniMaxM2Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rotary_dim=config.rotary_dim,
            rope_parameters=config.rope_parameters,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, "attention_bias", False),
            head_dim=getattr(config, "head_dim", None),
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )

        self.block_sparse_moe = MiniMaxM2MoE(
            config=config,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def _allreduce_with_rank0_residual(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        if _MINIMAX_M2_DIST_RESIDUAL_ALLREDUCE:
            hidden_states = hidden_states + residual * (1.0 / self.tp_size)
            return tensor_model_parallel_all_reduce(hidden_states)
        if self.tp_rank == 0:
            hidden_states = hidden_states + residual
        return tensor_model_parallel_all_reduce(hidden_states)

    def _can_use_post_attention_norm_moe_custom_op(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> bool:
        if (
            not _MINIMAX_M2_POST_ATTN_NORM_MOE_CUSTOM_OP
            or residual is None
            or hidden_states.device.type != "xpu"
            or hidden_states.shape[0]
            > _MINIMAX_M2_POST_ATTN_NORM_MOE_CUSTOM_OP_MAX_TOKENS
            or not hidden_states.is_contiguous()
            or not residual.is_contiguous()
            or _MINIMAX_AR_RMS_XPU_AVAILABLE
            or _MINIMAX_AR_FUSED_RMS_XPU_AVAILABLE
            or _MINIMAX_M2_ATTN_DELAY_ALLREDUCE
        ):
            return False
        return True

    def _post_attention_norm_and_moe_impl(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = self.block_sparse_moe(hidden_states)
        return hidden_states, residual

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> torch.Tensor:
        trace_tensor_graph(f"minimax.layer{self.layer_idx}.input", hidden_states)
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        elif _MINIMAX_M2_MOE_DELAY_ALLREDUCE and self.tp_size > 1:
            with timed_region("minimax.moe.delayed_residual_allreduce"):
                hidden_states = self._allreduce_with_rank0_residual(
                    hidden_states, residual
                )
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        trace_tensor_graph(
            f"minimax.layer{self.layer_idx}.after_input_norm", hidden_states
        )
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )
        trace_tensor_graph(f"minimax.layer{self.layer_idx}.after_attn", hidden_states)

        # Fully Connected
        if _MINIMAX_AR_RMS_XPU_AVAILABLE and self.tp_size > 1:
            with timed_region("minimax.attn.ar_rms_xpu"):
                ar_input = hidden_states
                if self.tp_rank == 0:
                    ar_input = ar_input + residual
                hidden_states, residual = (
                    torch.ops.minimax_ar_fused_rms_xpu.ar_rms(
                        ar_input.contiguous(),
                        self.post_attention_layernorm.weight.data,
                        get_tp_group().device_group.group_name,
                        self.post_attention_layernorm.variance_epsilon,
                    )
                )
        elif _MINIMAX_AR_FUSED_RMS_XPU_AVAILABLE and self.tp_size > 1:
            with timed_region("minimax.attn.ar_fused_rms_xpu"):
                hidden_states, residual = (
                    torch.ops.minimax_ar_fused_rms_xpu.ar_fused_add_rms(
                        hidden_states,
                        residual,
                        self.post_attention_layernorm.weight.data,
                        get_tp_group().device_group.group_name,
                        self.post_attention_layernorm.variance_epsilon,
                    )
                )
        elif self._can_use_post_attention_norm_moe_custom_op(
            hidden_states, residual
        ):
            hidden_states, residual = (
                torch.ops.vllm.minimax_m2_post_attn_norm_moe(
                    hidden_states, residual, self._encoded_layer_name
                )
            )
            trace_tensor_graph(
                f"minimax.layer{self.layer_idx}.after_moe", hidden_states
            )
            return hidden_states, residual
        elif _MINIMAX_M2_ATTN_DELAY_ALLREDUCE and self.tp_size > 1:
            with timed_region("minimax.attn.delayed_residual_allreduce"):
                hidden_states = self._allreduce_with_rank0_residual(
                    hidden_states, residual
                )
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
        else:
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
        trace_tensor_graph(
            f"minimax.layer{self.layer_idx}.after_post_attn_norm", hidden_states
        )

        hidden_states = self.block_sparse_moe(hidden_states)
        trace_tensor_graph(f"minimax.layer{self.layer_idx}.after_moe", hidden_states)

        return hidden_states, residual


@support_torch_compile
class MiniMaxM2Model(nn.Module, EagleModelMixin):
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: MiniMaxM2DecoderLayer(
                config,
                prefix,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
            ),
            prefix=f"{prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer)
        ):
            hidden_states, residual = layer(positions, hidden_states, residual)
            self._maybe_add_hidden_state(
                aux_hidden_states, idx + 1, hidden_states, residual
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        if (
            _MINIMAX_M2_MOE_DELAY_ALLREDUCE
            and self.tp_size > 1
            and residual is not None
        ):
            if self.tp_rank == 0:
                hidden_states = hidden_states + residual
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, _ = self.norm(hidden_states, residual)
        trace_tensor_graph("minimax.model.final_hidden", hidden_states)
        if (
            os.environ.get("VLLM_MINIMAX_M2_CLONE_FINAL_HIDDEN", "0") == "1"
            and hidden_states.device.type == "xpu"
        ):
            hidden_states = hidden_states.contiguous().clone()

        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states

        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_local_experts,
        )

    def sanitize_qk_norm_weights_for_capture(self) -> dict[str, int]:
        stats = {
            "qk_norms": 0,
            "had_clean_cpu": 0,
            "weight_was_sane": 0,
            "repaired": 0,
            "sanitized": 0,
        }
        for layer in self.layers:
            if not isinstance(layer, MiniMaxM2DecoderLayer):
                continue
            for norm_name in ("q_norm", "k_norm"):
                norm = getattr(layer.self_attn, norm_name, None)
                if not isinstance(norm, MiniMaxText01RMSNormTP):
                    continue
                result = MiniMaxText01RMSNormTP.sanitize_weight_for_capture(
                    norm,
                    getattr(norm, "trace_name", f"{layer.layer_idx}.{norm_name}"),
                )
                stats["qk_norms"] += 1
                for key in ("had_clean_cpu", "weight_was_sane", "repaired", "sanitized"):
                    stats[key] += int(bool(result[key]))
        return stats

    def _init_fp16_router_buffers(self) -> None:
        for layer in self.layers:
            if not isinstance(layer, MiniMaxM2DecoderLayer):
                continue
            moe = layer.block_sparse_moe
            gate_weight = getattr(moe.gate, "weight", None)
            if gate_weight is None:
                continue
            gate_weight_fp16 = gate_weight.detach().to(torch.float16).contiguous()
            if "_gate_weight_fp16" in moe._buffers:
                moe._buffers["_gate_weight_fp16"] = gate_weight_fp16
            else:
                moe.register_buffer(
                    "_gate_weight_fp16", gate_weight_fp16, persistent=False
                )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = self.get_expert_mapping()

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model

            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if is_pp_missing_parameter(name, self):
                    continue

                # Remap qkv_proj.[kv]_scale to attn.[kv]_scale
                if name.endswith((".k_scale", ".v_scale")):
                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped_name is not None and remapped_name in params_dict:
                        param = params_dict[remapped_name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                        break

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)

                    if is_pp_missing_parameter(name, self):
                        continue

                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue

                    # Remapping the name of FP8 kv-scale.
                    name = maybe_remap_kv_scale_name(name, params_dict)
                    if name is None:
                        continue

                    if is_pp_missing_parameter(name, self):
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        if (
            _MINIMAX_M2_FP16_ROUTER
            or _MINIMAX_M2_FP16_ROUTER_AUDIT
            or _MINIMAX_M2_CANDIDATE_ROUTER_TOPM > 0
        ):
            self._init_fp16_router_buffers()
        return loaded_params


class MiniMaxM2ForCausalLM(nn.Module, SupportsLoRA, SupportsPP, SupportsEagle3):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        if hasattr(vllm_config.model_config, "max_model_len"):
            self.config.max_model_len = vllm_config.model_config.max_model_len
        self.model = MiniMaxM2Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

    def sanitize_qk_norm_weights_for_capture(self) -> dict[str, int]:
        return self.model.sanitize_qk_norm_weights_for_capture()


def get_spec_layer_idx_from_weight_name(
    config: PretrainedConfig, weight_name: str
) -> int | None:
    if hasattr(config, "num_mtp_modules") and (config.num_mtp_modules > 0):
        layer_idx = config.num_hidden_layers
        for i in range(config.num_mtp_modules):
            if weight_name.startswith(f"model.layers.{layer_idx + i}."):
                return layer_idx + i
    return None
