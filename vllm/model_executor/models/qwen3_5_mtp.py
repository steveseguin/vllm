# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3_5 MTP model."""

import os
import typing
from collections.abc import Callable, Iterable
from copy import copy

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm
from vllm.model_executor.models.qwen3_next import QwenNextMixtureOfExperts
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.qwen3_5 import Qwen3_5TextConfig
from vllm.transformers_utils.configs.qwen3_5_moe import Qwen3_5MoeTextConfig

from .interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    _require_is_multimodal,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    _merge_multimodal_embeddings,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)

logger = init_logger(__name__)

_QWEN3_5_MTP_PACKED_MODULES_MAPPING = {
    "qkv_proj": [
        "q_proj",
        "k_proj",
        "v_proj",
    ],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


def _mtp_prefix(prefix: str, suffix: str) -> str:
    return f"{prefix}.{suffix}" if prefix else suffix


def _make_block_fp8_mtp_config(prefix: str) -> Fp8Config:
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        ignored_layers=[
            _mtp_prefix(prefix, "fc"),
        ],
        weight_block_size=[128, 128],
    )
    quant_config.packed_modules_mapping = dict(_QWEN3_5_MTP_PACKED_MODULES_MAPPING)
    return quant_config


class Qwen3_5MTPPositionAdapter(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        rank: int,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.down = ColumnParallelLinear(
            hidden_size,
            rank,
            gather_output=True,
            bias=False,
            return_bias=False,
            quant_config=None,
            prefix=f"{prefix}.down",
        )
        self.up = ColumnParallelLinear(
            rank,
            hidden_size,
            gather_output=True,
            bias=False,
            return_bias=False,
            quant_config=None,
            prefix=f"{prefix}.up",
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        # positions is of shape (3, seq_len) if mrope is enabled for qwen2-vl,
        # otherwise (seq_len, ).
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    }
)
class Qwen3_5MultiTokenPredictor(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        model_config = vllm_config.model_config
        quant_config = vllm_config.quant_config
        mtp_vllm_config = vllm_config

        config: Qwen3_5TextConfig | Qwen3_5MoeTextConfig = model_config.hf_text_config

        self.config = config

        self.vocab_size = config.vocab_size

        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )

        if os.getenv("VLLM_QWEN35_MTP_FORCE_FP8_BLOCK", "0") == "1":
            quant_config = _make_block_fp8_mtp_config(prefix)
            mtp_vllm_config = copy(vllm_config)
            mtp_vllm_config.quant_config = quant_config
            logger.warning_once(
                "Forcing Qwen3.5 MTP drafter linear layers to block-FP8 "
                "quantization via VLLM_QWEN35_MTP_FORCE_FP8_BLOCK=1."
            )

        # Workaround: mtp.fc is stored as BF16 in NVFP4 checkpoints but is
        # missing from hf_quant_config.json exclude_modules. Force unquantized.
        # Ref: https://github.com/vllm-project/vllm/pull/38650
        # Ref: https://github.com/NVIDIA/Model-Optimizer/pull/1124
        fc_quant = (
            None
            if (quant_config and quant_config.get_name() == "modelopt_fp4")
            else quant_config
        )
        self.fc = ColumnParallelLinear(
            self.config.hidden_size * 2,
            self.config.hidden_size,
            gather_output=True,
            bias=False,
            return_bias=False,
            quant_config=fc_quant,
            prefix=f"{prefix}.fc",
        )

        self.num_position_fcs = int(
            getattr(config, "xpu_mtp_num_position_fcs", 0) or 0
        )
        if self.num_position_fcs < 0:
            raise ValueError("xpu_mtp_num_position_fcs must be non-negative")
        self.position_fcs = torch.nn.ModuleList(
            ColumnParallelLinear(
                self.config.hidden_size * 2,
                self.config.hidden_size,
                gather_output=True,
                bias=False,
                return_bias=False,
                # Candidate overlays store these FCs as BF16, matching the
                # checkpoint's explicit full-precision mtp.fc exception.
                quant_config=None,
                prefix=f"{prefix}.position_fcs.{idx}",
            )
            for idx in range(self.num_position_fcs)
        )

        self.num_position_adapters = int(
            getattr(config, "xpu_mtp_position_adapter_count", 0) or 0
        )
        self.position_adapter_rank = int(
            getattr(config, "xpu_mtp_position_adapter_rank", 0) or 0
        )
        if self.num_position_adapters < 0:
            raise ValueError(
                "xpu_mtp_position_adapter_count must be non-negative"
            )
        if self.num_position_adapters and self.position_adapter_rank <= 0:
            raise ValueError(
                "xpu_mtp_position_adapter_rank must be positive when "
                "xpu_mtp_position_adapter_count is enabled"
            )
        if (
            self.num_position_fcs
            and self.num_position_adapters
            and self.num_position_fcs != self.num_position_adapters
        ):
            raise ValueError(
                "position-specific FC and adapter counts must match: "
                f"{self.num_position_fcs} != {self.num_position_adapters}"
            )
        num_speculative_tokens = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config is not None
            else 0
        )
        for field, count in (
            ("xpu_mtp_num_position_fcs", self.num_position_fcs),
            (
                "xpu_mtp_position_adapter_count",
                self.num_position_adapters,
            ),
        ):
            if count and count < num_speculative_tokens:
                raise ValueError(
                    f"{field}={count} must cover num_speculative_tokens="
                    f"{num_speculative_tokens}"
                )
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        if (
            self.num_position_adapters
            and self.position_adapter_rank % tp_size != 0
        ):
            raise ValueError(
                "xpu_mtp_position_adapter_rank must be divisible by tensor "
                f"parallel size: {self.position_adapter_rank} % {tp_size} != 0"
            )
        self.position_adapters = torch.nn.ModuleList(
            Qwen3_5MTPPositionAdapter(
                self.config.hidden_size,
                self.position_adapter_rank,
                prefix=f"{prefix}.position_adapters.{idx}",
            )
            for idx in range(self.num_position_adapters)
        )

        self.layers = torch.nn.ModuleList(
            Qwen3_5DecoderLayer(
                mtp_vllm_config,
                layer_type="full_attention",
                prefix=f"{prefix}.layers.{idx}",
            )
            for idx in range(self.num_mtp_layers)
        )

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            assert hidden_states.shape[-1] == inputs_embeds.shape[-1]
            inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
            hidden_states = self.pre_fc_norm_hidden(hidden_states)
            hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
            fc = self.fc
            if self.num_position_fcs:
                if not 0 <= spec_step_idx < self.num_position_fcs:
                    raise ValueError(
                        "Qwen3.5 MTP spec_step_idx exceeds the configured "
                        "position-specific FC count: "
                        f"{spec_step_idx} >= {self.num_position_fcs}"
                    )
                fc = self.position_fcs[spec_step_idx]
            hidden_states = fc(hidden_states)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        current_step_idx = spec_step_idx % self.num_mtp_layers
        hidden_states, residual = self.layers[current_step_idx](
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
        )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        if self.num_position_adapters:
            if not 0 <= spec_step_idx < self.num_position_adapters:
                raise ValueError(
                    "Qwen3.5 MTP spec_step_idx exceeds the configured "
                    "position-specific adapter count: "
                    f"{spec_step_idx} >= {self.num_position_adapters}"
                )
            position_adapter = self.position_adapters[spec_step_idx]
            adapter_hidden = position_adapter.down(hidden_states)
            adapter_hidden = torch.nn.functional.silu(adapter_hidden)
            adapter_hidden = position_adapter.up(adapter_hidden)
            hidden_states = hidden_states + adapter_hidden
        return hidden_states

    def load_fused_expert_weights(
        self,
        name: str,
        params_dict: dict,
        loaded_weight: torch.Tensor,
        shard_id: str,
        num_experts: int,
    ) -> bool:
        param = params_dict[name]
        weight_loader = typing.cast(Callable[..., bool], param.weight_loader)
        loaded_local_expert = False
        for expert_id in range(num_experts):
            curr_expert_weight = loaded_weight[expert_id]
            success = weight_loader(
                param,
                curr_expert_weight,
                name,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=True,
            )
            if success:
                loaded_local_expert = True

        return loaded_local_expert

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts
            if hasattr(self.config, "num_experts")
            else 0,
        )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        is_fused_expert = False
        base_layer = (
            "base_layer." if any(".base_layer." in name for name in params_dict) else ""
        )
        fused_expert_params_mapping = [
            (f"experts.{base_layer}w13_weight", "experts.gate_up_proj", 0, "w1"),
            (f"experts.{base_layer}w2_weight", "experts.down_proj", 0, "w2"),
        ]
        num_experts = (
            self.config.num_experts if hasattr(self.config, "num_experts") else 0
        )
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            loaded_name = name
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if (
                    "experts.gate_up_proj" in loaded_name
                    or "experts.down_proj" in loaded_name
                ):
                    is_fused_expert = True
                    expert_params_mapping = fused_expert_params_mapping

                if weight_name not in loaded_name:
                    continue

                if "mlp.experts" in loaded_name:
                    continue

                name = loaded_name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                # Skip layers on other devices.
                if is_pp_missing_parameter(name, self):
                    continue
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    # Skip layers on other devices.
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    if is_fused_expert:
                        # qwen3.5 no need to transpose
                        # loaded_weight = loaded_weight.transpose(-1, -2)
                        if "experts.gate_up_proj" in name:
                            loaded_weight = loaded_weight.chunk(2, dim=-2)
                            success_w1 = self.load_fused_expert_weights(
                                name_mapped,
                                params_dict,
                                loaded_weight[0],
                                "w1",
                                num_experts,
                            )
                            success_w3 = self.load_fused_expert_weights(
                                name_mapped,
                                params_dict,
                                loaded_weight[1],
                                "w3",
                                num_experts,
                            )
                            success = success_w1 and success_w3
                        else:
                            # down_proj
                            success = self.load_fused_expert_weights(
                                name_mapped,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            )
                        if success:
                            name = name_mapped
                            break
                    else:
                        # Skip loading extra bias for GPTQ models.
                        if (
                            name_mapped.endswith(".bias")
                            or name_mapped.endswith("_bias")
                        ) and name_mapped not in params_dict:
                            continue
                        param = params_dict[name_mapped]
                        weight_loader = param.weight_loader
                        success = weight_loader(
                            param,
                            loaded_weight,
                            name_mapped,
                            shard_id=shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                    if success:
                        name = name_mapped
                        break
                else:
                    if is_expert_weight:
                        # We've checked that this is an expert weight
                        # However it's not mapped locally to this rank
                        # So we simply skip it
                        continue
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if is_pp_missing_parameter(name, self):
                        continue
                    if name not in params_dict:
                        logger.warning_once(
                            f"Parameter {name} not found in params_dict, skip loading"
                        )
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class _Qwen3_5MTPStaticPositionBase(nn.Module):
    position_index: int

    def __init__(
        self,
        model: "Qwen3_5MTP",
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.forward(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=self.position_index,
        )


_STATIC_POSITION_DYNAMIC_DIMS = {
    "input_ids": 0,
    "positions": -1,
    "intermediate_tensors": 0,
    "inputs_embeds": 0,
    "hidden_states": 0,
}


@support_torch_compile(dynamic_arg_dims=_STATIC_POSITION_DYNAMIC_DIMS)
class Qwen3_5MTPStaticPosition0(_Qwen3_5MTPStaticPositionBase):
    position_index = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.forward(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=0,
        )


@support_torch_compile(dynamic_arg_dims=_STATIC_POSITION_DYNAMIC_DIMS)
class Qwen3_5MTPStaticPosition1(_Qwen3_5MTPStaticPositionBase):
    position_index = 1

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.forward(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=1,
        )


@support_torch_compile(dynamic_arg_dims=_STATIC_POSITION_DYNAMIC_DIMS)
class Qwen3_5MTPStaticPosition2(_Qwen3_5MTPStaticPositionBase):
    position_index = 2

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.forward(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=2,
        )


@support_torch_compile(dynamic_arg_dims=_STATIC_POSITION_DYNAMIC_DIMS)
class Qwen3_5MTP(nn.Module, SupportsMultiModal):
    packed_modules_mapping = _QWEN3_5_MTP_PACKED_MODULES_MAPPING

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        cache_config = vllm_config.cache_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen3_5MTP currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )

        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.model = Qwen3_5MultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "mtp")
        )

        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.model.embed_input_ids,
            is_multimodal=is_multimodal,
        )

        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        is_multimodal = _require_is_multimodal(is_multimodal)

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        **kwargs: object,
    ):
        hidden_states = self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=spec_step_idx,
        )
        return hidden_states

    def make_static_position_model(
        self,
        position_index: int,
        *,
        vllm_config: VllmConfig,
    ) -> nn.Module:
        configured = max(
            self.model.num_position_fcs,
            self.model.num_position_adapters,
        )
        if configured < 3:
            raise ValueError(
                "Static Qwen3.5 MTP position dispatch requires at least three "
                f"position-specific modules, found {configured}."
            )
        classes: tuple[type[nn.Module], ...] = (
            Qwen3_5MTPStaticPosition0,
            Qwen3_5MTPStaticPosition1,
            Qwen3_5MTPStaticPosition2,
        )
        if not 0 <= position_index < len(classes):
            raise ValueError(
                f"Unsupported static Qwen3.5 MTP position {position_index}."
            )
        return classes[position_index](
            model=self,
            vllm_config=vllm_config,
            prefix=f"position_{position_index}",
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def get_hot_vocab_tokens(
        self,
        hidden_states: torch.Tensor,
        hot_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.logits_processor.get_hot_vocab_tokens(
            self.lm_head, hidden_states, hot_token_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        config = self.vllm_config.model_config.hf_text_config
        position_fc_count = int(
            getattr(config, "xpu_mtp_num_position_fcs", 0) or 0
        )
        position_adapter_count = int(
            getattr(config, "xpu_mtp_position_adapter_count", 0) or 0
        )
        required_checkpoint_names = {
            f"mtp.position_fcs.{index}.weight"
            for index in range(position_fc_count)
        }
        required_checkpoint_names.update(
            f"mtp.position_adapters.{index}.{direction}.weight"
            for index in range(position_adapter_count)
            for direction in ("down", "up")
        )
        seen_optional_names: set[str] = set()
        unexpected_optional_names: set[str] = set()

        def remap_weight_names(weights):
            for name, weight in weights:
                if name.startswith(
                    ("mtp.position_fcs.", "mtp.position_adapters.")
                ):
                    seen_optional_names.add(name)
                    if name not in required_checkpoint_names:
                        unexpected_optional_names.add(name)
                if name.startswith("mtp."):
                    name = name.replace("mtp.", "model.")
                elif any(key in name for key in ["embed_tokens", "lm_head"]):
                    if "embed_tokens" in name:
                        name = name.replace("language_model.", "")
                else:
                    continue
                yield name, weight

        loader = AutoWeightsLoader(self)
        loaded_params = loader.load_weights(remap_weight_names(weights))
        missing_checkpoint_names = sorted(
            required_checkpoint_names - seen_optional_names
        )
        if missing_checkpoint_names or unexpected_optional_names:
            raise ValueError(
                "Qwen3.5 MTP position-specific checkpoint weights do not "
                "match the configured counts: "
                f"missing={missing_checkpoint_names}, "
                f"unexpected={sorted(unexpected_optional_names)}"
            )
        required_param_names = {
            name.replace("mtp.", "model.")
            for name in required_checkpoint_names
        }
        missing_loaded_params = sorted(required_param_names - loaded_params)
        if missing_loaded_params:
            raise ValueError(
                "Configured Qwen3.5 MTP position-specific parameters were not "
                f"loaded: {missing_loaded_params}"
            )
        return loaded_params


class Qwen3_5MoeMTP(Qwen3_5MTP, QwenNextMixtureOfExperts):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.set_moe_parameters()
