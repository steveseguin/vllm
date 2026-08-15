# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import os
from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from vllm.config import CacheConfig, ModelConfig, get_current_vllm_config
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.lightning_attn import (
    lightning_attention,
    linear_decode_forward_triton,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.utils.xpu_decode_timing import allreduce_label
from vllm.utils.xpu_finite_trace import trace_tensor_graph
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.linear_attn import LinearAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

_MINIMAX_QK_VAR_SPLIT_ALLREDUCE = (
    os.environ.get("VLLM_MINIMAX_QK_VAR_SPLIT_ALLREDUCE", "0") == "1"
)
_MINIMAX_QK_NORM_DECOMPOSED = (
    os.environ.get("VLLM_MINIMAX_QK_NORM_DECOMPOSED", "0") == "1"
)
_MINIMAX_QK_NORM_TOKEN_CHUNK = int(
    os.environ.get("VLLM_MINIMAX_QK_NORM_TOKEN_CHUNK", "0") or "0"
)
_MINIMAX_QK_NORM_CPU_PREFILL_THRESHOLD = int(
    os.environ.get("VLLM_MINIMAX_QK_NORM_CPU_PREFILL_THRESHOLD", "0") or "0"
)
_MINIMAX_QK_NORM_RESTORE_WEIGHT = (
    os.environ.get("VLLM_MINIMAX_QK_NORM_RESTORE_WEIGHT", "0") == "1"
)
_MINIMAX_QK_NORM_RESTORE_WEIGHT_MIN_TOKENS = int(
    os.environ.get("VLLM_MINIMAX_QK_NORM_RESTORE_WEIGHT_MIN_TOKENS", "2") or "2"
)
_MINIMAX_QK_NORM_COMPILE_USE_PARAM = (
    os.environ.get("VLLM_MINIMAX_QK_NORM_COMPILE_USE_PARAM", "0") == "1"
)
_MINIMAX_QK_NORM_PRECAPTURE_SANITIZE = (
    os.environ.get("VLLM_MINIMAX_QK_NORM_PRECAPTURE_SANITIZE", "0") == "1"
)
_MINIMAX_QK_NORM_PRECAPTURE_USE_PARAM = (
    os.environ.get("VLLM_MINIMAX_QK_NORM_PRECAPTURE_USE_PARAM", "1") == "1"
)


@CustomOp.register("minimax_text01_rmsnorm_tp")
class MiniMaxText01RMSNormTP(CustomOp):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        weight_shard_world_size: int | None = None,
        weight_shard_rank: int | None = None,
    ) -> None:
        super().__init__()
        self.tp_world = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.weight_shard_world = weight_shard_world_size or self.tp_world
        self.weight_shard_rank = (
            self.tp_rank if weight_shard_rank is None else weight_shard_rank
        )

        self.weight = nn.Parameter(torch.ones(hidden_size // self.weight_shard_world))
        self.weight.weight_loader = partial(
            self.weight_loader,
            shard_world_size=self.weight_shard_world,
            shard_rank=self.weight_shard_rank,
        )
        self.variance_epsilon = eps

    @staticmethod
    def weight_loader(
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_world_size: int | None = None,
        shard_rank: int | None = None,
    ) -> None:
        if shard_world_size is None:
            shard_world_size = get_tensor_model_parallel_world_size()
        if shard_rank is None:
            shard_rank = get_tensor_model_parallel_rank()

        shard_size = loaded_weight.shape[0] // shard_world_size
        shard = slice(shard_rank * shard_size, (shard_rank + 1) * shard_size)
        clean_weight = loaded_weight[shard].detach()
        param.data.copy_(clean_weight)
        param._minimax_clean_weight_cpu = clean_weight.cpu().clone()
        if param.is_xpu:
            param._minimax_clean_weight_xpu = param.detach().clone()

    @staticmethod
    def _clean_weight_xpu(
        norm: "MiniMaxText01RMSNormTP",
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        clean_weight_xpu = getattr(
            norm,
            "_minimax_clean_weight_xpu",
            getattr(norm.weight, "_minimax_clean_weight_xpu", None),
        )
        if (
            clean_weight_xpu is not None
            and clean_weight_xpu.dtype == dtype
            and clean_weight_xpu.device == device
        ):
            return clean_weight_xpu
        return None

    @staticmethod
    def _weight_is_sane(weight_cpu: torch.Tensor) -> bool:
        return bool(
            torch.isfinite(weight_cpu).all()
            and weight_cpu.abs().max().item() < 1024.0
        )

    @staticmethod
    def sanitize_weight_for_capture(
        norm: "MiniMaxText01RMSNormTP",
        trace_name: str,
    ) -> dict[str, bool | str]:
        """Repair/store q/k RMSNorm weights before graph capture.

        The forward-time restore guard is intentionally conservative, but if it
        hoists side clean-weight tensors into the captured graph we lose the old
        fast scheduling or risk stale AOT state. This helper makes the live
        parameter sane before capture so decode can use a stable parameter
        pointer instead of a clean-weight side tensor.
        """
        result: dict[str, bool | str] = {
            "trace_name": trace_name,
            "had_clean_cpu": False,
            "weight_was_sane": False,
            "repaired": False,
            "sanitized": False,
        }
        clean_weight_cpu = getattr(
            norm,
            "_minimax_clean_weight_cpu",
            getattr(norm.weight, "_minimax_clean_weight_cpu", None),
        )
        if clean_weight_cpu is not None:
            result["had_clean_cpu"] = True

        weight_cpu = norm.weight.detach().cpu()
        weight_was_sane = MiniMaxText01RMSNormTP._weight_is_sane(weight_cpu)
        result["weight_was_sane"] = weight_was_sane

        if clean_weight_cpu is None:
            clean_weight_cpu = weight_cpu.clone()
            norm._minimax_clean_weight_cpu = clean_weight_cpu
            norm.weight._minimax_clean_weight_cpu = clean_weight_cpu
        elif not weight_was_sane or (
            os.environ.get(
                "VLLM_MINIMAX_QK_NORM_PRECAPTURE_FORCE_COPY", "1"
            )
            == "1"
        ):
            with torch.no_grad():
                norm.weight.copy_(
                    clean_weight_cpu.to(
                        device=norm.weight.device,
                        dtype=norm.weight.dtype,
                    )
                )
            result["repaired"] = not weight_was_sane

        if norm.weight.is_xpu:
            norm._minimax_clean_weight_xpu = norm.weight.detach().clone()
            norm.weight._minimax_clean_weight_xpu = norm._minimax_clean_weight_xpu

        norm._minimax_pregraph_sanitized = True
        norm.weight._minimax_pregraph_sanitized = True
        result["sanitized"] = True
        return result

    @staticmethod
    def _guard_weight(
        norm: "MiniMaxText01RMSNormTP",
        trace_name: str,
        token_count: int,
    ) -> torch.Tensor:
        restore_weight = (
            os.environ.get(
                "VLLM_MINIMAX_QK_NORM_RESTORE_WEIGHT",
                "1" if _MINIMAX_QK_NORM_RESTORE_WEIGHT else "0",
            )
            == "1"
        )
        if not restore_weight:
            return norm.weight
        if (
            _MINIMAX_QK_NORM_PRECAPTURE_SANITIZE
            and _MINIMAX_QK_NORM_PRECAPTURE_USE_PARAM
            and getattr(norm, "_minimax_pregraph_sanitized", False)
        ):
            return norm.weight
        clean_weight_xpu = MiniMaxText01RMSNormTP._clean_weight_xpu(
            norm, norm.weight.dtype, norm.weight.device
        )
        if torch.compiler.is_compiling():
            if (
                os.environ.get(
                    "VLLM_MINIMAX_QK_NORM_COMPILE_USE_PARAM",
                    "1" if _MINIMAX_QK_NORM_COMPILE_USE_PARAM else "0",
                )
                == "1"
            ):
                return norm.weight
            return clean_weight_xpu if clean_weight_xpu is not None else norm.weight
        if norm.weight.is_xpu and torch.xpu.is_current_stream_capturing():
            if (
                os.environ.get(
                    "VLLM_MINIMAX_QK_NORM_COMPILE_USE_PARAM",
                    "1" if _MINIMAX_QK_NORM_COMPILE_USE_PARAM else "0",
                )
                == "1"
            ):
                return norm.weight
            return clean_weight_xpu if clean_weight_xpu is not None else norm.weight
        min_tokens = int(
            os.environ.get(
                "VLLM_MINIMAX_QK_NORM_RESTORE_WEIGHT_MIN_TOKENS",
                str(_MINIMAX_QK_NORM_RESTORE_WEIGHT_MIN_TOKENS),
            )
            or "2"
        )
        if token_count < min_tokens:
            return clean_weight_xpu if clean_weight_xpu is not None else norm.weight

        weight_cpu = norm.weight.detach().cpu()
        if MiniMaxText01RMSNormTP._weight_is_sane(weight_cpu):
            if getattr(norm, "_minimax_clean_weight_cpu", None) is None:
                norm._minimax_clean_weight_cpu = weight_cpu.clone()
                if norm.weight.is_xpu:
                    norm._minimax_clean_weight_xpu = norm.weight.detach().clone()
                    clean_weight_xpu = norm._minimax_clean_weight_xpu
            return clean_weight_xpu if clean_weight_xpu is not None else norm.weight

        clean_weight_cpu = getattr(
            norm,
            "_minimax_clean_weight_cpu",
            getattr(norm.weight, "_minimax_clean_weight_cpu", None),
        )
        if clean_weight_cpu is None:
            trace_tensor_graph(f"{trace_name}.weight_corrupt_no_clean_cpu", weight_cpu)
            return norm.weight

        trace_tensor_graph(f"{trace_name}.weight_corrupt_cpu", weight_cpu)
        with torch.no_grad():
            norm.weight.copy_(
                clean_weight_cpu.to(device=norm.weight.device, dtype=norm.weight.dtype)
            )
        if norm.weight.is_xpu and clean_weight_xpu is None:
            norm._minimax_clean_weight_xpu = clean_weight_cpu.to(
                device=norm.weight.device, dtype=norm.weight.dtype
            )
            clean_weight_xpu = norm._minimax_clean_weight_xpu
        trace_tensor_graph(f"{trace_name}.weight_restored_cpu", clean_weight_cpu)
        return clean_weight_xpu if clean_weight_xpu is not None else norm.weight

    def _forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True, dtype=torch.float32)
        if self.tp_world > 1:
            with allreduce_label("minimax_text01_rmsnorm_tp"):
                variance = tensor_model_parallel_all_reduce(variance) / self.tp_world
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        x = (x * self.weight).to(orig_dtype)
        return x

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        assert residual is None, "RMSNorm does not support residual connection."
        return self._forward(x)

    @staticmethod
    def forward_qk(
        q_norm: "MiniMaxText01RMSNormTP",
        k_norm: "MiniMaxText01RMSNormTP",
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return MiniMaxText01RMSNormTP._forward_qk_no_chunk(q_norm, k_norm, q, k)

    @staticmethod
    def _forward_qk_no_chunk(
        q_norm: "MiniMaxText01RMSNormTP",
        k_norm: "MiniMaxText01RMSNormTP",
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = q.dtype
        q = q.to(torch.float32)
        k = k.to(torch.float32)
        trace_prefix = getattr(q_norm, "trace_name", "minimax.qk_norm")
        q_var = q.pow(2).mean(dim=-1, keepdim=True)
        k_var = k.pow(2).mean(dim=-1, keepdim=True)
        trace_tensor_graph(f"{trace_prefix}.q_var_pre_allreduce", q_var)
        trace_tensor_graph(f"{trace_prefix}.k_var_pre_allreduce", k_var)
        if q_norm.tp_world > 1 and _MINIMAX_QK_VAR_SPLIT_ALLREDUCE:
            with allreduce_label("minimax_q_var"):
                q_var = tensor_model_parallel_all_reduce(q_var) / q_norm.tp_world
            with allreduce_label("minimax_k_var"):
                k_var = tensor_model_parallel_all_reduce(k_var) / q_norm.tp_world
            trace_tensor_graph(f"{trace_prefix}.q_var_post_split_allreduce", q_var)
            trace_tensor_graph(f"{trace_prefix}.k_var_post_split_allreduce", k_var)
        elif q_norm.tp_world > 1:
            qk_var = torch.cat([q_var, k_var], dim=-1)
            trace_tensor_graph(f"{trace_prefix}.qk_var_pre_allreduce", qk_var)
            with allreduce_label("minimax_qk_var"):
                qk_var = tensor_model_parallel_all_reduce(qk_var) / q_norm.tp_world
            trace_tensor_graph(f"{trace_prefix}.qk_var_post_allreduce", qk_var)
            q_var, k_var = qk_var.chunk(2, dim=-1)
        trace_tensor_graph(f"{trace_prefix}.q_var_final", q_var)
        trace_tensor_graph(f"{trace_prefix}.k_var_final", k_var)
        cpu_prefill_threshold = int(
            os.environ.get(
                "VLLM_MINIMAX_QK_NORM_CPU_PREFILL_THRESHOLD",
                str(_MINIMAX_QK_NORM_CPU_PREFILL_THRESHOLD),
            )
            or "0"
        )
        token_chunk = int(
            os.environ.get(
                "VLLM_MINIMAX_QK_NORM_TOKEN_CHUNK",
                str(_MINIMAX_QK_NORM_TOKEN_CHUNK),
            )
            or "0"
        )
        q_weight = MiniMaxText01RMSNormTP._guard_weight(
            q_norm, f"{trace_prefix}.q_norm", q.shape[0]
        )
        k_weight = MiniMaxText01RMSNormTP._guard_weight(
            k_norm, f"{trace_prefix}.k_norm", k.shape[0]
        )
        if (
            cpu_prefill_threshold > 0
            and q.is_xpu
            and q.shape[0] > cpu_prefill_threshold
        ):
            device = q.device
            q_cpu = q.cpu()
            k_cpu = k.cpu()
            q_var_cpu = q_var.cpu()
            k_var_cpu = k_var.cpu()
            q_weight_cpu = q_weight.detach().cpu().view(1, -1)
            k_weight_cpu = k_weight.detach().cpu().view(1, -1)
            trace_tensor_graph(f"{trace_prefix}.q_weight_cpu", q_weight_cpu)
            trace_tensor_graph(f"{trace_prefix}.k_weight_cpu", k_weight_cpu)
            q = q_cpu * torch.rsqrt(q_var_cpu + q_norm.variance_epsilon)
            k = k_cpu * torch.rsqrt(k_var_cpu + k_norm.variance_epsilon)
            q = (q * q_weight_cpu).to(device=device, dtype=orig_dtype)
            k = (k * k_weight_cpu).to(device=device, dtype=orig_dtype)
            trace_tensor_graph(f"{trace_prefix}.q_after_cpu_prefill_norm", q)
            trace_tensor_graph(f"{trace_prefix}.k_after_cpu_prefill_norm", k)
            return q, k
        elif (
            token_chunk > 0
            and q.is_xpu
            and q.shape[0] > token_chunk
        ):
            q_out = []
            k_out = []
            q_weight = q_weight.view(1, -1)
            k_weight = k_weight.view(1, -1)
            for q_chunk, q_var_chunk in zip(
                q.split(token_chunk, dim=0),
                q_var.split(token_chunk, dim=0),
                strict=True,
            ):
                q_chunk = q_chunk.contiguous()
                q_var_chunk = q_var_chunk.contiguous()
                q_part = q_chunk * torch.rsqrt(
                    q_var_chunk + q_norm.variance_epsilon
                )
                q_part = q_part * q_weight
                q_out.append(q_part.to(orig_dtype))
            for k_chunk, k_var_chunk in zip(
                k.split(token_chunk, dim=0),
                k_var.split(token_chunk, dim=0),
                strict=True,
            ):
                k_chunk = k_chunk.contiguous()
                k_var_chunk = k_var_chunk.contiguous()
                k_part = k_chunk * torch.rsqrt(
                    k_var_chunk + k_norm.variance_epsilon
                )
                k_part = k_part * k_weight
                k_out.append(k_part.to(orig_dtype))
            q = torch.cat(q_out, dim=0)
            k = torch.cat(k_out, dim=0)
            trace_tensor_graph(f"{trace_prefix}.q_after_token_chunk_norm", q)
            trace_tensor_graph(f"{trace_prefix}.k_after_token_chunk_norm", k)
            return q, k
        elif _MINIMAX_QK_NORM_DECOMPOSED:
            q_scale = torch.rsqrt(q_var + q_norm.variance_epsilon).contiguous()
            k_scale = torch.rsqrt(k_var + k_norm.variance_epsilon).contiguous()
            q = (q * q_scale).contiguous()
            k = (k * k_scale).contiguous()
            q = (q * q_weight.view(1, -1)).contiguous()
            k = (k * k_weight.view(1, -1)).contiguous()
        else:
            q = q * torch.rsqrt(q_var + q_norm.variance_epsilon) * q_weight
            k = k * torch.rsqrt(k_var + k_norm.variance_epsilon) * k_weight
        q = q.to(orig_dtype)
        k = k.to(orig_dtype)
        return q, k


def clear_linear_attention_cache_for_new_sequences(
    kv_cache: torch.Tensor,
    state_indices_tensor: torch.Tensor,
    attn_metadata: LinearAttentionMetadata,
) -> None:
    num_prefills = getattr(attn_metadata, "num_prefills", 0)
    if num_prefills <= 0:
        return

    num_decode_tokens = getattr(attn_metadata, "num_decode_tokens", 0)
    for prefill_idx in range(num_prefills):
        q_start = attn_metadata.query_start_loc[num_decode_tokens + prefill_idx]
        q_end = attn_metadata.query_start_loc[num_decode_tokens + prefill_idx + 1]
        query_len = q_end - q_start
        context_len = (
            attn_metadata.seq_lens[num_decode_tokens + prefill_idx] - query_len
        )
        if context_len == 0:
            block_to_clear = state_indices_tensor[num_decode_tokens + prefill_idx]
            kv_cache[block_to_clear, ...] = 0


def linear_attention_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache: torch.Tensor,
    slope_rate: torch.Tensor,
    state_indices_tensor: torch.Tensor,
    q_start: int = 0,
    q_end: int | None = None,
    slot_start: int = 0,
    slot_end: int | None = None,
    block_size: int = 32,
) -> torch.Tensor:
    q = q[q_start:q_end].unsqueeze(2).contiguous()
    k = k[q_start:q_end].unsqueeze(2).contiguous()
    v = v[q_start:q_end].unsqueeze(2).contiguous()
    slot_id = state_indices_tensor[slot_start:slot_end]
    return linear_decode_forward_triton(
        q, k, v, kv_cache, slope_rate, slot_id, block_size
    )


def linear_attention_prefill_and_mix(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache: torch.Tensor,
    state_indices_tensor: torch.Tensor,
    attn_metadata: LinearAttentionMetadata,
    slope_rate: torch.Tensor,
    block_size: int,
    decode_fn: Callable[..., torch.Tensor],
    prefix_fn: Callable[..., torch.Tensor],
    layer_idx: int | None = None,
) -> torch.Tensor:
    hidden = []
    for _prefill_idx in range(getattr(attn_metadata, "num_prefills", 0)):
        if _prefill_idx >= len(attn_metadata.query_start_loc):
            break
        if _prefill_idx >= len(state_indices_tensor):
            break
        offset = attn_metadata.num_decode_tokens
        _start = attn_metadata.query_start_loc[offset + _prefill_idx]
        _end = attn_metadata.query_start_loc[offset + _prefill_idx + 1]
        slot_id = state_indices_tensor[offset + _prefill_idx]
        qs = q[_start:_end].transpose(0, 1).contiguous()
        ks = k[_start:_end].transpose(0, 1).contiguous()
        vs = v[_start:_end].transpose(0, 1).contiguous()
        slice_layer_cache = kv_cache[slot_id, ...]
        out_slice = prefix_fn(
            qs,
            ks,
            vs,
            slice_layer_cache,
            slope_rate,
            block_size,
            layer_idx=layer_idx,
        )
        hidden.append(out_slice.contiguous())

    if attn_metadata.num_decode_tokens > 0:
        hidden_decode = decode_fn(
            q, k, v, kv_cache, state_indices_tensor, attn_metadata
        )
        hidden.insert(0, hidden_decode)

    if not hidden:
        return torch.empty((0, q.size(-1)), device=q.device, dtype=q.dtype)

    hidden = torch.concat(hidden, dim=0).contiguous()
    return hidden


class MiniMaxText01LinearKernel:
    @staticmethod
    def jit_linear_forward_prefix(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_caches: torch.Tensor,
        slope_rate: torch.Tensor,
        block_size: int,
        layer_idx: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        slope_rate = slope_rate.to(torch.float32)
        should_pad_dim = q.dim() == 3
        if should_pad_dim:
            q = q.unsqueeze(0)
            k = k.unsqueeze(0)
            v = v.unsqueeze(0)
        b, h, n, d = q.shape
        e = d
        kv_history = kv_caches.reshape(1, h, d, e).contiguous()
        output, kv_history = lightning_attention(
            q, k, v, slope_rate, block_size=block_size, kv_history=kv_history
        )
        kv_caches.copy_(kv_history[:, :, -1, :, :].reshape(h, d, e))
        assert output.shape[0] == 1, "batch size must be 1"
        return rearrange(output.squeeze(0), "h n d -> n (h d)")


class MiniMaxText01LinearAttention(nn.Module, MambaBase):
    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.LINEAR

    def get_state_dtype(self) -> tuple[torch.dtype]:
        assert self.model_config is not None
        assert self.cache_config is not None
        return MambaStateDtypeCalculator.linear_attention_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, int, int], ...]:
        return MambaStateShapeCalculator.linear_attention_state_shape(
            num_heads=self.num_heads, tp_size=self.tp_size, head_dim=self.head_dim
        )

    def __init__(
        self,
        hidden_size: int,
        hidden_inner_size: int,
        num_heads: int,
        head_dim: int,
        max_position: int,
        block_size: int,
        num_hidden_layer: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        layer_idx: int = 0,
        linear_layer_idx: int = 0,
        prefix: str = "linear_attn",
    ) -> None:
        super().__init__()

        self.layer_idx = layer_idx
        self.BLOCK = block_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.total_num_heads = num_heads
        self.hidden_inner_size = hidden_inner_size
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()

        assert self.total_num_heads % self.tp_size == 0
        self.tp_heads = self.total_num_heads // self.tp_size
        self.qkv_size = self.num_heads * self.head_dim
        self.tp_hidden = self.head_dim * self.tp_heads
        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix

        self.qkv_proj = ColumnParallelLinear(
            hidden_size,
            self.hidden_inner_size * 3,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.output_gate = ColumnParallelLinear(
            hidden_size,
            self.hidden_inner_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.output_gate",
        )
        self.out_proj = RowParallelLinear(
            self.hidden_inner_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        self.norm = MiniMaxText01RMSNormTP(
            self.hidden_inner_size,
            eps=1e-5,
        )

        slope_rate = MiniMaxText01LinearAttention._build_slope_tensor(self.num_heads)
        if num_hidden_layer <= 1:
            self.slope_rate = slope_rate * (1 + 1e-5)
        else:
            self.slope_rate = slope_rate * (
                1 - layer_idx / (num_hidden_layer - 1) + 1e-5
            )
        self.tp_slope = self.slope_rate[
            self.tp_rank * self.tp_heads : (self.tp_rank + 1) * self.tp_heads
        ].contiguous()

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @staticmethod
    def weight_direct_load(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)
        return

    @staticmethod
    def _build_slope_tensor(n_attention_heads: int):
        def get_slopes(n):
            def get_slopes_power_of_2(n):
                start = 2 ** (-(2 ** -(math.log2(n) - 3)))
                ratio = start
                return [start * ratio**i for i in range(n)]

            if math.log2(n).is_integer():
                return get_slopes_power_of_2(n)
            else:
                closest_power_of_2 = 2 ** math.floor(math.log2(n))
                return (
                    get_slopes_power_of_2(closest_power_of_2)
                    + get_slopes(2 * closest_power_of_2)[0::2][: n - closest_power_of_2]
                )

        slopes = torch.tensor(
            get_slopes(n_attention_heads), dtype=torch.float32
        ).reshape(n_attention_heads, 1, 1)
        return slopes

    def _prefill_and_mix_infer(
        self, q, k, v, kv_cache, state_indices_tensor, attn_metadata
    ):
        return linear_attention_prefill_and_mix(
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            state_indices_tensor=state_indices_tensor,
            attn_metadata=attn_metadata,
            slope_rate=self.tp_slope,
            block_size=self.BLOCK,
            decode_fn=self._decode_infer,
            prefix_fn=MiniMaxText01LinearKernel.jit_linear_forward_prefix,
            layer_idx=self.layer_idx,
        )

    def _decode_infer(self, q, k, v, kv_cache, state_indices_tensor, attn_metadata):
        hidden = linear_attention_decode(
            q,
            k,
            v,
            kv_cache,
            self.tp_slope,
            state_indices_tensor,
            q_start=0,
            q_end=attn_metadata.num_decode_tokens,
            slot_start=0,
            slot_end=attn_metadata.num_decodes,
            block_size=32,
        )
        return hidden

    def forward(
        self, hidden_states: torch.Tensor, output: torch.Tensor, positions: torch.Tensor
    ) -> None:
        torch.ops.vllm.linear_attention(
            hidden_states,
            output,
            positions,
            self.prefix,
        )

    def _forward(
        self, hidden_states: torch.Tensor, output: torch.Tensor, positions: torch.Tensor
    ) -> None:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        attn_metadata: AttentionMetadata | None = None
        if attn_metadata_raw is not None:
            assert isinstance(attn_metadata_raw, dict)
            attn_metadata = attn_metadata_raw[self.prefix]
            assert isinstance(attn_metadata, LinearAttentionMetadata)
            num_actual_tokens = (
                attn_metadata.num_prefill_tokens + attn_metadata.num_decode_tokens
            )
        else:
            num_actual_tokens = hidden_states.shape[0]

        qkv, _ = self.qkv_proj(hidden_states[:num_actual_tokens])
        qkv32 = qkv.to(torch.float32)
        qkvact = torch.nn.functional.silu(qkv32)
        qkvact = qkvact.view((qkv.shape[0], self.tp_heads, -1))
        q, k, v = torch.split(qkvact, [self.head_dim] * 3, dim=-1)
        if attn_metadata is not None:
            kv_cache = self.kv_cache[0]
            state_indices_tensor = attn_metadata.state_indices_tensor
            clear_linear_attention_cache_for_new_sequences(
                kv_cache, state_indices_tensor, attn_metadata
            )

        decode_only = getattr(attn_metadata, "num_prefills", 0) == 0
        if attn_metadata is None:
            hidden = torch.empty(
                (q.shape[0], q.shape[1] * q.shape[2]), device=q.device, dtype=q.dtype
            )
        else:
            if not decode_only:
                hidden = self._prefill_and_mix_infer(
                    q, k, v, kv_cache, state_indices_tensor, attn_metadata
                )
            else:
                hidden = self._decode_infer(
                    q, k, v, kv_cache, state_indices_tensor, attn_metadata
                )
        hidden = self.norm._forward(hidden)
        gate, _ = self.output_gate(hidden_states[:num_actual_tokens])
        hidden = F.sigmoid(gate) * hidden
        hidden = hidden.to(hidden_states.dtype)

        output[:num_actual_tokens], _ = self.out_proj(hidden)


def linear_attention(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    positions: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._forward(hidden_states=hidden_states, output=output, positions=positions)


def linear_attention_fake(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    positions: torch.Tensor,
    layer_name: str,
) -> None:
    return


direct_register_custom_op(
    op_name="linear_attention",
    op_func=linear_attention,
    mutates_args=["output"],
    fake_impl=linear_attention_fake,
)
