# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
import os

import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear import (  # noqa: E501
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
    Int8ScaledMMLinearKernel,
    Int8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (
    Fp8BlockScaledMMLinearKernel,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    process_fp8_weight_block_strategy,
)
from vllm.model_executor.layers.quantization.utils.int8_utils import (
    per_token_quant_int8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform


_INT8_GEMM_W8A8_FAKE_REGISTERED = False
_INT8_PER_TOKEN_QUANT_FAKE_REGISTERED = False


def _register_int8_gemm_w8a8_fake() -> None:
    global _INT8_GEMM_W8A8_FAKE_REGISTERED
    if _INT8_GEMM_W8A8_FAKE_REGISTERED:
        return

    def _fake_int8_gemm_w8a8(
        A: torch.Tensor,
        A_scale: torch.Tensor,
        B: torch.Tensor,
        B_scale: torch.Tensor,
        out_dtype: torch.dtype | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        del A_scale, B_scale, bias
        return torch.empty(
            (A.shape[0], B.shape[1]),
            device=A.device,
            dtype=out_dtype or torch.bfloat16,
        )

    try:
        torch.library.register_fake("_xpu_C::int8_gemm_w8a8")(
            _fake_int8_gemm_w8a8
        )
    except RuntimeError as e:
        if "already has" not in str(e) and "already registered" not in str(e):
            raise
    _INT8_GEMM_W8A8_FAKE_REGISTERED = True


def _register_int8_per_token_quant_fake() -> None:
    global _INT8_PER_TOKEN_QUANT_FAKE_REGISTERED
    if _INT8_PER_TOKEN_QUANT_FAKE_REGISTERED:
        return

    def _fake_per_token_quant_int8_xpu(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = torch.empty_like(x, dtype=torch.int8)
        scales = torch.empty(
            (*x.shape[:-1], 1),
            device=x.device,
            dtype=torch.float32,
        )
        return q, scales

    try:
        torch.library.register_fake("_xpu_C::per_token_quant_int8_xpu")(
            _fake_per_token_quant_int8_xpu
        )
    except RuntimeError as e:
        if "already has" not in str(e) and "already registered" not in str(e):
            raise
    _INT8_PER_TOKEN_QUANT_FAKE_REGISTERED = True


class XPUInt8ScaledMMLinearKernel(Int8ScaledMMLinearKernel):
    """XPU W8A8 INT8 dense GEMM for dynamic symmetric per-token activations."""

    @staticmethod
    def _has_int8_gemm_w8a8() -> bool:
        try:
            import vllm_xpu_kernels._xpu_C  # noqa: F401
        except Exception:
            return False
        try:
            torch._C._dispatch_find_schema_or_throw(
                "_xpu_C::int8_gemm_w8a8",
                "",
            )
            _register_int8_gemm_w8a8_fake()
            return True
        except RuntimeError:
            return False

    @staticmethod
    def _has_per_token_quant_int8_xpu() -> bool:
        try:
            import vllm_xpu_kernels._xpu_C  # noqa: F401
        except Exception:
            return False
        try:
            torch._C._dispatch_find_schema_or_throw(
                "_xpu_C::per_token_quant_int8_xpu",
                "",
            )
            _register_int8_per_token_quant_fake()
            return True
        except RuntimeError:
            return False

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPUInt8ScaledMM only supports XPU"
        if not cls._has_int8_gemm_w8a8():
            return False, "vllm-xpu-kernels does not expose int8_gemm_w8a8"
        return True, None

    @classmethod
    def can_implement(
        cls, c: Int8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        if c.is_static_input_scheme:
            return False, "only dynamic activation scales are supported"
        if not c.input_symmetric:
            return False, "only symmetric activation quantization is supported"
        if not c.is_channelwise:
            return False, "only per-channel weight scales are supported"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_q_name, w_s_name, i_s_name, i_zp_name, azp_adj_name = self.layer_param_names

        weight = getattr(layer, w_q_name)
        if os.getenv("VLLM_XPU_INT8_LINEAR_BF16_FALLBACK", "0") == "1":
            weight_scale = getattr(layer, w_s_name)
            scale = weight_scale.data.to(torch.bfloat16)
            while scale.ndim < weight.ndim:
                scale = scale.unsqueeze(-1)
            weight_bf16 = weight.data.to(torch.bfloat16) * scale
            replace_parameter(layer, w_q_name, weight_bf16.contiguous())
            setattr(layer, i_s_name, None)
            setattr(layer, i_zp_name, None)
            setattr(layer, azp_adj_name, None)
            layer.xpu_int8_linear_bf16_fallback = True
            layer.xpu_native_int8_activation_quant = False
            return

        replace_parameter(layer, w_q_name, weight.t().contiguous())

        weight_scale = getattr(layer, w_s_name)
        replace_parameter(layer, w_s_name, weight_scale.flatten().contiguous())

        setattr(layer, i_s_name, None)
        setattr(layer, i_zp_name, None)
        setattr(layer, azp_adj_name, None)
        layer.xpu_native_int8_activation_quant = (
            self._has_per_token_quant_int8_xpu()
            and os.getenv("VLLM_XPU_DISABLE_NATIVE_INT8_ACTIVATION_QUANT", "0")
            != "1"
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, _, _, _ = self._get_layer_params(layer)
        if getattr(layer, "xpu_int8_linear_bf16_fallback", False):
            return F.linear(x, w_q, bias)
        x_2d = x.view(-1, x.shape[-1]).contiguous()
        if getattr(layer, "xpu_native_int8_activation_quant", False):
            x_q, x_s = torch.ops._xpu_C.per_token_quant_int8_xpu(x_2d)
        else:
            x_q, x_s = per_token_quant_int8(x_2d)
        out = torch.ops._xpu_C.int8_gemm_w8a8(
            x_q,
            x_s,
            w_q,
            w_s,
            x.dtype,
            bias,
        )
        return out.view(*x.shape[:-1], w_q.shape[1])


class XPUFP8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPUFP8ScaledMM only support on XPU"
        return True, None

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        if c.weight_quant_key not in {kFp8StaticChannelSym, kFp8StaticTensorSym}:
            return (
                False,
                "XPUFP8ScaledMM only support per-channel and per-tensor quantization",
            )
        if c.weight_quant_key.dtype not in {torch.float8_e5m2, torch.float8_e4m3fn}:
            return False, "XPUFP8ScaledMM only support FP8 weight dtype"
        return True, None

    def __init__(
        self, c: FP8ScaledMMLinearLayerConfig, layer_param_names: Sequence[str]
    ) -> None:
        assert self.can_implement(c)[0]
        assert self.is_supported()[0]
        self.config = c
        self.layer_param_names = layer_param_names

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if os.getenv("VLLM_XPU_FP8_LINEAR_BF16_FALLBACK", "0") == "1":
            weight = layer.weight.data
            weight_scale = layer.weight_scale.data.to(torch.bfloat16)
            while weight_scale.ndim < weight.ndim:
                weight_scale = weight_scale.unsqueeze(-1)
            weight_bf16 = weight.to(torch.bfloat16) * weight_scale
            replace_parameter(layer, "weight", weight_bf16.contiguous())
            layer.input_scale = None
            return
        replace_parameter(layer, "weight", layer.weight.data.t())

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if os.getenv("VLLM_XPU_FP8_LINEAR_BF16_FALLBACK", "0") == "1":
            return F.linear(x, layer.weight, bias)
        weight = layer.weight
        weight_scale = layer.weight_scale
        return torch.ops._xpu_C.fp8_gemm_w8a16(x, weight, weight_scale, bias)

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        pass


class XPUBF16Fp8BlockScaledMMLinearKernel(Fp8BlockScaledMMLinearKernel):
    """BF16 fallback for block-FP8 checkpoints on XPU.

    Intel's current XPU kernel set exposes FP8 weight-only GEMM, but not the
    128x128 block-scaled W8A8 GEMM used by Qwen3.6 FP8 checkpoints. This path
    keeps the checkpoint's FP8 values and scales exact by dequantizing weights
    once after load, then using the regular BF16 matmul path.
    """

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPUBF16Fp8BlockScaledMM only supports XPU"
        return True, None

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        can_implement, failure_reason = super().can_implement(config)
        if not can_implement:
            return can_implement, failure_reason

        if config.weight_quant_key != kFp8Static128BlockSym:
            return (
                False,
                "XPUBF16Fp8BlockScaledMM only supports static 128x128 FP8 blocks",
            )
        if config.weight_quant_key.dtype not in {
            torch.float8_e5m2,
            torch.float8_e4m3fn,
        }:
            return False, "XPUBF16Fp8BlockScaledMM only supports FP8 weight dtype"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        params = self._get_layer_params(layer)
        weight_scale = (
            params.weight_scale
            if params.weight_scale_inv is None
            else params.weight_scale_inv
        )
        assert weight_scale is not None

        weight, weight_scale = process_fp8_weight_block_strategy(
            params.weight,
            weight_scale,
        )
        block_n, block_k = self.weight_group_shape
        scale = weight_scale.to(torch.bfloat16)
        expanded_scale = scale.repeat_interleave(block_n, dim=0).repeat_interleave(
            block_k, dim=1
        )
        expanded_scale = expanded_scale[: weight.shape[0], : weight.shape[1]]
        weight_bf16 = weight.to(torch.bfloat16) * expanded_scale

        replace_parameter(layer, params.WEIGHT, weight_bf16.contiguous())
        layer.input_scale = None

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError("XPUBF16Fp8BlockScaledMM uses apply_weights")


class XPURequantFp8BlockScaledMMLinearKernel(Fp8BlockScaledMMLinearKernel):
    """Experimental XPU path that maps block-FP8 checkpoints to W8A16 FP8 GEMM.

    This is faster and more memory efficient than the BF16 fallback, but it
    requantizes the checkpoint from 128x128 block-scaled FP8 into per-channel
    FP8 weights. Keep it opt-in until quality impact is measured.
    """

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPURequantFp8BlockScaledMM only supports XPU"
        if os.getenv("VLLM_XPU_BLOCK_FP8_REQUANT", "0") != "1":
            return False, "set VLLM_XPU_BLOCK_FP8_REQUANT=1 to enable"
        return True, None

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        can_implement, failure_reason = super().can_implement(config)
        if not can_implement:
            return can_implement, failure_reason

        if config.weight_quant_key != kFp8Static128BlockSym:
            return (
                False,
                "XPURequantFp8BlockScaledMM only supports static 128x128 FP8 blocks",
            )
        if config.weight_quant_key.dtype not in {
            torch.float8_e5m2,
            torch.float8_e4m3fn,
        }:
            return False, "XPURequantFp8BlockScaledMM only supports FP8 weight dtype"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        params = self._get_layer_params(layer)
        weight_scale = (
            params.weight_scale
            if params.weight_scale_inv is None
            else params.weight_scale_inv
        )
        assert weight_scale is not None

        weight, weight_scale = process_fp8_weight_block_strategy(
            params.weight,
            weight_scale,
        )
        block_n, block_k = self.weight_group_shape
        scale = weight_scale.to(torch.bfloat16)
        expanded_scale = scale.repeat_interleave(block_n, dim=0).repeat_interleave(
            block_k, dim=1
        )
        expanded_scale = expanded_scale[: weight.shape[0], : weight.shape[1]]
        weight_bf16 = weight.to(torch.bfloat16) * expanded_scale

        qweight, qscale = ops.scaled_fp8_quant(
            weight_bf16.contiguous(),
            use_per_token_if_dynamic=True,
        )
        replace_parameter(layer, params.WEIGHT, qweight.t().contiguous())
        replace_parameter(layer, params.WEIGHT_SCALE_INV, qscale.flatten().contiguous())
        layer.input_scale = None

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return torch.ops._xpu_C.fp8_gemm_w8a16(
            x,
            layer.weight,
            layer.weight_scale_inv,
            bias,
        )

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError("XPURequantFp8BlockScaledMM uses apply_weights")
