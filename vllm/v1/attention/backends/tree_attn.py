# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with TreeAttention."""

import ast
import os
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionBackend,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import (
    split_decodes_and_prefills,
)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import AttentionSpec

logger = init_logger(__name__)


class TreeAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
    ]
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_name() -> str:
        return "TREE_ATTN"

    @staticmethod
    def get_impl_cls() -> type["TreeAttentionImpl"]:
        return TreeAttentionImpl

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_builder_cls() -> type["TreeAttentionMetadataBuilder"]:
        return TreeAttentionMetadataBuilder

    @staticmethod
    def use_cascade_attention(*args, **kwargs) -> bool:
        return False


@dataclass
class TreeAttentionMetadata:
    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    num_prefills: int = 0
    num_decodes: int = 0

    tree_attn_bias: torch.Tensor | None = None
    xpu_sdpa_keep_mask: torch.Tensor | None = None

    # Cached Prefill/decode metadata.
    _cached_prefill_metadata: "TreeAttentionMetadata | None" = None
    _cached_decode_metadata: "TreeAttentionMetadata | None" = None

    @property
    def prefill_metadata(self) -> "TreeAttentionMetadata | None":
        if self.num_prefills == 0:
            return None

        if self._cached_prefill_metadata is not None:
            # Recover cached prefill-phase attention
            # metadata structure
            return self._cached_prefill_metadata

        q_start_loc = self.query_start_loc[self.num_decodes :]
        q_seqlens = torch.diff(q_start_loc)
        kv_seqlens = self.seq_lens[self.num_decodes :]
        # Construct & cache prefill-phase attention metadata structure
        self._cached_prefill_metadata = TreeAttentionMetadata(
            num_actual_tokens=self.num_prefill_tokens,
            max_query_len=int(q_seqlens.max().item()),
            query_start_loc=q_start_loc - q_start_loc[0],
            max_seq_len=int(kv_seqlens.max().item()),
            seq_lens=kv_seqlens,
            block_table=self.block_table[self.num_decodes :],
            slot_mapping=self.slot_mapping[self.num_decode_tokens :],
        )
        return self._cached_prefill_metadata

    @property
    def decode_metadata(self) -> "TreeAttentionMetadata | None":
        if self.num_decode_tokens == 0:
            return None

        if self._cached_decode_metadata is not None:
            # Recover cached decode-phase attention
            # metadata structure
            return self._cached_decode_metadata

        q_start_loc = self.query_start_loc[: self.num_decodes + 1]
        q_seqlens = torch.diff(q_start_loc)
        kv_seqlens = self.seq_lens[: self.num_decodes]
        if (
            q_start_loc.device.type == "xpu"
            and os.environ.get("VLLM_XPU_DDTREE_FULL_GRAPH", "0") == "1"
        ):
            # FULL XPU graph capture cannot wait on a device event, which
            # Tensor.item() does here. The builder already computed these
            # Python integers for the enclosing all-decode metadata.
            max_query_len = self.max_query_len
            max_seq_len = self.max_seq_len
        else:
            max_query_len = int(q_seqlens.max().item())
            max_seq_len = int(kv_seqlens.max().item())
        # Construct & cache decode-phase attention metadata structure
        self._cached_decode_metadata = TreeAttentionMetadata(
            num_actual_tokens=self.num_decode_tokens,
            max_query_len=max_query_len,
            query_start_loc=q_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=kv_seqlens,
            block_table=self.block_table[: self.num_decodes],
            slot_mapping=self.slot_mapping[: self.num_decode_tokens],
            tree_attn_bias=self.tree_attn_bias,
            xpu_sdpa_keep_mask=self.xpu_sdpa_keep_mask,
        )
        return self._cached_decode_metadata


class TreeAttentionMetadataBuilder(AttentionMetadataBuilder[TreeAttentionMetadata]):
    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        del kv_cache_spec
        if (
            vllm_config.device_config.device_type == "xpu"
            and os.environ.get("VLLM_XPU_DDTREE_FULL_GRAPH", "0") == "1"
            and (
                os.environ.get("VLLM_XPU_DDTREE_NATIVE_TREE_ATTN", "0") == "1"
                or os.environ.get("VLLM_XPU_TREE_ATTN_BOOL_SDPA", "0") == "1"
            )
        ):
            return AttentionCGSupport.UNIFORM_BATCH
        return AttentionCGSupport.NEVER

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        self.block_size = kv_cache_spec.block_size

        spec_config = vllm_config.speculative_config
        spec_token_tree: str | None = None
        if spec := spec_config:
            spec_token_tree = spec.speculative_token_tree
        tree_choices: list[tuple[int, ...]] = (
            ast.literal_eval(spec_token_tree) if spec_token_tree is not None else [(0,)]
        )
        # Construct the tree attention bias.
        depth_counts = _get_depth_counts(tree_choices)
        self.tree_attn_bias = _prepare_tree_attn_bias(
            tree_choices,
            depth_counts,
            dtype=torch.float32,
            device=device,
        )
        self._static_tree_attn_bias = self.tree_attn_bias.clone()
        self._xpu_full_graph_seq_capacity = 0
        self._xpu_full_graph_keep_mask: torch.Tensor | None = None
        if (
            device.type == "xpu"
            and os.environ.get("VLLM_XPU_DDTREE_FULL_GRAPH", "0") == "1"
            and os.environ.get("VLLM_XPU_DDTREE_NATIVE_TREE_ATTN", "0") != "1"
            and os.environ.get("VLLM_XPU_TREE_ATTN_BOOL_SDPA", "0") == "1"
        ):
            capacity = int(
                os.environ.get(
                    "VLLM_XPU_DDTREE_GRAPH_SEQ_CAPACITY", str(self.block_size)
                )
            )
            if capacity < self.tree_attn_bias.shape[0]:
                raise ValueError(
                    "VLLM_XPU_DDTREE_GRAPH_SEQ_CAPACITY must cover the full "
                    f"tree: capacity={capacity}, rows={self.tree_attn_bias.shape[0]}"
                )
            if capacity > self.block_size:
                raise ValueError(
                    "The first graph-static DDTree attention path supports one "
                    f"KV page: capacity={capacity}, block_size={self.block_size}"
                )
            self._xpu_full_graph_seq_capacity = capacity
            self._xpu_full_graph_keep_mask = torch.zeros(
                (1, 1, self.tree_attn_bias.shape[0], capacity),
                dtype=torch.bool,
                device=device,
            )

        self.reorder_batch_threshold = self.tree_attn_bias.shape[0]

    def set_dynamic_parents(self, parents: list[int] | None) -> None:
        """Install a root-plus-node tree mask while preserving its GPU address."""

        if parents is None:
            dynamic_bias = self._static_tree_attn_bias
        else:
            dynamic_bias = _prepare_tree_attn_bias_from_parents(
                parents,
                dtype=self.tree_attn_bias.dtype,
                device=self.tree_attn_bias.device,
            )
        if dynamic_bias.shape == self.tree_attn_bias.shape:
            self.tree_attn_bias.copy_(dynamic_bias)
        else:
            self.tree_attn_bias = dynamic_bias
        self.reorder_batch_threshold = self.tree_attn_bias.shape[0]

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> TreeAttentionMetadata:
        decode_threshold = self.tree_attn_bias.shape[0]
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata, decode_threshold=decode_threshold
            )
        )

        num_actual_tokens = common_attn_metadata.num_actual_tokens
        q_start_loc = common_attn_metadata.query_start_loc
        max_query_len = common_attn_metadata.max_query_len
        kv_seqlens = common_attn_metadata.seq_lens
        max_seq_len = common_attn_metadata.max_seq_len
        block_table = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping

        xpu_sdpa_keep_mask = None
        context_len = max_seq_len - max_query_len
        if (
            self.tree_attn_bias.device.type == "xpu"
            and os.environ.get("VLLM_XPU_TREE_ATTN_BOOL_SDPA", "0") == "1"
            and os.environ.get("VLLM_XPU_DDTREE_NATIVE_TREE_ATTN", "0") != "1"
            and num_decodes == 1
            and num_prefills == 0
            and context_len >= 0
            and self.tree_attn_bias.numel() > 0
        ):
            tree_keep = torch.isfinite(
                self.tree_attn_bias[:max_query_len, :max_query_len]
            )
            if self._xpu_full_graph_keep_mask is not None:
                capacity = self._xpu_full_graph_seq_capacity
                if max_seq_len > capacity:
                    raise ValueError(
                        "DDTree request exceeds the graph-static attention "
                        f"capacity: seq_len={max_seq_len}, capacity={capacity}"
                    )
                # Preserve one pointer and shape across capture/replay. The
                # metadata builder runs before graph dispatch, so these writes
                # refresh the live context/tree mask on the same XPU stream.
                keep_mask = self._xpu_full_graph_keep_mask
                keep_mask.fill_(False)
                if context_len:
                    keep_mask[..., :max_query_len, :context_len].fill_(True)
                keep_mask[
                    ..., :max_query_len, context_len : context_len + max_query_len
                ].copy_(tree_keep)
                xpu_sdpa_keep_mask = keep_mask[..., :max_query_len, :]
                max_seq_len = capacity
            else:
                context_keep = torch.ones(
                    (max_query_len, context_len),
                    dtype=torch.bool,
                    device=self.tree_attn_bias.device,
                )
                xpu_sdpa_keep_mask = torch.cat((context_keep, tree_keep), dim=1).view(
                    1, 1, max_query_len, max_seq_len
                )

        return TreeAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_decodes=num_decodes,
            max_query_len=max_query_len,
            query_start_loc=q_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=kv_seqlens,
            block_table=block_table,
            slot_mapping=slot_mapping,
            tree_attn_bias=self.tree_attn_bias,
            xpu_sdpa_keep_mask=xpu_sdpa_keep_mask,
        )

    def build_for_drafting(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        draft_index: int,
    ) -> TreeAttentionMetadata:
        # Cache the original tree attention bias.
        orig_tree_attn_bias = self.tree_attn_bias

        if draft_index == 0:
            # Use prefill for drafting at the root level.
            self.tree_attn_bias = torch.empty(0)
        else:
            # Slice the tree attention bias for drafting. Exclude
            # the root level.
            start, end = 1, 1 + common_attn_metadata.max_query_len
            self.tree_attn_bias = self.tree_attn_bias[start:end, start:end].contiguous()

        # Build attention bias.
        attn_metadata = self.build(0, common_attn_metadata, fast_build=True)

        # Reset the tree attention bias to the original value.
        self.tree_attn_bias = orig_tree_attn_bias
        return attn_metadata


def _get_depth_counts(sorted_tree_choices: list[tuple[int, ...]]) -> list[int]:
    # Count the number of choices at each depth of the tree.
    depth_counts = []
    prev_depth = 0
    for path in sorted_tree_choices:
        depth = len(path)
        if depth != prev_depth:
            depth_counts.append(0)
        depth_counts[depth - 1] += 1
        prev_depth = depth
    return depth_counts


def _prepare_tree_attn_bias(
    sorted_tree_choices: list[tuple[int, ...]],
    depth_counts: list[int],
    dtype: torch.dtype | None,
    device: torch.device | None,
) -> torch.Tensor:
    # +1 comes from the additional root node.
    tree_len = len(sorted_tree_choices) + 1
    tree_attn_mask = torch.full(
        (tree_len, tree_len), -torch.inf, device=device, dtype=dtype
    )

    # Set diagonal to all zeros. Each token should
    # attend to itself.
    mask_val = 0
    for i in range(tree_len):
        tree_attn_mask[i, i] = mask_val

    # Set root to all zeros. All tokens attend to it.
    tree_attn_mask[:, 0] = mask_val

    # Set all ancestors to zeros.
    start = 0
    for i in range(len(depth_counts)):
        for j in range(depth_counts[i]):
            cur_tree_choice = sorted_tree_choices[start + j]
            # Retrieve ancestor position.
            if len(cur_tree_choice) == 1:
                continue
            ancestor_idx = []
            for c in range(len(cur_tree_choice) - 1):
                ancestor_idx.append(
                    sorted_tree_choices.index(cur_tree_choice[: c + 1]) + 1
                )
            tree_attn_mask[j + start + 1, ancestor_idx] = mask_val
        start += depth_counts[i]
    return tree_attn_mask


def _prepare_tree_attn_bias_from_parents(
    parents: list[int],
    dtype: torch.dtype | None,
    device: torch.device | None,
) -> torch.Tensor:
    """Build an ancestor mask from a topologically ordered parent table."""

    if not parents or parents[0] != -1:
        raise ValueError("A dynamic tree must start with parent -1 at row 0")
    tree_len = len(parents)
    mask = torch.full((tree_len, tree_len), -torch.inf, dtype=dtype)
    for row in range(tree_len):
        cursor = row
        visited = 0
        while cursor >= 0:
            if cursor > row:
                raise ValueError(
                    "Dynamic tree parents must be topologically ordered: "
                    f"row={row}, parent={cursor}"
                )
            mask[row, cursor] = 0
            cursor = parents[cursor]
            visited += 1
            if visited > tree_len:
                raise ValueError("Dynamic tree parent table contains a cycle")
    return mask.to(device=device)


class TreeAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if logits_soft_cap is None:
            # Setting logits_soft_cap to 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        else:
            self.sliding_window = (sliding_window - 1, 0)

        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "Encoder self-attention and "
                "encoder/decoder cross-attention "
                "are not implemented for "
                "TreeAttentionImpl."
            )

    def _use_xpu_bool_sdpa(self, metadata: TreeAttentionMetadata) -> bool:
        """Use XPU's fast masked SDPA for the single-request DDTree lane.

        XPU flash SDPA currently misapplies additive float masks but honors
        boolean keep masks exactly. Keep the path tightly gated until broader
        batch, ALiBi, sliding-window, and quantized-cache cases are covered.
        """

        return (
            os.environ.get("VLLM_XPU_TREE_ATTN_BOOL_SDPA", "0").strip().lower()
            in ("1", "true", "yes", "on")
            and metadata.query_start_loc.shape[0] == 2
            and metadata.num_prefills == 0
            and metadata.tree_attn_bias is not None
            and metadata.xpu_sdpa_keep_mask is not None
            and self.alibi_slopes is None
            and self.sliding_window == (-1, -1)
            and self.logits_soft_cap == 0
            and self.kv_cache_dtype in ("auto", "bfloat16", "float16")
        )

    def _use_xpu_native_paged_attention(self, metadata: TreeAttentionMetadata) -> bool:
        """Use the graph-safe native paged DDTree attention operator."""

        return (
            os.environ.get("VLLM_XPU_DDTREE_NATIVE_TREE_ATTN", "0") == "1"
            and metadata.query_start_loc.shape[0] == 2
            and metadata.num_prefills == 0
            and metadata.tree_attn_bias is not None
            and self.head_size == 256
            and self.alibi_slopes is None
            and self.sliding_window == (-1, -1)
            and self.logits_soft_cap == 0
            and self.kv_cache_dtype in ("auto", "bfloat16", "float16")
        )

    def _forward_xpu_native_paged_attention(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        metadata: TreeAttentionMetadata,
        output: torch.Tensor,
    ) -> None:
        tree_bias = metadata.tree_attn_bias
        assert tree_bias is not None
        diag_sync = (
            os.environ.get("VLLM_XPU_DDTREE_NATIVE_TREE_ATTN_DIAG_SYNC", "0") == "1"
            and not torch.xpu.is_current_stream_capturing()
        )
        if diag_sync:
            torch.xpu.synchronize()
            logger.warning(
                "DDTree native attention diagnostic: query=%s/%s/%s "
                "key=%s/%s/%s value=%s/%s/%s output=%s/%s/%s "
                "block_table=%s seq_lens=%s finite_tree=%s scale=%s",
                tuple(query.shape),
                tuple(query.stride()),
                query.dtype,
                tuple(key_cache.shape),
                tuple(key_cache.stride()),
                key_cache.dtype,
                tuple(value_cache.shape),
                tuple(value_cache.stride()),
                value_cache.dtype,
                tuple(output.shape),
                tuple(output.stride()),
                output.dtype,
                metadata.block_table.detach().cpu().tolist(),
                metadata.seq_lens.detach().cpu().tolist(),
                int(torch.isfinite(tree_bias).sum().item()),
                self.scale,
            )
        torch.ops._xpu_C.paged_tree_attention_xpu(
            output,
            query,
            key_cache,
            value_cache,
            metadata.block_table,
            metadata.seq_lens,
            tree_bias,
            self.scale,
        )
        if diag_sync:
            torch.xpu.synchronize()

    def _forward_xpu_bool_sdpa(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        metadata: TreeAttentionMetadata,
        output: torch.Tensor,
    ) -> None:
        query_len = metadata.max_query_len
        seq_len = metadata.max_seq_len
        context_len = seq_len - query_len
        if query_len <= 0 or context_len < 0:
            raise ValueError(
                f"Invalid XPU tree attention lengths: {query_len=}, {seq_len=}"
            )

        block_size = key_cache.shape[1]
        num_blocks = (seq_len + block_size - 1) // block_size
        block_ids = metadata.block_table[0, :num_blocks]
        keys = key_cache.index_select(0, block_ids).reshape(
            -1, self.num_kv_heads, self.head_size
        )[:seq_len]
        values = value_cache.index_select(0, block_ids).reshape(
            -1, self.num_kv_heads, self.head_size
        )[:seq_len]

        keep_mask = metadata.xpu_sdpa_keep_mask
        assert keep_mask is not None
        q = query[:query_len].permute(1, 0, 2).unsqueeze(0)
        k = keys.permute(1, 0, 2).unsqueeze(0)
        v = values.permute(1, 0, 2).unsqueeze(0)
        if os.environ.get("VLLM_XPU_DDTREE_FULL_GRAPH", "0") == "1":
            # XPU flash SDPA is exact for boolean masks but its TLA kernel
            # depends on an event created outside the command graph. The math
            # backend is graph-capturable and remains exact; keep this premium
            # confined to the experimental full-target graph lane.
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                result = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=keep_mask,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scale,
                    enable_gqa=self.num_heads != self.num_kv_heads,
                )
        else:
            result = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=keep_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale,
                enable_gqa=self.num_heads != self.num_kv_heads,
            )
        output[:query_len].view(query_len, self.num_heads, self.head_size).copy_(
            result.squeeze(0).permute(1, 0, 2)
        )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        key_cache, value_cache = kv_cache.unbind(0)

        # Reshape the input keys and values and store them in the cache.
        # NOTE(woosuk): Here, key and value are padded while slot_mapping is
        # not padded. However, we don't need to do key[:num_actual_tokens]
        # and value[:num_actual_tokens] because the reshape_and_cache_flash
        # op uses the slot_mapping's shape to determine the number of
        # actual tokens.
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TreeAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with TreeAttention.

        Args:
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [2, num_blocks, block_size, num_kv_heads, head_size]
            attn_metadata: Metadata for attention.
        Returns:
            shape = [num_tokens, num_heads * head_size]
        """
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for TreeAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        key_cache, value_cache = kv_cache.unbind(0)

        num_actual_tokens = attn_metadata.num_actual_tokens
        num_decode_tokens = attn_metadata.num_decode_tokens
        descale_shape = (attn_metadata.query_start_loc.shape[0] - 1, key.shape[1])
        if prefill_meta := attn_metadata.prefill_metadata:
            unified_attention(
                q=query[num_decode_tokens:num_actual_tokens],
                k=key_cache,
                v=value_cache,
                out=output[num_decode_tokens:num_actual_tokens],
                cu_seqlens_q=prefill_meta.query_start_loc,
                max_seqlen_q=prefill_meta.max_query_len,
                seqused_k=prefill_meta.seq_lens,
                max_seqlen_k=prefill_meta.max_seq_len,
                softmax_scale=self.scale,
                causal=True,
                alibi_slopes=self.alibi_slopes,
                window_size=self.sliding_window,
                block_table=prefill_meta.block_table,
                softcap=self.logits_soft_cap,
                q_descale=None,  # Not supported
                k_descale=layer._k_scale.expand(descale_shape),
                v_descale=layer._v_scale.expand(descale_shape),
            )

        if decode_meta := attn_metadata.decode_metadata:
            if query.device.type == "xpu" and self._use_xpu_native_paged_attention(
                decode_meta
            ):
                self._forward_xpu_native_paged_attention(
                    query[:num_decode_tokens],
                    key_cache,
                    value_cache,
                    decode_meta,
                    output[:num_decode_tokens],
                )
            elif query.device.type == "xpu" and self._use_xpu_bool_sdpa(decode_meta):
                self._forward_xpu_bool_sdpa(
                    query[:num_decode_tokens],
                    key_cache,
                    value_cache,
                    decode_meta,
                    output[:num_decode_tokens],
                )
            else:
                unified_attention(
                    q=query[:num_decode_tokens],
                    k=key_cache,
                    v=value_cache,
                    out=output[:num_decode_tokens],
                    cu_seqlens_q=decode_meta.query_start_loc,
                    max_seqlen_q=decode_meta.max_query_len,
                    seqused_k=decode_meta.seq_lens,
                    max_seqlen_k=decode_meta.max_seq_len,
                    softmax_scale=self.scale,
                    causal=True,
                    alibi_slopes=self.alibi_slopes,
                    qq_bias=decode_meta.tree_attn_bias,
                    window_size=self.sliding_window,
                    block_table=decode_meta.block_table,
                    softcap=self.logits_soft_cap,
                    q_descale=None,  # Not supported
                    k_descale=layer._k_scale.expand(descale_shape),
                    v_descale=layer._v_scale.expand(descale_shape),
                )
        return output
