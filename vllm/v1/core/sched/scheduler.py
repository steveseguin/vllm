# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import json
import os
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsManager,
)
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)


class Scheduler(SchedulerInterface):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
        self.spec_decode_trace_file = os.environ.get("VLLM_SPEC_DECODE_TRACE_FILE")
        self.spec_decode_trace_max_lines = int(
            os.environ.get("VLLM_SPEC_DECODE_TRACE_MAX_LINES", "0") or "0"
        )
        self.spec_decode_trace_lines = 0
        self.cow_verifier_trace_file = os.environ.get(
            "VLLM_XPU_COW_VERIFIER_TRACE_FILE"
        )
        self.cow_verifier_trace_max_lines = int(
            os.environ.get("VLLM_XPU_COW_VERIFIER_TRACE_MAX_LINES", "0") or "0"
        )
        self.cow_verifier_trace_lines = 0
        self.observability_config = vllm_config.observability_config
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )
        self.prev_step_scheduled_req_ids: set[str] = set()

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            if self.scheduler_config.max_num_scheduled_tokens
            else self.scheduler_config.max_num_batched_tokens
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )

        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        if self.vllm_config.kv_transfer_config is not None:
            assert not self.is_encoder_decoder, (
                "Encoder-decoder models are not currently supported with KV connectors"
            )
            self.connector = KVConnectorFactory.create_connector(
                config=self.vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=self.kv_cache_config,
            )
            if self.log_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = (
                self.vllm_config.kv_transfer_config.kv_load_failure_policy
            )
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"

        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        # requests skipped in waiting flow due async deps or constraints.
        self.skipped_waiting = create_request_queue(self.policy)
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Encoder-related.
        # Calculate encoder cache size if applicable
        supports_mm_inputs = mm_registry.supports_multimodal_inputs(
            vllm_config.model_config
        )
        mm_budget = (
            MultiModalBudget(vllm_config, mm_registry) if supports_mm_inputs else None
        )

        # NOTE: Text-only encoder-decoder models are implemented as
        # multi-modal models for convenience
        # Example: https://github.com/vllm-project/bart-plugin
        if self.is_encoder_decoder:
            assert mm_budget and len(mm_budget.mm_max_toks_per_item) <= 1, (
                "Encoder-decoder models are expected to implement the "
                "multimodal interface with at most one modality."
            )

        self.max_num_encoder_input_tokens = (
            mm_budget.encoder_compute_budget if mm_budget else 0
        )
        encoder_cache_size = mm_budget.encoder_cache_size if mm_budget else 0
        self.encoder_cache_manager = (
            EncoderDecoderCacheManager(cache_size=encoder_cache_size)
            if self.is_encoder_decoder
            else EncoderCacheManager(cache_size=encoder_cache_size)
        )

        speculative_config = vllm_config.speculative_config
        self.use_eagle = False
        self.num_spec_tokens = self.num_lookahead_tokens = 0
        self.xpu_disable_spec_decode_when_waiting = os.environ.get(
            "VLLM_XPU_DISABLE_SPEC_DECODE_WHEN_WAITING", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_hold_spec_decode_when_waiting = os.environ.get(
            "VLLM_XPU_HOLD_SPEC_DECODE_WHEN_WAITING", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_disable_full_accept_bonus = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DISABLE_FULL_ACCEPT_BONUS", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_keep_computed_on_suppressed_bonus = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_KEEP_COMPUTED_ON_SUPPRESSED_BONUS", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_recompute_suppressed_bonus = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RECOMPUTE_SUPPRESSED_BONUS", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_preempt_suppressed_bonus = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_PREEMPT_SUPPRESSED_BONUS", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_force_single_after_suppressed_bonus_ids = set()
        for token_id in (
            os.environ.get(
                "VLLM_XPU_SPEC_DECODE_FORCE_SINGLE_AFTER_SUPPRESSED_BONUS_IDS",
                "",
            )
            .replace(";", ",")
            .split(",")
        ):
            token_id = token_id.strip()
            if not token_id:
                continue
            try:
                self.xpu_spec_decode_force_single_after_suppressed_bonus_ids.add(
                    int(token_id)
                )
            except ValueError:
                logger.warning(
                    "Ignoring invalid token id in "
                    "VLLM_XPU_SPEC_DECODE_FORCE_SINGLE_AFTER_SUPPRESSED_BONUS_IDS: %r",
                    token_id,
                )
        try:
            self.xpu_spec_decode_force_single_after_suppressed_bonus_steps = max(
                1,
                int(
                    os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_FORCE_SINGLE_AFTER_SUPPRESSED_BONUS_STEPS",
                        "1",
                    )
                    or 1
                ),
            )
        except ValueError:
            self.xpu_spec_decode_force_single_after_suppressed_bonus_steps = 1
        self.xpu_spec_decode_replay_row_after_token_ids = set()
        for token_id in (
            os.environ.get("VLLM_XPU_SPEC_DECODE_REPLAY_ROW_AFTER_TOKEN_IDS", "")
            .replace(";", ",")
            .split(",")
        ):
            token_id = token_id.strip()
            if not token_id:
                continue
            try:
                self.xpu_spec_decode_replay_row_after_token_ids.add(int(token_id))
            except ValueError:
                logger.warning(
                    "Ignoring invalid token id in "
                    "VLLM_XPU_SPEC_DECODE_REPLAY_ROW_AFTER_TOKEN_IDS: %r",
                    token_id,
                )
        try:
            self.xpu_spec_decode_replay_row_after_token_extra_steps = max(
                0,
                int(
                    os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_REPLAY_ROW_AFTER_TOKEN_EXTRA_STEPS",
                        "0",
                    )
                    or 0
                ),
            )
        except ValueError:
            self.xpu_spec_decode_replay_row_after_token_extra_steps = 0
        self.xpu_spec_decode_replay_row_stateful_recovery = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_REPLAY_ROW_STATEFUL_RECOVERY", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_recompute_verifier_row = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RECOMPUTE_VERIFIER_ROW", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_recover_suppressed_replacement = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RECOVER_SUPPRESSED_REPLACEMENT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_no_preempt_suppressed_replacement = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_NO_PREEMPT_SUPPRESSED_REPLACEMENT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_replay_suppressed_replacement_accepted = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_REPLAY_SUPPRESSED_REPLACEMENT_ACCEPTED",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_replay_suppressed_replacement_preempt = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_REPLAY_SUPPRESSED_REPLACEMENT_PREEMPT",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        try:
            self.xpu_spec_decode_replay_suppressed_replacement_extra_steps = max(
                0,
                int(
                    os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_REPLAY_SUPPRESSED_REPLACEMENT_EXTRA_STEPS",
                        "0",
                    )
                    or 0
                ),
            )
        except ValueError:
            self.xpu_spec_decode_replay_suppressed_replacement_extra_steps = 0
        self.xpu_spec_decode_resume_after_recovery_preempt = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RESUME_AFTER_RECOVERY_PREEMPT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        try:
            self.xpu_spec_decode_recovery_force_single_steps = max(
                0,
                int(
                    os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_RECOVERY_FORCE_SINGLE_STEPS",
                        "0",
                    )
                    or 0
                ),
            )
        except ValueError:
            self.xpu_spec_decode_recovery_force_single_steps = 0
        self.xpu_spec_decode_ignore_drafts = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_IGNORE_DRAFTS", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_placebo = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_PLACEBO", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_draft_only = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_disable_partial_draft_groups = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DISABLE_PARTIAL_DRAFT_GROUPS", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_all_or_nothing = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_ALL_OR_NOTHING", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_no_preempt_draft_reject = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_NO_PREEMPT_DRAFT_REJECT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_force_single_after_draft_reject = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_FORCE_SINGLE_AFTER_DRAFT_REJECT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_gdn_native_spec_target_tail_recovery = os.environ.get(
            "VLLM_XPU_GDN_NATIVE_SPEC_TARGET_TAIL_RECOVERY", ""
        ).strip().lower() in ("1", "true", "yes", "on") and os.environ.get(
            "VLLM_XPU_GDN_NATIVE_SPEC_PREFIX_BASE_STATE", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        try:
            self.xpu_spec_decode_draft_reject_force_single_steps = max(
                1,
                int(
                    os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_DRAFT_REJECT_FORCE_SINGLE_STEPS",
                        "1",
                    )
                    or 1
                ),
            )
        except ValueError:
            self.xpu_spec_decode_draft_reject_force_single_steps = 1
        self.xpu_spec_decode_draft_only_commit_full_accept_state = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY_COMMIT_FULL_ACCEPT_STATE", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_draft_only_full_accept_placeholder = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_DRAFT_ONLY_FULL_ACCEPT_PLACEHOLDER", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_restore_draft_partial_reject_gdn_state = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RESTORE_DRAFT_PARTIAL_REJECT_GDN_STATE",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        self.xpu_spec_decode_restore_draft_full_accept_gdn_state = os.environ.get(
            "VLLM_XPU_SPEC_DECODE_RESTORE_DRAFT_FULL_ACCEPT_GDN_STATE",
            "",
        ).strip().lower() in ("1", "true", "yes", "on")
        try:
            self.xpu_spec_decode_draft_full_accept_force_single_extra_steps = max(
                0,
                int(
                    os.environ.get(
                        "VLLM_XPU_SPEC_DECODE_DRAFT_FULL_ACCEPT_FORCE_SINGLE_EXTRA_STEPS",
                        "0",
                    )
                    or 0
                ),
            )
        except ValueError:
            self.xpu_spec_decode_draft_full_accept_force_single_extra_steps = 0
        if speculative_config:
            self.num_spec_tokens = speculative_config.num_speculative_tokens
            if speculative_config.use_eagle():
                self.use_eagle = True
                self.num_lookahead_tokens = self.num_spec_tokens
            if speculative_config.uses_draft_model():
                self.num_lookahead_tokens = self.num_spec_tokens
            if speculative_config.use_dflash():
                # DFlash has one query for the last sampled token in addition
                # to the query for each draft token.
                self.num_lookahead_tokens = self.num_spec_tokens + 1

        # Create the KV cache manager.
        if hash_block_size is None:
            hash_block_size = block_size
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.scheduler_config.max_num_batched_tokens,
            enable_caching=self.cache_config.enable_prefix_caching,
            use_eagle=self.use_eagle,
            log_stats=self.log_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.kv_metrics_collector,
        )
        # Bind GPU block pool to the KV connector. This must happen after
        # kv_cache_manager is constructed so block_pool is available.
        if self.connector is not None:
            self.connector.bind_gpu_block_pool(self.kv_cache_manager.block_pool)

        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.use_v2_model_runner = vllm_config.use_v2_model_runner
        self.scheduler_reserve_full_isl = (
            self.scheduler_config.scheduler_reserve_full_isl
        )

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )
        self.perf_metrics: ModelMetrics | None = None
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        self.enable_return_routed_experts = (
            vllm_config.model_config.enable_return_routed_experts
        )

        if self.enable_return_routed_experts:
            assert self.dcp_world_size == 1 and self.pcp_world_size == 1, (
                "enable_return_routed_experts does not support context parallelism "
                "(dcp_world_size > 1 or pcp_world_size > 1)"
            )

            self.routed_experts_mgr = RoutedExpertsManager(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
            )
            # Block-ID snapshot taken at schedule time (before forward),
            # so update_from_output can read slot data even if a later
            # schedule() frees the blocks (async scheduling race).
            self._re_block_ids: dict[str, list[int]] = {}

        self._pause_state: PauseState = PauseState.UNPAUSED

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        assert num_external_computed_tokens == 0, (
            "External KV connector is not verified yet"
        )
        num_computed_tokens = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        # Perform block-aligned splitting at prefill phase, including:
        # * non-resumed requests: num_computed_tokens < num_prompt_tokens + 0
        # * resumed requests: num_computed_tokens < (
        #                       num_prompt_tokens + num_output_tokens
        #                     )
        # NOTE: Use `request.num_tokens - 1` to bypass normal decoding.
        if num_computed_tokens < max(request.num_prompt_tokens, request.num_tokens - 1):
            # To enable block-aligned caching of the Mamba state, `num_new_tokens`
            # must be a multiple of `block_size`.
            # As an exception, if `num_new_tokens` is less than `block_size`, the
            # state is simply not cached, requiring no special handling.
            # Additionally, when Eagle mode is enabled, FullAttn prunes the last
            # matching block. To prevent this from causing a Mamba cache miss, the
            # last chunk must be not smaller than `block_size`.
            block_size = self.cache_config.block_size
            last_cache_position = request.num_tokens - request.num_tokens % block_size
            # eagle prune
            if self.use_eagle:
                last_cache_position = max(last_cache_position - block_size, 0)
            num_computed_tokens_after_sched = num_computed_tokens + num_new_tokens
            if num_computed_tokens_after_sched < last_cache_position:
                # align to block_size
                num_new_tokens = num_new_tokens // block_size * block_size
            elif (
                num_computed_tokens
                < last_cache_position
                < num_computed_tokens_after_sched
            ):
                # force to cache the last chunk
                num_new_tokens = last_cache_position - num_computed_tokens
            else:
                # prefill the last few tokens
                pass
        return num_new_tokens

    def schedule(self) -> SchedulerOutput:
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        scheduled_spec_decode_parents: dict[str, list[int]] = {}
        scheduled_spec_decode_depths: dict[str, list[int]] = {}

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            force_single_steps_remaining = int(
                getattr(request, "xpu_force_single_steps_remaining", 0) or 0
            )
            if force_single_steps_remaining > 0 and request.spec_token_ids:
                # Diagnostic recovery path for XPU speculative decode: after
                # rolling back a packed verifier row, replay the row as normal
                # one-token decode steps instead of immediately recreating the
                # same packed verifier execution shape.
                request.spec_token_ids = []
            if self.xpu_spec_decode_placebo and request.spec_token_ids:
                # Diagnostic mode: initialize speculative plumbing/proposer
                # but make the scheduler behave as if no drafts were produced.
                request.spec_token_ids = []
            if (
                (
                    self.xpu_spec_decode_draft_only
                    or self.xpu_spec_decode_disable_partial_draft_groups
                )
                and request.spec_token_ids
                and self.num_spec_tokens > 1
                and len(request.spec_token_ids) < self.num_spec_tokens
            ):
                # The XPU verifier path is exact for full speculative groups.
                # Partial tail groups can build a max-spec metadata shape with
                # fewer draft IDs, which has hit XPU indexing asserts. Let
                # terminal/partial groups finish via ordinary decode; this is
                # quality-neutral and costs only the leftover tail tokens.
                request.spec_token_ids = []

            if (
                request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = self.scheduler_config.long_prefill_token_threshold
            num_new_tokens = min(num_new_tokens, token_budget)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
            )
            if num_new_tokens < 0:
                expected_num_computed = max(
                    0,
                    request.num_tokens_with_spec + request.num_output_placeholders - 1,
                )
                if os.environ.get("VLLM_XPU_TRACE_NGRAM_PP"):
                    logger.warning(
                        "Recovering negative schedule delta req_id=%s "
                        "num_new_tokens=%s num_computed_tokens=%s "
                        "expected_num_computed=%s num_tokens_with_spec=%s "
                        "num_output_placeholders=%s spec_len=%s",
                        request.request_id,
                        num_new_tokens,
                        request.num_computed_tokens,
                        expected_num_computed,
                        request.num_tokens_with_spec,
                        request.num_output_placeholders,
                        len(request.spec_token_ids),
                    )
                request.num_computed_tokens = min(
                    request.num_computed_tokens,
                    expected_num_computed,
                )
                num_new_tokens = (
                    request.num_tokens_with_spec
                    + request.num_output_placeholders
                    - request.num_computed_tokens
                )
                num_new_tokens = min(num_new_tokens, token_budget)
                num_new_tokens = min(
                    num_new_tokens,
                    self.max_model_len - 1 - request.num_computed_tokens,
                )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=1 if self.use_eagle else 0,
                )

            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )

            if (
                self.xpu_hold_spec_decode_when_waiting
                and request.spec_token_ids
                and (self.waiting or self.skipped_waiting)
            ):
                # XPU GDN chunk prefill can fail when a new prefill is batched
                # with speculative decode tokens. Hold the speculative decode
                # for a scheduler step instead of trimming token accounting.
                num_new_tokens = 0

            if (
                self.xpu_disable_spec_decode_when_waiting
                and request.spec_token_ids
                and (self.waiting or self.skipped_waiting)
            ):
                # XPU GDN chunk prefill can fail when a new prefill is batched
                # with speculative decode tokens. Keep the target token and
                # regenerate speculative tokens after waiting work drains.
                non_spec_new_tokens = (
                    request.num_tokens
                    + request.num_output_placeholders
                    - request.num_computed_tokens
                )
                num_new_tokens = min(num_new_tokens, max(0, non_spec_new_tokens))

            if self.xpu_spec_decode_ignore_drafts and request.spec_token_ids:
                # Diagnostic mode: keep speculative config/proposer plumbing
                # active, but do not feed draft tokens to the verifier. This
                # isolates scheduler/config side effects from actual
                # speculative-token execution and commit/rollback behavior.
                non_spec_new_tokens = (
                    request.num_tokens
                    + request.num_output_placeholders
                    - request.num_computed_tokens
                )
                num_new_tokens = min(num_new_tokens, max(0, non_spec_new_tokens))

            if force_single_steps_remaining > 0:
                num_new_tokens = min(num_new_tokens, 1)

            parents = request.spec_token_parent_indices
            depths = request.spec_token_depths
            has_tree_topology = parents is not None or depths is not None
            if has_tree_topology and (parents is None or depths is None):
                # Never schedule tree candidates without a complete topology.
                request.spec_token_ids = []
                request.spec_token_parent_indices = None
                request.spec_token_depths = None
                non_spec_new_tokens = (
                    request.num_tokens
                    + request.num_output_placeholders
                    - request.num_computed_tokens
                )
                num_new_tokens = min(num_new_tokens, max(0, non_spec_new_tokens))
            elif has_tree_topology and request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if 0 < num_scheduled_spec_tokens < len(request.spec_token_ids):
                    # Truncating arbitrary tree nodes invalidates parent row
                    # indices. Run this step without speculation instead.
                    non_spec_new_tokens = (
                        request.num_tokens
                        + request.num_output_placeholders
                        - request.num_computed_tokens
                    )
                    num_new_tokens = min(
                        num_new_tokens, max(0, non_spec_new_tokens)
                    )

            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with mamba cache mode \"align\".
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=(
                            0
                            if self.xpu_spec_decode_placebo
                            else self.num_lookahead_tokens
                        ),
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                        self.running.remove(preempted_req)
                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            scheduled_running_reqs.remove(preempted_req)
                            token_budget += num_scheduled_tokens.pop(preempted_req_id)
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                            req_index -= 1
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(preempted_req, scheduled_timestamp)
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            if force_single_steps_remaining > 0:
                request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                    0, force_single_steps_remaining - num_new_tokens
                )
            req_index += 1

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        if parents is not None or depths is not None:
                            spec_token_ids = []
                        else:
                            spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    if spec_token_ids:
                        scheduled_spec_decode_tokens[request.request_id] = (
                            spec_token_ids
                        )
                        if (
                            parents is not None
                            and depths is not None
                            and len(parents) == len(spec_token_ids) + 1
                            and len(depths) == len(parents)
                        ):
                            scheduled_spec_decode_parents[request.request_id] = parents
                            scheduled_spec_decode_depths[request.request_id] = depths

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []
                request.spec_token_parent_indices = None
                request.spec_token_depths = None

            # Encoder-related.
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                # Allocate the encoder cache.
                for i in encoder_inputs_to_schedule:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)
                encoder_compute_budget = new_encoder_compute_budget
            if external_load_encoder_input:
                for i in external_load_encoder_input:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)

        # Record the LoRAs in scheduled_running_reqs
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in scheduled_running_reqs
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        # Next, schedule the WAITING requests.
        if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:
            step_skipped_waiting = create_request_queue(self.policy)

            while (self.waiting or self.skipped_waiting) and token_budget > 0:
                if len(self.running) == self.max_num_running_reqs:
                    break

                request_queue = self._select_waiting_queue_for_scheduling()
                assert request_queue is not None

                request = request_queue.peek_request()
                request_id = request.request_id

                # try to promote blocked statuses while traversing skipped queue.
                if self._is_blocked_waiting_status(
                    request.status
                ) and not self._try_promote_blocked_waiting_request(request):
                    if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                        logger.debug(
                            "%s is still in WAITING_FOR_REMOTE_KVS state.",
                            request_id,
                        )
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                # Check that adding the request still respects the max_loras
                # constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    # Get locally-cached tokens.
                    new_computed_blocks, num_new_local_computed_tokens = (
                        self.kv_cache_manager.get_computed_blocks(request)
                    )

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, num_new_local_computed_tokens
                            )
                        )

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            request_queue.pop_request()
                            step_skipped_waiting.prepend_request(request)
                            continue

                        num_external_computed_tokens = ext_tokens

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats is not None:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=num_new_local_computed_tokens,
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                new_encoder_compute_budget = encoder_compute_budget

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                else:
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    threshold = self.scheduler_config.long_prefill_token_threshold
                    if 0 < threshold < num_new_tokens:
                        num_new_tokens = threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > token_budget
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, token_budget)
                    assert num_new_tokens > 0

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=1 if self.use_eagle else 0,
                        )
                        if num_new_tokens == 0:
                            # The request cannot be scheduled.
                            break

                if self.need_mamba_block_aligned_split:
                    num_new_tokens = self._mamba_block_aligned_split(
                        request,
                        num_new_tokens,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                    )
                    if num_new_tokens == 0:
                        break

                # Handles an edge case when P/D Disaggregation
                # is used with Spec Decoding where an
                # extra block gets allocated which
                # creates a mismatch between the number
                # of local and remote blocks.
                limit_lookahead_tokens = load_kv_async and self.use_eagle
                effective_lookahead_tokens = (
                    0 if limit_lookahead_tokens else self.num_lookahead_tokens
                )
                if self.xpu_spec_decode_placebo:
                    effective_lookahead_tokens = 0

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if (
                    self.is_encoder_decoder
                    and request.has_encoder_inputs
                    and encoder_inputs_to_schedule
                ):
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in encoder_inputs_to_schedule
                    )

                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens,
                    num_new_computed_tokens=num_new_local_computed_tokens,
                    new_computed_blocks=new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async,
                    num_encoder_tokens=num_encoder_tokens,
                    full_sequence_must_fit=self.scheduler_reserve_full_isl,
                )

                if new_blocks is None:
                    # The request cannot be scheduled.

                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    self.connector.update_state_after_alloc(
                        request,
                        self.kv_cache_manager.get_blocks(request_id),
                        num_external_computed_tokens,
                    )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                    ):
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=request.num_preemptions > 0,
                        )

                request = request_queue.pop_request()
                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    step_skipped_waiting.prepend_request(request)
                    # Set num_computed_tokens even though KVs are not yet loaded.
                    # request.num_computed_tokens will not be used anywhere until
                    # the request finished the KV transfer.
                    #
                    # If a transfer error is reported by the connector,
                    # request.num_computed_tokens will be re-set accordingly in
                    # _update_requests_with_invalid_blocks.
                    #
                    # When the transfer is finished, either successfully or not,
                    # request.num_computed_tokens will correctly reflect the number
                    # of computed tokens.
                    # _update_waiting_for_remote_kv will then cache
                    # only the successfully loaded tokens.
                    request.num_computed_tokens = num_computed_tokens
                    continue

                self.running.append(request)
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    # Allocate the encoder cache.
                    for i in encoder_inputs_to_schedule:
                        self.encoder_cache_manager.allocate(request, i)
                        if self.ec_connector is not None:
                            self.ec_connector.update_state_after_alloc(request, i)
                    encoder_compute_budget = new_encoder_compute_budget
                # Allocate for external load encoder cache
                if external_load_encoder_input:
                    for i in external_load_encoder_input:
                        self.encoder_cache_manager.allocate(request, i)
                        if self.ec_connector is not None:
                            self.ec_connector.update_state_after_alloc(request, i)

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_waiting:
                self.skipped_waiting.prepend_requests(step_skipped_waiting)

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # Get the longest common prefix among all requests in the running queue.
        # This can be potentially used for cascade attention.
        num_common_prefix_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        with record_function_or_nullcontext("schedule: get_num_common_prefix_blocks"):
            if self.running:
                any_request_id = self.running[0].request_id
                num_common_prefix_blocks = (
                    self.kv_cache_manager.get_num_common_prefix_blocks(any_request_id)
                )

        # Construct the scheduler output.
        if self.use_v2_model_runner:
            scheduled_new_reqs = scheduled_new_reqs + scheduled_resumed_reqs
            scheduled_resumed_reqs = []
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    req._all_token_ids,
                )
                for req in scheduled_new_reqs
            ]
        else:
            new_reqs_data = [
                NewRequestData.from_request(
                    req, req_to_new_blocks[req.request_id].get_block_ids()
                )
                for req in scheduled_new_reqs
            ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                scheduled_resumed_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Record the request ids that were scheduled in this step.
        self.prev_step_scheduled_req_ids.clear()
        self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())

        new_block_ids_to_zero = (
            (self.kv_cache_manager.take_new_block_ids() or None)
            if self.needs_kv_cache_zeroing
            else None
        )

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_spec_decode_parents=(scheduled_spec_decode_parents or None),
            scheduled_spec_decode_depths=(scheduled_spec_decode_depths or None),
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            num_common_prefix_blocks=num_common_prefix_blocks,
            preempted_req_ids={req.request_id for req in preempted_reqs},
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            new_block_ids_to_zero=new_block_ids_to_zero,
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        if self.cow_verifier_trace_file:
            self._trace_cow_parent_states(
                stage="before_update_after_schedule",
                scheduler_output=scheduler_output,
            )

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)

        if self.cow_verifier_trace_file:
            self._trace_cow_parent_states(
                stage="after_update_after_schedule",
                scheduler_output=scheduler_output,
            )
        return scheduler_output

    def _build_kv_connector_meta(
        self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        return connector.build_connector_meta(scheduler_output)

    def _preempt_request(self, request: Request, timestamp: float) -> None:
        """Preempt a request and put it back to the waiting queue.

        NOTE: The request should be popped from the running queue outside of this
        method.
        """
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        self.kv_cache_manager.free(request)
        self.encoder_cache_manager.free(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        request.num_preemptions += 1
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
            scheduler_output.has_structured_output_requests |= (
                request.use_structured_output and not request.is_prefill_chunk
            )

        # Snapshot block IDs for routed experts before forward starts.
        # A concurrent schedule() may preempt requests and free blocks
        # before update_from_output runs; the snapshot survives that.
        # Use update() to preserve entries from the previous step that
        # have not yet been consumed by update_from_output (async
        # scheduling may call _update_after_schedule again before the
        # prior update_from_output runs).
        if self.enable_return_routed_experts:
            gid = self.routed_experts_mgr.attn_gid
            self._re_block_ids.update(
                {
                    rid: self.kv_cache_manager.get_blocks(rid).get_block_ids()[gid]
                    for rid in num_scheduled_tokens
                }
            )

        # Clear the finished request IDs.
        # NOTE: We shouldn't do self.finished_req_ids.clear() here because
        # it will also affect the scheduler output.
        self.finished_req_ids = set()

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> None:
        """
        Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        """

        # Current streaming input behaviour: Keep only computed output tokens
        # (discard final sampled output token).
        num_computed_tokens = session.num_computed_tokens
        kept_output_tokens = session._all_token_ids[
            session.num_prompt_tokens : num_computed_tokens
        ]
        del session._all_token_ids[num_computed_tokens:]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        session.prompt_token_ids.extend(kept_output_tokens)

        if update.mm_features:
            base = session.num_tokens
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position, offset=mm_feature.mm_position.offset + base
                )
            session.mm_features.extend(update.mm_features)

        session._all_token_ids.extend(update.prompt_token_ids or ())
        session.prompt_token_ids.extend(update.prompt_token_ids or ())
        # Update block hashes for the new tokens.
        session.update_block_hashes()
        session.num_prompt_tokens = len(session.prompt_token_ids)
        session.arrival_time = update.arrival_time
        session.sampling_params = update.sampling_params
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        session.status = RequestStatus.WAITING

        if self.log_stats:
            session.record_event(EngineCoreEventType.QUEUED)

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        resumed_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        all_token_ids: dict[str, list[int]] = {}
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        resumed_req_ids = set()

        num_running_reqs = len(running_reqs)
        for idx, req in enumerate(itertools.chain(running_reqs, resumed_reqs)):
            req_id = req.request_id
            req_ids.append(req_id)
            # NOTE: In PP+async scheduling, we consume token ids via a direct GPU
            # broadcast path (`input_batch.prev_sampled_token_ids`), so we can
            # omit this payload.
            if self.use_pp and not self.scheduler_config.async_scheduling:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker. Otherwise, we don't
                # need to send the sampled tokens back because the model runner
                # will cache them.
                num_tokens = num_scheduled_tokens[req_id] - len(
                    spec_decode_tokens.get(req_id, ())
                )
                token_ids = req.all_token_ids[
                    req.num_computed_tokens : req.num_computed_tokens + num_tokens
                ]
                new_token_ids.append(token_ids)
            scheduled_in_prev_step = req_id in self.prev_step_scheduled_req_ids
            if idx >= num_running_reqs:
                assert not scheduled_in_prev_step
                resumed_req_ids.add(req_id)
            if not scheduled_in_prev_step:
                all_token_ids[req_id] = req.all_token_ids.copy()
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )

        return CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=resumed_req_ids,
            new_token_ids=new_token_ids,
            all_token_ids=all_token_ids,
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int]]:
        """
        Determine which encoder inputs need to be scheduled in the current step,
        and update `num_new_tokens` and encoder token budget accordingly.

        An encoder input will be scheduled if:
        - Its output tokens overlap with the range of tokens being computed
        in this step, i.e.,
        [num_computed_tokens, num_computed_tokens + num_new_tokens).
        - It is not already computed and stored in the encoder cache.
        - It is not exist on remote encoder cache (via ECConnector)
        - There is sufficient encoder token budget to process it.
        - The encoder cache has space to store it.

        If an encoder input cannot be scheduled due to cache or budget
        limitations, the method adjusts `num_new_tokens` to schedule only the
        decoder tokens up to just before the unschedulable encoder input.

        Note that num_computed_tokens includes both locally cached
        blocks and externally cached blocks (via KVConnector).
        """
        if num_new_tokens == 0 or not request.has_encoder_inputs:
            return [], num_new_tokens, encoder_compute_budget, []
        encoder_inputs_to_schedule: list[int] = []
        mm_features = request.mm_features
        assert mm_features is not None
        assert len(mm_features) > 0
        external_load_encoder_input = []

        # NOTE: since scheduler operates on the request level (possibly with
        # multiple encoder inputs per request), we need to create temporary
        # trackers for accounting at the encoder input level.
        mm_hashes_to_schedule = set()
        num_embeds_to_schedule = 0
        for i, mm_feature in enumerate(mm_features):
            start_pos = mm_feature.mm_position.offset
            num_encoder_tokens = mm_feature.mm_position.length
            num_encoder_embeds = mm_feature.mm_position.get_num_embeds()
            item_identifier = mm_feature.identifier

            # The encoder output is needed if the two ranges overlap:
            # [num_computed_tokens, num_computed_tokens + num_new_tokens) and
            # [start_pos, start_pos + num_encoder_tokens)
            if (
                start_pos
                >= num_computed_tokens + num_new_tokens + shift_computed_tokens
            ):
                # The encoder input is not needed in this step.
                break

            if self.is_encoder_decoder and num_computed_tokens > 0:
                assert start_pos == 0, (
                    "Encoder input should be processed at the beginning of "
                    "the sequence when encoder-decoder models are used."
                )
                # Encoder input has already been computed
                # The calculation here is a bit different. We don't turn encoder
                # output into tokens that get processed by the decoder and
                # reflected in num_computed_tokens. Instead, start_pos reflects
                # the position where we need to ensure we calculate encoder
                # inputs. This should always be 0 to ensure we calculate encoder
                # inputs before running the decoder.  Once we've calculated some
                # decoder tokens (num_computed_tokens > 0), then we know we
                # already calculated encoder inputs and can skip here.
                continue
            elif start_pos + num_encoder_tokens <= num_computed_tokens:
                # The encoder input is already computed and stored
                # in the decoder's KV cache.
                continue

            if not self.is_encoder_decoder:
                # We are not using the encoder cache for encoder-decoder models,
                # yet.
                if item_identifier in mm_hashes_to_schedule:
                    # The same encoder input has already been scheduled in the
                    # current step.
                    continue

                if self.encoder_cache_manager.check_and_update_cache(request, i):
                    # The encoder input is already computed and cached from a
                    # previous step.
                    continue

            # If no encoder input chunking is allowed, we do not want to
            # partially schedule a multimodal item. If the scheduled range would
            # only cover part of the mm input, roll back to before the mm item.
            if (
                self.scheduler_config.disable_chunked_mm_input
                and num_computed_tokens < start_pos
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                # Account for EAGLE shift when rolling back to avoid
                # encoder cache miss. This ensures the scheduled range
                # stops before start_pos even with the shift.
                num_new_tokens = max(
                    0, start_pos - (num_computed_tokens + shift_computed_tokens)
                )
                break
            if not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens + shift_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input.
                    num_new_tokens = start_pos - (
                        num_computed_tokens + shift_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                break

            # Calculate the number of embeddings to schedule in the current range
            # of scheduled encoder placeholder tokens.
            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(
                num_encoder_tokens, num_computed_tokens + num_new_tokens - start_pos
            )
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            # There's no embeddings in the current range of encoder placeholder tokens
            # so we can skip the encoder input.
            if curr_embeds_end - curr_embeds_start == 0:
                continue

            if self.ec_connector is not None and self.ec_connector.has_cache_item(
                item_identifier
            ):
                mm_hashes_to_schedule.add(item_identifier)
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                continue

            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule.add(item_identifier)
            encoder_inputs_to_schedule.append(i)

        return (
            encoder_inputs_to_schedule,
            num_new_tokens,
            encoder_compute_budget,
            external_load_encoder_input,
        )

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        sampled_token_ids = model_runner_output.sampled_token_ids
        xpu_suppressed_bonus_req_ids = set(
            getattr(model_runner_output, "xpu_suppressed_bonus_req_ids", []) or []
        )
        xpu_suppressed_replacement_req_ids = set(
            getattr(model_runner_output, "xpu_suppressed_replacement_req_ids", []) or []
        )
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        spec_decoding_stats: SpecDecodingStats | None = None
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if kv_connector_stats and self.connector:
            kv_stats = self.connector.get_kv_connector_stats()
            if kv_stats:
                kv_connector_stats = kv_connector_stats.aggregate(kv_stats)

        failed_kv_load_req_ids = None
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids = self._handle_invalid_blocks(
                kv_connector_output.invalid_block_ids,
                num_scheduled_tokens,
            )

        # Persist per-step routed experts into the scheduler-side slot
        # buffer (CPU->CPU fancy-index assign; ~few MB per step).
        # MUST precede the per-request routing reads below: stopped
        # requests may terminate on tokens generated in this very step,
        # whose routing was just D2H'd into model_runner_output.
        routing_data = None
        routing_offsets: dict[str, int] = {}
        if model_runner_output.routed_experts is not None:
            re = model_runner_output.routed_experts
            self.routed_experts_mgr.store_batch(re.routing_data, re.slot_mapping)
            routing_data = re.routing_data.astype(
                self.routed_experts_mgr.routed_experts_by_slot.dtype,
                copy=False,
            )
            # Build offset map using model runner's request order
            # (input_batch ordering), NOT scheduler dict order.
            offset = 0
            for rid in model_runner_output.req_ids:
                routing_offsets[rid] = offset
                offset += num_scheduled_tokens[rid]

        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            assert num_tokens_scheduled > 0
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # skip failed or rescheduled requests from KV load failure
                continue
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism or in async scheduling).
                # NOTE(Kuntai): When delay_free_blocks=True (for async KV
                # cache transfer in KV connector), the aborted request will not
                # be set to None (in order to finish async KV transfer).
                # In this case, we use is_finished() to check.
                continue

            req_index = model_runner_output.req_id_to_index[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )
            emitted_token_ids = generated_token_ids
            spec_trace_data: dict[str, Any] | None = None
            needs_post_output_recovery_placeholder = False
            needs_spec_recovery_preempt = False
            needs_draft_only_full_accept_placeholder = False

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            if scheduled_spec_token_ids and getattr(
                request, "xpu_discard_stale_spec_decode_output", False
            ):
                request.xpu_discard_stale_spec_decode_output = False  # type: ignore[attr-defined]
                request.discard_latest_async_tokens = False
                continue
            had_draft_only_full_accept_placeholder = (
                self.xpu_spec_decode_draft_only
                and self.xpu_spec_decode_draft_only_full_accept_placeholder
                and int(
                    getattr(
                        request,
                        "xpu_draft_only_full_accept_placeholders_remaining",
                        0,
                    )
                    or 0
                )
                > 0
            )
            if scheduled_spec_token_ids and (
                generated_token_ids or self.xpu_spec_decode_draft_only
            ):
                num_draft_tokens = len(scheduled_spec_token_ids)
                if self.xpu_spec_decode_draft_only:
                    if (
                        had_draft_only_full_accept_placeholder
                        and scheduled_spec_token_ids
                        and generated_token_ids
                    ):
                        shifted_expected = scheduled_spec_token_ids[
                            1 : 1 + len(generated_token_ids)
                        ]
                        if generated_token_ids == shifted_expected:
                            generated_token_ids = [
                                scheduled_spec_token_ids[0],
                                *generated_token_ids,
                            ]
                    # Draft-only verifier mode never emits a target-owned
                    # replacement or bonus token.  The sampler output is just
                    # the accepted draft prefix, so accepted count is the
                    # visible generated length.
                    num_accepted = min(len(generated_token_ids), num_draft_tokens)
                    emitted_token_ids = generated_token_ids[:num_accepted]
                    if (
                        self.xpu_spec_decode_all_or_nothing
                        and 0 < num_accepted < num_draft_tokens
                    ):
                        # The packed verifier row can leave hybrid recurrent
                        # state inconsistent after a partial accept on XPU.
                        # Roll the whole row back and let the recovery preempt
                        # replay it from the canonical visible token list.
                        num_accepted = 0
                        emitted_token_ids = []
                else:
                    num_accepted = len(generated_token_ids) - 1
                num_rejected = num_draft_tokens - num_accepted
                suppressed_bonus_token_id = None
                suppressed_replacement_token_id = None
                num_suppressed_bonus_tokens = 0
                num_suppressed_replacement_tokens = 0
                recompute_suppressed_bonus_row = False
                recompute_suppressed_replacement_row = False
                rollback_suppressed_replacement_tail = False
                replay_suppressed_replacement_accepted = False
                replay_row_after_token_id = None
                stateful_replay_row_after_token = False
                target_tail_recovery = False
                suppress_bonus_for_req = req_id in xpu_suppressed_bonus_req_ids
                suppress_replacement_for_req = (
                    req_id in xpu_suppressed_replacement_req_ids
                )
                force_single_after_suppressed_bonus_steps = 0
                replay_draft_full_accept_state = (
                    self.xpu_spec_decode_draft_only
                    and self.xpu_spec_decode_restore_draft_full_accept_gdn_state
                    and num_draft_tokens
                    and num_rejected == 0
                    and num_accepted == num_draft_tokens
                )
                if replay_draft_full_accept_state:
                    # The worker restored pre-spec GDN/Mamba state and skipped
                    # local cache/postprocess for this packed full-accept row.
                    # Treat every sampled draft as uncommitted visible output;
                    # the following forced one-token steps will emit the same
                    # tokens from the canonical no-spec path.
                    emitted_token_ids = []
                if (
                    (
                        self.xpu_spec_decode_disable_full_accept_bonus
                        or suppress_bonus_for_req
                    )
                    and num_draft_tokens
                    and num_accepted == num_draft_tokens
                    and len(generated_token_ids) > num_accepted
                ):
                    suppressed_bonus_token_id = generated_token_ids[-1]
                    num_suppressed_bonus_tokens = 1
                    emitted_token_ids = generated_token_ids[:-1]
                    if (
                        suppressed_bonus_token_id
                        in self.xpu_spec_decode_force_single_after_suppressed_bonus_ids
                    ):
                        # The immediate recompute row consumes one scheduler
                        # step. Keep the following visible token on the
                        # ordinary decode path as well for recurrent-control
                        # markers whose post-marker state is sensitive to
                        # packed verifier execution.
                        force_single_after_suppressed_bonus_steps = (
                            1
                            + self.xpu_spec_decode_force_single_after_suppressed_bonus_steps
                        )
                    if self.xpu_spec_decode_recompute_verifier_row:
                        # If the packed verifier row can write stale
                        # KV/recurrent state, do not keep even accepted drafts
                        # from this execution. Preempt below and replay from
                        # the canonical request token list.
                        emitted_token_ids = []
                        recompute_suppressed_bonus_row = True
                elif (
                    suppress_replacement_for_req
                    and num_draft_tokens
                    and num_rejected > 0
                    and generated_token_ids
                ):
                    suppressed_replacement_token_id = generated_token_ids[-1]
                    num_suppressed_replacement_tokens = 1
                    emitted_token_ids = generated_token_ids[:-1]
                    if (
                        self.xpu_spec_decode_recover_suppressed_replacement
                        and not self.xpu_spec_decode_no_preempt_suppressed_replacement
                    ):
                        # XPU k>1 replacement rows are not yet token-identical.
                        # Discard the entire packed row and replay it as normal
                        # single-token decode to preserve the no-spec output.
                        emitted_token_ids = []
                        recompute_suppressed_replacement_row = True
                    elif (
                        self.xpu_spec_decode_recover_suppressed_replacement
                        and self.xpu_spec_decode_replay_suppressed_replacement_accepted
                    ):
                        # The accepted-prefix state from this packed verifier
                        # row is not trusted. Keep no visible tokens from the
                        # row, roll the whole execution back, and replay the
                        # accepted prefix plus replacement as ordinary decode.
                        emitted_token_ids = []
                        replay_suppressed_replacement_accepted = True
                    elif self.xpu_spec_decode_recover_suppressed_replacement:
                        # No-preempt recovery keeps the accepted draft prefix
                        # visible, but must roll back the rejected verifier
                        # tail. A placeholder schedules one position too far
                        # ahead and can feed the rejected draft token.
                        rollback_suppressed_replacement_tail = True
                if (
                    self.xpu_spec_decode_replay_row_after_token_ids
                    and num_draft_tokens
                    and generated_token_ids
                ):
                    for token_id in generated_token_ids:
                        if token_id in self.xpu_spec_decode_replay_row_after_token_ids:
                            replay_row_after_token_id = token_id
                            break
                    if replay_row_after_token_id is not None:
                        # The packed verifier row hit a control token whose
                        # recurrent state is not trusted on XPU. Discard the
                        # whole row and replay the same visible span via normal
                        # one-token decode from the canonical request state.
                        emitted_token_ids = []
                        stateful_replay_row_after_token = (
                            self.xpu_spec_decode_replay_row_stateful_recovery
                        )
                spec_trace_data = {
                    "req_id": req_id,
                    "scheduled_spec_token_ids": scheduled_spec_token_ids,
                    "generated_token_ids": generated_token_ids,
                    "emitted_token_ids": emitted_token_ids,
                    "suppressed_bonus_token_id": suppressed_bonus_token_id,
                    "suppressed_replacement_token_id": suppressed_replacement_token_id,
                    "num_suppressed_bonus_tokens": num_suppressed_bonus_tokens,
                    "num_suppressed_replacement_tokens": num_suppressed_replacement_tokens,
                    "force_single_after_suppressed_bonus_steps": force_single_after_suppressed_bonus_steps,
                    "xpu_margin_gate_suppressed_bonus": suppress_bonus_for_req,
                    "xpu_margin_gate_suppressed_replacement": suppress_replacement_for_req,
                    "keep_computed_on_suppressed_bonus": self.xpu_spec_decode_keep_computed_on_suppressed_bonus,
                    "recompute_suppressed_bonus": self.xpu_spec_decode_recompute_suppressed_bonus,
                    "preempt_suppressed_bonus": self.xpu_spec_decode_preempt_suppressed_bonus,
                    "recompute_verifier_row": self.xpu_spec_decode_recompute_verifier_row,
                    "recompute_suppressed_bonus_row": recompute_suppressed_bonus_row,
                    "recompute_suppressed_replacement_row": recompute_suppressed_replacement_row,
                    "rollback_suppressed_replacement_tail": rollback_suppressed_replacement_tail,
                    "replay_suppressed_replacement_accepted": replay_suppressed_replacement_accepted,
                    "replay_row_after_token_id": replay_row_after_token_id,
                    "stateful_replay_row_after_token": stateful_replay_row_after_token,
                    "target_tail_recovery": target_tail_recovery,
                    "draft_only_commit_full_accept_state": self.xpu_spec_decode_draft_only_commit_full_accept_state,
                    "draft_only_full_accept_placeholder": self.xpu_spec_decode_draft_only_full_accept_placeholder,
                    "restore_draft_partial_reject_gdn_state": self.xpu_spec_decode_restore_draft_partial_reject_gdn_state,
                    "restore_draft_full_accept_gdn_state": self.xpu_spec_decode_restore_draft_full_accept_gdn_state,
                    "draft_full_accept_force_single_extra_steps": self.xpu_spec_decode_draft_full_accept_force_single_extra_steps,
                    "draft_reject_force_single_steps": self.xpu_spec_decode_draft_reject_force_single_steps,
                    "num_draft_tokens": num_draft_tokens,
                    "num_accepted": num_accepted,
                    "num_rejected": num_rejected,
                    "num_tokens_scheduled": num_tokens_scheduled,
                    "request_state_before_reject_adjust": self._spec_trace_request_state(
                        request
                    ),
                }
                # num_computed_tokens represents the number of tokens
                # processed in the current step, considering scheduled
                # tokens and rejections. If some tokens are rejected,
                # num_computed_tokens is decreased by the number of rejected
                # tokens.
                # If the opt-in XPU no-bonus diagnostic suppresses a fully
                # accepted target bonus token, the default diagnostic path
                # treats that bonus position as uncommitted. The
                # keep-computed variant intentionally leaves scheduler
                # accounting advanced so it can be paired with a worker-cache
                # filter and tested for double-rollback behavior.
                if (
                    self.xpu_spec_decode_keep_computed_on_suppressed_bonus
                    and num_suppressed_bonus_tokens
                ):
                    num_uncommitted_tokens = num_rejected
                elif (
                    self.xpu_spec_decode_recompute_verifier_row
                    and num_suppressed_bonus_tokens
                ):
                    # Diagnostic: if the packed verifier row itself can poison
                    # hybrid/KV state, roll back the entire scheduled row so
                    # the next step replays the visible tokens normally.
                    num_uncommitted_tokens = num_tokens_scheduled
                elif recompute_suppressed_replacement_row:
                    # Roll back accepted drafts too; the replacement row has
                    # already shown the packed verifier result is not exact.
                    num_uncommitted_tokens = num_tokens_scheduled
                elif replay_suppressed_replacement_accepted:
                    # The row is visible as zero accepted tokens. Replay every
                    # input position from the packed verifier row normally so
                    # recurrent state is rebuilt from canonical one-token steps.
                    num_uncommitted_tokens = num_tokens_scheduled
                elif replay_row_after_token_id is not None:
                    # Same replay policy as above, but selected by an emitted
                    # token ID rather than the replacement-suppression mask.
                    num_uncommitted_tokens = num_tokens_scheduled
                elif rollback_suppressed_replacement_tail:
                    # Keep accepted draft tokens visible, but replay the next
                    # target token from the accepted prefix. The scheduled row
                    # included the current token plus draft inputs; everything
                    # beyond the accepted prefix is uncommitted.
                    num_uncommitted_tokens = max(0, num_tokens_scheduled - num_accepted)
                elif (
                    self.xpu_spec_decode_draft_only
                    and self.xpu_spec_decode_draft_only_commit_full_accept_state
                    and replay_draft_full_accept_state
                ):
                    # Diagnostic correctness lane: the packed full-accept GDN
                    # state is not trusted. Drop the packed-row visible output,
                    # roll back the verifier execution, and let the next
                    # scheduler steps emit the accepted span through ordinary
                    # one-token decode to rebuild exact recurrent state.
                    num_uncommitted_tokens = num_tokens_scheduled
                elif (
                    self.xpu_spec_decode_draft_only
                    and self.xpu_spec_decode_draft_only_commit_full_accept_state
                    and num_rejected == 0
                    and num_accepted == num_draft_tokens
                ):
                    # Draft-only mode samples only the k verifier rows, but the
                    # target still executed k+1 input rows. When every draft is
                    # accepted, the final executed row is the state for the last
                    # visible draft token, so rolling it back forces the next
                    # step to recompute an already accepted token. Keep it
                    # committed; update_draft_token_ids maintains one lookahead
                    # placeholder so the next verifier pass still schedules
                    # k+1 rows.
                    num_uncommitted_tokens = 0
                    needs_draft_only_full_accept_placeholder = (
                        self.xpu_spec_decode_draft_only_full_accept_placeholder
                    )
                elif self.xpu_spec_decode_draft_only:
                    # Draft-only mode emits only the accepted draft prefix.
                    # The target executes one verifier input row in addition
                    # to the k draft rows. For a full-accept row, keep the
                    # visible draft outputs but leave that verifier boundary
                    # one token behind so the next packed row replays the last
                    # visible token as its canonical row0 input. This restores
                    # the token-exact draft-only GDN transaction captured by
                    # the 2026-06-18cb oracle artifact.
                    if (
                        num_rejected == 0
                        and num_draft_tokens
                        and num_accepted == num_draft_tokens
                    ):
                        num_uncommitted_tokens = max(
                            0, num_tokens_scheduled - num_accepted
                        )
                    else:
                        # Partial rejects already leave the rejected verifier
                        # tail uncommitted. Rolling back one more token here
                        # replays from the wrong GDN boundary.
                        num_uncommitted_tokens = num_rejected
                    if (
                        num_rejected > 0
                        and self.xpu_spec_decode_no_preempt_draft_reject
                    ):
                        if self.xpu_spec_decode_restore_draft_partial_reject_gdn_state:
                            # Restore the worker-side GDN/Mamba state to the
                            # pre-spec boundary and replay the accepted draft
                            # prefix as ordinary decode. This keeps visible
                            # output intact while rebuilding the recurrent
                            # state transaction through the exact no-spec path.
                            num_uncommitted_tokens = num_tokens_scheduled
                        else:
                            # Without state restore, the least-bad no-preempt
                            # diagnostic is to replay the last accepted input
                            # before the rejected token. Replaying more of the
                            # tail has proven worse on the oracle fixture.
                            num_uncommitted_tokens += 2
                else:
                    num_uncommitted_tokens = num_rejected + num_suppressed_bonus_tokens
                target_tail_recovery = (
                    self.xpu_gdn_native_spec_target_tail_recovery
                    and not self.xpu_spec_decode_draft_only
                    and num_draft_tokens > 0
                    and bool(generated_token_ids)
                    and len(generated_token_ids) > num_accepted
                )
                if target_tail_recovery:
                    # Native prefix-base GDN columns represent the state after
                    # the accepted draft prefix. The sampler-visible tail is
                    # target-owned: a replacement on partial reject, or the
                    # bonus token on full accept. Keep that token visible to
                    # the user/scheduler, but leave it uncomputed so the next
                    # step consumes it through ordinary single-token decode
                    # before another packed verifier row can run.
                    num_uncommitted_tokens = min(
                        num_tokens_scheduled,
                        num_uncommitted_tokens + 1,
                    )
                    request.xpu_skip_next_spec_decode = True  # type: ignore[attr-defined]
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        1,
                    )
                    spec_trace_data["target_tail_recovery"] = True
                    spec_trace_data["target_tail_recovery_uncommitted"] = (
                        num_uncommitted_tokens
                    )
                if (
                    self.xpu_spec_decode_recompute_suppressed_bonus
                    or suppress_bonus_for_req
                    or suppress_replacement_for_req
                ) and (
                    num_suppressed_bonus_tokens or num_suppressed_replacement_tokens
                ):
                    request.xpu_skip_next_spec_decode = True  # type: ignore[attr-defined]
                if (
                    num_rejected > 0
                    and not self.xpu_spec_decode_draft_only
                    and self.xpu_spec_decode_force_single_after_draft_reject
                ):
                    # Normal verifier rows still emit the target-owned
                    # replacement token on partial reject, but the packed GDN
                    # state transaction may not have processed that token as an
                    # input yet. Force the immediate recovery step(s) through
                    # ordinary one-token scheduling before another packed
                    # verifier row is allowed.
                    request.xpu_skip_next_spec_decode = True  # type: ignore[attr-defined]
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        self.xpu_spec_decode_draft_reject_force_single_steps,
                    )
                if recompute_suppressed_replacement_row:
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        num_tokens_scheduled,
                    )
                    needs_spec_recovery_preempt = True
                if replay_suppressed_replacement_accepted:
                    replay_steps = max(
                        1,
                        num_accepted
                        + num_suppressed_replacement_tokens
                        + self.xpu_spec_decode_replay_suppressed_replacement_extra_steps,
                    )
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        replay_steps,
                    )
                    if self.xpu_spec_decode_replay_suppressed_replacement_preempt:
                        needs_spec_recovery_preempt = True
                if replay_row_after_token_id is not None:
                    replay_steps = max(
                        1,
                        len(generated_token_ids)
                        + self.xpu_spec_decode_replay_row_after_token_extra_steps,
                    )
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        replay_steps,
                    )
                    request.xpu_skip_next_spec_decode = True  # type: ignore[attr-defined]
                    if not stateful_replay_row_after_token:
                        needs_spec_recovery_preempt = True
                if rollback_suppressed_replacement_tail:
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        1,
                    )
                if (
                    self.xpu_spec_decode_recompute_verifier_row
                    and num_suppressed_bonus_tokens
                ):
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        num_uncommitted_tokens,
                    )
                    if recompute_suppressed_bonus_row:
                        needs_spec_recovery_preempt = True
                if (
                    self.xpu_spec_decode_preempt_suppressed_bonus
                    and num_suppressed_bonus_tokens
                ):
                    # Keep accepted draft tokens visible, but drop stale packed
                    # verifier execution state before computing the suppressed
                    # target-owned bonus position normally. This is needed for
                    # both sampler margin-gated suppression and explicit
                    # disable-full-accept-bonus suppression.
                    needs_spec_recovery_preempt = True
                if force_single_after_suppressed_bonus_steps:
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        force_single_after_suppressed_bonus_steps,
                    )
                if request.num_computed_tokens > 0:
                    request.num_computed_tokens -= num_uncommitted_tokens
                # If async scheduling, num_output_placeholders also includes
                # the scheduled spec tokens count and so is similarly adjusted.
                if request.num_output_placeholders > 0:
                    if replay_suppressed_replacement_accepted:
                        request.num_output_placeholders = max(
                            0,
                            request.num_output_placeholders - num_uncommitted_tokens,
                        )
                    elif (
                        self.xpu_spec_decode_draft_only
                        and self.xpu_spec_decode_draft_only_full_accept_placeholder
                    ):
                        request.num_output_placeholders = max(
                            0,
                            request.num_output_placeholders - num_uncommitted_tokens,
                        )
                    else:
                        request.num_output_placeholders -= num_uncommitted_tokens
                if target_tail_recovery and self.__class__.__name__ == "AsyncScheduler":
                    # We deliberately keep the target-owned tail visible while
                    # rewinding computed-token accounting by one extra token.
                    # Async scheduling separately tracks the optimistic output
                    # placeholders for this in-flight step; compensate before
                    # _update_request_with_output consumes the visible tokens.
                    request.num_output_placeholders += 1
                if stateful_replay_row_after_token:
                    # Keep the request running at the last exact visible
                    # boundary instead of using _preempt_request(), which
                    # resets num_computed_tokens to zero and rebuilds GDN state
                    # with a long prefill.  The next forced single-token steps
                    # replay the discarded packed verifier row through the
                    # normal decode path from visible_tokens - 1, matching the
                    # no-spec generation transaction.
                    request.spec_token_ids = []
                    request.num_output_placeholders = 0
                    request.xpu_recovery_output_placeholders_remaining = 0  # type: ignore[attr-defined]
                    request.num_computed_tokens = min(
                        request.num_computed_tokens,
                        max(0, request.num_tokens - 1),
                    )
                if self.xpu_spec_decode_draft_only and num_rejected > 0:
                    request.xpu_skip_next_spec_decode = True  # type: ignore[attr-defined]
                    draft_reject_force_steps = (
                        self.xpu_spec_decode_draft_reject_force_single_steps
                    )
                    if (
                        self.xpu_spec_decode_no_preempt_draft_reject
                        and self.xpu_spec_decode_restore_draft_partial_reject_gdn_state
                    ):
                        # The worker restored the pre-spec GDN/Mamba state and
                        # the scheduler rolled back the full packed verifier
                        # row. Replaying the accepted tail as a chunk is still
                        # not equivalent for Qwen3.6 GDN; keep the whole tail
                        # plus the replacement step on ordinary one-token
                        # decode.
                        draft_reject_force_steps = max(
                            draft_reject_force_steps,
                            num_accepted
                            + self.xpu_spec_decode_draft_reject_force_single_steps,
                        )
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        draft_reject_force_steps,
                    )
                    if not self.xpu_spec_decode_no_preempt_draft_reject:
                        # Draft-only mode rolls back every uncommitted packed
                        # row, including the target-owned verifier/replacement
                        # row. That leaves the request exactly one normal
                        # decode step behind the visible token list; adding an
                        # output placeholder here makes scheduler accounting
                        # overrun and can stall the request after the first
                        # rejected draft.
                        needs_spec_recovery_preempt = True
                elif (
                    self.xpu_spec_decode_draft_only
                    and self.xpu_spec_decode_restore_draft_full_accept_gdn_state
                    and replay_draft_full_accept_state
                ):
                    request.xpu_skip_next_spec_decode = True  # type: ignore[attr-defined]
                    full_accept_force_steps = (
                        num_accepted
                        + self.xpu_spec_decode_draft_full_accept_force_single_extra_steps
                    )
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        full_accept_force_steps,
                    )
                if (
                    self.xpu_spec_decode_recover_suppressed_replacement
                    and num_suppressed_replacement_tokens
                    and not emitted_token_ids
                    and not recompute_suppressed_replacement_row
                    and not rollback_suppressed_replacement_tail
                    and not replay_suppressed_replacement_accepted
                ):
                    # k>1 packed XPU replacement rows are not yet exact. When
                    # the replacement is suppressed and no accepted draft is
                    # visible, the request has num_tokens == num_computed_tokens
                    # and would otherwise stall. Add one explicit recovery
                    # placeholder so the next scheduler step computes the target
                    # token as a normal non-spec decode.
                    request.num_output_placeholders += 1
                    request.xpu_recovery_output_placeholders_remaining = (  # type: ignore[attr-defined]
                        int(
                            getattr(
                                request,
                                "xpu_recovery_output_placeholders_remaining",
                                0,
                            )
                            or 0
                        )
                        + 1
                    )
                    request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                        int(
                            getattr(request, "xpu_force_single_steps_remaining", 0) or 0
                        ),
                        1,
                    )
                elif (
                    self.xpu_spec_decode_recover_suppressed_replacement
                    and num_suppressed_replacement_tokens
                    and emitted_token_ids
                    and not recompute_suppressed_replacement_row
                    and not rollback_suppressed_replacement_tail
                    and not replay_suppressed_replacement_accepted
                ):
                    needs_post_output_recovery_placeholder = True
                spec_trace_data["request_state_after_reject_adjust"] = (
                    self._spec_trace_request_state(request)
                )
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_invalid_spec_tokens=scheduler_output.num_invalid_spec_tokens,
                    request_id=req_id,
                )

            # Free encoder inputs only after the step has actually executed.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

            stopped = False
            new_logprobs = None
            new_token_ids = emitted_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            status_before_stop = request.status
            num_output_tokens_before = len(request._output_token_ids)

            # Check for stop and update request status.
            cow_state_before_output_commit = None
            if self.cow_verifier_trace_file and new_token_ids:
                cow_state_before_output_commit = self._cow_trace_request_state(request)
            if new_token_ids:
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids
                )
                recovery_placeholders = int(
                    getattr(
                        request,
                        "xpu_recovery_output_placeholders_remaining",
                        0,
                    )
                    or 0
                )
                if (
                    self.xpu_spec_decode_recover_suppressed_replacement
                    and recovery_placeholders
                ):
                    if self.__class__.__name__ == "AsyncScheduler":
                        # AsyncScheduler already decrements placeholders in
                        # its override of _update_request_with_output.
                        request.xpu_recovery_output_placeholders_remaining = 0  # type: ignore[attr-defined]
                    else:
                        consumed_placeholders = min(
                            recovery_placeholders,
                            len(new_token_ids),
                            request.num_output_placeholders,
                        )
                        request.num_output_placeholders -= consumed_placeholders
                        request.xpu_recovery_output_placeholders_remaining = (  # type: ignore[attr-defined]
                            recovery_placeholders - consumed_placeholders
                        )
                if needs_post_output_recovery_placeholder and not stopped:
                    # One or more draft tokens were accepted and committed, but
                    # the verifier replacement was suppressed. Schedule the
                    # replacement position as the next normal one-token decode.
                    self._xpu_add_spec_decode_recovery_placeholder(request)
                if needs_draft_only_full_accept_placeholder and not stopped:
                    # Draft-only full-accept commit keeps the final executed
                    # verifier row as the state for the last visible draft.
                    # Add a transient lookahead placeholder so the next
                    # verifier pass still schedules k+1 rows while assigning
                    # only k draft IDs. The placeholder is consumed after the
                    # next output update and does not force a single-token
                    # recovery step.
                    request.num_computed_tokens = min(
                        request.num_computed_tokens,
                        request.num_tokens,
                    )
                    request.num_output_placeholders = max(
                        request.num_output_placeholders,
                        1,
                    )
                    request.xpu_draft_only_full_accept_placeholders_remaining = (  # type: ignore[attr-defined]
                        request.num_output_placeholders
                    )
                if self.cow_verifier_trace_file:
                    self._trace_cow_parent_event(
                        stage="after_output_commit",
                        req_id=req_id,
                        scheduler_output=scheduler_output,
                        request=request,
                        state_before=cow_state_before_output_commit,
                        extra={
                            "generated_token_ids": generated_token_ids,
                            "emitted_token_ids": emitted_token_ids,
                            "new_token_ids_after_stop_check": new_token_ids,
                            "stopped": stopped,
                            "status_before_stop_check": str(status_before_stop),
                        },
                    )
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            recovery_preempted = False
            if needs_spec_recovery_preempt and not stopped:
                recovery_preempted = self._xpu_preempt_spec_decode_recovery_request(
                    request
                )
                if self.cow_verifier_trace_file:
                    self._trace_cow_parent_event(
                        stage="after_recovery_preempt",
                        req_id=req_id,
                        scheduler_output=scheduler_output,
                        request=request,
                        extra={
                            "recovery_preempted": recovery_preempted,
                            "generated_token_ids": generated_token_ids,
                            "emitted_token_ids": emitted_token_ids,
                        },
                    )

            if spec_trace_data is not None:
                spec_trace_data["new_token_ids_after_stop_check"] = new_token_ids
                spec_trace_data["stopped"] = stopped
                spec_trace_data["status_before_stop_check"] = str(status_before_stop)
                spec_trace_data["request_state_after_output_update"] = (
                    self._spec_trace_request_state(request)
                )
                spec_trace_data["recovery_preempted"] = recovery_preempted
                spec_trace_data["request_state_after_recovery_preempt"] = (
                    self._spec_trace_request_state(request)
                    if recovery_preempted
                    else None
                )
                self._trace_spec_decode_step(**spec_trace_data)

            if new_token_ids and self.structured_output_manager.should_advance(request):
                struct_output_request = request.structured_output_request
                assert struct_output_request is not None
                assert struct_output_request.grammar is not None
                if not struct_output_request.grammar.accept_tokens(  # type: ignore[union-attr]
                    req_id, new_token_ids
                ):
                    logger.error(
                        "Unexpected: grammar rejected tokens %s for request %s. "
                        "Terminating request.",
                        new_token_ids,
                        req_id,
                    )
                    request.status = RequestStatus.FINISHED_ERROR
                    request.resumable = False
                    stopped = True

            routed_experts = None
            if (
                self.enable_return_routed_experts
                and routing_data is not None
                and new_token_ids
            ):
                req_offset = routing_offsets[req_id]
                end = req_offset + num_tokens_scheduled
                block_ids = self._re_block_ids.pop(req_id, [])
                if num_output_tokens_before == 0:
                    # Prefill completed: read full prompt routing from
                    # slot buffer using the block-ID snapshot taken at
                    # schedule time (immune to async preemption).
                    if (
                        request.sampling_params is not None
                        and request.sampling_params.routed_experts_prompt_start
                        is not None
                    ):
                        prompt_start = (
                            request.sampling_params.routed_experts_prompt_start
                        )
                        assert prompt_start < request.num_prompt_tokens
                    else:
                        prompt_start = 0
                    routed_experts = self.routed_experts_mgr.get(
                        block_ids,
                        request.num_prompt_tokens,
                        token_start=prompt_start,
                    )
                else:
                    if scheduled_spec_token_ids:
                        # Spec decode: accepted tokens at the START of
                        # the scheduled range, rejected at the end.
                        routed_experts = routing_data[
                            req_offset : req_offset + len(new_token_ids)
                        ]
                    else:
                        # Normal decode / re-prefill: token(s) at the END.
                        routed_experts = routing_data[end - len(new_token_ids) : end]

            finish_reason = None
            if stopped:
                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                finished = self._handle_stopped_request(request)
                if finished:
                    kv_transfer_params = self._free_request(request)

                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
                else:
                    stopped_preempted_reqs.add(request)

            # Extract sample logprobs if needed.
            if (
                request.sampling_params is not None
                and request.sampling_params.num_logprobs is not None
                and logprobs
            ):
                new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            if (
                new_token_ids
                or pooler_output is not None
                or kv_transfer_params
                or stopped
            ):
                # Add EngineCoreOutput for this Request.
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=req_id,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_logprobs=new_logprobs,
                        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                        pooling_output=pooler_output,
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        prefill_stats=request.take_prefill_stats(),
                        kv_transfer_params=kv_transfer_params,
                        trace_headers=request.trace_headers,
                        routed_experts=routed_experts,
                        num_nans_in_logits=request.num_nans_in_logits,
                    )
                )
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors

        # Remove the stopped requests from the running and waiting queues.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            # This is a rare case and unlikely to impact performance.
            self.waiting.remove_requests(stopped_preempted_reqs)

        if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
            requests = [self.requests[req_id] for req_id in failed_kv_load_req_ids]
            self.finish_requests(failed_kv_load_req_ids, RequestStatus.FINISHED_ERROR)
            for request in requests:
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                    )
                )

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)

        # collect KV cache events from KV cache manager
        events = self.kv_cache_manager.take_events()

        # collect KV cache events from connector
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }

        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            # Include ids of requests that finished since last outputs
            # were sent.
            for client_index, finished_set in finished_req_ids.items():
                # Set finished request set in EngineCoreOutputs for this client.
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()

        if (
            stats := self.make_stats(
                spec_decoding_stats, kv_connector_stats, cudagraph_stats, perf_stats
            )
        ) is not None:
            # Return stats to only one of the front-ends.
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                # We must return the stats even if there are no request
                # outputs this step.
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            eco.scheduler_stats = stats

        return engine_core_outputs

    @staticmethod
    def _is_blocked_waiting_status(status: RequestStatus) -> bool:
        return status in (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING_FOR_STREAMING_REQ,
        )

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._is_blocked_waiting_status(request.status):
            self.skipped_waiting.add_request(request)
        else:
            self.waiting.add_request(request)

    def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
        if self.policy == SchedulingPolicy.FCFS:
            return self.skipped_waiting or self.waiting or None

        # PRIORITY mode: compare queue heads when both queues are non-empty.
        if self.waiting and self.skipped_waiting:
            waiting_req = self.waiting.peek_request()
            skipped_req = self.skipped_waiting.peek_request()
            return self.waiting if waiting_req < skipped_req else self.skipped_waiting

        return self.waiting or self.skipped_waiting or None

    def _handle_stopped_request(self, request: Request) -> bool:
        """Return True if finished (can be False for resumable requests)."""
        if not request.resumable:
            return True

        if request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.
                return True
            self._update_request_as_session(request, update)
        else:
            request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            self.num_waiting_for_streaming_input += 1

        self._enqueue_waiting_request(request)
        return False

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int]
    ) -> tuple[list[int], bool]:
        # Append generated tokens and check for stop. Note that if
        # a request is still being prefilled, we expect the model runner
        # to return empty token ids for the request.
        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            # Check for stop and update request state.
            # This must be called before we make the EngineCoreOutput.
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                del new_token_ids[num_new:]  # Trim new tokens if needed.
                break
        return new_token_ids, stopped

    def _free_encoder_inputs(self, request: Request) -> None:
        cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
            request
        )
        # OPTIMIZATION: Avoid list(set) if the set is empty.
        if not cached_encoder_input_ids:
            return

        # Here, we use list(set) to avoid modifying the set while iterating
        # over it.
        for input_id in list(cached_encoder_input_ids):
            mm_feature = request.mm_features[input_id]
            start_pos = mm_feature.mm_position.offset
            num_tokens = mm_feature.mm_position.length
            if self.is_encoder_decoder and request.num_computed_tokens > 0:
                # With Whisper, as soon as we've generated a single token,
                # we know we're done with the encoder input. Cross Attention
                # KVs have been calculated and cached already.
                self.encoder_cache_manager.free_encoder_input(request, input_id)
            elif start_pos + num_tokens <= request.num_computed_tokens:
                # The encoder output is already processed and stored
                # in the decoder's KV cache.
                self.encoder_cache_manager.free_encoder_input(request, input_id)

    @staticmethod
    def _xpu_add_spec_decode_recovery_placeholder(request: Request) -> None:
        request.num_output_placeholders += 1
        request.xpu_recovery_output_placeholders_remaining = (  # type: ignore[attr-defined]
            int(
                getattr(
                    request,
                    "xpu_recovery_output_placeholders_remaining",
                    0,
                )
                or 0
            )
            + 1
        )
        request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
            int(getattr(request, "xpu_force_single_steps_remaining", 0) or 0), 1
        )

    def _xpu_preempt_spec_decode_recovery_request(self, request: Request) -> bool:
        """Drop stale per-request cache after an inexact packed spec row.

        This is an opt-in correctness recovery path for XPU k>1 speculative
        decoding. A rejected packed verifier row has already executed and may
        have written KV/recurrent state beyond the visible sequence. Preempting
        forces a replay from the canonical token list before generation
        continues.
        """
        if request.status != RequestStatus.RUNNING:
            return False
        try:
            self.running.remove(request)
        except ValueError:
            return False

        req_id = request.request_id
        self.prev_step_scheduled_req_ids.discard(req_id)
        request.spec_token_ids = []
        request.num_output_placeholders = 0
        request.xpu_recovery_output_placeholders_remaining = 0  # type: ignore[attr-defined]
        if self.__class__.__name__ == "AsyncScheduler":
            # Async scheduling can already have one stale model output in
            # flight for this request. Drop that whole speculative scheduler
            # output before reject/placeholder accounting, then clear the
            # generic token-discard flag so the first real replay output is
            # preserved.
            request.xpu_discard_stale_spec_decode_output = True  # type: ignore[attr-defined]
            request.discard_latest_async_tokens = True
        if self.xpu_spec_decode_resume_after_recovery_preempt:
            request.xpu_force_single_steps_remaining = max(  # type: ignore[attr-defined]
                int(getattr(request, "xpu_force_single_steps_remaining", 0) or 0),
                self.xpu_spec_decode_recovery_force_single_steps,
            )
        else:
            request.xpu_force_single_steps_remaining = 0  # type: ignore[attr-defined]
        request.xpu_skip_next_spec_decode = True  # type: ignore[attr-defined]
        request.xpu_disable_spec_decode_for_request = (  # type: ignore[attr-defined]
            not self.xpu_spec_decode_resume_after_recovery_preempt
        )
        self._preempt_request(request, time.monotonic())
        return True

    def _spec_trace_request_state(self, request: Request) -> dict[str, Any]:
        """Snapshot request counters for opt-in speculative debug traces."""
        return {
            "num_prompt_tokens": request.num_prompt_tokens,
            "num_output_tokens": request.num_output_tokens,
            "num_tokens": request.num_tokens,
            "num_tokens_with_spec": request.num_tokens_with_spec,
            "num_computed_tokens": request.num_computed_tokens,
            "num_output_placeholders": request.num_output_placeholders,
            "spec_len": len(request.spec_token_ids),
            "spec_token_ids": list(request.spec_token_ids),
            "max_tokens": request.max_tokens,
            "is_prefill_chunk": request.is_prefill_chunk,
            "status": str(request.status),
            "xpu_force_single_steps_remaining": int(
                getattr(request, "xpu_force_single_steps_remaining", 0) or 0
            ),
            "xpu_skip_next_spec_decode": bool(
                getattr(request, "xpu_skip_next_spec_decode", False)
            ),
            "xpu_disable_spec_decode_for_request": bool(
                getattr(request, "xpu_disable_spec_decode_for_request", False)
            ),
            "xpu_draft_only_full_accept_placeholders_remaining": int(
                getattr(
                    request,
                    "xpu_draft_only_full_accept_placeholders_remaining",
                    0,
                )
                or 0
            ),
            "last_output_token_ids": list(request.output_token_ids[-16:]),
        }

    def _cow_trace_request_state(self, request: Request) -> dict[str, Any]:
        """Snapshot parent request/KV state for COW verifier diagnostics."""
        state = self._spec_trace_request_state(request)
        try:
            kv_blocks = self.kv_cache_manager.get_blocks(request.request_id)
            block_ids = kv_blocks.get_block_ids()
            state["kv_block_lengths"] = [len(ids) for ids in block_ids]
            state["kv_last_block_ids"] = [list(ids[-4:]) for ids in block_ids]
        except Exception as exc:
            state["kv_block_error"] = repr(exc)
        return state

    def _cow_trace_delta(
        self,
        before: dict[str, Any] | None,
        after: dict[str, Any],
    ) -> dict[str, Any] | None:
        if before is None:
            return None
        keys = (
            "num_output_tokens",
            "num_tokens",
            "num_tokens_with_spec",
            "num_computed_tokens",
            "num_output_placeholders",
            "spec_len",
        )
        delta: dict[str, Any] = {}
        for key in keys:
            before_value = before.get(key)
            after_value = after.get(key)
            if isinstance(before_value, int) and isinstance(after_value, int):
                delta[key] = after_value - before_value
        if before.get("kv_block_lengths") != after.get("kv_block_lengths"):
            delta["kv_block_lengths_changed"] = True
            delta["kv_block_lengths_before"] = before.get("kv_block_lengths")
            delta["kv_block_lengths_after"] = after.get("kv_block_lengths")
        return delta

    def _trace_cow_parent_event(
        self,
        *,
        stage: str,
        req_id: str,
        scheduler_output: SchedulerOutput,
        request: Request,
        state_before: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self.cow_verifier_trace_file:
            return
        if (
            self.cow_verifier_trace_max_lines > 0
            and self.cow_verifier_trace_lines >= self.cow_verifier_trace_max_lines
        ):
            return
        state_after = self._cow_trace_request_state(request)
        record = {
            "ts": time.time(),
            "stage": stage,
            "req_id": req_id,
            "num_scheduled_tokens": scheduler_output.num_scheduled_tokens.get(req_id),
            "scheduled_spec_token_ids": scheduler_output.scheduled_spec_decode_tokens.get(
                req_id, []
            ),
            "state_before": state_before,
            "state_after": state_after,
            "delta": self._cow_trace_delta(state_before, state_after),
        }
        if extra:
            record.update(extra)
        try:
            with open(self.cow_verifier_trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.cow_verifier_trace_lines += 1
        except Exception:
            logger.exception("Failed to write COW verifier trace record")

    def _trace_cow_parent_states(
        self,
        *,
        stage: str,
        scheduler_output: SchedulerOutput,
    ) -> None:
        if not self.cow_verifier_trace_file:
            return
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(req_id)
            if request is None:
                continue
            self._trace_cow_parent_event(
                stage=stage,
                req_id=req_id,
                scheduler_output=scheduler_output,
                request=request,
            )

    def _trace_spec_decode_step(
        self,
        *,
        req_id: str,
        scheduled_spec_token_ids: list[int],
        generated_token_ids: list[int],
        emitted_token_ids: list[int],
        suppressed_bonus_token_id: int | None,
        suppressed_replacement_token_id: int | None,
        num_suppressed_bonus_tokens: int,
        num_suppressed_replacement_tokens: int,
        force_single_after_suppressed_bonus_steps: int,
        xpu_margin_gate_suppressed_bonus: bool,
        xpu_margin_gate_suppressed_replacement: bool,
        keep_computed_on_suppressed_bonus: bool,
        recompute_suppressed_bonus: bool,
        preempt_suppressed_bonus: bool,
        recompute_verifier_row: bool,
        recompute_suppressed_bonus_row: bool,
        recompute_suppressed_replacement_row: bool,
        rollback_suppressed_replacement_tail: bool,
        replay_suppressed_replacement_accepted: bool,
        replay_row_after_token_id: int | None,
        stateful_replay_row_after_token: bool,
        target_tail_recovery: bool,
        draft_only_commit_full_accept_state: bool,
        draft_only_full_accept_placeholder: bool,
        restore_draft_partial_reject_gdn_state: bool,
        restore_draft_full_accept_gdn_state: bool,
        draft_full_accept_force_single_extra_steps: int,
        draft_reject_force_single_steps: int,
        num_draft_tokens: int,
        num_accepted: int,
        num_rejected: int,
        num_tokens_scheduled: int,
        request_state_before_reject_adjust: dict[str, Any],
        request_state_after_reject_adjust: dict[str, Any],
        request_state_after_output_update: dict[str, Any],
        new_token_ids_after_stop_check: list[int],
        stopped: bool,
        status_before_stop_check: str,
        recovery_preempted: bool = False,
        request_state_after_recovery_preempt: dict[str, Any] | None = None,
        target_tail_recovery_uncommitted: int | None = None,
    ) -> None:
        if not self.spec_decode_trace_file:
            return
        if (
            self.spec_decode_trace_max_lines > 0
            and self.spec_decode_trace_lines >= self.spec_decode_trace_max_lines
        ):
            return
        record = {
            "ts": time.time(),
            "req_id": req_id,
            "num_draft_tokens": num_draft_tokens,
            "num_accepted": num_accepted,
            "num_rejected": num_rejected,
            "num_tokens_scheduled": num_tokens_scheduled,
            "scheduled_spec_token_ids": scheduled_spec_token_ids,
            "generated_token_ids": generated_token_ids,
            "emitted_token_ids": emitted_token_ids,
            "new_token_ids_after_stop_check": new_token_ids_after_stop_check,
            "suppressed_bonus_token_id": suppressed_bonus_token_id,
            "suppressed_replacement_token_id": suppressed_replacement_token_id,
            "num_suppressed_bonus_tokens": num_suppressed_bonus_tokens,
            "num_suppressed_replacement_tokens": num_suppressed_replacement_tokens,
            "force_single_after_suppressed_bonus_steps": force_single_after_suppressed_bonus_steps,
            "xpu_margin_gate_suppressed_bonus": xpu_margin_gate_suppressed_bonus,
            "xpu_margin_gate_suppressed_replacement": xpu_margin_gate_suppressed_replacement,
            "keep_computed_on_suppressed_bonus": keep_computed_on_suppressed_bonus,
            "recompute_suppressed_bonus": recompute_suppressed_bonus,
            "preempt_suppressed_bonus": preempt_suppressed_bonus,
            "recompute_verifier_row": recompute_verifier_row,
            "recompute_suppressed_bonus_row": recompute_suppressed_bonus_row,
            "recompute_suppressed_replacement_row": recompute_suppressed_replacement_row,
            "rollback_suppressed_replacement_tail": rollback_suppressed_replacement_tail,
            "replay_suppressed_replacement_accepted": replay_suppressed_replacement_accepted,
            "replay_row_after_token_id": replay_row_after_token_id,
            "stateful_replay_row_after_token": stateful_replay_row_after_token,
            "target_tail_recovery": target_tail_recovery,
            "target_tail_recovery_uncommitted": target_tail_recovery_uncommitted,
            "draft_only_commit_full_accept_state": draft_only_commit_full_accept_state,
            "draft_only_full_accept_placeholder": draft_only_full_accept_placeholder,
            "restore_draft_partial_reject_gdn_state": restore_draft_partial_reject_gdn_state,
            "restore_draft_full_accept_gdn_state": restore_draft_full_accept_gdn_state,
            "draft_full_accept_force_single_extra_steps": draft_full_accept_force_single_extra_steps,
            "draft_reject_force_single_steps": draft_reject_force_single_steps,
            "stopped": stopped,
            "status_before_stop_check": status_before_stop_check,
            "request_state_before_reject_adjust": request_state_before_reject_adjust,
            "request_state_after_reject_adjust": request_state_after_reject_adjust,
            "request_state_after_output_update": request_state_after_output_update,
            "recovery_preempted": recovery_preempted,
            "request_state_after_recovery_preempt": request_state_after_recovery_preempt,
        }
        try:
            with open(self.spec_decode_trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.spec_decode_trace_lines += 1
        except Exception:
            logger.exception("Failed to write spec decode trace record")

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        for row_index, (req_id, spec_token_ids) in enumerate(
            zip(
                draft_token_ids.req_ids,
                draft_token_ids.draft_token_ids,
            )
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            request.spec_token_parent_indices = None
            request.spec_token_depths = None

            if request.is_prefill_chunk:
                # Ignore draft tokens for prefill chunks.
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            if self.xpu_spec_decode_placebo:
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            if getattr(request, "xpu_skip_next_spec_decode", False):
                request.xpu_skip_next_spec_decode = False  # type: ignore[attr-defined]
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            if getattr(request, "xpu_disable_spec_decode_for_request", False):
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            if getattr(request, "xpu_force_single_steps_remaining", 0):
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            # Add newly generated spec token ids to the request.
            original_num_spec_tokens = len(spec_token_ids)
            parent_rows = draft_token_ids.draft_parent_indices
            depth_rows = draft_token_ids.draft_depths
            has_tree_topology = parent_rows is not None or depth_rows is not None
            if has_tree_topology and (parent_rows is None or depth_rows is None):
                raise ValueError(
                    "DDTree parent and depth metadata must travel together"
                )
            should_advance_grammar = (
                self.structured_output_manager.should_advance(request)
            )
            if has_tree_topology and should_advance_grammar:
                # Grammar state advances serially and cannot validate sibling
                # candidates from a shared parent. Drop the whole tree until a
                # topology-aware structured-output validator exists.
                request.spec_token_ids = []
                continue
            if should_advance_grammar:
                metadata = request.structured_output_request
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)  # type: ignore[union-attr]
            request.spec_token_ids = spec_token_ids
            if has_tree_topology:
                assert parent_rows is not None and depth_rows is not None
                parents = parent_rows[row_index]
                depths = depth_rows[row_index]
                topology_matches = (
                    len(spec_token_ids) == original_num_spec_tokens
                    and len(parents) == len(spec_token_ids) + 1
                    and len(depths) == len(parents)
                )
                if not topology_matches:
                    # Removing arbitrary tree nodes invalidates parent row
                    # indices. Drop speculation instead of treating siblings
                    # as a flat serial chain.
                    request.spec_token_ids = []
                    request.spec_token_parent_indices = None
                    request.spec_token_depths = None
                    continue
                if parents[0] != -1 or depths[0] != 0:
                    raise ValueError(
                        f"Invalid DDTree root metadata for request {req_id}: "
                        f"parent={parents[0]}, depth={depths[0]}"
                    )
                request.spec_token_parent_indices = parents
                request.spec_token_depths = depths

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        if self.xpu_spec_decode_placebo:
            scheduler_output.scheduled_spec_decode_tokens.clear()
            scheduler_output.scheduled_spec_decode_parents = None
            scheduler_output.scheduled_spec_decode_depths = None
            scheduler_output.num_invalid_spec_tokens = {}
            return

        num_invalid_spec_tokens: dict[str, int] = {}

        sched_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        tree_parents: dict[str, list[int]] = {}
        tree_depths: dict[str, list[int]] = {}
        parent_rows = draft_token_ids.draft_parent_indices
        depth_rows = draft_token_ids.draft_depths
        has_tree_topology = parent_rows is not None or depth_rows is not None
        if has_tree_topology and (parent_rows is None or depth_rows is None):
            raise ValueError("DDTree parent and depth metadata must travel together")
        for row_index, (req_id, spec_token_ids) in enumerate(
            zip(
                draft_token_ids.req_ids,
                draft_token_ids.draft_token_ids,
            )
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            placeholder_spec_tokens = sched_spec_tokens.get(req_id)
            if not placeholder_spec_tokens:
                continue

            orig_num_spec_tokens = len(placeholder_spec_tokens)
            # Trim drafts to scheduled number of spec tokens
            # (needed for chunked prefill case for example).
            del spec_token_ids[orig_num_spec_tokens:]
            should_advance_grammar = (
                self.structured_output_manager.should_advance(request)
            )
            if has_tree_topology and should_advance_grammar:
                # A serial grammar validator cannot preserve sibling topology.
                sched_spec_tokens[req_id] = [-1] * orig_num_spec_tokens
                num_invalid_spec_tokens[req_id] = orig_num_spec_tokens
                continue
            # Filter out spec tokens which do not adhere to the grammar.
            if should_advance_grammar:
                metadata = request.structured_output_request
                assert metadata is not None and metadata.grammar is not None
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)
            # Pad to original number of spec tokens.
            num_invalid_tokens = orig_num_spec_tokens - len(spec_token_ids)
            if num_invalid_tokens:
                spec_token_ids.extend([-1] * num_invalid_tokens)
                num_invalid_spec_tokens[req_id] = num_invalid_tokens

            topology_matches = (
                num_invalid_tokens == 0
                and parent_rows is not None
                and depth_rows is not None
                and len(parent_rows[row_index]) == len(spec_token_ids) + 1
                and len(depth_rows[row_index]) == len(parent_rows[row_index])
            )
            if has_tree_topology and not topology_matches:
                # Grammar filtering or scheduler truncation cannot preserve an
                # arbitrary tree by padding individual nodes. Invalidate the
                # entire speculative group and let the target token stand.
                spec_token_ids = [-1] * orig_num_spec_tokens
                num_invalid_spec_tokens[req_id] = orig_num_spec_tokens
            elif topology_matches:
                tree_parents[req_id] = parent_rows[row_index]
                tree_depths[req_id] = depth_rows[row_index]
            sched_spec_tokens[req_id] = spec_token_ids

        scheduler_output.num_invalid_spec_tokens = num_invalid_spec_tokens
        scheduler_output.scheduled_spec_decode_parents = tree_parents or None
        scheduler_output.scheduled_spec_decode_depths = tree_depths or None

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), len(self.waiting) + len(self.skipped_waiting)

    def add_request(self, request: Request) -> None:
        existing = self.requests.get(request.request_id)
        if existing is not None:
            update = StreamingUpdate.from_request(request)
            if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
                assert existing.streaming_queue is not None, "duplicate request id"
                # Queue next input chunk (or finished sentinel).
                existing.streaming_queue.append(update)
            elif update is not None:
                # Commence next input chunk.
                self._update_request_as_session(existing, update)
            else:
                # Streaming-input session finished.
                self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            if request.resumable:
                request.streaming_queue = deque()
            self._enqueue_waiting_request(request)
            self.requests[request.request_id] = request
            if self.connector is not None:
                self.connector.on_new_request(request)
            if self.log_stats:
                request.record_event(EngineCoreEventType.QUEUED)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[tuple[str, int]]:
        """Handles the finish signal from outside the scheduler.

        For example, the API server can abort a request when the client
        disconnects.

        If request_ids is None, all requests will be finished.

        Returns:
            Tuple of (req_id, client_index) for requests that were aborted. Will not
            include any that were already finished.
        """
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        elif request_ids is not None:
            request_ids = set(request_ids)
        else:
            request_ids = self.requests.keys()

        running_requests_to_remove = set()
        waiting_requests_to_remove = []
        valid_requests = []

        # First pass: collect requests to remove from queues
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # Invalid request ID.
                continue

            valid_requests.append(request)
            if request.status == RequestStatus.RUNNING:
                running_requests_to_remove.add(request)
            else:
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1
                waiting_requests_to_remove.append(request)

        # Remove all requests from queues at once for better efficiency
        if running_requests_to_remove:
            self.running = remove_all(self.running, running_requests_to_remove)
        if waiting_requests_to_remove:
            self.waiting.remove_requests(waiting_requests_to_remove)
            self.skipped_waiting.remove_requests(waiting_requests_to_remove)

        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                delay_free_blocks = (
                    request.request_id not in self.finished_recving_kv_req_ids
                )
                self.finished_recving_kv_req_ids.discard(request.request_id)
                self.failed_recving_kv_req_ids.discard(request.request_id)

            request.status = finished_status
            self._free_request(request, delay_free_blocks=delay_free_blocks)

        return [(r.request_id, r.client_index) for r in valid_requests]

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> dict[str, Any] | None:
        assert request.is_finished()

        connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
        self.encoder_cache_manager.free(request)
        request_id = request.request_id
        self.finished_req_ids.add(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)

        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)

        return kv_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        self.kv_cache_manager.free(request)
        del self.requests[request.request_id]

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        self._pause_state = pause_state

    def get_num_unfinished_requests(self) -> int:
        if self._pause_state == PauseState.PAUSED_ALL:
            return 0
        if self._pause_state == PauseState.PAUSED_NEW:
            return len(self.running)
        num_waiting = (
            len(self.waiting)
            + len(self.skipped_waiting)
            - self.num_waiting_for_streaming_input
        )
        return num_waiting + len(self.running)

    def has_finished_requests(self) -> bool:
        return len(self.finished_req_ids) > 0

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the KV prefix cache.

        If reset_running_requests is True, all the running requests will be
        preempted and moved to the waiting queue.
        Otherwise, this method will only reset the KV prefix cache when there
        is no running requests taking KV cache.
        """
        if reset_running_requests:
            # For logging.
            timestamp = time.monotonic()
            # Invalidate all the current running requests KV's by pushing them to
            # the waiting queue. In this case, we can reduce the ref count of all
            # the kv blocks to 0 and thus we can make sure the reset is successful.
            # Preempt in reverse order so the requests will be added back to the
            # running queue in FIFO order.
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp)
                # For async scheduling, any output frames already in flight at
                # preemption time are now stale and must be discarded when they
                # return. num_output_placeholders is exactly that count: 0 if
                # the engine has drained (e.g. pause_generation(keep) waited
                # for idle), 1 for vanilla async mid-step, or 1 + spec/PP frames
                # otherwise.
                request.async_tokens_to_discard = request.num_output_placeholders
                request.num_output_placeholders = 0

            # Clear scheduled request ids cache. Since we are forcing preemption
            # + resumption in the same step, we must act as if these requests were
            # not scheduled in the prior step. They will be flushed from the
            # persistent batch in the model runner.
            self.prev_step_scheduled_req_ids.clear()

        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        if reset_running_requests and not reset_successful:
            raise RuntimeError(
                "Failed to reset KV cache even when all the running requests are "
                "preempted and moved to the waiting queue. This is likely due to "
                "the presence of running requests waiting for remote KV transfer, "
                "which is not supported yet."
            )

        if reset_connector:
            reset_successful = self.reset_connector_cache() and reset_successful

        return reset_successful

    def reset_connector_cache(self) -> bool:
        if self.connector is None:
            logger.warning("reset_connector called but no KV connector is configured.")
            return False

        if self.connector.reset_cache() is False:
            return False

        if self.log_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        self.encoder_cache_manager.reset()

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
    ) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        connector_prefix_cache_stats: PrefixCacheStats | None = None
        if self.connector_prefix_cache_stats is not None:
            connector_prefix_cache_stats = self.connector_prefix_cache_stats
            self.connector_prefix_cache_stats = PrefixCacheStats()
        eviction_events = (
            self.kv_metrics_collector.drain_events()
            if self.kv_metrics_collector is not None
            else []
        )
        spec_stats = spec_decoding_stats
        connector_stats_payload = (
            kv_connector_stats.data if kv_connector_stats else None
        )
        return SchedulerStats(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.waiting),
            num_skipped_waiting_reqs=len(self.skipped_waiting),
            kv_cache_usage=self.kv_cache_manager.usage,
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
        )

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_invalid_spec_tokens: dict[str, int] | None,
        request_id: str,
    ) -> SpecDecodingStats | None:
        if not self.log_stats or not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        if num_invalid_spec_tokens:
            num_draft_tokens -= num_invalid_spec_tokens.get(request_id, 0)
        spec_decoding_stats.observe_draft(
            num_draft_tokens=num_draft_tokens, num_accepted_tokens=num_accepted_tokens
        )
        return spec_decoding_stats

    def shutdown(self) -> None:
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
        if self.connector is not None:
            self.connector.shutdown()

    ########################################################################
    # KV Connector Related Methods
    ########################################################################

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return self.connector

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Invoke the KV connector request_finished() method if applicable.

        Returns optional kv transfer parameters to be included with the
        request outputs.
        """
        if self.connector is None:
            return False, None

        # Free any out-of-window prefix blocks before we hand the block table to
        # the connector.
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            total_computed_tokens=request.num_computed_tokens,
        )

        block_ids = self.kv_cache_manager.get_block_ids(request.request_id)

        if not isinstance(self.connector, SupportsHMA):
            # NOTE(Kuntai): We should deprecate this code path after we enforce
            # all connectors to support HMA.
            # Hybrid memory allocator should be already turned off for this
            # code path, but let's double-check here.
            assert len(self.kv_cache_config.kv_cache_groups) == 1
            return self.connector.request_finished(request, block_ids[0])

        return self.connector.request_finished_all_groups(request, block_ids)

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        """
        KV Connector: update request state after async recv is finished.

        When the kv transfer is ready, we cache the blocks
        and the request state will be moved back to WAITING from
        WAITING_FOR_REMOTE_KV.
        """
        assert self.connector is not None

        if request.request_id in self.failed_recving_kv_req_ids:
            # Request had KV load failures; num_computed_tokens was already
            # updated in _update_requests_with_invalid_blocks
            if request.num_computed_tokens:
                # Cache any valid computed tokens.
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
            else:
                # No valid computed tokens, release allocated blocks.
                # There may be a local cache hit on retry.
                self.kv_cache_manager.free(request)

            self.failed_recving_kv_req_ids.remove(request.request_id)
        else:
            # Now that the blocks are ready, actually cache them.
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)

            # on a full prompt hit, we need to re-compute the last token
            # in order to be able to sample the next token
            if request.num_computed_tokens == request.num_tokens:
                request.num_computed_tokens = request.num_tokens - 1

        self.finished_recving_kv_req_ids.remove(request.request_id)

    def _try_promote_blocked_waiting_request(self, request: Request) -> bool:
        """
        Try to promote a blocked waiting request back to schedulable states.
        """
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            # finished_recving_kv_req_ids is populated during
            # update_from_output(), based on worker-side connector signals
            # in KVConnectorOutput.finished_recving
            if request.request_id not in self.finished_recving_kv_req_ids:
                return False
            self._update_waiting_for_remote_kv(request)
            if request.num_preemptions:
                request.status = RequestStatus.PREEMPTED
            else:
                request.status = RequestStatus.WAITING
            return True

        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            structured_output_req = request.structured_output_request
            if not (structured_output_req and structured_output_req.grammar):
                return False
            request.status = RequestStatus.WAITING
            return True

        if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            assert not request.streaming_queue
            return False

        raise AssertionError(
            "Unexpected blocked waiting status in promotion: "
            f"{request.status.name} for request {request.request_id}"
        )

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """
        KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """

        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        # KV Connector:: update recv and send status from last step.
        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
            else:
                assert RequestStatus.is_finished(req.status)
                self._free_blocks(self.requests[req_id])
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            assert req_id in self.requests
            self._free_blocks(self.requests[req_id])

    def _update_requests_with_invalid_blocks(
        self,
        requests: Iterable[Request],
        invalid_block_ids: set[int],
        num_scheduled_tokens: dict[str, int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """
        Identify and update requests affected by invalid KV cache blocks.

        This method scans the given requests, detects those with invalid blocks
        and adjusts their `num_computed_tokens` to the longest valid prefix.
        For observability, it also accumulates the total number of tokens that
        will need to be recomputed across all affected requests.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            num_scheduled_tokens: req_id -> number of scheduled tokens.
            evict_blocks: Whether to collect blocks for eviction (False for
                async requests which aren't cached yet).

        Returns:
            tuple:
                - affected_req_ids (set[str]): IDs of requests impacted by
                invalid blocks.
                - total_affected_tokens (int): Total number of tokens that must
                be recomputed across all affected requests.
                - blocks_to_evict (set[int]): Block IDs to evict from cache,
                including invalid blocks and downstream dependent blocks.
        """
        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        # If a block is invalid and shared by multiple requests in the batch,
        # these requests must be rescheduled, but only the first will recompute
        # it. This set tracks blocks already marked for recomputation.
        marked_invalid_block_ids: set[int] = set()
        for request in requests:
            is_affected = False
            marked_invalid_block = False
            req_id = request.request_id
            # TODO (davidb): add support for hybrid memory allocator
            (req_block_ids,) = self.kv_cache_manager.get_block_ids(req_id)
            # We iterate only over blocks that may contain externally computed
            # tokens
            req_num_computed_tokens = (
                request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
            )

            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                is_affected = True

                if block_id in marked_invalid_block_ids:
                    # This invalid block is shared with a previous request
                    # and was already marked for recomputation.
                    # This means this request can still consider this block
                    # as computed when rescheduled.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    continue

                marked_invalid_block_ids.add(block_id)

                if marked_invalid_block:
                    # This request has already marked an invalid block for
                    # recomputation and updated its num_computed_tokens.
                    continue

                marked_invalid_block = True
                # Truncate the computed tokens at the first failed block
                request.num_computed_tokens = idx * self.block_size
                num_affected_tokens = (
                    req_num_computed_tokens - request.num_computed_tokens
                )
                total_affected_tokens += num_affected_tokens

                # collect invalid block and all downstream dependent blocks
                if evict_blocks:
                    blocks_to_evict.update(req_block_ids[idx:])

            if is_affected:
                if not marked_invalid_block:
                    # All invalid blocks of this request are shared with
                    # previous requests and will be recomputed by them.
                    # Revert to considering only cached tokens as computed.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    total_affected_tokens += (
                        request.num_computed_tokens - req_num_computed_tokens
                    )
                    request.num_computed_tokens = req_num_computed_tokens

                affected_req_ids.add(request.request_id)

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_invalid_blocks(
        self, invalid_block_ids: set[int], num_scheduled_tokens: dict[str, int]
    ) -> set[str]:
        """
        Handle requests affected by invalid KV cache blocks.

        Returns:
            Set of affected request IDs to skip in update_from_output main loop.
        """
        should_fail = not self.recompute_kv_load_failures

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.skipped_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs,
                invalid_block_ids,
                num_scheduled_tokens,
                evict_blocks=False,
            )
        )

        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
            )
        )

        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set()

        # evict invalid blocks and downstream dependent blocks from cache
        # only when not using recompute policy (where blocks will be recomputed
        # and reused by other requests sharing them)
        if sync_blocks_to_evict and not self.recompute_kv_load_failures:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if should_fail:
            all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                total_failed_requests,
                total_failed_tokens,
                all_failed_req_ids,
            )
            return all_failed_req_ids

        logger.warning(
            "Recovered from KV load failure: "
            "%d request(s) rescheduled (%d tokens affected).",
            total_failed_requests,
            total_failed_tokens,
        )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_failed_req_ids
        # Return sync affected IDs to skip in update_from_output
        return sync_failed_req_ids
