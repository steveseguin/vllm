# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

from .base_device_communicator import DeviceCommunicatorBase

logger = init_logger(__name__)


def _dpep_global_cpu_barrier() -> None:
    from vllm.distributed.parallel_state import get_ep_group

    dist.barrier(group=get_ep_group().cpu_group)


class XpuCommunicator(DeviceCommunicatorBase):
    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
    ):
        super().__init__(cpu_group, device, device_group, unique_name)
        self.ca_comm: None = None
        if self.use_all2all:
            if self.all2all_backend in ("naive", "allgather_reducescatter"):
                from .all2all import AgRsAll2AllManager

                self.all2all_manager = AgRsAll2AllManager(self.cpu_group)
                logger.info("Using AgRs manager on XPU device.")

            else:  # type: ignore[has-type]
                logger.warning(
                    "`%s` all2all manager is not supported on XPU. "
                    "Falling back to AgRs manager for XPU, "
                    "which is the Default backend",
                    self.all2all_backend,  # type: ignore[has-type]
                )
                from .all2all import AgRsAll2AllManager

                self.all2all_manager = AgRsAll2AllManager(self.cpu_group)
                logger.info("Using AgRs manager on XPU device.")

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        output = input_.clone()
        dist.all_reduce(output, group=self.device_group)
        return output

    def all_reduce_inplace(self, input_: torch.Tensor) -> None:
        dist.all_reduce(input_, group=self.device_group)

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1):
        world_size = self.world_size

        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        input_tensor = input_.movedim(0, dim).contiguous()

        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        output = torch.empty(
            output_shape, dtype=input_tensor.dtype, device=input_tensor.device
        )

        dist.reduce_scatter_tensor(output, input_tensor, group=self.device_group)

        # Reshape before returning
        return output.movedim(0, dim).contiguous()

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ):
        world_size = self.world_size
        switch_sync = os.getenv("VLLM_XPU_DPEP_SWITCH_SYNC", "0") == "1"
        native = os.getenv("VLLM_XPU_DPEP_NATIVE", "0") == "1"

        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        input_tensor = input_.movedim(0, dim).contiguous()

        if sizes is not None:
            assert len(sizes) == world_size
            assert input_tensor.shape[0] == sum(sizes)
            chunk_size = sizes[self.rank_in_group]
        else:
            assert input_tensor.shape[0] % world_size == 0
            chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        if sizes is not None and world_size > 1 and not switch_sync and not native:
            if os.getenv("VLLM_XPU_DPEP_ALLREDUCE", "0") == "1":
                reduced = input_tensor.clone()
                dist.all_reduce(reduced, group=self.device_group)
                offset = sum(sizes[: self.rank_in_group])
                output = reduced[offset : offset + chunk_size]
                return output.movedim(0, dim).contiguous()
            # XCCL reduce-scatter on the cross-TP DP groups can enqueue but
            # never complete on BMG. Use the paired CPU group as a bootstrap
            # path until the Level Zero IPC DPEP collective is available.
            reduced = input_tensor.cpu()
            dist.all_reduce(reduced, group=self.cpu_group)
            offset = sum(sizes[: self.rank_in_group])
            output = reduced[offset : offset + chunk_size].to(input_.device)
            return output.movedim(0, dim).contiguous()

        output = torch.empty(
            output_shape, dtype=input_tensor.dtype, device=input_tensor.device
        )
        if sizes is not None and sizes.count(sizes[0]) != len(sizes):
            # if inputs shape in different ranks is not the same using reduce_scatter
            input_splits = list(input_tensor.split(sizes, dim=0))
            dist.reduce_scatter(output, input_splits, group=self.device_group)
        else:
            dist.reduce_scatter_tensor(output, input_tensor, group=self.device_group)
        if switch_sync:
            # DPEP uses crossed DP pairs after/before disjoint TP pairs. XCCL
            # returns after enqueue. Rendezvous after every rank has enqueued
            # its DP operation, then complete it before re-entering TP.
            _dpep_global_cpu_barrier()
            torch.xpu.synchronize()
        # Reshape before returning
        return output.movedim(0, dim).contiguous()

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ):
        if dim != 0:
            raise NotImplementedError("only dim 0 all-gatherv is supported")
        world_size = self.world_size

        # 'sizes' is not needed if all inputs in the same group have the same
        # shape
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        def _all_gather_single(input_: torch.Tensor, sizes: list[int] | None = None):
            input_size = input_.size()
            if sizes is not None:
                assert len(sizes) == world_size
                assert input_.shape[dim] == sizes[self.rank_in_group], (
                    f"{input_.shape[dim]} != {sizes[self.rank_in_group]}"
                )
                output_size = (sum(sizes),) + input_size[1:]
            else:
                output_size = (input_size[0] * world_size,) + input_size[1:]
            # Allocate output tensor.
            output_tensor = torch.empty(
                output_size, dtype=input_.dtype, device=input_.device
            )

            if sizes is not None:
                # oneCCL does not reliably complete list-based all_gather
                # when the tensors have different leading dimensions. Gather
                # equally padded tensors, then remove the padding locally.
                max_size = max(sizes)
                padded_input = torch.empty(
                    (max_size,) + input_.shape[1:],
                    dtype=input_.dtype,
                    device=input_.device,
                )
                padded_input[: input_.shape[0]].copy_(input_)
                padded_output = torch.empty(
                    (max_size * world_size,) + input_.shape[1:],
                    dtype=input_.dtype,
                    device=input_.device,
                )
                dist.all_gather_into_tensor(
                    padded_output, padded_input, group=self.device_group
                )
                padded_output = padded_output.view(
                    (world_size, max_size) + input_.shape[1:]
                )
                output_tensor = torch.cat(
                    [padded_output[rank, :size] for rank, size in enumerate(sizes)],
                    dim=0,
                )
            else:
                dist.all_gather_into_tensor(
                    output_tensor, input_, group=self.device_group
                )
            return output_tensor

        if isinstance(input_, torch.Tensor):
            return _all_gather_single(input_, sizes)

        if not input_:
            return []

        if os.getenv("VLLM_XPU_DPEP_SWITCH_SYNC", "0") == "1":
            # Rendezvous after every rank has enqueued its TP work, then
            # complete it before entering the crossed DP communicator.
            _dpep_global_cpu_barrier()
            torch.xpu.synchronize()
            return [_all_gather_single(inp, sizes=sizes) for inp in input_]

        if os.getenv("VLLM_XPU_DPEP_NATIVE", "0") == "1":
            return [_all_gather_single(inp, sizes=sizes) for inp in input_]

        if os.getenv("VLLM_XPU_DPEP_ALLREDUCE", "0") == "1":
            if sizes is None:
                gather_sizes = [input_[0].shape[0]] * world_size
            else:
                gather_sizes = sizes
            offset = sum(gather_sizes[: self.rank_in_group])
            output_rows = sum(gather_sizes)
            output_list = []
            for inp in input_:
                output = torch.zeros(
                    (output_rows,) + inp.shape[1:],
                    dtype=inp.dtype,
                    device=inp.device,
                )
                output[offset : offset + inp.shape[0]].copy_(inp)
                dist.all_reduce(output, group=self.device_group)
                output_list.append(output)
            return output_list

        # DPEP dispatch passes hidden states and mixed-dtype routing metadata
        # together. The XCCL all-gather for the cross-TP DP groups can enqueue
        # but never complete on BMG, so pack the tuple byte-exactly and use one
        # Gloo collective on the paired CPU group. One D2H and H2D copy keeps
        # this correctness/bootstrap fallback bounded.
        num_rows = input_[0].shape[0]
        row_bytes = []
        packed_inputs = []
        for inp in input_:
            assert inp.shape[0] == num_rows
            inp_row_bytes = inp.shape[1:].numel() * inp.element_size()
            row_bytes.append(inp_row_bytes)
            packed_inputs.append(
                inp.contiguous()
                .view(torch.uint8)
                .reshape(num_rows, inp_row_bytes)
            )
        packed_input = torch.cat(packed_inputs, dim=1).cpu()

        if sizes is None:
            packed_output = torch.empty(
                (num_rows * world_size, packed_input.shape[1]),
                dtype=torch.uint8,
                device="cpu",
            )
            dist.all_gather_into_tensor(
                packed_output, packed_input, group=self.cpu_group
            )
        else:
            max_size = max(sizes)
            padded_input = torch.zeros(
                (max_size, packed_input.shape[1]), dtype=torch.uint8, device="cpu"
            )
            padded_input[:num_rows].copy_(packed_input)
            padded_output = torch.empty(
                (max_size * world_size, packed_input.shape[1]),
                dtype=torch.uint8,
                device="cpu",
            )
            dist.all_gather_into_tensor(
                padded_output, padded_input, group=self.cpu_group
            )
            padded_output = padded_output.view(
                world_size, max_size, packed_input.shape[1]
            )
            packed_output = torch.cat(
                [padded_output[rank, :size] for rank, size in enumerate(sizes)],
                dim=0,
            )

        packed_output = packed_output.to(input_[0].device)
        output_rows = packed_output.shape[0]
        output_list = []
        for packed, inp, inp_row_bytes in zip(
            packed_output.split(row_bytes, dim=1), input_, row_bytes
        ):
            output_list.append(
                packed.contiguous()
                .view(inp.dtype)
                .reshape((output_rows,) + inp.shape[1:])
            )
        return output_list

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()
        # For xpu path, gather doesn't work properly together with ray
        # cluster so we use all_gather instead for now.
        input_size = input_.size()
        # Allocate output tensor.
        output_tensor = torch.empty(
            (self.world_size,) + input_size, dtype=input_.dtype, device=input_.device
        )
        # All-gather.
        dist.all_gather_into_tensor(output_tensor, input_, group=self.device_group)
        if self.rank_in_group == dst:
            # Reshape
            output_tensor = output_tensor.movedim(0, dim)
            output_tensor = output_tensor.reshape(
                input_size[:dim]
                + (self.world_size * input_size[dim],)
                + input_size[dim + 1 :]
            )
        else:
            output_tensor = None
        return output_tensor

    def broadcast(self, input_: torch.Tensor, src: int = 0) -> None:
        dist.broadcast(input_, src=src, group=self.device_group)

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Dispatch the hidden states and router logits to the appropriate device.
        This is a no-op in the base class.
        """

        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch_router_logits(
            hidden_states,
            router_logits,
            is_sequence_parallel,
            extra_tensors,
        )

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Dispatch the hidden states and topk weights/ids to the appropriate device.
        This is a no-op in the base class.
        """
        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch(
            hidden_states,
            topk_weights,
            topk_ids,
            is_sequence_parallel,
            extra_tensors=extra_tensors,
        )

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """
        Combine the hidden states and router logits from the appropriate device.
        This is a no-op in the base class.
        """
        assert self.all2all_manager is not None
        return self.all2all_manager.combine(
            hidden_states,
            is_sequence_parallel,
        )
