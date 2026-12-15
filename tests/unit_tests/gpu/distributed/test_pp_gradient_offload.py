# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy

import pytest
import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.training_engine import _HostGradientBuffer


pytestmark = pytest.mark.multi_gpu


class TestHostGradientBuffer(DTensorTestBase):
    """Offloading between backward passes gives FSDP's own accumulated gradients, bitwise."""

    @property
    def world_size(self) -> int:
        return 2

    @with_comms
    def test_offload_between_backwards_matches_fsdp_accumulation(self) -> None:
        torch.manual_seed(0)
        mesh = init_device_mesh("cuda", (self.world_size,))
        model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16)).cuda()
        reference = copy.deepcopy(model)
        fully_shard(model, mesh=mesh)
        fully_shard(reference, mesh=mesh)
        inputs = [torch.randn(8, 16, device="cuda") for _ in range(3)]

        # Each backward reduce-scatters and accumulates into the sharded gradient,
        # as each pipeline schedule does.
        for x in inputs:
            reference(x).square().sum().backward()

        host_gradients = _HostGradientBuffer()
        for index, x in enumerate(inputs):
            model(x).square().sum().backward()
            if index < len(inputs) - 1:
                host_gradients.offload(list(model.parameters()))
                self.assertTrue(all(p.grad is None for p in model.parameters()))
        host_gradients.restore()

        for parameter, reference_parameter in zip(
            model.parameters(), reference.parameters(), strict=True
        ):
            self.assertIsInstance(parameter.grad, DTensor)
            self.assertEqual(
                parameter.grad.placements, reference_parameter.grad.placements
            )
            self.assertTrue(
                torch.equal(
                    parameter.grad.to_local(), reference_parameter.grad.to_local()
                )
            )

    @with_comms
    def test_restore_sets_gradient_missing_from_last_schedule(self) -> None:
        mesh = init_device_mesh("cuda", (self.world_size,))
        local = torch.randn(4, 3, device="cuda")
        parameter = nn.Parameter(DTensor.from_local(local, mesh, [Shard(0)]))
        first = torch.randn(4, 3, device="cuda")
        parameter.grad = DTensor.from_local(first.clone(), mesh, [Shard(0)])

        host_gradients = _HostGradientBuffer()
        host_gradients.offload([parameter])
        # The last schedule gives this parameter no gradient.
        host_gradients.restore()

        self.assertIsInstance(parameter.grad, DTensor)
        self.assertEqual(parameter.grad.placements, (Shard(0),))
        self.assertEqual(parameter.grad.shape, parameter.shape)
        self.assertTrue(torch.equal(parameter.grad.to_local(), first))
