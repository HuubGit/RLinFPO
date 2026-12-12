# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Actor-local targets and FSDP-safe replay for synchronous FPO."""

from collections.abc import Callable

import torch
from torch import Tensor

from rlinf.algorithms.fpo.core import FPOConfig, cfm_loss, interpolate, sample_mc
from rlinf.models.embodiment.base_policy import ForwardType


def check_versions(batch: dict, expected: int) -> None:
    """Require one actual rollout version for all decisions in the batch."""
    versions = batch.get("versions")
    if (
        versions is None
        or versions.shape[0] != batch["advantages"].shape[0]
        or not (versions == expected).all()
    ):
        found = None if versions is None else versions.unique().tolist()
        raise ValueError(
            f"FPO expects rollout version {expected} for every row, found {found}"
        )


def action_masks(inputs: dict, steps: int, dims: int) -> tuple[Tensor, Tensor]:
    """Restrict scoring to the executed prefix and physical action axes."""
    actions = inputs["model_action"]
    b, h, d = actions.shape
    if steps > h or dims > d:
        raise ValueError(
            f"Execution shape {(steps, dims)} exceeds model horizon and width {(h, d)}"
        )
    active = actions.new_zeros((b, h), dtype=torch.bool)
    active[:, :steps] = inputs.get("executed_mask", True)
    axes = actions.new_zeros((b, d), dtype=torch.bool)
    axes[:, :dims] = True
    if "action_dim_mask" in inputs:
        axes &= inputs["action_dim_mask"].bool()
    return active, axes


def evaluate_cfm(
    model: Callable,
    inputs: dict,
    mc: dict,
    config: FPOConfig,
    *,
    old: bool,
    compute_values: bool,
    env_name: str | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Enter through the wrapped forward for both the reference and current model."""
    x, target = interpolate(inputs["model_action"], mc)
    out = model(
        forward_type=ForwardType.VELOCITY,
        forward_inputs=inputs,
        x_t=x,
        timesteps=mc["t"],
        compute_values=compute_values,
        env_name=env_name,
    )
    loss = cfm_loss(out["v_theta"], target, mc["active"], mc["axes"], config, old=old)
    return loss, out.get("values")


@torch.no_grad()
def prepare_targets(
    model: Callable,
    inputs: dict,
    config: FPOConfig,
    *,
    steps: int,
    dims: int,
    generator: torch.Generator,
    env_name: str | None = None,
) -> dict[str, Tensor]:
    """Pair independent draws with frozen reference losses for every replay epoch."""
    mc = sample_mc(inputs["model_action"], config, generator)
    mc["active"], mc["axes"] = action_masks(inputs, steps, dims)
    mc["old"], _ = evaluate_cfm(
        model, inputs, mc, config, old=True, compute_values=False, env_name=env_name
    )
    return mc
