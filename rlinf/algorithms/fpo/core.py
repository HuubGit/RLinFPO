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

"""Tensor operations for the Isaac Lab and manipulation recipes in fpo-control."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FPOConfig:
    """Specify reductions separately over action coordinates, time and MC draws."""

    n_samples_per_action: int = 16
    mc_group_size: int = 1
    time_margin: float = 0.005
    cfm_action_reduction: str = "sqrt"
    cfm_horizon_reduction: str = "sum"
    huber_delta: float | None = None
    cfm_loss_clamp: float | None = 20.0
    clamp_old_only: bool = False
    cfm_loss_clamp_mode: str = "hard"
    log_ratio_clamp_min: float | None = None
    log_ratio_clamp_max: float | None = 10.0
    log_ratio_clamp_mode: str = "straight_through"
    trust_region_mode: str = "aspo"
    clip_param: float = 0.05
    ratio_scale: float = 1.0

    def __post_init__(self) -> None:
        if (
            self.n_samples_per_action < 1
            or self.mc_group_size < 1
            or self.n_samples_per_action % self.mc_group_size
        ):
            raise ValueError(
                f"mc_group_size={self.mc_group_size} must divide K={self.n_samples_per_action}, both positive"
            )
        for name, choices in (
            ("cfm_action_reduction", ("mean", "sqrt", "sum")),
            ("cfm_horizon_reduction", ("mean", "sum")),
            ("trust_region_mode", ("ppo", "spo", "aspo")),
            ("cfm_loss_clamp_mode", ("hard", "straight_through")),
            ("log_ratio_clamp_mode", ("hard", "straight_through")),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(
                    f"{name} must be in {choices}, got {getattr(self, name)}"
                )
        if (
            not 0 <= self.time_margin < 0.5
            or self.clip_param <= 0
            or self.ratio_scale <= 0
        ):
            raise ValueError(
                f"Expected margin in [0,0.5), positive clip and scale, got {self}"
            )
        if any(
            v is not None and v <= 0 for v in (self.huber_delta, self.cfm_loss_clamp)
        ):
            raise ValueError(
                f"Expected positive Huber and CFM limits or None, got {self}"
            )
        if (
            self.log_ratio_clamp_min is not None
            and self.log_ratio_clamp_max is not None
            and self.log_ratio_clamp_min > self.log_ratio_clamp_max
        ):
            raise ValueError(f"Invalid log ratio bounds in {self}")


def sample_mc(
    actions: Tensor, config: FPOConfig, generator: torch.Generator | None = None
) -> dict[str, Tensor]:
    """Draw independent times per chunk and Gaussian noise per coordinate."""
    b, h, d = actions.shape
    shape = (b, config.n_samples_per_action)
    opts = {"device": actions.device, "dtype": torch.float32, "generator": generator}
    eps = torch.randn((*shape, h, d), **opts)
    t = torch.rand((*shape, 1, 1), **opts)
    return {"eps": eps, "t": config.time_margin + (1 - 2 * config.time_margin) * t}


def interpolate(actions: Tensor, mc: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Use the OpenPI convention t=0 at the action and t=1 at noise."""
    a = actions.float()[:, None]
    t, eps = mc["t"], mc["eps"]
    return (1 - t) * a + t * eps, eps - a


def clamp(x: Tensor, low: float | None, high: float | None, mode: str) -> Tensor:
    """Clip forward values and optionally preserve the incoming gradient."""
    if low is None and high is None:
        return x
    clipped = x.clamp(min=low, max=high)
    return x + (clipped - x).detach() if mode == "straight_through" else clipped


def cfm_loss(
    velocity: Tensor,
    target: Tensor,
    executed: Tensor,
    coordinates: Tensor,
    config: FPOConfig,
    *,
    old: bool,
) -> Tensor:
    """Reduce [B,K,H,D] to [B,K], clipping per step before temporal reduction."""
    if velocity.shape != target.shape or velocity.ndim != 4:
        raise ValueError(
            f"Expected matching [B,K,H,D], got {velocity.shape} and {target.shape}"
        )
    b, k, h, d = velocity.shape
    if (
        coordinates.shape != (b, d)
        or executed.shape != (b, h)
        or k != config.n_samples_per_action
    ):
        raise ValueError(
            f"Unexpected masks or K for {velocity.shape}: {coordinates.shape}, {executed.shape}, K={config.n_samples_per_action}"
        )
    valid = coordinates[:, None, None, :] & executed[:, None, :, None]
    error = (velocity.float() - target.float()).masked_fill(~valid, 0)
    loss = error.square()
    delta = config.huber_delta
    if delta is not None:
        loss = torch.where(
            error.abs() <= delta, loss, 2 * delta * error.abs() - delta**2
        )
    loss = loss.sum(-1)
    count = coordinates.sum(-1).clamp_min(1).float()[:, None, None]
    if config.cfm_action_reduction == "sqrt":
        loss = loss / count.sqrt()
    elif config.cfm_action_reduction == "mean":
        loss = loss / count
    if old or not config.clamp_old_only:
        loss = clamp(loss, None, config.cfm_loss_clamp, config.cfm_loss_clamp_mode)
    loss = loss.sum(-1)
    if config.cfm_horizon_reduction == "mean":
        loss = loss / executed.sum(-1).clamp_min(1)[:, None]
    return loss


def surrogate(
    old: Tensor, new: Tensor, advantages: Tensor, config: FPOConfig
) -> tuple[Tensor, Tensor]:
    """Return individual objectives and log ratios before the final MC mean."""
    if (
        new.ndim != 2
        or new.shape != old.shape
        or new.shape[1] != config.n_samples_per_action
        or advantages.numel() != new.shape[0]
    ):
        raise ValueError(
            f"Expected paired [B,K] and one advantage per row, got {old.shape}, {new.shape}, {advantages.shape}"
        )
    delta = (
        (old.detach().float() - new.float())
        .reshape(len(new), -1, config.mc_group_size)
        .mean(-1)
    )
    log_r = clamp(
        config.ratio_scale * delta,
        config.log_ratio_clamp_min,
        config.log_ratio_clamp_max,
        config.log_ratio_clamp_mode,
    )
    ratio = log_r.exp()
    adv = advantages.detach().float().reshape(-1, 1)
    c = config.clip_param
    ppo = torch.maximum(-adv * ratio, -adv * ratio.clamp(1 - c, 1 + c))
    if config.trust_region_mode == "ppo":
        return ppo, log_r
    spo = -adv * ratio + adv.abs() / (2 * c) * (ratio - 1).square()
    if config.trust_region_mode == "spo":
        return spo, log_r
    return torch.where(adv > 0, ppo, spo), log_r
