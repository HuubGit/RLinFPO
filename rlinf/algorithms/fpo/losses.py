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

"""Registered embodied objectives. No Gaussian likelihood preprocessing."""

import torch
from torch import Tensor

from rlinf.algorithms.fpo.core import FPOConfig, surrogate
from rlinf.algorithms.registry import register_policy_loss
from rlinf.utils.metric_utils import compute_critic_explained_variance_stats


@register_policy_loss("fpo_actor")
def fpo_actor(
    *,
    old: Tensor,
    new: Tensor,
    advantages: Tensor,
    config: FPOConfig,
    weights: Tensor,
    **kwargs,
) -> tuple[Tensor, dict]:
    """Aggregate per-draw objectives with RLinf trajectory weights."""
    objective, log_r = surrogate(old, new, advantages, config)
    loss = (objective.mean(-1) * weights.reshape(-1)).mean()
    with torch.no_grad():
        valid = (weights.reshape(-1) > 0).float()

        def avg(x):
            return (x.float().mean(-1) * valid).sum() / valid.sum().clamp_min(1)

        ratio = log_r.exp()
        metrics = {
            "fpo/actor_loss": loss.detach(),
            "fpo/old_cfm_loss": avg(old),
            "fpo/new_cfm_loss": avg(new),
            "fpo/log_ratio_mean": avg(log_r),
            "fpo/log_ratio_std": (avg(log_r.square()) - avg(log_r).square())
            .clamp_min(0)
            .sqrt(),
            "fpo/ratio_outside_clip": avg((ratio - 1).abs() > config.clip_param),
            "fpo/surrogate_ratio_divergence": avg(ratio - 1 - log_r),
            "fpo/mc_variance": avg((new - old).var(-1, unbiased=False, keepdim=True)),
        }
        adv = advantages.reshape(-1, 1)
        clipped = (adv > 0) & (ratio > 1 + config.clip_param)
        if config.trust_region_mode == "ppo":
            clipped |= (adv < 0) & (ratio < 1 - config.clip_param)
        if config.trust_region_mode != "spo":
            metrics["fpo/clip_fraction"] = avg(clipped)
    return loss, metrics


@register_policy_loss("fpo_actor_critic", requires_value_head=True)
def fpo_actor_critic(
    *,
    values: Tensor,
    returns: Tensor,
    weights: Tensor,
    value_loss_coef: float,
    critic_warmup: bool = False,
    **kwargs,
) -> tuple[Tensor, dict]:
    """Add the unclipped Isaac Lab MSE once per decision, independent of K."""
    actor_loss, metrics = fpo_actor(weights=weights, **kwargs)
    values = values.float().reshape(-1)
    targets = returns.detach().float().reshape_as(values)
    weight = weights.reshape_as(values)
    value_loss = ((values - targets).square() * weight).mean()
    metrics["critic/value_loss"] = value_loss.detach()
    metrics.update(
        compute_critic_explained_variance_stats(
            returns=targets, values=values.detach(), loss_mask=weight > 0
        )
    )
    return actor_loss * (
        0.0 if critic_warmup else 1.0
    ) + value_loss_coef * value_loss, metrics
