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

"""Single-decision state flow policy for continuous control."""

from typing import Any

import torch
from omegaconf import DictConfig
from torch import Tensor, nn

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType


def _mlp(widths: list[int]) -> nn.Sequential:
    layers = []
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        if i:
            layers.append(nn.ELU())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


class FlowMLPPolicy(nn.Module, BasePolicy):
    """Velocity MLP with a separate state value network."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.num_action_chunks = 1
        self.action_dim = cfg.action_dim
        self.steps = cfg.num_steps
        self.actor = _mlp(
            [cfg.obs_dim + 8 + cfg.action_dim, *cfg.actor_hidden_dims, cfg.action_dim]
        )
        if cfg.add_value_head:
            self.value_head = _mlp([cfg.obs_dim, *cfg.critic_hidden_dims, 1])

    def _velocity(self, s: Tensor, x: Tensor, t: Tensor) -> Tensor:
        angle = t * 2 ** torch.arange(4, device=x.device)
        return self.actor(torch.cat([s, angle.cos(), angle.sin(), x], dim=-1))

    def forward(
        self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs
    ) -> dict:
        """Use the same wrapped module for sampling replay and gradients."""
        if forward_type not in (ForwardType.VELOCITY, ForwardType.DEFAULT):
            raise ValueError(f"Unsupported flow forward {forward_type}")
        return self.default_forward(**kwargs)

    def default_forward(
        self,
        forward_inputs: dict,
        x_t: Tensor,
        timesteps: Tensor,
        compute_values: bool = False,
        **kwargs,
    ) -> dict:
        """Score K probes in a single vectorized pass."""
        s = forward_inputs["states"]
        inputs = s[:, None, None, :].expand(*x_t.shape[:-1], -1)
        out = {"v_theta": self._velocity(inputs, x_t, timesteps)}
        if compute_values:
            out["values"] = self.value_head(s)
        return out

    @torch.no_grad()
    def predict_action_batch(
        self, env_obs: dict, mode: str = "train", noise: Tensor | None = None, **kwargs
    ) -> tuple[Tensor, dict[str, Any]]:
        """Integrate noise to a raw action, then bound only the simulator command."""
        s = env_obs["states"].to(next(self.parameters()))
        if noise is None:
            template = s.new_zeros((len(s), self.action_dim))
            noise = torch.randn_like(template) if mode == "train" else template
        x = noise
        for i in range(self.steps):
            t = x.new_full((len(s), 1), 1 - i / self.steps)
            x = x - self._velocity(s, x, t) / self.steps
        action = x.clamp(-1, 1)
        return action[:, None, :], {
            "prev_logprobs": None,
            "prev_values": self.value_head(s) if hasattr(self, "value_head") else None,
            "forward_inputs": {
                "states": s,
                "action": action,
                "model_action": x[:, None, :],
            },
        }
