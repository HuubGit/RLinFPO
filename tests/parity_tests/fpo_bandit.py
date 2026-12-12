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

"""Two-dimensional contextual bandit, using the same replay and objectives as RLinf."""

import argparse

import torch
from omegaconf import OmegaConf

from rlinf.algorithms.fpo.core import FPOConfig
from rlinf.algorithms.fpo.replay import evaluate_cfm, prepare_targets
from rlinf.algorithms.registry import get_policy_loss
from rlinf.models.embodiment.fpo_policy import FlowMLPPolicy


def run(device: str, steps: int, seed: int) -> None:
    """Check for learning without any simulator, Ray service, or external weights."""
    torch.manual_seed(seed)
    model = FlowMLPPolicy(
        OmegaConf.create(
            {
                "action_dim": 2,
                "obs_dim": 1,
                "actor_hidden_dims": [64, 64],
                "critic_hidden_dims": [64, 64],
                "add_value_head": True,
                "num_steps": 8,
            }
        )
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    cfg = FPOConfig(n_samples_per_action=8)
    g = torch.Generator(device=device).manual_seed(seed + 1)

    def collect(states, noise):
        actions, out = model.predict_action_batch({"states": states}, noise=noise)
        x, y = actions[:, 0, :].unbind(-1)
        error = (x.abs() - 0.65).square() + (y - 0.45 * states[:, 0]).square()
        return out, torch.exp(-error / 0.14), x

    eval_states = torch.sign(torch.randn(4096, 1, device=device))
    eval_noise = torch.randn(4096, 2, device=device)
    _, initial, _ = collect(eval_states, eval_noise)
    for _ in range(steps):
        out, reward, _ = collect(torch.sign(torch.randn(256, 1, device=device)), None)
        advantage = reward - out["prev_values"][:, 0]
        advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)
        inputs = out["forward_inputs"]
        mc = prepare_targets(model, inputs, cfg, steps=1, dims=2, generator=g)
        for _ in range(3):
            new, values = evaluate_cfm(
                model, inputs, mc, cfg, old=False, compute_values=True
            )
            loss, _ = get_policy_loss("fpo_actor_critic")(
                old=mc["old"],
                new=new,
                config=cfg,
                values=values,
                returns=reward,
                advantages=advantage,
                weights=torch.ones_like(reward),
                value_loss_coef=1.0,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
    _, final, x = collect(eval_states, eval_noise)
    print(
        f"seed={seed} iterations={steps} initial={initial.mean().item():.4f} final={final.mean().item():.4f} left={((x < 0) & (final > 0.5)).float().mean().item():.4f} right={((x > 0) & (final > 0.5)).float().mean().item():.4f}"
    )
    if not final.mean() > initial.mean():
        raise RuntimeError("Mean reward did not improve")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.device, args.steps, args.seed)
