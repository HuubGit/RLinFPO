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

"""Compare with the unmodified local fpo-control reference without importing Isaac Sim."""

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from rlinf.algorithms.fpo.core import FPOConfig, cfm_loss, interpolate, surrogate


def reference(root: Path):
    """Use the actual reference functions and the surrogate block in FPO.update."""
    path = root / "isaaclab_experiments/isaaclab_fpo/isaaclab_fpo"
    module = ast.parse((path / "modules/actor_critic.py").read_text())
    actor = next(
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "ActorCritic"
    )
    methods = [
        n
        for n in actor.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"_embed_timestep", "get_cfm_loss", "_compute_squared_error"}
    ]
    src = ast.parse((path / "algorithms/fpo.py").read_text())
    ste = next(
        n for n in src.body if isinstance(n, ast.FunctionDef) and n.name == "clamp_ste"
    )
    update = next(
        n
        for n in ast.walk(src)
        if isinstance(n, ast.FunctionDef) and n.name == "update"
    )
    loop = next(
        n
        for n in ast.walk(update)
        if isinstance(n, ast.For)
        and any(
            isinstance(v, ast.Assign) and ast.unparse(v.targets[0]) == "log_ratio"
            for v in n.body
        )
    )
    start = next(
        i
        for i, n in enumerate(loop.body)
        if isinstance(n, ast.If)
        and ast.unparse(n.test).startswith("self.cfm_loss_clamp >")
    )
    end = next(
        i
        for i, n in enumerate(loop.body)
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "self.use_clipped_value_loss"
    )
    namespace = {"torch": torch, "nn": nn}
    exec(
        compile(
            ast.Module(body=[*methods, ste], type_ignores=[]), "fpo-control", "exec"
        ),
        namespace,
    )
    cls = type("Reference", (), {n.name: namespace[n.name] for n in methods})
    return (
        cls(),
        namespace,
        compile(
            ast.Module(body=loop.body[start:end], type_ignores=[]), "FPO.update", "exec"
        ),
    )


def compare(root: Path) -> None:
    """Compare nonzero losses, log ratios and velocity and parameter gradients."""
    torch.manual_seed(71)
    ref, namespace, block = reference(root)
    b, d, k = 11, 8, 16
    ref.actor_scale = ref.mlp_output_scale = 1.0
    ref.cfm_loss_reduction = "sqrt"
    ref.timestep_embed_dim = 8
    ref.actor = nn.Sequential(nn.Linear(16 + 4, 24), nn.ELU(), nn.Linear(24, d))
    states = torch.randn(b, 4)
    actions = torch.randn(b, d)
    eps = torch.randn(b, k, d)
    t = 0.005 + 0.99 * torch.rand(b, k, 1)
    adv = torch.linspace(-1, 1, b)[:, None]
    eps[0, 0] *= 10
    v = []
    handle = ref.actor.register_forward_hook(
        lambda module, args, result: v.append(result)
    )
    for mode in ("ppo", "spo", "aspo"):
        cfg = FPOConfig(trust_region_mode=mode)
        current = ref.get_cfm_loss(states, actions, eps, t)[0]
        old = current.detach() + torch.randn_like(current) * 0.18
        old[-1, 0] = 32
        reference_velocity = v[-1]
        ctx = dict(
            namespace,
            self=SimpleNamespace(
                cfm_loss_clamp=20.0,
                cfm_loss_clamp_negative_advantages=True,
                cfm_loss_clamp_negative_advantages_max=20.0,
                cfm_diff_clamp_max=10.0,
                n_samples_per_action=k,
                clip_param=0.05,
                trust_region_mode=mode,
            ),
            old_cfm_loss_batch=old,
            cfm_loss_batch=current,
            advantages_batch=adv,
            batch_size=b,
        )
        exec(block, ctx)
        x, target = interpolate(
            actions[:, None, :], {"eps": eps[:, :, None, :], "t": t[:, :, :, None]}
        )
        velocity = ref.actor(
            torch.cat(
                [states[:, None].expand(-1, k, -1), ref._embed_timestep(t), x[:, :, 0]],
                dim=-1,
            )
        )
        new = cfm_loss(
            velocity[:, :, None, :],
            target,
            torch.ones(b, 1, dtype=torch.bool),
            torch.ones(b, d, dtype=torch.bool),
            cfg,
            old=False,
        )
        obj, log = surrogate(old.clamp(max=20), new, adv, cfg)
        torch.testing.assert_close(new, ctx["cfm_loss_batch"])
        torch.testing.assert_close(log, ctx["log_ratio"])
        torch.testing.assert_close(obj.mean(), ctx["surrogate_loss"])
        a = torch.autograd.grad(
            ctx["surrogate_loss"], [reference_velocity, *ref.actor.parameters()]
        )
        z = torch.autograd.grad(obj.mean(), [velocity, *ref.actor.parameters()])
        for g1, g2 in zip(a, z, strict=True):
            torch.testing.assert_close(g1, g2, rtol=1e-5, atol=1e-6)
        assert a[0].norm() > 0
        print(
            mode,
            "max gradient difference",
            max((g1 - g2).abs().max().item() for g1, g2 in zip(a, z, strict=True)),
        )
    handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trusted_checkout",
        type=Path,
        help="Trusted fpo-control sources at 8f460e4. Executes reference Python code.",
    )
    compare(parser.parse_args().trusted_checkout)
