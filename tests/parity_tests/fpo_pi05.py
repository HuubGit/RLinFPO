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

"""Exercise Pi0.5 vision, ODE rollout, prefix reuse, gradients and masks without downloads."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir

from rlinf.algorithms.fpo.core import FPOConfig
from rlinf.algorithms.fpo.replay import evaluate_cfm, prepare_targets
from rlinf.algorithms.registry import get_policy_loss
from rlinf.config import validate_fsdp_cfg
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW
from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig
from rlinf.scheduler import Worker


def run(device: str, full: bool, verify_master: bool = False) -> None:
    """Use real SigLIP and the configured Gemma pair with random parameters."""
    torch.manual_seed(7)
    set_torch_compile(False)
    config = Pi0Config(
        pi05=True,
        dtype="bfloat16" if verify_master else "float32",
        action_horizon=10 if verify_master else 50,
        discrete_state_input=False if verify_master else None,
        paligemma_variant="gemma_2b" if full else "dummy",
        action_expert_variant="gemma_300m" if full else "dummy",
        max_token_len=200 if verify_master else 8,
    )
    rl = Pi0RLConfig(
        add_value_head=True,
        train_expert_only=True,
        value_after_vlm=True,
        rl_mode="fpo",
        config_name="pi05_libero",
    )
    model = (
        Pi0RL(
            config,
            num_steps=5 if verify_master else 2,
            action_chunk=5,
            action_env_dim=7,
            rl_cfg=rl,
        )
        .to(device)
        .eval()
    )
    model.freeze_vlm()
    if verify_master:
        model.to_bfloat16_for_selected_params("bfloat16")
    observation = config.fake_obs(1)
    observation = type(observation)(
        images={k: v.to(device) for k, v in observation.images.items()},
        image_masks={k: v.to(device) for k, v in observation.image_masks.items()},
        state=observation.state.to(device),
        tokenized_prompt=observation.tokenized_prompt.to(device),
        tokenized_prompt_mask=observation.tokenized_prompt_mask.to(device),
    )
    # A synthetic decoder isolates model-space replay from external normalization assets.
    model._output_transform_fn = lambda data: {"actions": data["actions"][:, :7]}
    model._input_transform_fn = lambda data: data
    with torch.no_grad():
        actions, out = model._predict_train(
            observation,
            noise=None,
            rng=None,
            compute_values=True,
            art_anchor_noise=None,
        )
    inputs = out["forward_inputs"]
    assert actions.shape == (1, 5, 7) and inputs["model_action"].shape == (
        1,
        config.action_horizon,
        32,
    )
    assert out["prev_logprobs"] is None and "chains" not in inputs
    inputs["obs_state"] = observation.state
    for key, image in observation.images.items():
        inputs["obs_image__" + key] = image
        inputs["obs_image_mask__" + key] = observation.image_masks[key]
    inputs["executed_mask"] = torch.tensor(
        [[1, 1, 1, 0, 0]], device=device, dtype=torch.bool
    )
    if verify_master:
        verify_optimizer(model, inputs, device)
        return
    cfg = FPOConfig(
        n_samples_per_action=2, cfm_action_reduction="mean", cfm_loss_clamp=None
    )
    mc = prepare_targets(
        model,
        inputs,
        cfg,
        steps=5,
        dims=7,
        generator=torch.Generator(device=device).manual_seed(70),
    )
    assert mc["active"].sum() == 3 and mc["axes"].sum() == 7
    new, values = evaluate_cfm(model, inputs, mc, cfg, old=False, compute_values=True)
    torch.testing.assert_close(values, out["prev_values"], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(mc["old"], new, rtol=1e-4, atol=1e-5)
    loss, _ = get_policy_loss("fpo_actor_critic")(
        old=mc["old"],
        new=new,
        config=cfg,
        advantages=torch.ones_like(values),
        values=values,
        returns=values.detach() + 1,
        weights=torch.ones_like(values),
        value_loss_coef=1.0,
    )
    loss.backward()
    for module in (model.action_out_proj, model.value_head):
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
            for p in module.parameters()
        )
    assert all(p.grad is None for p in model.img.parameters())
    print(
        "Pi0.5 replay passed",
        device,
        config.action_expert_variant,
        "old",
        mc["old"].tolist(),
        "new",
        new.detach().tolist(),
    )


def verify_optimizer(model: Pi0RL, inputs: dict, device: str) -> None:
    """Compare rounded BF16, FP32 masters and an FP32 reference on replay gradients."""
    root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(
        version_base="1.1", config_dir=str(root / "examples/embodiment/config")
    ):
        exp = compose(
            config_name="libero_spatial_fpo_openpi_pi05",
            overrides=["actor.model.model_path=."],
        )
    actor = validate_fsdp_cfg(exp.actor)
    cfg = FPOConfig(**exp.algorithm.fpo)
    manager = FSDPModelManager(actor, dist.get_world_size(), dist.get_rank())
    wrapped = manager._strategy.wrap_model(model, manager._device_mesh)
    wrapped.eval()
    opt = manager.build_optimizer(wrapped)
    assert isinstance(opt, StreamedAdamW)
    params = [
        p
        for p in wrapped.parameters()
        if p.requires_grad and p.dtype == torch.bfloat16 and p.numel()
    ]
    assert params
    sample = max(params, key=torch.numel)
    assert actor.optim.lr == 5e-6 and cfg.n_samples_per_action == 8
    opts = {
        "lr": actor.optim.lr,
        "betas": (actor.optim.adam_beta1, actor.optim.adam_beta2),
        "weight_decay": actor.optim.weight_decay,
        "eps": actor.optim.adam_eps,
    }
    reference = torch.nn.Parameter(sample.detach().float().clone())
    fp32 = torch.optim.AdamW([reference], **opts)
    native = [torch.nn.Parameter(p.detach().clone()) for p in params]
    plain = torch.optim.AdamW(native, **opts)
    initial = [p.detach().clone() for p in params]
    rng = torch.Generator(device=device).manual_seed(70)
    # The zero-initialized adaptive gates only open after an update to FP32 norms.
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        mc = prepare_targets(wrapped, inputs, cfg, steps=5, dims=7, generator=rng)
        new, values = evaluate_cfm(
            wrapped, inputs, mc, cfg, old=False, compute_values=True
        )
        # The synthetic probes are below the old-only per-action clipping bound.
        torch.testing.assert_close(new.detach(), mc["old"], rtol=1e-4, atol=1e-5)
        loss, _ = get_policy_loss(exp.algorithm.loss_type)(
            old=mc["old"],
            new=new,
            config=cfg,
            advantages=torch.ones_like(values),
            values=values,
            returns=values.detach() + 1,
            weights=torch.ones_like(values),
            value_loss_coef=exp.algorithm.value_loss_coef,
        )
        loss.backward()
        norm = wrapped.clip_grad_norm_(actor.optim.clip_grad)
        print(
            "gradient norm",
            float(norm),
            "mean CFM",
            new.detach().mean().item(),
            flush=True,
        )
        assert torch.isfinite(norm)
        reference.grad = sample.grad.float()
        for orig, param in zip(native, params, strict=True):
            orig.grad = param.grad
        fp32.step()
        plain.step()
        opt.step()
        torch.testing.assert_close(
            opt.state[sample]["fp32_master_param"],
            reference.detach().cpu(),
            rtol=1e-6,
            atol=1e-8,
        )
        counts = torch.zeros(5, dtype=torch.long, device=device)
        for p, p0, baseline in zip(params, initial, native, strict=True):
            master = opt.state[p]["fp32_master_param"]
            assert master.dtype == torch.float32 and master.device.type == "cpu"
            assert (
                opt.state[p]["exp_avg"].dtype
                == opt.state[p]["exp_avg_sq"].dtype
                == torch.float32
            )
            m = master.to(device)
            assert torch.isfinite(m).all()
            assert torch.equal(p, m.bfloat16())
            counts[0] += p.numel()
            counts[1] += torch.count_nonzero(p.grad)
            counts[2] += torch.count_nonzero(baseline != p0)
            counts[3] += torch.count_nonzero(m != p0.float())
            counts[4] += torch.count_nonzero(p != p0)
        dist.all_reduce(counts)
        if dist.get_rank() == 0:
            print(
                "step",
                step + 1,
                "total, nonzero grad, native BF16 changed, FP32 master changed, published BF16 changed",
                counts.tolist(),
                flush=True,
            )
        if step > 0:
            assert counts[1] > 0 and counts[3] > counts[2]
    assert counts[4] > counts[2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--verify-master",
        action="store_true",
        help="Run with torchrun to validate streamed FP32 optimizer state",
    )
    args = parser.parse_args()
    if args.verify_master:
        rank = int(os.environ["LOCAL_RANK"])
        Worker.torch_platform.set_device(rank)
        dist.init_process_group("nccl")
        try:
            run(f"cuda:{rank}", args.full, True)
        finally:
            dist.destroy_process_group()
    else:
        run(args.device, args.full)
