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

"""Contracts for the independent flow policy and the synchronous FPO worker."""

import copy
import dataclasses
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.algorithms.fpo.core import FPOConfig, cfm_loss, clamp, surrogate
from rlinf.algorithms.fpo.replay import (
    action_masks,
    check_versions,
    evaluate_cfm,
    prepare_targets,
)
from rlinf.algorithms.fpo.validation import validate_fpo
from rlinf.algorithms.registry import (
    calculate_adv_and_returns,
    get_policy_loss,
    get_policy_loss_spec,
)
from rlinf.config import validate_fsdp_cfg
from rlinf.envs.layout import EnvSpec
from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW, build_adamw
from rlinf.models.embodiment.fpo_policy import FlowMLPPolicy
from rlinf.utils.nested_dict_process import process_nested_dict_for_train
from rlinf.utils.utils import compute_trajectory_loss_mask
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
from rlinf.workers.actor.fsdp_fpo_policy_worker import EmbodiedFPOActor

CONF = Path(__file__).resolve().parents[2] / "examples/embodiment/config"


@pytest.mark.parametrize(
    "recipe",
    [
        "maniskill_fpo_mlp",
        "libero_spatial_fpo_openpi_pi05",
        "libero_object_fpo_openpi_pi05",
        "libero_goal_fpo_openpi_pi05",
        "libero_10_fpo_openpi_pi05",
    ],
)
def test_fpo_recipe(recipe, monkeypatch):
    monkeypatch.setenv("PI05_LIBERO_PATH", "/test/pi05")
    with initialize_config_dir(version_base="1.1", config_dir=str(CONF)):
        cfg = compose(config_name=recipe)
    validate_fpo(cfg)
    if recipe.startswith("libero_"):
        assert cfg.runner.max_epochs == 1000 and cfg.runner.max_steps == -1
    assert get_policy_loss_spec(cfg.algorithm.loss_type).requires_value_head
    cfg.runner.weight_sync_interval = 2
    with pytest.raises(ValueError, match="weight_sync_interval"):
        validate_fpo(cfg)
    cfg.runner.weight_sync_interval = 1
    cfg.algorithm.loss_type = "fpo_actor"
    cfg.algorithm.adv_type = "grpo"
    cfg.algorithm.group_size = cfg.env.train.group_size = 4
    cfg.actor.model.add_value_head = False
    cfg.env.train.auto_reset = False
    validate_fpo(cfg)
    assert not get_policy_loss_spec("fpo_actor").requires_value_head


@pytest.mark.parametrize("smoke", [False, True])
def test_pi05_four_gpu_config(smoke, monkeypatch):
    """Check the production and short-run batch sizes without launching Ray."""
    monkeypatch.setenv("PI05_LIBERO_PATH", "/test/pi05")
    overrides = (
        [
            "env.train.total_num_envs=8",
            "env.train.max_steps_per_rollout_epoch=20",
            "actor.global_batch_size=32",
        ]
        if smoke
        else []
    )
    with initialize_config_dir(version_base="1.1", config_dir=str(CONF)):
        cfg = compose(config_name="libero_spatial_fpo_openpi_pi05", overrides=overrides)
    validate_fpo(cfg)
    actor = validate_fsdp_cfg(cfg.actor)
    assert not actor.enable_offload and not cfg.rollout.enable_offload
    assert actor.fsdp_config.sharding_strategy == "no_shard"
    assert actor.fsdp_config.use_orig_params and not actor.fsdp_config.cpu_offload
    assert actor.micro_batch_size == 8
    assert actor.global_batch_size == (32 if smoke else 256)
    assert actor.global_batch_size % (4 * actor.micro_batch_size) == 0
    env = cfg.env.train
    steps = env.total_num_envs * env.max_steps_per_rollout_epoch * env.rollout_epoch
    assert steps % (actor.model.num_action_chunks * actor.global_batch_size) == 0


def _spec(*, auto_reset=False, rollout_epoch=1):
    return EnvSpec(
        None,
        OmegaConf.create(
            {
                "auto_reset": auto_reset,
                "ignore_terminations": False,
                "rollout_epoch": rollout_epoch,
            }
        ),
        range(1),
    )


def test_terminal_chunk_rewards_gradient_and_gae():
    # First chunk is complete, the second ends on action two, the third is padding.
    dones = torch.zeros(4, 1, 5, dtype=torch.bool)
    dones[2, 0, 1] = True
    raw = {
        "dones": dones,
        "rewards": torch.tensor(
            [
                [[0.0, 0.0, 0.0, 0.0, 0.0]],
                [[0.0, 1.0, -1.0, 0.0, 0.0]],
                [[3.0, 0.0, 0.0, 0.0, 0.0]],
            ]
        ),
        "forward_inputs": {"model_action": torch.zeros(3, 1, 10, 32)},
    }
    batch = EmbodiedFPOActor._reshape_rollout_for_advantages(raw, _spec())
    assert batch["rewards"].sum() == 1
    mask, counts = compute_trajectory_loss_mask(batch["dones"], "chunk_level")
    assert mask.flatten().tolist() == [True, True, False]
    assert counts.flatten().tolist() == [7, 7, 7]
    gae = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="gae",
        reward_type="chunk_level",
        values=torch.zeros(4, 1, 1),
        rewards=batch["rewards"],
        dones=batch["dones"],
        loss_mask=mask,
        gamma=0.99,
        gae_lambda=0.95,
        normalize_advantages=False,
    )
    torch.testing.assert_close(
        gae["advantages"][:2].flatten(), torch.tensor([0.99 * 0.95, 1.0])
    )
    assert gae["returns"][1].item() == 1
    flat = process_nested_dict_for_train(batch)
    active, axes = action_masks(flat["forward_inputs"], 5, 7)
    assert active.sum(1).tolist() == [5, 2, 0]
    assert active[1].tolist() == [True, True] + [False] * 8
    v = torch.full((3, 1, 10, 32), 0.25, requires_grad=True)
    config = FPOConfig(
        n_samples_per_action=1,
        cfm_action_reduction="mean",
        huber_delta=0.5,
        trust_region_mode="ppo",
    )
    args = (v, torch.zeros_like(v), active, axes, config)
    new = cfm_loss(*args, old=False)
    old = cfm_loss(*args, old=True).detach()
    torch.testing.assert_close(new.flatten(), torch.tensor([0.3125, 0.125, 0.0]))
    torch.testing.assert_close(old, new)
    objective, _ = surrogate(old, new, torch.ones(3), config)
    objective.sum().backward()
    torch.testing.assert_close(v.grad.abs().sum(-1)[:, 0], active.float() * 0.5)
    assert not v.grad[:, :, :, 7:].any()
    baseline = EmbodiedFSDPActor._reshape_rollout_for_advantages(raw, _spec())
    assert "executed_mask" not in baseline["forward_inputs"]
    assert baseline["rewards"][1, 0, 2] == -1


def test_rollout_epoch_boundaries_and_explicit_execution():
    # Two independent epochs, two chunks per epoch. No mask may leak across epochs.
    dones = torch.zeros(6, 1, 3, dtype=torch.bool)
    dones[1, 0, 0] = True
    dones[5, 0, 2] = True
    explicit = torch.ones(4, 1, 3, dtype=torch.bool)
    explicit[2, 0, 2] = False
    raw = {
        "dones": dones,
        "rewards": torch.ones(4, 1, 3),
        "forward_inputs": {"executed_mask": explicit},
    }
    batch = EmbodiedFPOActor._reshape_rollout_for_advantages(
        raw, _spec(rollout_epoch=2)
    )
    expected = torch.tensor(
        [[[1, 0, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 1]]], dtype=torch.bool
    )
    assert torch.equal(batch["forward_inputs"]["executed_mask"], expected)
    torch.testing.assert_close(batch["rewards"], expected.float())
    reset = EmbodiedFPOActor._reshape_rollout_for_advantages(
        raw, _spec(rollout_epoch=2, auto_reset=True)
    )
    assert reset["rewards"][1, 0].sum() == 3
    assert reset["rewards"][0, 1].sum() == 2


def test_pi05_master_accumulates_across_resume(monkeypatch):
    """A gradient below one BF16 rounding threshold survives checkpoint restore."""
    monkeypatch.setenv("PI05_LIBERO_PATH", "/test/pi05")
    with initialize_config_dir(version_base="1.1", config_dir=str(CONF)):
        cfg = compose(config_name="libero_spatial_fpo_openpi_pi05")
    actor = validate_fsdp_cfg(cfg.actor)
    assert actor.optim.streamed_adamw and not actor.optim.get(
        "use_fp32_master_params", False
    )
    assert cfg.algorithm.reward_type == "chunk_level"
    assert (cfg.algorithm.gamma, cfg.algorithm.gae_lambda) == (0.99, 0.95)

    def optimizer(param, streamed):
        return build_adamw(
            [
                {
                    "params": [param],
                    "lr": actor.optim.lr,
                    "betas": (actor.optim.adam_beta1, actor.optim.adam_beta2),
                }
            ],
            eps=actor.optim.adam_eps,
            weight_decay=0.0,
            streamed_adamw=streamed,
        )

    start = torch.full((8,), 0.015625, dtype=torch.bfloat16)
    param = torch.nn.Parameter(start.clone())
    native = torch.nn.Parameter(start.clone())
    reference = torch.nn.Parameter(start.float())
    opt = optimizer(param, actor.optim.streamed_adamw)
    plain = optimizer(native, False)
    ref = optimizer(reference, False)
    assert isinstance(opt, StreamedAdamW)
    for step in range(10):
        for p, optim in ((param, opt), (native, plain), (reference, ref)):
            p.grad = torch.ones_like(p)
            optim.step()
        master = opt.state[param]["fp32_master_param"]
        assert master.dtype == torch.float32
        torch.testing.assert_close(master, reference.detach(), rtol=0, atol=1e-8)
        assert torch.equal(param, master.bfloat16())
        if step == 2:
            assert torch.equal(param, start) and not torch.equal(master, start.float())
            state = copy.deepcopy(opt.state_dict())
            param = torch.nn.Parameter(param.detach().clone())
            opt = optimizer(param, True)
            opt.load_state_dict(state)
    assert torch.equal(native, start) and not torch.equal(param, start)


def test_versions():
    batch = {"advantages": torch.ones(2, 1), "versions": torch.tensor([[3], [3]])}
    check_versions(batch, 3)
    batch["versions"][0] = 2
    with pytest.raises(ValueError, match="rollout version"):
        check_versions(batch, 3)


def test_grouping():
    cfg = FPOConfig(n_samples_per_action=4)
    old = torch.tensor([[2.0, 1.0, 2.0, 1.0]])
    new = old.flip(1)
    adv = torch.ones(1)
    for group in (1, 2, 4):
        _, log = surrogate(old, new, adv, dataclasses.replace(cfg, mc_group_size=group))
        torch.testing.assert_close(log, (old - new).reshape(1, -1, group).mean(-1))
    with pytest.raises(ValueError, match="divide"):
        dataclasses.replace(cfg, mc_group_size=3)


@pytest.mark.parametrize("mode", ["aspo", "ppo", "spo"])
def test_sign_and_mc_one(mode):
    cfg = FPOConfig(n_samples_per_action=1, trust_region_mode=mode)
    old = torch.ones(3, 1, requires_grad=True)
    new = torch.ones(3, 1, requires_grad=True)
    adv = torch.tensor([1.0, -1.0, 0.0])
    obj, log = surrogate(old, new, adv, cfg)
    assert torch.equal(log, torch.zeros_like(log))
    obj.sum().backward()
    torch.testing.assert_close(new.grad[:, 0], adv)
    assert old.grad is None


def test_masks_and_huber():
    cfg = FPOConfig(
        n_samples_per_action=1,
        cfm_action_reduction="mean",
        huber_delta=0.5,
        cfm_loss_clamp=1.0,
        clamp_old_only=True,
    )
    v = torch.tensor([[[[2.0, 100.0], [2.0, 100.0], [50.0, 50.0]]]], requires_grad=True)
    args = (
        v,
        torch.zeros_like(v),
        torch.tensor([[True, True, False]]),
        torch.tensor([[True, False]]),
        cfg,
    )
    assert cfm_loss(*args, old=True).item() == 2
    loss = cfm_loss(*args, old=False)
    assert loss.item() == 3.5
    loss.backward()
    torch.testing.assert_close(
        v.grad, torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]]])
    )


@pytest.mark.parametrize("mode,expected", [("hard", 0.0), ("straight_through", 1.0)])
def test_clamp(mode, expected):
    x = torch.tensor([20.0, -11.0], requires_grad=True)
    y = clamp(x, None, 10.0, mode)
    torch.testing.assert_close(y, torch.tensor([10.0, -11.0]))
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([expected, 1.0]))


def test_replay_and_accumulation():
    torch.manual_seed(18)
    cfg = FPOConfig(n_samples_per_action=4)
    params = OmegaConf.load(CONF / "model/fpo_policy.yaml")
    model = FlowMLPPolicy(params)
    obs = {"states": torch.randn(8, 42)}
    actions, result = model.predict_action_batch(obs)
    inputs = result["forward_inputs"]
    assert result["prev_logprobs"] is None and actions.shape == (8, 1, 8)
    assert (
        "fpo" not in model.predict_action_batch(obs, mode="eval")[1]["forward_inputs"]
    )
    mc = prepare_targets(
        model, inputs, cfg, steps=1, dims=8, generator=torch.Generator().manual_seed(3)
    )
    frozen = mc["old"].clone()
    assert not frozen.requires_grad and frozen.mean() > 0
    returns = torch.randn(8, 1)
    adv = torch.randn(8)
    weights = torch.tensor([1.0, 0.5, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0])

    def backward(rows):
        new, values = evaluate_cfm(
            model,
            {k: v[rows] for k, v in inputs.items()},
            {k: v[rows] for k, v in mc.items()},
            cfg,
            old=False,
            compute_values=True,
        )
        loss, _ = get_policy_loss("fpo_actor_critic")(
            old=mc["old"][rows],
            new=new,
            config=cfg,
            values=values,
            returns=returns[rows],
            advantages=adv[rows],
            weights=weights[rows],
            value_loss_coef=1.0,
        )
        (loss * len(rows) / 8).backward()
        return new

    rows = torch.arange(8)
    opt = torch.optim.Adam(model.parameters(), lr=0.0001)
    torch.testing.assert_close(backward(rows), frozen)
    grads = [p.grad.clone() for p in model.parameters()]
    opt.zero_grad()
    for chunk in rows.split(3):
        backward(chunk)
    for ref, p in zip(grads, model.parameters(), strict=True):
        torch.testing.assert_close(p.grad, ref, atol=1e-6, rtol=1e-5)
    opt.step()
    opt.zero_grad()
    assert not torch.equal(backward(rows), frozen)
    assert torch.equal(mc["old"], frozen)


@pytest.mark.parametrize("eval_only", [False, True])
def test_libero_fpo_plan(tmp_path, monkeypatch, eval_only):
    from examples.embodiment.run_fpo_suites import PLAN, plan_runs
    from rlinf.config import validate_eval_env_cfg, validate_only_eval_rollout_model
    from rlinf.utils.runner_utils import check_progress

    monkeypatch.setenv("EMBODIED_PATH", str(CONF.parent))
    monkeypatch.setenv("PI05_LIBERO_PATH", str(tmp_path))
    stats = tmp_path / "physical-intelligence/libero/norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.touch()
    plan = OmegaConf.load(PLAN)
    if eval_only:
        for name, item in plan.suites.items():
            ckpt = tmp_path / name / "actor/model_state_dict/full_weights.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.touch()
            item.checkpoint = str(tmp_path / name)
    jobs = plan_runs(
        plan, tmp_path, [] if eval_only else ["runner.max_epochs=3"], eval_only
    )
    assert [j[0] for j in jobs] == ["spatial", "object", "goal", "long"]
    targets = [
        ("libero_spatial", 240),
        ("libero_object", 240),
        ("libero_goal", 320),
        ("libero_10", 480),
    ]
    for (name, cmd, step), (suite, horizon) in zip(jobs, targets, strict=True):
        folder = CONF.parents[2] / "evaluations/libero" if eval_only else CONF
        with initialize_config_dir(version_base="1.1", config_dir=str(folder)):
            cfg = compose(config_name=cmd[3], overrides=cmd[4:])
        assert cfg.runner.logger.log_path == str(tmp_path / name)
        assert cfg.env.eval.task_suite_name == suite
        assert (
            cfg.env.eval.max_episode_steps
            == cfg.env.eval.max_steps_per_rollout_epoch
            == horizon
        )
        assert cfg.env.eval.total_num_envs * cfg.env.eval.rollout_epoch >= 500
        assert validate_eval_env_cfg(cfg, 4, 1, 5) == 16
        if eval_only:
            assert step == 0 and cfg.runner.only_eval
            validate_only_eval_rollout_model(cfg.rollout.model)
            assert cfg.rollout.model.openpi_data.norm_stats_path == str(stats)
            assert cfg.rollout.model.model_path == str(
                tmp_path / name / "actor/model_state_dict/full_weights.pt"
            )
            assert (
                cfg.rollout.model.num_steps == cfg.rollout.model.num_action_chunks == 5
            )
        else:
            assert step == 2 and cfg.runner.max_epochs == 3
            assert check_progress(
                3, 3, cfg.runner.val_check_interval, cfg.runner.save_interval, 1.0
            )[0]
            assert cfg.actor.model.model_path == str(tmp_path)
            assert (
                cfg.env.train.task_suite_name == suite
                and cfg.env.train.reward_coef == 1.0
            )
            assert (
                cfg.env.train.max_episode_steps
                == cfg.env.train.max_steps_per_rollout_epoch
                == horizon
            )
            assert (cfg.env.train.total_num_envs * horizon) % (
                cfg.actor.global_batch_size * cfg.actor.model.num_action_chunks
            ) == 0


def test_libero_fpo_summary(tmp_path):
    from examples.embodiment.run_fpo_suites import read_result, write_results
    from rlinf.utils.metric_logger import _TensorboardLogger

    writer = _TensorboardLogger(str(tmp_path / "tensorboard"))
    writer.log({"eval/success_once": 0.98, "eval/num_trajectories": 500}, 0)
    writer.log({"eval/success_once": 0.9, "eval/num_trajectories": 64}, 1)
    writer.log(
        {
            "eval/success_once": 0.8,
            "eval/num_trajectories": 500,
            "env/success_once": 0.95,
        },
        2,
    )
    writer.finish()
    with pytest.raises(ValueError, match="trials"):
        read_result(tmp_path, 1)
    with pytest.raises(ValueError, match="step 3"):
        read_result(tmp_path, 3)
    scores = {"spatial": read_result(tmp_path, 2)}
    assert scores["spatial"] == pytest.approx(0.8)
    write_results(tmp_path, scores)
    assert "80.0% | — | — | — | —" in (tmp_path / "results.md").read_text()
    scores.update(object=0.9, goal=0.7, long=0.6)
    write_results(tmp_path, scores)
    assert (
        "80.0% | 90.0% | 70.0% | 60.0% | 75.00%"
        in (tmp_path / "results.md").read_text()
    )
