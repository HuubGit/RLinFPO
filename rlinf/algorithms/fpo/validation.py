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

"""Validate the synchronous FPO contract before launching workers."""

from omegaconf import DictConfig

from .core import FPOConfig


def validate_fpo(cfg: DictConfig) -> None:
    """Reject paths that would recompute targets with different policies."""
    algo, model = cfg.algorithm, cfg.actor.model
    FPOConfig(**algo.fpo)
    if (
        cfg.runner.get("weight_sync_interval", 1) != 1
        or cfg.runner.get("use_training_pipeline", False)
        or cfg.runner.get("enable_decoupled_mode", False)
    ):
        raise ValueError(
            "FPO requires synchronous training and runner.weight_sync_interval=1"
        )
    if (
        cfg.actor.training_backend != "fsdp"
        or cfg.rollout.rollout_backend != "huggingface"
        or not cfg.rollout.get("collect_prev_infos", True)
    ):
        raise ValueError(
            "FPO requires the FSDP actor and Hugging Face rollout with collect_prev_infos=True"
        )
    if any(
        algo.get(name, False)
        for name in (
            "importance_sampling_fix",
            "recompute_logprobs",
            "entropy_bonus",
            "kl_beta",
            "log_entropy_metrics",
        )
    ) or cfg.actor.get("enable_sft_co_train", False):
        raise ValueError(
            "FPO uses paired CFM scores and does not support logprob corrections, entropy, KL or co-training"
        )
    critic = algo.loss_type == "fpo_actor_critic"
    expected = "gae" if critic else "grpo"
    if algo.adv_type != expected or bool(model.add_value_head) != critic:
        raise ValueError(
            f"{algo.loss_type} requires adv_type={expected} and add_value_head={critic}"
        )
    if not critic and (
        algo.group_size < 2 or cfg.env.train.group_size != algo.group_size
    ):
        raise ValueError("FPO GRPO needs matching env and algorithm group sizes >=2")
    if model.num_steps < 1 or algo.update_epoch < 1 or algo.value_loss_coef < 0:
        raise ValueError(
            "FPO needs positive ODE steps and epochs, and nonnegative value_loss_coef"
        )
    if critic and not cfg.rollout.get("collect_final_values", True):
        raise ValueError("GAE needs the terminal bootstrap value from rollout")
    if model.model_type == "fpo_policy":
        if model.num_action_chunks != 1:
            raise ValueError("FlowMLPPolicy expects one action per decision")
    elif model.model_type == "openpi":
        opts = model.openpi
        if (
            opts.noise_method != "flow_ode"
            or opts.noise_level != 0
            or (critic and not opts.value_after_vlm)
        ):
            raise ValueError(
                "FPO requires flow_ode, zero SDE noise and a prefix critic if enabled"
            )
        if (
            opts.get("rl_mode") != "fpo"
            or opts.task != "rl"
            or algo.reward_type != "chunk_level"
        ):
            raise ValueError(
                "Expected OpenPI task=rl, rl_mode=fpo and chunk_level rewards"
            )
        if (
            opts.action_chunk != model.num_action_chunks
            or opts.action_env_dim != model.action_dim
        ):
            raise ValueError(
                "OpenPI execution horizon and action width must match the configured environment"
            )
    else:
        raise ValueError(f"Expected fpo_policy or openpi, got {model.model_type}")
