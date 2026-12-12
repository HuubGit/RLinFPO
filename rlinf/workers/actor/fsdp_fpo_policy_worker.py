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

"""On-policy flow matching using the synchronous embodied actor loop."""

import torch

from rlinf.algorithms.fpo.core import FPOConfig
from rlinf.algorithms.fpo.replay import check_versions, evaluate_cfm, prepare_targets
from rlinf.algorithms.registry import get_policy_loss
from rlinf.envs.layout import EnvSpec
from rlinf.utils.nested_dict_process import put_tensor_device, select_nested_rows
from rlinf.utils.utils import compute_trajectory_loss_mask
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor


class EmbodiedFPOActor(EmbodiedFSDPActor):
    """Hold noise, times and immutable CFM scores on this actor until the next rollout."""

    @classmethod
    def _reshape_rollout_for_advantages(cls, batch: dict, spec: EnvSpec) -> dict:
        """Keep the terminal action, masking its successors before reward aggregation."""
        batch = super()._reshape_rollout_for_advantages(batch, spec)
        inputs = batch["forward_inputs"]
        executed = inputs.get("executed_mask")
        # Auto-reset rollouts can contain another episode after a done.
        if spec.has_loss_mask:
            prefix, _ = compute_trajectory_loss_mask(batch["dones"], "action_level")
            executed = prefix if executed is None else prefix & executed
        if executed is not None:
            inputs["executed_mask"] = executed
            batch["rewards"] = batch["rewards"].masked_fill(~executed, 0.0)
        return batch

    @torch.no_grad()
    def _prepare_training_batch(self, metrics: dict[str, list[float]]) -> None:
        self.fpo = FPOConfig(**self.cfg.algorithm.fpo)
        # Disable dropout in both passes while retaining gradients during optimization.
        self.model.eval()
        generator = torch.Generator(device=self.device)
        generator.manual_seed(
            self.cfg.actor.seed + self.version * self._world_size + self._rank
        )
        for pool in self.rollout_batches:
            check_versions(pool, self.version)
        for pool, env_name in zip(
            self.rollout_batches, self._pool_env_names, strict=True
        ):
            parts = []
            for start in range(
                0, len(pool["advantages"]), self.cfg.actor.micro_batch_size
            ):
                rows = slice(start, start + self.cfg.actor.micro_batch_size)
                inputs = put_tensor_device(
                    select_nested_rows(pool["forward_inputs"], rows), self.device
                )
                with self.amp_context:
                    mc = prepare_targets(
                        self.model,
                        inputs,
                        self.fpo,
                        steps=self.cfg.actor.model.num_action_chunks,
                        dims=self.cfg.actor.model.action_dim,
                        generator=generator,
                        env_name=env_name,
                    )
                parts.append(put_tensor_device(mc, "cpu", detach=True))
            pool["fpo"] = {
                key: torch.cat([part[key] for part in parts]) for key in parts[0]
            }

    def _forward_loss(
        self, micro_batch: dict, env_name: str | None
    ) -> tuple[torch.Tensor, dict]:
        cfg = self.cfg.algorithm
        mc = micro_batch["fpo"]
        with self.amp_context:
            new, values = evaluate_cfm(
                self.model,
                micro_batch["forward_inputs"],
                mc,
                self.fpo,
                old=False,
                compute_values=cfg.adv_type == "gae",
                env_name=env_name,
            )
        valid = (
            micro_batch["loss_mask"].reshape(-1).bool()
            & mc["active"].any(-1)
            & mc["axes"].any(-1)
        )
        scale = micro_batch["loss_mask_ratio"].reshape(-1)
        weights = valid.float() / torch.where(valid, scale, 1.0)
        loss, metrics = get_policy_loss(cfg.loss_type)(
            old=mc["old"],
            new=new,
            advantages=micro_batch["advantages"],
            weights=weights,
            config=self.fpo,
            values=values,
            returns=micro_batch.get("returns"),
            value_loss_coef=cfg.value_loss_coef,
            critic_warmup=self.optimizer_steps < self.critic_warmup_steps,
        )
        return loss, {key: value.detach().item() for key, value in metrics.items()}
