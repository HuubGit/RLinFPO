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

"""Run the four LIBERO suites in separate RLinf processes and collect final scores."""

import argparse
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = HERE / "config/benchmark/libero_all_fpo_openpi_pi05.yaml"
SUITES = {
    "spatial": "libero_spatial",
    "object": "libero_object",
    "goal": "libero_goal",
    "long": "libero_10",
}
TRIALS = 500


def _checkpoint(value: str | None, name: str) -> Path:
    if not value:
        raise ValueError(
            f"Set suites.{name}.checkpoint in the benchmark YAML for --eval-only"
        )
    path = Path(value).expanduser().resolve()
    if path.is_file() and path.suffix == ".pt":
        return path
    for rel in (
        "actor/model_state_dict/full_weights.pt",
        "model_state_dict/full_weights.pt",
        "full_weights.pt",
    ):
        if (path / rel).is_file():
            return path / rel
    raise FileNotFoundError(f"No full_weights.pt found for {name} in {path}")


def _eval_overrides(cfg: DictConfig, checkpoint: Path, stats: Path) -> list[str]:
    env = cfg.env.eval
    return [
        f"env.eval.task_suite_name={env.task_suite_name}",
        f"env.eval.max_episode_steps={env.max_episode_steps}",
        f"env.eval.max_steps_per_rollout_epoch={env.max_episode_steps}",
        "env.eval.video_cfg.save_video=false",
        f"rollout.model.model_path='{checkpoint}'",
        f"+rollout.model.openpi_data.norm_stats_path='{stats}'",
        f"rollout.model.num_action_chunks={cfg.actor.model.num_action_chunks}",
        f"rollout.model.num_steps={cfg.actor.model.num_steps}",
        "rollout.model.openpi.torch_compile=false",
        f"runner.logger.experiment_name={cfg.runner.logger.experiment_name}_eval",
    ]


def plan_runs(
    plan: DictConfig, root: Path, overrides: list[str], eval_only: bool
) -> list[tuple[str, list[str], int]]:
    """Compose every job before allocating GPUs. The returned step is zero-based."""
    if set(plan.suites) != set(SUITES):
        raise ValueError(f"Expected exactly {list(SUITES)}, got {list(plan.suites)}")
    jobs = []
    if plan.eval_envs < 1 or plan.eval_rounds < 1:
        raise ValueError("Expected positive eval_envs and eval_rounds")
    for name, suite in SUITES.items():
        item = plan.suites[name]
        config = item.config
        args = [
            f"env.eval.total_num_envs={plan.eval_envs}",
            f"env.eval.rollout_epoch={plan.eval_rounds}",
            "env.eval.use_ordered_reset_state_ids=true",
        ]
        with initialize_config_dir(config_dir=str(HERE / "config"), version_base="1.1"):
            train_args = [] if eval_only else [*plan.train_overrides, *args, *overrides]
            cfg = compose(config_name=config, overrides=train_args)
        if (
            cfg.env.train.task_suite_name != suite
            or cfg.env.eval.task_suite_name != suite
        ):
            raise ValueError(f"{config} must train and evaluate {suite}")
        if eval_only:
            checkpoint = _checkpoint(item.checkpoint, name)
            stats = (
                Path(os.environ["PI05_LIBERO_PATH"])
                / "physical-intelligence/libero/norm_stats.json"
            )
            if not stats.is_file():
                raise FileNotFoundError(stats)
            script = ROOT / "evaluations/eval_embodied_agent.py"
            config = "libero_spatial_openpi_pi05_eval"
            args = [*_eval_overrides(cfg, checkpoint, stats), *args, *overrides]
            with initialize_config_dir(
                config_dir=str(script.parent / "libero"), version_base="1.1"
            ):
                cfg = compose(config_name=config, overrides=args)
            final_step = 0
        else:
            script = HERE / "train_embodied_agent.py"
            args = train_args
            run = cfg.runner
            if (
                run.resume_dir
                or run.ckpt_path
                or run.only_eval
                or run.val_check_interval <= 0
            ):
                raise ValueError(
                    "Use fresh training with validation enabled, or use --eval-only"
                )
            if run.save_interval > 0 and run.save_interval % run.val_check_interval:
                raise ValueError(
                    "save_interval must be divisible by val_check_interval"
                )
            steps = (
                run.max_epochs
                if run.max_steps < 0
                else min(run.max_epochs, run.max_steps)
            )
            if steps < 1:
                raise ValueError("Expected at least one training step")
            final_step = steps - 1
            train = cfg.env.train
            batch = cfg.actor.global_batch_size
            width = cfg.actor.model.num_action_chunks
            if (
                batch <= 0
                or width <= 0
                or train.max_steps_per_rollout_epoch % width
                or (
                    train.total_num_envs
                    * train.rollout_epoch
                    * train.max_steps_per_rollout_epoch
                    // width
                )
                % batch
            ):
                raise ValueError(
                    f"{name} rollout must contain whole action chunks and global batches"
                )
        env = cfg.env.eval
        width = (
            cfg.rollout.model.num_action_chunks
            if eval_only
            else cfg.actor.model.num_action_chunks
        )
        if env.max_steps_per_rollout_epoch % width or env.max_episode_steps % width:
            raise ValueError(
                f"{name} evaluation horizons must be multiples of the execution length {width}"
            )
        if (
            env.task_suite_name != suite
            or not env.is_eval
            or not env.auto_reset
            or not env.ignore_terminations
            or not env.use_fixed_reset_state_ids
            or env.group_size != 1
            or env.get("specific_reset_id") is not None
            or env.get("task_id_filter") is not None
        ):
            raise ValueError(
                f"Expected standard ordered evaluation of the whole {suite} suite"
            )
        if (
            env.total_num_envs * env.rollout_epoch * env.max_steps_per_rollout_epoch
            < TRIALS * env.max_episode_steps
        ):
            raise ValueError(
                f"{name} needs evaluation capacity for at least {TRIALS} episodes"
            )
        if "tensorboard" not in (cfg.runner.logger.logger_backends or []):
            raise ValueError("Keep tensorboard enabled to aggregate LIBERO results")
        cmd = [
            sys.executable,
            str(script),
            "--config-name",
            config,
            *args,
            f"runner.logger.log_path='{root / name}'",
        ]
        jobs.append((name, cmd, final_step))
    return jobs


def read_result(directory: Path, step: int) -> float:
    """Only accept the final evaluation with all 500 task and initial-state pairs."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = directory / "tensorboard"
    if (events / "all").is_dir():
        events = events / "all"
    acc = EventAccumulator(str(events), size_guidance={"scalars": 0}).Reload()

    def metric(key: str) -> float:
        points = [event.value for event in acc.Scalars(key) if event.step == step]
        if len(points) != 1:
            raise ValueError(
                f"Expected one {key} at step {step} in {directory}, got {len(points)}"
            )
        return points[0]

    count = metric("eval/num_trajectories")
    rate = metric("eval/success_once")
    if count != TRIALS or not 0 <= rate <= 1:
        raise ValueError(
            f"Invalid final evaluation in {directory}: {count} trials, success_once={rate}"
        )
    return rate


def write_results(root: Path, scores: dict[str, float]) -> None:
    """Write a partial row after each job, with the unweighted mean only when complete."""
    cells = ["—" if key not in scores else f"{scores[key]:.1%}" for key in SUITES]
    cells.append(f"{mean(scores.values()):.2%}" if set(scores) == set(SUITES) else "—")
    table = (
        "| Method | Spatial | Object | Goal | Long | Average |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "| π₀.₅ SFT (RLinf few-shot) | 84.6% | 95.4% | 84.6% | 43.9% | 77.1% |\n"
        "| π₀.₅ + GRPO (RLinf) | 97.4% | 99.8% | 91.2% | 77.6% | 91.5% |\n"
        "| π₀.₅ + PPO (RLinf) | 99.6% | 100% | 98.8% | 93.0% | 97.9% |\n"
        "| π₀.₅ + FPO++ | " + " | ".join(cells) + " |\n\n"
        "The first three rows are published RLinf reference results. "
        "Only the FPO++ row uses this run's eval/success_once (500 trials per suite).\n"
    )
    (root / "results.md").write_text(table, encoding="utf-8")
    print(table, flush=True)


def main() -> None:
    """Run one child at a time so suites never share Ray workers or model state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("overrides", nargs="*")
    options = parser.parse_args()
    os.environ["EMBODIED_PATH"] = str(HERE)
    root = (
        ROOT
        / "logs"
        / ("libero_all_fpo_" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    )
    if not options.dry_run or options.eval_only:
        base = os.environ.get("PI05_LIBERO_PATH")
        if not base or not Path(base).expanduser().is_dir():
            parser.error("Set PI05_LIBERO_PATH to the original LIBERO SFT directory")
        os.environ["PI05_LIBERO_PATH"] = str(Path(base).expanduser().resolve())
    plan = OmegaConf.load(options.plan)
    jobs = plan_runs(plan, root, options.overrides, options.eval_only)
    if options.dry_run:
        for _, cmd, _ in jobs:
            print(shlex.join(cmd))
        return
    root.mkdir(parents=True)
    print(f"Results: {root / 'results.md'}", flush=True)
    scores = {}
    for name, cmd, step in jobs:
        directory = root / name
        directory.mkdir()
        print(f"Running {name}, see {directory / 'run.log'}", flush=True)
        with (directory / "run.log").open("w") as log:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(
                cmd, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
        scores[name] = read_result(directory, step)
        write_results(root, scores)


if __name__ == "__main__":
    main()
