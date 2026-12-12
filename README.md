# RLinFPO

[简体中文](README.zh-CN.md) · [Training config](examples/embodiment/config/libero_spatial_fpo_openpi_pi05.yaml) · [Troubleshooting (中文)](fpo/START_HERE.md) · [License](LICENSE)

Fine-tune π₀.₅ on LIBERO-Spatial with FPO++. Built on [RLinf](https://github.com/RLinf/RLinf) using the [fpo-control](https://github.com/amazon-far/fpo-control) objectives.

## Set Up the Environment

Use a Linux x86-64 server with four NVIDIA GPUs, CUDA, EGL and [uv](https://docs.astral.sh/uv/). The installer creates `.venv-pi05` and downloads LIBERO assets and the tokenizer.

```bash
git clone https://github.com/HuubGit/RLinFPO.git
cd RLinFPO
bash fpo/setup.sh pi05
```

Download the [SFT checkpoint](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-SFT) and normalization statistics. If you already have them, only export `PI05_LIBERO_PATH` with your local directory. Set it in each new shell.

```bash
export PI05_LIBERO_PATH="$HOME/checkpoints/RLinf-Pi05-LIBERO-SFT"
uvx --from huggingface-hub hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir "$PI05_LIBERO_PATH"
```

## Train on Four GPUs

Run two training steps to check the setup.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash fpo/train.sh pi05 runner.max_steps=2 runner.val_check_interval=-1 \
  runner.save_interval=-1 env.train.total_num_envs=8 \
  env.train.max_steps_per_rollout_epoch=20 actor.global_batch_size=16
```

Look for `Global Step: 2/2` and finite `fpo/actor_loss` and `critic/value_loss` in `logs/`. Run the default training schedule in the same shell.

```bash
bash fpo/train.sh pi05
```

## Adjust Batch Size

| Override | Default | Meaning |
| --- | ---: | --- |
| `actor.micro_batch_size` | 4 | Action chunks per GPU per forward pass |
| `actor.global_batch_size` | 256 | Action chunks across all GPUs per optimizer step |
| `env.train.total_num_envs` | 64 | Parallel training environments |
| `algorithm.fpo.n_samples_per_action` | 8 | Monte Carlo draws per chunk |

To save GPU memory, halve the micro batch while keeping the global batch at 256. The global batch must be divisible by `micro_batch_size × actor GPU count` and must divide the number of chunks collected per rollout.

```bash
bash fpo/train.sh pi05 actor.micro_batch_size=2 actor.global_batch_size=256
```
