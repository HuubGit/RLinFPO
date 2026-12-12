# RLinFPO

[English](README.md) · [训练配置](examples/embodiment/config/libero_spatial_fpo_openpi_pi05.yaml) · [迁移与排错](fpo/START_HERE.md) · [许可证](LICENSE)

RLinFPO 基于 [RLinf](https://github.com/RLinf/RLinf)，参考 [fpo-control](https://github.com/amazon-far/fpo-control) 实现 FPO++，用于在 LIBERO-Spatial 上微调 π₀.₅。

## 配置环境

以下示例使用 4 张 NVIDIA GPU。请准备已安装 NVIDIA 驱动、CUDA、EGL 和 [uv](https://docs.astral.sh/uv/) 的 Linux x86-64 服务器。安装脚本会创建 `.venv-pi05`，并下载 LIBERO 资源和分词器。

```bash
git clone https://github.com/HuubGit/RLinFPO.git
cd RLinFPO
bash fpo/setup.sh pi05
```

下载 [SFT 权重](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-SFT) 和归一化统计。已有权重时，只需将 `PI05_LIBERO_PATH` 设为本地权重目录。新终端需重新设置此变量。

```bash
export PI05_LIBERO_PATH="$HOME/checkpoints/RLinf-Pi05-LIBERO-SFT"
uvx --from huggingface-hub hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir "$PI05_LIBERO_PATH"
```

## 四卡训练

先训练 2 步，验证配置。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash fpo/train.sh pi05 runner.max_steps=2 runner.val_check_interval=-1 \
  runner.save_interval=-1 env.train.total_num_envs=8 \
  env.train.max_steps_per_rollout_epoch=20 actor.global_batch_size=16
```

检查 `logs/` 下的日志，确认进度达到 `Global Step: 2/2`，且 `fpo/actor_loss` 和 `critic/value_loss` 均为有限值。在同一终端按默认配置启动正式训练。


正式训练
```bash
export PI05_LIBERO_PATH="$HOME/checkpoints/RLinf-Pi05-LIBERO-SFT"
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash fpo/train.sh pi05
```

## 调整批量大小

| 命令行参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `actor.micro_batch_size` | 4 | 每张卡一次前向计算的动作块数 |
| `actor.global_batch_size` | 256 | 所有卡每次更新合计使用的动作块数 |
| `env.train.total_num_envs` | 64 | 并行训练环境数 |
| `algorithm.fpo.n_samples_per_action` | 8 | 每个动作块的蒙特卡洛采样次数 |

显存不足时，先将每卡微批从 4 降到 2，保持全局批量 256 不变。全局批量必须是“每卡微批 × Actor 卡数”的整数倍，每轮采集的动作块数也必须是全局批量的整数倍。

```bash
bash fpo/train.sh pi05 actor.micro_batch_size=2 actor.global_batch_size=256
```
