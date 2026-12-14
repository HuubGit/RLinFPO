# RLinFPO 训练与迁移

本仓库保留 RLinf 的 Python 包名和分布式入口。开发基线是 RLinf 的 b5527871e8c46c2e1b8331d6aa2a7563f3bffe91。算法按 fpo-control 的 8f460e4415a2a6debfbeb689093f5e36140bd178 实现。训练无需两个源仓库，也不依赖本机绝对路径。仅官方实现对照脚本需要可信的 fpo-control 源码。

## 开发机

在仓库根目录使用 Linux x86_64 和 uv。开发环境与 PickCube 使用 Python 3.12、PyTorch 2.9 和 CUDA 12.8 运行库。安装脚本将依赖放在仓库下被 Git 忽略的独立环境内。不要复制虚拟环境到集群。

~~~bash
bash fpo/setup.sh dev
source .venv-check/bin/activate
python tests/parity_tests/fpo_reference.py ../fpo-control
OMP_NUM_THREADS=2 python tests/parity_tests/fpo_bandit.py
python tests/parity_tests/fpo_pi05.py --full
~~~

第一条命令会校验依赖并运行单元测试。对照脚本会执行所指定仓库里的部分 Python 代码，只使用可信来源。Bandit 的奖励在两个位置附近较高。脚本比较训练前后同一组初始噪声下的平均奖励，并报告落在两侧且奖励高于 0.5 的样本占比。

最后一条需要 GPU，使用随机初始化的 Gemma 2B、300M 动作专家和 SigLIP，合成视觉输入与简化解码器。它会比较重算的 CFM 和价值、检查前缀冻结、执行掩码及反向梯度。不带 --full 时使用小型 Gemma。两种检查都不加载外部权重。合成检查采用 50 步预测，刻意覆盖较长的未执行区间。

## 从零训练 PickCube

GPU 需要可用的 NVIDIA Vulkan 驱动。先运行两轮短测试，再运行默认实验。

~~~bash
bash fpo/setup.sh pickcube
bash fpo/train.sh pickcube runner.max_epochs=2 runner.max_steps=2 \
  runner.val_check_interval=-1 runner.save_interval=-1 \
  env.train.total_num_envs=8 env.train.max_steps_per_rollout_epoch=8 \
  actor.micro_batch_size=8 actor.global_batch_size=32 \
  algorithm.update_epoch=2 algorithm.fpo.n_samples_per_action=4
bash fpo/train.sh pickcube
~~~

默认配置在 examples/embodiment/config/maniskill_fpo_mlp.yaml。Panda 使用 42 维状态与 8 维关节动作。采样从标准正态开始，用 Euler 从 t=1 积分至 t=0。环境指令限制在 [-1,1]，训练重放保留限制前的动作。默认评估从零噪声开始。

## 在 H20 上运行 π₀.₅ 和 LIBERO-Spatial

在具备 NVIDIA 驱动、EGL、MuJoCo 运行库与编译工具的训练镜像中运行。准备好可访问 PyPI、Hugging Face 的环境或相应的镜像。训练节点使用相同的代码、Python 环境和权重路径。

~~~bash
bash fpo/setup.sh pi05
source .venv-pi05/bin/activate
export PI05_LIBERO_PATH=/shared/checkpoints/RLinf-Pi05-LIBERO-SFT
hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir "$PI05_LIBERO_PATH"
bash fpo/train.sh pi05 runner.max_steps=2 runner.val_check_interval=-1 \
  runner.save_interval=-1 env.train.total_num_envs=8 \
  env.train.max_steps_per_rollout_epoch=20 actor.global_batch_size=32
bash fpo/train.sh pi05
~~~

将示例路径换成实际共享目录。已有完整权重时跳过 hf download。保留权重、归一化统计与资产的目录结构。安装脚本调用上游 requirements/install.sh 的 openpi 和 libero 配方，使用独立的 Python 3.11.14 环境，跳过 root 和 flash-attn 安装。此配方会下载模拟器资产与分词器，不会下载模型权重。需要指定 CUDA 兼容栈时可用 bash fpo/setup.sh pi05 --torch 2.9.0。首次成功验证后可在集群保存 uv pip freeze --python .venv-pi05/bin/python 的结果以及训练镜像版本，保留上游安装步骤中的补丁与资产处理。

默认单节点使用所有可见 GPU。π₀.₅ 的 Actor 与 Rollout 模型常驻 GPU。FSDP1 使用 NO_SHARD，每卡保留完整参数，梯度在卡间同步。每卡微批为 8，四卡正式训练的全局批量为 256，每次更新累积 8 个微批。上述短测的全局批量为 32，适用于 1、2、4 卡。使用 8 卡短测时加上 actor.micro_batch_size=4。K 仍为 8。显存紧张时可以通过命令行覆盖 actor.micro_batch_size=2。

在启动 Ray 前执行 bash fpo/check_cpu.sh 6，采样当前容器的 CPU 配额、限流和占用最高的进程。进程占用按等效逻辑核数显示。检查只读取系统计数，不调整其他进程。若持续限流，先核对占用较高的进程，再决定是否启动训练。

并行环境数要能被环境进程数整除。全局 batch 要能被每卡微批大小与 Actor 卡数的乘积整除。每轮决策数为并行环境数乘每轮环境步数，再除以执行步数，应该是全局 batch 的整数倍。多节点按 RLinf 的 Ray 启动方式设置每台节点的 RLINF_NODE_RANK，启动同一个 Ray 集群后，仅在头节点执行 NODES=节点数 bash fpo/train.sh pi05。

默认配置在 examples/embodiment/config/libero_spatial_fpo_openpi_pi05.yaml。当前 pi05_libero 数据配置预测 10 步，模型保留完整预测动作，默认执行前 5 步，按 LIBERO 前 7 个有效动作坐标计分。每批前缀只编码一次，各次重新加噪复用该前缀。训练更新动作专家和前缀价值头。RLinf 按动作块累加奖励，每个决策应用一次 gamma 和 lambda。该折扣约定与 fpo-control 的逐环境步 GAE 有差异。机械臂配置借用了 Can 的损失参数，仍需通过 LIBERO 实验调优。

## LIBERO 四套件实验

在仓库根目录运行。省略套件名时仍使用 Spatial。单独训练时把 spatial 换成 object、goal 或 long。

~~~bash
bash fpo/train.sh pi05 spatial
~~~

四套件计划位于 examples/embodiment/config/benchmark/libero_all_fpo_openpi_pi05.yaml。先预览四个子进程的命令，确认套件顺序和覆盖参数。

~~~bash
bash fpo/train.sh pi05 all --dry-run
~~~

确认后运行完整实验。

~~~bash
bash fpo/train.sh pi05 all
~~~

默认依次训练 Spatial、Object、Goal 和 Long，单回合上限分别为 240、240、320 和 480 步。每组从 PI05_LIBERO_PATH 重新加载同一份 SFT 权重，各跑 1,000 轮。四组共享 examples/embodiment/config/base/libero_fpo_openpi_pi05.yaml 中的训练参数。套件专属参数放在各自的 libero_*_fpo_openpi_pi05.yaml 中。命令行覆盖项对四组都生效。例如将每组限制为 50 轮可加 runner.max_epochs=50。

单套件默认每 10 轮用 64 个环境评估一次。四套件计划每 40 轮及最后一轮做完整评估，使用 64 个环境自动重置 8 轮，每个任务与初始状态组合只计一次。训练时不要关闭评估。每组结束后从最后一步的 TensorBoard 读取 eval/success_once 和 eval/num_trajectories，必须正好有 500 条有效记录。每个套件的日志、模型和结果分别位于 logs/libero_all_fpo_时间戳/ 下的子目录。results.md 保留已完成套件的成功率，四组齐全后才计算等权平均值。前三行是 RLinf 文档中的参考值。不同训练预算和评估协议会影响可比性。

已有四份模型时，在上述计划的四个 checkpoint 字段中分别填写可信的 global_step_N 目录或 full_weights.pt 的绝对路径，仍需设置 PI05_LIBERO_PATH 以读取原始归一化统计。以下命令只评测，不更新参数。

~~~bash
bash fpo/train.sh pi05 all --eval-only
~~~

## π₀.₅ 的终止掩码和更新精度

默认 LIBERO 训练关闭自动重置并保留环境终止信号。FPO Actor 将每轮轨迹拆开后，从逐动作 done 推出截至首次终止或截断的有效动作，与已有的 executed_mask 取交集。终止动作保留奖励和 CFM 损失，终止后的槽位清零。掩码在奖励过滤、优势估计和新旧 CFM 重算前生效。启用自动重置时，后续动作块可能已属于新回合，Actor 只使用显式执行掩码，不会沿整条轨迹截断。若环境把 done 折叠到最后一格且没有显式执行掩码，请保持默认训练设置。

GAE 维持 RLinf 的 chunk_level 约定，块内有效奖励直接求和，块与块之间应用一次 gamma=0.99 和 gae_lambda=0.95。预测长度、执行长度和折扣周期相互独立。

该配置启用 actor.optim.streamed_adamw，保留 BF16 模型参数。低精度可训练参数的 FP32 主副本和 AdamW 一阶、二阶状态保存在主机内存，每次更新后再将主副本舍入回 BF16。单步写回可能看不到变化，小更新会保留到后续步骤。此模式增加锁页内存和主机到设备的数据传输。保持 use_orig_params=true、grad_scaler.enabled=false，不要同时启用 use_fp32_master_params。新对照实验应从同一份 SFT 权重开始，旧的普通 AdamW checkpoint 无法恢复此前丢失的精度。

在开发环境运行以下 GPU 诊断。它读取 LIBERO FPO 配置，使用随机模型和同一组合成动作，在每次更新时重新采样 8 组 MC 输入。普通 BF16 AdamW 与 StreamedAdamW 接收同一份裁剪后的梯度。脚本检查全部 BF16 参数的写回，并对最大的本地参数张量单独运行 FP32 AdamW 作为参照。当前默认配置为 NO_SHARD。若要对照之前的分片设置，训练时追加 actor.fsdp_config.sharding_strategy=full_shard。

~~~bash
source .venv-check/bin/activate
torchrun --standalone --nproc-per-node=1 tests/parity_tests/fpo_pi05.py --full --verify-master
~~~

## 复现实验和排错

- 同步 Runner 每轮同步权重。Actor 检查实际策略版本，首次更新前分批准备整轮冻结目标，所有更新 epoch 重放同一组噪声和时间。旧损失缓存在 Actor 的 CPU 内存中。只支持同步、无流水线训练。
- 默认 fpo_actor_critic 使用 GAE 和价值 MSE。切换到无价值头的普通 GRPO 优势时同时覆盖 algorithm.adv_type=grpo、algorithm.loss_type=fpo_actor、actor.model.add_value_head=false、algorithm.group_size=4、env.train.group_size=4，保持 auto_reset=false 和 ignore_terminations=false。此路径未实现 V-GRPO 组内共享采样。
- algorithm.fpo.mc_group_size=1 的每个样本独立计分。设为 K 时先平均损失差再取指数。若要对齐机械臂 Vanilla FPO，还需设置 huber_delta、cfm_loss_clamp 和两个 log_ratio_clamp 边界为 null，并选择 ppo。
- 观察 logs/ 下的 TensorBoard 事件，重点看 fpo/old_cfm_loss、fpo/new_cfm_loss、fpo/clip_fraction、fpo/surrogate_ratio_divergence、critic/value_loss 与环境成功率。代理比率不提供真实策略熵或 KL。仅截断旧 CFM 时，同权重的代理比率也可能偏离 1。
- 使用 runner.resume_dir 指向保存的 checkpoints/global_step_N 目录恢复。MC 数据只在当前 rollout 内有效，恢复后重新采样。使用相同任务资产、种子、环境交互预算及评估初始状态，对比原生 PPO 与 FPO++。
- 仓库不含训练权重、第三方仿真资产、原仓库虚拟环境或个人访问凭据。上传前用 git status --short 查看文件，脚本不执行 Git 推送。

## 本地验证记录

在单张 RTX 5090 上完成如下检查。这里的数值只用来确认实现和数据流。

| 检查 | 结果 |
| --- | --- |
| fpo-control 的 Isaac Lab 损失片段与速度和参数梯度 | PPO、SPO、ASPO 固定输入的梯度最大绝对差均为 0 |
| CPU 双峰奖励实验 | 种子 42，100 轮，平均奖励从 0.1354 到 0.4872 |
| 本地 GPU 上的合成 π₀.₅ 输入 | 全尺寸随机初始化模型重放一致，动作专家和价值头均有非零梯度 |
| PickCube | 16 个训练环境，每轮 50 个环境步，完成两轮、评估和保存，恢复后运行至第三轮。4 个评估环境的 success_once 为 0 |
| 未验证 | H20 多卡与跨节点训练、LIBERO 环境和真实 SFT 权重联合训练、长期收敛 |
