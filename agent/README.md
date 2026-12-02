# Mun 着陆智能体

`mun-agent` 用于在六自由度 Mun 着陆模拟器中开发和训练策略。当前可从模拟器采集演示数据、拟合世界模型、在独立回合上检查多步预测，以及训练和评估垂直或名义六自由度着陆策略。模拟器的原生输入输出见[接口说明](../simulator/docs/INTERFACES.md)，后续训练采用的约定见[方法说明](docs/METHOD.md)。

训练、采集和评估路径默认使用 `SimConfig.load_default()`，即 Apollo-like 的 [`simulator/configs/apollo.json`](../simulator/configs/apollo.json)。历史 pilot 数据、S1/S2/S3 回放和旧 checkpoint 使用 `SimConfig()` 的 source config；它们与新 Apollo 配置不兼容，必须重新采集/训练，不能直接混用。测试套件会显式使用 pilot 配置验证历史路径。

## 安装与验证

从仓库根目录使用 Python 3.12–3.14 创建虚拟环境。

```sh
python3 -m venv .venv
source .venv/bin/activate
```

Linux CPU 环境先安装官方 CPU 构建。macOS arm64 可直接进入下一步，由 pip 从 PyPI 安装对应平台的构建。

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0'
```

安装本仓库的模拟器、智能体和测试依赖，然后运行智能体测试。约束文件沿用仓库固定版本。

```sh
python -m pip install -c requirements/runtime.txt -e ./simulator -e './agent[dev]'
python -m pip check
python -m pytest agent/tests -q
```

## 在 Apollo 上从训练到游戏运行

如需直接复用已核验的权重，下载 [Apollo S3 交接包](https://github.com/Aurora-on/KSP/releases/tag/apollo-s3-20261202-v1)。包内 `s3-2pt-seed33-r16.pt` 与 `bc-seed33.pt` 是正式纯 S3 和克隆试飞对照。水平校准工程版和种子 32 的克隆另列。使用方法及文件校验值随包提供。

以下命令从仓库根目录运行。训练在六自由度模拟器内完成，脚本控制器生成演示，世界模型用记录的转移拟合，策略先克隆演示动作，再通过想象更新。最终按验证表现选择在线策略，将 CPU 可加载的权重写入 `policy.pt`，同时写出评估结果和包含 SHA-256 的 `export.json`。每次运行使用新输出目录。`export.json` 同时列出计划和实际更新数。完整配方的 24 轮均完成时，`completed_fixed_iterations` 为真。

```sh
# 用小预算检查各阶段及导出
python agent/scripts/train_apollo.py --smoke --device cpu --out agent/runs/apollo-smoke
python tests/check_ksp_checkpoint.py --checkpoint agent/runs/apollo-smoke/policy.pt \
  --out reports/apollo-fake-check

# 单种子完整 S1 / S3 配方，含 24 轮在线训练
python agent/scripts/train_apollo.py --seed 31 --device cpu --out agent/runs/apollo-training
```

Apollo 单种子和三种子入口默认使用 [Apollo S3 配方](configs/s3_apollo.json)。在想象轨迹里，首次预测触地时，策略按落点到靶心的完整水平距离每米扣 10 分。例如，距靶心 3 m 扣 30 分，距靶心 6 m 扣 60 分。固定验证与测试按模拟器的任务奖励计分，同时报告 5 m 靶区的入靶率。

三个种子共用一次数据采集和 S1 拟合，并对各验证选点和对应行为克隆策略做固定测试。运行目录包含 `wm-heldout/heldout.json`、`report/selection.json`、`curve.png` 和 `frozen/`。后者保存逐种子即时/20 ms 油门延迟结果，以及选中种子的两份纯推理权重。在已激活的项目环境中，从仓库根目录执行

```sh
# 复现通过原 S3 门槛的每米 2 分主实验
bash agent/scripts/run_apollo_study.sh agent/runs/apollo-study-new agent/configs/s3_apollo_2_per_m.json
```

复现 2026-12-01 的 Apollo 对照时，使用当时的[训练配方](configs/s3_nominal.json)。三种子入口的第二个参数指定配方。单种子入口接受 `--policy-config agent/configs/s3_nominal.json`。历史代码和权重摘要见[验证记录](../docs/validation.md)。

```sh
bash agent/scripts/run_apollo_study.sh agent/runs/apollo-study-baseline agent/configs/s3_nominal.json
```

### Apollo 节油策略的复现与导出

用[每米 1 分的训练配方](configs/s3_apollo_efficient.json)完成三个种子，再在固定验证初态上选出水平校准后的策略。三个种子共享世界模型与演示数据。已有同一 Apollo 实验的 `wm/best.pt`、`prefill` 和 `validation.json` 时可直接运行以下命令。若从零开始，可用上面的三种子入口生成这些输入。

```sh
source_run=agent/runs/apollo-three-seed
new_run=agent/runs/apollo-efficient-repro
bash agent/scripts/launch_seeds.sh --device cpu --jobs-per-device 3 --seeds 31,32,33 \
  --config agent/configs/s3_apollo_efficient.json --world-model "$source_run/wm/best.pt" \
  --data "$source_run/prefill" --validation "$source_run/validation.json" --out-root "$new_run"
python agent/scripts/select_apollo_guidance.py --position-gain 1.6 --velocity-gain 1.2 \
  --run "$new_run/seed-31" --run "$new_run/seed-32" --run "$new_run/seed-33" \
  --validation "$source_run/validation.json" --jobs 3 --out "$new_run/guidance"
python tests/check_ksp_checkpoint.py --checkpoint "$new_run/guidance/policy.pt" \
  --out "$new_run/fake-krpc"
```

校准把水平位置、水平速度的输入增益直接写入神经网络权重。各轮导出时，增益从克隆时的 1 线性过渡到第 24 轮的 1.6 和 1.2。增益在额外模拟器开发初态上选定。程序按安全率、安全入靶率、原始回报、轮次的顺序选出 `guidance/policy.pt`，把每轮验证成绩和权重摘要写入 `guidance/selection.json`。游戏端照常读取这一份权重，控制频率和输入格式沿用 Apollo 约定。

只研究想象训练本身时，使用[每米 2 分的配方](configs/s3_apollo_2_per_m.json)运行三种子入口即可。该配方通过了原 S3 的固定验证与测试门槛。两种方案的耗料、触地速度和封存测试结果见[验证记录](../docs/validation.md)。

复核训练与水平增益各自的作用时，用相同的测试初态评估每个种子的克隆策略和末轮策略，分别关闭和启用同一组增益。以下命令复现根种子 2059 的 100 个测试初态，沿用上文的 `new_run`。

```sh
python -c 'from pathlib import Path; import sys; from mun_lander import SimConfig; from mun_agent.nominal import prepare_manifest; prepare_manifest(Path(sys.argv[1]), "test", seed=2059, episodes=100, config=SimConfig.load_default())' "$new_run/attribution-starts.json"
python agent/scripts/compare_apollo_guidance.py --run "$new_run/seed-31" --run "$new_run/seed-32" --run "$new_run/seed-33" \
  --test "$new_run/attribution-starts.json" --out "$new_run/gain-attribution"
```

### 使用导出的策略在游戏中运行

在 KSP 主机上使用同一版代码和导出的 `policy.pt`。安装固定版本的 kRPC，加载包含 Apollo 基座的存档并打开 kRPC 服务。若要重建或取回基座，请按[基座恢复说明](../docs/apollo-base-recovery.md)操作。

```sh
python -m pip install -c requirements/runtime.txt krpc protobuf
python scripts/doctor.py --output reports/apollo-doctor.json
python scripts/run_ksp_episode.py --apollo --controller checkpoint \
  --checkpoint agent/runs/apollo-training/policy.pt --record-dir reports/apollo-flight \
  --split validation
python -c 'from mun_agent.dataset import load_ksp_dataset; r,m=load_ksp_dataset("reports/apollo-flight", expected_split="validation"); print(m["status_counts"], r.transitions, m["infrastructure_error_count"], m["checkpoint_sha256"])'
```

这条游戏命令从命名基座执行一次诊断飞行，按 10 Hz 游戏时间控制，记录触地结局、奖励、动作与实际起点。原基座的历史读回下降速度约 11 m/s，已经超出正式起点范围。需要验收命名起点时加 `--require-initial-envelope`；需要按冻结分布抽样时加 `--initial-state-seed 33`，此时首个控制帧必须通过包络检查。新基座可用 `--save-name` 指定，远程 kRPC 可用 `--address` 指定。运行数据中的 `checkpoint_sha256` 应与导出凭据的 `policy_sha256` 相同。

## 采集 M2R 回放

以下命令从仓库根目录运行。三份数据分别用于拟合、开发时选方案和最终质量验收。每份都从模拟器的 `train` 划分生成完整回合，采集根种子不同。策略阶段的固定验证与测试清单另行使用。

```sh
mun-agent collect --config agent/configs/base.json --device cpu --seed 170 --out agent/data/m2r-train
mun-agent collect --config agent/configs/base.json --device cpu --seed 180 --episodes 50 --out agent/data/m2r-dev
mun-agent collect --config agent/configs/base.json --device cpu --seed 190 --episodes 50 --out agent/data/m2r-heldout
```

`base.json` 默认采集 200 回合，其中 60% 用硬着陆扰动，5% 用随机动作，其余在脚本动作上添加标准差 0、0.05、0.1、0.2 的高斯噪声。采集在 CPU 上执行。命令打印步数、清单哈希和各结局计数。输出目录包含原生数据 `replay.npz` 和 `collection.json`，后者记录初态清单、扰动参数及种子、每回合的结局、首次触地总速度（m/s）和倾角（°）。未触地回合的两项触地指标为 `null`。已有输出目录会被拒绝覆盖。

## S3 名义六自由度与 L40 多种子训练

在 L40 上训练当前的 Apollo 配方时，向下文的 `launch_seeds.sh` 训练和续训命令加上 `--config agent/configs/s3_apollo.json`，并使用 Apollo 的 S1 权重、预填充回放与初态清单。以下多种子结果来自历史 pilot 构型。早期配方曾在第 24 轮全部超时。修订配方在种子 31、32、33 的每次预定验证均为 100/100 安全，第 24 轮全部 100/100 安全入靶。按验证选出的种子 33 第 22 轮策略在独立测试上也有 100/100 安全入靶。[完整验收记录](../docs/validation.md)

在装有 L40 的 Linux 主机上，从仓库根目录建立并激活 Python 3.12–3.14 虚拟环境。先用 `nvidia-smi` 查看驱动和可用设备，再从 PyTorch 的 Linux / Pip 安装说明选择与该驱动兼容且提供 `torch==2.15.0` 的 CUDA wheel 索引，将其 URL 存入 `TORCH_WHEEL_INDEX`。以下命令会核对安装版本，并在当前可见的 GPU 上实际执行一次张量运算。[PyTorch 安装选择器](https://pytorch.org/get-started/locally/) · [PyTorch 版本与安装索引](https://pytorch.org/get-started/previous-versions/)

```sh
python3 -m venv .venv
source .venv/bin/activate
nvidia-smi
python -m pip install --index-url "${TORCH_WHEEL_INDEX:?Set the CUDA wheel index for the server driver}" 'torch==2.15.0'
python -m pip install -c requirements/runtime.txt -e ./simulator -e './agent[dev]'
python -m pip check
python - <<'PYTHON'
import torch
assert torch.__version__.split("+")[0] == "2.15.0", torch.__version__
assert torch.cuda.is_available(), (torch.__version__, torch.version.cuda)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.ones(1, device=f"cuda:{i}").item())
PYTHON
```

**训练输入。** 各种子共用 S1 选定的 `agent/runs/s1-contact-seed31/best.pt` 和一份名义预填充回放。可将该检查点及完整回放目录复制到服务器；S1 检查点的本地重建命令见本文「S1 确定性世界模型」。全新实验按下列命令采集 400 回合，种子 240，脚本噪声档位为 0、0.03、0.07、0.1。准备一次固定验证与测试清单，两者各含 100 个种子 2026 生成的名义初态，划分互异。复评已有实验时复制原清单文件，以保留跨平台一致的哈希。

```sh
mun-agent collect --config agent/configs/s3_prefill.json --device cpu --seed 240 --out agent/data/s3-nominal-prefill
mun-agent prepare-nominal --validation agent/data/s3-validation.json --test agent/data/s3-test.json
```

**启动与续训。** `s3_nominal.json` 启用主推力和三个 RCS 通道，用低噪声脚本示范热启动，随后运行 24 轮在线训练。actor 优化 64 步想象回报，去掉窗口末端价值项，想象中的水平距离代价取环境系数的 5 倍。训练日志中的 `imagined_return` 记录这个塑形目标窗口内的回报，验证和测试的 `mean_return` 由原模拟器计算。旧训练配方见 [s3_nominal_legacy.json](configs/s3_nominal_legacy.json)。启动器仅在当前主机创建进程。以下命令让三个种子使用两块卡，每卡同时最多两个独立训练进程。

```sh
agent/scripts/launch_seeds.sh --seeds 31,32,33 --gpus 0,1 --jobs-per-device 2 --out-root agent/runs/s3-l40
```

省略 `--gpus` 时沿用已有的 `CUDA_VISIBLE_DEVICES`；未设置该变量时使用 GPU 0。每个子进程单独设置可见卡，日志写入 `agent/runs/s3-l40/seed-N.log`，配置、验证点、权重与续训状态写入同名的 `seed-N/` 目录。可通过 `--config`、`--data`、`--world-model`、`--validation` 传入其他路径。服务器首轮试跑可只传 `--seeds 31 --gpus 0`，再用原配置和相同输出根目录运行下列命令续训并补齐其余种子。某种子失败时，同批其他种子运行完毕后启动器返回非零状态。

```sh
agent/scripts/launch_seeds.sh --seeds 31,32,33 --gpus 0,1 --jobs-per-device 2 --out-root agent/runs/s3-l40 --resume
```

CPU 环境可运行 `python -m pytest agent/tests/test_nominal_training.py agent/tests/test_launch_seeds.py -q` 验证训练入口和并发调度。要在 CPU 上单独启动训练，可使用 `agent/scripts/launch_seeds.sh --device cpu --seeds 31 --out-root agent/runs/s3-cpu`。

**选点与评估。** 在种子内部和跨种子选点时，依次比较固定验证清单上的安全着陆率、安全入靶率、模拟器原始平均回报和轮次，前三项均相同时取较晚的检查点。所有种子完成后，一次向 `report` 提交全部运行目录；报告并列给出仅行为克隆、在线策略和同清单现场运行的脚本控制器结果，测试清单只用于最终评估。以下命令还可生成验证曲线和风险分析；输出路径需为新路径。

```sh
mun-agent report --run agent/runs/s3-l40/seed-31 --run agent/runs/s3-l40/seed-32 --run agent/runs/s3-l40/seed-33 --validation agent/data/s3-validation.json --test agent/data/s3-test.json --out agent/runs/s3-l40/report --device cpu
mun-agent plot --run agent/runs/s3-l40/seed-31 --run agent/runs/s3-l40/seed-32 --run agent/runs/s3-l40/seed-33 --out agent/runs/s3-l40/validation-curve.png
mun-agent policy-risk --run agent/runs/s3-l40/seed-31 --run agent/runs/s3-l40/seed-32 --run agent/runs/s3-l40/seed-33 --validation agent/data/s3-validation.json --data agent/data/s3-nominal-prefill --out agent/runs/s3-l40/risk --device cpu
```

`policy-risk` 在验证清单上汇报最终策略的成对想象与真实回报、策略访问状态与预填充数据上的多步预测误差，并为相邻验证点的安全率下降保存对应的触地分布和模型误差。

## S2 垂直着陆策略

在仓库根目录生成诊断任务的预填充回放和固定验证清单。验证清单从名义配置的 validation 划分（种子 2026、100 个初态）做垂直投影生成，后续训练和评估从文件加载。正式六自由度清单独立保存。

```sh
mun-agent prepare-vertical --seed 230 --episodes 200 --out agent/data/s2-vertical-prefill \
  --validation agent/data/s2-vertical-validation.json
mun-agent train-policy --config agent/configs/diag_vertical.json --seed 31 --device cpu \
  --data agent/data/s2-vertical-prefill --world-model agent/runs/s1-contact-seed31/best.pt \
  --validation agent/data/s2-vertical-validation.json --out agent/runs/s2-clone-G31
```

该配置先在低噪声示范上做行为克隆，分别保存未训练和仅克隆的策略，再执行采集、世界模型拟合与想象策略更新。只有完成在线更新的验证点参与选择最佳策略。首次达到 80% 时结束。续训时给同一条训练命令追加 `--resume`，每个完整迭代都保存模型、优化器、在线回放和随机数状态。使用其 actor 和同一时刻的世界模型可以复现验证与 32 步想象回报对照。

```sh
mun-agent evaluate-policy --device cpu --checkpoint agent/runs/s2-clone-G31/checkpoints/best.pt \
  --validation agent/data/s2-vertical-validation.json --paired-returns --out agent/runs/s2-clone-G31/best-eval.json
mun-agent evaluate-policy --device cpu --checkpoint agent/runs/s2-clone-G31/checkpoints/bc-only.pt \
  --validation agent/data/s2-vertical-validation.json --out agent/runs/s2-clone-G31/bc-only-eval.json
mun-agent plot --run agent/runs/s2-clone-G31 --out agent/runs/s2-clone-G31/stages.png
```

要复现无行为克隆的基础对照，在训练命令中改用 `agent/configs/diag_vertical_pathwise.json` 并将输出设为 `agent/runs/s2-pathwise-B31`。生成两条曲线可运行 `mun-agent plot --run agent/runs/s2-pathwise-B31 --run agent/runs/s2-clone-G31 --out agent/runs/s2-clone-G31/validation-curve.png`。各输出命令使用新路径。

`plot` 使用仓库已列入可选依赖的 Matplotlib，可通过 `python -m pip install -c requirements/runtime.txt matplotlib` 安装。要在模拟器中单独调用策略，可以使用 `from mun_agent.policy import load_policy` 加载 `policy = load_policy(path, device="cpu")`；每回合先调用 `policy.reset()`，然后将原生 14 维观测传给 `policy(obs)`，返回原生四通道动作。

训练过程的诊断可以分别读取永久回放和检查点内的在线 FIFO。以下命令给出两个来源各自的开环物理误差、触地速度、critic 估值和真实回报。按结局分组的真实回报取自采集该轨迹的策略。

```sh
python -m mun_agent.policy_diagnostics --checkpoint agent/runs/s2-clone-G31/checkpoints/latest.pt \
  --data agent/data/s2-vertical-prefill --out agent/runs/s2-clone-G31/replay-diagnostics.json
```

## S1 确定性世界模型

从仓库根目录重新采集带实际步长的回放。三个初态清单对应 M2R 原有的训练、开发与留出集。早期回放仍可读取；奖励对拍需要带 `dt` 的回放。

```sh
mun-agent collect --config agent/configs/base.json --device cpu --seed 170 --out agent/data/s1-train
mun-agent collect --config agent/configs/base.json --device cpu --seed 180 --episodes 50 --out agent/data/s1-dev
mun-agent collect --config agent/configs/base.json --device cpu --seed 190 --episodes 50 --out agent/data/s1-heldout
```

下面的命令使用带接触裕度特征的模型。早期两次拟合分别使用 `agent/configs/s1.json` 和 `agent/configs/s1-kinematic.json`，输出目录依次为 `agent/runs/s1-seed31` 和 `agent/runs/s1-kinematic-seed31`。每次拟合只读取训练和开发集，开发集用于选择 `best.pt`。运行目录记录采集与拟合种子、数据哈希、实际更新数、耗时和开发集分数。

```sh
mun-agent fit-deterministic --config agent/configs/s1-contact.json --device cpu --seed 31 \
  --data agent/data/s1-train --dev-data agent/data/s1-dev --out agent/runs/s1-contact-seed31
```

开发诊断和最终报告共用同一条命令，下例使用独立留出集。比较用 RSSM 权重见下文的正式长拟合 A。报告包括 1、5、15、32 步的四方对照（确定性、RSSM、持续不变、训练均值），W1–W6，逐回合事件和终止前回报，以及真实奖励对拍。正式 S1 验收用记录的清单、回放和 RSSM SHA-256 标识比较对象。传入其他回放也可生成完整诊断，查看各项 `gates` 和 `meets_gates_on_this_dataset`。每份报告使用新的输出路径。S2 才引入策略训练与着陆率评估。

```sh
mun-agent wm-report --config agent/runs/s1-contact-seed31/config.json --device cpu \
  --data agent/data/s1-heldout --checkpoint agent/runs/s1-contact-seed31/best.pt \
  --rssm-checkpoint agent/runs/m2r-long-A/step-028000.pt --benchmark agent/configs/s1-benchmark.json \
  --out agent/runs/s1-contact-seed31/heldout.json
```

## RSSM 对照基线的离线拟合与开发诊断

`train --data` 使用指定回放目录中的全部回合。调整 `collect.episodes` 影响下一次采集。下例复现短拟合 A。CPU 冒烟可改用 `debug.json` 并缩短更新数。

```sh
mun-agent train --config agent/configs/base.json --data agent/data/m2r-train --seed 31 \
  --device cpu --out agent/runs/m2r-short-A --set fit.length=32 --set fit.updates=2000 --set fit.checkpoint_every=1000
mun-agent wm-report --config agent/runs/m2r-short-A/config.json --device cpu --data agent/data/m2r-dev \
  --checkpoint agent/runs/m2r-short-A/world_model.pt --out agent/runs/m2r-short-A/dev.json
```

正式候选 C 增加分类因子与类别数，减小 KL 权重，并使用连续贴地步数。它与 A 使用相同的数据、种子、片段长度和终止转移权重。

```sh
mun-agent train --config agent/configs/base.json --data agent/data/m2r-train --seed 31 \
  --device cpu --out agent/runs/m2r-short-C --set fit.length=32 --set fit.updates=2000 \
  --set fit.checkpoint_every=1000 --set model.stoch=32 --set model.classes=32 \
  --set model.dynamics_scale=0.5 --set model.representation_scale=0.03 \
  --set model.event_weight=1 --set model.ground_history=true
```

另有协议外探索 B。复现其短拟合时，将上述输出改为 `agent/runs/m2r-short-B`，并把 `model.event_weight` 改为 40。B 的长拟合探索在 7,947 次更新、561.01 秒时主动停止。正式长拟合只从 A、C 选择，其终止转移权重均为 1。[选择依据及加权的影响](docs/METHOD.md)

`--set section.key=value` 可多次使用，值采用 JSON 语法。用 `fit.updates` 指定更新预算，用 `fit.max_seconds` 指定墙钟预算（默认 7140 秒，上限 7200 秒）；拟合在达到任一预算后保存 `world_model.pt`。当 `fit.checkpoint_every` 为正数时，还会保存第 0 次及每隔指定更新数的 `step-XXXXXX.pt`，可逐个运行报告以查看误差随训练的变化。`config.json` 记录实际训练回合数、数值配置、设备、代码版本、种子和数据哈希。`metrics.jsonl` 记录每次更新，`summary.json` 给出同一批训练样本在拟合前后的各项探针损失及实际更新数。拟合和报告支持 `auto|cpu|mps|cuda`；`auto` 按 CUDA、MPS、CPU 的顺序选择。

## 复现正式长拟合 A

共享的 50 个开发回合上，A、C 的短拟合均通过 0/5 项门槛。A 的后验位置误差为 3.42 m，C 为 6.49 m。两者最差的物理指标均为该位置误差，分别达到对应上限的 6.83 倍和 12.98 倍，正式长拟合采用 A。以下命令从种子 31 重新初始化，每 4,000 次更新保存一次候选模型，以 300,000 次更新和 7,140 秒墙钟预算中先达到者为限。

```sh
mun-agent train --config agent/configs/base.json --data agent/data/m2r-train --seed 31 \
  --device cpu --out agent/runs/m2r-long-A --set fit.length=32 --set fit.updates=300000 \
  --set fit.checkpoint_every=4000 --set fit.max_seconds=7140
```

## 重建开发集曲线

绘图使用可选依赖 Matplotlib。仓库约束文件固定了该依赖的版本。以下命令逐个读取已有检查点并在同一批 50 个开发回合上生成报告，文件名中的 `dev` 表示采集种子 180。图中包含两种正式短拟合、探索性短拟合 B 以及正式长拟合 A。

```sh
python -m pip install -c requirements/runtime.txt matplotlib
study_dir=agent/runs/m2r-study-reproduced
for name in m2r-short-A m2r-short-C m2r-short-B m2r-long-A; do
  run_dir=agent/runs/$name
  [ -d "$run_dir" ] || continue
  for checkpoint in "$run_dir"/step-*.pt "$run_dir"/world_model.pt; do
    [ -f "$checkpoint" ] || continue
    stem=$(basename "$checkpoint" .pt)
    report_path="$study_dir/$name/$stem-dev.json"
    [ -f "$report_path" ] || mun-agent wm-report --config "$run_dir/config.json" \
      --device cpu --data agent/data/m2r-dev --checkpoint "$checkpoint" --out "$report_path" >/dev/null
  done
done
python agent/scripts/plot_wm_quality.py --study "$study_dir" --long-run A
```

图表保存在 `$study_dir/quality-curve.png` 和 `$study_dir/quality-curve.svg`。横轴为优化器更新次数。开发集用于选方案和检查点，各误差的单位、比较基线和达标比例见[方法说明](docs/METHOD.md)。

## 最终质量验收

正式长拟合 A 在 7,140.028 秒内更新 204,325 次。开发集从 53 个候选中选出第 28,000 次更新的快照。该快照在独立 50 回合上通过 G3，G1、G2、G4、G5 未达标，M2R 停在世界模型阶段。复现本次选定快照的留出报告可运行以下命令。

```sh
run_dir=agent/runs/m2r-long-A
selected_checkpoint="$run_dir/step-028000.pt"
mun-agent wm-report --config "$run_dir/config.json" --device cpu --data agent/data/m2r-heldout \
  --checkpoint "$selected_checkpoint" --out "$run_dir/heldout.json"
```

报告核对模型配置、环境接口、清单和回放哈希。默认模式要求数据与训练初态种子无重叠。若要诊断训练集欠拟合，传入 `--training-diagnostic` 和原始训练目录，该模式核对训练回放 SHA-256。两种模式都可用运行目录的 `config.json`；它保留了实际生效的 `--set model.*`。报告为确定性计算，`--seed` 不改变结果。

JSON 的 `posterior` 和 `horizons` 分别提供后验重建和分时距预测统计，两者各自的 `near_ground` 只取真实端点高度低于 10 m 的样本。`terminal_episodes` 保存逐回合终止奖励与终止前 15 步开环结果。`gates` 给出 G1–G5 明细。M2R 验收使用至少 50 个最终留出回合，要求全部门槛通过。[方法说明](docs/METHOD.md) · [验证记录](../docs/validation.md)

加载器支持 schema 1、2、3，按文件记录的坐标尺度和奖励头读取旧权重。旧回放没有真实结局标签时，相应的 G4 判定为 `null`；旧检查点缺少训练均值时，该基线也为 `null`。
