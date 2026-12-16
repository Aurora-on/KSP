# 分组待办

当前状态以 [`status.md`](status.md) 为准；任务数值以 [`configs/mun_landing.toml`](../configs/mun_landing.toml) 为准。本页只维护工作项和依赖，不重复维护状态表。

- 最近核对日期为 2026-12-16。
- 范围：把主方法在 KSP 上跑通所需的工作。2×2 分组对比、RQ1/RQ2 和 RSSM 等对照实验不在本清单内；RQ3 泛化评估需要先确定扰动范围，也未列入。
- 本清单是工作安排，不是决策记录。任务数值仍以 [任务契约](task-spec.md) 和 `configs/mun_landing.toml` 为准，其中的 `TBD` 须经团队决定后才能填写。

## 当前进度

当前状态、readiness 和阻塞项见 [`status.md`](status.md)。本页只维护工作项。

### Apollo 标定与剩余实测

Apollo 构型已有质量、主惯量、推力、比冲、燃料容量与三轴 RCS 力矩的模拟器配置。适配组已测支腿展开偏置、触地信号时序和高速撞击部件脱落。仍需复核地形对接触阈值的影响、游戏损伤设置与任务终止的对应关系、RCS 力臂假设，以及恢复构型的可重复性。[Apollo 配置](../simulator/configs/apollo.json) · [适配组测量](validation.md)

### 依赖顺序

1. 冻结任务数值。
2. KSP 环境通过脚本着陆验收。
3. 模拟器按实船参数校准。
4. 在校准后的模拟器中重新训练。
5. KSP 零样本评估。
6. KSP 适配训练。

## KSP 适配组（环境与集成）

- [x] **复核飞船与基座。** 已在实机 KSP 核对 `阿卡佩罗-登录器`（46 部件，SHA-256 `d8c2d16d...`）、1.3167 m 支腿净空、质量与 7 份已登记存档。[验证记录](validation.md#2026-12-08--live-ksp-apollo-craft-audit-45-flight-zero-shot-and-ood-paired-evaluation)
- [x] **确定着陆点和目标坐标系**：目标点已记录；采用右手 ENU、接触面净空、`wxyz` 观测向量和 KSP body 反射。用静止直立样本和模拟器 `LanderState` 对拍确认了帧、四元数顺序和姿态倾角；单轴脉冲仍归入动作标定。
- [x] **确定动作映射约定**：两个候选都测得 `pitch/yaw/roll` 分别对应 task `+X/+Y/+Z`。增益随飞船不同（Apollo-like 约 0.79/0.61/0.50，两级约 0.061/0.063/0.056 rad/s²）；油门都有一帧延迟。
- [ ] **制作正式初态库。** 已登记 Apollo 下降基座。seed 33 的 20 个运行时起点两次均为 20/20 安全入靶，从中保存的 5 个固定起点两次均为 5/5 安全。正式数量、独立划分和复位验收仍待完成。
- [x] **验证低空 debug 快照创建**：`KSPEnv.create_initial_save` 在 `can_save=False` 时成功保存并回读 10.05 m 快照，固定 body→task 旋转后 task 倾角 0.0014°；零油门触地被识别为 crash。这是 synthetic 测试，不改变任务 ready 标记。
- [ ] **reset 验收**：observed state 落在冻结初态包络内，记录 requested/observed 残差、实际 UT、存档名和哈希；不要求精确复现 requested。命名存档用于固定起点重复复位，运行时修正路径按实际观测验收。
- [x] **实现按控制周期步进**。任务 `step` 按游戏 UT 保持动作，保存实际间隔与逐帧原始采样。连续决策使用 `control_session()` 在两次动作之间暂停物理推进，单帧探测使用 `step_tick`。[适配器接口](ksp-env.md#stepping-by-game-time)
- [ ] **在正式初态库验收 10 Hz 步进与脚本着陆。** 适配组已在基座、固定低空存档及 seed 33 的运行时和固定回归案例验证脚本着陆。正式验收按冻结的独立起点记录实际 UT、首次触地状态和连续 5 s 稳定窗口。
- [x] **实现触地和损伤判定。** 净空穿零、支腿接地或飞船进入 landed/splashed 时取最早信号，首次触地指标取最后一帧空中样本。实测高速撞击发生部件脱落，损伤原因记录为 `part_loss`。基础设施错误另行计数。[适配组验收记录](validation.md)
- [x] **实现奖励与 Gymnasium 封装。** 14 维观测、4 维动作和奖励分项已接入回放与测试。[适配器接口](ksp-env.md)
- [ ] **采集正式转移数据。** 已有一条安全着陆及一条坠毁的逐帧校准回放。两条均标注 `split=adapter_calibration`、`reward_defined=false`。正式数据按适配、验证、测试分开归档，记录奖励、起点与文件哈希。
- [x] **测量复位和步进成本。** 在适配组主机上，安全回合每个 0.1 s 控制步平均耗时 0.141 s。基座与固定快照加载平均耗时 12.47 和 12.34 s，带修正的内存复位平均耗时 26.05 s。正式交互预算仍待团队确定。
- [ ] 以上检查通过后填写 `configs/mun_landing.toml`，并把三个 ready 标记改为 true。

## 模拟器组

- [x] **将 Apollo 标定用于默认模拟器。** 保留历史 pilot 参数供复现。[配置](../simulator/configs/apollo.json)
- [ ] **对齐接口差异并写成测试**：动作顺序（模拟器油门在前，共享配置 RCS 在前）、四元数顺序、KSP 左手系与模拟器右手系的转换、角速度单位（共享阈值使用 deg/s）、燃料单位。观测向量、帧反射、姿态和角速度已有单元测试及 live 模拟器对拍；动作轴向和符号已用可逆脉冲核对，剩余任务是用独立真机数据核查动态响应。详见 [仓库接入说明](../simulator/docs/REPOSITORY_INTEGRATION.md)。
- [x] **用 KSP 实测检验模型差异。** 已完成全部 27 次标称实机飞行（7,585 个 1 步和 7,478 个 5 步空中窗口）回放对拍，1 步加权均值位置误差 `0.98 cm`、姿态 `0.0168°`；同时定位了零样本世界模型在着陆腿触地瞬态与近地姿态上的实机偏差。[验证记录](validation.md#2026-12-08--27-flight-apollo-6dof-simulator-airborne-replay-parity)
- [x] **增加共享口径的 `precision_rate`**（入靶不要求安全），与现有的安全入靶率并列报告。
- [x] **提交对齐报告**：已完成 27 飞全量 1 步与 5 步实机空中回放对拍报告。[验证记录](validation.md#2026-12-08--27-flight-apollo-6dof-simulator-airborne-replay-parity)
- [x] **重跑 Apollo 脚本基线。** 沿用原控制器参数；固定初态、安全指标与复现命令见[模拟器验收记录](../simulator/docs/VALIDATION.md)。
- [x] **按冻结分布生成模拟器初态清单。** 验证和测试各自保存清单及校验值；KSP 固定存档库独立验收。

## 世界模型与策略

### D 方案续实验

- [x] [核对暂停点](apollo-d-pause.md)，重放四个中断的训练任务，复核 33 个中间快照和全部 285 个历史快照。
- [x] [五组离线策略对照与数据覆盖诊断](apollo-d-results-20261215.md)。记忆策略早期曲线仅作诊断，保留原定训练终点。
- [x] 第二组完成 34 架，保留两个重试耗尽的空位。核对 12 架训练专用飞行并完成新旧数据对照。
- [x] 第三组 36 架完成。锁定 14 种策略，完成 300 个独立标称起点的三种子评估。复核 Sq 唯一一次原仿真超速。
- [x] **记忆策略触地安全修复、盲测与跨种子实机验证（`M-Interp`）**：定位幻觉地面缓冲与固定步接触棘轮根因并合入 Fix-A/B（[`safe_descent.py`](../agent/src/mun_agent/safe_descent.py)）与 `HistoryPolicy`（[`history.py`](../agent/src/mun_agent/history.py)）；完成 58,050 局封签盲测（原仿真 `900/900`、R12+R18 `1,800/1,800`、未见 150 起点四轴 OOD `3,576/3,600` 零坠毁）及 `M01–M09` 跨三种子实机探路（`9/9` 安全入靶，含重力 `1.35×` `3/3`、推力 `0.75×` `3/3`）。[12 月 16 日报告](apollo-memory-transfer-20261216.md)
- [x] **高重力（1.35×）同起点配对实机对照（`F01–F03` vs `M02/M05/M08`）**：用盲测高重力 `450/450` 安全的 `FCV` 在完全相同的三个请求（`261215301/304/307`）上完成 `3/3` 安全入靶（`Δxy ≤ 0.045 mm`，`0.0` 回放误差），实机印证 `M-Interp` 低速高裕度（`-0.179 m/s`、`M08 3.860 m` vs `F03 4.906 m`）与 `FCV` 省油（`-6.59 kg`）的权衡，并排除 EMA 诱发触地尖峰的疑虑。[12 月 16 日报告](apollo-memory-transfer-20261216.md)
- [x] **RQ2 严格同预算 5 组离线消融**：在冻结 12 飞 KSP 数据（`3,818` 转移，0 新增实飞）与同架构/同更新预算（`240` 策略/价值更新、`480` WM 更新，3 种子）下完成 `A/B/C/D_frozen/D_adapted` 严格对照，校准名义安全入靶率 `D_adapted 98.00%` 较 `C 8.11%` 净增 `+89.89 pp`、较 `D_frozen 1.17%` 净增 `+96.83 pp`（固定 `u240` 同为 `+89.89 pp`），同时验证了无记忆单域特化缺陷（原生 `0/900`、`inertia 3× 32%`），完整收口 RQ2 因果隔离。[验证记录](validation.md#2026-12-16--strict-budget-matched-rq2-5-arm-offline-ablation-and-rq3-variant-save-pre-audit)
- [x] **RQ3 实机质量/惯量变体离线工程预检与阶段 2 预锁单**：完成 `ksp_env/ood.py`、`batched.py`、`audit_apollo_diagnostic.py` 兼容性核查，给出远端 VAB 四重对称干配重变体方案与 `I01–I06`（`261216400–402`）/ 可选 `W01–W06`（`261216403–405`）零重叠预锁单（`HOLD`，`execution_authorized=false`）。[验证记录](validation.md#rq3-massinertia-live-variant-save-pre-audit-hold-execution_authorizedfalse)
- [x] **构建高惯量/变质量 orbit 变体并准备 descent 基座**：已在本机保存 `Mun Landing-I-orbit`（58 部件，惯量约 `2.68–3.17×`，湿重 `1.207×`）和 `Mun Landing-W-orbit`（48 部件，Ore `600 kg`，湿重 `1.175×`，惯量 `1.06–1.14×`）；通过 `prepare_apollo_base.py --asset ood_I/ood_W` 生成 `Mun landing-apollo-ood-I/W-descent`，保留资源分布并完成 1 飞 `scripted` 工程验收（`288/294` 步安全入靶）。[验证记录](validation.md#2026-12-16--apollo-iw-ood-variant-mass-and-inertia-measurements)
- [ ] **执行 RQ3 I/W 实机耦合配对试飞**：使用已准备的 `Mun landing-apollo-ood-I-descent` / `W-descent` 和预锁 `I01–I06`（`261216400–402`）/ 可选 `W01–W06`（`261216403–405`）执行 `M-Interp` vs `FCV` 配对，按质量/惯量耦合压力测试披露，结果写入验证记录后再决定是否扩展范围。[已有证据与局限](status.md#research-findings-and-limits)

### 已完成的模拟器和交接工作

- [x] **冻结可决定的任务数值并留下记录**。沿用 S3 的初态分布、10 Hz、90 s、触地上限（2 m/s、10°、0.2 rad/s）、连续稳定 5 s 和 5 m 靶区。质量和惯量只作诊断。[正式配置](../configs/mun_landing.toml) · [决策记录](nominal-task-decisions.md)
- [x] **按实测参数校准 Apollo 模拟器。** 主发动机的一物理帧延迟可单独启用，用于冻结策略的成对测试。支腿偏置和损伤实测见[验证记录](validation.md)。
- [x] **确定权重和初态清单的共享方式**。采用版本化 GitHub Release。已导出并核验仅推理用的权重和原版验证、测试初态清单。[下载及复核说明](../agent/docs/S3_HANDOFF.md)
- [x] **文档收尾**。[提案](proposal.md) 与[环境验收表](environment.md) 已区分修订 S3 的模拟器结果、旧配方的超时记录、KSP 机械测试及待验证的动力下降任务。
- [x] **完成 Apollo 三种子模拟器训练与评估。** 每米 2 分的纯 S3 通过原门槛。S1 的全高度运动误差未达门槛。[分项结果](validation.md)
- [x] **核验 Apollo 试飞权重。** 种子 33 第 16 轮的纯 S3 策略及同种子克隆均已通过导出一致性和 Fake kRPC 检查。归档包含两份固定模拟器初态清单。[Apollo 策略及克隆](https://github.com/Aurora-on/KSP/releases/tag/apollo-s3-pure-20261202-v1)

### 现在可以推进

- [x] **诊断 Apollo 世界模型的中程误差。** 完成按控制器、高度、制动与接触阶段分解，比较等预算续训与高空回归模型。[模拟器新回放](validation.md#source-simulator-motion)
- [x] **核验历史 KSP 回放上的预测误差。** 对照 A1、固定回归和利用历史观测的预测。[回放核对](validation.md#archived-ksp-motion)
- [x] **比较 A、D 世界模型训练出的策略。** 两组均完成三种子复训。新增 300 个模拟器起点上，两组均全部安全入靶，D 的平均偏差少 0.19 m，耗料多 6.30 kg。[配对实验](validation.md#simulator-policy-results)
- [x] **复核随机控制下的触地和终止误判。** 在 200 条纯随机模拟器轨迹上，D 的条件单步高度预测定位了全部 115 次触地，终止分类仅识别 88 次坠毁。两组均无安全样本。[复核结果](validation.md#random-controls-with-frozen-a-and-d)
- [ ] **确定正式实验预算与数据划分。** 回放读写、策略执行入口和四组离线演练已实现。正式对照前需要统一各组更新预算，确定初态库规模、游戏交互预算和独立划分。

### 待样例交付或游戏端执行

- [ ] **对拍两条真实校准回放。** 适配组已记录带 UT 和接触标志的安全与坠毁样例及哈希。取回两份本地归档，核对净空零点、触地与损伤时序，再用独立回放检验。[接口交接草案与样例要求](ksp-replay-handoff.md)
- [x] **核对本机恢复的飞船与存档。** 已在远程实机核验 46 部件指纹、质量、净空偏置及全部 7 个登记存档。[验证记录](validation.md#2026-12-08--live-ksp-apollo-craft-audit-45-flight-zero-shot-and-ood-paired-evaluation)
- [x] **零样本评估。** 已完成 45 次实机三方配对飞行（固定 `seed=33`、未见 6DOF `seed=2026`、推力 `0.80×` 与重力 `1.25×` 单轴 OOD），三类控制器全部 100% 安全着陆。[验证记录](validation.md#2026-12-08--live-ksp-apollo-craft-audit-45-flight-zero-shot-and-ood-paired-evaluation)
- [x] **用 KSP 留出数据检验世界模型的多步误差与跨种子适配**（`fixed_33` 12 飞 → 未见 6DOF `seed=2026` 15 飞，`A1 fallback` 通过 `W2`、达成 `W4 15/15` 与 `W5 15/15`）。[验证记录](validation.md#2026-12-08--cross-seed-real-ksp-world-model-pretraining-and-adaptation-study)
- [x] **推进实机策略适配（A2 / 2×2 实机评测）**：已定位非对称质心/推力俯仰偏置根因，在严格隔离的 `fixed_33`（12 飞）数据上完成 `Arm A/B/C/D` 及消融对照的实机 `seed=2026` 与单轴 OOD 评测（新增 37 飞，累计 82 飞）；9 参数本体残差世界模型适配策略 `arm_D_body_res_u50` 在未见 6DOF `seed=2026` 达成 **5/5（100%）安全入靶**（均值 `3.44 m`、耗油 `66.20 kg`、回报 `85.09`）。[验证记录](validation.md#2026-12-08--phase-2-live-ksp-22-and-a2-policy-adaptation-37-additional-flights-82-cumulative)
- [x] **沉淀工程化与多种子扩大验证**：已将 `BodyResidualWorldModel` 适配器与高 RTT `BatchedKSPEnv` 合入主代码库并补齐离线单测（159 unittest + 264 pytest 全绿）；完成 3 种子 RQ1/RQ2/RQ3（50 起点四轴 OOD + 独立 20 起点验证选模）及新增 37 飞 0 设施错误实机验证（累计 **119 飞**，3 种子未见 6DOF `15/15` 安全入靶、扩展 10 起点 `9/10` 入靶、极限推力 `0.75×` `3/3` 入靶）。[验证记录](validation.md#2026-12-10--p0-upstreaming-and-p1-3-seed-rq1rq2rq3-study-37-additional-live-ksp-flights-119-cumulative)
- [x] **完成本轮优化对照和 KSP 复验。** 比较世界模型损失、想象长度、学习率、动作约束和物理参数随机化，并对照原策略核验两份候选权重。[模拟器实验](validation.md#matched-simulator-results) · [游戏试飞](validation.md#ksp-pilot-on-five-new-requested-starts)
- [x] **区分种子 33 的两个权重版本。** 已核对哈希、历史动作及同起点模拟结果。[版本核对](validation.md#policy-identity-and-additional-simulation)
- [x] **完成种子 33 的 KSP 配对试飞。** 已完成 P1 与 MSanchor 在 5 个配对起点上的交替实飞，双方均 5/5 安全入靶（MSanchor 均值近 0.91 m、多耗 8.02 kg）。[验证记录](validation.md#fixed-step-seed-33-p1-and-msanchor-follow-up)
- [x] **扩大精度、耗料和高重力复验（已由 D-transfer 第三组、`M01–M09` 与 `F01–F03` 覆盖并超越）。** 标称效率 36 飞、跨种子三工况 `M01–M09`（9/9）与高重力 1.35× 同起点配对 `F01–F03`（3/3）均已完成；剩余质量和惯量实机变体已单列至上方远端 VAB 构建待办。[12 月 16 日报告](apollo-memory-transfer-20261216.md)
- [ ] **P2 团队契约与正式基线冻结**：由团队决议冻结 `configs/mun_landing.toml` 剩余 `TBD` 项（归一化、正式预算、种子数与扰动范围），完成正式初态库验收与两条 `adapter_calibration` 回放对拍后，再翻转三个 ready 标记。
- [x] **P3 论文最终图表与新版 Release 离线归档包制作核验**：已生成并通过视觉核验 4 张论文矢量/位图核心图，完成 `apollo-memory-transfer-20261216-v1.zip`（`3.54 MiB`、40 文件、24 份冻结推理权重、`0.0` 离线重放误差）的打包与洁净解包验证。[交接与核验说明](../agent/docs/APOLLO_TRANSFER_RELEASE_20261216.md)
- [ ] **上传发布 GitHub Release**：在 GitHub Releases 页面创建 Tag `apollo-memory-transfer-20261216-v1` 并上传本地已核验的 `apollo-memory-transfer-20261216-v1.zip` 与 `.zip.sha256`（当前主机未安装 `gh` CLI）。
