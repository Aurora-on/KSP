# 分组待办

当前状态以 [`status.md`](status.md) 为准；任务数值以 [`configs/mun_landing.toml`](../configs/mun_landing.toml) 为准。本页只维护工作项和依赖，不重复维护状态表。

- 日期：2026-11-25
- 基线：`main` 在 `52b8913`（PR #7 合并后）
- 范围：把主方法在 KSP 上跑通所需的工作。2×2 分组对比、RQ1/RQ2 和 RSSM 等对照实验不在本清单内；RQ3 泛化评估需要先确定扰动范围，也未列入。
- 本清单是工作安排，不是决策记录。任务数值仍以 [任务契约](task-spec.md) 和 `configs/mun_landing.toml` 为准，其中的 `TBD` 须经团队决定后才能填写。

## 当前进度

当前状态、readiness 和阻塞项见 [`status.md`](status.md)。本页只维护工作项。

### 需要先决定的差距

最终飞船选定为 Apollo-like。团队仍需测量其完整质量、惯量和执行器响应，再选择修改飞船或校准模拟器。[决策与待测量](nominal-task-decisions.md)

| 项目 | KSP Apollo-like（候选实测） | 模拟器 pilot 值 |
| --- | --- | --- |
| 满油门推力 | 60 kN | 9 kN |
| 湿/干质量 | 4858.5 / 2798.5 kg | 1800 / 1200 kg |
| RCS 满输入角加速度 | 0.79 / 0.61 / 0.50 rad/s² | 0.75 / 0.75 / 0.50 rad/s² |

KSP 数值来自 2026-11-30 的可逆控制探针，用于候选比较，不是最终冻结参数。惯量、接触净空和 RCS 力矩仍需完成标定。

### 依赖顺序

1. 冻结任务数值。
2. KSP 环境通过脚本着陆验收。
3. 模拟器按实船参数校准。
4. 在校准后的模拟器中重新训练。
5. KSP 零样本评估。
6. KSP 适配训练。

## KSP 适配组（环境与集成）

- [ ] **实测 Apollo-like 参数**：最终飞船已选定为 Apollo-like；仍需干质量与湿质量、主惯量、满油门推力、Isp、三轴 RCS 力矩、推进剂到 kg 的换算。记录 craft 和存档的哈希，结果交给模拟器组。
- [x] **确定着陆点和目标坐标系**：目标点已记录；采用右手 ENU、接触面净空、`wxyz` 观测向量和 KSP body 反射。用静止直立样本和模拟器 `LanderState` 对拍确认了帧、四元数顺序和姿态倾角；单轴脉冲仍归入动作标定。
- [x] **确定动作映射约定**：两个候选都测得 `pitch/yaw/roll` 分别对应 task `+X/+Y/+Z`。增益随飞船不同（Apollo-like 约 0.79/0.61/0.50，两级约 0.061/0.063/0.056 rad/s²）；油门都有一帧延迟。
- [ ] **制作动力下降存档和初态库**：现有测试存档位于约 15 km 高度的轨道，不是下降场景。Apollo-like 已选定为最终飞船，两级基础快照保留为标定历史；初态生成器默认运行时生成随机状态，旧快照持久化模式保留给固定测试。正式 bank 规模、split 和留出验收仍待决定。
- [x] **验证低空 debug 快照创建**：`KSPEnv.create_initial_save` 在 `can_save=False` 时成功保存并回读 10.05 m 快照，固定 body→task 旋转后 task 倾角 0.0014°；零油门触地被识别为 crash。这是 synthetic 测试，不改变任务 ready 标记。
- [ ] **reset 验收**：observed state 落在冻结初态包络内，记录 requested/observed 残差、实际 UT、存档名和哈希；不要求精确复现 requested。首轮 benchmark 显示命名存档约 5.7 s/次且重复性较好，当前内存 Debug reset 约 6.5 s/次且修正后约 25.9 s/次，暂不替换存档路径。
- [x] **实现按控制周期步进**。任务 `step` 按游戏 UT 保持动作，保存实际间隔与逐帧原始采样。连续决策使用 `control_session()` 在两次动作之间暂停物理推进，单帧探测使用 `step_tick`。[适配器接口](ksp-env.md#stepping-by-game-time)
- [ ] **在 KSP 验收任务级 10 Hz 步进**。Apollo task profile 的 zero-action 和 scripted 测试都已逐步测得 `0.1 s` UT delta / 5 physics ticks；scripted base、固定低空 snapshot、seed-33 二十状态 runtime bank 和五状态 fixed regression bank 均达到 `safe_landing`，但仍需正式 runtime/fixed acceptance bank 和完整稳定窗口验收。
- [x] **实现临时回合判定**。基于 unclamped clearance 穿零的触地、最后一个 airborne 样本、稳定窗口、坠毁、超时和燃料耗尽已实现；`Vessel.situation` 和 grounded legs 作为确认。part count / leg count 减少、broken leg 和 destroyed 已作为 `damage_reason` 触发 crash；live 安全触地标定仍待完成。基础设施错误单独记录。状态名和 `info` 字段与模拟器一致。
- [ ] **奖励与 Gymnasium 封装**：输出与模拟器相同的 14 维观测、4 维动作和奖励项。
- [ ] **脚本控制器在 KSP 上按冻结的任务完成着陆**（[开发顺序](roadmap.md) 第 2 步的验收条件）。当前 base、固定低空 snapshot、seed-33 二十状态 runtime bank 和五状态 fixed regression bank 已通过 scripted 测试，但样本规模仍不足以作为正式任务验收。
- [ ] **采集转移数据**：按智能体的回放格式记录，划分并计算哈希；留出一份供模拟器校准和世界模型检验使用。已生成 safe/crash 两条本地 `replay.npz` + JSONL trace（`split=adapter_calibration`、`reward_defined=false`），尚未划分正式数据集。
- [x] **测量 reset 和每步的墙钟成本**，用于确定 KSP 交互预算。当前 `env.step` 均值 `0.141 s` / `0.1 s` task step；base/fixed save load 均值 `12.47/12.34 s`；corrected in-memory reset `26.05 s`。
- [ ] 以上检查通过后填写 `configs/mun_landing.toml`，并把三个 ready 标记改为 true。

## 模拟器组

- [ ] **按实船参数替换 pilot 默认值**：质量、燃料容量、推力、Isp、惯量、RCS 力矩。依赖 KSP 适配组的实测结果。
- [ ] **对齐接口差异并写成测试**：动作顺序（模拟器油门在前，共享配置 RCS 在前）、四元数顺序、KSP 左手系与模拟器右手系的转换、角速度单位（共享阈值使用 deg/s）、燃料单位。观测向量、帧反射、姿态和角速度已有单元测试及 live 模拟器对拍；动作轴向和符号仍未验证。详见 [仓库接入说明](../simulator/docs/REPOSITORY_INTEGRATION.md)。
- [ ] **根据 KSP 实测决定是否扩展模型**：油门延迟、支腿接触（弹跳、滑移、倾覆）、RCS 平移耦合。
- [ ] **增加共享口径的 `precision_rate`**（入靶不要求安全），与现有的安全入靶率并列报告。
- [ ] **提交对齐报告**：用 KSP 留出转移数据比较一步和短程回放误差，阈值在比较之前确定。
- [ ] **重调脚本控制器并重跑验收**，更新 `validation-summary.json`。脚本控制器既是行为克隆的示范来源，也是 KSP 侧脚本着陆的基础。
- [ ] **按冻结后的初态分布更新默认配置**。验证和测试清单以文件形式分发，因为清单哈希与生成平台有关。

## 世界模型与策略

现在可以开始：

- [x] **冻结可决定的任务数值并留下记录**。沿用 S3 的初态分布、10 Hz、90 s、触地上限（2 m/s、10°、0.2 rad/s）、连续稳定 5 s 和 5 m 靶区。质量和惯量只作诊断。[正式配置](../configs/mun_landing.toml) · [决策记录](nominal-task-decisions.md)
- [ ] **冻结具体飞船和下降存档**。target 坐标已记录；仍需飞船实测、净空基准、同构型飞船与存档哈希及重复复位数据。
- [ ] **决定飞船与模拟器的物理差距如何处理**。团队已决定先实测，再根据推力/质量和分轴力矩/惯量选路线。现有短脉冲外推只作参考。[测量清单](nominal-task-decisions.md)
- [ ] **与 KSP 适配组确认接口**。已整理回放字段与单位、状态名和 5 s 稳定窗口，完成本地回放读写对拍。下一步由适配组提供带 UT 与接触标志的原始样例，用于确认净空零点、贴地阈值、机体系轴映射及并发事件处理。[接口交接草案与样例要求](ksp-replay-handoff.md)
- [x] **确定权重和初态清单的共享方式**。采用版本化 GitHub Release。已导出并核验仅推理用的权重和原版验证、测试初态清单。[下载及复核说明](../agent/docs/S3_HANDOFF.md)
- [x] **文档收尾**。[提案](proposal.md) 与[环境验收表](environment.md) 已区分修订 S3 的模拟器结果、旧配方的超时记录、KSP 机械测试及待验证的动力下降任务。

前置工作完成后：

- [ ] **模拟器校准后重跑整条流程**：预填充采集、S1 拟合、行为克隆、S3 三个种子、报告。单个种子的训练约 8.5 分钟（Apple M5 CPU）。
- [ ] **迁移前保留安全余量**：选定策略的首次触地速度均值为 1.35 m/s，仅做行为克隆为 0.51 m/s，上限为 2.0 m/s。
- [ ] **撰写下一阶段的实现任务书**：KSP 观测与动作接入、KSP 数据写入回放、零样本评估、KSP 上的世界模型微调与想象更新、交互预算计数。
- [ ] **零样本评估**：冻结的策略在 KSP 初态库上运行，按相同口径报告指标。
- [ ] **用 KSP 留出数据检验世界模型的多步误差**，然后进行 KSP 适配训练。
