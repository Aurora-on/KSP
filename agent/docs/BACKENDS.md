# 着陆环境后端

`mun_agent.backends` 提供统一的回合采集、评估与交互预算接口。T3 可对 `SimulatorBackend(config)`、`MockKSPBackend(config, ...)` 或已连接的 `ksp_env.gym_bridge.KSPVectorEnv(env)` 使用相同入口。Agent 包可在未安装 kRPC 或未启动游戏时加载。

```python
from mun_agent.backends import (
    ExperimentBudget, MockKSPBackend, StartSpec, collect_backend_episodes,
    evaluate_backend_policy, save_ksp_collection,
)
from mun_agent.dataset import load_ksp_dataset
from mun_lander.controller import ScriptedController

backend = MockKSPBackend(seed=11, fail_on_attempts={0: "reset_failure"})
policy = ScriptedController(backend.config)
budget = ExperimentBudget()
try:
    training = [StartSpec("train-0", reset_seed=11)]
    replay, outcomes, errors = collect_backend_episodes(backend, training, policy, budget=budget)
    save_ksp_collection("mock-training", replay, outcomes, errors,
                        split="adaptation", craft="mock_ksp", save_name="mock-base")
    verified, meta = load_ksp_dataset("mock-training", expected_split="adaptation")
    scores = evaluate_backend_policy(backend, [StartSpec("val-0", reset_seed=12)],
                                     policy, budget=budget)
finally:
    backend.close()
```

**初态与动作。** 每个 `StartSpec` 携带一个起点 ID，可提供模拟器初态字典、KSP `InitialState` 字段或命名存档。采集器使用实际重置后读回的 14 维观测。四维动作为油门、RCS X、Y、Z；回放保留实际施加的动作。策略支持 `contact=` 时会收到当前接触状态。设置 `fuel_rescale=(source_cap, target_cap)` 时只缩放策略输入，归档中的推进剂仍按实际 kg 计量。

**数据与接触。** `load_dataset` 按 `collection.json` 的 `source` 选择读取器。KSP 读取器验证划分、文件摘要、形状、初态读数、每个物理结局及独立错误日志。`Episode.contact` 与观测逐帧对齐，长度为转移数加一。存在该字段时用它识别触地；旧模拟器回放沿用检查点中记录的高度阈值。标定配置可传给采集、拟合和加载过程，`config_from_spec` 可还原检查点的源船体。`adapt.verify_inputs(..., verify_pilot_hashes=False)` 提供通用输入完整性检查，默认调用仍核验历史 P1/P2 输入的固定摘要。

**评估与预算。** `safe_landing_rate`、`precision_rate`、`safe_in_target_rate` 的分母都是有物理结局的完整尝试。靶内坠毁计入 `precision_rate`。落点误差和燃料用量的安全样本均值在没有安全回合时为 `None`。连接、读档、计时和飞船访问故障单列；`max_infra_retries` 限制同一起点的重试次数。预算按每次尝试累计重置、实际返回的环境步、游戏秒数和墙钟秒数，含随后被丢弃的半个回合。模拟器转移、KSP 训练转移和评估转移分别计数；Mock 用 KSP 口径演练记账，导出的 `backend_source` 标为 `mock_ksp`。训练器用 `record_updates` 单列模型更新、策略更新和 GPU 小时，`as_dict()` 可导出，`+=` 可合并独立预算。想象步不计入真实交互。

实际游戏的录制与单回合入口见 [KSP 适配接口](../../docs/ksp-env.md#vector-episodes-and-replay)。
