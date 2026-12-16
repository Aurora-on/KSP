# 恢复 Apollo 着陆基座

基座是 KSP 能在飞行场景中加载的命名快照（`.sfs`）。`.craft` 保存装配结构，可用于重建飞船；轨道、地理位置、速度和支腿部署状态要在游戏中建立。公开 Release 的策略包只含模型权重和评估资料。

## 有原始快照

在原游戏存档或备份中查找 `Mun landing-apollo-candidate-140p5-100m-legs.sfs`。在 macOS 上运行以下命令，对照项目登记的 SHA-256。匹配后，把文件按原名复制到本机 KSP 的 `saves/<活动存档>/`，保留已有文件。历史飞船名是“阿卡佩罗-登录器”。[原基座清单](../configs/ksp_assets.toml)

```sh
shasum -a 256 "Mun landing-apollo-candidate-140p5-100m-legs.sfs"
# 82d5e9305db9005daedc2916e9efa5dd387b56db16fcc2ef15fd3cc9cfb54088
```

## 从原厂飞船重建

1. 在单独的沙盒存档打开 Making History 的 **Acapello**。原厂文件相对 KSP 安装目录为 `GameData/SquadExpansion/MakingHistory/Ships/VAB/Acapello.craft`。同一着陆级也见于 `GameData/SquadExpansion/MakingHistory/Missions/Acapello 13/Ships/VAB/Apollo 11.craft`。如果在装配大楼的载入列表中找不到 Acapello，可将原厂 .craft 的副本放入新沙盒的 `saves/<活动存档>/Ships/VAB/`，再从装配大楼载入。该飞船包含助推级和指令舱，后续需要分出着陆级。
2. 把组合体送入 **Mun** 轨道；沙盒测试也可在游戏调试菜单用 **Set Orbit** 选 Mun。分级前确认 MEM 舱已有驾驶员。在油门归零时分离连接 Terrier 的分离器，切换到 MEM 着陆级，确认它已与指令舱及其余级分开。在游戏中用 **Rename Vessel（重命名飞船）** 将这艘活动飞船命名为 **`阿卡佩罗-登录器`**。请直接复制此名称，其中是“登录器”和半角连字符，准备脚本会逐字核对。激活本级唯一的 Terrier，保持油门为零，打开起落架并等到四条支腿完全展开。若从 VAB 单独取出着陆级，可先在副本里将 MEM 舱设为根部件，再移除 Terrier 另一侧的分离器及火箭，其余附件按下表逐项核对。

   | 原厂着陆级的 46 个部件 | 数量 |
   | --- | --- |
   | Terrier、1.875 m 储箱（`Size1p5.Tank.01`）、MEM 舱、小型对接口 | 各 1 |
   | `Panel0` 板、球形单组元箱、微型支腿、电池包、燃料电池 | 12、8、4、4、3 |
   | `HighGainAntenna5` 天线、`SurfAntenna` 天线、结构方块、伸缩梯 | 2、1、1、1 |
   | 重力仪、加速度计、温度计、气压计、地表扫描仪、神秘黏液实验 | 各 1 |

   两份原厂装配文件的着陆级都有 153 单位 LiquidFuel、187 单位 Oxidizer、90 单位 MonoPropellant。按原厂密度分别得到 **1,700 kg 主推进剂**及 **360 kg 单组元推进剂**。46 件标称空质量合计 2,798.5 kg，装满两类推进剂为 **4,858.5 kg**。模拟器将单组元计入干质量，故其口径为 3,158.5 kg。Terrier 真空推力 60 kN，比冲 345 s。这些值可用于在轨核对。[标定记录](validation.md)

3. 保持正确的独立着陆级为活动飞船，在 Flight 场景启动 kRPC。从仓库根目录运行下列命令，选择一个尚未使用的快照名。`--save-dir` 必须指向 KSP 主机当前打开、脚本也能读写的活动存档目录，目录内应有 `persistent.sfs`，文件系统须支持硬链接。脚本会补满资源、移动当前飞船、重载快照并暂停游戏。如果填错目录，按错误消息中的临时文件名在游戏的实际活动存档中查找。目标是 Mun 纬度 0°、东经 140.5°，机体推力轴朝局部正上方。原基座曾请求靶心上方 120 m、零速度，实际读回高度 86.553 m、垂直速度 −10.987 m/s；这两组数分别用于定位和对照。[基座清单](../configs/ksp_assets.toml)

   ```sh
   save_dir="/实际的/Kerbal Space Program/saves/活动存档"
   save_name="Apollo-rebuilt-140p5-v1"
   python scripts/prepare_apollo_base.py --save-dir "$save_dir" --save-name "$save_name"
   shasum -a 256 "$save_dir/$save_name.sfs"
   ```

## 验收新快照

重新载入新快照，保存实测参数与随机起点报告。显式指定 Apollo 任务配置，确保报告记录正确的飞船和靶点。命令中的变量沿用上节，报告存放在本机 `reports/`。

```sh
python scripts/measure_candidate.py --config configs/mun_landing.toml --save-name "$save_name" --output reports/apollo-rebuilt-craft.json
python scripts/generate_initial_state_bank.py --config configs/mun_landing.toml --base-save "$save_name" --count 5 --seed 33 --output reports/apollo-rebuilt-starts.json
```

- **构型与控制。** 核对满载质量、燃料、发动机和四腿部署，比较任务机体系惯量与原测量值 (3374.0, 3476.9, 2755.3) kg·m²。检查测量报告的 `contact_clearance_offset_m`。适配器按当前飞船已展开支腿的几何和倾角计算质心至触地面的垂直偏移；读数为零时应先检查支腿数据。用可逆控制探针复核 pitch/yaw/roll 的符号与增益。[控制探针](../scripts/probe_controls.py) · [历史标定](validation.md)
- **随机起点。** 每次记录请求状态、实际读回状态及误差。靶点东、北偏移各 ±30 m，离地 80–120 m，水平两轴速度各 ±2 m/s，向上为正的垂速 −8 至 −3 m/s，倾角至多 12°，角速度模至多 0.05 rad/s。任一读回状态超界均算复位失败。五次冒烟后仍须按协议作正式复位验证。[初态配置](../configs/mun_landing.toml) · [实验协议](experiment-protocol.md)
- **闭环着陆。** 新快照可由 `scripts/run_ksp_episode.py --apollo --save-name "$save_name"` 载入。实测须指定控制器、随机起点和记录目录，例如下列脚本控制器回合。核查首次触地总速度 ≤2 m/s、倾角 ≤10°、角速度 ≤0.2 rad/s，并确认飞船及关键部件完好、随后连续稳定 5 s；入靶另按 5 m 半径记录。近地基座自身的垂速与随机初态分布不同，评估以本回合读回的随机起点为准。[任务契约](task-spec.md)

```sh
python scripts/run_ksp_episode.py --apollo --save-name "$save_name" --controller scripted \
  --initial-state-seed 33 --require-initial-envelope --record-dir reports/apollo-rebuilt-scripted
```

将新快照名、SHA-256、游戏版本、原厂来源、测量报告及回合结果作为一条新的验收记录。原 SHA-256 用于识别历史快照；重建快照的来源和实测结果需能独立追溯，游戏资产留在本机。

## OOD 变体下降基座

`configs/ksp_assets.toml` 的 `base.ood_I` / `base.ood_W` 登记了高惯量和高质量变体。两个变体的 orbit 源存档是 `Mun Landing-I-orbit` / `Mun Landing-W-orbit`；先用 KSP 载入对应 source 存档，再创建新的下降基座：

```sh
python scripts/prepare_apollo_base.py --asset ood_I \
  --save-dir "$save_dir" --save-name "Mun landing-apollo-ood-I-descent"
python scripts/prepare_apollo_base.py --asset ood_W \
  --save-dir "$save_dir" --save-name "Mun landing-apollo-ood-W-descent"
```

这两个 asset 的 `fill_resources = false`，用于保留 I 的外挂油箱燃料分布和 W 的 60 units Ore；不要对变体调用 `Debug.fill_all_resources()`。验收时使用带 `--asset` 的运行入口：

```sh
python scripts/run_ksp_episode.py --apollo --asset ood_I \
  --controller scripted --require-initial-envelope --max-steps 1200
python scripts/measure_candidate.py --config configs/mun_landing.toml \
  --save-name "Mun landing-apollo-ood-I-descent" --output reports/ood-I-descent.json
```

I/W 的实测质量、惯量、save hash 和 scripted 验收结果见[验证记录](validation.md#2026-12-16--apollo-iw-ood-variant-mass-and-inertia-measurements)。
