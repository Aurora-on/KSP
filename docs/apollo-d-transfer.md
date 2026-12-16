# Apollo D 迁移实验复现说明

本页介绍离线实验。实际结果及适用范围见[验证记录](validation.md)。在仓库根目录按[智能体安装说明](../agent/README.md#安装与验证)准备环境。以下入口均在 CPU 上运行，不连接游戏。

## 数据、训练和执行

1. 历史采集时，模拟器策略、同种子行为克隆和脚本控制器在游戏中发出动作。采集器同时记录实测状态、实际执行动作、接触信号和时间。当前试飞的控制动作只来自待测策略。
2. `BodyFrameModel` 从 D 训练快照恢复网络。网络在机体系预测运动增量，用姿态将增量转换回任务系。角速度参与姿态积分。正确的运动学关系减少网络要学的内容，加速度等动力学响应仍来自训练数据。
3. `ActuatorDynamics` 冻结基础模型。它用当前指令和前两步指令拟合角速度及速度增量的修正。修正项只用于离线预测。拟合不读目标位置。训练使用第一次接地前的完整控制间隔，跨回合历史清零。
4. `descent_loss` 从模拟器训练分布取新的初态。策略在冻结的 D 世界模型里逐步决策，直到预计着地、越界、耗尽燃料或达到步数上限。距离、接近速度、倾角、角速度、过程代价和与初始策略的偏差共同约束训练。截断梯度时，前向轨迹仍会走到结束。
5. 导出文件仅含策略权重、网络定义、版本和接口。执行时原始策略直接接收任务约定的观测，不需要修正模型、参考策略、目标偏移量或附加动作规则。安全着陆要用模拟器或游戏中的完整接地和稳定阶段判定。

## 固定 12 架拟合

原始数据、历史 D 快照、初始策略、诊断日志和生成的模型均不随 Git 提交。以下相对路径适用于本次本地归档。换机器时需提供相同字节的归档，并按相同顺序加载。每个输出目录必须是新目录，以免改动已有证据。命令采用 Bash。

历史固定存档的 12 架在归档时标为 `validation`，本次转作训练。历史运行时的 15 架标为 `test`，本次专供开发选型。它们不再构成独立盲测。脚本拒绝把标为 `test` 的飞行放进拟合列表，也会检查训练和开发列表中的重复回放。

```bash
export KSP_LIVE=0
export PYTHONPATH=.
archive=reports/transfer-20261214
base=reports/review-20261214/neural/actor_study/D
dest=reports/apollo-transfer-reproduction
for s in 31 32 33
do
  python agent/scripts/fit_apollo_actuator.py \
    --checkpoint "$base/seed-$s/checkpoints/best.pt" \
    --train reports/ksp-paired-33-00-20261207/s3_online \
    --train reports/ksp-paired-33-00-bc-scripted-20261207/bc_seed33 \
    --train reports/ksp-paired-33-00-bc-scripted-20261207/scripted \
    --train reports/ksp-paired-fixed-rem4-20261207/s3_online \
    --train reports/ksp-paired-fixed-rem4-20261207/bc_seed33 \
    --train reports/ksp-paired-fixed-rem4-20261207/scripted \
    --train reports/ksp-paired-33-18-scripted-20261207/scripted \
    --development reports/ksp-zeroshot-runtime-s2026-20261207/s3_online \
    --development reports/ksp-zeroshot-runtime-s2026-20261207/bc_seed33 \
    --development reports/ksp-zeroshot-runtime-s2026-20261207/scripted \
    --output "$dest/s$s"
done
```

核对 `summary.json` 中每份回放的摘要、有效长度、模型摘要和微调前后的开发误差。输出的 `response.pt` 只匹配对应的基础模型。

## 扩展响应拟合

复现扩展模型时保留相同训练和开发列表。在上面的循环中加入参数 `--identification "$archive/pulses"` 并把输出改为 `--output "$dest/expanded/s$s"`。原始目录需要包含 `protocol.json`、`audit.json` 和审计清单列出的六个单轴试验文件夹。读取器复核文件摘要、指令、时间、接触状态及恢复记录，只接受被协议标成测量的单轴片段。另两段混合指令只用于诊断。新增片段不含着陆结果，不能作为着陆架次。

扩展拟合沿用固定数据的尺度。每段历史独立初始化，训练片段结束就停止生成监督窗口。输出目录中有 `response.pt` 和 `summary.json`。三份新权重可替代下方归档的 `expanded-context-XX-refined.pt`。替换时保持种子一致。

## 整段下降与平方距离续训

只用固定 12 架、直接从种子 33 的 D 策略开始时，运行以下命令。

```bash
python agent/scripts/train_apollo_descent.py \
  --initial-policy "$archive/panels/initial/D33.pt" \
  --member "$base/seed-33/checkpoints/best.pt" "$dest/s33/response.pt" \
  --updates 120 --batch 64 --save-every 10 --cut 0 \
  --output "$dest/Base"
```

六模型训练使用三个固定数据响应和三个扩展数据响应。后者额外使用六段单轴测量。要复现本轮种子 33 的 Affine 与 Squared，还需要 D9 初始策略和三份扩展响应权重。可使用本地已有的扩展响应，也可以按上节重新拟合。模型顺序决定了每个训练批次使用哪个模型。

```bash
members=(
  --member "$base/seed-33/checkpoints/best.pt" "$dest/s33/response.pt"
  --member "$base/seed-31/checkpoints/best.pt" "$archive/nonlinear/expanded-context-31-refined.pt"
  --member "$base/seed-32/checkpoints/best.pt" "$dest/s32/response.pt"
  --member "$base/seed-33/checkpoints/best.pt" "$archive/nonlinear/expanded-context-33-refined.pt"
  --member "$base/seed-31/checkpoints/best.pt" "$dest/s31/response.pt"
  --member "$base/seed-32/checkpoints/best.pt" "$archive/nonlinear/expanded-context-32-refined.pt"
)
python agent/scripts/train_apollo_descent.py \
  --initial-policy "$archive/branch/D9/s33/u40.pt" "${members[@]}" \
  --updates 120 --batch 64 --save-every 10 --cut 0 \
  --output "$dest/Affine"
python agent/scripts/train_apollo_descent.py \
  --initial-policy "$dest/Affine/u120.pt" "${members[@]}" \
  --updates 240 --batch 64 --save-every 20 --reset-seed 2612148 \
  --lr 4e-05 --quadratic --output "$dest/Squared"
```

检查输出 `plan.json` 的初始策略、每个模型、重置清单的 SHA-256 和优化设置。每份 `summary.json` 含逐次损失、实际想象步数、预计接地数和导出文件摘要。比较两次训练时直接比对状态字典中每个张量，序列化容器的摘要可能因文件名不同而变化。

## 独立核查已完成的试飞

读取原始日志及其对应的策略文件。以下示例读取第一批开发试飞中的一个已完成组合。

```bash
python agent/scripts/audit_apollo_diagnostic.py \
  "$archive/flights/linear/26121421_D9_0" \
  --checkpoint "$archive/branch/D9/s33/u40.pt"
```

入口逐步核对观测、推理、请求动作、实际动作、回报分项和物理帧。核查包括每批时间边界和不足一个完整控制周期的末步。它检查恢复后的暂停状态、名义重力、推力、质量与部件数。基础设施中断单列，不计算为着陆。程序能检查归档记录的一致性，无法替代对游戏内部实现的独立测量。
