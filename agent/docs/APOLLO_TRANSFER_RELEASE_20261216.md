# Apollo 因果记忆迁移、RQ2 严格消融与论文图表归档包说明

本交接包（`apollo-memory-transfer-20261216-v1.zip`）归档 2026 年 12 月 14–16 日完成的因果记忆修复（Fix-A/B + `M-Interp`）、58,050 局封签盲测、RQ2 严格同预算 5 组离线消融以及 `M01–M09` / `F01–F03` 实机 KSP 验收的冻结推理权重、脱敏证据表和论文核心矢量/位图图表。对应验收代码基线为 `main` 提交 [`4a6035e`](https://github.com/Aurora-on/KSP/tree/4a6035e)，详细实验记录见[因果记忆迁移报告](../../docs/apollo-memory-transfer-20261216.md)与[验证记录](../../docs/validation.md)。

> **资产隔离声明**：本压缩包仅含纯推理权重、脱敏 CSV/JSON 统计表、矢量/位图图表与独立校验脚本，**不含**任何 KSP 游戏本体资产、`.sfs` 存档、`.craft` 文件、远端主机路径或凭据。

## 整包与主力策略摘要

| 文件 | 类型 | 字节数 | SHA-256 |
| --- | --- | ---: | --- |
| `apollo-memory-transfer-20261216-v1.zip` | 完整发布压缩包（40 文件，24 份权重） | 3,714,383 | `593d1feb177dd1709387eaf18814a079a37a28c76f64a47dd276c0161d5a5d61` |
| `models/m_interp_s31_u240.pt` | `M-Interp`（`history_v2`, EMA `β=0.7`） | 109,038 | `89bfb786108bf620960c1df950ce82e0876f95dacbd685209bc8515f77b90355` |
| `models/m_interp_s32_u240.pt` | `M-Interp`（`history_v2`, EMA `β=0.7`） | 109,038 | `7ef880c81a0da7d24000468651a97f6104410a7aff05459df488adf41db5ab3f` |
| `models/m_interp_s33_u240.pt` | `M-Interp`（`history_v2`, EMA `β=0.7`） | 109,038 | `3dc7d6b0b833b246a7e4b8ea8bdf16145d335c07080ba8e0bc83cf1b6678d2b6` |
| `models/fcv_s31_u240.pt` | `FCV`（无记忆 `static_v1`） | 82,589 | `a29a6fe0d32c3ace0b6e2e434e397e4d1a4ed2d54cba7ed385eb83c9b9831eb8` |
| `models/fcv_s32_u240.pt` | `FCV`（无记忆 `static_v1`） | 82,589 | `08f35c2a42c3abd7ca505ec869c313a81875f367493fde43ef725fe408e13ce6` |
| `models/fcv_s33_u240.pt` | `FCV`（无记忆 `static_v1`） | 82,589 | `821bbe295e782f7f4b6a388244d80b658e54ea1b5586496a556de14b8514e18e` |
| `models/sq_s31_u240.pt` | `Sq`（无记忆 `static_v1`） | 82,589 | `3e7ca4c515b5b10c455029a0feba9a5caba9edae20ed764720a66046697a48b1` |
| `models/sq_s32_u240.pt` | `Sq`（无记忆 `static_v1`） | 82,589 | `ceb7745b40bf87aca559d9ab9790eca80704f7a891fd8e9f8a374a4f12649200` |
| `models/sq_s33_u240.pt` | `Sq`（无记忆 `static_v1`） | 82,589 | `ffbce4b81b486edaf2062dcafb9cb7800db57e2b3ac687a81263e827cf2f2a4b` |

包内另附：
- `models/rq2_strict/`：严格同预算 RQ2 消融 5 组 × 3 种子共 15 份验证选中权重（`A/B/C/D_frozen/D_adapted`）。
- `evidence/`：`rq2_scorecards.csv`、`rq2_paired.csv`、`rq2_budget.csv`、`blind_scorecards.csv`、`blind_paired.csv` 及脱敏的 `live_ksp_summary.json`（含 `M01–M09` 与 `F01–F03` 实测汇总及协议摘要）。
- `figures/`：4 张论文核心图（均同时提供矢量 `.svg` 与 300 dpi `.png`）：
  - `fig1_training_fix`：幻觉地面缓冲、接触索引棘轮反转与 Fix-A/B 双域收敛；
  - `fig2_rq2_strict_ablation`：严格同预算 RQ2 5 组对比与 10k Bootstrap 因果区间；
  - `fig3_blind_58k_pareto_ood`：58,050 局封签盲测双冠军帕累托前沿与 11 工况热图；
  - `fig4_live_ksp_summary`：实机 KSP `M01–M09` 落点、`F01–F03` 高重力配对权衡与触地油门瞬态。

## 解包后离线核验

在已安装 `./simulator` 与 `./agent` 的 Python 3.12–3.14 虚拟环境中执行（全程断网、`KSP_LIVE=0`）：

```bash
bundle=apollo-memory-transfer-20261216-v1.zip
shasum -a 256 "$bundle"
# 593d1feb177dd1709387eaf18814a079a37a28c76f64a47dd276c0161d5a5d61
python -m zipfile -e "$bundle" .
cd apollo-memory-transfer-20261216-v1
shasum -a 256 -c SHA256SUMS
KSP_LIVE=0 python verify_release_bundle.py .
```

离线验收结果：`VERIFIED OK: 40 files, 24 checkpoints, max_action_err=0.0e+00`（全部 24 份权重通过 `mun_agent.policy.load_policy(..., expected_config=SimConfig.load_default())` 加载，8 步参考序列推理最大绝对差 `0.0`，且 `reset()` 完整清零 `steps`/`ground_steps`/`memory`）。

## 策略调用示例（支持 `M-Interp` `HistoryPolicy` 与 `FCV` 静态策略）

```python
from mun_agent.policy import load_policy
from mun_lander import SimConfig

policy = load_policy("models/m_interp_s31_u240.pt", device="cpu", expected_config=SimConfig.load_default())
policy.reset()
# 每步传入 14 维观测 obs 与布尔接触标记 contact
action = policy(obs, contact=bool(info["contact"]))
```

## GitHub Release 上传说明

压缩包位于本地 gitignored 路径 `reports/closure-20261216/stage3-release-and-figures/apollo-memory-transfer-20261216-v1.zip`，配套发布说明位于同目录 `apollo-memory-transfer-20261216-v1/RELEASE_NOTES.md`。在 GitHub 仓库 Releases 页面新建 Tag `apollo-memory-transfer-20261216-v1`（指向最新 `main`）并上传上述 `.zip` 与 `.zip.sha256` 即可完成公开归档。
