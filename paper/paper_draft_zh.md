# 面向少样本六自由度着陆迁移的接触安全世界模型想象与因果记忆控制

> **排版规划**：本文严格按 ICML 双栏正文 8 页上限编排（正文与图表说明约 6,700 中文字符 + 5 张双栏英文主图 + 2 张主表，对应标准 ICML 双栏约 7.7–8.0 页；影响声明与 27 篇参考文献不计入 8 页正文上限）。正文采用中文便于审阅修订，全部图表遵循 ICML 英文学术规范。

---

## 摘要

将仿真器中预训练的六自由度（6-DOF）行星动力下降策略迁移至高保真目标物理引擎或真实飞行器，面临极少真机试飞预算与跨工况物理失配的双重难题。受近期基于单一可微世界模型实现高效解析梯度策略优化的进展启发，本文提出一种**接触安全可微世界模型想象与因果记忆控制框架**。该方法首先在源仿真器上预训练体坐标系 $\mathrm{SO}(3)$ 等变世界模型与安全先验策略；随后仅利用目标引擎的 **6–12 次**真实着陆轨迹，冻结源物理主干并辨识含因果指令滤波与非线性启动门控的结构化执行器残差，将 6.4 秒开环速度漂移由 $3.58\text{ m/s}$ 降至 $0.29\text{ m/s}$。针对刚体触地边界的解析梯度病态，本文提出零前向漂移的接触特征梯度截断、运动学子步触地插值与三次 Hermite 平滑制动包络，彻底消除可微想象中的近地超速失稳。进一步地，我们在连接源域与目标域的连续残差域随机化上，采用平移与偏航不变的 16 维体坐标系单步响应编码与因果指数滑动平均（Causal EMA）注入策略首隐藏层，无需外部参数估计器即可实现单飞在线自适应。实验表明：在严格匹配预算的缩放对照中，适配世界模型想象仅需 **6 次**真实轨迹即取得 **91.28%** 目标命中率（12 次达 **97.89%**），领先同数据离线回放 **+80.89 至 +87.94 个百分点**；在 123,300 次全新起点盲测的严格 $2\times 2$ 因子对照中，本文方法在**全部超出训练支持区间**的四轴分布外扰动上取得 **99.69%** 命中率且 **0 次超速坠毁**，较同分布重训的无记忆静态策略高出 **+34.61 个百分点**（1,246 胜 0 负），并揭示了因果记忆与连续域随机化间的正向协同效应（**+4.92 pp**）；在 Kerbal Space Program (KSP 1.12.5) 实时引擎的 30 次闭环实飞中，本文策略实现 **15/15（100%）** 安全精确着陆，同起点配对实飞同步复现了 6 飞想象对离线回放的 **3/3 vs 0/3** 压倒优势及对同分布静态策略 **$-3.19\text{ m}$** 的误差降幅。

---

## 1 引言

六自由度（6-DOF）行星动力下降与定点软着陆是空间自主控制与机器人学中的典型安全关键任务：着陆器须在有限推进剂预算内同步完成姿态机动、水平消偏与末段低速软着陆，任何超速撞击或倾覆都将导致任务彻底失败（Açıkmeşe & Ploen, 2007；Gaudet et al., 2020）。经典凸优化制导强依赖精确动力学模型，在未建模执行器延迟、结构偏心力矩或飞行中突发重力、推力与惯量偏移下易显著退化。

近年来，基于可微世界模型与解析梯度反向传播的策略优化展现出跨越式样本与算力效率。DreamerV3（Hafner et al., 2025）、TD-MPC2（Hansen et al., 2024）与 PWM（Georgiev et al., 2025）证明正则化世界模型能够构造比真实物理更平滑的优化曲面以支撑一阶策略梯度；最新的 **SuperMimic**（Liao et al., 2026）进一步表明，利用单一可微刚体世界模型结合时序反向传播（BPTT），可将大规模全身运动控制的训练算力较无模型强化学习降低三个数量级并实现零样本真机迁移；在航天领域，DreamLander（Nehma et al., 2026）也初步验证了世界模型在单仿真器六自由度行星着陆中的潜力。然而，当这一可微世界模型范式面对**极少目标样本的 Sim-to-Real 航天着陆迁移**时，仍存在三个核心瓶颈：

1. **极少目标轨迹下的迁移与域特化矛盾**：高保真目标系统往往仅允许采集 6–12 次试飞轨迹，既不足以从零训练或支撑静态离线回放，又会使常规全量微调的无记忆策略严重过专化于标定目标域，丧失对源动力学及未知扰动工况的泛化能力。
2. **刚体触地界面的解析梯度病态**：在富含刚体碰撞的系统中，直接穿越接触不连续面的解析梯度常出现方向失真或高方差（Xu et al., 2022；Suh et al., 2022；Onoda et al., 2026）。我们在着陆想象中发现，接触感知特征反传会诱发高达 $4.61\times$ 的近地虚假上升加速度梯度，而离散固定步触地损失会将触地时刻前移并推高撞击速度。
3. **宽域随机化对无记忆策略的反噬效应**：面对超出训练包络的重力、推力、质量与转动惯量偏移，单纯拓宽域随机化区间反而会迫使无记忆前馈策略做出更保守折中，亟需轻量化在线因果记忆以实时辨识动力学失配（Kumar et al., 2021；Gu et al., 2024）。

为在贴近真实航天工程复杂度下严格评测，本文选用 **Kerbal Space Program (KSP 1.12.5)** 作为黑盒目标物理引擎。KSP 基于多部件刚体物理内核，原生具备零件偏心导致的俯仰力矩偏置、多步执行器响应滞后、弹性支腿碰撞反弹及推进剂消耗带来的质量–惯量时变耦合，已成为航天自主控制研究的重要开放测试基准——例如 MIT Lincoln Laboratory 构建的 SpaceGym / KSPDG 航天微分博弈平台（Allen et al., 2023）及基于 KSP 的自主航天器大模型控制基准（Carrasco et al., 2025）。与面向轨道博弈的既有基准不同，本文聚焦对接触安全性与 10 Hz 闭环精度要求更严苛的六自由度定点动力软着陆。

面向上述挑战，本文提出一套端到端学习与控制框架（图 1），主要贡献如下：

- **少样本结构化残差世界模型与数据缩放验证**：提出冻结体坐标系源主干与低参数因果执行器残差的解耦结构，揭示 0–12 次真实 KSP 轨迹下的缩放曲线——仅 6 次轨迹（1,929 步转移）即通过适配想象达到 **91.28%** 命中率，并在真实 KSP 闭环中以 **3/3 vs 0/3** 验证对同数据离线回放的决定性优势。
- **零前向漂移的接触安全可微想象目标**：定位并量化了着陆世界模型中的近地伪上升梯度与离散触地偏移两类病态机制，提出接触特征梯度截断、运动学子步触地插值与三次 Hermite 平滑制动包络，实现高难度扰动下 **0 次超速坠毁**。
- **因果记忆与连续域随机化的协同发现及严格外推实证**：在 123,300 次全新起点盲测中，以严格 $2\times 2$ 因子对照证明连续残差域随机化损害无记忆静态策略（$-3.53\text{ pp}$）却增强因果 EMA 记忆策略（$+1.39\text{ pp}$，协同交互 **$+4.92\text{ pp}$**），在**全部严格超出训练支持区间**的四轴 OOD 工况上实现 **99.69%** 命中（领先同分布静态策略 **$+34.61\text{ pp}$**，1,246 胜 0 负）；并在 30 次真实 KSP 1.12.5 实飞中取得 **15/15（100%）** 安全精确着陆。

---

## 2 相关工作

**行星动力下降与学习型制导。** 经典凸优化方法在参数精确已知时具备收敛保证（Açıkmeşe & Ploen, 2007），但难以应对未建模执行器与构型失配。深度强化学习已被引入六自由度动力下降闭环控制（Gaudet et al., 2020），最新的 DreamLander（Nehma et al., 2026）进一步在单仿真器中应用 DreamerV3 验证了世界模型着陆的精度优势。不同于上述工作局限于单一仿真环境内的从零训练，本文解决**跨引擎极少样本（6–12 飞）迁移**以及**超越训练支持区间的四轴物理外推**难题。

**可微世界模型与接触梯度平滑。** 通过可微动力学或潜空间模型回传一阶解析梯度能显著超越零阶强化学习的样本与算力效率（Heess et al., 2015；Janner et al., 2019；Hafner et al., 2020, 2025；Hansen et al., 2024；Georgiev et al., 2025）。**SuperMimic**（Liao et al., 2026）证明单一可微刚体世界模型配合 BPTT 可实现千倍级算力加速与人形全身真机迁移；SHAC（Xu et al., 2022）、Suh et al. (2022) 与最新的 DDCG（Onoda et al., 2026）系统刻画了接触不连续性对一阶策略梯度的方差与偏差影响。在梯度解耦方面，DiffMJX（Paulus et al., 2026）提出保留前向刚性接触真实性并在反向引入平滑代理梯度，D.Va（You et al., 2025）验证了反向计算图选择性截断的正则化收益。本文与上述进展呼应并互补：针对学习型残差世界模型中的着陆接触界面，揭示了接触特征反传导致的近地伪上升梯度与离散索引偏移，并给出零前向漂移的截断与子步平滑解。

**残差动力学对齐与在线自适应。** 域随机化（Tobin et al., 2017；Peng et al., 2018）与残差控制（Johannink et al., 2019）是 Sim-to-Real 的基础范式。近期 **ASAP**（He et al., 2025）学习真机–仿真残差动作模型以对齐灵巧人形物理，**FADA**（Xie et al., 2026）探索了基于动力学对齐的少样本域适应；在线适应方面，RMA（Kumar et al., 2021）与去噪世界模型学习 DWL（Gu et al., 2024）利用历史观测隐式编码未建模物理属性。本文在结构化少样本残差世界模型之上引入连续残差域随机化与线性衰减的因果 EMA 记忆，首次以 $2\times 2$ 受控因子实验揭示记忆与随机化宽度之间符号相反的交互机制。

---

## 3 方法

![Figure 1: Overall architecture of the proposed contact-safe world-model imagination and causal memory control framework.](figures/icml_fig1_architecture.png)

**图 1**：方法总体架构。（1）源仿真器体坐标系世界模型与安全先验策略预训练；（2）基于 6–12 次真实 KSP 轨迹的结构化因果执行器残差适配与连续残差域随机化；（3）融合接触特征梯度截断、子步触地平滑与 16 维体坐标系响应因果 EMA 隐藏层注入的端到端策略训练；（4）基于锁步实时桥接的 KSP 1.12.5 物理引擎闭环部署。

### 3.1 六自由度着陆任务与几何对称性

在右手法东–北–天（ENU）坐标系下考虑月球六自由度着陆器（满载质量 $m_0 = 4{,}858.5\text{ kg}$，含 $1{,}700\text{ kg}$ 主推进剂，主推力 $60\text{ kN}$，比冲 $345\text{ s}$），控制周期 $\Delta t = 0.1\text{ s}$（$10\text{ Hz}$），底层物理步长 $20\text{ ms}$。控制器仅接收纯机载观测 $s_t \in \mathbb{R}^{14}$（相对靶点位置 $\mathbf{p}_t$、速度 $\mathbf{v}_t$、姿态四元数 $\mathbf{q}_t$、体轴角速度 $\boldsymbol{\omega}_t$ 与推进剂质量）及触地布尔信号 $c_t \in \{0, 1\}$，输出四维连续原生控制量 $u_t = (\tau_t, \delta^{\text{pitch}}_t, \delta^{\text{yaw}}_t, \delta^{\text{roll}}_t) \in [0,1]\times[-1,1]^3$。

**评估判定**：首次稳定触地后连续 $5\text{ s}$ 无结构损毁，且触地瞬时合速度 $\|\mathbf{v}_{\text{td}}\| \le 2.0\text{ m/s}$、倾角 $\theta_{\text{td}} \le 10^\circ$、角速率 $\|\boldsymbol{\omega}_{\text{td}}\| \le 0.2\text{ rad/s}$，记为**安全着陆（Safe）**；若同时满足水平误差 $\|\mathbf{p}_{\text{td}, xy}\| \le 5.0\text{ m}$，记为**安全命中（Safe-in-Target）**。利用绕天顶轴的 $\mathrm{SO}(2)$ 偏航对称性，我们将水平状态投影至航向对齐坐标系作为策略输入，并令世界模型在体坐标系下预测状态增量，从结构上消除偏航角泛化误差。

### 3.2 机体系世界模型与结构化因果执行器残差

直接从少量目标轨迹拟合黑盒深度动力学极易过拟合。因此，我们将一步可微转移模型解耦为**冻结的体坐标系源物理主干** $f_\phi^{\text{src}}$ 与**低参数结构化因果执行器残差** $g_\psi^{\text{act}}$。首先，由两行可学习 Softmax 归一化的三抽头因果有限脉冲响应（FIR）滤波器（分别对应主油门通道与三轴姿态通道）生成延迟对齐后的等效指令 $\bar{u}_t = \sum_{k=0}^{2} w_k u_{t-k}$（$\sum_k w_k = 1, w_k > 0$）输入冻结源主干；随后叠加结构化体轴加速度与角加速度修正：

$$(\Delta \mathbf{v}^{\text{body}}_t, \Delta \boldsymbol{\omega}^{\text{body}}_t) = f_\phi^{\text{src}}(\tilde{s}_t, \bar{u}_t) + \alpha \cdot \Phi\!\big(\tilde{s}_t, \{u_{t-k}\}_{k=0}^{2}\big)\, W_{\text{res}},$$

其中 $\alpha \in \mathbb{R}$ 为残差强度标量（源域 $\alpha=0$，标定目标域 $\alpha=1$），特征基 $\Phi$ 由油门–姿态交叉项、可学习方向门控非线性启动基 $\mathrm{ReLU}(\mathbf{a}^\top \mathbf{d}_j)\,\sigma((\mathbf{a}^\top \mathbf{d}_j - \tau_j)/\kappa)$（刻画真实推力器死区与非线性启停）及体坐标系速度/姿态上下文线性拼接而成，姿态则经 $\mathrm{SO}(3)$ 指数映射 $\mathbf{q}_{t+1} = \mathbf{q}_t \otimes \exp(\frac{1}{2}\boldsymbol{\omega}_t \Delta t)$ 积分以严格保持单位四元数流形。

源主干 $f_\phi^{\text{src}}$ 在源仿真器预训练后完全冻结（15 步源域速度漂移由 $0.486$ 降至 $0.030\text{ m/s}$）；由于残差模块仅含极少量结构化物理参数，仅凭目标引擎采集的 **6–12 次着陆轨迹**即可稳健辨识出 $0.1\text{–}0.2\text{ s}$ 指令延迟与体轴俯仰力矩偏置（实测 $+0.0314\text{ rad/s}^2$），在 12 飞标定下将目标域 6.4 秒开环速度误差由 $3.578\text{ m/s}$ 降至 $0.285\text{ m/s}$（留出轨迹亦由 $3.210$ 降至 $0.381\text{ m/s}$）。

### 3.3 接触安全可微想象与连续残差域随机化

在可微世界模型内展开长视野轨迹并回传解析策略梯度时，刚体触地边界会诱发两类严重病态（第 4.4 节定量验证）：（1）接触特征的反向梯度会在近地高度诱发 $4.61\times$ 虚假上升加速度，促使策略依赖虚假缓冲而过早减推；（2）按离散首次触地步 $t_{\text{td}} = \min\{t : z_t \le 0\}$ 施加终态损失会推动触地时刻前移，反而推高撞击速度。为此，我们设计**接触安全想象目标** $\mathcal{L}_{\text{safe}}(\theta)$：

- **零前向漂移的接触特征梯度截断**：参照前向真实物理与反向平滑梯度解耦的思想（Paulus et al., 2026；You et al., 2025），在冻结世界模型每步前向推理中对所有近地/接触辅助特征施加 $\tilde{c}_t = \mathrm{sg}(c_t)$，在保持前向轨迹逐比特等价的前提下彻底阻断近地伪上升梯度。
- **运动学子步触地插值与平滑制动包络**：对首次跨地步前的最后空中状态 $(z_{t-1}, v_{z,t-1})$，计算保留高度与垂速解析梯度的有界子步触地比例 $\gamma = \mathrm{clip}\!\big((z_{t-1} - \varepsilon_{\text{gnd}})/(-v_{z,t-1}\Delta t),\, 0,\, 1\big)$，在可微线性插值触地状态 $\mathbf{x}_{\text{td}} = (1-\gamma)\mathbf{x}_{t-1} + \gamma \mathbf{x}_t$ 上评估速度、倾角、角速率与落点损失；同时沿末段路径对低于 $H_{\text{brk}} = 10\text{ m}$ 的高度采用三次 Hermite 平滑窗 $w(z) = 3\tau^2 - 2\tau^3$（$\tau = \mathrm{clip}((H_{\text{brk}} - z)/2,\, 0,\, 1)$）施加梯形积分制动包络惩罚：

$$\mathcal{L}_{\text{brake}} = \frac{w_{\text{brk}}\Delta t}{2}\sum_{t} \Big(r_{\text{brk}}(\mathbf{x}_t) + r_{\text{brk}}(\mathbf{x}_{t+1})\Big), \qquad r_{\text{brk}}(\mathbf{x}) = w(z)\,\max\!\Big(0,\; \|\mathbf{v}\| - \sqrt{v_{\text{lim}}^2 + 2 a_{\text{dec}} z}\Big)^2,$$

其中 $v_{\text{lim}} = 1.35\text{ m/s}$、$a_{\text{dec}} = 0.60\text{ m/s}^2$，在 $z=10\text{ m}$ 处一阶连续无跳变；并加入相对源安全先验 $\pi_{\text{ref}}$ 的动作锚定项 $\lambda_{\text{anc}}\|\pi_\theta - \pi_{\text{ref}}\|^2$ 防止想象更新偏离安全流形。

为克服单标定域过专化，想象训练采用**连续残差域随机化（Continuous Residual DR）**：每条虚拟轨迹从连续区间采样 $\alpha \sim \mathcal{U}[-0.2, 1.3]$，并在重力 $[0.8, 1.2]\times$、推力 $[0.85, 1.15]\times$、质量 $[0.9, 1.1]\times$ 与惯量 $[0.6, 1.8]\times$ 的紧凑物理盒内以 50% 概率施加单轴扰动、50% 概率施加四轴联合扰动。值得注意的是，第 4.3 节的全部 8 组四轴 OOD 测试点均**严格位于上述训练区间之外**，构成真正的零样本物理外推考验。

### 3.4 $\mathrm{SE}(2)$ 不变因果 EMA 记忆策略与锁步实时部署

为使冻结策略无需外部参数估计器即可在飞行初期实时感知未知动力学偏移，我们构建了平移与偏航严格不变的**因果指数滑动平均（Causal EMA）记忆策略** $\pi_\theta$。在每步 $t \ge 1$，先提取 16 维体坐标系单步响应向量：

$$\xi_t = \big[\, u_{t-1},\; \boldsymbol{\omega}_{t-1},\; \mathbf{R}_{t-1}^\top \hat{\mathbf{e}}_z,\; \mathbf{R}_{t-1}^\top(\mathbf{v}_t - \mathbf{v}_{t-1}),\; \boldsymbol{\omega}_t - \boldsymbol{\omega}_{t-1} \,\big] \in \mathbb{R}^{16},$$

它直接刻画飞行器对上一拍指令的体轴线加速度与角加速度响应。经 $\mathrm{asinh}((\xi_t - \mu)/\sigma)$ 平滑归一化后，冻结单步编码器（`3,024` 参数，零先验隐状态调用）输出瞬时动力学特征 $e_t$，再经固定衰减系数 $\beta = 0.7$ 的线性因果低通滤波在线聚合，并通过**零初始化线性投影 $W_m$ 注入偏航不变主干 MLP（宽度 128）的首隐藏层预激活**：

$$h_t = \beta h_{t-1} + (1 - \beta) e_t, \qquad \mathbf{z}^{(1)}_t = \sigma\!\big(W_0 \tilde{s}_t + b_0 + W_m h_t\big), \qquad u_t = \tanh\!\big(f_{\text{out}}(\mathbf{z}^{(1)}_t)\big).$$

零初始化隐藏层注入带来两大优势：（1）优化起点与源安全先验完全恒等，避免初期策略震荡；（2）相较直接线性叠加至动作输出，隐藏层融合允许记忆状态随当前高度与姿态非线性调制推力和姿态控制增益（整网仅 `22,532` 可训练参数，对比同宽静态策略为 `19,460`）。相较完整循环网络（Cho et al., 2014），线性衰减递归在长视野可微想象中无梯度发散风险且自然抑制单步传感噪声。

在真实 KSP 1.12.5 引擎部署时，我们构建了批量 kRPC **锁步实时同步桥接**：每个控制周期严格对齐 5 个 $20\text{ ms}$ 物理步（$0.1\text{ s}$），单次往返完成观测读取与指令写入，全量实飞中实现 $0$ 步时钟漂移与 $0.0$ 离线回放动作误差。

---

## 4 实验

### 4.1 实验设置与评估协议

**全新起点盲测面板（123,300 次独立仿真评测）。** 全部主评测在独立于训练与选模的全新起点面板上进行（3 组随机种子，配对差异采用 10,000 次起点分块配对自助法计算 95% 置信区间）：（1）**面板 A（300 起点 × 3 种子）**覆盖源仿真器（$n=900$）与双组独立标定目标动力学（$n=1{,}800$）；（2）**面板 B（150 起点 × 3 种子）**在目标动力学上施加严格超出训练支持区间的四轴 8 档单轴外推扰动——重力 $1.25\times, 1.35\times$（训练上限 $1.2\times$）、推力 $0.80\times, 0.75\times$（训练下限 $0.85\times$）、惯量 $2\times, 3\times$（训练上限 $1.8\times$）、质量 $0.85\times, 1.15\times$（训练范围 $[0.9, 1.1]\times$），四轴 OOD 共 $n=3{,}600$，另设三档俯仰力矩偏置测试（$+0.035, +0.055, +0.075\text{ rad/s}^2$，$n=1{,}350$）。

**对照基线。** （1）**少样本预算缩放对照**（0、3、6、9、12 次真实 KSP 轨迹，对应 0–3,818 步转移，统一 240 次 Adam 更新，Kingma & Ba, 2015）：`Scratch-Replay`（优势加权回归 AWR，Peng et al., 2019）、`Scratch-Imagine`、`Pretrain-Replay`、`Source-WM Imagine`（未适配源模型）与 `Pretrain + Adapted-WM Imagine`；（2）**严格 $2\times 2$ 因子对照（记忆架构 × 域随机化分布）**：在逐元素相同的 7,680 个训练起点、240 次更新、双路展开与接触安全目标下，对比 `Static-Binary`、`Static-Interp`、`Ours (Binary-DR)` 与 `Ours (Causal)`（透明说明：静态策略含 19,460 可训参数，记忆策略含 22,532 可训参数 + 3,024 冻结编码器参数），另设推理期屏蔽记忆（`Ours (No-Mem)`）及强节油静态参考（`Ours-Static (Fuel)`、`Static-L2`）；（3）**真实 KSP 1.12.5 实时引擎闭环对照**（累计 30 次全审计实飞）。

### 4.2 少样本预算缩放与世界模型想象对照

![Figure 2: Few-shot sample-efficiency scaling curve across 0 to 12 real KSP flights and paired causal contrasts.](figures/icml_fig2_rq2_ablation.png)

**图 2**：少样本预算缩放与同预算因果对照（全新面板 A，$n=1{,}800$，固定更新终点，阴影与误差棒为 10,000 次配对自助法 95% 置信区间）。（a）0、3、6、9、12 次真实 KSP 轨迹下的安全命中率曲线；（b）关键因果对比的配对差值与 95% 置信区间。

图 2 系统揭示了极少目标样本下的迁移规律：（1）**源预训练先验决定基础安全性**——在 0–12 飞所有档位，从零训练的 `Scratch-Replay` 与 `Scratch-Imagine` 安全率均为 **0.0%**（0/1,800），而预训练分支在零目标样本下即保持 **100.0%** 安全率（标定目标域命中率仅 **3.06%**）；（2）**仅需 6 次真实轨迹即可通过适配想象跨越 90% 命中门槛**——随轨迹数由 0 增至 3、6、9、12 飞，`Pretrain + Adapted-WM Imagine` 目标命中率迅速跃升至 **63.67%**、**91.28%**、**97.44%** 与 **97.89%**（9 至 12 飞趋于饱和，增量仅 $+0.44\text{ pp}$），远超同数据离线回放 `Pretrain-Replay`（6.44%–11.39%，6 飞领先 **+80.89 pp** $[+77.72, +84.00]$，12 飞领先 **+87.94 pp** $[+85.11, +90.72]$）以及未适配的 `Source-WM Imagine`（1.17%，差距 **+96.83 pp**）；（3）**单一目标域想象引发域特化退化**——随着标定域精度升至 97.89%，无记忆静态策略在源仿真器上的命中率由初始 **99.9%**（899/900）暴跌至 **0.0%**（图 2a 灰线），直接凸显连续域随机化与因果记忆的必要性。

### 4.3 记忆与连续域随机化的 $2\times 2$ 因子对照

![Figure 3: Controlled 2x2 factorial analysis of causal memory and continuous residual domain randomization across 11 regimes.](figures/icml_fig3_ood_generalization.png)

**图 3**：全新面板 B（$n=3{,}600$）上的 $2\times 2$ 严格因子分析。（a）记忆架构与域随机化分布的交互效应图：连续域随机化损害静态策略（$-3.53\text{ pp}$），却提升因果 EMA 记忆策略（$+1.39\text{ pp}$）；（b）同分布配对记忆增益（`Ours − Static-Interp`）在 11 个工况上的 95% 置信区间森林图。

**表 1**：全新起点盲测综合对比（3 种子固定终点：源域 $n=900$，目标域 $n=1{,}800$，严格外推四轴 OOD $n=3{,}600$，强俯仰偏置 $+0.075$ 为 $n=450$；前五行同于全新面板 A/B 严格受控评测，后两行为强节油静态参考基线）。

| 方法 | 源域 (%) | 目标域 (%) | 4轴 OOD (%) | $1.35\times$重力 | $0.75\times$推力 | $3\times$惯量 | $+0.075$偏置 | OOD 超速 | OOD 均误 (m) | OOD 燃料 (kg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Static-Binary` | 99.9 | 74.7 | 68.61 | 50.9 | 53.6 | 84.2 | 4.7 | 26 | 4.04 | 64.60 |
| `Static-Interp` | **100.0** | 64.8 | 65.08 | 46.4 | 52.4 | 87.6 | 0.4 | 17 | 4.12 | 66.23 |
| `Ours (No-Mem)` | 74.4 | 88.7 | 90.58 | 84.0 | 91.3 | 95.3 | 33.3 | **0** | 3.40 | 73.54 |
| `Ours (Binary-DR)` | **100.0** | **100.0** | 98.31 | 89.6 | 99.6 | **100.0** | **100.0** | **0** | 2.18 | 72.02 |
| **`Ours (Causal)`** | **100.0** | **100.0** | **99.69** | **98.0** | **100.0** | 99.8 | **100.0** | **0** | **1.90** | 71.00 |
| `Static-L2`（节油参考） | 10.3 | 98.4 | 88.56 | 91.1 | 93.6 | 58.7 | 96.6$^\dagger$ | 26 | 2.77 | **62.04** |
| `Ours-Static (Fuel)`（节油参考） | 7.1 | 99.2 | 88.83 | 90.7 | 95.3 | 58.0 | 97.3$^\dagger$ | 17 | 2.72 | 63.99 |

*注：$^\dagger$ 标示三档俯仰偏置合并平均命中率。*

图 3 与表 1 确立了三项核心科学结论：

1. **同训练分布下的压倒性零样本外推优势**：即使赋予无记忆静态策略完全一致的连续残差域随机化训练（`Static-Interp`），其在严格外推四轴 OOD 上的命中率仍停留在 **65.08%**（2,343/3,600，且出现 17 次超速坠毁），而 `Ours (Causal)` 达到 **99.69%**（3,589/3,600，**0 次超速**），配对净增 **+34.61 pp** $[+30.58, +38.72]$。逐局配对检查显示，仅由 `Ours (Causal)` 命中的样本高达 **1,246 局**，反向胜局为 **0 局**；在 $+0.075\text{ rad/s}^2$ 强俯仰偏置下优势更扩大至 **+99.56 pp**（450/450 vs 2/450）。
2. **因果记忆与连续域随机化的正向交互协同**：图 3(a) 表明，将训练分布从二元域拓宽为连续残差域随机化后，无记忆静态策略因缺乏在线状态辨识被迫折中，性能下降 **$-3.53\text{ pp}$** $[-5.39, -1.69]$；而因果 EMA 策略能够利用宽分布经验泛化，性能进一步提升 **$+1.39\text{ pp}$** $[+0.92, +1.89]$（$1.35\times$ 高重力由 89.6% 升至 98.0%）且节油 $1.02\text{ kg}$，构成显著正向交互效应 **$+4.92\text{ pp}$** $[+3.14, +6.75]$。
3. **清晰的精度–安全–燃料权衡**：在 `Ours (Causal)` 与 `Static-Interp` 共同安全的 3,583 对中，本文方法将平均误差缩减 **$-2.22\text{ m}$**、最差 10% 尾部误差缩减 **$-2.98\text{ m}$**（$6.79 \to 3.81\text{ m}$）、首触速度降低 **$-0.18\text{ m/s}$**，代价仅为多耗 **$+4.85\text{ kg}$** $[4.78, 4.91]$ 推进剂（占满载推进剂 $0.29\%$）。

### 4.4 接触梯度平滑机理与帕累托前沿分析

![Figure 4: Mechanistic ablations of contact-gradient smoothing and safety-accuracy-fuel trade-off.](figures/icml_fig4_ablation.png)

**图 4**：核心机理消融。（a）近地 $z \in [0.08, 1.0]\text{ m}$ 截断接触特征梯度前后的单步 $\Delta v_z$ 预测对比；（b）沿 $-\nabla_\theta \mathcal{L}_{\text{safety}}$ 更新一步对 32 条轨迹触地时刻与速度的影响方向；（c）四轴 OOD 安全–精度–燃料帕累托前沿（红边表示发生超速坠毁）。

图 4 揭示了本文实现零超速坠毁的底层机理：（1）当高度由 $1.00\text{ m}$ 降至 $0.08\text{ m}$ 时，保留接触特征梯度的世界模型会产生 **$4.61\times$** 的虚假向上速度增量，`stop_gradient` 在零前向状态漂移下将其彻底消除（图 4a）；（2）沿安全损失负梯度更新一步（$\varepsilon = 2\times 10^{-3}$）时，离散固定步目标使 23/32 条轨迹提前触地并增大触地速度 **$+15.7\text{ mm/s}$**，而运动学子步插值加 Hermite 制动包络将其完全逆转为 0 条提前、17 条安全延后且触地速度下降 **$-12.4\text{ mm/s}$**（图 4b）；（3）图 4(c) 展示了完整的 OOD 帕累托前沿：`Ours (Causal)` 占据无坠毁最高精度顶点（99.69%，0 坠毁），在推理期屏蔽记忆后（`Ours (No-Mem)`）即时下降 $-9.11\text{ pp}$ $[7.28, 11.19]$，印证策略对因果记忆通路的实质依赖。

### 4.5 真实 KSP 1.12.5 物理引擎闭环验证

![Figure 5: Live closed-loop verification in Kerbal Space Program 1.12.5 across 30 audited flights.](figures/icml_fig5_live_ksp.png)

**图 5**：真实 KSP 1.12.5 物理引擎闭环验证（累计 30 次全审计实飞）。（a）全部 15 次 `Ours (Causal)` 实飞均稳妥落入 $5\text{ m}$ 目标圆内，对照 `Static-Interp` 与 6 飞回放基线的脱靶落点；（b）9 组严格同起点配对实飞（18 飞）的首触误差对照，折线连接同一起点的三组独立种子。

**表 2**：真实 KSP 1.12.5 物理引擎闭环测试汇总（全部 30 次实飞均采用冻结策略、全新未见起点与锁步 $10\text{ Hz}$ 接口，全程 **0 结构损毁**、最大物理步长误差 $1.82\times 10^{-14}\text{ s}$、全部 8,866 个控制步动作离线复现误差严格为 **0.0**）。

| 实飞评测组 | 策略 | 工况 | 安全命中 | 首触均误 (m) | 最大误差 (m) | 触地速度 (m/s) | 总推进剂 (kg) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **多工况汇总（15 飞）** | **`Ours (Causal)`** | 标称 / $1.35\times$重力 / $0.75\times$推力 | **15 / 15** | **2.15** | **3.86** | **1.15** | 74.35 |
| **配对 1：6 飞少样本** | **`Adapted-WM (6 飞)`** | 标称（仅 1,929 步数据） | **3 / 3** | **2.12** | **3.02** | **0.95** | **79.45** |
| | `Offline Replay (6 飞)` | 标称（同 6 飞数据同起点） | 0 / 3 | 6.57 | 7.71 | 0.97 | 80.20 |
| **配对 2：同分布记忆** | **`Ours (Causal)`** | $1.35\times$ 高重力 | **3 / 3** | **1.98** | **2.54** | **1.19** | 83.84 |
| | `Static-Interp` | $1.35\times$ 高重力（同分布同起点） | 2 / 3 | 5.17 | 5.84 | 1.33 | **77.86** |
| **配对 3：域随机化形式** | **`Ours (Causal)`** | $0.75\times$ 低推力 | **3 / 3** | **1.98** | **2.54** | 1.18 | 63.81 |
| | `Ours (Binary-DR)` | $0.75\times$ 低推力（同起点） | **3 / 3** | 2.36 | 3.73 | **1.15** | **63.27** |
| **配对 4：节油静态对照** | **`Ours (Causal)`** | $1.35\times$ 高重力 | **3 / 3** | 3.12 | **3.86** | **1.18** | 82.95 |
| | `Ours-Static (Fuel)` | $1.35\times$ 高重力（同起点） | **3 / 3** | **3.04** | 4.91 | 1.36 | **76.37** |

我们在未参与训练的 KSP 1.12.5 实时引擎上累计完成了 **30 次**闭环实飞（涵盖 `Ours (Causal)` 跨三类工况的 15 次测试与 4 组共 12 对同起点配对实验；注：配对 1–3 执行中共有 3 次策略接管前的复位越界，均按预注册规则在零策略调用前整对切换至备用起点以保障严格包络一致）。实机验证高度印证了离线预测：

1. **跨工况 100% 安全精确着陆**：`Ours (Causal)` 在标称（3/3）、$1.35\times$ 高重力（6/6）与 $0.75\times$ 低推力（6/6）上取得 **15/15（100%）** 安全入靶，最大触地速度 $1.47\text{ m/s}$、零结构损毁。
2. **6 飞少样本优势在真实物理引擎直接复现（配对 1）**：仅用 6 次历史轨迹训练的 `Adapted-WM` 在真实 KSP 中达成 **3/3** 入靶（均误 $2.12\text{ m}$），同数据离线回放仅 **0/3**（均误 $6.57\text{ m}$），三组种子误差全部大幅下降（均值 **$-4.45\text{ m}$**）且推进剂反而节省 $0.75\text{ kg}$。
3. **同分布记忆优势与燃耗权衡在实机完全重现（配对 2 与 4）**：在 $1.35\times$ 高重力同起点配对中，`Ours (Causal)` 以 **3/3（$1.98\text{ m}$）** 显著优于同训练分布的 `Static-Interp`（2/3，$5.17\text{ m}$），三组种子全胜（均值 **$-3.19\text{ m}$**）、触地更柔和（$-0.14\text{ m/s}$），并以 $+5.98\text{ kg}$ 燃料复现离线预测的安全裕度权衡；在与节油静态基线的配对中，亦将最差边界误差由 $4.91\text{ m}$ 稳妥收窄至 $3.86\text{ m}$。

---

## 5 讨论与局限

**与近期前沿工作的关系。** SuperMimic（Liao et al., 2026）与 PWM（Georgiev et al., 2025）展示了可微世界模型结合一阶解析梯度在仿真大规模控制上的高效性，ASAP（He et al., 2025）与 FADA（Xie et al., 2026）推进了真机动力学残差对齐，DiffMJX（Paulus et al., 2026）则强调了刚性接触前向真实性与反向平滑梯度的解耦。本文在极少目标轨迹（6–12 飞）的安全关键六自由度着陆任务上将这三条技术脉络有机融合，并揭示了一项对域随机化实践极具启发性的结论：**扩大连续域随机化范围对无记忆策略反而是负增益，唯有配合轻量因果记忆才能将其转化为严格超越训练支持区间的零样本物理外推能力**。

**局限性与未来工作。** 首先，本文 30 次真实 KSP 实飞系统验证了标称、$1.35\times$ 重力与 $0.75\times$ 推力三类工况，而质量和转动惯量扰动在 KSP 中需于装配界面重新构建飞船质量分布，目前仅完成了大规模离线盲测（99.8%–100% 命中），构建实体高惯量变体开展实机配对测试是重要的后续工作。其次，单工况实飞仍为每策略 3 组种子配对规模，适合机制与方向验证而非估计全分布小概率尾部风险；同时，$2\times 2$ 因子对照中记忆与静态策略存在少量参数量与编码器预训练差异，后续可进一步结合隐状态探针解析因果表征的物理可解释性。最后，将本框架拓展至含非定常气动阻力、阵风扰动与视觉导航噪声的大气行星垂直回收着陆值得深入探索。

---

## 6 结论

本文面向少样本六自由度着陆迁移，提出了融合结构化因果执行器残差、接触安全可微想象与 $\mathrm{SE}(2)$ 不变因果 EMA 记忆的端到端控制框架。仅凭 6–12 次目标物理引擎轨迹，冻结源主干加低参数残差即可精准刻画指令延迟与力矩偏置；零前向漂移的接触梯度截断、运动学子步触地插值与三次 Hermite 平滑制动包络彻底消除了可微想象中的近地超速病态；借助连续残差域随机化与首隐藏层因果记忆注入，单一冻结策略在严格超出训练支持区间的四轴物理扰动盲测（99.69%，0 坠毁）与 30 次真实 KSP 1.12.5 物理引擎闭环实飞（`Ours` 15/15 安全入靶）中均取得了一致且显著的验证结果。

---

## 影响声明（Impact Statement）

本文聚焦高安全标准自主航天动力下降与机器人 Sim-to-Real 控制的通用可微世界模型与在线自适应方法，旨在降低高风险物理系统的真实试飞成本并提升未知扰动下的着陆安全性。所提方法面向民用航天与通用机器人控制，不涉及值得特别警示的负面社会伦理风险。

---

## 参考文献

- Açıkmeşe, B., & Ploen, S. R. (2007). Convex programming approach to powered descent guidance for Mars landing. *Journal of Guidance, Control, and Dynamics*, 30(5), 1353–1366.
- Allen, R. E., Rachlin, Y., Ruprecht, J., Loughran, S., Varey, J., & Viggh, H. (2023). SpaceGym: Discrete and differential games in non-cooperative space operations. In *IEEE Aerospace Conference*, 1–12.
- Carrasco, A., Rodriguez-Fernandez, V., & Linares, R. (2025). Large language models as autonomous spacecraft operators in Kerbal Space Program. *Advances in Space Research*.
- Cho, K., van Merriënboer, B., Gülçehre, Ç., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *EMNLP*.
- Gaudet, B., Linares, R., & Furfaro, R. (2020). Deep reinforcement learning for six degree-of-freedom planetary landing. *Advances in Space Research*, 65(7), 1723–1741.
- Georgiev, I., Giridhar, V., Hansen, N., & Garg, A. (2025). PWM: Policy learning with multi-task world models. In *ICLR*.
- Gu, X., Wang, Y.-J., Zhu, X., Shi, C., Guo, Y., Liu, Y., & Chen, J. (2024). Advancing humanoid locomotion: Mastering challenging terrains with denoising world model learning. In *RSS*.
- Hafner, D., Lillicrap, T., Ba, J., & Norouzi, M. (2020). Dream to control: Learning behaviors by latent imagination. In *ICLR*.
- Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2025). Mastering diverse control tasks through world models. *Nature*.
- Hansen, N., Su, H., & Wang, X. (2024). TD-MPC2: Scalable, robust world models for continuous control. In *ICLR*.
- He, T., Gao, J., Xiao, W., Zhang, Y., Wang, Z., Wang, J., Luo, Z., He, G., Sobanbabu, N., Pan, C., Yi, Z., Qu, G., Kitani, K., Hodgins, J., Fan, L., Zhu, Y., Liu, C., & Shi, G. (2025). ASAP: Aligning simulation and real-world physics for learning agile humanoid whole-body skills. In *RSS*.
- Heess, N., Wayne, G., Silver, D., Lillicrap, T., Erez, T., & Tassa, Y. (2015). Learning continuous control policies by stochastic value gradients. In *NeurIPS*.
- Janner, M., Fu, J., Zhang, M., & Levine, S. (2019). When to trust your model: Model-based policy optimization. In *NeurIPS*.
- Johannink, T., Bahl, S., Nair, A., Luo, J., Kumar, A., Loskyll, M., Ojea, J. A., Solowjow, E., & Levine, S. (2019). Residual reinforcement learning for robot control. In *IEEE ICRA*, 6023–6029.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *ICLR*.
- Kumar, A., Fu, Z., Pathak, D., & Malik, J. (2021). RMA: Rapid motor adaptation for legged robots. In *RSS*.
- Liao, Q., Shao, Y., Long, J., Zakka, K., Horowitz, R., Abbeel, P., & Sreenath, K. (2026). SuperMimic: Scaling humanoid whole-body control with one differentiable world model. In *Conference on Robot Learning (CoRL)*.
- Nehma, G. M., Quinn, P. D., Tiwari, M., & Riano-Rios, C. (2026). DreamLander: A 6-DOF world model based reinforcement learning planetary lander. In *AIAA SCITECH 2026 Forum*.
- Onoda, K., Parmas, P., Yaguchi, M., & Matsuo, Y. (2026). Does "Do Differentiable Simulators Give Better Policy Gradients?" give better policy gradients? In *ICLR*.
- Paulus, A., Geist, A. R., Schumacher, P., Musil, V., Rappenecker, S., & Martius, G. (2026). Differentiable simulation of hard contacts with soft gradients for learning and control. In *ICLR*.
- Peng, X. B., Andrychowicz, M., Zaremba, W., & Abbeel, P. (2018). Sim-to-real transfer of robotic control with dynamics randomization. In *IEEE ICRA*, 3803–3810.
- Peng, X. B., Kumar, A., Zhang, G., & Levine, S. (2019). Advantage-weighted regression: Simple and scalable off-policy reinforcement learning. *arXiv preprint arXiv:1910.00177*.
- Suh, H. J. T., Simchowitz, M., Zhang, K., & Tedrake, R. (2022). Do differentiable simulators give better policy gradients? In *ICML*.
- Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. In *IEEE/RSJ IROS*.
- Xie, A., Sobanbabu, N., Shikhare, I., Wang, A., Simchowitz, M., & Shi, G. (2026). FADA: Few-shot domain adaptation via dynamics alignment for humanoid control. In *Conference on Robot Learning (CoRL)*.
- Xu, J., Makoviychuk, V., Narang, Y., Ramos, F., Matusik, W., Garg, A., & Macklin, M. (2022). Accelerated policy learning with parallel differentiable simulation. In *ICLR*.
- You, H., Liu, Y., & Abraham, I. (2025). Accelerating visual-policy learning through parallel differentiable simulation. In *NeurIPS*.
