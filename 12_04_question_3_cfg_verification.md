# 实验任务书：Question 3（Step 2）—— 层内 Cross-Attn 伪 CFG 的时间步验证、选层消融、超参肘点与流形 Rescale

- **输出目录**：所有报告、CSV 与图表统一存入 `deepseek_talk/12_04_question_3_cfg_verification/`。
- **底座与铁律**：
  1. 官方 `third_party/ChordEdit/pipeline_chord.py`（`stabilityai/sd-turbo`，512×512，fp32，PIE-Bench 官方评测器 `evaluate.py`，严格 **5 NFE / 图**）。
  2. **全程只在 `Cross-Attention (attn2)` 子层的输出上做伪 CFG**；所有 `Res`、`Conv`、`Self-Attn (attn1)`、`Skip` 100% 保持原版不动！
  3. **`prox(t_c = 0.3)` 步全程保持纯原版（不开任何 CFG）**！所有层内 CFG 仅作用于计算弦速度场 `u_chord = 0.143·R(0.90) + 0.857·R(0.75)` 的阶段，保证“层内 CFG 改变速度场 `u_chord` 的信噪结构”这一物理因果链绝对纯粹。

---

## 0. 层内 `Cross-Attn (attn2)` 伪 CFG 与流形 Rescale 的精确数学定义

在被选中的目标分支 `attn2` 子层中，给定图像特征 Query $Q_{\text{tar}} \in \mathbb{R}^{B \times HW \times d}$、目标文本条件 $c_{\text{tar}}$ 与源文本条件 $c_{\text{src}}$（共享同一个 $Q_{\text{tar}}$，0 跨分支空间噪声、0 额外 UNet 前向）：

1. **计算同 Query 下的双条件注意力输出**：
   $$O_{\text{tar}} = \mathrm{Attn}(Q_{\text{tar}}, K(c_{\text{tar}}), V(c_{\text{tar}})), \qquad O_{\text{src}} = \mathrm{Attn}(Q_{\text{tar}}, K(c_{\text{src}}), V(c_{\text{src}}))$$
2. **叠加伪 CFG 差分**：
   $$\widetilde{O}_{\text{raw}, p} = O_{\text{tar}, p} + \alpha \cdot m_p \cdot \big(O_{\text{tar}, p} - O_{\text{src}, p}\big)$$
   *(其中 $p \in \{1,\dots,HW\}$ 为当前层空间位置，$m_p \in [0,1]$ 为双线性下采样到当前层分辨率的空间掩码；当测试层内不乘掩码时 $m_p \equiv 1$。)*
3. **逐空间位置通道标准差重标定（Per-token Std Rescale，防止大 $\alpha$ 激活越界脱离数据流形）**：
   对每个空间位置 $p$ 在**通道维度 $C$（`dim=-1`）**上计算标准差（注意：必须逐像素在 `dim=-1` 计算，确保 $m_p = 0$ 处缩放比严格等于 `1.0` 零污染背景！）：
   $$r_p = \frac{\mathrm{std}_C(O_{\text{tar}, p})}{\mathrm{std}_C(\widetilde{O}_{\text{raw}, p}) + 10^{-8}}, \qquad \widetilde{O}_p = \widetilde{O}_{\text{raw}, p} \cdot \big(\phi \cdot r_p + (1 - \phi)\big)$$
   - $\phi = 0.0$：**无 Rescale**（直接返回 $\widetilde{O}_{\text{raw}}$）；
   - $\phi = 0.7$：**软 Rescale**（RescaleCFG 经典推荐值，抑制幅值越界同时保留适度对比度）；
   - $\phi = 1.0$：**硬 Rescale**（严格锁死每个 token 的通道标准差等于原版 $O_{\text{tar}, p}$）。

4. **最终输出单次掩码门控（与 P10/P14 一致）**：
   速度场算完 `u_chord` 后，经原版无改动 `prox(t_c=0.3)` 得到 $x_{\text{prox}}$，用单次平顶掩码 `M_out`（默认 `q40_65` 残差掩码，避免掩码差异混淆机理；700 图终表额外附注意力掩码 `phi_mask`）合成最终输出：`x_out = (1 - M_out) * x_s + M_out * x_prox`。

### 上卡前必过单元测试（Sanity Checks）
- **T1（$\alpha=0$ 逐位退化检验）**：当 $\alpha = 0.0$（无论 $\phi$ 取 `0.0 / 0.7 / 1.0`）时，输出潜变量与原版关闭 Hook 时 `max|diff| < 1e-6`。
- **T2（背景零污染检验）**：当某空间位置 $m_p = 0$ 时，无论 $\alpha, \phi$ 取何值，$\max_C |\widetilde{O}_p - O_{\text{tar}, p}| < 1e-6$。
- **T3（硬 Rescale 标准差守恒检验）**：当 $\phi = 1.0$ 时，对所有空间位置 $p$，$\max_p |\mathrm{std}_C(\widetilde{O}_p) - \mathrm{std}_C(O_{\text{tar}, p})| < 1e-5$。

---

## 第一阶段（Stage A）：验证时间步语义强度对 CFG 的决定性作用（`t=0.90` vs `t=0.75` vs 双开）

> **目的**：ChordEdit 速度场由高噪步 `t=0.90`（权重 `0.143`，高噪弱局部语义）和主力步 `t=0.75`（权重 `0.857`，语义清晰）组成。先固定在全 16 个 `attn2` 上操作，验证在哪一个时间步注入伪 CFG 最关键，确认 `t=0.75` 的主导地位后再进入第二阶段选层实验。

- **空间掩码控制（保证三组 100% 公平、严格 5 NFE）**：
  为避免“谁先跑谁没掩码”的不公平混杂，Stage A 统一采用 `m_p ≡ 1`（层内全空间对比引导 + 最终输出端统一用单次 `q40_65` 掩码保护背景，严格 5 NFE；同时对 `only_075` 额外测一组与 P10 相同的层内乘 `M_0.9` 作为对照）。
- **评测集**：固定 **200 图代表子集**（评测编辑质量）+ **100 图 × 8 种子 `42..49`**（测量输出弦速度场 `u_chord` 在 `Mask_in` 内的无偏 `S_new/S_old`、`V_new/V_old`、`SNR_new/SNR_old` 与步长比 `norm_ratio`）。
- **对比三组分支开关**（扫描 $\alpha \in \{0.0, 0.5, 1.0, 1.5, 2.0\}$，$\phi \in \{0.0, 0.7\}$）：
  1. **`only_09`（单开 `0.90` 目标分支）**：仅在 `t = 0.90` 目标支的 `attn2` 开伪 CFG，`t = 0.75` 与 `prox(0.3)` 原版不动；
  2. **`only_075`（单开 `0.75` 目标分支）**：仅在 `t = 0.75` 目标支的 `attn2` 开伪 CFG，`t = 0.90` 与 `prox(0.3)` 原版不动；
  3. **`both_09_075`（`0.90 + 0.75` 双开）**：两个时间步的目标支 `attn2` 均开伪 CFG（除了扫等值 $\alpha$ 外，额外跑一组组合点：取 `only_09` 的最优 $\alpha^*_{0.9}$ 与 `only_075` 的最优 $\alpha^*_{0.75}$ 联合开启！），`prox(0.3)` 原版不动。

- **Stage A 判定与衔接**：
  输出 `stageA_timestep_ablation.csv` 与 `stageA_field_snr.csv`。验证 `only_075` 的信噪提升比（`S_new/S_old` vs `V_new/V_old`）与语义增益 `ΔCLIP` 是否显著优于 `only_09`；选取表现最干净优异的时间步配置（默认预期为 `only_075`，若 `both` 显著更优则一并记录）固定用于第二阶段！

---

## 第二阶段（Stage B）：验证剔除末端 `SNR < 1` 污染层 + 搜索 $\alpha$ 肘点 + 验证流形 Rescale

基于上一轮 `12_04_question_3_unet_analysis` 的全网解剖发现：16 个 `attn2` 中，前 10 个（`Down` 6 + `Mid` 1 + `Up.1` 3）在双时间步与全类别下均稳定满足 $S_l > V_l$（`SNR = 1.4 ~ 19.6`），`Up.2`（32×32，3 个）处于临界崩塌区（首层 `0.22`），而最末端 `Up.3`（64×64，3 个）完全退化为纯噪声（`SNR ≈ 0.1`）。

本阶段在固定时间步设置（如 `only_075`，同时对比层内乘 `M_0.9` 与层内 `m=1` 中更优者并统一锁死，`prox(0.3)` 保持不动）下，正面验证 **“末端 `SNR < 1` 层对 CFG 具有负面作用”**、**“$\alpha$ 存在自然肘点”** 与 **“Rescale 防止跳脱数据流形”**：

### 2.1 三种 `Cross-Attn (attn2)` 选层方案（严禁触碰任何非 `attn2` 模块！）
1. **方案一（`all_16`：全 `Cross-Attn`）**：全部 **16 个 `attn2`** 子层都开启伪 CFG；
2. **方案二（`drop_up3_13`：跳过最后一级 `attn2`）**：关掉最末端 `Up.3`（64×64）里的 3 个 `attn2`，只在前面 **13 个 `attn2`**（`Down.0~2` + `Mid` + `Up.1` + `Up.2`）上开启伪 CFG；
3. **方案三（`drop_up23_10`：跳过最后两级 `attn2`）**：关掉 `Up.2`（32×32）和 `Up.3`（64×64）里的 6 个 `attn2`，只在前面 **10 个高纯度语义 `attn2`**（`Down.0~2` + `Mid` + `Up.1`，全部分辨率 `≤ 16×16`）上开启伪 CFG。

### 2.2 参数扫描网格（找肘点 & 验 Rescale）
对上述 **3 种选层方案**，完整扫描：
- **引导强度**：$\alpha \in \{0.0,\ 0.5,\ 1.0,\ 1.5,\ 2.0,\ 3.0\}$（6 个点，完整覆盖上升段、肘点与过冲段）；
- **流形 Rescale 强度**：$\phi \in \{0.0\ (\text{无 Rescale}),\ 0.7\ (\text{软 Rescale}),\ 1.0\ (\text{硬 Rescale})\}$。

### 2.3 双维度测量指标
1. **维度一：对输出弦速度场 `u_chord` 信噪比与量级的影响（100 图 × 8 种子 `42..49`）**
   存入 `stageB_field_snr_grid.csv`，记录 `Mask_in` 内的：
   - `S_in`, `V_in`, `SNR_in`, `rho_sig_in`；
   - **核心验证列**：信号放大比 **`S_ratio = S_new / S_old`**、噪声放大比 **`V_ratio = V_new / V_old`**、信噪增益比 **`SNR_gain = SNR_new / SNR_old`**、步长量级比 **`norm_ratio = ‖u_new‖_in / ‖u_old‖_in`**、以及与原速度场夹角余弦 `cos_vs_plain`！
   - **检验重点**：
     - (i) 在相同 $\alpha$ 下，`drop_up3_13` 和 `drop_up23_10` 是否比 `all_16` 拥有更低的废噪膨胀比 `V_ratio` 和更高的 `SNR_gain`？
     - (ii) 随 $\alpha$ 从 `0.5 → 3.0` 增加，`SNR_gain` 是否出现明显的**肘点（饱和或掉头回落）**？加上 `Rescale` 后是否抑制了高 $\alpha$ 下的噪声失控？
2. **维度二：200 图编辑质量完整曲线 + 代表性最优配置 700 全量图定案**
   - 200 图跑满全部组合，存入 `stageB_quality_200_grid.csv`，记录：`clip_target_edit`, `delta_clip`（相对 `recon` 净增益）, `psnr_unedit`, `lpips_unedit`, `struct_dist`（全图 DINO 结构距离）, `laplacian_var_in`（前景清晰度）。
   - **700 全量图终表（`stageB_final_700_summary.csv`）**：取以下 5–6 个关键代表配置跑满 PIE-Bench 全部 700 张图（含 10 类别明细 `stageB_final_700_by_cat.csv`）：
     1. `Official ChordEdit`（无掩码基准）与 `Base + q40_65`（$\alpha=0$ 同掩码基准）；
     2. `all_16`（最佳肘点 $\alpha^*$，无 Rescale $\phi=0$）；
     3. 最优选层方案（`drop_up3_13` 或 `drop_up23_10`，同一 $\alpha^*$，无 Rescale $\phi=0$ —— 纯验证剔除 `SNR<1` 层的净收益）；
     4. 最优选层方案 + 最佳 `Rescale`（同一 $\alpha^*$ 及高一档 $\alpha$ —— 验证流形拉回净收益）；
     5. **完全体（最优选层 + 最佳 `Rescale` + P13 注意力掩码 `phi_mask`）**：直接检验最终方法在 700 全量图上对公开基线的全面超越幅度！

---

## 交付物清单（全部放入 `deepseek_talk/12_04_question_3_cfg_verification/`）

1. **`REPORT_q3_cfg.md` 与 `DEVIATIONS_q3_cfg.md`**：按 Stage A（`0.9` vs `0.75` vs 双开）$\to$ Stage B（16/13/10 层对比、`S_new/S_old > V_new/V_old` 验证、$\alpha$ 肘点分析、`Rescale` 防出流形验证）$\to$ 700 图终表清晰总结。
2. **CSV 表**：
   - `stageA_timestep_ablation.csv`、`stageA_field_snr.csv`
   - `stageB_field_snr_grid.csv`、`stageB_quality_200_grid.csv`
   - `stageB_final_700_summary.csv`、`stageB_final_700_by_cat.csv`
3. **3 张直接进 PPT / 论文的主图（PNG + PDF 矢量版）**：
   - `fig1_stageA_timestep_comparison.png/.pdf`：`only_09` vs `only_075` vs `both_09_075` 的语义增益 `ΔCLIP`、背景 `PSNR` 与输出场 `SNR_gain` 对比图；
   - `fig2_layer_pruning_and_snr_elbow.png/.pdf`：横轴 $\alpha \in [0, 3]$，对比 **16 层 vs 13 层 vs 10 层** 在输出场上的 `S_new/S_old` 与 `V_new/V_old` 曲线、信噪比肘点曲线，直观展示剔除末端 `SNR<1` 噪声层的降噪提纯效果；
   - `fig3_rescale_manifold_stability.png/.pdf`：横轴 $\alpha \in [0, 3]$，对比 **无 Rescale ($\phi=0$) vs 软/硬 Rescale ($\phi=0.7, 1.0$)** 的 `ΔCLIP` 与 `PSNR / 结构误差` 曲线（展示 Rescale 如何在大 $\alpha$ 下拉回流形、抹平过冲崩塌，使超参区间变得宽阔鲁棒）。
