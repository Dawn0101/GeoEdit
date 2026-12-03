# 实验任务书：Question 1 —— 一步编辑中速度场 SNR 的定量解剖、回归关系与极值拐点检验

- **输出目录**：所有报告、CSV 与图表统一存入 `deepseek_talk/12_03_question_1_SNR_analysis/`（不要覆盖 `p14` 目录）。
- **底座与精度**：官方 `third_party/ChordEdit/pipeline_chord.py`（`stabilityai/sd-turbo`，512×512，无外部 CFG，沿用已有 fp32 口径与 PIE-Bench 官方评测器 `evaluate.py`）。
- **核心目标**：用严谨的 700 图全量数据彻底回答论文 Section 3.1 的第一个核心问题：
  1. ChordEdit 速度场在 GT Mask 内外的真实信噪比（SNR）到底是多少？（同时看 `prox` 前后与不同噪声数 $K \in \{4,6,8\}$ 的估计稳定性）
  2. SNR（及其信号 $S$、方差 $V$ 分量）对背景保真（MSE/PSNR）与前景语义增益（$\Delta\text{CLIP}$）是否存在显著线性关系？
  3. SNR 是否越大越好？把随机方差 $V$ 压向 0 会发生什么（区分“步长缩水效应”与“缺失高频随机细节效应”，并与“保 $V$ 提 $S$”正交对比）？

---

## 0. 全局定义与上卡前必过的 3 项健全性自检（Sanity Checks）

### 0.1 一次跑完 8 种子缓存（避免重复前向）
对 PIE-Bench **全部 700 张图**，用 **8 个独立随机种子** `SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]`（注意第 1 个种子 `k=1` 固定为 `42`，必须与此前官方 ChordEdit 基线逐位对齐！）运行官方 ChordEdit 流程（每图每种 5 NFE：`t=0.9` 两支 + `t=0.75` 两支 + `t_c=0.3` 的 `prox` 一支，总计 `700 × 8 × 5 = 28,000` NFE）。

对每张图、每个种子 $k \in \{1,\dots,8\}$，在潜变量空间（`4×64×64`）缓存以下 **4 个场**（fp32 或离线即算统计量，但至少保留 `u_chord` 的 8 个种子用于实验二、三）：
1. **`R_09`（`prox` 前高噪单步残差）**：$R^{(k)}(0.9) = \hat{x}_{\text{tar}}(0.9, \varepsilon^{(k)}) - \hat{x}_{\text{src}}(0.9, \varepsilon^{(k)})$
2. **`R_075`（`prox` 前主力单步残差）**：$R^{(k)}(0.75) = \hat{x}_{\text{tar}}(0.75, \varepsilon^{(k)}) - \hat{x}_{\text{src}}(0.75, \varepsilon^{(k)})$
3. **`u_chord`（`prox` 前 ChordEdit 弦速度场，主分析对象）**：
   $$u^{(k)} = \frac{\delta \, R^{(k)}(0.9) + t_s \, R^{(k)}(0.75)}{t_s + \delta} = 0.143 \, R^{(k)}(0.9) + 0.857 \, R^{(k)}(0.75) \in \mathbb{R}^{4 \times 64 \times 64}$$
4. **`dx_prox`（`prox` 后最终总位移，对比对象）**：
   $$\Delta x_{\text{final}}^{(k)} = x_{\text{prox}}^{(k)} - x_s, \qquad \text{其中 } x_{\text{prox}}^{(k)} = \hat{x}_{\text{tar}}\!\big(a_{0.3}(x_s + u^{(k)}) + b_{0.3}\varepsilon_{\text{prox}}^{(k)},\ t_c=0.3\big)$$

### 0.2 区域划分与无偏信噪比公式（严格按此实现）
- **Latent GT Mask**：`mask64 = (avg_pool2d(mask512, 8, 8) > 0.5)`，记前景像素集为 $I$，背景像素集为 $I^c$，像素个数为 $|\Omega|$。
- **类别排除纪律**：PIE-Bench 的 `Cat 8`（换背景）和 `Cat 9`（整体风格）共 160 张图无有意义的非编辑背景区——统计 **`Mask 外` ($I^c$) 时严格排除 Cat 8/9，只统计前 8 类（Cat 0–7，共 540 张）**；统计 **`Mask 内` ($I$) 时同时汇报全量 700 张与前 8 类 540 张**（若某图 $|\Omega| == 0$ 则记 `NaN` 并在日志说明）。
- **无偏 $S, V$ 与双指标公式**：对任意场 $F \in \{\text{R\_09}, \text{R\_075}, \text{u\_chord}, \text{dx\_prox}\}$ 及前 $K$ 个种子切片（$K \in \{4, 6, 8\}$，分别取 `SEEDS[:4]`, `SEEDS[:6]`, `SEEDS[:8]`），令跨种子样本均值 $\bar{F}_p = \frac{1}{K}\sum_{k=1}^K F_p^{(k)} \in \mathbb{R}^4$，按像素数 $|\Omega|$ 归一化计算每像素能量：
  $$\hat{V}_\Omega = \frac{1}{|\Omega|}\sum_{p \in \Omega}\frac{1}{K-1}\sum_{k=1}^K \|F_p^{(k)} - \bar{F}_p\|_2^2, \qquad \hat{S}_\Omega = \left(\frac{1}{|\Omega|}\sum_{p \in \Omega}\|\bar{F}_p\|_2^2\right) - \frac{\hat{V}_\Omega}{K}$$
  由于真实信号极弱时小样本无偏估计 $\hat{S}_\Omega$ 可能出现微小负数，且 $\hat{V}_\Omega$ 较小时裸比值会有极端离群值，**必须同时计算并保存以下两个指标**（并保留未截断的原始 `S_raw` 供核查）：
  $$\mathrm{SNR}_\Omega = \frac{\max(\hat{S}_\Omega, 0)}{\hat{V}_\Omega + 10^{-8}}, \qquad \rho_{\text{sig},\Omega} = \frac{\max(\hat{S}_\Omega, 0)}{\max(\hat{S}_\Omega, 0) + \hat{V}_\Omega + 10^{-12}} \in [0, 1]$$

### 0.3 必过单元测试（跑全量前先写进测试并断言通过）
- **T1（官方基线逐位复现）**：`k=1`（`seed=42`）的 `x_prox` 解码结果在 20 张抽样图上与官方 `pipeline_chord.py`（`seed=42`）逐像素最大差 `< 1e-5`，700 图全量指标与 P11 官方 ChordEdit（`PSNR ≈ 22.45, CLIP-E ≈ 22.58`）一致。
- **T2（无偏估计器模拟验证）**：构造合成张量 $F^{(k)} = \mu + \sigma \varepsilon^{(k)}$（已知真值 $S_0 = \|\mu\|^2/|\Omega|, V_0 = 4\sigma^2$），在 500 次蒙特卡洛下验证 $K=4,6,8$ 时 $\mathbb{E}[\hat{S}] = S_0, \mathbb{E}[\hat{V}] = V_0$（相对误差 `< 2%`）。
- **T3（零编辑 $\Delta\text{CLIP}$ 归零）**：对 VAE 重建原图 `recon = decode(x_s)` 计算目标文本编辑区相似度 `clip_target_edit_recon`，验证当 $u = 0$ 且不经过 `prox` 时，$\Delta\text{CLIP} \equiv 0.0$（严防误把官方对源文本算的 `clip_source` 当作基线！）。

---

## 实验一：PIE-Bench 700 全量下 ChordEdit（4 / 6 / 8 噪声，GT Mask 内外，`prox` 前后）的 SNR 解剖

直接基于 700 图 × 8 种子的缓存，离线切片 $K \in \{4, 6, 8\}$（**无需重复跑 `4+6+8=18` 次前向**）：

1. **全集汇总表（`exp1_snr_summary.csv`）**：
   - 维度：`field` $\in \{\text{R\_09}, \text{R\_075}, \text{u\_chord}, \text{dx\_prox}\}$ × `K` $\in \{4, 6, 8\}$ × `region` $\in \{\text{in\_700}, \text{in\_540}, \text{out\_540}\}$；
   - 统计列：`S_mean`, `S_median`, `V_mean`, `V_median`, `SNR_mean`, `SNR_median`, `SNR_iqr`, `rho_sig_mean`, `rho_sig_median`, `frac_neg_S`（原始 $\hat{S}<0$ 的图片比例）。
   - **重点回答**：
     - (a) 估计收敛性：$K=4 \to 6 \to 8$ 时无偏 $\mathrm{SNR}$ 与 $\rho_{\text{sig}}$ 中位数是否稳定？
     - (b) 弦平均效应：`R(0.9)` $\to$ `R(0.75)` $\to$ `u_chord` 的 SNR 提升了多少？但绝对水平是否依然处于噪声主导区（$\rho_{\text{sig}} \ll 0.5$）？
     - (c) `prox` 效应：对比 `u_chord`（`prox` 前）与 `dx_prox`（`prox` 后），`prox(0.3)` 是否改变了前景与背景的 $S, V, \mathrm{SNR}$？
2. **逐图明细表（`exp1_per_image_k8.csv`）与 10 类别分组表（`exp1_snr_by_category_k8.csv`）**：
   - 输出 $K=8$ 下全部 700 张图的逐图 `S_in, V_in, SNR_in, rho_sig_in, S_out, V_out, SNR_out, rho_sig_out`（`u_chord` 与 `dx_prox`），以及按 PIE 10 个编辑类别汇总的中位数/均值表。

---

## 实验二：SNR 对编辑效果的影响与线性回归检验（区分 `prox` 前 `raw` vs `prox` 后 `with_prox`）

在全部 700 张图上，用 $K=8$ 算出的最准无偏统计量（`u_chord` 的 $\hat{S}, \hat{V}, \mathrm{SNR}, \rho_{\text{sig}}$），同时评测 **`raw`（`prox` 前：直接解码 `decode(x_s + u)`）** 与 **`with_prox`（`prox` 后：标准 ChordEdit 输出）** 两套图像的编辑指标，验证以下两组回归关系：

### 2.1 背景区域（前 8 类 540 张图）：`背景 MSE` 与背景噪声方差 `V_out` 的线性关系
1. **跨图单次回归（`k=1, seed=42`）**：
   - 主回归：像素空间非编辑区 `mse_unedit` 对潜变量背景方差 $\hat{V}_{\text{out}}$ 做普通最小二乘（OLS）线性回归：$\mathrm{MSE}_{\text{unedit}} = \beta_0 + \beta_1 \hat{V}_{\text{out}}$，报告斜率 $\beta_1$、截距 $\beta_0$、决定系数 $R^2$、Pearson $r$、Spearman $\rho$ 及图像级 bootstrap（2000 次）95% CI（`raw` 与 `with_prox` 各一行）。
   - 辅助对照：同表列出 `mse_unedit` 对固定偏差 $\hat{S}_{\text{out}}$ 的单变量 $r/R^2$、二元回归 $\mathrm{MSE}_{\text{unedit}} = \beta_0 + \beta_S \hat{S}_{\text{out}} + \beta_V \hat{V}_{\text{out}}$ 的方差贡献占比、以及对裸比值 $\mathrm{SNR}_{\text{out}}$ 的相关系数（用于对比说明背景绝对误差由噪声能量 $\hat{V}_{\text{out}}$ 直接线性驱动）。
2. **多噪声平均 $1/N$ 线性降噪检验（`N ∈ {1, 2, 4, 6, 8}`）**：
   - 对每张图取前 $N$ 个种子的均值速度场 $\bar{u}_N = \frac{1}{N}\sum_{k=1}^N u^{(k)}$（有效背景方差严格缩放为 $V_{\text{out}}/N$，有效 SNR 放大为 $N \cdot \mathrm{SNR}_1$）；
   - 同时跑 **`raw`**（`decode(x_s + \bar{u}_N)`，0 额外 UNet NFE）和 **`with_prox`**（固定 `prox` 种子为 `seed=42`，每点仅 1 NFE）；
   - 输出 5 个 $N$ 点的 `mse_unedit`, `psnr_unedit`, `lpips_unedit`, `clip_target_edit`, `delta_clip` 以及前景速度场模长 $\|\bar{u}_N\|_{\text{in}}$，并拟合全集均值 $\overline{\mathrm{MSE}}(N) = c_0 + c_1 \cdot (1/N)$ 的线性度 $R^2$！存入 `exp2_bg_1_over_N_curve.csv`。

### 2.2 前景编辑区域（700 全量 + 分 10 类别）：`CLIP 净增益 (ΔCLIP)` 与前景 SNR 的线性关系
- **因变量定义（消除原图固有相似度混杂）**：
  先对每张图的 VAE 重建原图 `recon = decode(x_s)` 用**目标 prompt** 按官方同一编辑区函数计算基线分 $\mathrm{CLIP}_{\text{edit}}(x_{\text{recon}}, c_{\text{tar}})$，定义净编辑增益：
  $$\Delta\mathrm{CLIP}_i = \mathrm{CLIP}_{\text{edit}}(x_{\text{out}, i}, c_{\text{tar}}) - \mathrm{CLIP}_{\text{edit}}(x_{\text{recon}, i}, c_{\text{tar}})$$
- **回归分析（`raw` 与 `with_prox` 各做一套，存入 `exp2_fg_regression.csv` 和 `exp2_fg_by_category.csv`）**：
  1. 在全集（700 张及 Cat 0–7 的 540 张）上，分别检验 $\Delta\mathrm{CLIP}_i$ 对 **$\log_{10}(\mathrm{SNR}_{\text{in}, i} + 10^{-4})$** 和对 **信号占比 $\rho_{\text{sig, in}, i}$** 的线性回归（报告斜率、$R^2$、Pearson $r$、Spearman $\rho$、bootstrap 95% CI 与 $p$ 值）；
  2. 报告控制编辑类别均值后（Category Fixed Effects / 组内去均值）的回归斜率与相关性；
  3. 输出 **10 个编辑类别各自** 的回归斜率、Pearson $r$ 与 Spearman $\rho$（并附一行未减基线的裸 `CLIP_target_edit` vs `SNR_in` 相关系数作为方法学对照，展示去基线的必要性）。

---

## 实验三：探拐点 —— SNR 是不是越大越好？把 $V$ 置为 0 会怎样？

在标准 **200 图评测子集**（与 P10/P13/P14 同一批固定 200 张图；若 3 卡耗时 `< 35 min` 可直接跑满 700 图全量）上，完全复用实验一已缓存的 $\bar{u}_8 = \frac{1}{8}\sum_{k=1}^8 u^{(k)}$（近似纯信号部分）与单样本随机噪声部分 $(u^{(1)} - \bar{u}_8)$（其中 $u^{(1)}$ 为 `seed=42`），构造可控合成速度场：
$$u(\alpha_S, \alpha_V) = \alpha_S \cdot \underbrace{\bar{u}_8}_{\text{纯信号部分}} + \alpha_V \cdot \underbrace{\big(u^{(1)} - \bar{u}_8\big)}_{\text{随机噪声部分 } V}$$
*(断言自检：$(\alpha_S, \alpha_V) = (1.0, 1.0)$ 时严格还原原始单次 ChordEdit $u^{(1)}$！)*

对每个参数点，记录理论有效信噪比倍数 $\mathrm{SNR}_{\text{eff}} / \mathrm{SNR}_1 = \frac{\alpha_S^2}{\frac{1}{8}\alpha_S^2 + \frac{7}{8}\alpha_V^2}$、前景模长比 $\|u\|_{\text{in}} / \|u^{(1)}\|_{\text{in}}$、背景指标（`mse_unedit`, `psnr_unedit`, `lpips_unedit`）、前景语义指标（`clip_target_edit`, `delta_clip`, `struct_dist`）以及**前景图像高频细节清晰度指标**（GT Mask 内像素的拉普拉斯方差 `laplacian_var_in` 或梯度能量，用于直接量化是否变糊！）。

**所有三条曲线均同时输出两套结果**：
- **`raw`（`prox` 前）**：直接解码 `decode(x_s + u)`（0 额外 UNet NFE，最纯粹观察 $V \to 0$ 是否缺高频细节而模糊）；
- **`with_prox`（`prox` 后）**：过官方 `t_c = 0.3` 的 `prox`（⚠️ **同一张图在所有 $(\alpha_S, \alpha_V)$ 点上必须严格锁死同一个 `prox` 噪声种子 `seed=42`**，绝不允许 `prox` 换种子引入额外随机抖动！）。

具体跑以下 **三条对比线**（存入 `exp3_snr_trajectories.csv`）：

1. **线 1（`drop_V_raw_norm`：直接把 $V$ 往 0 压，不补步长）**：
   - 固定 $\alpha_S = 1.0$，扫描 $\alpha_V \in \{1.5,\ 1.25,\ 1.0,\ 0.75,\ 0.5,\ 0.25,\ 0.0\}$（有效 SNR 从 `0.48×` 一路飙升至 `8.0×`）。
   - **检验目标**：随着 $V \to 0$，背景 `MSE` 是否单调下降，而前景 `CLIP / ΔCLIP` 是否因有效步长缩水（占总能量 ~90% 的随机项消失）反而显著下跌？
2. **线 2（`drop_V_keep_norm`：把 $V$ 往 0 压，但强行把模长拉回跟原单次步长一样长）**：
   - 扫描同一组 $\alpha_V \in \{1.5,\ 1.25,\ 1.0,\ 0.75,\ 0.5,\ 0.25,\ 0.0\}$，测试两个子变体以彻底剥离混杂：
     - **2a（全图模长对齐）**：$u_{\text{2a}}(\alpha_V) = u(1, \alpha_V) \cdot \frac{\|u^{(1)}\|_2}{\|u(1, \alpha_V)\|_2 + 10^{-8}}$；
     - **2b（仅前景内模长对齐，背景固定为 $u^{(1)}$ 或 0 以排除背景爆炸干扰前景 CLIP）**：在 GT Mask 内令 $u_{\text{2b}}|_I = u(1, \alpha_V)|_I \cdot \frac{\|u^{(1)}|_I\|_2}{\|u(1, \alpha_V)|_I\|_2 + 10^{-8}}$，Mask 外置 0。
   - **检验目标**：当“步长缩水”被严格补齐后，$\alpha_V \to 0$ 还会不会因为“缺少单样本随机高频细节（`laplacian_var_in` 下降 / 均值模糊）”或“全图放大引爆背景固定偏差 $S_{\text{out}}$（线 2a 背景 MSE 飙升）”而出现拐点或退化？
3. **线 3（`boost_S_keep_V`：保留随机项 $V$ 不动，只放大纯信号 $\alpha_S$）**：
   - 固定 $\alpha_V = 1.0$，扫描 $\alpha_S \in \{0.5,\ 1.0,\ 1.5,\ 2.0,\ 2.5,\ 3.0\}$：
     - **3a（全图放大 $\alpha_S$）**：直接取 $u(\alpha_S, 1.0)$；
     - **3b（仅前景放大 $\alpha_S$）**：GT Mask 内取 $u(\alpha_S, 1.0)|_I$，Mask 外保持 $u^{(1)}|_{I^c}$。
   - **检验目标**：对比线 1/2（靠砍分母 $V$ 提 SNR）与线 3（靠拉高分子 $S$ 提 SNR）在同一横轴 `Effective SNR` 上的走势差异！

---

## 交付物清单（全部放入 `deepseek_talk/12_03_question_1_SNR_analysis/`）

1. **`REPORT_q1_snr.md`**：结构化总结报告，逐一回答上述三个实验的核心结论（明确对比 `prox` 前后差异、给出回归斜率/CI/$R^2$、指出是否存在拐点及其物理主因），如有任何实现偏离记录在 `DEVIATIONS_q1.md`。
2. **CSV 数据表**：
   - `exp1_snr_summary.csv`、`exp1_snr_by_category_k8.csv`、`exp1_per_image_k8.csv`
   - `exp2_bg_regression.csv`、`exp2_bg_1_over_N_curve.csv`、`exp2_fg_regression.csv`、`exp2_fg_by_category.csv`
   - `exp3_snr_trajectories.csv`（含 `mode` $\in \{\text{raw}, \text{with\_prox}\}$、`line`、`param`、`eff_snr_mult`、`norm_ratio_in`、`mse_unedit`、`psnr_unedit`、`clip_target_edit`、`delta_clip`、`laplacian_var_in` 等全部列）
3. **3 张可直接进论文初稿的诊断图（PNG + PDF 矢量图）**：
   - `fig1_chord_snr_anatomy.png/.pdf`：`R(0.9) → R(0.75) → u_chord → dx_prox` 在 Mask 内外的 $\mathrm{SNR}$ 与 $\rho_{\text{sig}}$ 分布对比 + $K=4,6,8$ 收敛图；
   - `fig2_snr_regressions.png/.pdf`：左图 `背景 MSE vs V_out` 散点回归与 $1/N$ 直线图，右图 `前景 ΔCLIP vs log(SNR_in) / ρ_sig` 回归图（`raw` vs `with_prox`）；
   - `fig3_v_to_zero_vs_boost_s.png/.pdf`：横轴为有效信噪比倍数（及参数 $\alpha_V, \alpha_S$），同图对比 **线 1（砍 $V$ 不补步长）**、**线 2a/2b（砍 $V$ 补齐步长）**、**线 3a/3b（保 $V$ 提 $S$）** 在 `ΔCLIP`、`背景 PSNR` 和 `高频清晰度` 上的分叉曲线（`raw` 一行、`with_prox` 一行）。
