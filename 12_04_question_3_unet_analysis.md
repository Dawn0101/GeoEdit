# 实验任务书：Question 3（Step 1）—— SD-Turbo UNet 全模块分区域信噪比（SNR）系统解剖

- **输出目录**：所有报告、CSV 与图表统一存入 `deepseek_talk/12_04_question_3_unet_analysis/`。
- **底座与口径**：官方 `third_party/ChordEdit/pipeline_chord.py`（`stabilityai/sd-turbo`，512×512，无任何 CFG 干预，fp32，严格沿用 Q1 验证通过的单批 4 元素布局 `[z_s, z_s, z_prev, z_prev]`）。
- **本阶段定位（纯观测解剖，0 超参数）**：
  本实验**不注入任何层内/层外 CFG、不调任何超参数、不加 Rescale**。纯粹在无引导原版模型前向过程中挂载只读 Hook，按 **`三大空间区域 (Down / Mid / Up) × 内部算子块类型 (Res / Self-Attn / Cross-Attn / Att-Block / Conv) + Skip 跳连`** 系统测量特征差分 $\Delta h_l = h_{l,\text{tar}} - h_{l,\text{src}}$ 在**编辑物体内部（`Mask_in`）**的信号能量 $S_l$、噪声方差 $V_l$ 与信噪比 $\mathrm{SNR}_l$，为下一步无参筛选注入层（检验普适准则 $S_l > V_l \iff \mathrm{SNR}_l > 1$）与设计超参/Rescale 提供完整客观依据。

---

## 1. 数据、种子与计算预算

1. **噪声种子**：固定 **8 个独立随机种子** `SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]`（与 `12_03_question_1_SNR_analysis` 完全一致）。
2. **评测数据集**：
   - 采用在线流式累加（每张图跑完 8 个种子后当场在 GPU/CPU 上算出该图各层的 $S, V, \mathrm{SNR}, \mathrm{AUROC}$ 标量并释放中间特征张量，无需把几十层的 4D 张量写入磁盘！）。
   - 由于每图仅需 `8 × 4 = 32 NFE`（无需跑 `prox` 和 VAE 解码！），**700 张全量图仅需 `22,400` 次 UNet 前向**（在 3–4 张 A100 上约 10–12 分钟即可跑完 PIE-Bench 全部 700 张图！若因 Hook 开销导致全量预估超过 25 分钟，则退回与 Q1-exp3 相同的固定 200 张全类别代表子集，并在 `DEVIATIONS_q3.md` 中说明）。
3. **观测时间步**：
   - **主分析时间步**：ChordEdit 主力步 **`t = 0.75`**（占弦场权重 85.7%）；
   - **附表对照时间步**：高噪步 **`t = 0.90`**（同一次 4 元素批前向自动产出，0 额外 NFE）。

---

## 2. SD-Turbo UNet 模块系统划分（必须不重不漏覆盖以下全部模块）

`stabilityai/sd-turbo` 的去噪器继承自 SD 2.1 `UNet2DConditionModel`（输入 `[4, 64, 64]`，四级通道 `[320, 640, 1280, 1280]`）。请按前向数据流拓扑顺序（记录 `topo_idx = 0, 1, 2, ...`），对以下 **4 大区域标签 (`region`) × 6 类算子块 (`block_type`)** 挂载只读 `forward_hook`：

### 2.1 区域一：`down`（Encoder，`[4,64,64] → [1280,8,8]`，含 `conv_in` 与 `down_blocks.0 ~ 3`）
- **`conv`（输入与下采样卷积块，共 4 个）**：
  - `conv_in`（`4 → 320`, `64×64`）
  - `down_blocks.{0,1,2}.downsamplers.0`（stride-2 `Conv2d`：`64→32`, `32→16`, `16→8`）
- **`res`（残差卷积块 `ResnetBlock2D`，共 8 个）**：
  - `down_blocks.{0,1,2,3}.resnets.{0,1}`（分辨率依次为 `64, 64, 32, 32, 16, 16, 8, 8`）
- **`att_self` / `att_cross` / `att_block`（注意力相关块，前 3 个 Stage 各 2 处，共 6 处；`down_blocks.3` 纯卷积无注意力）**：
  对每个 `down_blocks.{0,1,2}.attentions.{0,1}`（`Transformer2DModel`），分别记录三个粒度的输出：
  1. `att_self`：`transformer_blocks.0.attn1` 的输出（自注意力，仅空间内部交互）；
  2. `att_cross`：`transformer_blocks.0.attn2` 的输出（交叉注意力，**唯一直接读取 prompt 文本 `K, V` 的子层**）；
  3. `att_block`：整个 `Transformer2DModel` 模块的最终输出（融合了残差、`attn1`、`attn2` 与 `ff` 前馈网络之后的特征）。

### 2.2 区域二：`mid`（Bottleneck `h-space`，`[1280,8,8]`，`mid_block`）
- **`res`（共 2 个）**：`mid_block.resnets.0`、`mid_block.resnets.1`（注：`resnets.1` 即整个 `mid_block` 的最终输出，对应文献中的 `h-space`）。
- **`att_self` / `att_cross` / `att_block`（各 1 个）**：
  - `mid_block.attentions.0.transformer_blocks.0.attn1`（`att_self`）
  - `mid_block.attentions.0.transformer_blocks.0.attn2`（`att_cross`）
  - `mid_block.attentions.0` 整块输出（`att_block`）
- *（注：`mid` 分辨率恒为 `8×8`，无上下采样 `conv` 块。）*

### 2.3 区域三：`up`（Decoder，`[1280,8,8] → [4,64,64]`，含 `up_blocks.0 ~ 3` 与 `conv_out`）
- **`res`（共 12 个）**：`up_blocks.{0,1,2,3}.resnets.{0,1,2}`（每块入口已拼接对应 `Skip` 跳连，分辨率依次为 `8, 16, 32, 64`）。
- **`att_self` / `att_cross` / `att_block`（后 3 个 Stage 各 3 处，共 9 处；`up_blocks.0` 纯卷积无注意力）**：
  对每个 `up_blocks.{1,2,3}.attentions.{0,1,2}`（分辨率 `16, 32, 64`），同样分别记录 `att_self`（`attn1`）、`att_cross`（`attn2`）和 `att_block`（整块输出）。
- **`conv`（上采样与输出卷积块，共 4 个）**：
  - `up_blocks.{0,1,2}.upsamplers.0`（插值 + `3×3 Conv2d`：`8→16`, `16→32`, `32→64`）
  - `conv_out`（最终输出卷积 `320 → 4`, `64×64`）

### 2.4 跨区桥梁：`skip`（共 12 条 `down_block_res_samples`）
- 直接截取编码器向解码器传递的全部 **12 个跳连张量** `skip_00` 至 `skip_11`（准确标注每条跳连对应的源模块名称及空间分辨率 `64 / 32 / 16 / 8`）。

---

## 3. 编辑区 `Mask_in` 对齐与信噪统计指标定义

1. **多分辨率 `Mask_in` ($I_H$) 对齐**：
   - 若某模块输出为序列形状 `[B, H*W, C]`（如 `attn1`、`attn2`），先 reshape 为空间张量 `[B, C, H, W]`，其中 $H \in \{64, 32, 16, 8\}$。
   - 对原始 `512×512` 二值 GT Mask `mask512`，使用步长 $s = 512 / H$ 做平均池化：`mask_H = (avg_pool2d(mask512, s, s) > 0.5)` 得到前景像素集 $I_H$。
   - **防小物体空集保护**：若极少数小目标图像在 $H=8$（或 $16$）下所有像素池化值均 $\le 0.5$ 导致 $|I_H| == 0$，则取池化值最大的那个像素位置作为 $I_H$（保证 $|I_H| \ge 1$，不产生 `NaN`），并在日志中统计触发次数。

2. **逐模块无偏 $S_{\text{in}}, V_{\text{in}}$、归一化能量与 `SNR` 公式**：
   对任意模块 $l$（形状 $C_l \times H_l \times W_l$），取 $K=8$ 个种子的特征差分 $\Delta h_l^{(k)} = h_{l,\text{tar}}^{(k)} - h_{l,\text{src}}^{(k)}$（同時切片验证 $K=4, 6, 8$ 收敛性，主表统一报 $K=8$）：
   - 跨种子样本均值：$\overline{\Delta h}_{l,p} = \frac{1}{K}\sum_{k=1}^K \Delta h_{l,p}^{(k)} \in \mathbb{R}^{C_l}$；
   - **每像素每通道无偏方差与信号能量**（除以 $|I_H| \cdot C_l$ 消除不同层分辨率和通道数 `320/640/1280` 的维度差异）：
     $$\hat{V}_{\text{in}, l} = \frac{1}{|I_H| C_l}\sum_{p \in I_H}\frac{1}{K-1}\sum_{k=1}^K \|\Delta h_{l,p}^{(k)} - \overline{\Delta h}_{l,p}\|_2^2, \qquad \hat{S}_{\text{in}, l} = \left(\frac{1}{|I_H| C_l}\sum_{p \in I_H}\|\overline{\Delta h}_{l,p}\|_2^2\right) - \frac{\hat{V}_{\text{in}, l}}{K}$$
   - **特征激活尺度归一化能量（解决不同模块绝对激活值相差数万倍的横比问题）**：
     记目标分支在该层前景内的平均特征能量 $E_{\text{act}, l} = \frac{1}{K |I_H| C_l}\sum_{k=1}^K \sum_{p \in I_H}\|h_{l,\text{tar}, p}^{(k)}\|_2^2 + 10^{-12}$，计算相对信号与相对方差强度：
     $$\tilde{S}_{\text{in}, l} = \frac{\max(\hat{S}_{\text{in}, l}, 0)}{E_{\text{act}, l}}, \qquad \tilde{V}_{\text{in}, l} = \frac{\hat{V}_{\text{in}, l}}{E_{\text{act}, l}}$$
   - **无量纲信噪比与有界信号占比**：
     $$\mathrm{SNR}_{\text{in}, l} = \frac{\max(\hat{S}_{\text{in}, l}, 0)}{\hat{V}_{\text{in}, l} + 10^{-12}}, \qquad \rho_{\text{sig, in}, l} = \frac{\max(\hat{S}_{\text{in}, l}, 0)}{\max(\hat{S}_{\text{in}, l}, 0) + \hat{V}_{\text{in}, l} + 10^{-12}} \in [0, 1]$$
   - **空间定位 AUROC（辅助参考，仅对 Cat 0–7 计算）**：将逐像素通道范数 $\|\overline{\Delta h}_{l,p}\|_2$ 双线性上采样至 `64×64` 并经 `GaussianBlur(σ=2)` 后，相对 `mask64` 计算连续值 `auroc_in`。
   - **普适物理判据标记列 `pass_S_gt_V`**：判断该层全集 `SNR_in` 中位数是否严格满足 **$\mathrm{SNR}_{\text{in, median}} > 1.0$**（即 $S_l > V_l \iff \rho_{\text{sig, median}} > 0.5$）。

---

## 4. 上卡前必过的 3 项健全性自检（Sanity Checks）

1. **T1（首次接触文本前严格零差分）**：在 `c_src != c_tar` 时，`conv_in`、`down_blocks.0.resnets.0` 以及对应的前两条 `Skip`（`skip_00`, `skip_01`）尚未经过任何 `attn2` 文本交互，其 $\max|\Delta h|$ 必须严格等于 **`0.00e+00`**！一旦在经过 `down_blocks.0.attentions.0.attn2` 后，$\Delta h$ 立即非零。这直接验证 Hook 顺序与源/目标分支配对绝对无误。
2. **T2（同文本全网零差分）**：当输入 `c_src == c_tar` 时，全网所有 Hook 节点的 $\max|\Delta h| \equiv 0.0$。
3. **T3（末端输出与 Q1 报告对齐）**：最末端 `conv_out` 换算为 $\hat{x}_0$ 差分后，其在 $K=8$ 下的 `SNR_in` 与 `rho_sig_in` 必须与 `12_03_question_1_SNR_analysis/exp1_snr_summary.csv` 中的 `R_075`（中位 `SNR = 0.169, ρ_sig = 0.116`）和 `R_09`（中位 `SNR = 0.154, ρ_sig = 0.107`）一致！

---

## 5. 交付物清单（全部存入 `deepseek_talk/12_04_question_3_unet_analysis/`）

1. **`REPORT_q3_anatomy.md` 与 `DEVIATIONS_q3.md`**：
   - 核心汇总分析：
     - (a) 在 `Down`、`Mid`、`Up` 三个区域内对比 `Res`、`Conv`、`Skip`、`Self-Attn (attn1)`、`Cross-Attn (attn2)`、`Att-Block` 六类模块的信噪比差异（解释为什么 `attn2` 输出的高纯度信号一汇入 `Att-Block / Res / Conv` 主干就被背景噪声稀释）；
     - (b) 沿 `Down → Mid → Up` 纵向对比同一类模块的变化规律（特别是 `att_cross` 16 层里哪几层满足 $S_l > V_l$，哪几层在解码器末端跌破 `SNR = 1`）；
     - (c) 检验 $S_l > V_l$ 层筛选结果在 PIE-Bench **全部 10 个编辑类别**上是否一致成立（跨类别普适性检验！）。
2. **CSV 数据表**：
   - `q3_matrix_region_x_block_t075.csv`（及 `_t090.csv`）：**`region` (`down`/`mid`/`up`/`skip`) × `block_type` (`res`/`att_self`/`att_cross`/`att_block`/`conv`/`skip`) 的全景汇总表**（含模块总数、满足 $S_l>V_l$ 的模块数、`S_in_med`, `V_in_med`, `rel_S_in_med`, `rel_V_in_med`, `SNR_in_mean`, `SNR_in_med`, `rho_sig_in_mean`, `rho_sig_in_med`, `auroc_med`）；
   - `q3_stage_breakdown_t075.csv`：细分到每个 Stage（`down.0, down.1, down.2, down.3, mid, up.0, up.1, up.2, up.3`）× `block_type` 的中位数/均值汇总表；
   - `q3_all_modules_ordered_t075.csv`（及 `_t090.csv`）：按前向拓扑顺序排列的全网所有单个模块（~75 行）明细表，含 `topo_idx, region, stage, hw, channels, block_type, module_name, S_in_mean, S_in_med, V_in_mean, V_in_med, rel_S_in_med, SNR_in_mean, SNR_in_med, rho_sig_in_med, auroc_med, pass_S_gt_V`；
   - `q3_cross_category_snr_t075.csv`：各模块在 10 个编辑类别上的 `SNR_in_med` 与 `pass_S_gt_V` 矩阵表。
3. **3 张可直接放进 PPT / 论文的诊断图（PNG + PDF 矢量版）**：
   - `fig1_region_x_block_matrix.png/.pdf`：`Down / Mid / Up` 三大区域内各类块（`Res`, `Conv`, `Skip`, `Self-Attn`, `Cross-Attn`, `Att-Block`）的 `SNR_in`（对数轴，画 `SNR=1` 红虚线）与信号占比 `ρ_sig`（画 `0.5` 红虚线）分组对比图；
   - `fig2_unet_topological_snr_profile.png/.pdf`：横轴按 U-Net 前向拓扑顺序（从左到右依次标出 `Down 64→32→16→8` | `Mid 8` | `Up 8→16→32→64` 分区背景色带），画出全网每一个模块的 `SNR_in`（上图）、归一化相对信号强度 $\tilde{S}_{\text{in}}$（中图）与定位 `AUROC`（下图），用醒目颜色区分 `Cross-Attn`、`Self-Attn`、`Att-Block`、`Res`、`Conv`、`Skip`；
   - `fig3_universality_across_categories.png/.pdf`：`16 层 Cross-Attn + 代表性 Res/Skip 层`（纵轴）× `PIE-Bench 10 个编辑类别`（横轴）的 `SNR_in` 热力图（用边框标出 `SNR > 1` 区域），直观检验 $S_l > V_l$ 选层准则是否具备跨任务普适性。

