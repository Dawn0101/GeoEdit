# 实验任务书：Token-Free 层内黄金区图拉普拉斯掩码探索 + 纯速度场层内伪 CFG 终极对比（PK ChordEdit & PreciseEdit）

- **输出目录**：所有报告、CSV 与图表统一存入 `deepseek_talk/12_07_tokenfree_mask_and_sota/`。
- **研究背景与核心目标**：
  1. 现有高精度掩码方法（如 `PreciseEdit`、`BudEdit`、`MGA`）强依赖文本 Token 对齐（抠差异词 `edit_idx` 或直接读 PIE-Bench 标注的 `blend_words`），在 **Remove（删除类，目标句无被删词）**、**Add（添加类，源图无锚点）** 及自由自然语言改写上天然脆弱或不对称；而早期在 UNet 外部末端提取的 Token-free 残差掩码（`q40_65`，基于 `conv_out`）已被 Q3 解剖证实 **90%–93.5% 的能量是单次随机噪声**（尤其 Cat 2 删除类 `SNR = 0.070`），导致掩码向背景漏噪、损失 PSNR。
  2. Q3 全网 89 节点解剖揭示：**UNet 内部的 `16×16` 中深层 `Cross-Attention (attn2)`（`Down.2` 2 层 + `Up.1` 3 层）是全网唯一同时具备高单次抗噪纯度（$\rho_{\text{sig}} \approx 65\%\text{–}89\%$，跨 Add/Remove 全类别 $S \gg V$）与最高空间定位精度（`AUROC = 0.91`）的黄金窗口**；同时 `32×32` 层的 `Self-Attention (attn1)` 定位 `AUROC` 高达 `0.920` 且同样完全不依赖文本 Token。
  3. 本实验分两步走：
     - **Stage 1（好 Mask 从哪里找）**：在 **100% Token-free、严格 5 NFE** 下，系统测试从层内黄金区提取特征差分种子 $m_0$ + `32×32` 自注意力图拉普拉斯闭式优化平滑 $(I + \mu L)^{-1}m_0$，找出定位 IoU（含 Add/Remove 专项）与编辑保真度最优的 Token-free 掩码 $M_{\text{TF}}$；
     - **Stage 2（最终方法组装与 SOTA 对比）**：严格保持 **`prox(t_c=0.3)` 纯原版不动（0% CFG）**、**零外部 SDS 吸引项（`k_coreA = 0`）**，验证**“有了好 Mask 后，层内伪 CFG 也只在 Mask 内部做”**的保真与语义收益，并在 200 图帕累托前沿与 **700 图全量（含 10 大编辑类别）** 上与 `Official ChordEdit`、`BudEdit`、`ER-Chord`、`PreciseEdit` 正面对比。

---

## 0. 四条铁律与上卡前必过健全性自检（Sanity Checks）

### 四条铁律（任何一条违反则结果作废）
1. **100% Token-Free 铁律**：我们的方法分支严禁读取 `blend_words`、严禁对 `c_src` / `c_tar` 做字符串 diff 找 `edit_idx`！（仅在跑对照标尺 `ref_phi_mask` 时允许用 P13 原版差异词逻辑）。
2. **严格 5 NFE / 图铁律**：4 次 UNet 前向计算弦速度场 `u_chord = (0.15·R(0.90) + 0.90·R(0.75)) / 1.05` + 1 次 UNet 前向执行 `prox(t_c = 0.3)`，绝不允许为提掩码多跑第 6 次前向！
3. **`prox(t_c = 0.3)` 纯原版铁律**：第 5 次 `prox(0.3)` 前向期间，**必须彻底关闭所有层内伪 CFG Hook（`alpha_prox ≡ 0`）**，保持 100% 官方原版流形投影！
4. **零外部 SDS 铁律**：速度场严禁混入任何外部目标吸引项 `A = x0_tar - x_s`（即 `k_coreA ≡ 0`），保证与论文正文“外部线性组合无法提升信噪比”的理论论证 100% 自洽。

### 上卡前必过 4 项单元测试
- **T1（Token-Free 接口纯洁性检查）**：断言 `extract_tokenfree_mask(...)` 函数不接收任何文本 token 索引或 prompt 字符串参数；当输入任意不等长、无公共词的自由改写 prompt 对时正常运行无异常。
- **T2（NFE 计数与 `prox` 零干预检查）**：挂计数器断言单图 `unet_forward_calls == 5`；断言当 `alpha_075 = 0` 且不加输出掩码时，输出与官方 `ChordEdit` 逐像素对齐（单批 4 元素模式下 `max|diff| == 0`）。
- **T3（层内掩码 `m_p` 真生效检查——防止漏传参退化！）**：在 Stage 2 中固定 $\alpha = 1.0$，断言开启层内掩码（`inlayer_mask != none`）与关闭层内掩码（`inlayer_mask == none`）产出的速度场 `u_chord` 满足 `max|u_masked - u_unmasked| > 1e-3`（严防 Q3-Step2 Stage A 中参数未传入导致数值逐位相等的 bug！），且在 $m_p = 0$ 处该层输出与未引导 $B_p$ 的最大差值 `< 1e-6`。
- **T4（同文本零差分退化检查）**：当 `c_src == c_tar` 时，所有候选层的特征差分种子 $\max |m_0| < 10^{-7}$。

---

## 1. Stage 1：探索最优 Token-Free 层内图拉普拉斯掩码（200 图快速定胜负）

### 1.1 符号回顾：目标分支 `t = 0.75` 层内 `attn2` 的三个现成特征量
在 `t = 0.75` 的任意一个 `Cross-Attention (attn2)` 子层 $l$ 中：
- **$A_l = \mathrm{Attn}(Q_{l,\text{src}}, K(c_{\text{src}}), V(c_{\text{src}}))$**：源分支（`src` 线）在该层的注意力输出；
- **$B_l = \mathrm{Attn}(Q_{l,\text{tar}}, K(c_{\text{tar}}), V(c_{\text{tar}}))$**：目标分支（`tar` 线）在该层对目标文本的注意力输出；
- **$B_{l,\text{src}} = \mathrm{Attn}(Q_{l,\text{tar}}, K(c_{\text{src}}), V(c_{\text{src}}))$**：目标分支用**自己的同一份图像查询 $Q_{l,\text{tar}}$** 去查源文本得到的对照输出（层内伪 CFG $\widetilde{B}_l = B_l + \alpha \cdot m_l \odot (B_l - B_{l,\text{src}})$ 本来就会算出它，0 额外 UNet 前向）。

### 1.2 `3 个黄金提取位置 × 2 种特征差分 = 6 组` 候选种子 $m_0$
固定在主力语义步 **`t = 0.75`** 提取空间变化能量图（每层先算通道维 L2 范数 $d_{l,p}$，再除以该层自身的空间均值 $\tilde{d}_l = d_l / (\mathrm{mean}_p(d_l) + 10^{-8})$ 做无参尺度对齐，双线性上采样至 `32×32` 后对集合 $\mathcal{L}$ 内的层取等权平均，得到种子 $m_0 \in \mathbb{R}_+^{1024}$）：

1. **3 个层位置集合 $\mathcal{L}$（直接源自 Q3 解剖表）**：
   - `pos1_down2`（**2 层**，`16×16`）：`down_blocks.2.attentions.{0,1}.attn2`（编码深层黄金区，$\mathrm{SNR} = 8.13, 3.93$，`AUROC = 0.91`，且在 UNet 前半程即算完）；
   - `pos2_16x16`（**5 层**，`16×16`）：`Down.2`（2 层）+ `up_blocks.1.attentions.{0,1,2}.attn2`（3 层）（全网所有 `16×16` 双黄金区，$\rho_{\text{sig}} \in [65\%, 89\%]$，`AUROC = 0.91`）；
   - `pos3_ms_16_32`（**7 层**，`32×32 + 16×16`）：在 `pos2_16x16` 基础上加入编码中层 `down_blocks.1.attentions.{0,1}.attn2`（2 层 `32×32`，首层 $\mathrm{SNR}=6.36$，`AUROC=0.86`），测试跨分辨率补充细节是否有益。

2. **2 种差分信号源**：
   - `branch_diff`（双分支输出差）：$d_{l,p} = \|B_{l,p} - A_{l,p}\|_2$；
   - `cfg_diff`（同 Query 纯 CFG 文本差）：$d_{l,p} = \|B_{l,p} - B_{l,\text{src},p}\|_2$。
   *(注：为同时验证“开启层内伪 CFG 放大前景信号后，是否反过来让顺手提取的 Mask 定位更准”，在 $\alpha = 0.0$（无 CFG 前向）和 $\alpha = 1.5$（开启全 16 层 `attn2` 伪 CFG 前向）下分别记录上述 6 组掩码相对 GT Mask 的定位指标！)*

### 1.3 统一边缘细化：Token-Free `32×32` Self-Attention 图拉普拉斯闭式平滑
拒绝繁琐超参网格，统一采用与 `PreciseEdit` 同源但 **100% Token-free** 的图拉普拉斯能量极小化：
1. 在同一趟 `t = 0.75` 前向中，顺手捕获解码中层 `up_blocks.2.attentions.{0,1,2}.attn1`（`32×32` 自注意力，Q3 解剖实测定位 `AUROC = 0.920`）跨头跨层平均的注意力矩阵（取源支与目标支的平均 $A_{\text{self}} = \frac{1}{2}(A_{\text{self,src}} + A_{\text{self,tar}}) \in \mathbb{R}^{1024\times 1024}$ 以对称兼顾 Remove 原物体轮廓与 Add 新物体轮廓）。
2. 对称化亲和矩阵 $W = \frac{1}{2}(A_{\text{self}} + A_{\text{self}}^\top)$，度矩阵 $D = \mathrm{diag}(W\mathbf{1} + 10^{-8})$，归一化亲和矩阵 $\hat{W} = D^{-1/2} W D^{-1/2}$，归一化图拉普拉斯 $L = I - \hat{W}$。
3. 求解二次凸优化 $\min_m \|m - m_0\|_2^2 + \mu \, m^\top L m$ 的精确闭式解（`torch.linalg.solve`，固定默认 $\mu = 1.0$，不调参；仅对胜出种子额外记一行无图拉普拉斯的纯 `GaussianBlur` 对照以量化图拉普拉斯的净贡献）：
   $$m^* = (I + L)^{-1} m_0 \in \mathbb{R}^{32\times 32}$$
4. 双线性上采样至 `64×64` 后转为软掩码 $M \in [0, 1]^{64\times 64}$：为保证与历史结果严格 Apple-to-Apple 可比，统一测试项目中已有的**两种零新参标准归一化**（无需发明新阈值）：
   - `norm_q40_65`：与旧版 `q40_65` 完全一致的分位数平顶线性斜坡（锁死掩码面积一致，纯粹比较定位准度）；
   - `norm_peak`：与 P13 `phi_mask` 完全一致的峰值归一化门控（直接与非 Token-free 的 `ref_phi_mask` 同口径横比）。

### 1.4 Stage 1 评测协议与筛选标准（固定 200 图子集）
将 6 组候选掩码（以及两个参照标尺：**旧外部末端残差 `base_ext_res_q40_65`** 与 **P13 Token 注意力掩码 `ref_phi_mask`**）统一挂载在相同的纯速度场层内伪 CFG（`only_075, all_16, α = 1.25, prox 原版`）上，输出 `stage1_mask_exploration_200.csv`，同时汇报：
1. **掩码几何定位质量（对 PIE-Bench GT Mask，Cat 0–7）**：
   - 全集 `Mask_IoU`、`AUROC`、物体内覆盖率 `mask_in`、背景误伤泄漏率 `mask_out`；
   - **重点单列**：**`IoU_Add`（Cat 1 + Cat 3 添加类均值）** 与 **`IoU_Remove`（Cat 2 + Cat 4 删除类均值）**！（直接检验 Token-free 层内掩码在 Add / Remove 上的对称优势，以及 $\alpha=1.5$ 相比 $\alpha=0$ 是否提升了 `IoU_Add`！）
2. **下游编辑质量（200 图全集）**：`psnr_unedit`, `lpips_unedit`, `struct_dist` (DINO), `clip_target_edit`, `delta_clip`。
3. **晋级规则**：选出综合表现最优（`Mask_IoU` 高且编辑 `PSNR + CLIP-E` 帕累托最优）的 **Top-1 Token-Free 掩码配置**（记为 $M_{\text{TF}}^*$）进入 Stage 2！

---

## 2. Stage 2：层内空间门控伪 CFG 组装与全量 SOTA 正面对比（200 图前沿 → 700 图终表）

拿到 Stage 1 胜出的最佳 Token-free 掩码 $M_{\text{TF}}^*$ 后，严格遵守 **4 条铁律（`prox(0.3)` 0% CFG、`k_coreA = 0`、100% Token-free、严格 5 NFE）**，验证你提出的核心机制——**“有了好 Mask，伪 CFG 也只在 Mask 内部做”**，并完成最终打榜。

### 2.1 三种 5-NFE 掩码耦合架构对比（在 200 图上扫 $\alpha \in \{0.0, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0\}$）
全网 16 层 `attn2` 在 `t = 0.75` 执行 $\widetilde{B}_{l,p} = B_{l,p} + \alpha \cdot m_{l,p} \cdot (B_{l,p} - B_{l,\text{src},p})$：

1. **`arch1_out_only`（层内不乘掩码 $m_{l,p} \equiv 1$，仅输出端门控）**：
   - 单批 4 元素算出 `u_chord` 并顺手提取 `t = 0.75` 的 $M_{\text{TF}}^*$ $\to$ 进原版 `prox(0.3)` 得 $x_{\text{prox}}$ $\to$ 最终单次门控 `x_out = (1 - M_TF*) * x_s + M_TF* * x_prox`。
2. **`arch2_inlayer_live`（单批 `4 + 1 = 5 NFE`，同趟实时层内门控——零拆批）**：
   - 在 `t = 0.75` 同一趟前向内：前 4 个 `attn2`（`Down.0/1`）用当前层自身差分归一化软门控；一旦流经 `Down.2`（第 5、6 个 `attn2`，`16×16` 黄金层）当场算出 `Down.2` 掩码，立即将其下采样/上采样作为后 10 个核心层（`Mid` + `Up.1~3`）的层内空间掩码 $m_{l,p}$，**确保解码阶段伪 CFG 严格只在 Mask 内部发生**！
   - `t = 0.75` 跑完后，用完整的图拉普拉斯 $M_{\text{TF}}^*$ 做最终输出合成（同时在 $\alpha=1.25, 1.5$ 测一组**双重一致门控**对照：进 `prox` 前也令 `x_mid = x_s + M_TF* * u_chord` 再过原版 `prox(0.3)`，检验抑制背景速度场进入 `prox` 是否进一步降低边界晕染、提升 PSNR/LPIPS）。
3. **`arch3_inlayer_relay09`（顺序双批 `2 + 2 + 1 = 5 NFE`，跨时间步图拉普拉斯接力门控）**：
   - 先跑 `t = 0.90` 的 2 元素批（`src, tar`，2 NFE，不开 CFG），跑完当场提取第一版完整的图拉普拉斯掩码 $M_{\text{TF}}^{(0.90)}$；
   - 再跑 `t = 0.75` 的 2 元素批（2 NFE），**全部 16 个 `attn2` 层直接拿着现成的 $M_{\text{TF}}^{(0.90)}$ 只在 Mask 内部做伪 CFG**；跑完后提取 `t = 0.75` 更新后的锐利图拉普拉斯掩码 $M_{\text{TF}}^*$ 过原版 `prox(0.3)`（1 NFE）并合成 `x_out`。

### 2.2 与五大同底座基线的 200 图帕累托前沿 & 700 图全量终极对比
1. **200 图完整前沿（`stage2_200_pareto_grid.csv`）**：
   - 汇总 `arch1 / arch2 / arch3` 在 7 个 $\alpha$ 下的全部指标；
   - 同图叠加外部步长缩放基线（`u_chord` 乘 $\lambda \in \{1.0, 1.3, 1.6, 2.0\}$ + 同一掩码，展示“外部缩放卡在低信噪比曲线上”）以及 P11 同底座 5-NFE 五大基线：**`Official ChordEdit`**、**`ER-Chord (μ=1)`**、**`BudEdit`**、**`PreciseEdit (原版带 γ)`**、**`PreciseEdit (修正版 γ=1)`**！
2. **700 图全量终表与 10 类别细分（`stage2_final_700_summary.csv` & `stage2_final_700_by_category.csv`）**：
   - 从 200 图前沿中自动选取 **2 个代表性工作点**（① **平衡 SOTA 点**，如 $\alpha \approx 1.25/1.5$，目标在 PSNR 与 CLIP-E 上同时超越 `Official ChordEdit` 与 `PreciseEdit (γ=1)`；② **高语义点**或**高保真点**）跑满 PIE-Bench 700 图全量！
   - 与 `deepseek_talk/p11/p11_700_summary.csv` 及 `p11_700_by_category.csv` 中的全部基线并表输出 **700 图总表 + 10 大编辑类别 `CLIP-E` 与 `PSNR` 细分表**（特别检验在 **Remove 类 Cat 2/4**、**Replace/Attribute 类 Cat 0/5/6/7/9** 以及 **Add 类 Cat 1/3** 上的表现！）。

---

## 3. GPU 资源纪律与交付物清单

- **GPU 纪律**：先 `nvidia-smi` 检查空闲卡，**严禁触碰已有他人进程的显卡**；任务结束确认所有子进程退出、显存回落。
- **交付物（全部存入 `deepseek_talk/12_07_tokenfree_mask_and_sota/`）**：
  1. **`REPORT_tokenfree_sota.md` 与 `DEVIATIONS.md`**：包含 T1–T4 自检结果、Stage 1 掩码探索结论（哪个位置、哪种差分最好、图拉普拉斯涨了多少 IoU/PSNR、CFG 是否反哺了 Add 类掩码定位）、Stage 2 层内掩码耦合结论与 700 图终极对比分析。
  2. **5 张核心 CSV 表**：
     - `stage1_mask_exploration_200.csv`（6 组候选 × 2 归一化 + 参照基线，含全集/Add/Remove 的 IoU 与编辑指标）
     - `stage1_cfg_on_mask_iou.csv`（$\alpha=0$ vs $\alpha=1.5$ 提取掩码的 IoU 对比，按全集/Add/Remove 分列）
     - `stage2_200_pareto_grid.csv`（`arch1/2/3` × $\alpha$ 扫描完整网格）
     - `stage2_final_700_summary.csv`（我方最优配置 vs 五大同底座基线的 700 图全量四项主指标）
     - `stage2_final_700_by_category.csv`（700 图 × 10 大编辑类别细分对比）
  3. **3 张论文级主图（PNG + PDF 矢量版）**：
     - `fig1_tokenfree_mask_iou_comparison.png/.pdf`：柱状对比外部残差 `conv_out` vs 层内黄金区（`Down.2` / `16×16` / 跨尺度）+ 图拉普拉斯在全集、`Add` 类、`Remove` 类上的 `Mask IoU` 与背景泄漏 `mask_out`；
     - `fig2_pareto_clip_vs_psnr_200.png/.pdf`：**论文核心战绩图**——横轴 `Background PSNR (dB)`、纵轴 `CLIP-E`，画出我方 Token-Free 层内伪 CFG 帕累托曲线 vs 外部步长缩放曲线 vs `ChordEdit / BudEdit / ER-Chord / PreciseEdit` 基线点；
     - `fig3_mask_visual_examples.png/.pdf`：挑选 4–6 张代表性样本（涵盖 **Add 添加**、**Remove 删除**、**Replace 替换**），可视化对比 `原图`、`GT Mask`、`旧外部残差掩码`、`我方 Token-Free 层内图拉普拉斯掩码` 与 `最终编辑结果`。
