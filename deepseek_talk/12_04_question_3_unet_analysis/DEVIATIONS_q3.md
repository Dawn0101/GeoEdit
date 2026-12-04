# Q3 偏离记录

## Q3-D1. 任务书 T1 关于 `skip_00`/`skip_01` 的假设与 SD-Turbo 架构不符

- 任务书要求：`skip_00`、`skip_01` "尚未经过任何 attn2 文本交互，max|Δh| 必须严格为 0"。
- 实测：`skip_d0_0 = 1.240e-01`，**非零**。
- 原因：`CrossAttnDownBlock2D.forward` 的导出顺序是
  `resnet0 → attn0 → (导出 skip0) → resnet1 → attn1 → (导出 skip1) → downsample → (导出 skip2)`，
  所以**第一条跳连是在第一个注意力块之后才导出的**，早已带上文本差。
- 处理：把 T1 的有效断言改为 `conv_in` 与 `down_blocks.0.resnets.0` 严格 == 0（这两处确实在
  任何 attn2 之前），并**额外用 `skip_d0_0 > 0` 反过来验证 hook 顺序正确**。
  两者都通过，hook 与 src/tar 分支配对无误。
- 另：本 UNet 实际只有 **11 条** `down_block_res_samples`（不是任务书说的 12 条）：
  `d0_0,d0_1,d0_2, d1_0,d1_1,d1_2, d2_0,d2_1,d2_2, d3_0,d3_1`。

## Q3-D2. 两个 SNR 估计量：比值之均 vs 均之比

- 任务书 §3.2 定义的是 **先区域平均再求比值**（"ratio of means"）：
  `SNR = mean(S_p) / mean(V_p)`。本报告的 `SNR` / `rho_sig` 列即此定义。
- Q1 报告用的是 **逐像素比值再平均**（"mean of ratios"）：`SNR = mean_p(S_p/V_p)`（且未除以通道数）。
  两者对偏斜分布差异很大：`conv_out` 在 t=0.75 下 ratio-of-means 是 **0.109**，mean-of-ratios 是 **0.169**。
- 为同时满足"任务书定义"与"与 Q1 对齐"，CSV 里两套都存：`SNR`/`rho_sig`（任务书定义）与
  `SNR_mor`/`rho_mor`（Q1 对齐）。T3 用后者验收，**精确命中 Q1 的 0.169/0.116 与 0.154/0.107**。
- `pass_S_gt_V` 采用任务书定义（`SNR` 中位 > 1）。

## Q3-D3. 通道归一化

- 任务书要求 S/V 除以 `|I_H| · C_l`；本实现照做。
- Q1 的 S/V 未除通道数，因此 Q3 的 `S_in`/`V_in` 绝对值比 Q1 小 C 倍（conv_out 的 C=4），
  但 SNR 与 ρ 不受影响。

## Q3-D4. 空集保护的触发率

- 124,600 行中 **1,044 行**（0.84%）触发了"池化后 GT 为空 → 取最大池化像素"的保护，
  集中在 H=8 的小目标图；已记录在 `empty_mask` 列，这些图的 S/V 仍有效但只基于 1 个像素。

## Q3-D5. 时间与显存

- 全量 700 图 3 分片（GPU 1/2/3）耗时 **5.5 分钟**，远低于任务书 25 分钟上限，因此**未退回 200 图子集**。
- 显存峰值约 9 GB/进程（含 89 个 hook 的中间张量），无 OOM。
