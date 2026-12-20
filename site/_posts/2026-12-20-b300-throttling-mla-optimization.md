---
layout: post
title: "B300 降频及 MLA 性能优化"
date: 2026-12-20 17:33:00 +0800
description: "分析 B300 功耗降频特性，记录 block-scaled FP8 decode MLA 与 decode sparse MLA（2-CTA TMA load + Dual GEMM）的核心优化与实测收益。"
published: true
math: true
categories: [GPU算子优化]
tags: [B300, MLA, FlashMLA, FP8, CUDA, Attention]
---

## 降频

B300 单卡最高功耗约 **1,100 W**，最大 SM 参考频率约为 **2.07 GHz（2,070 MHz）**

| 测量 | TFLOPS | 时钟 | FP8 利用率 |
|---|---|---|---|
| MMA 吞吐基准（零操作数） | 4580 | 2032 MHz | 91.6% |
| cuBLAS GEMM 16k * 16k * 16k | 3509 | 1490 MHz | 70.2% |
| decode MLA compact c128 32k | 2527 | 1783 MHz | 50.5% |
| decode MLA compact c128 64k | 2656 | 1776 MHz | 53.1% |

decode MLA 的 tensor core 有空闲，因此功耗低、降频轻。而 cuBLAS TC 一直运算，导致降频严重。

所以个人理解 tensor core 使用有 2 个阶段：

1. 频率高、TFLOPS 低。此时 tensor core 还没打满，降频不严重
2. 频率低、TFLOPS 高。此时 tensor core 打满，导致降频

**当前的 decode MLA 还在第一个阶段**

相关论文：<https://arxiv.org/abs/2612.14635> 对降频做了深入分析与建模，即**单算子有收益不等于端到端有加速**

## 2. block-scaled FP8 decode MLA 优化

基本情况

- Clusters of 2 CTAs, 128 (token, head) rows per tile.
- QK: block-scaled MXFP8 UMMA for the NoPE part, bf16 UMMA for the RoPE part.
- SV: block-scaled MXFP8 UMMA. P is quantized to e4m3 with one ue8m0 scale per 32 keys.
- Two ping-pong softmax warpgroups.

### 2.1 K 和 V 分成两个 Stage，V 独立 load

- K 有 2 个 stage（`NUM_K_STAGES = 2`），QK MMA 结束时释放；V 有 2 个 stage（`NUM_V_STAGES = 2`），PV MMA 结束时释放
- V 由 warp 10 整块加载，不再 reload；V 的加载和 K 共用一个 TMA 描述符

为什么要独立 load V Cache：

当前做 2-SM 的 Attention MMA，QK 和 PV 都是 2-SM 的 MMA。QK 是 M128N128 的 MMA，SM0 和 SM1 各自拿 $1/2$ 的 blockN，PV 是 M128N256。

![mma_2sm_kv_split](/assets/images/posts/b300-throttling-mla-optimization/mma_2sm_kv_split.png)

**QK（S = Q · Kᵀ）**：B 操作数按 N 对半分，而 QK 的 N 是 `key_len` dim。所以每个 CTA 要的是 **64 个 key 的全部 576 个通道**

**PV（O = P · V）**：B 操作数按 N 对半分，而 PV 的 N 是 `hidden` dim。所以每个 CTA 要的是 **128 个通道的全部 128 个 key**。

### 2.2 correction warp（warp 4-7）负责 O 的重缩放和 epilogue

softmax 每个 block 把 O 的缩放系数写进 SMEM（`OFF_COR`，2 个 stage，`BAR_COR_READY` / `BAR_COR_FREE`）；correction warp 需要时改 O，然后在 `BAR_O_READY` 上放行 SV(k)；最后一个 block 之后做 epilogue（`_correction_and_epilogue_skv` 942）。

### 2.3 对 K stage 细分 chunk

按照 latent dim=64 分 chunk，前 256 latent dim 到达就立马做 QK MMA，这部分参考 FlashMLA。

`K_PARTS = ((SLOT_ROPE, 0, 1), (2, 3))`。每个 K stage 的 A 段（RoPE + latent chunk 0、1）和 B 段（chunk 2、3）；QK 发完 A 段的 12 条 MMA 就提交释放 A，K 加载 warp 可以先装下一个 block 的 A 段。

为什么：打点显示 QK 等 K input 的 block 占 62%，平均 229 ns。提前释放半个 stage，K(k+2) 的前半就能早一点开始加载。

### 2.4 softmax 部分小优化

softmax 的循环体变成 `_softmax_block_skv(..., MASK)`（621）。每个 warp 用 `redux.sync.min` 取本 warp 有效行的 kv 末端（越过 tile 末尾的行不算，它们 Q 为 0、结果不写回），算出前面多少个 block 的 64 个 key 对所有行都有效；这些 block 走 `MASK=False`（编译期就没有掩码代码），其余走带掩码的版本。两个循环，没有动态分支（`_softmax_skv` 590-609 行）。

为什么：打点：**PV 在 94% 的 block 上等 P**，平均 381 ns；P 晚到是因为和 QK 发射 warp 同一个 SM 的两个 softmax warp 每个 block 慢约 230 ns。

**先存 P 再交接 L**

做了什么：每个 block 先等 P 缓冲空出、存 P 和它的 scale、到达 `BAR_S_READY`，之后才等另一组交出 L、更新并交出自己的 L

为什么：原来要等另一组 4 个 warp 都交出 l 才能存 P，这一步中位约 160 ns；而且另一组里的慢 warp 会把这一组的 P 一起拖晚。参考 FlashInfer 是先存 P、通知 PV，再算行和

### 2.5 多个并发和 kv 长度上收益对比

CG2：baseline 实现

SKV：这版本优化（bit-wise 一致）

并发 c ∈ {1, 4, 8, 16, 32, 64, 96, 128} × 上下文 ∈ {4K … 256K}；c 是全局并发，每个 rank 计算其中 ⌈c / 8⌉ 个请求

#### 1. decode（SKV / CG2，括号里是 SKV µs / CG2 µs）

| c \ ctx | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|---|
| 1 | 0.983 (23.0 / 23.4) | 0.978 (27.2 / 27.9) | 0.974 (29.7 / 30.5) | 1.024 (35.7 / 34.9) | 0.987 (44.1 / 44.7) | 0.970 (58.7 / 60.5) |
| 4 | 0.987 (23.0 / 23.3) | 0.995 (27.3 / 27.4) | 0.968 (29.8 / 30.8) | 1.002 (35.3 / 35.3) | 1.004 (44.8 / 44.6) | 0.964 (58.4 / 60.6) |
| 8 | 0.985 (25.1 / 25.4) | 0.980 (30.6 / 31.2) | 0.985 (32.9 / 33.4) | 1.008 (38.9 / 38.6) | 0.986 (47.9 / 48.6) | 0.957 (62.4 / 65.1) |
| 16 | 0.980 (27.0 / 27.5) | 0.960 (29.2 / 30.4) | 1.012 (35.7 / 35.3) | 0.985 (43.9 / 44.5) | 0.954 (58.3 / 61.1) | 0.961 (87.5 / 91.0) |
| 32 | 0.981 (25.6 / 26.1) | 0.969 (32.3 / 33.3) | 1.001 (41.7 / 41.7) | 0.967 (56.1 / 58.0) | 0.944 (84.0 / 88.9) | 0.965 (142.0 / 147.1) |
| 64 | 0.947 (26.3 / 27.7) | 0.986 (41.0 / 41.6) | 0.958 (55.2 / 57.6) | 0.940 (84.1 / 89.5) | 0.954 (139.6 / 146.3) | — |
| 96 | 1.016 (29.0 / 28.5) | 0.972 (47.6 / 48.9) | 0.938 (68.5 / 73.0) | 0.956 (111.7 / 116.9) | 0.942 (199.1 / 211.3) | — |
| 128 | 0.954 (31.2 / 32.7) | 0.952 (55.9 / 58.8) | 0.945 (86.0 / 91.0) | 0.949 (148.6 / 156.6) | — | — |

decode: 44 个 shape，几何平均 0.973，最好 0.938，最差 1.024，SKV 更慢的 7 个，输出逐位相同 44 个

#### 2. verify（SKV / CG2，括号里是 SKV µs / CG2 µs）

| c \ ctx | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|---|
| 1 | 1.007 (24.6 / 24.4) | 1.030 (32.8 / 31.8) | 1.005 (41.5 / 41.3) | 0.975 (60.9 / 62.5) | 0.924 (94.8 / 102.7) | 0.922 (168.4 / 182.8) |
| 4 | 0.995 (24.0 / 24.2) | 1.033 (32.0 / 31.0) | 0.996 (41.3 / 41.5) | 0.962 (60.0 / 62.4) | 0.926 (94.8 / 102.3) | 0.926 (168.7 / 182.2) |
| 8 | 0.984 (24.9 / 25.3) | 1.012 (32.6 / 32.3) | 0.997 (42.2 / 42.3) | 0.963 (61.2 / 63.5) | 0.927 (96.0 / 103.5) | 0.926 (169.9 / 183.4) |
| 16 | 1.035 (28.2 / 27.2) | 1.006 (42.5 / 42.3) | 0.956 (60.2 / 63.0) | 0.944 (98.2 / 104.0) | 0.907 (165.7 / 182.6) | 0.941 (317.8 / 337.9) |
| 32 | 0.983 (33.2 / 33.8) | 0.957 (62.0 / 64.8) | 0.931 (97.0 / 104.1) | 0.924 (170.8 / 184.9) | 0.921 (310.4 / 337.0) | 0.948 (630.6 / 665.1) |
| 64 | 0.958 (58.7 / 61.2) | 0.922 (114.7 / 124.4) | 0.900 (183.2 / 203.5) | 0.913 (332.6 / 364.3) | 0.924 (625.1 / 676.1) | — |
| 96 | 0.933 (51.4 / 55.1) | 0.892 (128.6 / 144.1) | 0.924 (241.6 / 261.4) | 0.917 (451.9 / 493.0) | 0.945 (924.6 / 978.8) | — |
| 128 | 0.941 (102.2 / 108.5) | 0.902 (221.0 / 245.1) | 0.885 (373.0 / 421.5) | 0.912 (708.3 / 776.9) | — | — |

verify: 44 个 shape，几何平均 0.950，最好 0.885，最差 1.035，SKV 更慢的 7 个，输出逐位相同 44 个

#### 3. compact（SKV / CG2，括号里是 SKV µs / CG2 µs）

| c \ ctx | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|---|
| 1 | 0.957 (23.0 / 24.0) | 1.001 (30.1 / 30.1) | 0.974 (39.1 / 40.2) | 0.932 (56.3 / 60.4) | 0.893 (89.9 / 100.6) | 0.869 (155.3 / 178.6) |
| 4 | 0.984 (23.5 / 23.9) | 1.001 (30.4 / 30.4) | 0.978 (39.8 / 40.7) | 0.931 (56.6 / 60.8) | 0.900 (90.5 / 100.6) | 0.869 (155.6 / 179.1) |
| 8 | 0.971 (23.4 / 24.1) | 1.009 (30.7 / 30.4) | 0.988 (39.7 / 40.2) | 0.932 (57.1 / 61.3) | 0.899 (91.0 / 101.2) | 0.868 (155.5 / 179.2) |
| 16 | 1.018 (26.8 / 26.4) | 0.987 (40.3 / 40.8) | 0.932 (57.3 / 61.6) | 0.910 (92.1 / 101.2) | 0.879 (156.9 / 178.6) | 0.871 (289.1 / 331.9) |
| 32 | 0.960 (30.1 / 31.4) | 0.940 (51.7 / 55.0) | 0.926 (78.6 / 84.9) | 0.932 (134.9 / 144.8) | 0.903 (237.9 / 263.5) | 0.951 (480.1 / 504.9) |
| 64 | 0.968 (40.8 / 42.1) | 0.940 (83.8 / 89.1) | 0.908 (134.4 / 148.0) | 0.928 (248.6 / 267.9) | 0.915 (466.3 / 509.7) | — |
| 96 | 0.881 (47.6 / 54.1) | 0.857 (121.2 / 141.5) | 0.849 (217.9 / 256.8) | 0.831 (406.3 / 489.2) | 0.832 (793.5 / 953.4) | — |
| 128 | 0.898 (51.8 / 57.7) | 0.887 (130.4 / 146.9) | 0.879 (231.4 / 263.3) | 0.909 (455.5 / 501.0) | — | — |

compact: 44 个 shape，几何平均 0.923，最好 0.831，最差 1.018，SKV 更慢的 4 个，输出逐位相同 44 个

| 测量 | TFLOPS（执行量） | 时钟 | FP8 利用率（÷5000） | 有效量 TFLOPS |
|---|---|---|---|---|
| c128 32k，整个 kernel（230.2 µs） | 2656 | 1760 MHz | 53.1% | 2378 |
| c128 64k，整个 kernel（437.5 µs） | 2795 | 1748 MHz | 55.9% | 2503 |
| c128 32k，稳态 | 2976 | 1760 MHz | 59.5% | 2665 |
| c128 64k，稳态 | 2967 | 1748 MHz | 59.3% | 2657 |

**稳态下有 3000 TFLOPS**

## decode sparse MLA 优化

这个算子的情况是：MXFP8 nope KV，BF16 rope，load KV 后，反量化到 BF16，做 BF16 的 MMA

**这个算子是绝对的 IO bound，所以必须做 FP8 load，in kernel dequant**。<https://github.com/FangWu0314/FlashMLA/pull/1>

### 2CTA: TMA load

baseline 的方案是 LDG 在寄存器反量化，并存到 SMEM。这样可以避免 FP8 KV 对 SMEM 的占用，但是**LDG 本身很难打满 HBM 带宽**

2-SM CTA 的 B operand 减半（dual GEMM：每个 CTA 只放 block 内 64 个 token 的一半维度，即 NoPE 256 维 + RoPE 32 维），SMEM 空余空间更大，可以开 2 类 KV buffer，第一类是 MXFP8 KV，存 TMA gather4 load 的 KV；第二类是由 dequant warp dequant 写回 SMEM 的 BF16 KV。RoPE 本身是 BF16，由 TMA 直接 gather 进独立的 RoPE ring，不经过 dequant。

| 区域（每个 CTA） | 基线：FasterMLA head96（1 CTA，96 头） | PR #1（2-CTA，每 CTA 64 头） |
| :-- | :-- | :-- |
| Q NoPE / RoPE（BF16） | 96 + 12 KB | 64 + 8 KB |
| S（softmax 后的 P，BF16，1 级） | 12 KB | 8 KB |
| P 交换区（FP32，合并 dual GEMM 的两片 P） | — | 16 KB |
| BF16 K/V NoPE ring | 3 个半 block 槽 × 32 KB = 96 KB | 2 级 × 64 行 × 256 维 × 2 B = 64 KB |
| BF16 K RoPE ring | 1 级 × 64 行 × 64 维 × 2 B = 8 KB | 2 级 × 64 行 × 32 维 × 2 B = 8 KB |
| MXFP8 raw KV ring（新增） | —（LDG 进寄存器） | 2 级 × 64 行 × (288 + 8) B = 37 KB |
| 稀疏索引 ring | 0.75 KB（3 级 × 64 × 4 B mask bias） | 约 1 KB（4 级 × 64 × 4 B TMA 坐标 + 有效位） |
| 行 max/sum、barrier 等 | 约 1.2 KB | 约 1.4 KB |
| **合计** | **231408 B（226 KB）** | **212352 B（207 KB）** |

- V 就是 NoPE K：PV 直接把同一个 BF16 K 槽按 MN-major 读，不再另外加载 V。

MMA（都是 `cta_group::2`，BF16 输入、FP32 累加）：

- QK MMA M128、N128：A = TMEM 里的 Q，B = SMEM 里的 K。两条 UTCMMA 累加到同一个 P：NoPE（K = 256，SW128）和 RoPE（K = 32，SW64；swizzle 不同所以分开发）。
- PV MMA M128、N256：A = SMEM 里的 S，B = BF16 K 槽（当 V 用）；CTA0 出 O[:, 0:256]，CTA1 出 O[:, 256:512]。
- TMEM（每 CTA 512 列）：O 0–255，Q NoPE 256–383，Q RoPE 384–399，P 400–463。
- dual GEMM 的 P 在 TMEM 里是两片部分和（行 0–63、64–127，各对应一半维度），softmax warp 取出后经 P 交换区相加。

### 线程分工

每个 CTA 512 线程（16 个 warp）。

| warp | 工作 |
| :-- | :-- |
| 0–3 | Q：TMA 读进 SMEM，再 UTCCP 进 TMEM；O：TMEM → SMEM → TMA 写出（split 时写 FP32 部分和） |
| 4–7 | dequant：读 raw ring，E4M3 × UE8M0 → BF16，写 BF16 K 槽。8 个 lane 负责 1 个 token，每步 LDS 8 B、STS 16 B |
| 8 | 只有 CTA0 的 1 个线程：发整个 cluster 的 UTCMMA |
| 9 | LDG 读稀疏索引（提前读下一 block），算 TMA 坐标和有效位，写索引 ring |
| 10 | raw NoPE：每 block 16 条 `tma_gather4`（每条 4 行）→ raw ring；CTA0 的各 lane 另拷 scale；no-split 时负责 CLC |
| 11 | RoPE：每 block 16 条 `tma_gather4`（`cta_group::2`）→ RoPE ring |
| 12–15 | softmax：取 P、mask、合并两片 P、行 max、exp2、写 S；行 max 增长超过 6（log2）才重缩放 O；最后算 LSE |

### Dual GEMM

![dual_gemm_2cta](/assets/images/posts/b300-throttling-mla-optimization/dual_gemm_2cta.png)

- 传统的 head128，KV block len=64 的 2-CTA MMA，QK 的 N 是 key dim，不同的 CTA 拿不同的 key len 的整个 hidden dim tensor。同时，单 CTA 的 MMA M=64，在 `.ws` mode 下，需要把 A operand 在 lane64-128 也 copy 一份。结果 D 在 tmem 排布：前 64 lane 对应前 1/2 的 N，后 64 lane 对应后 1/2 的 N
- FlashMLA 把 Q 的 512 dim 折成 2 半，分别放在 tmem 的前 64 lane 和后 64 lane；同时，B operand 不再按 key len 分配到 2 个 CTA，而是同样沿 512 hidden dim 分到 2 个 CTA，每个 CTA 拿 256 hidden dim。而对于 tensor core，它不知道我们是按 hidden dim 拆分成 CTA，仍按前 1/2 N 的 B operand 在 CTA0，后 1/2 N 的 B operand 在 CTA1；结果 D 还是前 64 lane 对应前 1/2 的 N，后 64 lane 对应后 1/2 的 N。而实际上，D1 和 D2 都是对同一个 64 KV block 做的 MMA，只是 reduce 维度不同，所以最后需要做个 reduce

这样做的好处是：后面的 PV 计算的 V 和前面 QK 计算的 K，都是对 hidden dim 维度的切分，共用同一块数据，无需额外的 V load。

### 优化结果

性能（PR 实测）：GB300，context 64K，top-k 2048 全有效，96 头，单位 us。形状 = 请求数 × 每请求 query 数。FasterMLA = sglang 现用的 K3.1 decode 算子（原版 / stream-K 优化版）；本算子按 128 头计算。

| 形状（行数） | FasterMLA 原版 | FasterMLA stream-K | 本算子 split-KV | 本算子 no-split | 最优 ÷ 原版 / ÷ stream-K |
| :-- | --: | --: | --: | --: | :-- |
| 16×5（80） | 95.3 | 74.0 | **63.1** | 90.2 | 0.66 / 0.85 |
| 2×5（10） | 23.3 | 23.6 | **22.0** | 46.4 | 0.94 / 0.93 |
| 16×1（16） | 26.9 | 26.9 | **25.7** | 46.8 | 0.96 / 0.96 |
| 8×5（40） | 44.7 | 44.6 | **39.2** | 47.5 | 0.88 / 0.88 |
| 32×5（160） | 187.4 | 125.4 | **107.6** | 132.5 | 0.57 / 0.86 |
| 40×5（200） | 188.2 | 159.0 | **131.6** | 134.3 | 0.70 / 0.83 |
| 64×5（320） | 280.5 | 239.3 | **197.6** | 217.8 | 0.70 / 0.83 |
| 96×5（480） | 372.0 | 348.0 | **286.5** | 302.6 | 0.77 / 0.82 |
| 1×1024（1024） | 637.3 | 637.0 | 659.0 | **598.5** | 0.94 / 0.94 |
