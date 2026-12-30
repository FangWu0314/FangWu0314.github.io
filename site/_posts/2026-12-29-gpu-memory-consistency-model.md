---
layout: post
title: "GPU（PTX / CUDA）内存一致性模型"
date: 2026-12-29 14:32:00 +0800
description: "梳理 NVIDIA PTX 内存一致性模型的三个核心维度（Ordering、Scope、Proxy）、L1/L2/HBM 硬件同步路径，以及 Hopper/Blackwell 的 TMA 与 tcgen05 Proxy 机制。"
published: true
categories: [GPU算子优化]
tags: [PTX, CUDA, GPU, Memory Model, TMA, Hopper, Blackwell]
---

> 在做通算融合算子、跨 SM 交互算子时，经常被 `relaxed`、`release`、`acquire`、`fence` 等指令参数绕晕，因此梳理下 **NVIDIA PTX Memory Consistency Model（Volta 起正式引入，Hopper/Blackwell 扩展 Proxy 与异步引擎）** 知识。

## 1. 为什么需要内存一致性模型

在单线程视角里，代码按顺序逐行执行；但在多核 CPU / 多 SM / 多 GPU 环境下，有三层原因会打破顺序：

1. **编译器优化重排**：`nvcc` / `ptxas` 为隐藏延迟，会把无数据依赖的读写重新调度（指令重排、寄存器缓存、死写消除）。
2. **硬件乱序与写缓冲**：指令发射、LSU 访存队列、写合并（Write Combining）会让写操作并非按程序顺序到达内存。
3. **非一致的多级缓存层级**：每个 SM 有私有 L1 Cache，全卡共享 L2 Cache，多卡之间隔着 NVLink / PCIe。

**内存一致性模型（Memory Consistency Model, MCM）** 就是**软硬件之间的契约**：它精确规定在多线程/多卡并发读写共享内存时，**哪些读结果是合法的、需要插入什么同步原语才能保证期望的可见性与顺序**。

这里需要区分两个常混淆的概念：`缓存一致性`和`内存一致性`：

| 概念           | 关注范围             | 核心问题                                                     |
| -------------- | -------------------- | ------------------------------------------------------------ |
| **缓存一致性** | **单个内存地址**     | 多个核心对**同一个地址** `X` 的读写，是否能看到一致的修改顺序？（GPU 的 L1 默认不保证跨 SM 一致，L2 是单卡的一致性汇聚点） |
| **内存一致性** | **多个不同内存地址** | 对地址 `data` 的写与对地址 `flag` 的写，在另一线程看来是否保持特定先后顺序？ |

## 2. PTX 内存模型的三个核心维度

PTX 内存模型是一个 **Scoped, Weakly-Ordered（带作用域的弱序）模型**，可以拆解为三个正交维度：

- **强弱语义（Ordering）**：管顺序约束（`weak / relaxed / acquire / release / acq_rel / sc`）
- **作用域（Scope）**：管同步范围（`cta / cluster / gpu / sys`）
- **代理通道（Proxy）**：管硬件通路（`generic / async / tensormap / alias`）

### 2.1 内存操作的强弱语义（Memory Ordering）

PTX 将内存操作分为 **Weak（默认）** 与 **Strong（同步参与）** 两类：

| 修饰符              | 分类   |  是否需 Scope   | 核心语义                                                     | 典型用途                                                     |
| ------------------- | ------ | :-------------: | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **`.weak`**（默认） | Weak   |       否        | 没有任何跨线程顺序/可见性保证，完全依赖外部同步原语建立因果序 | 普通数据读写                                                 |
| **`.relaxed`**      | Strong |       是        | 保证**单地址**在作用域内的原子性与一致性，但**不保证**与其他地址读写的相对顺序 | 纯计数、与独立 `fence` 配合、已由外部保证可见性的信号量      |
| **`.acquire`**      | Strong |       是        | 仅用于读 / RMW：**后续**读写不能重排到它之前；与配对的 `release` 建立同步 | 消费者轮询标志位 `while (ld.acquire == 0)`，非 0 后读 data   |
| **`.release`**      | Strong |       是        | 仅用于写 / RMW：**先前**读写不能重排到它之后；确保此前写入对配对的 `acquire` 可见 | 生产者先生产数据，然后发布就绪标志 `st.release(flag, 1)`     |
| **`.acq_rel`**      | Strong |       是        | 同时具备 `acquire` 和 `release` 语义，**先前**读写不能重排到它之后，**后续**读写不能重排到它之前 | RMW 原子操作（`atom.acq_rel`）或 `fence.acq_rel`             |
| **`.sc`**           | Strong |       是        | 顺序一致性（仅用于 `fence.sc`）：在 `acq_rel` 之上额外建立全局单一全序 | Dekker 锁、Store Buffering（SB）模式                         |
| **`.volatile`**     | 特殊   |   隐式 `.sys`   | 近似 `.relaxed.sys`，且编译器/硬件不可消除或互相重排 volatile 操作。**注意：不提供 release/acquire 语义！** | 防止编译器把循环读优化进寄存器（不推荐用来代替 `acquire/release`） |
| **`.mmio`**         | 特殊   | 是（仅 `.sys`） | 彻底绕过 L1/L2 缓存，不合并、不预取、不丢弃                  | 访问外设控制寄存器                                           |

> 注：表格中的 **RMW** 指 Read-Modify-Write（读-改-写）原子操作（如 `atomicAdd` / `atomicCAS` / `atom.exch`），一条指令同时包含读和写动作。

`.relaxed` 保证**单地址**在作用域内的原子性与一致性，但当涉及**两个不同地址（如 `data` 和 `flag`）**时，`relaxed` **完全不保证先后顺序**，编译器和硬件可以把它们的执行顺序打乱。因此 `.relaxed` 专门用在**不需要附带传递其他数据**，或者**已经另有屏障兜底**的地方。

**1. 纯计数器 / 动态任务分配**

```cpp
// Persistent kernel 里各个 CTA 抢动态 tile 编号
uint32_t tile_id = atomicAdd_relaxed(&global_tile_counter, 1);
```

**2. 无返回值的单向原子归约 `red`（默认即为 `.relaxed`）**

PTX 的原子读-改-写有两条指令：`atom`（返回旧值）和 `red`（Reduction，**只做原子归约、不返回旧值**）。在 CUDA C++ 中调用 `atomicAdd(dst, val)` 且不使用返回值时，编译器通常会自动优化为发往 L2、无需等待结果回传的 `red` 指令。

从内存模型视角看：

- **`atom`** 既修改内存又向线程返回旧值（**既读又写**），因此支持 `.relaxed`、`.release`、`.acquire`、`.acq_rel` **全部 4 种**语义（比如前面抢 `tile_id` 要拿旧值，用的就是 `atom.relaxed`）；
- **`red`** 虽然在内存端执行了读-改-写，但**不向发起线程返回旧值**（可以理解为纯写指令 `st`），因此不具备读取与等待能力，不支持 `.acquire` 和 `.acq_rel`，`.sem` 只剩 **`.relaxed`（默认值）和 `.release`** 两种：
  - **用 `.relaxed`**：梯度累加、Split-K 结果归约、多卡 NVLS 组播归约（`multimem.red`）等**只管往目标地址原子累加数据、不靠它传递同步信号**的场景。
  - **用 `.release`**：先写完数据，再用 `red.release` 给完成计数器 `+1` 来通知其他 SM 或其他 GPU（充当信号发布）。

```ptx
// 1. 纯数据归约：把局部结果原子累加到全局输出，无需返回旧值，也无需跨地址保序（不写 .sem 默认即为 .relaxed）
red.relaxed.gpu.global.add.f32 [out_ptr], %f_partial;

// 2. 通算融合多卡归约：经 NVSwitch 向多卡组播原子累加数据（用 relaxed 冲吞吐，全部算完后再另发 release 信号）
multimem.red.relaxed.sys.global.add.f32 [mc_ptr], %f_val;
```

**3. `relaxed` 自旋 + 单次 `fence`（性能优化标配）**

如果在 `while` 循环里直接用 `ld.acquire.sys`，每一次空转都会付出 `acquire` 的代价（可能反复触发更重的指令或清 L1）。更好的写法是**循环里用 `relaxed` 轻快轮询，等到条件满足再补一次 `fence`**：

```cpp
// 消费者：先用 relaxed 轻量自旋，等到了再一次性 acquire
while (ld_relaxed_sys(&flag) == 0) {
}
fence_acq_rel_sys();   // 补齐跨地址顺序与 L1 失效
// 现在可以安全读 data 了
```

**`.release`** 和 **`.acquire`** 表格中解释得很清楚了，通常分别用于生产者写 flag 和消费者读 flag。例如：生产者先往 Global Memory 写一批数据，然后用 **`.release`** 语义写 flag，确保写这个 flag 时数据已经到位；同时消费者用 **`.acquire`** 语义轮询 flag，当 flag 被置位后再读数据，**`.acquire`** 确保读数据的操作排在读 flag 之后。

**`.acq_rel`**（Acquire-Release）就是把 **`.acquire`** 和 **`.release`** 的能力合二为一的**双向同步语义**。只要一个操作**既要“把自己的工作交出去（release）”，又要“把别人的工作接过来（acquire）”**，就用 `.acq_rel`。

**1. Split-K GEMM / 多块协作的“最后一块收尾”**

比如 Split-K GEMM 中，多个 CTA 各自算出一份局部矩阵和，**最后一个算完的 CTA 负责把所有块的结果加起来**：

```cpp
// 1. 每个 CTA 把自己的局部结果写到全局 buffer
write_partial_sum(blockIdx.x);

// 2. 原子计数器 +1（必须用 acq_rel！）
uint32_t finished = atomicAdd_acq_rel_gpu(&done_counter, 1);

// 3. 最后一个到达的 CTA 负责最终归约
if (finished == gridDim.x - 1) {
    // 读取所有 CTA 写好的 partial sum 做最终累加
    reduce_all_partials();
}
```

**2. 引用计数 / 缓冲区安全释放（防 WAR 写后读冒险）**

多个线程/多个 CTA 共享读取一块缓冲区，用完后各自把引用计数减 1，减到 0 的那个线程负责释放或覆写这块缓冲区：

```cpp
// 使用完共享数据后，引用计数 -1
uint32_t prev = atomicSub_acq_rel_gpu(&ref_count, 1);
if (prev == 1) {
    // 所有人都用完了，现在安全覆写/释放 buffer
    reuse_or_free_buffer();
}
```

### 2.2 作用域（Scope）

GPU 线程数以万计，如果每次同步都全局刷缓存会极大拖慢性能。因此 PTX 引入了**分层作用域（Scope）**，让你只为需要通信的最小范围付费：

| Scope          | 覆盖范围                                    | 典型硬件同步边界                  |
| -------------- | ------------------------------------------- | --------------------------------- |
| **`.cta`**     | 同一个 Thread Block（同一 SM 内）           | SM 内共享内存 / L1                |
| **`.cluster`** | 同一个 Thread Block Cluster（Hopper+）      | Cluster 内分布式共享内存（DSMEM） |
| **`.gpu`**     | 同一张 GPU 上的所有 SM                      | 全卡统一 L2 Cache                 |
| **`.sys`**     | 整个系统：所有 GPU（NVLink/PCIe）+ Host CPU | 目标设备 L2 / 系统互连一致性域    |

> **关键规则**：跨线程同步成立的前提是双方都使用 Strong 操作，且**彼此的 Scope 互相覆盖对方**。例如 GPU 0 通知 GPU 1 时，不能发端用 `.sys`、收端用 `.gpu`（因为 `.gpu` 不包含 GPU 0），**双向都必须用 `.sys`**。

### 2.3 经典同步模式：Message Passing

绝大多数 GPU 通信（含多卡同步）都属于 Message Passing（MP）模式，使用 `release / acquire` 配对：

```ptx
// Producer (Thread 1 / GPU 0)
st.weak.global.u32        [data], %r1;      // 1. 写数据（可用普通 weak 写）
st.release.sys.global.u32 [flag], 1;        // 2. 发布信号

// Consumer (Thread 2 / GPU 1)
WAIT:
ld.acquire.sys.global.u32 %r2, [flag];      // 3. 轮询信号
setp.eq.u32 %p, %r2, 0;
@%p bra WAIT;
ld.weak.global.u32        %r3, [data];      // 4. 安全读数据
```

这条 `st.weak(data)` → `st.release(flag)` → `ld.acquire(flag)` → `ld.weak(data)` 的同步链路，就是 PTX 中的 **因果序（Causality Order）**，它保证了消费者读到的必然是最新数据。

## 3. 硬件视角：L1 / L2 / HBM / NVLink 数据落地

理解硬件存储层次，就能看懂为什么这些指令有代价、以及它们到底在干什么：

![GPU 内存层级与跨卡通信一致性路径](/assets/images/posts/gpu-memory-consistency-model/gpu-memory-hierarchy.png)

**1. 先看图中三层存储的角色**

- **SM 私有 L1（非一致）**：每个 SM 独享，硬件**不维护跨 SM / 跨卡的 L1 一致性**——其他 SM 或远端 GPU 更新 L2 时，不会自动清理本 SM L1 里的旧值。
- **共享 L2 Cache（一致性点，Write-Back）**：全卡所有访存的统一汇聚点。无论是同卡写，还是远端 GPU 经 NVLink 直接写入，只要数据落进**目标 GPU 的 L2 并标脏（Dirty）**，逻辑上 Global Memory 就已经更新完成。
- **HBM（物理显存）**：底层持久化存储。L2 采用 **Write-Back（写回）** 策略，Dirty 缓存行只需在 L2 淘汰（Evict）时由硬件在后台异步写回 HBM。

**2. 顺着图中路径看：`release` 和 `acquire` 在硬件上做什么？**

1. **发送端 `release`（把数据推到一致性点）**：
   - 等待本 SM 之前发出的写操作离开本地写缓冲 / L1，确保数据已经落地到对应 Scope 的一致性点（`.gpu` → 本卡 L2；`.sys` → 经 NVLink 落入目标卡 L2）之后，才发出就绪信号。
2. **接收端 `acquire`（清旧 L1，去一致性点拉新值）**：
   - 轮询信号的 `ld.acquire` 本身绕过 L1、直接在 L2 完成，并阻止后续访存重排到信号就绪之前；
   - 随后硬件会使**本 SM L1 中可能陈旧的数据缓存失效**（在许多架构实现中表现为作废本 SM 的 L1 数据缓存）——紧接着执行普通 `ld` 读取数据时，会在 L1 Miss，从而强制回到共享 L2 拉取最新数据。

## 4. Proxy 与异步引擎

前面 1～3 节讨论的都是普通 CUDA 线程（Generic Proxy）经由 L1/L2 的访存模型；而从 Hopper（`sm_90`）和 Blackwell（`sm_100`）开始，GPU 不再只是“线程直接读写内存”，而是引入了大量**独立异步硬件引擎**（TMA、`wgmma`、`tcgen05`）。PTX 用 **Proxy（代理通道）** 对这些不同硬件通路建模。

### 4.1 主要 Proxy 类型

| Proxy               | 对应硬件操作                                                 | 说明                            |
| ------------------- | ------------------------------------------------------------ | ------------------------------- |
| **Generic Proxy**   | `ld`, `st`, `atom`, `red`, `multimem`, `mbarrier.init`       | 普通 CUDA 线程执行的标准访存    |
| **Async Proxy**     | TMA (`cp.async.bulk*`), `wgmma` 读 SMEM, `tcgen05.cp` 读 SMEM | 异步硬件搬运与张量引擎数据通路  |
| **Tensormap Proxy** | TMA 硬件读取 128B `CUtensorMap` 描述符                       | 专门读取 TensorMap 元数据的通道 |
| **Alias Proxy**     | 不同虚拟地址映射到同一物理内存（虚拟别名）                   | 需 `fence.proxy.alias` 桥接     |

**核心铁律**：在 PTX 内存模型中，**不同 Proxy 之间的访存默认不保证可见性与顺序**！即使同一线程内、或跨线程已经做了 `release/acquire`，只要数据从一种 Proxy 交棒给另一种 Proxy，规范上就需要 **Proxy Fence**（或明确具备隐式 Proxy 同步语义的完成机制）来建立 *proxy-preserved causality*。

### 4.2 TMA 的两个方向

| 方向          | 数据流向                                                    | 是否需要 `fence.proxy.async`？ | 原因与典型写法                                               |
| ------------- | ----------------------------------------------------------- | :----------------------------: | ------------------------------------------------------------ |
| **TMA Store** | 线程写 SMEM (**Generic**) → TMA 读 SMEM 写 GMEM (**Async**) |            **需要**            | 线程写完 SMEM 后，在发射 `cp.async.bulk.tensor` 之前必须执行 `fence.proxy.async.shared::cta` |
| **TMA Load**  | TMA 写 SMEM (**Async**) → 线程读 SMEM (**Generic**)         |           **不需要**           | TMA Load 通过 `mbarrier` 追踪完成字节数；线程成功 `mbarrier.try_wait` 后，PTX 规范对该搬运数据**隐式建立** Async → Generic 可见性 |

**常用 Proxy Fence**

- **双向 Proxy Fence**（PTX 8.0+）：
  - `fence.proxy.async.shared::cta;`（最常用，如 TMA Store 前同步 SMEM 写入）
  - `fence.proxy.async.shared::cluster;`（Cluster 内 DSMEM）
  - `fence.proxy.async.global;`（Global 空间 Generic ↔ Async 桥接，比无限定符的 `fence.proxy.async;` 更轻）
- **单向 Proxy Fence**（PTX 8.3+，更细粒度）：
  - `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;`
  - `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;`
- **Tensormap 描述符动态修改同步**：
  - 线程用 Generic Proxy 修改了 Global 中的 `CUtensorMap` 后，使用方在 TMA 前需执行：
  - `fence.proxy.tensormap::generic.acquire.gpu [tmap_ptr], 128;`（或配合 `tensormap.cp_fenceproxy`）。

### 4.3 Blackwell 中 `tcgen05` 与 TMEM

Blackwell 新增了独立于寄存器与 SMEM 的片上 **Tensor Memory（TMEM）**，由第 5 代 Tensor Core（`tcgen05.*`）异步操作：

- `tcgen05.cp` / `tcgen05.mma` 从 SMEM 读数据时走 **Async Proxy**，同样要求先前的 Generic SMEM 写做好 proxy 同步。
- 对 TMEM 自身的读写（如 MMA 写累加器 → Epilogue 用 `tcgen05.ld` 读出），使用专用流水线围栏配对线程同步（如 `mbarrier`）：
  - **`tcgen05.fence::before_thread_sync`**：确保之前的异步 `tcgen05` 操作与随后的线程同步排好序；
  - **`tcgen05.fence::after_thread_sync`**：线程等完 `mbarrier` 后执行，再安全发起 `tcgen05.ld` 读出 TMEM 结果。

## 5. 参考文档

1. **NVIDIA PTX ISA — Chapter 8: Memory Consistency Model**：官方唯一权威形式化定义（Scopes、Morally Strong、Causality Order、Proxies、Fences）。
2. **Daniel Lustig et al. (ASPLOS 2019)**, *A Formal Analysis of the NVIDIA PTX Memory Consistency Model*：PTX 内存模型设计者亲自撰写的论文，深入讲解 Scope 与 Morally Strong 的由来。
3. **Colfax Research / CUTLASS Docs**：Hopper TMA、Warp Specialization、`mbarrier` 与 `tma_store_fence` 的工程最佳实践。
4. **Blackwell PTX ISA 8.6+ (`tcgen05` & TMEM)**：第五代 Tensor Core 异步流水线与 TMEM barrier 规范。
