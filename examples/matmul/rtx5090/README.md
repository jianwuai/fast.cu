# 在 RTX 5090 上超越 cuBLAS：矩阵乘法 CUDA 核函数优化实践

本文将逐步介绍在英伟达最新一代硬件 —— RTX 5090 GPU 上实现高性能矩阵乘法 CUDA 核函数的过程，通过一系列硬件感知优化，最终实现超越 cuBLAS 的性能。相关代码可参考 [Github 仓库](https://github.com/jianwuai/fast.cu/tree/ac4k-rtx5090)。

| **Index** | **Kernel** | **TFLOPs** | **Performance relative to cuBLAS** |
| --- | --- | --- | --- |
| 0 | cuBLAS（基准） | 228.3 | 100% |
| 1 | 基础 MMA 指令实现 | 20.8 | 9.1% |
| 2 | 引入 ldmatrix 指令 | 7.0 | 3.1% |
| 3 | 集成 TMA 加速器 | 12.2 | 5.3% |
| 4 | 增大 Tile 尺寸 | 175.0 | 76.7% |
| 5 | 共享内存 Bank 重排（Swizzle） | 206.4 | 90.4% |
| 6 | 循环不变量外提（LICM） | 208.2 | 91.5% |
| 7 | 双缓冲（Double Buffer） | 218.1 | 95.5% |
| 8 | 生产者 - 消费者流水线 | 226.1 | 99% |
| 9 | 交换矩阵 A 和 B | 227.7 | 99.7% |
| 10 | 高效屏障同步（PTX Barrier） | 231.1 | 101.2% |
| 11 | 希尔伯特曲线调度 | 235.6 | 103.2% |

# **复现环境**

- Hardware：GTX 5090
- Software：CUDA 12.8

# **矩阵乘法问题定义**

- 矩阵规模：M = N = K = 8192
- 数据类型：A、B、C 矩阵为 bfloat16，累加器为 float32
- 存储格式：A 为行优先（row major），B 和 C 为列优先（col major）

# **RTX 5090 硬件特性**

## **基础参数**

- 11 GPCs
- 85 TPCs
- 170 Streaming Multiprocessors(SM)
- 128 CUDA Cores per SM
- 4 Tensor(5th Gen) Cores per SM
- 2407 GPU Boost Clock(MHz)
- 32 GB GDDR7 (1.792 TB/s)
- 128 KB combined Shared Memory + L1 cache per SM
- 65536 registers per SM
- 128 MB L2 Cache shared between all SMs

## **注意事项**

- RTX5090 ****不支持 tcgen05 指令
- RTX5090 ****不支持 wgmma 指令
- RTX5090 ****不支持 tensor memory
- RTX5090 ****不支持 multicast

# Kernel0: **基准性能（cuBLAS）**

本文以 cuBLAS 的矩阵乘法性能作为基准，其在 RTX 5090 上的实测性能为 **228.3 TFLOPs**。

# Kernel1: **基于 MMA 指令的基础实现**

RTX 5090 的核心代号为 GB202，其第五代 Tensor 核心支持两种 warp 级矩阵乘加指令：WMMA 和 MMA。两者定位不同：

- **WMMA**：CUDA 提供的高级 C++ API，面向矩阵块抽象，封装了底层细节，易用性高但灵活性有限；
- **MMA**：底层硬件指令集（需通过 PTX 内联汇编调用），直接操作寄存器，开发者可完全控制数据布局和计算流程，灵活性极强但复杂度高。

两者的核心区别如下表所示：

| **特性** | **WMMA API** | **MMA 指令** |
| --- | --- | --- |
| **编程抽象层级** | **高**。面向矩阵块，声明式编程。 | **低**。面向寄存器和指令，命令式编程。 |
| **易用性** | **高**。使用简单的 `load_matrix_sync`, `mma_sync` 等函数。 | **低**。需要手动管理寄存器布局、数据移动和同步。 |
| **控制力** | **低**。NVIDIA 编译器决定一切底层细节（寄存器分配、数据路径）。 | **极高**。开发者完全控制数据在寄存器中的布局和计算流程。 |
| **灵活性** | **受限**。只能使用预定义的矩阵尺寸和精度。 | **极高**。可以实现非标准尺寸、混合精度、自定义数据流。 |
| **性能可移植性** | **高**。同一份代码在不同架构上编译，会自动使用最优的底层指令。 | **低**。需要为不同架构（如 Ampere, Hopper）编写不同的 PTX 汇编代码。 |
| **代码复杂度** | **低**。代码简洁，类似于使用 BLAS 函数。 | **高**。代码冗长，充满内联汇编，难以编写和维护。 |

为了极致性能以及让开发者完全控制底层细节，本文选择 MMA 指令，采用`MMA_M16`×`MMA_N8`×`MMA_K16`的指令形状。核函数的核心结构如下：

```cpp
int tile_row = blockIdx.y;
int tile_col = blockIdx.x;

AFrag_16x16<__nv_bfloat16> a_tile;
BFrag_16x8<__nv_bfloat16> b_tile;
CFrag_16x8<float> c_tile;

// Reset c_tile with 0.0f

for (int k_tile = 0; k_tile < K / 16; ++k_tile) {
  // Load A's chunk from global memory to fragment
  // Load B's chunk from global memory to fragment

  // All 32 threads synchronize here and perform this together
  // asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
}

// Write C back from fragment to global memory
```

## Performance

使用 MMA 指令后性能为 **20.8 TFLOPs**，仅为 cuBLAS 的 9.1%。这是由于使用了最小的 Tile 尺寸（与 MMA 指令形状一致），主要用于验证指令调用正确性，并非性能优化版本。

# Kernel2: **引入 ldmatrix 指令**

`ldmatrix` 是一个 **warp-level** 的 PTX 指令，专门用于从**共享内存**中加载矩阵数据到**寄存器**，为后续的 MMA 操作做准备：

- 一个 **warp 中的 32 个线程必须共同执行**这条指令；
- 每个线程获得最终矩阵数据的不同部分；
- 支持 transpose。

## Performance

引入 ldmatrix 后性能降至 **7.0 TFLOPs**（3.1%）。这是因为此时的实现仍处于功能验证阶段，共享内存访问模式未优化，且 Tile 尺寸过小导致计算强度不足。

# Kernel3: **集成 TMA 加速器**

在 NVIDIA GPU 架构中，**TMA（Tensor Memory Accelerator，张量内存加速器）** 是 Hopper 架构（如 H100）及后续架构（如 Blackwell）引入的专用硬件单元，专为优化**张量数据的内存访问效率**设计。它通过硬件级自动化处理复杂的内存布局转换和数据搬运，大幅降低线程在数据传输上的开销，与 Tensor Core 协同提升 AI 和高性能计算的整体效率。

## **TMA 的核心定位与设计目标**

在深度学习和张量计算中，数据往往以多维形式（如 4D 张量`[N, C, H, W]`）存在，且内存中的存储布局（如 NHWC、NCHW）与计算单元（如 Tensor Core）所需的格式可能不一致。传统的数据搬运依赖线程手动加载 / 存储（如通过`ld.global`、`ld.shared`或`ldmatrix`），需处理以下问题：

- 多维数据的跨维度寻址（如步长计算、边界处理）；
- 布局转换（如从连续存储转为 Tensor Core 所需的 tile 格式）；
- 线程资源被数据搬运占用，无法专注于计算。

TMA 的核心目标是通过硬件加速解决这些问题：**将数据搬运从线程手中 “解放” 出来，由专用硬件按预配置的规则自动完成，实现计算与数据传输的高效重叠**。

## **工作原理：基于描述符的自动化传输**

TMA 的工作依赖**TMA 描述符（TMA Descriptor）**，这是一个由软件配置的结构体，定义了数据传输的完整参数。其工作流程如下：

- **配置描述符**：开发者通过软件（如 CUDA C++ API 或 PTX 指令）设置描述符，包含以下关键信息：
    - 源地址与目标地址；
    - 张量维度（如 4D：`[batch, depth, height, width]`）；
    - 数据类型（如 FP16、BF16、FP8、INT8 等）；
    - 源布局与目标布局（如是否转置、填充、对齐方式）；
- **启动 TMA 传输**：通过`tma.load`或`tma.store`指令触发传输，硬件（TMA 单元）读取描述符，自动执行数据搬运：
    - 按描述符规则解析内存地址，处理跨维度步长；
    - 自动完成布局转换（如将全局内存中的连续数据转为共享内存中的 tile 格式）；
    - 支持异步传输，传输过程中线程可执行计算，实现 “计算 - 传输重叠”。
- **传输完成**：TMA 通过同步机制（如事件或屏障）通知线程传输完成，确保数据就绪后再进行后续计算。

## **与`ldmatrix`的关系**

`ldmatrix`是专为 Tensor Core 寄存器加载矩阵 tile 的指令，而 TMA 是更通用的张量内存加速器，二者可协同工作：

- TMA 负责将全局内存中的大规模张量高效搬运到共享内存（自动处理布局转换）；
- `ldmatrix`再从共享内存将小 tile 加载到 Tensor Core 寄存器，供`mma`指令计算。这种组合进一步减少了数据链路中的开销，最大化 Tensor Core 的算力利用率。

## Performance

集成 TMA 后性能提升至 **12.2 TFLOPs**（5.3%），初步体现了硬件加速内存访问的优势，但仍受限于 Tile 尺寸过小的问题。

# Kernel4: **增大 Tile 尺寸**

**Tile Size（数据块大小）是影响 GPU Kernel 性能最关键的参数之一**，尤其是在内存受限和计算密集型的负载中。它的选择直接决定了你的内核是“内存墙”的牺牲品，还是能充分发挥 GPU 强大算力的性能王者。

## **Tile Size 如何影响 GPU Kernel 性能？**

Tile Size 的影响是一个复杂的权衡过程，主要体现在以下几个方面：

- **内存访问效率：突破“内存墙”的关键**
    - **减少全局内存访问**：这是 Tiling 最主要的目的。全局内存访问延迟高、耗能大。通过将数据块一次性加载到共享内存，后续的多次访问都在共享内存中进行，**极大地降低了全局内存的访问次数和带宽压力**。
    - **促进内存合并访问**：选择合适的 Tile Size（特别是使其宽度与 warp 的访问模式对齐），可以确保当 warp 从全局内存加载数据块时，线程的访问是连续的，从而形成**高效的合并内存访问**。不合适的 Tile Size（如质数宽度）会导致最坏的内存访问模式——**分散访问**。
- **计算与内存访问比**
    - **大 Tile Size**：对于像矩阵乘法这样的算法，计算量（O(n³)）的增长速度超过内存访问量（O(n²)）。因此，**增大 Tile Size 能显著提高计算强度**，让内核从“内存受限”转向“计算受限”，从而更充分地利用计算单元（如 CUDA Core 和 Tensor Core）。
- **资源占用与并行度**
    - **共享内存占用**：每个 Tile 都会占用共享内存。**更大的 Tile Size 意味着每个线程块需要更多的共享内存**。
    - **寄存器占用**：处理更大的数据块通常需要更多的寄存器来存储中间结果。
    - **对并行度的影响**：GPU 的流式多处理器（SM）上的共享内存和寄存器是**有限资源**。如果单个线程块占用资源过多，SM 上**能同时驻留的活跃线程块数量就会减少**。这可能会降低 SM 的**占用率**，从而影响 GPU 通过切换 warp 来隐藏延迟的能力。
- **其他影响因素**
    - **指令级并行**：足够的 Tile Size 可以确保有足够的独立算术指令在流水线中执行，以隐藏算术运算本身的延迟。

## Performance

- Block level tile
    - `TILE_BLOCK_M = 128`
    - `TILE_BLOCK_N = 128`
    - `TILE_BLOCK_K = 64`
- Warp level tile
    - `TILE_WARP_M = 64`
    - `TILE_WARP_N = 64`
    - `TILE_WARP_K = 32`
- Atomic level tile(MMA inst)
    - `TILE_ATOMIC_M = 16`
    - `TILE_ATOMIC_N = 8`
    - `TILE_ATOMIC_K = 16`

增大 Tile 尺寸后性能显著提升至 **175.0 TFLOPs**（76.7%），验证了大 Tile 对提高计算强度的有效性。

# Kernel5: **共享内存 Bank 重排（Swizzle）**

在 GPU 架构中，**共享内存（Shared Memory）的 bank conflict（存储体冲突）** 是影响内存访问效率的关键问题，而 TMA（Tensor Memory Accelerator）的 **bank swizzle mode（存储体重排模式）** 是专门解决该问题的硬件优化机制。二者紧密关联，核心目标是提升共享内存的并行访问效率。

## **GPU 中的 Bank Conflict**

共享内存是线程块内线程共享的高速内存，其物理结构被划分为多个独立的**bank（存储体）**，每个 bank 可独立响应内存访问请求。这种设计允许线程束（warp）内的 32 个线程同时访问不同 bank，实现并行读写，最大化带宽利用率。但如果多个线程同时访问**同一个 bank**，就会产生 bank conflict，导致访问被串行化，显著降低效率。

### **共享内存的 Bank 结构**

- **Bank 划分**：现代 GPU（如 Ampere、Hopper、Blackwell）的共享内存通常包含 32 个 bank（与 warp 线程数一致），每个 bank 按 4 字节（32 位）对齐存储数据。例如，地址`0-3`属于 bank0，`4-7`属于 bank1，…，`124-127`属于 bank31。
- **并行访问条件**：当 warp 内的 32 个线程分别访问 32 个不同的 bank 时（每个 bank 一个线程），访问可完全并行（无冲突），带宽利用率 100%。

### **Bank Conflict 的类型与影响**

- **无冲突（No Conflict）**：32 个线程访问 32 个不同的 bank（如线程`i`访问 bank`i`），并行执行，延迟最低。
- **2 路冲突（2-way Conflict）**：2 个线程访问同一个 bank，访问需分 2 步串行执行（延迟翻倍）。
- **全冲突（Broadcast）**：32 个线程访问同一个 bank，延迟为 32 倍（最差情况）。

## **TMA 的 Bank Swizzle Mode**

TMA（张量内存加速器）的核心功能是高效搬运张量数据到共享内存，但直接加载的原始数据可能因布局问题导致严重的 bank conflict（尤其是多维张量的访问模式）。**Bank swizzle mode** 是 TMA 通过硬件自动重排数据在共享内存中的存储顺序，使后续线程访问时避开 bank 冲突的优化机制。

### **设计背景：张量访问的天然冲突风险**

张量数据（如 4D `[N, C, H, W]`）的访问模式通常是多维跨步的。例如，加载特征图的一个 tile 到共享内存时，线程可能按`H`或`W`维度访问，若直接按原始顺序存储，容易出现步长导致的 bank 冲突。

### **工作原理：地址重排（Swizzling）**

Swizzle 的本质是对共享内存的地址进行 “哈希重映射”，打破原始地址与 bank 的线性对应关系。例如，原始地址`addr`对应的 bank 为`addr / 4 % 32`（4 字节 / 元素，32 个 bank），而 swizzle 模式会通过特定算法（如 XOR、位反转）修改这一映射。

## Performance

启用`CU_TENSOR_MAP_SWIZZLE_128B`重排模式后，性能提升至 **206.4 TFLOPs**（90.4%），显著降低了共享内存访问延迟。

# Kernel6: **循环不变量外提（LICM）**

在高性能计算中，**循环不变量外提（Loop Invariant Code Motion，简称 LICM）** 是一种经典的代码优化技术，其核心目标是**将循环体内不随迭代变化的计算（循环不变量）移到循环外部，消除冗余计算，从而减少循环执行的总开销**。这种优化在迭代次数多、计算密集的 HPC 场景（如数值模拟、矩阵运算、有限元分析等）中尤为重要，可显著提升程序性能。

## **什么是 “循环不变量”？**

**循环不变量**指的是在循环的多次迭代中，其值始终保持不变的表达式、变量或计算逻辑。具体来说，若一个计算的结果仅依赖于循环外部的变量（或循环内部未被修改的变量），则该计算在循环的所有迭代中结果相同，即为 “循环不变量”。

```cpp
// 未优化前
for (int i = 0; i < N; i++) {
    sum += a[i] * (b + c);  // 其中b和c是循环外定义的变量，且在循环内未被修改
}
```

上述代码中，`b + c`的结果在每次循环迭代中都相同（因为`b`和`c`的值不变），因此`b + c`是**循环不变量**。

## **循环不变量外提的核心逻辑**

循环不变量在循环体内的每次迭代中都会被重复计算，但结果完全相同 —— 这是典型的 “冗余计算”。循环不变量外提的优化逻辑是：

- **将循环不变量的计算从循环体内 “提取” 到循环体外，仅在循环开始前计算一次，循环体内直接使用该结果**，从而避免 N-1 次冗余计算（N 为循环迭代次数）。

## **循环不变量外提条件**

循环不变量外提的前提是**不改变程序的逻辑结果**，因此需满足：

- 不变量的计算结果在循环的所有迭代中保持一致（即表达式中涉及的变量在循环内未被修改）；
- 不变量的计算无 “副作用”（如不修改其他变量、不涉及 I/O 操作、不依赖随机数等）。

在 Kernel 5 中，左值（lhs）从共享内存到寄存器的加载操作（通过`ldmatrix`汇编指令实现）不依赖内层循环变量`loop_n`，属于循环不变量。但由于编译器无法解析内联汇编的逻辑，需手动外提：

```cpp
// 优化前：内层循环重复加载lhs
for (int loop_k ...) {
  for (int loop_m ...) {
    for (int loop_n ...) {
      // 重复加载lhs（循环不变量）
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 ...");
      // 加载rhs并执行MMA
    }
  }
}

// 优化后：lhs加载外提至内层循环外
for (int loop_k ...) {
  for (int loop_m ...) {
    // 仅加载一次lhs
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 ...");
    for (int loop_n ...) {
      // 直接使用已加载的lhs，加载rhs并执行MMA
    }
  }
}
```

## Performance

手动外提循环不变量后，性能提升至 **208.2 TFLOPs**（91.5%）。

# Kernel7: **双缓冲（Double Buffer）**

在高性能计算中，**double buffer（双缓冲）优化**是一种通过引入两个数据缓冲区，实现**数据传输与计算过程重叠**的技术，核心目标是隐藏数据传输的延迟（如内存访问、I/O 操作、跨设备通信等），提高硬件的利用率。这种优化在数据密集型场景（如大规模数值模拟、深度学习算子、信号处理等）中尤为关键，可显著减少 “计算单元等待数据” 的空闲时间。

## **核心问题：数据传输与计算的串行瓶颈**

在高性能计算中，数据处理的基本流程通常是 “**数据传输→计算→数据传输→计算**” 的串行循环：

1. 从低速存储（如全局内存、磁盘、远程节点）将数据传输到高速存储（如 CPU 缓存、GPU 共享内存、本地内存）；
2. 计算单元（CPU 核心、GPU SM、AI 加速器）使用高速存储中的数据进行计算；
3. 重复步骤 1 和 2，直到处理完所有数据。

这种串行模式的问题在于：**计算单元在数据传输时处于空闲状态，而数据传输在计算时也处于空闲状态**，两者无法并行，导致硬件利用率低下。例如，若一次数据传输需要 100 个时钟周期，计算需要 80 个时钟周期，串行执行时总耗时为 180 个周期（效率≈44%），大量时间被浪费在等待中。

## **double buffer 的优化原理**

double buffer 通过引入**两个独立的缓冲区（Buffer A 和 Buffer B）**，将 “数据传输” 和 “计算” 两个步骤从串行改为并行：

- **当计算单元使用 Buffer A 中的数据进行计算时**，同时将下一轮计算所需的数据传输到 Buffer B；
- **当 Buffer A 的计算完成后**，计算单元立即切换到 Buffer B 进行计算，同时将再下一轮的数据传输到 Buffer A；
- 如此循环交替，实现 “传输” 与 “计算” 的重叠。

GPU 的高并发线程调度（通过 SM 的 warp 调度器切换线程块 / 线程束）是隐藏数据传输开销的核心机制，但这并不意味着**double buffer 优化失去了价值**。两者本质上是**不同层次的延迟隐藏技术**，适用场景互补，在很多高性能 GPU 程序中需要结合使用才能达到最优性能。

## **GPU 线程调度隐藏延迟的原理与局限性**

GPU 通过 “**多线程并行 + 快速上下文切换**” 隐藏数据传输延迟（如全局内存访问），其核心逻辑是：当一个线程束（warp）因等待内存数据而停滞时，SM 的调度器会立即切换到另一个就绪的线程束执行，使计算单元（如 CUDA 核心、Tensor Core）始终保持忙碌。这种机制的有效性依赖于**足够多的活跃线程束（thread occupancy 足够高）**—— 线程束数量越多，调度器可切换的 “备选” 就越多，越容易覆盖内存延迟。

但这种机制存在一定的限性：

1. **依赖 “线程束数量充足”**：若因硬件资源限制（如寄存器、共享内存不足）导致每个 SM 上的活跃线程束数量较少（如 < 8 个），调度器可能在所有线程束都停滞时无备选可切换，计算单元被迫空闲，无法隐藏延迟；
2. **无法覆盖 “线程块级数据传输” 的延迟**：对于线程块内的批量数据传输（如从全局内存加载大 tile 到共享内存），整个线程块需等待传输完成后才能开始计算（需`__syncthreads()`同步）。此时，即使其他线程块在运行，当前线程块的计算仍会被传输延迟阻塞，导致该线程块的计算资源闲置。

在实际高性能 GPU 编程中（如 cuBLAS、深度学习算子），两者通常结合使用：线程调度确保 SM 整体利用率，double buffer 则进一步消除单个线程块内的闲置时间，最终将性能推向硬件理论极限。因此，即使 GPU 有强大的并发调度能力，double buffer 仍是不可或缺的优化手段。

## Performance

启用双缓冲后，性能提升至 **218.1 TFLOPs**（95.5%）。

# Kernel8: **生产者 - 消费者流水线**

在并行计算中，**生产者 - 消费者流水线（Producer-Consumer Pipeline）** 是一种通过任务分解与阶段并行提升效率的模式。

## **生产者 - 消费者流水线**

### **核心概念**

生产者 - 消费者流水线将一个完整任务分解为**多个串行依赖的阶段**（如 “数据生成→数据传输→计算→结果存储”），每个阶段由专门的 “角色” 处理：

- **生产者（Producer）**：负责生成或准备数据（如从全局内存加载数据到中间缓冲区）；
- **消费者（Consumer）**：负责处理生产者生成的数据（如使用缓冲区中的数据进行计算）；
- **缓冲区（Buffer）**：连接生产者和消费者的中间存储，用于暂存数据，实现 “生产者生成数据” 与 “消费者处理数据” 的并行。

通过这种设计，多个阶段可**重叠执行**（而非串行），从而减少总耗时。

### **工作原理（以三阶段为例）**

假设任务分解为 “加载（生产者）→计算（消费者）→存储（最终消费者）”，传统串行执行流程为：

`加载数据1 → 计算数据1 → 存储数据1 → 加载数据2 → 计算数据2 → 存储数据2 → ...`

总耗时 = （加载时间 + 计算时间 + 存储时间）× N（数据量）。

流水线模式通过缓冲区实现重叠：

- 当计算单元处理 “数据 1” 时，生产者可加载 “数据 2” 到缓冲区；
- 当计算完成 “数据 1” 并开始存储时，可同时计算 “数据 2”；
- 各阶段并行推进，总耗时 ≈ 加载时间 + 计算时间 + 存储时间 +（N-1）× max (加载，计算，存储)。

**关键**：缓冲区数量需 ≥ 阶段数，避免生产者 / 消费者因等待缓冲区而停滞（如双缓冲区可支持两阶段并行，三缓冲区支持三阶段并行）。

## cuda::pipeline

`cuda::pipeline`是 CUDA 针对 GPU 架构设计的流水线编程接口，核心目标是**重叠 “全局内存↔共享内存的数据传输” 与 “SM 上的计算”**，解决传统 GPU 编程中 “传输与计算串行” 的性能瓶颈。它基于 GPU 的异步内存操作和硬件同步机制，提供了高层抽象简化流水线实现：

- **多阶段支持**：支持任意数量的流水线阶段（stage），每个阶段可绑定独立的内存操作或计算任务；
- **异步内存操作**：通过异步加载 / 存储指令（`async`），生产者可在不阻塞计算的情况下将数据传输到共享内存，消费者随后同步使用；
- **线程块内协作**：一个线程块内的线程可分工为生产者（负责数据传输）和消费者（负责计算），通过共享缓冲区协作。

由于 TMA 异步拷贝不支持`cuda::pipeline`接口，本文通过 full/empty 两组屏障模拟流水线同步。

## Performance

引入流水线后，性能提升至 **226.1 TFLOPs**（99%），接近 cuBLAS 水平。

# Kernel9: **交换矩阵 A 和 B**

由于 C 矩阵为列优先存储，而 MMA 累加器在寄存器中为行优先布局，直接存储会导致非连续访问。交换 A 和 B 的角色后，C 矩阵的存储格式转为行优先，与累加器布局匹配，提升写回效率。

![*MMA .m16n8k16 fragment layout for accumulator matrix matrix C/D*](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/mma-16816-C-f16.png)

*MMA .m16n8k16 fragment layout for accumulator matrix matrix C/D*

## Perfromance

交换 A 和 B 后，性能提升至 **227.7 TFLOPs**（99.7%）。

# Kernel10: **高效屏障同步（PTX Barrier）**

GPU 线程块内的同步依赖屏障机制，传统`cuda::barrier`存在封装开销。PTX Barrier 通过手动维护`phase`变量（同步阶段标记），减少高层封装开销，适配硬件同步原语：

- 无需重复初始化，适合频繁同步场景；
- 直接映射硬件阶段标记，延迟更低。

## Performance

使用 PTX Barrier 后，性能突破至 **231.1 TFLOPs**（101.2%），首次超越 cuBLAS。

# Kernel11: **希尔伯特曲线调度**

传统行 / 列优先的线程块调度会导致内存访问的 “跳跃性”，破坏数据局部性（相邻线程块访问的内存区域分散），降低 L2 缓存命中率。

希尔伯特曲线是一种填充空间的连续曲线，可将二维坐标映射为一维序号，使相邻序号对应物理上邻近的区域。采用希尔伯特曲线调度线程块：

- 使内存访问从 “跳跃式” 变为 “局部扫描式”；
- 提高缓存行利用率，减少 DRAM 页切换。

![**希尔伯特曲线**](https://upload.wikimedia.org/wikipedia/commons/thumb/0/06/Hilbert_curve_3.svg/1920px-Hilbert_curve_3.svg.png)

**希尔伯特曲线**

## Performance

采用希尔伯特曲线后，性能达到 **235.6 TFLOPs**（103.2%）。

# **参考资料**

- [https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)
- [https://www.modular.com/blog/matrix-multiplication-on-nvidias-blackwell-part-1-introduction](https://www.modular.com/blog/matrix-multiplication-on-nvidias-blackwell-part-1-introduction)
- [https://newsletter.semianalysis.com/p/nvidia-tensor-core-evolution-from-volta-to-blackwell](https://newsletter.semianalysis.com/p/nvidia-tensor-core-evolution-from-volta-to-blackwell)
- [https://www.aleksagordic.com/blog/matmul](https://www.aleksagordic.com/blog/matmul)
- [https://feldmann.nyc/blog/smem-microbenchmarks](https://feldmann.nyc/blog/smem-microbenchmarks)
- [Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks](https://arxiv.org/html/2507.10789v1)
- [https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf](https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)
