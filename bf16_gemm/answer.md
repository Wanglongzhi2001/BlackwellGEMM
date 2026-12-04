规律完全成立，而且性能一路上涨：

| TMA box 内维 | 字节 | tensormap swizzle | desc 的 SBO | desc swizzle 位(61-63) | Max error | TFLOPS |
|---|---|---|---|---|---|---|
| 8 | 16B | `SWIZZLE_NONE` | 128 | 0 | 0.00000 | 308 |
| 16 | 32B | `SWIZZLE_32B` | 256 | 6 | 0.00000 | 514 |
| 32 | 64B | `SWIZZLE_64B` | 512 | 4 | 0.00000 | 690 |
| 64 | 128B | `SWIZZLE_128B` | 1024 | 2 | 0.00000 | **787** |
| 16 | 32B | `SWIZZLE_NONE` ❌ | 128 | 0 | **59.87500** | 513 |

## 为什么是 8

`8` 不是随便定的，它等于 **no-swizzle K-major 的 swizzle atom 宽度（16 字节）**。

PTX §9.7.18.3.3（tcgen05）和 §9.7.17.5.1.2.1.3（wgmma）给了同一张 canonical layout 表，K-major 无 swizzle 是：

```
((8,m),(T,2k)):((1T,SBO),(1,LBO))        T = 128 / sizeof(element) = 8  (bf16)
```

把它翻译成人话：

- **M 维**：`(8, m)`，步长 `(1T, SBO)` → 每 8 行一个 atom，行与行之间隔 `1T` = 8 个元素 = **16 字节**
- **K 维**：`(T, 2k)`，步长 `(1, LBO)` → 每 `T`=8 个元素连续（步长 1），然后每 8 个元素跳 `LBO`

也就是 **atom = 8 行 × 8 个 bf16 = 8 行 × 16 字节，行主序**。Table 47 里写得更直白：「None / K-major → swizzle atom layout (128b element) = **8x1**」，再按 `128/sizeof_bits(Element)` 沿 leading dimension 放大 —— 对 bf16 就是 `8 × (1×8)`。

**所以 MMA 要求 K 方向必须按 16 字节一块（8 个 bf16）来组织，每块是 8 行 × 16 字节的行主序。** 而 TMA 的 box 恰好就是产生这种块的工具：`boxDim[0] = 8` 让一个 box 正好是一个 16 字节宽的 K 列条，`boxDim[1] = BLOCK_M` 让它铺满所有行。

## 三个 16 字节是同一个数

这才是关键 —— 下面三处必须**完全一致**：

```
① TMA box 内维字节数      boxDim[0] * 2        = 16
② MMA desc 的 LBO         = height * 16        = BLOCK_M * 16   ← 相邻 16B K-chunk 的间距
③ desc 里的行内步长        1T (硬件写死)         = 16
```

`make_desc` 里那两个参数其实是**直接从 TMA box 的几何推出来的**：

```cpp
const int LBO = height * 16;   // = 一个 box 的字节数 = BLOCK_M * boxBytes
const int SBO = 8 * 16;        // = 8 行 * boxBytes
```

用这个统一写法看四种情况：

| boxBytes | LBO | SBO | swizzle |
|---|---|---|---|
| 16 | `BLOCK_M*16` | `8*16` | NONE |
| 32 | 不用（swizzled 模式「assumed to be 1」） | `8*32` | 32B |
| 64 | 不用 | `8*64` | 64B |
| 128 | 不用 | `8*128` | 128B |

## 那 16 行不行？行，但不能只改这一个数

你实测的那一行 `Max error is 59.87500` 说明了：**光把 `TMA_BOX_INNER_DIM` 改成 16、swizzle 还是 NONE，是错的**。原因是几何上对不上：

- TMA 按 32 字节/行写进 smem（行内步长 32 字节）
- MMA 按 canonical layout 读，行内步长**硬编码是 16 字节**
- 于是 MMA 读到的第 r 行落在 TMA 写的第 r/2 行中间 → 全错

而这个 16 字节行内步长在 descriptor 里**没有字段可以改**（K-major 无 swizzle 的 canonical layout 就把它定死成 `1T`）。唯一的出路是换 swizzle 模式：32B swizzle 的 canonical layout 是

```
((8,m),(T,2k)):((2T,SBO),(1,T))     ← 行内步长变成 2T = 32 字节
```

atom 变成 8 行 × 32 字节，正好对上 32 字节宽的 box。这就是我第二组测试改的三处：

```cpp
#define TMA_BOX_INNER_DIM 16
make_tma_desc(..., CU_TENSOR_MAP_SWIZZLE_32B);          // ① tensormap 换 swizzle
const int SBO = 8 * 32;                                  // ② SBO = 8 行 × 32B
return ... | (6ULL << 61ULL);                            // ③ desc 的 swizzle 字段 = 6
```

外加 smem 里 box 的落位从 `k * BLOCK_M * 16` 变成 `k * BLOCK_M * 32`。改完 `Max error is 0.00000`。

注意 desc 里 swizzle 字段的编码是不单调的（文档 Table 49）：`0=NONE, 6=32B, 4=64B, 2=128B`，不是 0/1/2/3。

## 建议

**建议你改成 16 或更大，而且这是白捡的性能。** 从 308 → 787 TFLOPS，2.5 倍，且 `Max error` 全程 0.00000。收益来自两处：TMA 指令数从每轮 32 条降到 4 条（`BLOCK_K/64`），以及 swizzle 消掉了 smem 的 bank conflict。

顺带一提，readme 里 v1 是 818 TFLOPS，和你这个 boxDim=64 + 128B swizzle 的 787 已经很近了 —— 说明 **swizzle 这一项大概就是 v0 → v1 的主要优化**。你可以先把这个改动落下来再去啃 v1，会顺很多。

（实测代码在 `/tmp/box16`、`/tmp/box32`、`/tmp/box64`，四个版本都在，可以直接 diff 对比。文档原文在 `/tmp/ptx.txt`，关键几节是 §9.7.18.3.3 Canonical Layouts、§9.7.18.4.1 Shared memory descriptor、§5.5.3 Tiled Mode。）

---
---

# tcgen05.mma.cta_group 与 smem_desc 详解

文档读完了（PTX ISA §9.7.18.10.10.1 `tcgen05.mma`、§9.7.18.4.1 Shared memory descriptor、§9.7.18.10.6 Shared Memory Layout、§9.7.18.5 Issue Granularity）。下面结合你的代码讲。

## 1. 代码里长什么样

`common.h:99-110`：

```cpp
template <int CTA_GROUP = 1>
__device__ inline
void tcgen05_mma_f16(int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc, int enable_input_d) {
  asm volatile(
    "{\n\t"
    ".reg .pred p;\n\t"                          // 声明一个谓词寄存器
    "setp.ne.b32 p, %4, 0;\n\t"                 // enable_input_d != 0 → p = true
    "tcgen05.mma.cta_group::%5.kind::f16 [%0], %1, %2, %3, p;\n\t"
    "}"
    :: "r"(taddr), "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(enable_input_d), "n"(CTA_GROUP)
  );
}
```

对应文档语法（第 1 类，浮点无 block scaling）：

```
tcgen05.mma.cta_group.kind  [d-tmem],  a-desc,  b-desc, idesc,
                            { disable-output-lane }, enable-input-d {, scale-input-d};

.kind      = { .kind::f16, .kind::tf32, .kind::f8f6f4 }
.cta_group = { .cta_group::1, .cta_group::2 }
```

你用的是 `[a-desc]` 那条形式（A 从 shared memory 取），没有用 `[a-tmem]` 那条。

## 2. `.cta_group` 是什么意思

> The qualifier `.cta_group::1` specifies that the matrix multiply and accumulate operation is performed on the Tensor Memory of the executing thread's CTA only. The qualifier `.cta_group::2` specifies that ... the executing thread's CTA and its peer CTA.

- **`.cta_group::1`** —— MMA 只写本 CTA 的 Tensor Memory，M 最大 128（Layout D）。
- **`.cta_group::2`** —— MMA 同时写本 CTA 和 peer CTA 的 TMEM，用于 M=256 的大 tile（Layout A/B/C），能省一半的 B 矩阵搬运。

两条硬性约束：

1. > All tcgen05 instructions within a kernel must specify the same value for the `.cta_group` qualifier.

   `alloc` / `dealloc` / `mma` / `commit` **必须用同一个值**。你的 `00_gemm.cu` 全部是 `::1`，一致 ✓（注意 `tcgen05_alloc`/`dealloc` 是内联 asm 写死 `::1`，`tcgen05_mma_f16` 走模板参数默认 1，`commit` 也是内联 `::1`）。

2. > The instruction tcgen05.mma has **single thread semantics**, unlike the collective instructions mma.sync or wgmma.mma_async. So, a single thread issuing the tcgen05.mma will result in the initiation of the whole matrix multiply and accumulate operation.

   这就是为什么 `00_gemm.cu:79` 是 `if (warp_id == 0 && elect_sync())` —— **只要一个线程发射**，不像 Hopper 的 wgmma 需要整个 warpgroup 一起发。（对比：`tcgen05.ld`/`st` 反而是 warp 粒度，见 Issue Granularity 表。）

支持的形状（Table 48，`kind::f16` / 无 `.ws` / `cta_group::1` / Dense / f32 累加）：

```
64xNxK, 128xNxK        N = {8, 16, 24, …, 256} 步长 8        K = 16
```

你的 `BLOCK_M=128`、`BLOCK_N=256`、`MMA_K=16` 正好卡在这张表的范围内。

## 3. 各个操作数

| 操作数 | 代码 | 类型 | 含义 |
|---|---|---|---|
| `[d-tmem]` | `%0` → `taddr` | 32 位寄存器 | TMEM 里 D 累加器的地址 |
| `a-desc` | `%1` → `a_desc` | 64 位寄存器 | A 矩阵的 **shared memory descriptor** |
| `b-desc` | `%2` → `b_desc` | 64 位寄存器 | B 矩阵的 **shared memory descriptor** |
| `idesc` | `%3` → `i_desc` | 32 位寄存器 | **instruction descriptor** |
| `{disable-output-lane}` | 省略 | 4 或 8 个 32 位寄存器 | 掩码，置 1 的 lane 不写 D。省略 = 全部更新 |
| `enable-input-d` | `%4` → `p` 谓词 | pred | **false → `D = A*B`（覆盖）；true → `D = A*B + D`（累加）** |
| `{scale-input-d}` | 省略 | 立即数 | `D = A*B + D * 2^-scale`，范围 [0,15]，仅 tf32/f16 |

### `[d-tmem]` 的编码

TMEM 地址是 32 位，分成两段（§9.7.18.1.1）：

```
31                    16 15                     0
+-----------------------+-----------------------+
|      Lane index       |     Column index      |
+-----------------------+-----------------------+
```

所以 `00_gemm.cu:108` 的 epilogue 地址：

```cpp
const int addr = taddr + ((warp_id * 32) << 16) + (n * 8);
//                        └─ lane 偏移 ─┘        └ column 偏移 ┘
```

每个 warp 负责 32 个 lane（`warp_id * 32` 左移 16 位就是 lane 字段），列方向按 8 列一组读。

### `enable-input-d` 的用法

你的代码里传的是 `iter_k`：

```cpp
tcgen05_mma_f16(taddr, ..., i_desc, iter_k);   // 第一次
for (int k = 1; k < BLOCK_K / MMA_K; k++)
    tcgen05_mma_f16(taddr, ..., i_desc, 1);    // 后续
```

`iter_k == 0` 时谓词为假 → `D = A*B`，**把累加器清零初始化**；`iter_k >= 1` 时为真 → 累加。这正是「K 方向分块累加」的写法：只有第一个 K-block 覆盖写，其余都累加。

## 4. smem_desc 详解（重点）

### 4.1 它是什么

> The 64-bit register operand a-desc and b-desc are the matrix descriptors which represent the matrices A and B in shared memory respectively.

一句话：**smem_desc 是「告诉 MMA 硬件，A/B 矩阵在 shared memory 里是怎么摆的」的一张 64 位元数据表**。TMA 只管往里搬，MMA 只管按 desc 去读 —— 两者必须描述同一个布局，对不上就读出错位的数据（而且不会报错，只是结果错，你前面 boxDim=16 那次 `Max error 59.875` 就是这个原因）。

### 4.2 位布局（Table 49）

| 位 | 宽度 | 含义 |
|---|---|---|
| 0-14 | 15 | `matrix-descriptor-encode(Matrix start address)` |
| 15 | 1 | 保留，必须 0 |
| 16-30 | 15 | `matrix-descriptor-encode(Leading dimension byte offset)` **或** 绝对地址（看 bit 52） |
| 31 | 1 | 保留，必须 0 |
| 32-45 | 14 | `matrix-descriptor-encode(Stride dimension byte offset)` |
| 46-48 | 3 | **固定常量 `0b001`** |
| 49-51 | 3 | Matrix base offset |
| 52 | 1 | Leading dimension stride mode：0 = LBO 是相对字节偏移，1 = LBO 是绝对字节地址 |
| 53 | 1 | `.decompress::lut::b` 时 B 的 K_Segment 偏移（0 或 24） |
| 54-60 | 7 | 固定 0 |
| 61-63 | 3 | Swizzle 模式：**0=无, 1=128B(32B原子), 2=128B, 4=64B, 6=32B**（3/5/7 非法） |

其中：

```
matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4
```

**这个 `>> 4` 就是「起始地址 / LBO / SBO 必须 16 字节对齐」这条约束的来源** —— 低 4 位被直接丢掉。

### 4.3 你的代码怎么构造的

`common.h:127`：

```cpp
__device__ inline
constexpr uint64_t desc_encode(uint64_t x) { return (x & 0x3'FFFFULL) >> 4ULL; };
```

跟文档的 `matrix-descriptor-encode` **逐字对应**。

`00_gemm.cu:81-86`：

```cpp
auto make_desc = [](int addr, int height) -> uint64_t 
{
    const int LBO = height * 16;
    const int SBO = 8 * 16;
    return desc_encode(addr) | (desc_encode(LBO) << 16ULL) | (desc_encode(SBO) << 32ULL) | (1ULL << 46ULL);
};
```

逐位对照：

| 代码 | 位 | 字段 | 值 |
|---|---|---|---|
| `desc_encode(addr)` | 0-14 | Matrix start address | `A_smem` / `B_smem`（`.shared` 窗口地址，来自 `__cvta_generic_to_shared`） |
| `desc_encode(LBO) << 16` | 16-30 | LBO | `height * 16` |
| `desc_encode(SBO) << 32` | 32-45 | SBO | `8 * 16 = 128` |
| `1ULL << 46` | 46-48 | 固定常量 | `0b001` ✓ |
| 未设 | 49-51 | base offset | 0（无 swizzle 时合法） |
| 未设 | 52 | LBO 模式 | 0 = 相对字节偏移 ✓ |
| 未设 | 61-63 | swizzle | 0 = 无 swizzle ✓（和 tensormap 的 `CU_TENSOR_MAP_SWIZZLE_NONE` 一致） |

代入 `BLOCK_M=128` / `BLOCK_N=256` 算出来：

```
A: LBO = 128*16 = 2048, SBO = 128  →  desc = 0x0000400800800000
B: LBO = 256*16 = 4096, SBO = 128  →  desc = 0x0000400801001000
```

（B 的 addr 部分非零，因为 `B_smem = A_smem + BLOCK_M*BLOCK_K*2`。）

### 4.4 LBO / SBO 的物理含义

这是理解 smem_desc 的关键。文档对 K-major 的定义：

> **Leading dimension byte offset (K-Major, No-Swizzling)**: the stride from the first column to the second column of the **8x2 tile** in the 128-bit element type normalized matrix.
>
> **Stride dimension byte offset (K-Major)**: the offset from the first **8 rows** to the next 8 rows.

配合 canonical layout：

```
K-major, 无 swizzle:   ((8,m),(T,2k)):((1T,SBO),(1,LBO))        T = 128/16 = 8 (bf16)
```

翻译：

```
        K 方向 (T=8 个连续元素 = 16 字节)
        <-------->
      ┌──────────┐
 8 行 │  一个 atom │  ← 行内步长 = 1T = 8 元素 = 16 字节
      └──────────┘
        ↑              ↑
      行间 stride      下一个 16B K-chunk 隔 LBO
      = 1T (硬件写死)
```

- **LBO** = 相邻两个「16 字节 K-chunk」之间的距离
- **SBO** = 相邻两组「8 行」之间的距离
- **行内步长 = 1T = 16 字节，硬件写死，descriptor 里没有字段能改**

回到你的布局：一个 TMA box 是 `8(K) × BLOCK_M(M)`，落在 `A_smem + k*BLOCK_M*16`，box 内是 `BLOCK_M` 行 × 16 字节的行主序。于是：

```
LBO = height * 16 = BLOCK_M * 16   ← 正好是一个 box 的大小（跳到下一个 K-chunk）
SBO = 8 * 16 = 128                 ← box 内跳 8 行
```

**所以 `make_desc` 的两个参数是从 TMA box 的几何直接推出来的**，`height` 传 `BLOCK_M`（A）或 `BLOCK_N`（B）就是在告诉 MMA「我这个 box 有这么多行」。这也是为什么 A 和 B 用的是同一个 lambda，只有 `height` 不同。

### 4.5 换成 swizzle 时怎么改

这就是上一篇那个话题的延续。swizzled 模式下 canonical layout 变成 `((8,m),(T,2k)):((2T,SBO),(1,T))`：

- **行内步长变成 2T = 32 字节**（对应 32B swizzle atom）
- **LBO 不再使用**，文档写得很明确：「Swizzled layouts: not used, assumed to be 1」，示例表里也直接写 `Encoding of LBO in descriptor: 1 (assumed)`
- **SBO 要跟着 atom 高度走**：`8 * atom字节数`
- **bits 61-63 要填对应的 swizzle 编码**

| atom | bits 61-63 | SBO | LBO |
|---|---|---|---|
| 16B（无 swizzle） | 0 | `8*16` | `BLOCK_M*16` |
| 32B | 6 | `8*32` | 忽略（填 1） |
| 64B | 4 | `8*64` | 忽略 |
| 128B | 2 | `8*128` | 忽略 |

## 5. instruction descriptor (`idesc`)

`00_gemm.cu:49-54`：

```cpp
constexpr uint32_t i_desc = (1U << 4U)                              // bits 4-5   dtype
                          | (1U << 7U)                               // bits 7-9   atype
                          | (1U << 10U)                              // bits 10-12 btype
                          | ((uint32_t)BLOCK_N >> 3U << 17U)         // bits 17-22 N>>3
                          | ((uint32_t)BLOCK_M >> 4U << 24U)         // bits 24-28 M>>4
                          ;
```

按 Table 51（`.kind::tf32/f16/f8f6f4/i8/ti16` 共用一张表）逐位拆：

| 位 | 字段 | 代码值 | 含义 |
|---|---|---|---|
| 0-1 | Sparsity selector | 0 | 稀疏选择器，dense 时无用 |
| 2 | Sparsity | 0 | **Dense** |
| 3 | Saturate | 0 | 整数专用 |
| 4-5 | **dtype**（D 的类型） | `1` = `0b01` | **F32**（f16 kind 下 F16=0 / F32=1） |
| 6 | 保留 | 0 | 必须 0 |
| 7-9 | **atype**（A 的类型） | `1` = `0b001` | **BF16**（F16=0 / BF16=1） |
| 10-12 | **btype**（B 的类型） | `1` | **BF16** |
| 13 | Negate A | 0 | 不取负 |
| 14 | Negate B | 0 | 不取负 |
| 15 | **Transpose A** | 0 | **K-major**（A 是 M×K 行主序，K 连续 ✓） |
| 16 | **Transpose B** | 0 | **K-major**（B 是 N×K 行主序，K 连续 ✓） |
| 17-22 | **N >> 3** | `256>>3 = 32` | N = 256，**低 3 位不编码 → N 必须是 8 的倍数** |
| 23 | 保留 | 0 | 必须 0 |
| 24-28 | **M >> 4** | `128>>4 = 8` | M = 128，**低 4 位不编码 → M 必须是 16 的倍数** |
| 29 | K Dimension | 0 | f16 dense → **K = 16**（tf32 是 8，f8f6f4 是 32） |
| 30-31 | `.ws` 的 B 复用最大 shift | 0 | 非 `.ws` 模式无用 |

算出来是 `0x08400490`。

注意 **bit 29 解释了 `MMA_K = 16` 的来源**：`.kind::f16` 的 dense K 就是 16，一条 `tcgen05.mma` 吃掉 K=16，所以内层循环是 `k < BLOCK_K / MMA_K`。

## 6. 配套的同步范式

你的代码正好是文档 §9.7.18.6.4.2 的 canonical pattern 2：

```cpp
tcgen05.mma [d], ...
tcgen05.commit.mbarrier::arrive::one
mbarrier.try_wait (loop until successful)
tcgen05.fence::after_thread_sync
tcgen05.ld ..., [d]
```

> For the completion of the asynchronous tcgen05.mma, tcgen05.commit is used. As tcgen05.ld is an asynchronous operation, the instruction tcgen05.fence::after_thread_sync is needed. No explicit tcgen05.fence::before_thread_sync is needed as this is implicitly performed by tcgen05.commit.

对应你的 `00_gemm.cu:93-111`：`commit` → `mbarrier_wait` → `tcgen05.fence::after_thread_sync` → `tcgen05.ld`。**少了那个 `fence::after_thread_sync`，`tcgen05.ld` 可能读到没写完的 TMEM。**

另外 `tcgen05.commit` 的语法是：

```
tcgen05.commit.cta_group.completion_mechanism{.shared::cluster}{.multicast}.b64 [mbar] {, ctaMask};
```

只有一个必需操作数 `[mbar]`，`ctaMask` 是 `.multicast` 才有的可选操作数。

## 7. 顺手提一个代码问题

`common.h:112-117` 的 `tcgen05_commit` 是坏的：

```cpp
template <int CTA_GROUP = 1>
__device__ inline
void tcgen05_commit(int mbar_addr) {
  asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.b64 [%0], %1;"
              :: "r"(mbar_addr), "n"(CTA_GROUP) : "memory");
}
```

两个问题：`%2` **越界了**（只提供了 `%0` 和 `%1` 两个操作数），而且指令语法里 `[mbar]` 后面**不该再有第二个操作数**（`ctaMask` 只在 `.multicast` 变体里出现）。对比下面 `tcgen05_commit_mcast` 就写对了 —— 它的 `%1` 是 `cta_mask`，正好对应 `.multicast` 变体的 `[mbar], ctaMask`。

现在没暴露是因为**这个函数从没被调用过**（`00_gemm.cu` 是内联 asm 手写的 commit，`refernce_gemm/` 里也只有 v7 用了 `tcgen05_commit_mcast`），模板没实例化所以编译器不检查 asm 里的占位符。你哪天想用这个 helper 会直接编译报错。要修的话删掉 `, %1` 和 `%2` → `::"n"` 那个参数即可：

```cpp
asm volatile("tcgen05.commit.cta_group::%1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
            :: "r"(mbar_addr), "n"(CTA_GROUP) : "memory");
```

---

**一句话总结 smem_desc**：它是一个 64 位的「smem 布局说明书」，告诉 MMA 硬件矩阵从哪开始（bits 0-14，地址 >>4）、K 方向的 16 字节块怎么跳（LBO，bits 16-30）、每 8 行怎么跳（SBO，bits 32-45）、有没有 swizzle（bits 61-63）。它和 TMA 的 box 几何是**同一件事的两种描述**，必须一致 —— 不一致不会报错，只会算出错的结果。

---
---

# LBO 与 SBO 详解

实测坐实了（改 `make_desc` 里的两个数）：

| LBO / SBO | 结果 |
|---|---|
| `BLOCK_M*16` / `8*16`（原值） | `Max error is 0.00000` |
| `BLOCK_M*32`（LBO 加倍） | `cudaErrorIllegalAddress` |
| `16`（LBO 填成行内步长） | `Max error is 46.43750`（静默错答） |
| `BLOCK_M*16` / `8*32`（SBO 加倍） | `cudaErrorIllegalAddress` |

下面讲清楚为什么必须是这两个数。

## 1. 一句话版本

| | 管哪个方向 | 物理含义 | 你代码里的值 |
|---|---|---|---|
| **LBO** | **K 方向** | 相邻两个「16 字节 K 列条」之间的距离 | `BLOCK_M * 16` = **一个 TMA box 的大小** |
| **SBO** | **M/N 方向** | 相邻两组「8 行」之间的距离 | `8 * 16 = 128` = **box 内 8 行的字节数** |

## 2. 硬件是怎么读 smem 的：atom 网格

MMA 不是把 smem 当成一个 `M×K` 的稠密矩阵去读的。它把矩阵切成 **atom（core matrix）**，atom 是 **8 行 × 16 字节**（对 bf16 就是 8 行 × 8 个元素）的行主序小块，然后按网格遍历：

```
             K 方向
        c=0            c=1
     (base+0)      (base+LBO)
    ┌────────────┬────────────┐
i=0 │  8行×16B   │  8行×16B   │  ← base + 0*SBO
    ├────────────┼────────────┤
i=1 │  8行×16B   │  8行×16B   │  ← base + 1*SBO
    ├────────────┼────────────┤
 .. │    ...     │    ...     │
    ├────────────┼────────────┤
i=15│  8行×16B   │  8行×16B   │  ← base + 15*SBO
    └────────────┴────────────┘
```

访问 `(i, c)` 号 atom 的地址就是：

```
addr(i, c) = desc_start + i * SBO + c * LBO
```

**descriptor 就干这一件事：告诉硬件这个 atom 网格的起点、横向步长（LBO）、纵向步长（SBO）。**

注意：descriptor **不编码网格有多大**。i 的上界来自 `idesc` 的 M 字段（M=128 → 128/8 = 16 个 atom），c 的上界来自 kind 推出的 K（f16 dense K=16 → 16/8 = 2 个 atom）。所以 LBO/SBO 只要描述「怎么跳」，不用描述「跳几次」。

## 3. 文档的正式定义

> **Leading dimension byte offset (K-Major, No-Swizzling)**: the stride from the first column to the second column of the **8x2 tile** in the 128-bit element type normalized matrix.
>
> **Stride dimension byte offset (K-Major)**: the offset from the first **8 rows** to the next 8 rows.

关键是「**128-bit element type normalized**」这句 —— 把元素按 128 位归一化。bf16 是 16 位，所以 1 个 128 位单元 = 8 个元素 = 16 字节。

- 「8x2 tile」= 8 行 × **2 个 128 位列单元** = 8 行 × 16 个 bf16
- LBO = 这个 tile 里「第 1 个列单元 → 第 2 个列单元」的步长
- SBO = 「前 8 行 → 后 8 行」的步长

这也解释了 canonical layout 里 K 方向为什么写成 `(T, 2k)` 而不是 `(T, k)`：

```
K-major, 无 swizzle:   ((8,m),(T,2k)):((1T,SBO),(1,LBO))       T = 128/16 = 8
                        └M─┘ └──K──┘  └─M──┘ └──K──┘
```

K 方向被拆成 `T 个连续元素` × `2k 组`，**步长是 LBO**。因为 LBO 定义在「8x2」这个 2 上，所以 K 天然是按「两两一组」来数的。一次 `K=16` 的 MMA 正好消耗**一个 8×2 tile**（`2k = 2`）。

## 4. 结合 00_gemm.cu 走一遍

### 4.1 TMA 写出来的布局

`00_gemm.cu:61-65`：

```cpp
for (int k = 0; k < BLOCK_K / TMA_BOX_INNER_DIM; k++) {   // k = 0..31
    tma_2d_g2s(A_smem + k * BLOCK_M * MMA_K, &tensor_map_a, offset_k, offset_m, mbar_addr);
}
```

`MMA_K = 16`，`BLOCK_M = 128`，box 是 `8(K) × 128(M)`。所以：

```
A_smem (共 128*256*2 = 65536 B)

┌──────────┬──────────┬──────────┬─────┬───────────┐
│ chunk 0  │ chunk 1  │ chunk 2  │ ... │ chunk 31  │
│ K=[0,8)  │ K=[8,16) │ K=[16,24)│     │ K=[248,256)│
│ 128行×16B│ 128行×16B│ 128行×16B│     │ 128行×16B │
│ 2048 B   │ 2048 B   │ 2048 B   │     │ 2048 B    │
└──────────┴──────────┴──────────┴─────┴───────────┘
 ↑          ↑
 └─ 2048 B ─┘  ← 这就是 LBO
```

每个 chunk 内部（行主序，128 行 × 16 字节）：

```
chunk 起始 + 0      : row 0   [16 B]
chunk 起始 + 16     : row 1   [16 B]
   ...
chunk 起始 + 112    : row 7   [16 B]
chunk 起始 + 128    : row 8   [16 B]   ← SBO = 128，跳一组 8 行
   ...
chunk 起始 + 2032   : row 127 [16 B]
```

### 4.2 descriptor 的三个数

`make_desc(A_smem + k*BLOCK_M*32, BLOCK_M)`：

```
start = A_smem + k*4096      （下面解释为什么是 4096）
LBO   = BLOCK_M * 16 = 2048  ← 一个 box 的字节数
SBO   = 8 * 16       = 128   ← box 内 8 行的字节数
```

于是 atom 网格是：

```
addr(i, c) = A_smem + k*4096 + i*128 + c*2048
```

代入验证一下这个公式到底落在哪：

- `c = 0`：`A_smem + k*4096 + i*128` = chunk `2k` 的第 `8i` 行 ✓
  （chunk 2k 起点 = `A_smem + 2k*2048` = `A_smem + k*4096`；第 8i 行 = 起点 + `8i*16` = `+128i`）
- `c = 1`：`A_smem + k*4096 + 2048 + i*128` = chunk `2k+1` 的第 `8i` 行 ✓

**完全对上。**

### 4.3 MMA 每一步读了什么

| MMA 迭代 | desc 起点 | 读到的 chunk | 覆盖的 K 范围 |
|---|---|---|---|
| k=0 | `A_smem + 0` | chunk 0, 1 | K=[0, 16) |
| k=1 | `A_smem + 4096` | chunk 2, 3 | K=[16, 32) |
| k=2 | `A_smem + 8192` | chunk 4, 5 | K=[32, 48) |
| … | … | … | … |
| k=15 | `A_smem + 61440` | chunk 30, 31 | K=[240, 256) |

所以那个看着很神秘的 `32` 是这么来的：

```
MMA 一步吃 MMA_K = 16 个 K 元素 = 32 字节 = 2 个 chunk（每个 chunk 16 字节宽）
所以起点每次前进 2 * BLOCK_M * 16 = BLOCK_M * 32
```

而 **LBO 正好负责在这 2 个 chunk 之间跳**：`LBO = BLOCK_M*16` = 恰好一个 chunk 的距离。

这就是整个设计的精髓：

```
       ┌──── LBO = 2048 ────┐
       ▼                    ▼
   [ chunk 2k ]       [ chunk 2k+1 ]
   K=[16k,16k+8)      K=[16k+8,16k+16)
   └────────── 一次 MMA 需要的 K=16 ──────────┘
```

### 4.4 B 矩阵同理

```cpp
make_desc(B_smem, BLOCK_N)   // BLOCK_N = 256
```

- box = `8(K) × 256(N)`，一个 chunk = 256 行 × 16 B = **4096 字节**
- 所以 `LBO = BLOCK_N * 16 = 4096`
- `SBO = 8 * 16 = 128` 不变（还是 box 内 8 行）
- MMA 起点 `B_smem + k * BLOCK_N * 32` = `B_smem + k*8192` = chunk 2k ✓

**A 和 B 共用同一个 lambda，唯一区别就是 `height` 传 `BLOCK_M` 还是 `BLOCK_N`** —— 因为 LBO 的定义就是「一个 box 有多大」，而 box 的高度对 A 是 `BLOCK_M`、对 B 是 `BLOCK_N`。

## 5. 为什么 SBO 是写死的 `8*16`，LBO 却依赖 height

这是最容易记混的地方：

- **SBO 是「box 内部」的步长。** box 内每一行就是 `TMA_BOX_INNER_DIM * sizeof(bf16)` = 8×2 = 16 字节，8 行就是 128 字节。这个数**只跟 box 的宽度有关，跟 box 有多高无关** —— 所以它是个常数，`make_desc` 里直接写死 `8 * 16`。
- **LBO 是「box 之间」的步长。** 下一个 chunk 从哪开始，取决于当前这个 box 占了多大 = `BLOCK_M * 16` 字节。所以它必须跟着 `height` 走。

一句话：**SBO 看行宽，LBO 看 box 大小。**

## 6. 一般公式

设 box 内维宽 `W` 字节（= `TMA_BOX_INNER_DIM * sizeof(elem)`），box 高 `H` 行：

```
SBO = 8 * W          （8 行 × 行宽）
LBO = H * W          （整个 box 的字节数）
```

对无 swizzle（`W = 16`，bf16）：

| | A（H = BLOCK_M = 128） | B（H = BLOCK_N = 256） |
|---|---|---|
| SBO | `8*16 = 128` | `8*16 = 128` |
| LBO | `128*16 = 2048` | `256*16 = 4096` |

换成 swizzle 之后（见前文那张表）：

| box 宽 W | swizzle | SBO = 8*W | LBO |
|---|---|---|---|
| 16 B | NONE | 128 | `H*16`（用得上） |
| 32 B | 32B | 256 | 忽略（填 1） |
| 64 B | 64B | 512 | 忽略 |
| 128 B | 128B | 1024 | 忽略 |

swizzle 模式下 LBO 之所以「不用」，是因为 canonical layout 变成 `((8,m),(T,2k)):((2T,SBO),(1,T))` —— K 方向的 chunk 步长变成了硬编码的 `T` 个元素（16 字节，在行内），不再由 LBO 决定。文档原话是「Swizzled layouts: **not used, assumed to be 1**」。

## 7. 填错了会怎样

我实测的四种情况，对应三种典型错误：

1. **LBO 加倍**（`BLOCK_M*32`）→ `cudaErrorIllegalAddress`
   每个 atom 网格的 `c=1` 会跳到 chunk 2k+2，最后一次迭代直接越过 smem 末尾。
2. **LBO 填成行内步长**（`16`）→ `Max error is 46.43750`
   硬件以为第二个列单元就在下一行，读到完全无关的数据。**不崩，只是结果错** —— 这是最危险的一种。
3. **SBO 加倍**（`8*32`）→ `cudaErrorIllegalAddress`
   8 行组按 256 字节跳，跳着跳着就出界了。

还有一类「静默错位」值得单独警惕：**LBO/SBO 不是 16 的倍数**。因为 `desc_encode(x) = (x & 0x3FFFF) >> 4` 会把低 4 位直接丢掉，硬件看到的是一个被悄悄改小的值，不报任何错。文档也明确要求：

> The following must be 16-byte aligned: Matrix start address, Leading dimension byte offset, Stride dimension byte offset

另外两个字段的宽度也有限制：LBO 占 bits 16-30（15 位）、SBO 占 bits 32-45（14 位），经过 `>>4` 编码后两者上限都是 `0x3FFF * 16 = 262128` 字节。你的 2048 / 128 离上限很远，但如果哪天把 `BLOCK_M` 开得特别大，要注意这个天花板。

---

**一句话记忆**：descriptor 描述的是一个 **8 行 × 16 字节** 的 atom 网格 —— **SBO 是网格纵向（M/N）的步长，LBO 是网格横向（K）的步长**。在你的代码里，TMA 的 box 恰好就是网格的一列（`BLOCK_M` 行 × 16 字节），所以 **LBO = 一个 box 的大小，SBO = box 内 8 行的字节数**。
