#include <iostream>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <ctime>
#include <unistd.h>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

using namespace std;

// ---- MXFP8 block-scaled GEMM 约定 ----
//   A: M x K, row-major, fp8 e4m3, 每 32 个 K 元素一个 ue8m0 scale  -> SFA
//   B: N x K, row-major, fp8 e4m3, 每 32 个 K 元素一个 ue8m0 scale  -> SFB
//   C: M x N, row-major, bf16（fp32 累加后转 bf16）
//
//   C[m][n] = sum_k ( A[m][k] * 2^(SFA[m][k/32] - 127) ) * ( B[n][k] * 2^(SFB[n][k/32] - 127) )
//
// SFA / SFB 在 host 侧按【行主序】生成：sf[row * (K/32) + kb]，一个 ue8m0 字节。
// 这是自定义 kernel 直接消费的布局（见 mxfp8_sf_index() / mxfp8_sf_bytes()）。
// 注意：cuBLASLt 的 MXFP8 scale 要求 Blackwell 128x4 tiled 布局，所以给 cuBLAS
// 的那份会先用 mxfp8_sf_plain_to_tiled() 重排（见 mxfp8_sf_index_tiled()）。
using fp8_t  = __nv_fp8_e4m3;
using bf16_t = __nv_bfloat16;

// ---- CUDA / cuBLAS 错误检查 ----
// 失败即打印「文件:行号 + 出错调用」并退出，避免错误被静默吞掉。
// 注意：kernel 内部的越界访问是异步错误，launch 时查不出来，
//      要到 cudaEventSynchronize / cudaDeviceSynchronize 才会暴露。
static void cuda_check(const char *what, const char *file, int line)
{
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("[CUDA ERROR] %s:%d: %s -> %s\n", file, line, what, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

// 检查一次同步 CUDA 调用，如 cudaMalloc / cudaMemcpy / cudaEventCreate
#define CUDA_CHECK(call) do { (call); cuda_check(#call, __FILE__, __LINE__); } while (0)

// 检查上一次异步操作的结果：kernel launch 之后，或 synchronize 之后调用
#define CUDA_CHECK_LAST() cuda_check("last async operation", __FILE__, __LINE__)

#define CUBLAS_CHECK(call) do {                                              \
        cublasStatus_t _status = (call);                                     \
        if (_status != CUBLAS_STATUS_SUCCESS) {                              \
            printf("[CUBLAS ERROR] %s:%d: %s -> %d\n",                       \
                   __FILE__, __LINE__, #call, (int)_status);                 \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

int M = 1024 * 8;
int N = 1024 * 8;
int K = 1024 * 8;

#define MX_BLOCK 32          // MXFP8 的 block 大小
#define MX_EMAX_E4M3 448.0f  // e4m3 能表示的最大值

// 8192 的 GEMM 一次只要 ~0.25ms，如果只跑 10 次、且只有 1 次 warmup，
// 测出来的数会被「时钟还没爬上来 / 别的进程在抢卡」严重干扰。
// 多打几次 warmup 让 SM 时钟稳定，再进入计时循环。
#define WARMUP_ITERS 20
#define BENCH_ITERS  20

// ---- fp8 / ue8m0 基础换算 ----

// float -> fp8 e4m3（host/device 均可用，超出范围饱和到 e4m3 的最大值）
static __host__ __device__ inline fp8_t float_to_fp8(float v)
{
    fp8_t out;
    out.__x = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return out;
}

// fp8 e4m3 -> float（无损，用于 CPU 参考实现）
static __host__ __device__ inline float fp8_to_float(fp8_t v)
{
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(v.__x, __NV_E4M3)));
}

// ue8m0 字节 -> 2 的幂：value = 2^(byte - 127)，255 是 NaN
static __host__ __device__ inline float ue8m0_to_float(unsigned char b)
{
    return ldexpf(1.0f, (int)b - 127);
}

// 给定一个 block 的 amax 上界，取「不小于 amax/448 的最小 2 的幂」的指数字节，
// 保证 amax/scale 不会超出 e4m3 的范围。
static inline unsigned char amax_to_ue8m0(float amax)
{
    if (!(amax > 0.0f))
        return 127;                       // 整块为 0：scale = 1

    int e;
    frexpf(amax / MX_EMAX_E4M3, &e);      // x = m*2^e, m ∈ [0.5,1)  => 2^e >= x
    int b = e + 127;
    if (b < 0) b = 0;
    if (b > 254) b = 254;                 // 255 保留给 NaN
    return (unsigned char)b;
}

// ---- MXFP8 的 SF 布局（Blackwell 128x4 tiled）----

// SFA/SFB 的字节数（行主序：rows x (K/32) 个 ue8m0 字节）；rows 是 M 或 N，K 是归约维
static __host__ __device__ inline size_t mxfp8_sf_bytes(int rows, int K)
{
    return (size_t)rows * (K / MX_BLOCK);
}

// 第 row 行、第 kb 个 32-元素 block 的 scale 在 SF 缓冲区里的下标（行主序）
static __host__ __device__ inline size_t mxfp8_sf_index(int row, int kb, int rows, int K)
{
    (void)rows;
    return (size_t)row * (K / MX_BLOCK) + (size_t)kb;
}

// ---- 下面两个只给 cuBLAS 用：cuBLASLt 的 MXFP8 scale 必须是 Blackwell 128x4 tiled 布局 ----
// 每 128 行 x 128 个 K 元素为一个 512B tile，tile 内偏移 (row%32)*16 + ((row%128)/32)*4 + (kb%4)
static __host__ __device__ inline size_t mxfp8_sf_bytes_tiled(int rows, int K)
{
    int kb_count = K / MX_BLOCK;
    return (size_t)((rows + 127) / 128) * ((kb_count + 3) / 4) * 512;
}

static __host__ __device__ inline size_t mxfp8_sf_index_tiled(int row, int kb, int rows, int K)
{
    (void)rows;
    int kb_count = K / MX_BLOCK;
    int n_k_tiles = (kb_count + 3) / 4;
    return (size_t)(row / 128) * n_k_tiles * 512
         + (size_t)(kb / 4) * 512
         + (size_t)(row % 32) * 16
         + (size_t)((row % 128) / 32) * 4
         + (size_t)(kb % 4);
}

// 把行主序 SF 重排成 cuBLAS 需要的 tiled 布局（padding 区域填 127 = scale 1.0）
static void mxfp8_sf_plain_to_tiled(const unsigned char *plain, unsigned char *tiled, int rows, int K)
{
    int kb_count = K / MX_BLOCK;
    memset(tiled, 127, mxfp8_sf_bytes_tiled(rows, K));
    for (int r = 0; r < rows; r++)
        for (int kb = 0; kb < kb_count; kb++)
            tiled[mxfp8_sf_index_tiled(r, kb, rows, K)] = plain[mxfp8_sf_index(r, kb, rows, K)];
}

// 把一个 32 元素的 block 量化成 MXFP8：src -> dst(fp8)，返回 ue8m0 scale 字节
static unsigned char quantize_mxfp8_block(const float *src, fp8_t *dst)
{
    float amax = 0.0f;
    for (int i = 0; i < MX_BLOCK; i++)
        amax = fmaxf(amax, fabsf(src[i]));

    unsigned char e = amax_to_ue8m0(amax);
    float inv = 1.0f / ue8m0_to_float(e);
    for (int i = 0; i < MX_BLOCK; i++)
        dst[i] = float_to_fp8(src[i] * inv);
    return e;
}

// 量化一整行（row-major，K 个元素），SF 写到该行在 tiled 布局里的位置
static void mxfp8_quantize_row(const float *in, fp8_t *out, int row, int rows, int K, unsigned char *sf)
{
    int kb_count = K / MX_BLOCK;
    for (int kb = 0; kb < kb_count; kb++)
    {
        size_t off = (size_t)kb * MX_BLOCK;
        sf[mxfp8_sf_index(row, kb, rows, K)] = quantize_mxfp8_block(in + off, out + off);
    }
}

// 直接生成 MXFP8 随机数据：每个 32-元素 block 乘一个 2^[-4,4] 的随机因子，
// 让不同 block 的 scale 真的不一样（否则全 1.0 的 SF 测不出布局问题）。
static void fill_random_mxfp8(fp8_t *out, unsigned char *sf, int rows, int K)
{
    int kb_count = K / MX_BLOCK;
    vector<float> row(K);

    for (int r = 0; r < rows; r++)
    {
        for (int kb = 0; kb < kb_count; kb++)
        {
            float mult = ldexpf(1.0f, rand() % 9 - 4);
            for (int i = 0; i < MX_BLOCK; i++)
                row[kb * MX_BLOCK + i] = ((float)rand() / RAND_MAX - 0.5f) * mult;
        }
        mxfp8_quantize_row(row.data(), out + (size_t)r * K, r, rows, K, sf);
    }
}

// ---- cuBLAS MXFP8 参考实现 ----

// C(M,N) = A(M,K) @ B(N,K)^T，A/B 为 fp8 e4m3 + 每 32 元素一个 ue8m0 scale，
// C 为 bf16，fp32 累加。
// 把行主序的 C 当作列主序的 C^T(N,M) 交给 cuBLAS：
//   operand A = dB (K x N, op=T)，operand B = dA (K x M, op=N)，lda = ldb = K，ldc = N。
//
// 注意两件事：
// 1. CUDA 13 的 cuBLAS 对 FP8 只保留了 cublasLt 路径——cublasGemmEx 传
//    CUDA_R_8F_E4M3 会直接返回 CUBLAS_STATUS_INVALID_VALUE。所以这里用
//    cublasLtMatmul，block scaling 也正好是 cublasLt 才有的能力。
// 2. scale 指针必须按「传进 cublasLt 的操作数顺序」给：A_SCALE_POINTER 对应 dB
//    （N 行，即 SFB），B_SCALE_POINTER 对应 dA（M 行，即 SFA）。
//
// 句柄、矩阵布局、heuristic 选出的 algo 和 workspace 都只在 create() 里建一次，
// run() 只发 GEMM，方便在同一块显存上反复计时。
struct CublasLtFp8Gemm
{
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_a = nullptr;   // 存 B^T：K x N，ld = K
    cublasLtMatrixLayout_t layout_b = nullptr;   // 存 A  ：K x M，ld = K
    cublasLtMatrixLayout_t layout_c = nullptr;   // 存 C^T：N x M，ld = N
    cublasLtMatmulAlgo_t algo{};
    void *workspace = nullptr;
    size_t workspace_bytes = 0;
    int M = 0, N = 0, K = 0;

    bool create(int M_, int N_, int K_, const unsigned char *dSFA, const unsigned char *dSFB,
                size_t ws_bytes = 32ull << 20)
    {
        M = M_; N = N_; K = K_;

        // MXFP8 的 scale 是按 32 个 K 元素切的，所以 K 必须是 32 的倍数
        if (K % MX_BLOCK != 0)
        {
            printf("[CUBLAS ERROR] MXFP8 needs K %% %d == 0, got K=%d\n", MX_BLOCK, K);
            return false;
        }

        CUBLAS_CHECK(cublasLtCreate(&lt));
        // fp8 输入要求 compute type 为 32F 累加，alpha/beta 用 float
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

        cublasOperation_t trans_a = CUBLAS_OP_T;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));

        // 打开 block scaling：每个操作数沿 K 每 32 个元素一个 ue8m0 scale
        int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
        // 注意这里是按操作数顺序：A 是 dB -> SFB，B 是 dA -> SFA
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSFB, sizeof(dSFB)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSFA, sizeof(dSFA)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_a, CUDA_R_8F_E4M3, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_b, CUDA_R_8F_E4M3, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_c, CUDA_R_16BF, N, M, N));

        workspace_bytes = ws_bytes;
        if (workspace_bytes > 0)
            CUDA_CHECK(cudaMalloc(&workspace, workspace_bytes));

        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &workspace_bytes, sizeof(workspace_bytes)));

        cublasLtMatmulHeuristicResult_t result;
        int returned = 0;
        // NOT_SUPPORTED 是可预期的情况（维度不满足 fp8 kernel 的要求），
        // 这里不用 CUBLAS_CHECK 直接退出，而是给出可读的提示。
        cublasStatus_t h_status = cublasLtMatmulAlgoGetHeuristic(lt, op_desc, layout_a, layout_b, layout_c,
                                                                 layout_c, pref, 1, &result, &returned);
        CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));

        if (h_status != CUBLAS_STATUS_SUCCESS || returned == 0)
        {
            printf("[CUBLAS ERROR] no cublasLtMatmul heuristic for MXFP8 GEMM (M=%d, N=%d, K=%d), status %d\n",
                   M, N, K, (int)h_status);
            return false;
        }
        algo = result.algo;
        if (result.workspaceSize < workspace_bytes)
            workspace_bytes = result.workspaceSize;
        return true;
    }

    cublasStatus_t run(const fp8_t *dA, const fp8_t *dB, bf16_t *dC, cudaStream_t stream = nullptr) const
    {
        float alpha = 1.0f;
        float beta = 0.0f;
        return cublasLtMatmul(lt, op_desc, &alpha,
                              dB, layout_a, dA, layout_b,
                              &beta, dC, layout_c, dC, layout_c,
                              &algo, workspace, workspace_bytes, stream);
    }

    void destroy()
    {
        if (workspace) { cudaFree(workspace); workspace = nullptr; }
        if (layout_c) { cublasLtMatrixLayoutDestroy(layout_c); layout_c = nullptr; }
        if (layout_b) { cublasLtMatrixLayoutDestroy(layout_b); layout_b = nullptr; }
        if (layout_a) { cublasLtMatrixLayoutDestroy(layout_a); layout_a = nullptr; }
        if (op_desc) { cublasLtMatmulDescDestroy(op_desc); op_desc = nullptr; }
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    }
};

static bool test_cublas_row_major_at_bt()
{
    const int test_M = 186;
    const int test_N = 376;
    const int test_K = 192;   // MXFP8 要求 K % 32 == 0；M/N 可以不是 128 的倍数

    int device_count = 1;
    cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0)
    {
        cout << "CUBLAS row-major A@B^T (MXFP8) unit test: FAILED, no CUDA device" << endl;
        return false;
    }

    vector<fp8_t> hA((size_t)test_M * test_K);
    vector<fp8_t> hB((size_t)test_N * test_K);
    vector<unsigned char> hSFA(mxfp8_sf_bytes(test_M, test_K), 127);
    vector<unsigned char> hSFB(mxfp8_sf_bytes(test_N, test_K), 127);
    vector<bf16_t> hC((size_t)test_M * test_N);

    fill_random_mxfp8(hA.data(), hSFA.data(), test_M, test_K);
    fill_random_mxfp8(hB.data(), hSFB.data(), test_N, test_K);

    fp8_t *dA, *dB;
    unsigned char *dSFA, *dSFB;
    unsigned char *dSFA_t, *dSFB_t;
    bf16_t *dC;
    CUDA_CHECK(cudaMalloc(&dA, (size_t)test_M * test_K));
    CUDA_CHECK(cudaMalloc(&dB, (size_t)test_N * test_K));
    CUDA_CHECK(cudaMalloc(&dSFA, hSFA.size()));
    CUDA_CHECK(cudaMalloc(&dSFB, hSFB.size()));
    CUDA_CHECK(cudaMalloc(&dC, sizeof(bf16_t) * (size_t)test_M * test_N));

    CUDA_CHECK(cudaMemcpy(dA, hA.data(), (size_t)test_M * test_K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), (size_t)test_N * test_K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSFA, hSFA.data(), hSFA.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSFB, hSFB.data(), hSFB.size(), cudaMemcpyHostToDevice));

    // cuBLAS 只认 tiled 布局：另做一份重排后的副本
    vector<unsigned char> hSFA_t(mxfp8_sf_bytes_tiled(test_M, test_K));
    vector<unsigned char> hSFB_t(mxfp8_sf_bytes_tiled(test_N, test_K));
    mxfp8_sf_plain_to_tiled(hSFA.data(), hSFA_t.data(), test_M, test_K);
    mxfp8_sf_plain_to_tiled(hSFB.data(), hSFB_t.data(), test_N, test_K);
    CUDA_CHECK(cudaMalloc(&dSFA_t, hSFA_t.size()));
    CUDA_CHECK(cudaMalloc(&dSFB_t, hSFB_t.size()));
    CUDA_CHECK(cudaMemcpy(dSFA_t, hSFA_t.data(), hSFA_t.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSFB_t, hSFB_t.data(), hSFB_t.size(), cudaMemcpyHostToDevice));

    CublasLtFp8Gemm gemm;
    if (!gemm.create(test_M, test_N, test_K, dSFA_t, dSFB_t))
    {
        cout << "CUBLAS row-major A@B^T (MXFP8) unit test: FAILED, plan creation" << endl;
        return false;
    }
    cublasStatus_t status = gemm.run(dA, dB, dC);
    CUBLAS_CHECK(status);
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, sizeof(bf16_t) * (size_t)test_M * test_N, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaDeviceSynchronize());

    // 参考值由「已量化」的 fp8 + ue8m0 scale 反算，从而只比较累加/输出精度，
    // 不把 MXFP8 的量化误差算进来。
    double max_rel_error = 0.0;
    float max_error = 0.0f;
    for (int m = 0; m < test_M; m++)
    {
        for (int n = 0; n < test_N; n++)
        {
            float expected = 0.0f;
            for (int k = 0; k < test_K; k++)
            {
                int kb = k / MX_BLOCK;
                float a = fp8_to_float(hA[(size_t)m * test_K + k]) * ue8m0_to_float(hSFA[mxfp8_sf_index(m, kb, test_M, test_K)]);
                float b = fp8_to_float(hB[(size_t)n * test_K + k]) * ue8m0_to_float(hSFB[mxfp8_sf_index(n, kb, test_N, test_K)]);
                expected += a * b;
            }

            float got = __bfloat162float(hC[(size_t)m * test_N + n]);
            float error = std::fabs(expected - got);
            max_error = std::max(max_error, error);
            max_rel_error = std::max(max_rel_error, (double)error / std::max(1e-3f, std::fabs(expected)));
        }
    }

    gemm.destroy();
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dSFA));
    CUDA_CHECK(cudaFree(dSFB));
    CUDA_CHECK(cudaFree(dSFA_t));
    CUDA_CHECK(cudaFree(dSFB_t));
    CUDA_CHECK(cudaFree(dC));

    bool passed = status == CUBLAS_STATUS_SUCCESS and max_rel_error < 0.02;
    cout << "CUBLAS row-major A@B^T (MXFP8) unit test: " << (passed ? "PASSED" : "FAILED")
         << ", max error " << max_error << ", max relative error " << max_rel_error << endl;
    return passed;
}


#include "01_gemm.cu"

// 自定义 MXFP8 block-scaled kernel 的入口，num 用于选择 kernel 版本（v0/v1/...）。
// 参数约定与 cuBLAS 参考路径完全一致：
//   dA:  M x K 行主序 fp8 e4m3
//   dSFA: A 的 scale，行主序，寻址用 mxfp8_sf_index(m, k/32, M, K)
//   dB:  N x K 行主序 fp8 e4m3
//   dSFB: B 的 scale，行主序，寻址用 mxfp8_sf_index(n, k/32, N, K)
//   dC:  M x N 行主序 bf16（fp32 累加，写出前转 bf16）
// scale 是 ue8m0 字节，实际值 = 2^(byte - 127)。
void test_gemm_kernel(int num,
                      const fp8_t *dA, const unsigned char *dSFA,
                      const fp8_t *dB, const unsigned char *dSFB,
                      bf16_t *dC, int M, int N, int K)
{
    if (num == 1) {
        matmul_v1(dA, dSFA, dB, dSFB, dC, M, N, K);
    }
}


int main(int argc, char *argv[])
{
    int kernel_num = 1;
    int sys_size = 8192;
    bool run_unit_test = false;

    int ch;
    while ((ch = getopt(argc, argv, "k:n:u")) != EOF)
    {
        switch (ch)
        {
        case 'k':
            kernel_num = atoi(optarg);
            break;
        case 'n':
            sys_size = atoi(optarg);
            break;
        case 'u':
            run_unit_test = true;
            break;
        }
    }

    if (run_unit_test)
        test_cublas_row_major_at_bt();

    if (kernel_num > 8 or kernel_num < 0)
        kernel_num = 0;

    M = sys_size;
    N = sys_size;
    K = sys_size;

    printf("\nMatrix Size: %d X %d\n", N, N);
    cout << "Kernel number: " << kernel_num << endl << endl;

    srand(time(NULL));

    size_t sfA_bytes = mxfp8_sf_bytes(M, K);
    size_t sfB_bytes = mxfp8_sf_bytes(N, K);

    fp8_t *hA = (fp8_t *)malloc((size_t)M * K);
    fp8_t *hB = (fp8_t *)malloc((size_t)N * K);
    unsigned char *hSFA = (unsigned char *)malloc(sfA_bytes);
    unsigned char *hSFB = (unsigned char *)malloc(sfB_bytes);
    bf16_t *hC = (bf16_t *)malloc(sizeof(bf16_t) * (size_t)M * N);
    bf16_t *hC_ref = (bf16_t *)malloc(sizeof(bf16_t) * (size_t)M * N);

    // 随机初始化 + 做 MXFP8 量化（每个 32 元素 block 一个 ue8m0 scale）
    fill_random_mxfp8(hA, hSFA, M, K);
    fill_random_mxfp8(hB, hSFB, N, K);

    cout << "Data initialized" << endl;

    memset(hC, 0, sizeof(bf16_t) * (size_t)M * N);
    memset(hC_ref, 0, sizeof(bf16_t) * (size_t)M * N);

    fp8_t *dA, *dB;
    unsigned char *dSFA, *dSFB;
    unsigned char *dSFA_t, *dSFB_t;
    bf16_t *dC;
    bf16_t *dC_ref;

    CUDA_CHECK(cudaMalloc(&dA, (size_t)M * K));
    CUDA_CHECK(cudaMalloc(&dB, (size_t)N * K));
    CUDA_CHECK(cudaMalloc(&dSFA, sfA_bytes));
    CUDA_CHECK(cudaMalloc(&dSFB, sfB_bytes));
    CUDA_CHECK(cudaMalloc(&dC, sizeof(bf16_t) * (size_t)M * N));
    CUDA_CHECK(cudaMalloc(&dC_ref, sizeof(bf16_t) * (size_t)M * N));

    cout << "Data copy started" << endl;

    CUDA_CHECK(cudaMemcpy(dA, hA, (size_t)M * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, (size_t)N * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSFA, hSFA, sfA_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSFB, hSFB, sfB_bytes, cudaMemcpyHostToDevice));

    cout << "Data copy finished" << endl;

    // cuBLAS 需要 tiled 布局：从行主序的 hSFA/hSFB 重排一份出来（kernel 仍然吃行主序的 dSFA/dSFB）
    size_t sfA_bytes_t = mxfp8_sf_bytes_tiled(M, K);
    size_t sfB_bytes_t = mxfp8_sf_bytes_tiled(N, K);
    unsigned char *hSFA_t = (unsigned char *)malloc(sfA_bytes_t);
    unsigned char *hSFB_t = (unsigned char *)malloc(sfB_bytes_t);
    mxfp8_sf_plain_to_tiled(hSFA, hSFA_t, M, K);
    mxfp8_sf_plain_to_tiled(hSFB, hSFB_t, N, K);
    CUDA_CHECK(cudaMalloc(&dSFA_t, sfA_bytes_t));
    CUDA_CHECK(cudaMalloc(&dSFB_t, sfB_bytes_t));
    CUDA_CHECK(cudaMemcpy(dSFA_t, hSFA_t, sfA_bytes_t, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSFB_t, hSFB_t, sfB_bytes_t, cudaMemcpyHostToDevice));

    CublasLtFp8Gemm cublas_ref;
    if (!cublas_ref.create(M, N, K, dSFA_t, dSFB_t))
    {
        printf("[CUBLAS ERROR] failed to create MXFP8 GEMM plan (M=%d, N=%d, K=%d)\n", M, N, K);
        return EXIT_FAILURE;
    }

    float ms;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUBLAS_CHECK(cublas_ref.run(dA, dB, dC_ref));

    for (int i = 0; i < WARMUP_ITERS; i++)
    {
        CUBLAS_CHECK(cublas_ref.run(dA, dB, dC_ref));
    }

    CUDA_CHECK(cudaEventRecord(start, 0));

    for (int i = 0; i < BENCH_ITERS; i++)
    {
        CUBLAS_CHECK(cublas_ref.run(dA, dB, dC_ref));
    }

    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    ms /= BENCH_ITERS;

    cout << "CUBLAS Time Elapsed: " << ms << "ms" << endl;
    printf("FLOPS: %.3f TFLOPS\n\n", 2.0 * N * M * K / (1e9) / ms );

    CUDA_CHECK(cudaMemcpy(hC_ref, dC_ref, sizeof(bf16_t) * (size_t)M * N, cudaMemcpyDeviceToHost));


    test_gemm_kernel(kernel_num, dA, dSFA, dB, dSFB, dC, M, N, K);
    CUDA_CHECK_LAST();   // 先单跑一次，尽早抓出 launch 配置错误

    CUDA_CHECK(cudaEventRecord(start, 0));

    for (int i = 0; i < BENCH_ITERS; i++)
    {
        test_gemm_kernel(kernel_num, dA, dSFA, dB, dSFB, dC, M, N, K);
    }

    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));   // kernel 内部的异步错误在这里暴露
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    ms /= BENCH_ITERS;

    cout << "Customized Kernel " << kernel_num << " Time Elapsed: " << ms << "ms" << endl;
    printf("FLOPS: %.3f TFLOPS\n\n", 2.0 * N * M * K / (1e9) / ms );

    CUDA_CHECK(cudaMemcpy(hC, dC, sizeof(bf16_t) * (size_t)M * N, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaDeviceSynchronize());

    float error = 0.0f;
    double rel_error = 0.0;
    for (size_t i = 0; i < (size_t)N * M; i++)
    {
        float ref = (float)hC_ref[i];
        float got = (float)hC[i];
        error = max(error, fabsf(ref - got));
        rel_error = max(rel_error, (double)fabsf(ref - got) / max(1e-3f, fabsf(ref)));
    }

    printf("Max error is %.5f, max relative error is %.5f\n", error, rel_error);


    cublas_ref.destroy();
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dSFA));
    CUDA_CHECK(cudaFree(dSFB));
    CUDA_CHECK(cudaFree(dSFA_t));
    CUDA_CHECK(cudaFree(dSFB_t));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dC_ref));
    free(hA);
    free(hB);
    free(hSFA);
    free(hSFB);
    free(hSFA_t);
    free(hSFB_t);
    free(hC);
    free(hC_ref);

    return 0;
}
