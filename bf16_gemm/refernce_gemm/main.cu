#include <iostream>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <ctime>
#include <unistd.h>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>

#include "00_gemm.cu"
#include "01_gemm.cu"
#include "02_gemm.cu"
#include "03_gemm.cu"
#include "04_gemm.cu"
#include "05_gemm.cu"
#include "06_gemm.cu"

using namespace std;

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

static cublasStatus_t cublas_row_major_at_bt(cublasHandle_t& handle, const nv_bfloat16 *dA, const nv_bfloat16 *dB, nv_bfloat16 *dC, int M, int N, int K)
{
    float alpha = 1.0f;
    float beta = 0.0f;

    // Compute row-major C(M,N) = A(M,K) @ B(N,K)^T by treating C as column-major C^T(N,M).
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                        &alpha, dB, CUDA_R_16BF, K, dA, CUDA_R_16BF, K,
                        &beta, dC, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

static bool test_cublas_row_major_at_bt()
{
    const int test_M = 186;
    const int test_N = 376;
    const int test_K = 197;

    int device_count = 1;
    cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0)
    {
        cout << "CUBLAS row-major A@B^T unit test: FAILED, no CUDA device" << endl;
        return false;
    }

    vector<nv_bfloat16> hA(test_M * test_K);
    vector<nv_bfloat16> hB(test_N * test_K);
    vector<nv_bfloat16> hC(test_M * test_N);

    for (int m = 0; m < test_M; m++)
        for (int k = 0; k < test_K; k++)
            hA[m * test_K + k] = __float2bfloat16((float)rand() / RAND_MAX - 0.5);

    for (int n = 0; n < test_N; n++)
        for (int k = 0; k < test_K; k++)
            hB[n * test_K + k] = __float2bfloat16((float)rand() / RAND_MAX - 0.5);

    nv_bfloat16 *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, sizeof(nv_bfloat16) * test_M * test_K));
    CUDA_CHECK(cudaMalloc(&dB, sizeof(nv_bfloat16) * test_N * test_K));
    CUDA_CHECK(cudaMalloc(&dC, sizeof(nv_bfloat16) * test_M * test_N));

    CUDA_CHECK(cudaMemcpy(dA, hA.data(), sizeof(nv_bfloat16) * test_M * test_K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), sizeof(nv_bfloat16) * test_N * test_K, cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    cublasStatus_t status = cublas_row_major_at_bt(handle, dA, dB, dC, test_M, test_N, test_K);
    CUBLAS_CHECK(status);
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, sizeof(nv_bfloat16) * test_M * test_N, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaDeviceSynchronize());
    float max_error = 0.0f;
    for (int m = 0; m < test_M; m++)
    {
        for (int n = 0; n < test_N; n++)
        {
            float expected = 0.0f;
            for (int k = 0; k < test_K; k++)
                expected += __bfloat162float(hA[m * test_K + k]) * __bfloat162float(hB[n * test_K + k]);

            expected = __bfloat162float(__float2bfloat16(expected));
            float got = __bfloat162float(hC[m * test_N + n]);
            float error = std::fabs(expected - got);
            if (error > max_error)
                max_error = error;
        }
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));

    bool passed = status == CUBLAS_STATUS_SUCCESS and max_error < 0.05f;
    cout << "CUBLAS row-major A@B^T unit test: " << (passed ? "PASSED" : "FAILED") << ", max error " << max_error << endl;
    return passed;
}


void test_gemm_kernel(int num, nv_bfloat16 *dA, nv_bfloat16 *dB, nv_bfloat16 *dC, int M, int N, int K)
{
    using T = nv_bfloat16;
    if (num == 0)
    {
        matmul_v0(dA, dB, dC, M, N, K);
    }
    else if (num == 1)
    {
        matmul_v1(dA, dB, dC, M, N, K);
    }
    else if (num == 2)
    {
        matmul_v2(dA, dB, dC, M, N, K);
    }
    else if (num == 3)
    {
        matmul_v3(dA, dB, dC, M, N, K);
    }
    else if (num == 4)
    {
        matmul_v4(dA, dB, dC, M, N, K);
    }
    else if (num == 5)
    {
        matmul_v5(dA, dB, dC, M, N, K);
    }
    else if (num == 6)
    {
        matmul_v6(dA, dB, dC, M, N, K);
    }
}


int main(int argc, char *argv[])
{
    int kernel_num = 6;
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

    nv_bfloat16 *hA = (nv_bfloat16 *)malloc(M * K * sizeof(nv_bfloat16));
    nv_bfloat16 *hB = (nv_bfloat16 *)malloc(N * K * sizeof(nv_bfloat16));
    nv_bfloat16 *hC = (nv_bfloat16 *)malloc(M * N * sizeof(nv_bfloat16));
    nv_bfloat16 *hC_ref = (nv_bfloat16 *)malloc(M * N * sizeof(nv_bfloat16));

    for (int i = 0; i < M * K; i++)
    {
        hA[i] = __float2bfloat16((float)rand() / RAND_MAX - 0.5);
    }

    for (int i = 0; i < N * K; i++)
    {
        hB[i] = __float2bfloat16((float)rand() / RAND_MAX - 0.5);
    }

    cout << "Data initialized" << endl;

    memset(hC, 0, sizeof(nv_bfloat16) * M * N);
    memset(hC_ref, 0, sizeof(nv_bfloat16) * M * N);

    nv_bfloat16 *dA, *dC, *dB;
    nv_bfloat16 *dC_ref;

    CUDA_CHECK(cudaMalloc(&dA, sizeof(nv_bfloat16) * M * K));
    CUDA_CHECK(cudaMalloc(&dB, sizeof(nv_bfloat16) * N * K));
    CUDA_CHECK(cudaMalloc(&dC, sizeof(nv_bfloat16) * M * N));
    CUDA_CHECK(cudaMalloc(&dC_ref, sizeof(nv_bfloat16) * M * N));

    cout << "Data copy started" << endl;

    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, N * K * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));

    cout << "Data copy finished" << endl;

    cublasHandle_t err;
    CUBLAS_CHECK(cublasCreate(&err));

    float ms;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUBLAS_CHECK(cublas_row_major_at_bt(err, dA, dB, dC_ref, M, N, K));

    CUDA_CHECK(cudaEventRecord(start, 0));

    for (int i = 0; i < 10; i++)
    {
        CUBLAS_CHECK(cublas_row_major_at_bt(err, dA, dB, dC_ref, M, N, K));
    }

    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    ms /= 10.0;

    cout << "CUBLAS Time Elapsed: " << ms << "ms" << endl;
    printf("FLOPS: %.3f TFLOPS\n\n", 2.0 * N * M * K / (1e9) / ms );

    CUDA_CHECK(cudaMemcpy(hC_ref, dC_ref, sizeof(nv_bfloat16) * M * N, cudaMemcpyDeviceToHost));


    test_gemm_kernel(kernel_num, dA, dB, dC, M, N, K);
    CUDA_CHECK_LAST();   // 先单跑一次，尽早抓出 launch 配置错误

    CUDA_CHECK(cudaEventRecord(start, 0));

    for (int i = 0; i < 10; i++)
    {
        test_gemm_kernel(kernel_num, dA, dB, dC, M, N, K);
    }

    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));   // kernel 内部的异步错误在这里暴露
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    ms /= 10.0;

    cout << "Customized Kernel " << kernel_num << " Time Elapsed: " << ms << "ms" << endl;
    printf("FLOPS: %.3f TFLOPS\n\n", 2.0 * N * M * K / (1e9) / ms );

    CUDA_CHECK(cudaMemcpy(hC, dC, sizeof(nv_bfloat16) * M * N, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaDeviceSynchronize());

    float error = 0.0;
    for (int i = 0; i < N * M; i++)
        error = max(error, fabs((float)hC_ref[i] - (float)hC[i]));

    printf("Max error is %.5f\n", error);
    

    CUBLAS_CHECK(cublasDestroy(err));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dC_ref));
    free(hA);
    free(hB);
    free(hC);
    free(hC_ref);

    return 0;
}