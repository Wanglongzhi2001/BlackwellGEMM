#include <cuda_bf16.h>
#include "common.h"

// 相比 00_gemm，性能收益纯粹来源于 128B swizzle tma
// #define TMA_BOX_INNER_DIM 64

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int MMA_K, int TMA_BOX_INNER_DIM>
__global__ void matmul_v1_kernel(
    const __grid_constant__ CUtensorMap tensor_map_a, // TODO: __grid_constant__ 告诉编译器这是常量，deepgemm 也是这么写的
    const __grid_constant__ CUtensorMap tensor_map_b,
    nv_bfloat16 *C_ptr,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int m_id = blockIdx.x;
    const int n_id = blockIdx.y;

	const int offset_m = m_id * BLOCK_M;
	const int offset_n = n_id * BLOCK_N;

    // 分配 smem
    extern __shared__ __align__(1024) char smem[];
    const int A_smem = static_cast<int>(__cvta_generic_to_shared(smem));
	const int B_smem = A_smem + BLOCK_M * BLOCK_K * sizeof(nv_bfloat16);

    // 初始化 barrier 和 tmem
    // TODO: 这个宏的作用
    #pragma nv_diag_suppress static_var_with_dynamic_init
	__shared__ uint64_t mbars[1]; // TODO: mbar 的类型确定
	__shared__ int tmem_addr[1];

    // TODO: 弄清楚 bar 的范式，还需要 cvta 成 int?
    const int mbar_addr = static_cast<int>(__cvta_generic_to_shared(mbars));

    if (warp_id == 0 && elect_sync()) {
        // TODO: 弄清楚 bar 的范式
        mbarrier_init(mbar_addr, 1);
        asm volatile("fence.mbarrier_init.release.cluster;");
    } else if (warp_id == 1) {
        const int addr = static_cast<int>(__cvta_generic_to_shared(tmem_addr));
        // 这里 BLOCK_N 是 tmem 的列数？ accum 是 [BLOCK_M, BLOCK_N]，正好 BLOCK_M = 128, 为 tmem 的行数
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(addr), "r"(BLOCK_N));
    }
    __syncthreads();

    const int taddr = tmem_addr[0];
    int phase = 0;

    // TODO: smem_desc 怎么定义
	constexpr uint32_t i_desc = (1U << 4U)
							| (1U << 7U)
							| (1U << 10U)
							| ((uint32_t)BLOCK_N >> 3U << 17U)
							| ((uint32_t)BLOCK_M >> 4U << 24U)
							;


    const int num_iters = K / BLOCK_K;
    for (int iter_k = 0; iter_k < num_iters; iter_k++) {
        // tma copy: gmem -> smem
        if (warp_id == 0 && elect_sync()) {
            for (int k = 0; k < BLOCK_K / TMA_BOX_INNER_DIM; k++) {
                const int offset_k = iter_k * BLOCK_K + k * TMA_BOX_INNER_DIM;
                // TODO: 为什么这里 TMA_BOX_INNER_DIM 为 8 时是 16，为 16 时是 32
                tma_2d_g2s(A_smem + k * BLOCK_M * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16), &tensor_map_a, offset_k, offset_m, mbar_addr);
                tma_2d_g2s(B_smem + k * BLOCK_N * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16), &tensor_map_b, offset_k, offset_n, mbar_addr);
            }

            // expected bytes
            constexpr int cp_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(nv_bfloat16);
			asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
						:: "r"(mbar_addr), "r"(cp_size) : "memory");
        }
        
        // TODO: 弄清楚 barrier 范式
        mbarrier_wait(mbar_addr, phase);
        asm volatile("tcgen05.fence::after_thread_sync;");
        phase ^= 1;

        // mma
        if (warp_id == 0 && elect_sync()) {
            // 准备 smem desc
            auto make_desc = [](int addr, int height) -> uint64_t 
			{
				const int LBO = 1;
				const int SBO = 8 * 128;
				return desc_encode(addr) | (desc_encode(LBO) << 16ULL) | (desc_encode(SBO) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
			};
            
            // 现在一个 block_k 有 4 个 box，1 个 box 有 4 个 mma_k
            // 先算第一个 box
            {
                tcgen05_mma_f16(taddr, make_desc(A_smem, BLOCK_M), make_desc(B_smem, BLOCK_N), i_desc, iter_k);
                for (int k = 1; k < TMA_BOX_INNER_DIM / MMA_K; k++) {
                    uint64_t a_desc = make_desc(A_smem + k * MMA_K * sizeof(nv_bfloat16), BLOCK_M);
                    uint64_t b_desc = make_desc(B_smem + k * MMA_K * sizeof(nv_bfloat16), BLOCK_N);
                    tcgen05_mma_f16(taddr, a_desc, b_desc, i_desc, 1);
                }
            }

            // 剩下的 box
            for (int k1 = 1; k1 < BLOCK_K / TMA_BOX_INNER_DIM; k1++) {
                for (int k2 = 0; k2 < TMA_BOX_INNER_DIM / MMA_K; k2++) {
                    uint64_t a_desc = make_desc(A_smem + k1 * BLOCK_M * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16) + k2 * MMA_K * sizeof(nv_bfloat16), BLOCK_M);
                    uint64_t b_desc = make_desc(B_smem + k1 * BLOCK_N * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16) + k2 * MMA_K * sizeof(nv_bfloat16), BLOCK_N);
				    tcgen05_mma_f16(taddr, a_desc, b_desc, i_desc, 1);
                }
            }
            // mma barrier
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
						:: "r"(mbar_addr) : "memory");
        }
        mbarrier_wait(mbar_addr, phase);
		phase ^= 1;
    }
    // TODO: 这又是哪个 barrier
    asm volatile("tcgen05.fence::after_thread_sync;");

    // epilogue
    // 每个线程一次拿到 8 个结果数据，循环 BLOCK_N / 8 次
    for (int n = 0; n < BLOCK_N / 8; n++) 
	{
		float tmp[8];
        // 怎么看：(warp_id * 32) << 16 即 warp_id 为行号， + (n * 8) 即 n * 8 为列号
        // 公式： addr = tad(row_num * 32) << 16 + column_num
		const int addr = taddr + ((warp_id * 32) << 16) + (n * 8);
		asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
					: "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3]),
						"=f"(tmp[4]), "=f"(tmp[5]), "=f"(tmp[6]), "=f"(tmp[7])
					: "r"(addr));
		asm volatile("tcgen05.wait::ld.sync.aligned;");

		nv_bfloat162 out[4];
		for (int i = 0; i < 4; i++)
			out[i] = __float22bfloat162_rn({tmp[i * 2], tmp[i * 2 + 1]});

		nv_bfloat16 *out_ptr = C_ptr + (offset_m + tid) * N + (offset_n + n * 8);
		reinterpret_cast<int4 *>(out_ptr)[0] = reinterpret_cast<int4 *>(out)[0];
	}
	__syncthreads();
	
	if (warp_id == 0)
		asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(taddr), "r"(BLOCK_N));
}

void matmul_v1(const nv_bfloat16 *A_ptr, const nv_bfloat16 *B_ptr, nv_bfloat16 *C_ptr, int M, int N, int K) 
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 256;
    // TODO: tune?
    constexpr int BLOCK_K = 256;
    constexpr int MMA_K = 16;
    constexpr int TMA_BOX_INNER_DIM = 64;

    dim3 grid_size = dim3(M / BLOCK_M, N / BLOCK_N);
    dim3 block_size = 128;

	const int size_AB = (BLOCK_M + BLOCK_N) * BLOCK_K;
	int smem_size = size_AB * sizeof(nv_bfloat16);
    auto gemm_kernel_ptr = matmul_v1_kernel<BLOCK_M, BLOCK_N, BLOCK_K, MMA_K, TMA_BOX_INNER_DIM>;
    // 这个函数是声明这个 kernel 最多能用多少动态 smem，不是真的立即分配
    cudaFuncSetAttribute(gemm_kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    printf("smem_size: %d\n", smem_size);

    const auto tensor_map_a = make_tma_desc(A_ptr, M, K, BLOCK_M, TMA_BOX_INNER_DIM, CU_TENSOR_MAP_SWIZZLE_128B);
    const auto tensor_map_b = make_tma_desc(B_ptr, N, K, BLOCK_N, TMA_BOX_INNER_DIM, CU_TENSOR_MAP_SWIZZLE_128B);

    matmul_v1_kernel<BLOCK_M, BLOCK_N, BLOCK_K, MMA_K, TMA_BOX_INNER_DIM><<<grid_size, block_size, smem_size>>>(tensor_map_a, tensor_map_b, C_ptr, M, N, K);
}