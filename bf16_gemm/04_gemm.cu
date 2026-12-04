#include <cuda_bf16.h>
#include "common.h"

// 相比 03_gemm.cu 改成 2-cta umma

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int MMA_K, int TMA_BOX_INNER_DIM, int NUM_STAGES, int CTA_GROUP>
__global__ __cluster_dims__(CTA_GROUP, 1, 1) void matmul_v4_kernel(
    const __grid_constant__ CUtensorMap tensor_map_a, // TODO: __grid_constant__ 告诉编译器这是常量，deepgemm 也是这么写的
    const __grid_constant__ CUtensorMap tensor_map_b,
    nv_bfloat16 *C_ptr,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;

    const int bid_in_cluster = (blockIdx.x % CTA_GROUP);
    const int m_id = blockIdx.x;
    // 注意：不需要除 CTA_GROUP，因为 cluster 是在 M 维度切分的，cluster 内两个 CTA 的 N 维度是一致的
    const int n_id = blockIdx.y;

	const int offset_m = m_id * BLOCK_M;
	const int offset_n = n_id * BLOCK_N;

    int cta_rank; 
	asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // 分配 smem
	extern __shared__ __align__(1024) char smem_ptr[];
	const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));

    const int sa_size = BLOCK_M * BLOCK_K * sizeof(nv_bfloat16);
	const int sb_size = BLOCK_N / CTA_GROUP * BLOCK_K * sizeof(nv_bfloat16);

    // 初始化 barrier 和 tmem
    // TODO: 这个宏的作用
    #pragma nv_diag_suppress static_var_with_dynamic_init
	__shared__ uint64_t tma_mbars[NUM_STAGES]; // TODO: mbar 的类型确定
    __shared__ uint64_t mma_mbars[NUM_STAGES];
    __shared__ uint64_t mainloop_mbar[1];

	__shared__ int tmem_addr[1];

    // TODO: 弄清楚 bar 的范式，还需要 cvta 成 int?
	const int tma_mbar_addr = static_cast<int>(__cvta_generic_to_shared(tma_mbars));
	const int mma_mbar_addr = static_cast<int>(__cvta_generic_to_shared(mma_mbars));
	const int mainloop_mbar_addr = static_cast<int>(__cvta_generic_to_shared(mainloop_mbar));


    if (warp_id == 0 && elect_sync()) {
        mbarrier_init(mainloop_mbar_addr, 1);
        for (int stage = 0; stage < NUM_STAGES; stage++) {
            // 8 是 uint64 的 8 byte？
            mbarrier_init(tma_mbar_addr + stage * 8, CTA_GROUP);
            mbarrier_init(mma_mbar_addr + stage * 8, 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;");
    } else if (warp_id == 1) {
        const int addr = static_cast<int>(__cvta_generic_to_shared(tmem_addr));
		asm volatile("tcgen05.alloc.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;"
              :: "r"(addr), "r"(BLOCK_N), "n"(CTA_GROUP));
    }

	if constexpr (CTA_GROUP > 1)
	{
		asm volatile("barrier.cluster.arrive.release.aligned;");
   		asm volatile("barrier.cluster.wait.acquire.aligned;");
	}
	else
	{
		__syncthreads();  
	}

    const int taddr = tmem_addr[0];
    constexpr int MMA_M = BLOCK_M * CTA_GROUP;
    int phase = 0;

    // TODO: smem_desc 怎么定义
	constexpr uint32_t i_desc = (1U << 4U)
							| (1U << 7U)
							| (1U << 10U)
							| ((uint32_t)BLOCK_N >> 3U << 17U)
							| ((uint32_t)MMA_M >> 4U << 24U)
							;

    auto load = [&](int iter_k) {
        const int stage_id = iter_k % NUM_STAGES;
        mbarrier_wait(mma_mbar_addr + stage_id * 8, phase ^ 1); 
		if (stage_id == NUM_STAGES - 1) phase ^= 1;

        const int cur_tmbar_addr = tma_mbar_addr + stage_id * 8 & 0xFEFFFFFF;
        const int A_smem = smem + stage_id * (sa_size + sb_size);
        const int B_smem = A_smem + sa_size;

        for (int k = 0; k < BLOCK_K / TMA_BOX_INNER_DIM; k++) {
            const int offset_k = iter_k * BLOCK_K + k * TMA_BOX_INNER_DIM;
            tma_2d_g2s_cluster<CTA_GROUP>(A_smem + k * BLOCK_M * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16), &tensor_map_a, offset_k, offset_m, cur_tmbar_addr);
            tma_2d_g2s_cluster<CTA_GROUP>(B_smem + k * (BLOCK_N / CTA_GROUP) * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16), &tensor_map_b, offset_k, offset_n + + cta_rank * (BLOCK_N / CTA_GROUP), cur_tmbar_addr);
        }
        // expected bytes
        constexpr int cp_size = sa_size + sb_size;
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                    :: "r"(cur_tmbar_addr), "r"(cp_size) : "memory");
    };

    auto compute = [&](int iter_k) {
        // wait tma done
        const int stage_id = iter_k % NUM_STAGES;
        const int cur_mma_mbar_addr = mma_mbar_addr + stage_id * 8;

		mbarrier_wait(tma_mbar_addr + stage_id * 8, phase);
        asm volatile("tcgen05.fence::after_thread_sync;");

        const int A_smem = smem + stage_id * (sa_size + sb_size);
        const int B_smem = A_smem + sa_size;

        if (stage_id == NUM_STAGES - 1) {
            phase ^= 1;
        }

        auto make_desc = [](int addr) -> uint64_t 
        {
            const int SBO = 8 * 128;
            return desc_encode(addr) | (desc_encode(SBO) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
        };

        {
            tcgen05_mma_f16<CTA_GROUP>(taddr, make_desc(A_smem), make_desc(B_smem), i_desc, iter_k);
            for (int k = 1; k < TMA_BOX_INNER_DIM / MMA_K; k++) {
                uint64_t a_desc = make_desc(A_smem + k * MMA_K * sizeof(nv_bfloat16));
                uint64_t b_desc = make_desc(B_smem + k * MMA_K * sizeof(nv_bfloat16));
                tcgen05_mma_f16<CTA_GROUP>(taddr, a_desc, b_desc, i_desc, 1);
            }
        }

        for (int k1 = 1; k1 < BLOCK_K / TMA_BOX_INNER_DIM; k1++) {
            for (int k2 = 0; k2 < TMA_BOX_INNER_DIM / MMA_K; k2++) {
                uint64_t a_desc = make_desc(A_smem + k1 * BLOCK_M * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16) + k2 * MMA_K * sizeof(nv_bfloat16));
                uint64_t b_desc = make_desc(B_smem + k1 * (BLOCK_N / CTA_GROUP) * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16) + k2 * MMA_K * sizeof(nv_bfloat16));
                tcgen05_mma_f16<CTA_GROUP>(taddr, a_desc, b_desc, i_desc, 1);
            }
        }
        constexpr int16_t cta_mask = (1 << CTA_GROUP) - 1;        
		asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
              :: "r"(mma_mbar_addr + stage_id * 8), "h"(cta_mask), "n"(CTA_GROUP) : "memory");

    };

    const int num_iters = K / BLOCK_K;
    if (warp_id == 0 && elect_sync()) {
        for (int i = 0; i < num_iters; i++) {
            load(i);
        }
    } else if (cta_rank == 0 && warp_id == 1 && elect_sync()) {
        for (int i = 0; i < num_iters; i++) {
            compute(i);
        }
        constexpr int16_t cta_mask = (1 << CTA_GROUP) - 1;
        // TODO: 弄清楚 bar 范式
		asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
              :: "r"(mainloop_mbar_addr), "h"(cta_mask), "n"(CTA_GROUP) : "memory");
    }

    // TODO：弄清楚什么时候 __syncthreads() 以及什么时候 fence
    __syncthreads();
	mbarrier_wait(mainloop_mbar_addr, 0);
	
	asm volatile("tcgen05.fence::after_thread_sync;");

    // epilogue
    // 每个线程一次拿到 8 个结果数据，循环 BLOCK_N / 8 次
    for (int n = 0; n < BLOCK_N / 8; n++) 
	{
		float tmp[8];
        // 怎么看：(warp_id * 32) << 16 即 warp_id 为行号， + (n * 8) 即 n * 8 为列号
        // 公式： addr = tad(row_num * 32) << 16 + column_num
		const int addr = taddr + ((cta_rank * 128 + warp_id * 32) << 16) + (n * 8);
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
    if constexpr (CTA_GROUP > 1)
	{
		asm volatile("barrier.cluster.arrive.release.aligned;");
		asm volatile("barrier.cluster.wait.acquire.aligned;");
	}
	if (warp_id == 0)
        tcgen05_dealloc<CTA_GROUP>(taddr, BLOCK_N);
}

void matmul_v4(const nv_bfloat16 *A_ptr, const nv_bfloat16 *B_ptr, nv_bfloat16 *C_ptr, int M, int N, int K) 
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 256;
    constexpr int BLOCK_K = 64;
    constexpr int MMA_K = 16;

    constexpr int TMA_BOX_INNER_DIM = 64;
    // todo: tune
    constexpr int NUM_STAGES = 6;
    constexpr int CTA_GROUP = 2;

    dim3 grid_size = dim3(M / BLOCK_M, N / BLOCK_N);
    dim3 block_size = 128;

	const int size_AB = (BLOCK_M + BLOCK_N / CTA_GROUP) * BLOCK_K;
	int smem_size = NUM_STAGES * size_AB * sizeof(nv_bfloat16);
    auto gemm_kernel_ptr = matmul_v4_kernel<BLOCK_M, BLOCK_N, BLOCK_K, MMA_K, TMA_BOX_INNER_DIM, NUM_STAGES, CTA_GROUP>;
    // 这个函数是声明这个 kernel 最多能用多少动态 smem，不是真的立即分配
    cudaFuncSetAttribute(gemm_kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    printf("smem_size: %d\n", smem_size);

    const auto tensor_map_a = make_tma_desc(A_ptr, M, K, BLOCK_M, TMA_BOX_INNER_DIM, CU_TENSOR_MAP_SWIZZLE_128B);
    const auto tensor_map_b = make_tma_desc(B_ptr, N, K, BLOCK_N / CTA_GROUP, TMA_BOX_INNER_DIM, CU_TENSOR_MAP_SWIZZLE_128B);

    matmul_v4_kernel<BLOCK_M, BLOCK_N, BLOCK_K, MMA_K, TMA_BOX_INNER_DIM, NUM_STAGES, CTA_GROUP><<<grid_size, block_size, smem_size>>>(tensor_map_a, tensor_map_b, C_ptr, M, N, K);
}