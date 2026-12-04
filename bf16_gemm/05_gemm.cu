#include <cuda_bf16.h>
#include "common.h"

// 相比 04_gemm.cu 改成 persist kernel + epilogue overlap

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int MMA_K, int TMA_BOX_INNER_DIM, int NUM_STAGES, int CTA_GROUP>
__global__ __cluster_dims__(CTA_GROUP, 1, 1) void matmul_v5_kernel(
    const __grid_constant__ CUtensorMap tensor_map_a, // TODO: __grid_constant__ 告诉编译器这是常量，deepgemm 也是这么写的
    const __grid_constant__ CUtensorMap tensor_map_b,
    nv_bfloat16 *C_ptr,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
	const int num_bids = gridDim.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    const int grid_m = M / BLOCK_M;
    const int grid_n = N / BLOCK_N;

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
    // [tma_bar,mma_bar,mainloop_bar,epilogue_bar]:[num_stage,num_stage, 2, 2]
    __shared__ uint64_t mbars[2 * NUM_STAGES + 4];
	__shared__ int tmem_addr[1];

    // TODO: 弄清楚 bar 的范式，还需要 cvta 成 int?
	const int tma_mbar_addr = static_cast<int>(__cvta_generic_to_shared(mbars));
	const int mma_mbar_addr = tma_mbar_addr + NUM_STAGES * 8;
    const int mainloop_mbar_addr = mma_mbar_addr + NUM_STAGES * 8;
    const int epilogue_mbar_addr = mainloop_mbar_addr + 2 * 8;

    if (warp_id == 0 && elect_sync()) {
        for (int stage = 0; stage < NUM_STAGES; stage++) {
            // 8 是 uint64 的 8 byte？
            mbarrier_init(tma_mbar_addr + stage * 8, CTA_GROUP);
            mbarrier_init(mma_mbar_addr + stage * 8, 1);
        }
        
        for (int i = 0; i < 2; i++) {
            mbarrier_init(mainloop_mbar_addr + i * 8, 1);
            mbarrier_init(epilogue_mbar_addr + i * 8, 4 * CTA_GROUP); // epilogue 有 4 个 warp，都往 CTA 0 打
        }
        asm volatile("fence.mbarrier_init.release.cluster;");
    } else if (warp_id == 1) {
        static_assert(BLOCK_N * 2 <= 512);
        const int addr = static_cast<int>(__cvta_generic_to_shared(tmem_addr));
		asm volatile("tcgen05.alloc.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;"
              :: "r"(addr), "r"(BLOCK_N * 2), "n"(CTA_GROUP));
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

    // TODO: smem_desc 怎么定义
	constexpr uint32_t i_desc = (1U << 4U)
							| (1U << 7U)
							| (1U << 10U)
							| ((uint32_t)BLOCK_N >> 3U << 17U)
							| ((uint32_t)MMA_M >> 4U << 24U)
							;

    auto load = [&](int tma_stage, int mma_phase, int iter_k, int bid_m, int bid_n) {
        mbarrier_wait(mma_mbar_addr + tma_stage * 8, mma_phase);


        const int cur_tmbar_addr = (tma_mbar_addr + tma_stage * 8) & 0xFEFFFFFF;
        const int A_smem = smem + tma_stage * (sa_size + sb_size);
        const int B_smem = A_smem + sa_size;

        const int off_m = bid_m * BLOCK_M;
        const int off_n = bid_n * BLOCK_N + cta_rank * (BLOCK_N / CTA_GROUP);
        for (int k = 0; k < BLOCK_K / TMA_BOX_INNER_DIM; k++) {
            const int off_k = iter_k * BLOCK_K + k * TMA_BOX_INNER_DIM;
            tma_2d_g2s_cluster<CTA_GROUP>(A_smem + k * BLOCK_M * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16), &tensor_map_a, off_k, off_m, cur_tmbar_addr);
            tma_2d_g2s_cluster<CTA_GROUP>(B_smem + k * (BLOCK_N / CTA_GROUP) * TMA_BOX_INNER_DIM * sizeof(nv_bfloat16), &tensor_map_b, off_k, off_n, cur_tmbar_addr);
        }
        // expected bytes
        constexpr int cp_size = sa_size + sb_size;
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                    :: "r"(cur_tmbar_addr), "r"(cp_size) : "memory");
    };

    auto compute = [&](int tma_stage, int tma_phase, int mainloop_stage, int enable_input_d) {


		mbarrier_wait(tma_mbar_addr + tma_stage * 8, tma_phase);
        asm volatile("tcgen05.fence::after_thread_sync;");

        const int A_smem = smem + tma_stage * (sa_size + sb_size);
        const int B_smem = A_smem + sa_size;




        auto make_desc = [](int addr) -> uint64_t 
        {
            const int SBO = 8 * 128;
            return desc_encode(addr) | (desc_encode(SBO) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
        };

        const int tmem = taddr + mainloop_stage * BLOCK_N;
        {
            tcgen05_mma_f16<CTA_GROUP>(tmem, make_desc(A_smem), make_desc(B_smem), i_desc, enable_input_d);
            for (int k = 1; k < TMA_BOX_INNER_DIM / MMA_K; k++) {
                uint64_t a_desc = make_desc(A_smem + k * MMA_K * sizeof(nv_bfloat16));
                uint64_t b_desc = make_desc(B_smem + k * MMA_K * sizeof(nv_bfloat16));
                tcgen05_mma_f16<CTA_GROUP>(tmem, a_desc, b_desc, i_desc, 1);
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
              :: "r"(mma_mbar_addr + tma_stage * 8), "h"(cta_mask), "n"(CTA_GROUP) : "memory");

    };

    auto epilogue = [&](int mainloop_stage, int bid_m, int bid_n) {
        const int epilogue_warp_id = warp_id % 4;
        const int epilogue_tid = epilogue_warp_id * 32 + lane_id;
        for (int n = 0; n < BLOCK_N / 8; n++) 
        {


            float tmp[8];
            // 怎么看：(warp_id * 32) << 16 即 warp_id 为行号， + (n * 8) 即 n * 8 为列号
            // 公式： addr = tad(row_num * 32) << 16 + column_num
            const int row = cta_rank * 128 + epilogue_warp_id * 32;
            const int col = mainloop_stage * BLOCK_N + n * 8;
            const int addr = taddr + (row << 16) + col;
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                        : "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3]),
                            "=f"(tmp[4]), "=f"(tmp[5]), "=f"(tmp[6]), "=f"(tmp[7])
                        : "r"(addr));
            asm volatile("tcgen05.wait::ld.sync.aligned;");

            nv_bfloat162 out[4];
            for (int i = 0; i < 4; i++)
                out[i] = __float22bfloat162_rn({tmp[i * 2], tmp[i * 2 + 1]});

            nv_bfloat16 *out_ptr = C_ptr + (bid_m * BLOCK_M + epilogue_tid) * N + (bid_n * BLOCK_N + n * 8);
            reinterpret_cast<int4 *>(out_ptr)[0] = reinterpret_cast<int4 *>(out)[0];
        }

    };


    struct TileCoord {
        int m;
        int n;
    };

    auto compute_bid = [&](int bid) -> TileCoord
	{
		const int bid_m = bid / (CTA_GROUP * grid_n) * CTA_GROUP + (bid % CTA_GROUP);
		const int bid_n = (bid / CTA_GROUP) % grid_n; 
		return {bid_m, bid_n};
	};
	const int num_tile = grid_m * grid_n;
	const int num_iters = K / BLOCK_K;
	if (warp_id == 0 and elect_sync()) {
        int tma_stage = 0, mma_phase = 1;
        for (int cur_bid = bid; cur_bid < num_tile; cur_bid += num_bids) {
            auto [bid_m, bid_n] = compute_bid(cur_bid);
            for (int iter_k = 0; iter_k < num_iters; iter_k++) {
                load(tma_stage, mma_phase, iter_k, bid_m, bid_n);
                tma_stage = (tma_stage + 1) % NUM_STAGES;
                if(tma_stage == 0) mma_phase ^= 1;
            }
        }
    }
    else if (cta_rank == 0 and warp_id == 1 and elect_sync()) {
        int tma_stage = 0, tma_phase = 0;
        int mainloop_stage = 0, epilogue_phase = 1;

        for (int cur_bid = bid; cur_bid < num_tile; cur_bid += num_bids) {
            mbarrier_wait(epilogue_mbar_addr + mainloop_stage * 8, epilogue_phase);

            for (int iter_k = 0; iter_k < num_iters; iter_k++) {
                compute(tma_stage, tma_phase, mainloop_stage, iter_k);
                tma_stage = (tma_stage + 1) % NUM_STAGES;
                if(tma_stage == 0) tma_phase ^= 1;
            }

            constexpr int16_t cta_mask = (1 << CTA_GROUP) - 1;        
			asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
              :: "r"(mainloop_mbar_addr + mainloop_stage * 8), "h"(cta_mask), "n"(CTA_GROUP) : "memory");

            mainloop_stage = (mainloop_stage + 1) % 2;
            if (mainloop_stage == 0) epilogue_phase ^= 1;
        }
    }
    else if (warp_id >= 2) {
        int mainloop_stage = 0, mainloop_phase = 0;
        for (int cur_bid = bid; cur_bid < num_tile; cur_bid += num_bids) {
            mbarrier_wait(mainloop_mbar_addr + mainloop_stage * 8, mainloop_phase);
            //todo: 列举下所有的 fence，确认下时机
            asm volatile("tcgen05.fence::after_thread_sync;");

            auto [bid_m, bid_n] = compute_bid(cur_bid);
            epilogue(mainloop_stage, bid_m, bid_n);

            if (elect_sync())
            {
                const int mbar_addr = (epilogue_mbar_addr + mainloop_stage * 8) & 0xFEFFFFFF;
                mbarrier_arrive(mbar_addr);
            }	

            mainloop_stage = (mainloop_stage + 1) % 2;
            if(mainloop_stage == 0) mainloop_phase ^= 1;
        }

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
	if (warp_id == 0)
        tcgen05_dealloc<CTA_GROUP>(taddr, BLOCK_N * 2);
}

void matmul_v5(const nv_bfloat16 *A_ptr, const nv_bfloat16 *B_ptr, nv_bfloat16 *C_ptr, int M, int N, int K) 
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 256;
    constexpr int BLOCK_K = 64;
    constexpr int MMA_K = 16;

    constexpr int TMA_BOX_INNER_DIM = 64;
    // todo: tune
    constexpr int NUM_STAGES = 6;
    constexpr int CTA_GROUP = 2;

    dim3 grid_size = 148;
    dim3 block_size = NUM_STAGES * 32;

	const int size_AB = (BLOCK_M + BLOCK_N / CTA_GROUP) * BLOCK_K;
	int smem_size = NUM_STAGES * size_AB * sizeof(nv_bfloat16);
    auto gemm_kernel_ptr = matmul_v5_kernel<BLOCK_M, BLOCK_N, BLOCK_K, MMA_K, TMA_BOX_INNER_DIM, NUM_STAGES, CTA_GROUP>;
    // 这个函数是声明这个 kernel 最多能用多少动态 smem，不是真的立即分配
    cudaFuncSetAttribute(gemm_kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    printf("smem_size: %d\n", smem_size);

    const auto tensor_map_a = make_tma_desc(A_ptr, M, K, BLOCK_M, TMA_BOX_INNER_DIM, CU_TENSOR_MAP_SWIZZLE_128B);
    const auto tensor_map_b = make_tma_desc(B_ptr, N, K, BLOCK_N / CTA_GROUP, TMA_BOX_INNER_DIM, CU_TENSOR_MAP_SWIZZLE_128B);

    matmul_v5_kernel<BLOCK_M, BLOCK_N, BLOCK_K, MMA_K, TMA_BOX_INNER_DIM, NUM_STAGES, CTA_GROUP><<<grid_size, block_size, smem_size>>>(tensor_map_a, tensor_map_b, C_ptr, M, N, K);
}