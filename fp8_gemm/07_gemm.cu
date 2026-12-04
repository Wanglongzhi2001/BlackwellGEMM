#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "utils.h"

// warp_specialization + persist kernel + 2-cta umma

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int MMA_K, int NUM_STAGES, int CTA_GROUP>
__global__ __cluster_dims__(CTA_GROUP, 1, 1) void matmul_v7_kernel( // 别忘了加上 __cluster_dims__(CTA_GROUP, 1, 1)
    const __grid_constant__ CUtensorMap tensor_map_a, // TODO: __grid_constant__ 告诉编译器这是常量，deepgemm 也是这么写的
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_sfa,
    const __grid_constant__ CUtensorMap tensor_map_sfb,
    nv_bfloat16 *C_ptr,
    int M, int N, int K, int SF_K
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

    // Prefetch TMA descriptors at the very beginning
    if (warp_id == 0) {
        prefetch_tma_descriptor(&tensor_map_a);
        prefetch_tma_descriptor(&tensor_map_b);
        prefetch_tma_descriptor(&tensor_map_sfa);
        prefetch_tma_descriptor(&tensor_map_sfb);
    }

    // 分配 smem
    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));

    const int sa_size = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3);
    const int sb_size = BLOCK_N / CTA_GROUP * BLOCK_K * sizeof(__nv_fp8_e4m3);
    const int sfa_size = BLOCK_M * SF_K * sizeof(__nv_fp8_e4m3);
    const int sfb_size = BLOCK_N / CTA_GROUP * SF_K * sizeof(__nv_fp8_e4m3);

    constexpr uint32_t kNumAccumStages = 2;
    const int kNumAccumTmemCols = kNumAccumStages * BLOCK_N;
    // 注意这里 kNumSFATmemCols 和 kNumSFBTmemCols 的算法不能直接按照行全部放到 TMEM 的行，列放在 TMEM 的列的简单算法算了
    // 因为现在要满足 UTCCP 的格式放。
    // kNumSFATmemCols 计算：因为现在用的是 tcgen05.cp.cta_group::1.32x128b.warpx4 指令，一次搬运 128 lane x 4 列 到 TMEM
    // 现在 BLOCK_M 已经是 128 了，就对应了 128 lane，一个 BLOCK_K 的 A 元素对应 BLOCK_K / 32 的 sfa 元素，又因为 TMEM 一个 word 32 bit, 能放四个 sfa
    // 所以这么多 sfa 元素对应 BLOCK_K / 32 / 4 = BLOCK_K / 128  = 1 个 column，虽然 sfa 只需要这么多个 column 就能放得下，但是由于用的这个指令是一次四个 column（warpx4），所以要乘 4
    // 所以是 4 * (BLOCK_K / 128)
    constexpr uint32_t kNumSFATmemCols = 4 * (BLOCK_K / 128);
    constexpr uint32_t kNumSFBTmemCols = 4 * (BLOCK_K / 128);
    // TMEM 分配有对齐要求
    const int kNumTmemCols = get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();

    // 初始化 barrier
    __shared__ uint64_t tma_mbars[NUM_STAGES];
    __shared__ uint64_t mma_mbars[NUM_STAGES];
    __shared__ uint64_t mainloop_mbars[2];
    __shared__ uint64_t epilogue_mbars[2];

	__shared__ int tmem_addr[1];

    const int tma_mbar_addr = static_cast<int>(__cvta_generic_to_shared(tma_mbars));
    const int mma_mbar_addr = static_cast<int>(__cvta_generic_to_shared(mma_mbars));
    const int mainloop_mbar_addr = static_cast<int>(__cvta_generic_to_shared(mainloop_mbars));
    const int epilogue_mbar_addr = static_cast<int>(__cvta_generic_to_shared(epilogue_mbars));

    if (warp_id == 1 && elect_sync()) {
        for (int i = 0; i < 2; i ++) {
            mbarrier_init(mainloop_mbar_addr + i * 8, 1);
            // TODO: check 这里的 4 * CTA_GROUP 对不？
            mbarrier_init(epilogue_mbar_addr + i * 8, 4 * CTA_GROUP);
        }

        for (int i = 0; i < NUM_STAGES; i++) {
            mbarrier_init(tma_mbar_addr + i * 8, CTA_GROUP);
            mbarrier_init(mma_mbar_addr + i * 8, 1); // commit 只 arrive 一次
        }

        asm volatile("fence.mbarrier_init.release.cluster;");
    } else if (warp_id == 2) {
        const int addr = static_cast<int>(__cvta_generic_to_shared(tmem_addr));
        // TODO：学习 2-cta tmem
        asm volatile("tcgen05.alloc.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;"
             :: "r"(addr), "r"(kNumTmemCols), "n"(CTA_GROUP));
    }

    if constexpr (CTA_GROUP > 1) {
        asm volatile("barrier.cluster.arrive.release.aligned;");
   		asm volatile("barrier.cluster.wait.acquire.aligned;");
    } else {
        __syncthreads();
    }

    const uint32_t acc_taddr = tmem_addr[0];
    const uint32_t sfa_taddr = tmem_addr[0] + kNumAccumTmemCols;
    const uint32_t sfb_taddr = sfa_taddr + kNumSFATmemCols;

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

    if (warp_id == 0 && elect_sync()) { // tma
        int tma_stage = 0, mma_phase = 1;
        for (int cur_bid = bid; cur_bid < num_tile; cur_bid += num_bids) {
            auto [bid_m, bid_n] = compute_bid(cur_bid);
            for (int iter_k = 0; iter_k < num_iters; iter_k++) {
                mbarrier_wait(mma_mbar_addr + tma_stage * 8, mma_phase);

                // TODO：check 这里写对了吗，0xFEFFFFFF 又是什么意思
                const int cur_tmbar_addr = (tma_mbar_addr + tma_stage * 8) & 0xFEFFFFFF;
                const int A_smem = smem + tma_stage * (sa_size + sb_size + sfa_size + sfb_size);
                const int B_smem = A_smem + sa_size;
                const int SF_A_smem = B_smem + sb_size;
                const int SF_B_smem = SF_A_smem + sfa_size;
                
                const int off_m = bid_m * BLOCK_M;
                const int off_n = bid_n * BLOCK_N + cta_rank * (BLOCK_N / CTA_GROUP);
                const int off_k = iter_k * BLOCK_K;
                tma_2d_g2s(A_smem, &tensor_map_a, off_k, off_m, tma_mbar_addr);
                tma_2d_g2s(B_smem, &tensor_map_b, off_k, off_n, tma_mbar_addr);
                if (iter_k % 4 == 0) {
                    const int offset_k = iter_k * (BLOCK_K / 32);
                    tma_2d_g2s(SF_A_smem, &tensor_map_sfa, offset_k, off_m, tma_mbar_addr);
                    tma_2d_g2s(SF_B_smem, &tensor_map_sfb, offset_k, off_n, tma_mbar_addr);
                }
                
                // expect size
                constexpr int expect_size_ab = sa_size + sb_size;
                const int expect_size_sfab = (iter_k % 4== 0) ? (sfa_size + sfb_size) : 0;
                const int cp_size = expect_size_ab + expect_size_sfab;
                asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                            :: "r"(cur_tmbar_addr), "r"(cp_size) : "memory");
            }
        }
    } else if (warp_id == 1 && elect_sync()) { // mma

    } else if (warp_id >= 2) { // epilogue

    }
}


void matmul_v7(const __nv_fp8_e4m3 *A_ptr, const uint8_t *sfA_ptr,
               const __nv_fp8_e4m3 *B_ptr, const uint8_t *sfB_ptr,
               __nv_bfloat16 *C_ptr, int M, int N, int K)
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 128;
    constexpr int BLOCK_K = 128; // 为了满足 128B swizzle
    const int SF_K = K / 32;
    constexpr int MMA_K = 32;

    // todo: tune
    constexpr int NUM_STAGES = 4;
    constexpr int CTA_GROUP = 1;

    // persist kernel
    dim3 grid_size = 148;
    dim3 block_size = NUM_STAGES * 32;
    
    // 构造 TMA box (A/B/sfa/sfb)
    const auto tensor_map_a = make_2d_tma_desc(A_ptr, M, K, BLOCK_M, BLOCK_K, CU_TENSOR_MAP_SWIZZLE_128B);
    const auto tensor_map_b = make_2d_tma_desc(B_ptr, N, K, BLOCK_N / CTA_GROUP, BLOCK_K, CU_TENSOR_MAP_SWIZZLE_128B); // 注意 pair-umma 的话 TMA 这里也需要除 CTA_GROUP
    const auto tensor_map_sfa = make_2d_tma_desc(sfA_ptr, M, SF_K, BLOCK_M, 16 /* TMA 最小 16 字节限制 */, CU_TENSOR_MAP_SWIZZLE_NONE);
    const auto tensor_map_sfb = make_2d_tma_desc(sfB_ptr, N, SF_K, BLOCK_N, 16 /* TMA 最小 16 字节限制 */, CU_TENSOR_MAP_SWIZZLE_NONE);

    // 定义 grid/block
    const int smem_size_AB = (BLOCK_M + BLOCK_N / CTA_GROUP) * BLOCK_K;
    const int smem_size_sfab = (BLOCK_M + BLOCK_N / CTA_GROUP) * SF_K;
    int smem_size = (smem_size_AB + smem_size_sfab) * NUM_STAGES * sizeof(__nv_fp8_e4m3);
    auto gemm_kernel_ptr = matmul_v7_kernel<BLOCK_M, BLOCK_N, BLOCK_K, MMA_K, NUM_STAGES, CTA_GROUP>;
    
    // 这个函数是声明这个 kernel 最多能用多少动态 smem，不是真的立即分配
    cudaFuncSetAttribute(gemm_kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);

    // 启动 kernel
    gemm_kernel_ptr<<<grid_size, block_size, smem_size>>>(tensor_map_a, tensor_map_b, tensor_map_sfa, tensor_map_sfb, C_ptr, M, N, K, SF_K);

}