#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "utils.h"

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int MMA_K>
__global__ void matmul_v1_kernel(
    const __grid_constant__ CUtensorMap tensor_map_a, // TODO: __grid_constant__ 告诉编译器这是常量，deepgemm 也是这么写的
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_sfa,
    const __grid_constant__ CUtensorMap tensor_map_sfb,
    nv_bfloat16 *C_ptr,
    int M, int N, int K, int SF_K
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int m_id = blockIdx.x;
    const int n_id = blockIdx.y;

	const int offset_m = m_id * BLOCK_M;
	const int offset_n = n_id * BLOCK_N;

    // Prefetch TMA descriptors at the very beginning
    if (warp_id == 0) {
        prefetch_tma_descriptor(&tensor_map_a);
        prefetch_tma_descriptor(&tensor_map_b);
        prefetch_tma_descriptor(&tensor_map_sfa);
        prefetch_tma_descriptor(&tensor_map_sfb);
    }

    // 分配 smem
    extern __shared__ __align__(1024) char smem[];
    const int A_smem = static_cast<int>(__cvta_generic_to_shared(smem));
	const int B_smem = A_smem + BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3);
    const int SF_A_smem = B_smem + BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3);
    const int SF_B_smem = SF_A_smem + BLOCK_M * SF_K * sizeof(__nv_fp8_e4m3);
    const int kNumAccumTmemCols = BLOCK_N;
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
    __shared__ uint64_t tma_mbars[1];
    __shared__ uint64_t mma_mbars[1];
	__shared__ int tmem_addr[1];

    const int tma_mbar_addr = static_cast<int>(__cvta_generic_to_shared(tma_mbars));
    const int mma_mbar_addr = static_cast<int>(__cvta_generic_to_shared(mma_mbars));

    if (warp_id == 1 && elect_sync()) {
        mbarrier_init(tma_mbar_addr, 1);
        mbarrier_init(mma_mbar_addr, 1); // commit 只 arrive 一次
        asm volatile("fence.mbarrier_init.release.cluster;");
    } else if (warp_id == 2) {
        const int addr = static_cast<int>(__cvta_generic_to_shared(tmem_addr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(addr), "r"(kNumTmemCols));
    }
    __syncthreads();

    const uint32_t acc_taddr = tmem_addr[0];
    const uint32_t sfa_taddr = tmem_addr[0] + kNumAccumTmemCols;
    const uint32_t sfb_taddr = sfa_taddr + kNumSFATmemCols;


    int tma_phase = 0, mma_phase = 0;
    for (int iter_k = 0; iter_k < K / BLOCK_K; iter_k++) {
        // tma copy
        if (warp_id == 0 && elect_sync()) {
            const int offset_k = iter_k * BLOCK_K;
            tma_2d_g2s(A_smem, &tensor_map_a, offset_k, offset_m, tma_mbar_addr);
            tma_2d_g2s(B_smem, &tensor_map_b, offset_k, offset_n, tma_mbar_addr);
            // 为什么是 4？因为 128 个 A/B 元素对应一个 sfa/sfb，而现在 sfa/sfb 的 TMA 一次 16 字节，而 A/B 一次 BLOCK_K=128，又 4 * BLOCK_K / 32 = 16,
            // 所以是 4 次 A/B 的 TMA 搬运再搬运一次 sfa/sfb.
            if (iter_k % 4 == 0) {
                const int offset_sf_k = iter_k * (BLOCK_K / 32);
                tma_2d_g2s(SF_A_smem, &tensor_map_sfa, offset_sf_k, offset_m, tma_mbar_addr);
                tma_2d_g2s(SF_B_smem, &tensor_map_sfb, offset_sf_k, offset_n, tma_mbar_addr);
            }
        }

        // expected bytes
        if (warp_id == 0 && elect_sync()) {
            constexpr int expect_size_ab = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(__nv_fp8_e4m3);
            const int expect_size_sfab = (iter_k % 4== 0) ? 2 * (BLOCK_M * 16) : 0;
            const int cp_size = expect_size_ab + expect_size_sfab;
            asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                        :: "r"(tma_mbar_addr), "r"(cp_size) : "memory");
        }


        mbarrier_wait(tma_mbar_addr, tma_phase);
        asm volatile("tcgen05.fence::after_thread_sync;");
        tma_phase ^= 1;

        // utccp transpose
        // 将 smem 的 layout 转成 utccp 需要的格式（https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-scale-factor-a-1x-dig）
        // 现在一个 block 128 个线程，sfa/sfb 是 [128, 16*4] 的 shape，一个线程处理一行 sfa/sfb
        if (iter_k % 4 == 0) {
            // 每行 scale 的连续四个 scale 放在一个寄存器里，一行共 16 字节所以需要四个寄存器
            uint32_t wa[4], wb[4];
            #pragma unroll
            // 这里的 4 就是一个 row 的每四个 scale
            for (int gg = 0; gg < 4; ++gg) {
                // 因为现在一行 saf/sfb 是 16*4 bit 对应 16 字节，所以是 16 * tid
                char* sfA_g = (char*)smem + (SF_A_smem - A_smem);
                char* sfB_g = sfA_g + (SF_B_smem - SF_A_smem);

                wa[gg] = *reinterpret_cast<uint32_t*>(sfA_g + 16 * tid + 4 * gg);
                wb[gg] = *reinterpret_cast<uint32_t*>(sfB_g + 16 * tid + 4 * gg);
            }
            __syncthreads();

            // 一个 utccp 的粒度（atom）内的 offset，
            const int off = 16 * (tid % 32) + 4 * (tid / 32);
            #pragma unroll
            // sfa/sfb 共 128 * 16 字节，而一个 utccp 是 512 字节，所以共有 4 个 utccp
            for (int gg = 0; gg < 4; ++gg) {
                char* sfA_g = (char*)smem + (SF_A_smem - A_smem);
                char* sfB_g = sfA_g + (SF_B_smem - SF_A_smem);
                // 一个 utccp 是 32 * 32 * 4 bit = 512 字节，所以是 512 * gg
                *reinterpret_cast<uint32_t*>(sfA_g + 512 * gg + off) = wa[gg];
                *reinterpret_cast<uint32_t*>(sfB_g + 512 * gg + off) = wb[gg];
            }

            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }

        // utccp
        if (warp_id == 0 && elect_sync()) {
            auto make_sf_smem_desc = [](int addr) -> uint64_t 
			{
                // 任意（填 16 → 编码后为 1）
				const int LBO = 16;
                // 8-bit 元素 → T = 128/8 = 16 字节，一个 atom 是 8 行 × 16 B；SBO = 跳到下一组 8 行
				const int SBO = 8 * 16;
                // swizzle: 0, chunk 是普通行主序，和 TMA 落地时的 SWIZZLE_NONE 一致
				return desc_encode(addr) | (desc_encode(LBO) << 16ULL) | (desc_encode(SBO) << 32ULL) | (1ULL << 46ULL);
			};
            
            const int g = iter_k % 4;
            // 注意这里是 SF_A_smem + 512 * g，随着 iter_k 变化选取的用的 smem 原地址变化这里也要变
            utccp_copy_4x32dp128bit_1cta(make_sf_smem_desc(SF_A_smem + 512 * g), sfa_taddr);
            utccp_copy_4x32dp128bit_1cta(make_sf_smem_desc(SF_B_smem + 512 * g), sfb_taddr);
        }

        auto make_ab_smem_desc = [&](int smem_addr) {
            return desc_encode(smem_addr)
                | (desc_encode(1)     << 16)   // LBO：swizzle 模式不用
                | (desc_encode(8*128) << 32)   // SBO = 8 行 × 128 B = 1024
                | (1ULL << 46)
                | (2ULL << 61);                // 128B swizzle
        };

        const uint32_t kIdescBase = (16u << 17) | (1u << 23) | (1u << 27);
        // umma
        if (warp_id == 0 && elect_sync()) {
            for (int k = 0; k < BLOCK_K / MMA_K; k++) {
                const uint32_t sfid = k % 4;
                const uint64_t a_desc = make_ab_smem_desc(A_smem + k * MMA_K * sizeof(__nv_fp8_e4m3));
                const uint64_t b_desc = make_ab_smem_desc(B_smem + k * MMA_K * sizeof(__nv_fp8_e4m3));
                const uint32_t idesc = kIdescBase | (sfid << 29) | (sfid << 4);
                const int enable_d = (iter_k == 0 && k == 0) ? 0 : 1;

                tcgen05_mma_mxfp8fp4(a_desc, b_desc, acc_taddr, idesc, sfa_taddr, sfb_taddr, enable_d);
            }
            tcgen05_commit(mma_mbar_addr);
        }
        // 等 mma 结束才能让下一轮 TMA 开始
        mbarrier_wait(mma_mbar_addr, mma_phase);
        mma_phase ^= 1;
    }
    
    asm volatile("tcgen05.fence::after_thread_sync;");
    nv_bfloat16 *c_row = C_ptr + (offset_m* N + offset_n) + tid * N;

    #pragma unroll
    for (int n = 0; n < BLOCK_N / 8; ++n) { //每次读 8 列
        float tmp[8];
        // 公式：addr = taddr + (row_num * 32) << 16 + column_num
        const uint32_t addr = acc_taddr + ((warp_id * 32) << 16) + n * 8;
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                       : "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3]),
                         "=f"(tmp[4]), "=f"(tmp[5]), "=f"(tmp[6]), "=f"(tmp[7])
                       : "r"(addr));
          asm volatile("tcgen05.wait::ld.sync.aligned;");   // ld 是异步的

          nv_bfloat162 out[4];
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            out[i] = __float22bfloat162_rn({tmp[2 * i], tmp[2 * i + 1]});
          }
          reinterpret_cast<int4 *>(c_row + n * 8)[0] = reinterpret_cast<int4 *>(out)[0]; // 8 个 bf16 = 16B
    }

    __syncthreads();
    if (warp_id == 2) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
            :: "r"(acc_taddr), "r"(kNumTmemCols));   // 必须和 alloc 的列数一致（256）
    }
}


void matmul_v1(const __nv_fp8_e4m3 *A_ptr, const uint8_t *sfA_ptr,
               const __nv_fp8_e4m3 *B_ptr, const uint8_t *sfB_ptr,
               __nv_bfloat16 *C_ptr, int M, int N, int K)
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 128;
    constexpr int BLOCK_K = 128; // 为了满足 128B swizzle
    const int SF_K = K / 32;
    constexpr int MMA_K = 32;

    // 构造 TMA box (A/B/sfa/sfb)
    const auto tensor_map_a = make_2d_tma_desc(A_ptr, M, K, BLOCK_M, BLOCK_K, CU_TENSOR_MAP_SWIZZLE_128B);
    const auto tensor_map_b = make_2d_tma_desc(B_ptr, N, K, BLOCK_N, BLOCK_K, CU_TENSOR_MAP_SWIZZLE_128B);
    const auto tensor_map_sfa = make_2d_tma_desc(sfA_ptr, M, SF_K, BLOCK_M, 16 /* TMA 最小 16 字节限制 */, CU_TENSOR_MAP_SWIZZLE_NONE);
    const auto tensor_map_sfb = make_2d_tma_desc(sfB_ptr, N, SF_K, BLOCK_N, 16 /* TMA 最小 16 字节限制 */, CU_TENSOR_MAP_SWIZZLE_NONE);

    // 定义 grid/block
    const int smem_size_AB = (BLOCK_M + BLOCK_N) * BLOCK_K;
    const int smem_size_sfab = (BLOCK_M + BLOCK_N) * SF_K;
    int smem_size = (smem_size_AB + smem_size_sfab) * sizeof(__nv_fp8_e4m3);
    auto gemm_kernel_ptr = matmul_v1_kernel<BLOCK_M, BLOCK_N, BLOCK_K, MMA_K>;
    // 这个函数是声明这个 kernel 最多能用多少动态 smem，不是真的立即分配
    cudaFuncSetAttribute(gemm_kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);

    dim3 grid_size = dim3(M / BLOCK_M, N / BLOCK_N);
    dim3 block_size = 128;

    // 启动 kernel
    gemm_kernel_ptr<<<grid_size, block_size, smem_size>>>(tensor_map_a, tensor_map_b, tensor_map_sfa, tensor_map_sfb, C_ptr, M, N, K, SF_K);

}