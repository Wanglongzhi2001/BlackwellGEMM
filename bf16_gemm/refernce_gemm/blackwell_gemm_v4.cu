#include <cuda_bf16.h>
#include "common.h"

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int MMA_K, int NUM_STAGES, int CTA_GROUP, int TB_SIZE>
__global__ __cluster_dims__(CTA_GROUP, 1, 1) __launch_bounds__(TB_SIZE) void matmul_v4_kernel(
	const __grid_constant__ CUtensorMap A_tmap,
	const __grid_constant__ CUtensorMap B_tmap,
	nv_bfloat16 *C_ptr, 
	int M, int N, int K) 
{
	const int tid = threadIdx.x;
	const int bid = blockIdx.x;

	const int warp_id = tid / WARP_SIZE;
	

	
	const int grid_n = N / BLOCK_N;
	
	
	const int bid_m = bid / (CTA_GROUP * grid_n) * CTA_GROUP + (bid % CTA_GROUP);
	const int bid_n = (bid / CTA_GROUP) % grid_n; 
	
	const int off_m = bid_m * BLOCK_M;
	const int off_n = bid_n * BLOCK_N;

	int cta_rank; 
	asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

	
	extern __shared__ __align__(1024) char smem_ptr[];
	const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));

	const int sa_size = BLOCK_M * BLOCK_K * sizeof(nv_bfloat16);
	const int sb_size = BLOCK_N / CTA_GROUP * BLOCK_K * sizeof(nv_bfloat16);
	
	

	
	
	#pragma nv_diag_suppress static_var_with_dynamic_init
	__shared__ uint64_t mbars[2 * NUM_STAGES + 1];
	__shared__ int tmem_addr[1];  

	const int tma_mbar_addr = static_cast<int>(__cvta_generic_to_shared(mbars));
	const int mma_mbar_addr = tma_mbar_addr + NUM_STAGES * 8;
	const int mainloop_mbar_addr = mma_mbar_addr + NUM_STAGES * 8;

	if (warp_id == 0 && elect_sync()) 
	{
		for (int i = 0; i < NUM_STAGES; i++) 
		{
			mbarrier_init(tma_mbar_addr + i * 8, CTA_GROUP);
			mbarrier_init(mma_mbar_addr + i * 8, 1);
		}
		mbarrier_init(mainloop_mbar_addr, 1);

		asm volatile("fence.mbarrier_init.release.cluster;");  
	}
	else if (warp_id == 1) 
	{
		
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


	
	constexpr uint32_t i_desc = (1U << 4U)   
							| (1U << 7U)   
							| (1U << 10U)  
							| ((uint32_t)BLOCK_N >> 3U << 17U)   
							| ((uint32_t)MMA_M >> 4U << 24U);  
	
	auto load = [&](int iter_k)
	{
		const int stage_id = iter_k % NUM_STAGES;
		mbarrier_wait(mma_mbar_addr + stage_id * 8, phase ^ 1); 
		if (stage_id == NUM_STAGES - 1) phase ^= 1;
		// cluster 下两个 CTA 需要往同一个 CTA（CTA 0) arrive，因为 umma 发射只在 CTA0 发射，等的是 CTA0 的 barrier
		// 这里  & 0xFEFFFFFF 是为了把第 24 位消掉, cta0 和 cta1 __cvta_generic_to_shared 返回的地址不一样，分别是 0x00000400 和 0x01000400
		// & 0xFEFFFFFF 之后 cta0 和 cta1 的 tmbar_addr 就一样了
		const int cur_tmbar_addr = (tma_mbar_addr + stage_id * 8) & 0xFEFFFFFF;
		const int A_smem = smem + stage_id * (sa_size + sb_size); 
		const int B_smem = A_smem + sa_size;

		
		for (int k = 0; k < BLOCK_K / 64; k++) 
		{
			const int off_k = iter_k * BLOCK_K + k * 64;
			tma_2d_g2s_cluster<CTA_GROUP>(A_smem + k * BLOCK_M * 128, &A_tmap, off_k, off_m, cur_tmbar_addr);
			tma_2d_g2s_cluster<CTA_GROUP>(B_smem + k * (BLOCK_N / CTA_GROUP) * 128, &B_tmap, off_k, off_n + cta_rank * (BLOCK_N / CTA_GROUP), cur_tmbar_addr);
		}
		constexpr int cp_size = sa_size + sb_size;
		asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
					:: "r"(cur_tmbar_addr), "r"(cp_size) : "memory");

	};

	auto compute = [&](int iter_k)
	{
		const int stage_id = iter_k % NUM_STAGES;
		
		mbarrier_wait(tma_mbar_addr + stage_id * 8, phase);
		asm volatile("tcgen05.fence::after_thread_sync;"); 

		if (stage_id == NUM_STAGES - 1) phase ^= 1;  

		const int A_smem = smem + stage_id * (sa_size + sb_size); 
		const int B_smem = A_smem + sa_size;
		
		
		
		
		auto make_desc = [](int addr) -> uint64_t 
		{
			const int SBO = 8 * 128;
			return desc_encode(addr) | (desc_encode(SBO) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
		};

		
		{
			tcgen05_mma_f16<CTA_GROUP>(taddr, make_desc(A_smem), make_desc(B_smem), i_desc, iter_k);
			for (int k2 = 1; k2 < 64 / MMA_K; k2++) 
			{
				uint64_t a_desc = make_desc(A_smem + k2 * 32);
				uint64_t b_desc = make_desc(B_smem + k2 * 32);
				tcgen05_mma_f16<CTA_GROUP>(taddr, a_desc, b_desc, i_desc, 1);
			}
		}
		
		
		for (int k1 = 1; k1 < BLOCK_K / 64; k1++)
			for (int k2 = 0; k2 < 64 / MMA_K; k2++) 
			{
				uint64_t a_desc = make_desc(A_smem + k1 * BLOCK_M * 128 + k2 * 32);
				uint64_t b_desc = make_desc(B_smem + k1 * (BLOCK_N / CTA_GROUP) * 128 + k2 * 32);
				tcgen05_mma_f16<CTA_GROUP>(taddr, a_desc, b_desc, i_desc, 1);
			}
		constexpr int16_t cta_mask = (1 << CTA_GROUP) - 1;
		asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
              :: "r"(mma_mbar_addr + stage_id * 8), "h"(cta_mask), "n"(CTA_GROUP) : "memory");
		
		
		
	};


	const int num_iters = K / BLOCK_K;

	if(warp_id == 0 and elect_sync())
	{
		for (int i = 0; i < num_iters; i ++)
			load(i); 
	}
	else if (cta_rank == 0 and warp_id == 1 and elect_sync())
	{
		for (int i = 0; i < num_iters; i ++)
			compute(i); 
		
		constexpr int16_t cta_mask = (1 << CTA_GROUP) - 1;
		asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
              :: "r"(mainloop_mbar_addr), "h"(cta_mask), "n"(CTA_GROUP) : "memory");

	}

	__syncthreads();
	mbarrier_wait(mainloop_mbar_addr, 0);

	
	asm volatile("tcgen05.fence::after_thread_sync;");

	
	
	for (int n = 0; n < BLOCK_N / 8; n++) 
	{
		
		
		float tmp[8];
		const int addr = taddr + ((cta_rank * 128 + warp_id * 32) << 16) + (n * 8);
		asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
					:  "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3]),
					   "=f"(tmp[4]), "=f"(tmp[5]), "=f"(tmp[6]), "=f"(tmp[7])
					: "r"(addr));
		asm volatile("tcgen05.wait::ld.sync.aligned;");

		nv_bfloat162 out[4];
		for (int i = 0; i < 4; i++)
			out[i] = __float22bfloat162_rn({tmp[i * 2], tmp[i * 2 + 1]});

		
		nv_bfloat16 *out_ptr = C_ptr + (off_m + tid) * N + (off_n + n * 8);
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
	CUtensorMap A_tmap, B_tmap;
	constexpr int BLOCK_M = 128;
	constexpr int BLOCK_N = 256, BLOCK_K = 64; 
	constexpr int TB_SIZE = 4 * WARP_SIZE;
	constexpr int MMA_K = 16;
	constexpr int NUM_STAGES = 6;
	constexpr int CTA_GROUP = 2;

	init_tmap_2d_simple(&A_tmap, A_ptr, M, K, BLOCK_M, 64, CU_TENSOR_MAP_SWIZZLE_128B);
	init_tmap_2d_simple(&B_tmap, B_ptr, N, K, BLOCK_N / CTA_GROUP, 64, CU_TENSOR_MAP_SWIZZLE_128B);

	int grid = (M / BLOCK_M) * (N / BLOCK_N);
	int size_AB = (BLOCK_M + BLOCK_N/CTA_GROUP) * BLOCK_K * NUM_STAGES;  
	int smem_size = size_AB * sizeof(nv_bfloat16);

	auto this_kernel = matmul_v4_kernel<BLOCK_M, BLOCK_N, BLOCK_K, MMA_K, NUM_STAGES, CTA_GROUP, TB_SIZE>;
	if (smem_size > 48 * 1024)
		cudaFuncSetAttribute(this_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);

	this_kernel<<<grid, TB_SIZE, smem_size>>>(A_tmap, B_tmap, C_ptr, M, N, K);
}
