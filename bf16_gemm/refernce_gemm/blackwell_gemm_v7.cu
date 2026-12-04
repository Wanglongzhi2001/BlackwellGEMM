#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "common.h"

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int NUM_STAGES, int CTA_GROUP, int NUM_THREADS>
__global__ __cluster_dims__(CTA_GROUP, 1, 1) __launch_bounds__(NUM_THREADS, 1) void matmul_v7_kernel(
	const __grid_constant__ CUtensorMap A_tmap,
	const __grid_constant__ CUtensorMap B_tmap,
	const __grid_constant__ CUtensorMap C_tmap,
	int M, int N, int K)
{
	constexpr int WAVE_M = 128;
	constexpr int NUM_M_WAVES = BLOCK_M / WAVE_M;
	constexpr int LOAD_N = BLOCK_N / CTA_GROUP;
	constexpr int NUM_EPILOGUE_THREADS = 4 * WARP_SIZE;
	constexpr int SMEM_A_SIZE = BLOCK_M * BLOCK_K * sizeof(nv_bfloat16);
	constexpr int SMEM_B_SIZE = LOAD_N * BLOCK_K * sizeof(nv_bfloat16);
	constexpr int TMA_BYTES = SMEM_A_SIZE + SMEM_B_SIZE;
	constexpr int STORE_N = 64;
	constexpr int STORE_STAGE_SIZE = WAVE_M * 128;
	constexpr int NUM_STORE_STAGES = 2;
	constexpr int TMEM_COLS = NUM_M_WAVES * BLOCK_N;
	constexpr int OFF_A = NUM_STORE_STAGES * STORE_STAGE_SIZE;
	constexpr int OFF_B = OFF_A + NUM_STAGES * SMEM_A_SIZE;

	const int tid = threadIdx.x;
	const int bid = blockIdx.x;
	const int num_bids = gridDim.x; 
	const int warp_id = tid / WARP_SIZE;
	const int grid_m = cdiv(M, BLOCK_M), grid_n = cdiv(N, BLOCK_N);
	const int num_tiles = grid_m * grid_n;

	int cta_rank;
	asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));
	const bool is_leader = cta_rank == 0;

	extern __shared__ __align__(1024) char smem_ptr[];
	const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));

	#pragma nv_diag_suppress static_var_with_dynamic_init
	__shared__ uint64_t mbars[2 * NUM_STAGES + 2];
	__shared__ int tmem_addr[1];

	const int tma_bar_addr = static_cast<int>(__cvta_generic_to_shared(mbars));
	const int mma_bar_addr = tma_bar_addr + NUM_STAGES * 8;
	const int mainloop_bar_addr = mma_bar_addr + NUM_STAGES * 8;
	const int epilogue_bar_addr = mainloop_bar_addr + 8;

	if (warp_id == 0 && elect_sync())
	{
		for (int stage = 0; stage < NUM_STAGES; ++stage)
		{
			mbarrier_init(tma_bar_addr + stage * 8, CTA_GROUP);
			mbarrier_init(mma_bar_addr + stage * 8, 1);
		}
		mbarrier_init(mainloop_bar_addr, 1);
		mbarrier_init(epilogue_bar_addr, CTA_GROUP * NUM_EPILOGUE_THREADS);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	else if (warp_id == 1)
	{
		tcgen05_alloc<CTA_GROUP>(static_cast<int>(__cvta_generic_to_shared(tmem_addr)), TMEM_COLS);
	}
	if (warp_id == 4 && elect_sync())
	{
		asm volatile("prefetch.tensormap [%0];" :: "l"(&A_tmap));
		asm volatile("prefetch.tensormap [%0];" :: "l"(&B_tmap));
		asm volatile("prefetch.tensormap [%0];" :: "l"(&C_tmap));
	}

	asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
	asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
	const int tmem = tmem_addr[0];
	constexpr int MMA_M = WAVE_M * CTA_GROUP;
	constexpr uint32_t i_desc = (1U << 4U)
							  | (1U << 7U)
							  | (1U << 10U)
							  | (static_cast<uint32_t>(BLOCK_N) >> 3U << 17U)
							  | (static_cast<uint32_t>(MMA_M) >> 4U << 24U);
	const int num_k_iters = cdiv(K, BLOCK_K);


	struct TileCoord
	{
		int m;
		int n;
	};

	auto compute_bid = [&](int bid) -> TileCoord
	{
		constexpr int SWIZZLE_GROUP = 16;
		const int tiles_per_group = grid_n * SWIZZLE_GROUP;
		const int group_id = bid / tiles_per_group;
		const int first_m = group_id * SWIZZLE_GROUP;
		const int m_in_group = min(grid_m - first_m, SWIZZLE_GROUP);
		const int group_offset = bid % tiles_per_group;
		const int bid_m = first_m + group_offset % m_in_group;
		const int bid_n = group_offset / m_in_group;
		return {bid_m, bid_n};
	};

	auto load = [&](int stage, int mma_phase, int iter_k, int bid_m, int bid_n)
	{
		mbarrier_wait(mma_bar_addr + stage * 8, mma_phase);

		if (is_leader)
			mbarrier_arrive_expect_tx(tma_bar_addr + stage * 8, TMA_BYTES * CTA_GROUP);
		else
			mbarrier_arrive_cluster(tma_bar_addr + stage * 8, 0);

		int off_k = iter_k * BLOCK_K;
		int off_m = bid_m * BLOCK_M;
		int off_n = bid_n * BLOCK_N + cta_rank * LOAD_N;
		int bar_addr = (tma_bar_addr + stage * 8) & 0xFEFFFFFF;
		int A_smem = smem + OFF_A + stage * SMEM_A_SIZE;
		int B_smem = smem + OFF_B + stage * SMEM_B_SIZE;
		tma_2d_g2s_cluster<CTA_GROUP>(A_smem, &A_tmap, off_k, off_m, bar_addr);
		tma_2d_g2s_cluster<CTA_GROUP>(B_smem, &B_tmap, off_k, off_n, bar_addr);
	};


	if (warp_id == 4 && elect_sync())
	{

		int stage = 0;
		int mma_phase = 1;

		for(int cur_bid = bid; cur_bid < num_tiles; cur_bid += num_bids)
		{
			auto [bid_m, bid_n] = compute_bid(cur_bid);
			for (int iter_k = 0; iter_k < num_k_iters; ++iter_k)
			{
				load(stage, mma_phase, iter_k, bid_m, bid_n);

				stage = (stage + 1) % NUM_STAGES;
				if (stage == 0) mma_phase ^= 1;
			}
		}
	}
	else if (warp_id == 5 && is_leader)
	{
		auto make_desc = [](int addr) -> uint64_t
		{
			constexpr int SBO = 8 * BLOCK_K * sizeof(nv_bfloat16);
			return desc_encode(addr)
				 | (desc_encode(SBO) << 32ULL)
				 | (1ULL << 46ULL)
				 | (2ULL << 61ULL);
		};

		auto compute = [&](int stage, int tma_phase, int iter_k)
		{
			mbarrier_wait(tma_bar_addr + stage * 8, tma_phase);
			asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

			if (elect_sync())
			{
				#pragma unroll
				for (int k = 0; k < BLOCK_K / 16; ++k)
				{
					uint64_t B_desc = make_desc(smem + OFF_B + stage * SMEM_B_SIZE + k * 32);
					#pragma unroll
					for (int wave = 0; wave < NUM_M_WAVES; ++wave)
					{
						uint64_t A_desc = make_desc(smem + OFF_A + stage * SMEM_A_SIZE
												  + wave * WAVE_M * BLOCK_K * sizeof(nv_bfloat16) + k * 32);
						int accum = iter_k > 0 || k > 0;
						tcgen05_mma_f16<CTA_GROUP>(tmem + wave * BLOCK_N, A_desc, B_desc, i_desc, accum);
					}
				}

				tcgen05_commit_mcast<CTA_GROUP>(mma_bar_addr + stage * 8, 0x3);
				if (iter_k == num_k_iters - 1)
					tcgen05_commit_mcast<CTA_GROUP>(mainloop_bar_addr, 0x3);

			}

		};

		int stage = 0;
		int tma_phase = 0;
		int epilogue_phase = 1;
		for(int cur_bid = bid; cur_bid < num_tiles; cur_bid += num_bids)
		{
			mbarrier_wait(epilogue_bar_addr, epilogue_phase);
			asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

			for (int iter_k = 0; iter_k < num_k_iters; ++iter_k)
			{
				compute(stage, tma_phase, iter_k);

				stage = (stage + 1) % NUM_STAGES;
				if (stage == 0) tma_phase ^= 1;
			}
			epilogue_phase ^= 1;
		}

		if (num_tiles > 0)
			mbarrier_wait(epilogue_bar_addr, epilogue_phase);
	}
	else if (warp_id < 4)
	{
		
		int mainloop_phase = 0;
		int store_stage = 0;
		int epilogue_tid = threadIdx.x;
		int epilogue_warp = epilogue_tid / WARP_SIZE;
		auto epilogue_sync = []()
		{
			asm volatile("bar.sync %0, %1;":: "r"(1), "r"(NUM_EPILOGUE_THREADS) : "memory");
		};

		auto epilogue = [&](int bid_m, int bid_n)
		{
			#pragma unroll
			for (int wave = 0; wave < NUM_M_WAVES; ++wave)
			{
				#pragma unroll
				for (int n = 0; n < BLOCK_N / STORE_N; ++n)
				{
					if (epilogue_warp == 0 && elect_sync())
						asm volatile("cp.async.bulk.wait_group 1;" ::: "memory");
					epilogue_sync();

					int C_smem = smem + store_stage * STORE_STAGE_SIZE;
					#pragma unroll
					for (int i = 0; i < STORE_N / 16; ++i)
					{
						float tmp[16];
						int row = cta_rank * WAVE_M + epilogue_warp * WARP_SIZE;
						int col = wave * BLOCK_N + n * STORE_N + i * 16;
						int addr = tmem + (row << 16) + col;
						asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
									 "{%0, %1, %2, %3, %4, %5, %6, %7, "
									 "%8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
									 : "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3]),
									   "=f"(tmp[4]), "=f"(tmp[5]), "=f"(tmp[6]), "=f"(tmp[7]),
									   "=f"(tmp[8]), "=f"(tmp[9]), "=f"(tmp[10]), "=f"(tmp[11]),
									   "=f"(tmp[12]), "=f"(tmp[13]), "=f"(tmp[14]), "=f"(tmp[15])
									 : "r"(addr));
						asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");

						nv_bfloat162 out[8];
						#pragma unroll
						for (int j = 0; j < 8; ++j)
							out[j] = __float22bfloat162_rn({tmp[j * 2], tmp[j * 2 + 1]});

						int swizzled_col0 = (i * 2) ^ (epilogue_tid % 8);
						int smem_out0 = C_smem + epilogue_tid * 128 + swizzled_col0 * 16;
						asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
									 :: "r"(smem_out0),
										"r"(reinterpret_cast<uint32_t *>(out)[0]),
										"r"(reinterpret_cast<uint32_t *>(out)[1]),
										"r"(reinterpret_cast<uint32_t *>(out)[2]),
										"r"(reinterpret_cast<uint32_t *>(out)[3]) : "memory");

						int swizzled_col1 = (i * 2 + 1) ^ (epilogue_tid % 8);
						int smem_out1 = C_smem + epilogue_tid * 128 + swizzled_col1 * 16;
						asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
									 :: "r"(smem_out1),
										"r"(reinterpret_cast<uint32_t *>(out)[4]),
										"r"(reinterpret_cast<uint32_t *>(out)[5]),
										"r"(reinterpret_cast<uint32_t *>(out)[6]),
										"r"(reinterpret_cast<uint32_t *>(out)[7]) : "memory");
					}

					asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
					epilogue_sync();
					if (epilogue_warp == 0 && elect_sync())
					{
						int off_m = bid_m * BLOCK_M + wave * WAVE_M;
						int off_n = bid_n * BLOCK_N + n * STORE_N;
						int C_smem = smem + store_stage * STORE_STAGE_SIZE;
						asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
									 "[%0, {%1, %2}], [%3];"
									 :: "l"(&C_tmap), "r"(off_n), "r"(off_m), "r"(C_smem) : "memory");
						asm volatile("cp.async.bulk.commit_group;" ::: "memory");
					}
					store_stage = (store_stage + 1) % NUM_STORE_STAGES;
				}
			}

			asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
			mbarrier_arrive_cluster(epilogue_bar_addr, 0);
		};

		for(int cur_bid = bid; cur_bid < num_tiles; cur_bid += num_bids)
		{
			mbarrier_wait(mainloop_bar_addr, mainloop_phase);
			asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
			auto [bid_m, bid_n] = compute_bid(cur_bid);
			epilogue(bid_m, bid_n);
			mainloop_phase ^= 1;
		}

		if (epilogue_warp == 0 && elect_sync())
			asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
	}

	__syncthreads();
	asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
	asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
	if (warp_id == 1)
		tcgen05_dealloc<CTA_GROUP>(tmem, TMEM_COLS);
}

void matmul_v7(const nv_bfloat16 *A_ptr, const nv_bfloat16 *B_ptr, nv_bfloat16 *C_ptr, int M, int N, int K)
{
	constexpr int BLOCK_M = 256;
	constexpr int BLOCK_N = 256;
	constexpr int BLOCK_K = 64;
	constexpr int NUM_STAGES = 4;
	constexpr int CTA_GROUP = 2;
	constexpr int NUM_THREADS = 6 * WARP_SIZE;
	constexpr int LOAD_N = BLOCK_N / CTA_GROUP;
	constexpr int STORE_M = 128;
	constexpr int STORE_N = 64;
	constexpr int SMEM_A_SIZE = BLOCK_M * BLOCK_K * sizeof(nv_bfloat16);
	constexpr int SMEM_B_SIZE = LOAD_N * BLOCK_K * sizeof(nv_bfloat16);
	constexpr int STORE_STAGE_SIZE = STORE_M * STORE_N * sizeof(nv_bfloat16);
	constexpr int NUM_STORE_STAGES = 2;
	constexpr int SMEM_SIZE = NUM_STORE_STAGES * STORE_STAGE_SIZE + NUM_STAGES * (SMEM_A_SIZE + SMEM_B_SIZE);

	CUtensorMap A_tmap, B_tmap, C_tmap;
	init_tmap_2d_128B_l2_256B(&A_tmap, A_ptr, M, K, BLOCK_M, BLOCK_K);
	init_tmap_2d_128B_l2_256B(&B_tmap, B_ptr, N, K, LOAD_N, BLOCK_K);
	init_tmap_2d_128B_l2_256B(&C_tmap, C_ptr, M, N, STORE_M, STORE_N);

	int num_sms = 0;
	cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
	int num_tiles = cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N);
	// int grid = min(num_sms, num_tiles);
	int grid = 148;
	grid = max(CTA_GROUP, grid / CTA_GROUP * CTA_GROUP);

	auto this_kernel = matmul_v7_kernel<BLOCK_M, BLOCK_N, BLOCK_K, NUM_STAGES, CTA_GROUP, NUM_THREADS>;
	cudaFuncSetAttribute(this_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_SIZE);

	cudaLaunchConfig_t config = {};
	config.gridDim = dim3(grid, 1, 1);
	config.blockDim = dim3(NUM_THREADS, 1, 1);
	config.dynamicSmemBytes = SMEM_SIZE;
	cudaLaunchAttribute attrs[1];
	attrs[0].id = cudaLaunchAttributeClusterDimension;
	attrs[0].val.clusterDim = {CTA_GROUP, 1, 1};
	config.attrs = attrs;
	config.numAttrs = 1;

	cudaLaunchKernelEx(&config, this_kernel, A_tmap, B_tmap, C_tmap, M, N, K);
}