#pragma once

#include <cstdint>
#include <cudaTypedefs.h>

__device__ inline
uint32_t elect_sync() {
  uint32_t pred = 0;
  asm volatile(
    "{\n\t"
    ".reg .pred %%px;\n\t"
    "elect.sync _|%%px, %1;\n\t"
    "@%%px mov.s32 %0, 1;\n\t"
    "}"
    : "+r"(pred)
    : "r"(0xFFFFFFFF)
  );
  return pred;
}

template <typename T>
static CUtensorMap make_2d_tma_desc(
  const T *ptr,
  uint64_t global_height, uint64_t global_width,
  uint32_t shared_height, uint32_t shared_width,
  CUtensorMapSwizzle swizzle
) 
{
    CUtensorMap tmap;
	constexpr uint32_t rank = 2;
	uint64_t globalDim[rank]       = {global_width, global_height};
	uint64_t globalStrides[rank-1] = {global_width * sizeof(T)};  // in bytes
	uint32_t boxDim[rank]          = {shared_width, shared_height};
	uint32_t elementStrides[rank]  = {1, 1};

	auto err = cuTensorMapEncodeTiled(
	&tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, (void *)ptr,
	globalDim, globalStrides, boxDim, elementStrides,
	CU_TENSOR_MAP_INTERLEAVE_NONE,
	swizzle,
	CU_TENSOR_MAP_L2_PROMOTION_NONE,
	CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
	);
    return tmap;
}

__device__ inline
void prefetch_tma_descriptor(
    CUtensorMap const* tmap
){
  uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(tmap);
  asm volatile (
    "prefetch.tensormap [%0];"
    :
    : "l"(gmem_int_desc)
    : "memory");
}

__device__ inline
void tma_2d_g2s(int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
              :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(mbar_addr) : "memory");
}

template <int CTA_GROUP = 1>
__device__ inline void 
tcgen05_mma_mxfp8fp4(uint64_t const& desc_a,
                        uint64_t const& desc_b,
                        uint32_t const& tmem_c,
                        uint32_t const& idesc,
                        uint32_t const& tmem_sfa,
                        uint32_t const& tmem_sfb,
                        int enable_input_d) {
  asm volatile(
    "{\n\t"
    ".reg .pred p;\n\t"
    "setp.ne.b32 p, %6, 0;\n\t"
    "tcgen05.mma.cta_group::%7.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p; \n\t"
    "}\n"
    :
    : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc),
      "r"(tmem_sfa), "r"(tmem_sfb), "r"(enable_input_d),
      "n"(CTA_GROUP)
    );
}

template <int CTA_GROUP = 1>
__device__ inline
void utccp_copy_4x32dp128bit_1cta(uint64_t const& src_addr, uint32_t const& dst_addr) {
    asm volatile ("tcgen05.cp.cta_group::%0.32x128b.warpx4 [%1], %2;"
                  :: "r"(CTA_GROUP), "r"(dst_addr), "l"(src_addr));
}


template <uint32_t kNumCols>
__device__ constexpr uint32_t get_num_aligned_tmem_cols() {
    static_assert(kNumCols <= 512, "Too many tensor memory columns");
    if constexpr (kNumCols <=  32) return  32;
    if constexpr (kNumCols <=  64) return  64;
    if constexpr (kNumCols <= 128) return 128;
    if constexpr (kNumCols <= 256) return 256;
    return 512;
}

__device__ inline
void mbarrier_init(int mbar_addr, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar_addr), "r"(count));
}


__device__ inline
void mbarrier_wait(int mbar_addr, int phase) {
  uint32_t ticks = 0x989680;  // this is optional
  asm volatile(
    "{\n\t"
    ".reg .pred P1;\n\t"
    "LAB_WAIT:\n\t"
    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t"
    "@P1 bra.uni DONE;\n\t"
    "bra.uni LAB_WAIT;\n\t"
    "DONE:\n\t"
    "}"
    :: "r"(mbar_addr), "r"(phase), "r"(ticks)
  );
}

// 注意：跨 CTA 的 arrive 要用 cluster 版本，否则会导致卡住
__device__ __forceinline__ void mbarrier_arrive_cluster(int mbar_addr, int target_cta)
{
	int remote_addr;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
				 : "=r"(remote_addr) : "r"(mbar_addr), "r"(target_cta));
	asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];"
				 :: "r"(remote_addr) : "memory");
}

__device__ inline
constexpr uint64_t desc_encode(uint64_t x) { return (x & 0x3'FFFFULL) >> 4ULL; };

template <int CTA_GROUP = 1>
__device__ inline void tcgen05_commit(int mbar_addr) {
  asm volatile("tcgen05.commit.cta_group::%0.mbarrier::arrive::one.shared::cluster.b64 [%1];"
                :: "r"(CTA_GROUP), "r"(mbar_addr) : "memory");
}