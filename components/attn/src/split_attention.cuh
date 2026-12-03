// s0ma change 32 (N4): a kernel launched behind a programmatic graph edge (DS41_PDL=1) starts before its
// predecessor has finished and waits here until that predecessor's writes are visible; otherwise a no-op.
#ifndef DS41_PDL_WAIT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DS41_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#else
#define DS41_PDL_WAIT() do {} while (0)
#endif
#endif
#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/instruction/mma.h>
#include <math_constants.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>

#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

#include "kv_source.cuh"   // s0ma change 146
// s0ma change 146: both kernels' bodies, plain (the gathered BF16 copy) or Fused (the caches, kv_source.cuh)
// DirectIdx=true computes valid slot inline from fs (identical to gather_index) without a local_idx buffer or launch.
template<bool Fused, bool DirectIdx=false> __device__ __forceinline__ void ds41_qk_body(
 const bfloat16_t* q,const bfloat16_t* kv,const int* topk_idxs,float* scores,
 int b,int m,int n,int topk,const ds41_attn_kv_source& fs){DS41_PDL_WAIT();
 q += int64_t(blockIdx.y)*b*512;
 if constexpr(!Fused) kv += int64_t(blockIdx.x)*topk*512;
 extern __shared__ __align__(1024) uchar sm[];
 void* q_shared=sm;void* kv_shared=sm+16384;
 int idxs[2];float acc_s[4];int t=blockIdx.z;
  #pragma unroll
  for (int i_1 = 0; i_1 < 4; ++i_1) {
    *(uint4*)(((bfloat16_t*)q_shared) + ((((((((((int)threadIdx.x) & 63) >> 3) * 1024) + (i_1 * 256)) + ((((int)threadIdx.x) >> 6) * 64)) + (((((((int)threadIdx.x) & 7) >> 2) + (i_1 & 1)) & 1) * 32)) + ((((((int)threadIdx.x) >> 7) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 127) >> 6) + (((int)threadIdx.x) & 1)) & 1) * 8))) = (i_1*2048+int(threadIdx.x)*8 < b*512) ? *(uint4*)(q + ((((((int64_t)((int)blockIdx.x)) * (int64_t)32768) + ((((int64_t)0) * ((int64_t)m)) * (int64_t)8192)) + (((int64_t)i_1) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))) : make_uint4(0,0,0,0);
  }
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      int condval;
      const int slot = (((t * 64) + ((((int)threadIdx.x) >> 5) * 8)) + ((((int)threadIdx.x) & 3) * 2)) + i_2;
      if (slot < topk) {
        if constexpr (DirectIdx) condval = ds41_kv_valid_slot(fs, int(blockIdx.x), slot);
        else condval = topk_idxs[int64_t(blockIdx.x) * topk + slot];
      } else {
        condval = -1;
      }
      idxs[i_2] = condval;
    }
    __syncthreads();
    #pragma unroll
    for(int v=int(threadIdx.x); v<4096; v+=256) {
      int r=v/64,c=v%64;
      int src=-1;
      if (t*64+r < topk) {
        if constexpr (DirectIdx) src = ds41_kv_valid_slot(fs, int(blockIdx.x), t*64+r);
        else src = topk_idxs[int64_t(blockIdx.x)*topk+t*64+r];
      }
      uint4 value=make_uint4(0,0,0,0);
      if(src>=0 && src<n) { if constexpr(Fused) value=ds41_kv_load8(fs,int(blockIdx.x),src,c); else value=*(const uint4*)(kv+int64_t(src)*512+c*8); }
      int dst=(c/8)*4096+r*64+((c^r)&7)*8;
      *(uint4*)(((bfloat16_t*)kv_shared)+dst)=value;
    }
    #pragma unroll
    for (int i_4 = 0; i_4 < 4; ++i_4) {
      float condval_2;
      if ((idxs[(i_4 & 1)] != -1)) {
        condval_2 = 0x0p+0f/*0.000000e+00*/;
      } else {
        condval_2 = -CUDART_INF_F;
      }
      acc_s[i_4] = condval_2;
    }
    {
      bfloat16_t A_local[8];
      bfloat16_t B_local[4];
      __syncthreads();
      for (int ki = 0; ki < 32; ++ki) {
        tl::ptx_ldmatrix_x4((&(((bfloat16_t*)q_shared)[((((ki >> 2) * 1024) + (((((int)threadIdx.x) & 15) >> 3) * 512)) + ((((((((int)threadIdx.x) & 15) * 64) + (((((((int)threadIdx.x) & 7) >> 2) + ((ki & 3) >> 1)) & 1) * 32)) + (((((((int)threadIdx.x) & 3) >> 1) + (ki & 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 31) >> 4) + (((int)threadIdx.x) & 1)) & 1) * 8)) & 511))])), (&(A_local[0])));
        tl::ptx_ldmatrix_x2((&(((bfloat16_t*)kv_shared)[(((((((ki >> 2) * 4096) + ((((((int)threadIdx.x) >> 5) + ((((int)threadIdx.x) & 31) >> 4)) & 7) * 512)) + ((((int)threadIdx.x) & 7) * 64)) + (((((((int)threadIdx.x) & 7) >> 2) + ((ki & 3) >> 1)) & 1) * 32)) + (((((((int)threadIdx.x) & 3) >> 1) + (ki & 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 15) >> 3) + (((int)threadIdx.x) & 1)) & 1) * 8))])), (&(B_local[0])));
        tl::mma_sync<tl::DataType::kBFloat16, tl::DataType::kBFloat16, tl::DataType::kFloat32, 16, 8, 16, false, true>(reinterpret_cast<float*>(acc_s + 0), reinterpret_cast<const unsigned*>(A_local + 0), reinterpret_cast<const unsigned*>(B_local + 0));
      }
    }
    #pragma unroll
    for (int i_5 = 0; i_5 < 4; ++i_5) {
      acc_s[i_5] = (acc_s[i_5] * 0x1.6a09e667f3bcdp-5f/*4.419417e-02*/);
    }

 #pragma unroll
 for(int i=0;i<4;++i){
  int h=(i/2)*8+(int(threadIdx.x)&31)/4;
  int r=(int(threadIdx.x)/32)*8+(int(threadIdx.x)&3)*2+i%2;
  if(h<b && t*64+r<topk)scores[(int64_t(blockIdx.x)*64+blockIdx.y*b+h)*topk+t*64+r]=acc_s[i];
 }
}

// s0ma change 152: Ldcg reads the scores through L2 (__ldcg): the same values, for ds41_qkpv_kernel, whose scores
// were written by other CTAs of the same launch
template<bool Fused,bool Ldcg=false,bool DirectIdx=false> __device__ __forceinline__ void ds41_pv_body(const float* __restrict__ attn_sink, const bfloat16_t* __restrict__ kv, bfloat16_t* __restrict__ o, const bfloat16_t* __restrict__ q, const int* __restrict__ topk_idxs, int b, int m, int n, int topk, const float* scores, const ds41_attn_kv_source& fs) {DS41_PDL_WAIT();
  q += int64_t(blockIdx.y)*b*512;
  o += int64_t(blockIdx.y)*b*512;
  if constexpr(!Fused) kv += int64_t(blockIdx.x)*topk*512;
  attn_sink += blockIdx.y*b;
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* o_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* q_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* kv_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* acc_s_cast = ((void*)((char*)buf_dyn_shmem + 65536));
  void* workspace = ((void*)((char*)buf_dyn_shmem + 67584));
  void* workspace_1 = ((void*)((char*)buf_dyn_shmem + 68608));
  float acc_o[32];
  float sum_exp[2];
  float scores_max[2];
  int idxs[2];
  float acc_s[4];
  float scores_max_prev[2];
  float scores_max_clear[2];
  float scores_scale[2];
  float scores_sum[2];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(acc_o + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
  *(float2*)(sum_exp + 0) = make_float2(broadcast_var_1, broadcast_var_1);
  float broadcast_var_2 = -0x1.93e5939a08ceap+99f/*-1.000000e+30*/;
  *(float2*)(scores_max + 0) = make_float2(broadcast_var_2, broadcast_var_2);
  for (int t = 0; t < ((topk + 63) >> 6); ++t) {
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      int condval;
      const int slot = (((t * 64) + ((((int)threadIdx.x) >> 5) * 8)) + ((((int)threadIdx.x) & 3) * 2)) + i_2;
      if (slot < topk) {
        if constexpr (DirectIdx) condval = ds41_kv_valid_slot(fs, int(blockIdx.x), slot);
        else condval = topk_idxs[int64_t(blockIdx.x) * topk + slot];
      } else {
        condval = -1;
      }
      idxs[i_2] = condval;
    }
    __syncthreads();
    #pragma unroll
    for(int v=int(threadIdx.x); v<4096; v+=256) {
      int r=v/64,c=v%64;
      int src=-1;
      if (t*64+r < topk) {
        if constexpr (DirectIdx) src = ds41_kv_valid_slot(fs, int(blockIdx.x), t*64+r);
        else src = topk_idxs[int64_t(blockIdx.x)*topk+t*64+r];
      }
      uint4 value=make_uint4(0,0,0,0);
      if(src>=0 && src<n) { if constexpr(Fused) value=ds41_kv_load8(fs,int(blockIdx.x),src,c); else value=*(const uint4*)(kv+int64_t(src)*512+c*8); }
      int dst=(c/8)*4096+r*64+((c^r)&7)*8;
      *(uint4*)(((bfloat16_t*)kv_shared)+dst)=value;
    }
    #pragma unroll
    for (int i_4 = 0; i_4 < 4; ++i_4) {
      float condval_2;
      if ((idxs[(i_4 & 1)] != -1)) {
        condval_2 = 0x0p+0f/*0.000000e+00*/;
      } else {
        condval_2 = -CUDART_INF_F;
      }
      acc_s[i_4] = condval_2;
    }

    #pragma unroll
    for(int i=0;i<4;++i){
      int h=(i/2)*8+(int(threadIdx.x)&31)/4;
      int r=(int(threadIdx.x)/32)*8+(int(threadIdx.x)&3)*2+i%2;
      if(h<b && t*64+r<topk){
        const float* at=scores+(int64_t(blockIdx.x)*64+blockIdx.y*b+h)*topk+t*64+r;
        if constexpr(Ldcg) acc_s[i]=__ldcg(at); else acc_s[i]=*at;
      } else acc_s[i]=-CUDART_INF_F;
    }
    *(float2*)(scores_max_prev + 0) = *(float2*)(scores_max + 0);
    __syncthreads();
    #pragma unroll
    for (int i_6 = 0; i_6 < 2; ++i_6) {
      scores_max_clear[i_6] = -CUDART_INF_F;
      #pragma unroll
      for (int rv = 0; rv < 2; ++rv) {
        scores_max_clear[i_6] = max(scores_max_clear[i_6], acc_s[((i_6 * 2) + rv)]);
      }
      scores_max_clear[i_6] = tl::AllReduce<tl::MaxOp, 256, 32, 0, tl::NamedBarrier<256>>::run(scores_max_clear[i_6], (&(((float*)workspace_1)[0])));
      scores_max_clear[i_6] = tl::AllReduce<tl::MaxOp, 4, 1, 0, tl::NamedBarrier<256>>::run(scores_max_clear[i_6]);
      scores_max[i_6] = max(scores_max[i_6], scores_max_clear[i_6]);
    }
    #pragma unroll
    for (int i_7 = 0; i_7 < 2; ++i_7) {
      scores_scale[i_7] = expf((scores_max_prev[i_7] - scores_max[i_7]));
    }
    #pragma unroll
    for (int i_8 = 0; i_8 < 4; ++i_8) {
      acc_s[i_8] = expf((acc_s[i_8] - scores_max[(i_8 >> 1)]));
    }
    __syncthreads();
    #pragma unroll
    for (int i_9 = 0; i_9 < 2; ++i_9) {
      scores_sum[i_9] = 0x0p+0f/*0.000000e+00*/;
      #pragma unroll
      for (int rv_1 = 0; rv_1 < 2; ++rv_1) {
        scores_sum[i_9] = (scores_sum[i_9] + acc_s[((i_9 * 2) + rv_1)]);
      }
      scores_sum[i_9] = tl::AllReduce<tl::SumOp, 256, 32, 0, tl::NamedBarrier<256>>::run(scores_sum[i_9], (&(((float*)workspace)[0])));
      scores_sum[i_9] = tl::AllReduce<tl::SumOp, 4, 1, 0, tl::NamedBarrier<256>>::run(scores_sum[i_9]);
    }
    #pragma unroll
    for (int i_10 = 0; i_10 < 2; ++i_10) {
      sum_exp[i_10] = ((sum_exp[i_10] * scores_scale[i_10]) + scores_sum[i_10]);
    }
    tl::ptx_stmatrix_m8n8_x2((&(((bfloat16_t*)acc_s_cast)[((((((int)threadIdx.x) & 15) >> 3) * 512) + ((((((((int)threadIdx.x) & 15) * 64) + ((((((int)threadIdx.x) >> 7) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 32)) + (((((((int)threadIdx.x) & 127) >> 6) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 63) >> 5) + (((int)threadIdx.x) & 1)) & 1) * 8)) & 511))])), __pack_half2(((bfloat16_t)acc_s[0]), ((bfloat16_t)acc_s[1])), __pack_half2(((bfloat16_t)acc_s[2]), ((bfloat16_t)acc_s[3])));
    #pragma unroll
    for (int i_11 = 0; i_11 < 32; ++i_11) {
      acc_o[i_11] = (acc_o[i_11] * scores_scale[((i_11 & 3) >> 1)]);
    }
    {
      bfloat16_t A_local_1[8];
      bfloat16_t B_local_1[32];
      __syncthreads();
      for (int ki_1 = 0; ki_1 < 4; ++ki_1) {
        tl::ptx_ldmatrix_x4((&(((bfloat16_t*)acc_s_cast)[((((((int)threadIdx.x) & 15) >> 3) * 512) + ((((((((int)threadIdx.x) & 15) * 64) + (((((((int)threadIdx.x) & 7) >> 2) + (ki_1 >> 1)) & 1) * 32)) + (((((((int)threadIdx.x) & 3) >> 1) + (ki_1 & 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 31) >> 4) + (((int)threadIdx.x) & 1)) & 1) * 8)) & 511))])), (&(A_local_1[0])));
        for (int i_12 = 0; i_12 < 4; ++i_12) {
          tl::ptx_ldmatrix_x4_trans((&(((bfloat16_t*)kv_shared)[(((((((int)threadIdx.x) >> 5) * 4096) + (ki_1 * 1024)) + (((((int)threadIdx.x) & 15) >> 3) * 512)) + ((((((((int)threadIdx.x) & 15) * 64) + (((((((int)threadIdx.x) & 7) >> 2) + (i_12 >> 1)) & 1) * 32)) + (((((((int)threadIdx.x) & 3) >> 1) + (i_12 & 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 31) >> 4) + (((int)threadIdx.x) & 1)) & 1) * 8)) & 511))])), (&(B_local_1[(i_12 * 8)])));
        }
        for (int j = 0; j < 4; ++j) {
          tl::mma_sync<tl::DataType::kBFloat16, tl::DataType::kBFloat16, tl::DataType::kFloat32, 16, 8, 16, false, true>(reinterpret_cast<float*>(acc_o + (j * 8)), reinterpret_cast<const unsigned*>(A_local_1 + 0), reinterpret_cast<const unsigned*>(B_local_1 + (j * 8)));
          tl::mma_sync<tl::DataType::kBFloat16, tl::DataType::kBFloat16, tl::DataType::kFloat32, 16, 8, 16, false, true>(reinterpret_cast<float*>(acc_o + ((j * 8) + 4)), reinterpret_cast<const unsigned*>(A_local_1 + 0), reinterpret_cast<const unsigned*>(B_local_1 + ((j * 8) + 4)));
        }
      }
    }
  }
  #pragma unroll
  for (int i_13 = 0; i_13 < 2; ++i_13) {
    sum_exp[i_13] = (sum_exp[i_13] + expf(((((i_13*8+((int(threadIdx.x)&31)>>2))<b)?attn_sink[i_13*8+((int(threadIdx.x)&31)>>2)]:0.f) - scores_max[i_13])));
  }
  #pragma unroll
  for (int i_14 = 0; i_14 < 32; ++i_14) {
    acc_o[i_14] = (acc_o[i_14] / sum_exp[((i_14 & 3) >> 1)]);
  }
  __syncthreads();
  #pragma unroll
  for (int i_15 = 0; i_15 < 4; ++i_15) {
    tl::ptx_stmatrix_m8n8_x4((&(((bfloat16_t*)o_shared)[(((((((int)threadIdx.x) & 15) * 512) + ((((int)threadIdx.x) >> 5) * 64)) + (i_15 * 16)) + (((((int)threadIdx.x) & 31) >> 4) * 8))])), __pack_half2(((bfloat16_t)acc_o[(i_15 * 8)]), ((bfloat16_t)acc_o[((i_15 * 8) + 1)])), __pack_half2(((bfloat16_t)acc_o[((i_15 * 8) + 2)]), ((bfloat16_t)acc_o[((i_15 * 8) + 3)])), __pack_half2(((bfloat16_t)acc_o[((i_15 * 8) + 4)]), ((bfloat16_t)acc_o[((i_15 * 8) + 5)])), __pack_half2(((bfloat16_t)acc_o[((i_15 * 8) + 6)]), ((bfloat16_t)acc_o[((i_15 * 8) + 7)])));
  }
  __syncthreads();
  #pragma unroll
  for (int i_16 = 0; i_16 < 4; ++i_16) {
    if(i_16*2048+int(threadIdx.x)*8 < b*512) *(uint4*)(o + ((((((int64_t)((int)blockIdx.x)) * (int64_t)32768) + ((((int64_t)0) * ((int64_t)m)) * (int64_t)8192)) + (((int64_t)i_16) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))) = *(uint4*)(((bfloat16_t*)o_shared) + ((i_16 * 2048) + (((int)threadIdx.x) * 8)));
  }
}
extern "C" __global__ void __launch_bounds__(256,1) ds41_qk_kernel(
 const bfloat16_t* q,const bfloat16_t* kv,const int* topk_idxs,float* scores,
 int b,int m,int n,int topk){
 ds41_qk_body<false>(q, kv, topk_idxs, scores, b, m, n, topk, ds41_attn_kv_source{});
}
extern "C" __global__ void __launch_bounds__(256,1) ds41_qk_fused_kernel(
 const bfloat16_t* q,const bfloat16_t* kv,const int* topk_idxs,float* scores,
 int b,int m,int n,int topk,const ds41_attn_kv_source fs){
 ds41_qk_body<true>(q, kv, topk_idxs, scores, b, m, n, topk, fs);
}
extern "C" __global__ void __launch_bounds__(256, 1) ds41_pv_kernel(const float* __restrict__ attn_sink, const bfloat16_t* __restrict__ kv, bfloat16_t* __restrict__ o, const bfloat16_t* __restrict__ q, const int* __restrict__ topk_idxs, int b, int m, int n, int topk, const float* scores) {
  ds41_pv_body<false>(attn_sink, kv, o, q, topk_idxs, b, m, n, topk, scores, ds41_attn_kv_source{});
}
extern "C" __global__ void __launch_bounds__(256, 1) ds41_pv_fused_kernel(const float* __restrict__ attn_sink, const bfloat16_t* __restrict__ kv, bfloat16_t* __restrict__ o, const bfloat16_t* __restrict__ q, const int* __restrict__ topk_idxs, int b, int m, int n, int topk, const float* scores, const ds41_attn_kv_source fs) {
  ds41_pv_body<true>(attn_sink, kv, o, q, topk_idxs, b, m, n, topk, scores, fs);
}
// s0ma change 152 (DS41_ATTN_QKPV=1): ds41_qk_kernel and ds41_pv_kernel in one launch. The grid is the qk kernel's
// (rows, 64/heads, tiles of 64 entries); each CTA computes its tile's scores as ds41_qk_kernel does, and the last of a
// (row, head group)'s tiles to finish (a count in counts[row * gridDim.y + group], left zeroed) then computes that
// pair's output as ds41_pv_kernel's CTA does, from the same scores. The same values in the same order: bit-identical,
// one launch a layer fewer, and the PV part starts as the last tile's scores land.
extern "C" __global__ void __launch_bounds__(256,1) ds41_qkpv_kernel(const float* __restrict__ attn_sink,
 const bfloat16_t* kv,bfloat16_t* o,const bfloat16_t* q,const int* topk_idxs,int b,int m,int n,int topk,float* scores,
 unsigned* counts){
 ds41_qk_body<false>(q, kv, topk_idxs, scores, b, m, n, topk, ds41_attn_kv_source{});
 __shared__ int last;
 __threadfence();
 __syncthreads();
 unsigned* cnt=counts+blockIdx.x*gridDim.y+blockIdx.y;
 if(!threadIdx.x) last=atomicAdd(cnt,1u)==gridDim.z-1;
 __syncthreads();
 if(!last) return;
 __threadfence();
 if(!threadIdx.x) *cnt=0u;
 ds41_pv_body<false,true>(attn_sink, kv, o, q, topk_idxs, b, m, n, topk, scores, ds41_attn_kv_source{});
}
// Direct-KV single-launch QK+PV: reads packed FP8 SWA & FP4 global KV straight from caches and computes local_idx
// inline without gather_at or gather_index. Bit-identical to ds41_attn_gather_at + ds41_attn_sparse_split.
extern "C" __global__ void __launch_bounds__(256,1) ds41_qkpv_direct_kernel(const float* __restrict__ attn_sink,
 bfloat16_t* o,const bfloat16_t* q,int b,int m,int n,int topk,float* scores,
 unsigned* counts,const ds41_attn_kv_source fs){
 ds41_qk_body<true,true>(q, nullptr, nullptr, scores, b, m, n, topk, fs);
 __shared__ int last;
 __threadfence();
 __syncthreads();
 unsigned* cnt=counts+blockIdx.x*gridDim.y+blockIdx.y;
 if(!threadIdx.x) last=atomicAdd(cnt,1u)==gridDim.z-1;
 __syncthreads();
 if(!last) return;
 __threadfence();
 if(!threadIdx.x) *cnt=0u;
 ds41_pv_body<true,true,true>(attn_sink, nullptr, o, q, nullptr, b, m, n, topk, scores, fs);
}
