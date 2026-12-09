// s0ma change 32 (N4): a kernel launched behind a programmatic graph edge (DS41_PDL=1) starts before its
// predecessor has finished and waits here until that predecessor's writes are visible; otherwise a no-op.
#ifndef DS41_PDL_WAIT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DS41_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#else
#define DS41_PDL_WAIT() do {} while (0)
#endif
#endif
#include "ds41/dense.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace {
using bf16=__nv_bfloat16;
__device__ __forceinline__ float e8(uint8_t x){return x==0?__uint_as_float(0x00400000):x==255?__uint_as_float(0x7fffffff):__uint_as_float(uint32_t(x)<<23);}
__global__ void quant(const bf16* x,uint8_t* a,uint8_t* s,int groups){DS41_PDL_WAIT();
 int g=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;if(g>=groups)return;
 float v=__bfloat162float(x[g*32+lane]),vmax=fabsf(v);
 for(int d=16;d;d>>=1)vmax=fmaxf(vmax,__shfl_xor_sync(0xffffffff,vmax,d));
 uint32_t bits=__float_as_uint(__fmul_rn(fmaxf(vmax,1e-4f),1.f/448.f));
 unsigned exponent=(bits>>23)+((bits&0x7fffff)!=0);float scale=__uint_as_float(exponent<<23);
 a[g*32+lane]=__nv_cvt_float_to_fp8(fminf(448.f,fmaxf(-448.f,v/scale)),__NV_SATFINITE,__NV_E4M3);
 if(!lane)s[g]=exponent;
}
__device__ __forceinline__ void mma(float (&c)[4],const uint32_t (&a)[4],const uint32_t (&b)[2]){
 asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
 :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__device__ __forceinline__ void mma_scaled(float (&c)[4],const uint32_t (&a)[4],const uint32_t (&b)[2],uint32_t sa,uint32_t sb){
 asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
 :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(sa),"r"(sb));
}
__global__ void basic(const uint8_t* x,const uint8_t* xs,const uint8_t* w,const uint8_t* ws,bf16* y,int M,int N,int K){DS41_PDL_WAIT();
 int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,t=lane&3,row=blockIdx.x*64+warp*16+g,ng=K/32;
 float acc[4]={0,0,0,0};
 for(int j=0;j<ng;++j){uint32_t a[4]={0,0,0,0},b[2]={0,0};
  for(int hr=0;hr<2;++hr)if(row+hr*8<N){const uint8_t* v=w+(size_t)(row+hr*8)*K+j*32+t*4;a[hr]=*(const uint32_t*)v;a[hr+2]=*(const uint32_t*)(v+16);}
  if(g<M){const uint8_t* v=x+(size_t)g*K+j*32+t*4;b[0]=*(const uint32_t*)v;b[1]=*(const uint32_t*)(v+16);}
  float c[4]={0,0,0,0};mma(c,a,b);
  for(int hr=0;hr<2;++hr)for(int cc=0;cc<2;++cc){int token=t*2+cc;float sx=token<M?e8(xs[token*ng+j]):0.f,sw=row+hr*8<N?e8(ws[((row+hr*8)/32)*ng+j]):0.f;acc[hr*2+cc]=__fadd_rn(acc[hr*2+cc],__fmul_rn(__fmul_rn(c[hr*2+cc],sx),sw));}
 }
 for(int hr=0;hr<2;++hr)for(int cc=0;cc<2;++cc){int token=t*2+cc;if(row+hr*8<N&&token<M)y[token*N+row+hr*8]=__float2bfloat16_rn(acc[hr*2+cc]);}
}
// Every k32 dot is retained individually. The warp carry is serial in ascending K, never split-K sums.
template<int K,int Warps=8,bool Native=false,int NativeCols=8>
__global__ void __launch_bounds__(Warps*32,1) parallel(const uint8_t* x,const uint8_t* xs,const uint8_t* w,const uint8_t* ws,bf16* y,int M,int N){DS41_PDL_WAIT();
 constexpr int ng=K/32,G=(ng+Warps-1)/Warps,Cols=Native?NativeCols:16,Count=Native?2:4;
 __shared__ float carry[Warps][32*Count];
 int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,t=lane&3,n0=blockIdx.x*Cols;
 float dots[G][Count];
 #pragma unroll
 for(int j=0;j<G;++j){int group=warp*G+j;
  #pragma unroll
  for(int c=0;c<Count;++c)dots[j][c]=0;
  if(group<ng){uint32_t a[4]={0,0,0,0},b[2]={0,0};
   if constexpr(Native){
    if(g<M){const uint8_t*v=x+(size_t)g*K+group*32+t*4;a[0]=*(const uint32_t*)v;a[2]=*(const uint32_t*)(v+16);}
    if(g<Cols&&n0+g<N){const uint8_t*v=w+(size_t)(n0+g)*K+group*32+t*4;b[0]=*(const uint32_t*)v;b[1]=*(const uint32_t*)(v+16);}
    uint32_t sa=(g<M&&!(t&1))?xs[g*ng+group]:127,sb=g<Cols&&n0+g<N?ws[((n0+g)/32)*ng+group]:127;
    float c[4]={0,0,0,0};mma_scaled(c,a,b,sa,sb);dots[j][0]=c[0];dots[j][1]=c[1];
   }else{
    for(int hr=0;hr<2;++hr)if(n0+g+hr*8<N){const uint8_t*v=w+(size_t)(n0+g+hr*8)*K+group*32+t*4;a[hr]=*(const uint32_t*)v;a[hr+2]=*(const uint32_t*)(v+16);}
    if(g<M){const uint8_t*v=x+(size_t)g*K+group*32+t*4;b[0]=*(const uint32_t*)v;b[1]=*(const uint32_t*)(v+16);}
    float c[4]={0,0,0,0};mma(c,a,b);
    for(int hr=0;hr<2;++hr)for(int cc=0;cc<2;++cc){int token=t*2+cc;float sx=token<M?e8(xs[token*ng+group]):0.f,sw=n0+g+hr*8<N?e8(ws[((n0+g+hr*8)/32)*ng+group]):0.f;dots[j][hr*2+cc]=__fmul_rn(__fmul_rn(c[hr*2+cc],sx),sw);}
   }
  }
 }
 __syncthreads();
 #pragma unroll
 for(int turn=0;turn<Warps;++turn){if(warp==turn){float acc[Count];
  #pragma unroll
  for(int c=0;c<Count;++c)acc[c]=turn?carry[turn-1][lane*Count+c]:0.f;
  #pragma unroll
  for(int j=0;j<G;++j)if(turn*G+j<ng){
   #pragma unroll
   for(int c=0;c<Count;++c)acc[c]=__fadd_rn(acc[c],dots[j][c]);
  }
  #pragma unroll
  for(int c=0;c<Count;++c)carry[turn][lane*Count+c]=acc[c];
  if(turn==Warps-1){if constexpr(Native){if(g<M){if(t*2<Cols&&n0+t*2<N)y[g*N+n0+t*2]=__float2bfloat16_rn(acc[0]);if(t*2+1<Cols&&n0+t*2+1<N)y[g*N+n0+t*2+1]=__float2bfloat16_rn(acc[1]);}}
   else{for(int hr=0;hr<2;++hr)for(int cc=0;cc<2;++cc){int token=t*2+cc;if(n0+g+hr*8<N&&token<M)y[token*N+n0+g+hr*8]=__float2bfloat16_rn(acc[hr*2+cc]);}}}
 }__syncthreads();}
}
// s0ma change 145: the native (block-scaled) FP8 projection for many rows at once, bit for bit what parallel<K,*,true>
// gives a row. parallel's output for (row, col) is 0.f + d0 + d1 + ... + d(ng-1), each + __fadd_rn in ascending K
// (the warp carry walks the groups in order whatever the warp or column count, change 48), and each d is c[0] or
// c[1] of one mma_scaled over that row's 32 bytes and scale and that column's 32 bytes and scale. Here a block
// takes 64 columns (a warp each 8, as parallel's 8-column tiles) by 64 rows (eight groups of 8, the mma's row
// slots 0-7 as parallel fills them, rows 8-15 zero and scale 127) and walks K in the same order, staging 4 groups
// of 32 at a time in shared memory: the same operands, the same instruction, the same adds. What changes is
// traffic: parallel reads all of w once for every 8 rows; this reads it once for every 64.
template<int K>
__global__ void __launch_bounds__(256) rows_native(const uint8_t* x,const uint8_t* xs,const uint8_t* w,const uint8_t* ws,bf16* y,int M,int N){DS41_PDL_WAIT();
 constexpr int ng=K/32,KG=4,Pitch=KG*32+16;   // +16: rows land on different banks (row*36+t words)
 static_assert(K%32==0,"K is a multiple of 32");
 __shared__ __align__(16) uint8_t sx[64*Pitch],sw[64*Pitch];
 __shared__ uint8_t sxs[64*KG],sws[64*KG];
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,t=lane&3;
 const int m0=blockIdx.x*64,n0=blockIdx.y*64;   // rows fastest: a column tile's row blocks run together and share w in L2
 float acc[8][2];
 #pragma unroll
 for(int r=0;r<8;++r){acc[r][0]=0.f;acc[r][1]=0.f;}
 for(int k0=0;k0<ng;k0+=KG){
  __syncthreads();
  for(int i=threadIdx.x;i<64*KG*2;i+=256){   // 64 rows x KG*32 bytes, 16 bytes a thread a turn, for x and for w
   const int r=i/(KG*2),c=i%(KG*2),grp=k0+c/2;
   uint4 vx=make_uint4(0,0,0,0),vw=make_uint4(0,0,0,0);
   if(m0+r<M&&grp<ng)vx=*(const uint4*)(x+(size_t)(m0+r)*K+(size_t)k0*32+c*16);
   if(n0+r<N&&grp<ng)vw=*(const uint4*)(w+(size_t)(n0+r)*K+(size_t)k0*32+c*16);
   *(uint4*)(sx+r*Pitch+c*16)=vx;*(uint4*)(sw+r*Pitch+c*16)=vw;
  }
  for(int i=threadIdx.x;i<64*KG;i+=256){
   const int r=i/KG,kg=i%KG,grp=k0+kg;
   sxs[i]=(m0+r<M&&grp<ng)?xs[(size_t)(m0+r)*ng+grp]:127;
   sws[i]=(n0+r<N&&grp<ng)?ws[(size_t)((n0+r)/32)*ng+grp]:127;
  }
  __syncthreads();
  #pragma unroll
  for(int kg=0;kg<KG;++kg){
   if(k0+kg>=ng)break;
   const int col=warp*8+g;   // parallel: g<Cols&&n0+g<N ? w : 0, scale 127 otherwise
   uint32_t b[2]={0,0},sb=127;
   if(n0+col<N){b[0]=*(const uint32_t*)(sw+col*Pitch+kg*32+t*4);b[1]=*(const uint32_t*)(sw+col*Pitch+kg*32+16+t*4);sb=sws[col*KG+kg];}
   #pragma unroll
   for(int rg=0;rg<8;++rg){
    const int row=rg*8+g;   // parallel: g<M ? x : 0; the scale from even t only, 127 otherwise
    uint32_t a[4]={0,0,0,0},sa=127;
    if(m0+row<M){a[0]=*(const uint32_t*)(sx+row*Pitch+kg*32+t*4);a[2]=*(const uint32_t*)(sx+row*Pitch+kg*32+16+t*4);if(!(t&1))sa=sxs[row*KG+kg];}
    float c[4]={0,0,0,0};mma_scaled(c,a,b,sa,sb);
    acc[rg][0]=__fadd_rn(acc[rg][0],c[0]);acc[rg][1]=__fadd_rn(acc[rg][1],c[1]);
   }
  }
 }
 #pragma unroll
 for(int rg=0;rg<8;++rg){const int row=m0+rg*8+g,col=n0+warp*8+t*2;
  if(row<M){if(col<N)y[(size_t)row*N+col]=__float2bfloat16_rn(acc[rg][0]);if(col+1<N)y[(size_t)row*N+col+1]=__float2bfloat16_rn(acc[rg][1]);}}
}
__global__ void dequant(const uint8_t*w,const uint8_t*ws,bf16*y,int N,int K,bool activation){DS41_PDL_WAIT();size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(size_t)N*K)return;
 __nv_fp8_e4m3 f;f.__x=w[i];int row=i/K,col=i%K,si=(activation?row:row/32)*(K/32)+col/32;y[i]=__float2bfloat16_rn(__fmul_rn(float(f),e8(ws[si])));
}
}
extern "C" int ds41_dense_quant(const void*x,void*a,void*s,int M,int K,cudaStream_t stream){if(!x||!a||!s||M<1||K<32||K%32)return cudaErrorInvalidValue;quant<<<(M*K+127)/128,128,0,stream>>>((const bf16*)x,(uint8_t*)a,(uint8_t*)s,M*K/32);return cudaGetLastError();}
extern "C" int ds41_dense_fp8(const void*x,const void*xs,const void*w,const void*ws,void*y,int M,int N,int K,int variant,cudaStream_t stream){
 if(variant==-1){variant=K==8192||K==6144||(N==2304&&K==5120)?4:K==15360||(N==512&&K==5120)?5:K==2304||(N==4096&&K==1280)?3:2;}
 if(!x||!xs||!w||!ws||!y||M<1||M>8||N<32||N%32||K<32||K%32||variant<0||variant>6)return cudaErrorInvalidValue;
 auto a=(const uint8_t*)x;auto as=(const uint8_t*)xs;auto b=(const uint8_t*)w;auto bs=(const uint8_t*)ws;auto c=(bf16*)y;
 if(variant==0){basic<<<(N+63)/64,128,0,stream>>>(a,as,b,bs,c,M,N,K);return cudaGetLastError();}
 #define LAUNCH(KV) case KV: if(variant==2)parallel<KV,8,true><<<(N+7)/8,256,0,stream>>>(a,as,b,bs,c,M,N);else if(variant==3)parallel<KV,4,true><<<(N+7)/8,128,0,stream>>>(a,as,b,bs,c,M,N);else if(variant==4)parallel<KV,4,true,4><<<(N+3)/4,128,0,stream>>>(a,as,b,bs,c,M,N);else if(variant==5)parallel<KV,8,true,4><<<(N+3)/4,256,0,stream>>>(a,as,b,bs,c,M,N);else if(variant==6)parallel<KV,4,true,2><<<(N+1)/2,128,0,stream>>>(a,as,b,bs,c,M,N);else parallel<KV,8,false><<<(N+15)/16,256,0,stream>>>(a,as,b,bs,c,M,N);break
 // s0ma change 48: at K=15360 the 4-warp variants keep 120 groups of dots a thread in local memory (a 1,184-byte
 // stack), and the largest stack of any loaded kernel is reserved for every resident thread of the card (~326 MiB
 // here). Only the 8-warp variants are built at that K; 3 -> 2 and 4/6 -> 5 add the same k32 dots in the same
 // ascending order (the carry walks the groups in order whatever the warp count), so the bits are unchanged.
 #define LAUNCH8(KV) case KV: if(variant==2||variant==3)parallel<KV,8,true><<<(N+7)/8,256,0,stream>>>(a,as,b,bs,c,M,N);else if(variant==4||variant==5||variant==6)parallel<KV,8,true,4><<<(N+3)/4,256,0,stream>>>(a,as,b,bs,c,M,N);else parallel<KV,8,false><<<(N+15)/16,256,0,stream>>>(a,as,b,bs,c,M,N);break
 switch(K){LAUNCH(128);LAUNCH(256);LAUNCH(512);LAUNCH(1280);LAUNCH(2304);LAUNCH(4096);LAUNCH(5120);LAUNCH(6144);LAUNCH(8192);LAUNCH8(15360);default:basic<<<(N+63)/64,128,0,stream>>>(a,as,b,bs,c,M,N,K);}
 #undef LAUNCH8
 #undef LAUNCH
 return cudaGetLastError();
}
extern "C" int ds41_dense_fp8_rows(const void*x,const void*xs,const void*w,const void*ws,void*y,int M,int N,int K,cudaStream_t stream){
 // s0ma change 145: M rows (any count) of the native-variant projection, bit for bit ds41_dense_fp8's native variants
 // (2-6) on each 8-row slice. K=6144 only (the Engram projection); other K: cudaErrorInvalidValue, the caller keeps its path.
 if(!x||!xs||!w||!ws||!y||M<1||N<32||N%32||K!=6144)return cudaErrorInvalidValue;
 const dim3 grid((M+63)/64,(N+63)/64);
 if(grid.x>65535u*32768u||grid.y>65535u)return cudaErrorInvalidValue;
 rows_native<6144><<<grid,256,0,stream>>>((const uint8_t*)x,(const uint8_t*)xs,(const uint8_t*)w,(const uint8_t*)ws,(bf16*)y,M,N);
 return cudaGetLastError();
}
extern "C" int ds41_dense_dequant(const void*w,const void*s,void*y,int N,int K,cudaStream_t stream){if(!w||!s||!y||N<1||N%32||K<32||K%32)return cudaErrorInvalidValue;dequant<<<((size_t)N*K+255)/256,256,0,stream>>>((const uint8_t*)w,(const uint8_t*)s,(bf16*)y,N,K,false);return cudaGetLastError();}
extern "C" int ds41_dense_roundtrip(const void*w,const void*s,void*y,int M,int K,cudaStream_t stream){if(!w||!s||!y||M<1||K<32||K%32)return cudaErrorInvalidValue;dequant<<<((size_t)M*K+255)/256,256,0,stream>>>((const uint8_t*)w,(const uint8_t*)s,(bf16*)y,M,K,true);return cudaGetLastError();}
