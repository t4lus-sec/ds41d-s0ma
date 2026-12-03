// s0ma change 32 (N4): a kernel launched behind a programmatic graph edge (DS41_PDL=1) starts before its
// predecessor has finished and waits here until that predecessor's writes are visible; otherwise a no-op.
#ifndef DS41_PDL_WAIT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DS41_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#else
#define DS41_PDL_WAIT() do {} while (0)
#endif
#endif
#include "ds41/prefill/kernels.cuh"
#include <cstdlib>
#include "ds41/dense.h"
#include <cublas_v2.h>
#include <cuda_bf16.h>
namespace ds41e::prefill {
namespace {
constexpr int H=5120;
__global__ void select(const float* biased,const float* unbiased,int* ids,float* weights){DS41_PDL_WAIT();
  if(threadIdx.x)return;
  for(int k=0;k<6;++k){int best=-1;
    for(int e=0;e<384;++e){bool seen=false;for(int j=0;j<k;++j)seen|=ids[j]==e;
      if(!seen&&(best<0||biased[e]>biased[best]||(biased[e]==biased[best]&&e<best)))best=e;}
    ids[k]=best;
  }
  // Accepted sequential M1 route reduction, including route-rank order.
  float v[4]={0,0,0,0};for(int k=0;k<6;++k)v[k%4]=__fadd_rn(v[k%4],unbiased[ids[k]]);
  float sum=__fadd_rn(__fadd_rn(v[0],v[2]),__fadd_rn(v[1],v[3]));
  sum=__fadd_rn(sum,1e-20f);
  for(int k=0;k<6;++k)weights[k]=__fmul_rn(unbiased[ids[k]]/sum,1.5f);
}
__global__ void gather(const unsigned char*x,const unsigned char*s,const float*w,
    const int*slots,unsigned char*out,unsigned char*os,float*ow){DS41_PDL_WAIT();
  int r=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x,slot=slots[r],src=slot/6;
  if(i<H)out[size_t(r)*H+i]=x[size_t(src)*H+i];
  if(i<H/32)os[size_t(r)*(H/32)+i]=s[size_t(src)*(H/32)+i];
  if(!i)ow[r]=w[slot];
}
__global__ void gather_bf16(const __nv_bfloat16*x,const float*w,const int*slots,__nv_bfloat16*out,float*ow){DS41_PDL_WAIT();
  const int r=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x, slot=slots[r], src=slot/6;
  if(i<H/8) reinterpret_cast<uint4*>(out)[size_t(r)*(H/8)+i]=reinterpret_cast<const uint4*>(x)[size_t(src)*(H/8)+i];
  if(!i) ow[r]=w[slot];
}
__global__ void scatter(const __nv_bfloat16*x,const int*slots,__nv_bfloat16*out){DS41_PDL_WAIT();
  const int r=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<H/8) reinterpret_cast<uint4*>(out)[size_t(slots[r])*(H/8)+i]=reinterpret_cast<const uint4*>(x)[size_t(r)*(H/8)+i];
}
}
void select_routes(const float*b,const float*u,int*i,float*w,cudaStream_t s){select<<<1,32,0,s>>>(b,u,i,w);}
void gather_routes(const unsigned char*x,const unsigned char*s,const float*w,const int*slots,
    unsigned char*out,unsigned char*os,float*ow,int rows,cudaStream_t st){
  gather<<<dim3(20,rows),256,0,st>>>(x,s,w,slots,out,os,ow);
}
void gather_routes_bf16(const void*x,const float*w,const int*slots,void*out,float*ow,int rows,cudaStream_t st){
  gather_bf16<<<dim3((H/8+255)/256,rows),256,0,st>>>((const __nv_bfloat16*)x,w,slots,(__nv_bfloat16*)out,ow);
}
void scatter_routes(const void*x,const int*slots,void*out,int rows,cudaStream_t s){
  scatter<<<dim3((H/8+255)/256,rows),256,0,s>>>((const __nv_bfloat16*)x,slots,(__nv_bfloat16*)out);
}
}
// ---- Batched prefill (--prefill-chunk) row kernels. The RMS, mHC promote/stats and Sinkhorn bodies are
// copied from libds41_dense (src/ops.cu) without its M<=8 validation; launches keep the M=1 reduction
// geometry, so every row reduces exactly as the per-row path does.
namespace ds41e::prefill {
namespace rows_detail {
using bf16=__nv_bfloat16;
__device__ __forceinline__ float blocksum(float sum,float* sh,int width){int tid=threadIdx.x;sh[tid]=sum;__syncthreads();
 for(int d=width/2;d>=32;d>>=1){if(tid%width<d){sum=__fadd_rn(sum,sh[tid+d]);sh[tid]=sum;}__syncthreads();}
 for(int d=16;d;d>>=1)sum=__fadd_rn(sum,__shfl_down_sync(0xffffffff,sum,d));if(tid%width==0)sh[tid]=sum;__syncthreads();
 for(int d=(blockDim.x/width)/2;d;d>>=1){if(tid%(width)==0&&tid/width<d){sum=__fadd_rn(sum,sh[tid+d*width]);sh[tid]=sum;}__syncthreads();}
 return sh[0];
}
int geometry(int M,int K,int& width){int height=1;while(height*2<=M&&height*2<=16)height*=2;int n=1;while(n*2<=K/4&&n*2<=512)n*=2;width=n<512/height?n:512/height;return K/width>=height*16?width*height:width;}
__global__ void rms(const bf16*x,const bf16*w,bf16*y,int M,int K,float eps,int width){DS41_PDL_WAIT();
 __shared__ float sums[512];int tid=threadIdx.x,row=blockIdx.x;if(row>=M)return;
 const bf16*xr=x+size_t(row)*K;bf16*yr=y+size_t(row)*K;
 float v[4]={0,0,0,0};
 for(int i=tid*4;i<K;i+=blockDim.x*4){
  #pragma unroll
  for(int j=0;j<4;++j)if(i+j<K){float z=__bfloat162float(xr[i+j]);v[j]=__fadd_rn(v[j],__fmul_rn(z,z));}
 }
 float sum=blocksum(__fadd_rn(__fadd_rn(__fadd_rn(v[0],v[1]),v[2]),v[3]),sums,width);
 if(!tid)sums[0]=rsqrtf(__fadd_rn(__fmul_rn(sum,1.f/K),eps));__syncthreads();
 for(int i=tid;i<K;i+=blockDim.x)yr[i]=__float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(xr[i]),sums[0]),__bfloat162float(w[i])));
}
__device__ float sum4(float v){v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,2));return __fadd_rn(v,__shfl_xor_sync(0xffffffff,v,1));}
__device__ float colsum4(float v){v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,8));return __fadd_rn(v,__shfl_xor_sync(0xffffffff,v,4));}
__global__ void sinkhorn(const float*m,const float*s,const float*b,float*pre,float*post,float*comb,int M,float eps,const float* rstd){DS41_PDL_WAIT();
 int row=blockIdx.x,lane=threadIdx.x;if(row>=M)return;
 float z=lane<24?m[row*24+lane]:0.f;if(rstd)z=__fmul_rn(z,rstd[row]);
 if(lane<4){pre[row*4+lane]=__fadd_rn(1.f/(1.f+expf(-__fmaf_rn(z,s[0],b[lane]))),eps);float p=m[row*24+4+lane];if(rstd)p=__fmul_rn(p,rstd[row]);post[row*4+lane]=__fmul_rn(2.f,1.f/(1.f+expf(-__fmaf_rn(p,s[1],b[4+lane]))));}
 float q=lane<16?m[row*24+8+lane]:0.f;if(rstd)q=__fmul_rn(q,rstd[row]);float v=__fmaf_rn(q,s[2],b[8+(lane&15)]);
 float mx=fmaxf(v,__shfl_xor_sync(0xffffffff,v,1));mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
 v=expf(v-mx);v=__fadd_rn(v/sum4(v),eps);v=v/__fadd_rn(colsum4(v),eps);
 for(int it=1;it<20;++it){v=v/__fadd_rn(sum4(v),eps);v=v/__fadd_rn(colsum4(v),eps);}
 if(lane<16)comb[row*16+lane]=v;
}
__global__ void promote_stats(const bf16*x,float*y,float*rstd,int M,int K,float eps,int width){DS41_PDL_WAIT();__shared__ float sh[512];int row=blockIdx.x,tid=threadIdx.x;float v[4]={0,0,0,0};
 const bf16*xr=x+size_t(row)*K;float*yr=y+size_t(row)*K;
 for(int i=tid*4;i<K;i+=blockDim.x*4)for(int j=0;j<4;++j)if(i+j<K){float a=__bfloat162float(xr[i+j]);yr[i+j]=a;v[j]=__fadd_rn(v[j],__fmul_rn(a,a));}
 float sum=blocksum(__fadd_rn(__fadd_rn(__fadd_rn(v[0],v[1]),v[2]),v[3]),sh,width);if(!tid)rstd[row]=rsqrtf(__fadd_rn(__fmul_rn(sum,1.f/K),eps));
}
// s0ma change 94: select_rows' choices, one warp a row (as hotpath::route_plan_rows): each lane holds 12 of the 384
// biased scores; six warp-wide picks of the greatest (ties: the lower expert), each taken before the next. Then the
// same weights, summed in the same order by lane 0. The same ids and weights, bit for bit.
__global__ void select_rows_warp(const float* biased,const float* unbiased,int* ids,float* weights,int rows){DS41_PDL_WAIT();
  const int r=int((size_t(blockIdx.x)*blockDim.x+threadIdx.x)>>5),lane=threadIdx.x&31;
  if(r>=rows)return;
  const float* b=biased+size_t(r)*384;
  float v[12];
  #pragma unroll
  for(int i=0;i<12;++i)v[i]=b[lane+32*i];
  unsigned taken=0;int sel[6];
  #pragma unroll
  for(int k=0;k<6;++k){
    float bv=0.f;int bi=0x7fffffff;bool have=false;
    #pragma unroll
    for(int i=0;i<12;++i){
      if((taken>>i)&1u)continue;
      const int e=lane+32*i;const float x=v[i];
      if(!have||x>bv||(x==bv&&e<bi)){bv=x;bi=e;have=true;}
    }
    for(int d=16;d;d>>=1){
      const float ov=__shfl_xor_sync(0xffffffffu,bv,d);const int oi=__shfl_xor_sync(0xffffffffu,bi,d);
      const int oh=__shfl_xor_sync(0xffffffffu,int(have),d);
      if(oh&&(!have||ov>bv||(ov==bv&&oi<bi))){bv=ov;bi=oi;have=true;}
    }
    sel[k]=bi;
    if((bi&31)==lane)taken|=1u<<(bi>>5);
  }
  if(lane)return;
  const float* u=unbiased+size_t(r)*384;
  for(int k=0;k<6;++k)ids[r*6+k]=sel[k];
  float s4[4]={0,0,0,0};for(int k=0;k<6;++k)s4[k%4]=__fadd_rn(s4[k%4],u[sel[k]]);
  float sum=__fadd_rn(__fadd_rn(s4[0],s4[2]),__fadd_rn(s4[1],s4[3]));
  sum=__fadd_rn(sum,1e-20f);
  for(int k=0;k<6;++k)weights[r*6+k]=__fmul_rn(u[sel[k]]/sum,1.5f);
}
// s0ma change 94: libds41_dense's engram gate (ops.cu) for up to 8 prompt rows in one launch, in place: block b is
// row rows[b/4]'s hyper-connection stream b%4. 128 threads a block, the reduction ds41_dense_engram_gate runs for one
// row (M=1: height 4, width 128), so every row's gate and output are bit for bit the per-row call's.
struct EngramRows{int r[8];};
__global__ void engram_rows(bf16* h,EngramRows rows,const bf16* kv,const bf16* qw,const bf16* kw,int K,float eps){DS41_PDL_WAIT();
 __shared__ float sh[3][512];const int t=blockIdx.x/4,j=blockIdx.x%4,tid=threadIdx.x;
 bf16* hr=h+(size_t(rows.r[t])*4+j)*K;
 const bf16* key=kv+size_t(t)*5*K+size_t(j)*K;const bf16* value=kv+size_t(t)*5*K+size_t(4)*K;
 float v[3][4]={{0,0,0,0},{0,0,0,0},{0,0,0,0}};
 for(int i=tid*4;i<K;i+=blockDim.x*4)for(int q=0;q<4;++q)if(i+q<K){int k=i+q;float a=__bfloat162float(hr[k]),b=__bfloat162float(key[k]);float w=__fmul_rn(__bfloat162float(qw[j*K+k]),__bfloat162float(kw[j*K+k]));
  v[0][q]=__fadd_rn(v[0][q],__fmul_rn(a,a));v[1][q]=__fadd_rn(v[1][q],__fmul_rn(b,b));v[2][q]=__fadd_rn(v[2][q],__fmul_rn(__fmul_rn(a,w),b));}
 float sum[3];for(int r=0;r<3;++r){sum[r]=__fadd_rn(__fadd_rn(__fadd_rn(v[r][0],v[r][1]),v[r][2]),v[r][3]);sh[r][tid]=sum[r];}__syncthreads();
 for(int d=blockDim.x/2;d>=32;d>>=1){if(tid<d)for(int r=0;r<3;++r){sum[r]=__fadd_rn(sum[r],sh[r][tid+d]);sh[r][tid]=sum[r];}__syncthreads();}
 if(tid<32){for(int d=16;d;d>>=1)for(int r=0;r<3;++r)sum[r]=__fadd_rn(sum[r],__shfl_down_sync(0xffffffff,sum[r],d));
  if(!tid){float rstd=__fmul_rn(rsqrtf(__fadd_rn(__fmul_rn(sum[0],1.f/K),eps)),rsqrtf(__fadd_rn(__fmul_rn(sum[1],1.f/K),eps)));float dot=__fmul_rn(__fmul_rn(sum[2],rstd),1.f/sqrtf(float(K)));float gate=1.f/(1.f+expf(-copysignf(sqrtf(fmaxf(fabsf(dot),1e-6f)),dot)));sh[0][0]=gate;}}
 __syncthreads();for(int k=tid;k<K;k+=blockDim.x)hr[k]=__float2bfloat16_rn(__fadd_rn(__bfloat162float(hr[k]),__fmul_rn(sh[0][0],__bfloat162float(value[k]))));
}
__global__ void select_rows(const float* biased,const float* unbiased,int* ids,float* weights,int rows){DS41_PDL_WAIT();
  int r=blockIdx.x;if(r>=rows||threadIdx.x)return;
  biased+=size_t(r)*384;unbiased+=size_t(r)*384;ids+=r*6;weights+=r*6;
  for(int k=0;k<6;++k){int best=-1;
    for(int e=0;e<384;++e){bool seen=false;for(int j=0;j<k;++j)seen|=ids[j]==e;
      if(!seen&&(best<0||biased[e]>biased[best]||(biased[e]==biased[best]&&e<best)))best=e;}
    ids[k]=best;
  }
  float v[4]={0,0,0,0};for(int k=0;k<6;++k)v[k%4]=__fadd_rn(v[k%4],unbiased[ids[k]]);
  float sum=__fadd_rn(__fadd_rn(v[0],v[2]),__fadd_rn(v[1],v[3]));
  sum=__fadd_rn(sum,1e-20f);
  for(int k=0;k<6;++k)weights[k]=__fmul_rn(unbiased[ids[k]]/sum,1.5f);
}
}
int rms_rows(const void* x,const void* w,void* y,int M,int K,float eps,cudaStream_t s){
  if(!x||!w||!y||M<1||K<128||K%4)return cudaErrorInvalidValue;
  int width,threads=rows_detail::geometry(1,K,width);
  rows_detail::rms<<<M,threads,0,s>>>((const rows_detail::bf16*)x,(const rows_detail::bf16*)w,(rows_detail::bf16*)y,M,K,eps,width);
  return cudaGetLastError();
}
int hc_mixes_rows(void* blas,const void* h,const float* fn,const float* scale,const float* base,float* pre,float* post,
    float* comb,float* promoted,float* mixes,float* rstd,int M,int K,float neps,float heps,cudaStream_t s){
  if(!blas||!h||M<1||K<32||K%32)return cudaErrorInvalidValue;
  int width,threads=rows_detail::geometry(1,K*4,width);
  rows_detail::promote_stats<<<M,threads,0,s>>>((const rows_detail::bf16*)h,promoted,rstd,M,K*4,neps,width);
  int rc=cudaGetLastError();if(rc)return rc;
  rc=ds41_dense_cublas(blas,promoted,fn,mixes,M,24,K*4,1,1,s);if(rc)return rc;
  rows_detail::sinkhorn<<<M,32,0,s>>>(mixes,scale,base,pre,post,comb,M,heps,rstd);
  return cudaGetLastError();
}
void select_routes_rows(const float* biased,const float* unbiased,int* ids,float* weights,int rows,cudaStream_t s){
  // s0ma change 94: one warp a row, 8 rows a block (DS41_PREFILL_SELECT_WARP=0: the one-thread scan)
  static const bool warp=[]{const char* v=std::getenv("DS41_PREFILL_SELECT_WARP");return !(v&&v[0]=='0');}();
  if(warp)rows_detail::select_rows_warp<<<(rows+7)/8,256,0,s>>>(biased,unbiased,ids,weights,rows);
  else rows_detail::select_rows<<<rows,32,0,s>>>(biased,unbiased,ids,weights,rows);
}
int engram_gate_rows(void* h,const int* rows,int count,const void* kv,const void* qw,const void* kw,int K,float eps,
    cudaStream_t s){
  if(!h||!rows||count<1||count>8||!kv||!qw||!kw||K<128||K%4)return cudaErrorInvalidValue;
  rows_detail::EngramRows r{};for(int i=0;i<count;++i)r.r[i]=rows[i];
  rows_detail::engram_rows<<<count*4,128,0,s>>>((rows_detail::bf16*)h,r,(const rows_detail::bf16*)kv,
      (const rows_detail::bf16*)qw,(const rows_detail::bf16*)kw,K,eps);
  return cudaGetLastError();
}
// Token-major grouped BF16 einsum x[M,G,K] . w[G,N,K]^T -> y[M,G,N] (ds41_dense_wo_a without its M<=8 cap).
int wo_a_rows(void* blas,const void* x,const void* w,void* y,int M,int N,int K,int G,cudaStream_t s){
  auto h=(cublasHandle_t)blas;cudaStream_t cur=nullptr;auto status=cublasGetStream(h,&cur)==CUBLAS_STATUS_SUCCESS&&cur==s?CUBLAS_STATUS_SUCCESS:cublasSetStream(h,s);   // s0ma change 39: keep the workspaceif(status!=CUBLAS_STATUS_SUCCESS)return 10000+status;
  status=cublasSetMathMode(h,CUBLAS_DEFAULT_MATH);if(status!=CUBLAS_STATUS_SUCCESS)return 10000+status;
  float alpha=1.f,beta=0.f;
  status=cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,w,CUDA_R_16BF,K,(long long)N*K,x,CUDA_R_16BF,G*K,K,
      &beta,y,CUDA_R_16BF,G*N,N,G,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
  return status==CUBLAS_STATUS_SUCCESS?0:10000+status;
}
// s0ma change 99 (drafter-training captures): per row of logits [M, V], the K largest (descending, lower id first on
// ties) as log-probabilities, and the log of the probability outside them. One block a row.
namespace topk_detail {
constexpr int T=512;
__device__ void reduce_max(float &v,int &id,float *sv,int *si){
  const int t=threadIdx.x;sv[t]=v;si[t]=id;__syncthreads();
  for(int d=T/2;d;d>>=1){if(t<d){float a=sv[t],b=sv[t+d];int ia=si[t],ib=si[t+d];
    if(ib>=0&&(ia<0||b>a||(b==a&&ib<ia))){sv[t]=b;si[t]=ib;}}__syncthreads();}
  v=sv[0];id=si[0];__syncthreads();
}
__global__ void __launch_bounds__(T) topk_logprobs(const float*logits,int V,int K,int*ids,float*lp,float*rest){
  __shared__ float sv[T];__shared__ int si[T];__shared__ double sd[T];
  const float*x=logits+size_t(blockIdx.x)*V;const int t=threadIdx.x;
  float m=-INFINITY;for(int i=t;i<V;i+=T)m=fmaxf(m,x[i]);
  int dummy=0;reduce_max(m,dummy,sv,si);
  double z=0;for(int i=t;i<V;i+=T)z+=exp(double(x[i])-double(m));
  sd[t]=z;__syncthreads();for(int d=T/2;d;d>>=1){if(t<d)sd[t]+=sd[t+d];__syncthreads();}
  const double lse=double(m)+log(sd[0]);__syncthreads();
  float pv=INFINITY;int pid=-1;double mass=0;
  for(int k=0;k<K;++k){
    float bv=-INFINITY;int bid=-1;
    for(int i=t;i<V;i+=T){const float v=x[i];
      const bool below=pid<0||v<pv||(v==pv&&i>pid);
      if(below&&(bid<0||v>bv||(v==bv&&i<bid))){bv=v;bid=i;}}
    reduce_max(bv,bid,sv,si);
    if(bid<0)bid=0;
    const double l=double(bv)-lse;mass+=exp(l);
    if(t==0){ids[size_t(blockIdx.x)*K+k]=bid;lp[size_t(blockIdx.x)*K+k]=float(l);}
    pv=bv;pid=bid;
  }
  if(t==0)rest[blockIdx.x]=float(log(fmax(1.0-mass,1e-30)));
}
__global__ void __launch_bounds__(T) score_topk_logprobs_k(const float*logits,int V,int K,const int*next_ids,int*ids,float*lp,float*next_lp){
  __shared__ float sv[T];__shared__ int si[T];__shared__ double sd[T];
  const float*x=logits+size_t(blockIdx.x)*V;const int t=threadIdx.x;
  float m=-INFINITY;for(int i=t;i<V;i+=T)m=fmaxf(m,x[i]);
  int dummy=0;reduce_max(m,dummy,sv,si);
  double z=0;for(int i=t;i<V;i+=T)z+=exp(double(x[i])-double(m));
  sd[t]=z;__syncthreads();for(int d=T/2;d;d>>=1){if(t<d)sd[t]+=sd[t+d];__syncthreads();}
  const double lse=double(m)+log(sd[0]);__syncthreads();
  if(t==0&&next_ids&&next_lp){
    const int nid=next_ids[blockIdx.x];
    next_lp[blockIdx.x]=(nid>=0&&nid<V)?float(double(x[nid])-lse):-INFINITY;
  }
  float pv=INFINITY;int pid=-1;
  for(int k=0;k<K;++k){
    float bv=-INFINITY;int bid=-1;
    for(int i=t;i<V;i+=T){const float v=x[i];
      const bool below=pid<0||v<pv||(v==pv&&i>pid);
      if(below&&(bid<0||v>bv||(v==bv&&i<bid))){bv=v;bid=i;}}
    reduce_max(bv,bid,sv,si);
    if(bid<0)bid=0;
    const double l=double(bv)-lse;
    if(t==0){ids[size_t(blockIdx.x)*K+k]=bid;lp[size_t(blockIdx.x)*K+k]=float(l);}
    pv=bv;pid=bid;
  }
}
}
int topk_logprobs(const float* logits,int M,int V,int K,int* ids,float* lp,float* rest,cudaStream_t s){
  if(!logits||!ids||!lp||!rest||M<1||V<1||K<1||K>V)return cudaErrorInvalidValue;
  topk_detail::topk_logprobs<<<M,topk_detail::T,0,s>>>(logits,V,K,ids,lp,rest);
  return cudaGetLastError();
}
int score_topk_logprobs(const float* logits,int M,int V,int K,const int* next_ids,int* ids,float* lp,float* next_lp,cudaStream_t s){
  if(!logits||!ids||!lp||M<1||V<1||K<1||K>V)return cudaErrorInvalidValue;
  topk_detail::score_topk_logprobs_k<<<M,topk_detail::T,0,s>>>(logits,V,K,next_ids,ids,lp,next_lp);
  return cudaGetLastError();
}
}
