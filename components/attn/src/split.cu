#include "ds41/attention.h"
#include "split_attention.cuh"
extern "C" int ds41_attn_sparse_split(const void*q,const void*kv,const float*sink,const int*idx,void*out,float*scores,int rows,int k,int heads,void*st){
 if(!q||!kv||!sink||!idx||!out||!scores||rows<1||k<1||k>640||(heads!=4&&heads!=8&&heads!=16))return cudaErrorInvalidValue;
 static cudaError_t eq=cudaFuncSetAttribute(ds41_qk_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,81920);if(eq)return eq;
 static cudaError_t ep=cudaFuncSetAttribute(ds41_pv_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,69632);if(ep)return ep;
 ds41_qk_kernel<<<dim3(rows,64/heads,(k+63)/64),256,81920,(cudaStream_t)st>>>((const bfloat16_t*)q,(const bfloat16_t*)kv,idx,scores,heads,rows,k,k);
 cudaError_t e=cudaGetLastError();if(e)return e;
 ds41_pv_kernel<<<dim3(rows,64/heads),256,69632,(cudaStream_t)st>>>(sink,(const bfloat16_t*)kv,(bfloat16_t*)out,(const bfloat16_t*)q,idx,heads,rows,k,k,scores);return cudaGetLastError();
}
// s0ma change 146: ds41_attn_sparse_split on the caches themselves (kv_source.cuh); local_idx from ds41_attn_gather_index
extern "C" int ds41_attn_sparse_split_fused(const void*q,const ds41_attn_kv_source*s,const float*sink,const int*idx,void*out,float*scores,int rows,int k,int heads,void*st){
 if(!q||!s||!sink||!idx||!out||!scores||rows<1||k<1||k>640||(heads!=4&&heads!=8&&heads!=16)||k!=s->width+s->k||!s->swa)return cudaErrorInvalidValue;
 static cudaError_t eq=cudaFuncSetAttribute(ds41_qk_fused_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,81920);if(eq)return eq;
 static cudaError_t ep=cudaFuncSetAttribute(ds41_pv_fused_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,69632);if(ep)return ep;
 ds41_qk_fused_kernel<<<dim3(rows,64/heads,(k+63)/64),256,81920,(cudaStream_t)st>>>((const bfloat16_t*)q,nullptr,idx,scores,heads,rows,k,k,*s);
 cudaError_t e=cudaGetLastError();if(e)return e;
 ds41_pv_fused_kernel<<<dim3(rows,64/heads),256,69632,(cudaStream_t)st>>>(sink,nullptr,(bfloat16_t*)out,(const bfloat16_t*)q,idx,heads,rows,k,k,scores,*s);return cudaGetLastError();
}
// s0ma change 152: ds41_attn_sparse_split in one launch (ds41_qkpv_kernel); counts: rows * 64/heads zeroed slots,
// left zeroed
extern "C" int ds41_attn_sparse_qkpv(const void*q,const void*kv,const float*sink,const int*idx,void*out,float*scores,unsigned*counts,int rows,int k,int heads,void*st){
 if(!q||!kv||!sink||!idx||!out||!scores||!counts||rows<1||k<1||k>640||(heads!=4&&heads!=8&&heads!=16))return cudaErrorInvalidValue;
 static cudaError_t set=cudaFuncSetAttribute(ds41_qkpv_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,81920);if(set)return set;
 ds41_qkpv_kernel<<<dim3(rows,64/heads,(k+63)/64),256,81920,(cudaStream_t)st>>>(sink,(const bfloat16_t*)kv,(bfloat16_t*)out,(const bfloat16_t*)q,idx,heads,rows,k,k,scores,counts);
 return cudaGetLastError();
}
// Single-launch direct-KV QK+PV without gather or local_idx buffer (bit-identical to gather + split).
extern "C" int ds41_attn_sparse_qkpv_direct(const void*q,const ds41_attn_kv_source*s,const float*sink,void*out,float*scores,unsigned*counts,int rows,int k,int heads,void*st){
 if(!q||!s||!sink||!out||!scores||!counts||rows<1||k<1||k>640||(heads!=4&&heads!=8&&heads!=16)||k!=s->width+s->k||!s->swa)return cudaErrorInvalidValue;
 static cudaError_t set=cudaFuncSetAttribute(ds41_qkpv_direct_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,81920);if(set)return set;
 ds41_qkpv_direct_kernel<<<dim3(rows,64/heads,(k+63)/64),256,81920,(cudaStream_t)st>>>(sink,(bfloat16_t*)out,(const bfloat16_t*)q,heads,rows,k,k,scores,counts,*s);
 return cudaGetLastError();
}
