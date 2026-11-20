// s0ma change 152: ds41_attn_sparse_qkpv (the qk and pv kernels as one launch) against ds41_attn_sparse_split, on
// random gathered rows at decode and verify shapes: 1..6 rows, 16-head groups, widths 640 (128 window + 512
// compressed), 428 and 129, some entries masked (-1). Every output bit for bit, the counts left zeroed, twice in a row;
// then the time of each (back-to-back launches, as a layer issues them).
//
//   nvcc -O3 -std=c++17 -arch=sm_120a -ftz=false -DENABLE_BF16 -Icomponents/attn/include -I$TL/src \
//        -I$TL/3rdparty/cutlass/include components/attn/tests/qkpv_check.cu components/attn/src/split.cu \
//        -o /tmp/qkpv_check && /tmp/qkpv_check
//   (TL: the tilelang package ds41d's build uses, build/deps/tilelang)
#include "ds41/attention.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { int e_ = int(x); if (e_) { std::printf("error %d at %s:%d\n", e_, __FILE__, __LINE__); std::exit(2); } } while (0)

static std::mt19937 rng(152);
static float unif(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

int main() {
  const int MAXR = 6, MAXK = 640, HEADS = 16;
  std::vector<__nv_bfloat16> hq(size_t(MAXR) * 64 * 512), hkv(size_t(MAXR) * MAXK * 512);
  for (auto& v : hq) v = __float2bfloat16(unif(-1.f, 1.f));
  for (auto& v : hkv) v = __float2bfloat16(unif(-1.f, 1.f));
  std::vector<float> hsink(64);
  for (auto& v : hsink) v = unif(-2.f, 2.f);
  void *q, *kv, *o0, *o1; float *sink, *scores; int* idx; unsigned* counts;
  CK(cudaMalloc(&q, hq.size() * 2)); CK(cudaMalloc(&kv, hkv.size() * 2));
  CK(cudaMalloc(&o0, size_t(MAXR) * 64 * 512 * 2)); CK(cudaMalloc(&o1, size_t(MAXR) * 64 * 512 * 2));
  CK(cudaMalloc(&sink, 64 * 4)); CK(cudaMalloc(&scores, size_t(MAXR) * 64 * MAXK * 4));
  CK(cudaMalloc(&idx, size_t(MAXR) * MAXK * 4)); CK(cudaMalloc(&counts, MAXR * 4 * 4));
  CK(cudaMemset(counts, 0, MAXR * 4 * 4));
  CK(cudaMemcpy(q, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(kv, hkv.data(), hkv.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sink, hsink.data(), 64 * 4, cudaMemcpyHostToDevice));
  int failures = 0;
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  std::printf("%4s %5s %10s %10s  %s\n", "rows", "width", "split us", "qkpv us", "check");
  for (int k : {640, 428, 129}) for (int rows = 1; rows <= MAXR; ++rows) {
    // local index: entry j of row r points at a random slot of the row's block, about 1 in 16 masked
    std::vector<int32_t> hidx(size_t(rows) * k);
    for (auto& v : hidx) v = (rng() % 16 == 0) ? -1 : int(rng() % k);
    CK(cudaMemcpy(idx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
    const size_t bytes = size_t(rows) * 64 * 512 * 2;
    std::vector<uint16_t> r0(bytes / 2), r1(bytes / 2);
    CK(cudaMemset(o0, 0xff, bytes)); CK(cudaMemset(o1, 0xff, bytes));
    CK(ds41_attn_sparse_split(q, kv, sink, idx, o0, scores, rows, k, HEADS, 0));
    bool same = true, zeroed = true;
    for (int rep = 0; rep < 2; ++rep) {
      CK(ds41_attn_sparse_qkpv(q, kv, sink, idx, o1, scores, counts, rows, k, HEADS, 0));
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(r0.data(), o0, bytes, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(r1.data(), o1, bytes, cudaMemcpyDeviceToHost));
      same = same && std::memcmp(r0.data(), r1.data(), bytes) == 0;
      std::vector<unsigned> hc(rows * 4);
      CK(cudaMemcpy(hc.data(), counts, hc.size() * 4, cudaMemcpyDeviceToHost));
      for (unsigned v : hc) zeroed = zeroed && v == 0;
      CK(cudaMemset(o1, 0xff, bytes));
    }
    float t0, t1; const int reps = 200;
    CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) CK(ds41_attn_sparse_split(q, kv, sink, idx, o0, scores, rows, k, HEADS, 0));
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t0, a, b));
    CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) CK(ds41_attn_sparse_qkpv(q, kv, sink, idx, o1, scores, counts, rows, k, HEADS, 0));
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t1, a, b));
    std::printf("%4d %5d %10.1f %10.1f  %s\n", rows, k, t0 * 1000 / reps, t1 * 1000 / reps,
                same && zeroed ? "bit for bit" : !same ? "DIFFERS" : "counts left set");
    if (!same || !zeroed) ++failures;
  }
  std::printf("%s\n", failures ? "FAILED" : "all bit for bit");
  return failures ? 1 : 0;
}
