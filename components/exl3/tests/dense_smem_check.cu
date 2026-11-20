// s0ma change 150: decode_splitk_smem (DS41_EXL3_DENSE_SMEM) against decode_splitk, bit for bit, and their times.
// Sero's wo_a (8 slices of 1024 x 4096 at K5, rows of 32,768 in and 8,192 out) and wo_b (5120 x 8192 at K4), random
// trellis words, scales and inputs, 1..4 rows; every (warps across a tile, slices in flight) setting. Then each launch
// cold (after a 256 MiB L2 flush) and warm, against a plain read of as many bytes.
//
//   nvcc -O2 -std=c++17 -gencode arch=compute_120a,code=sm_120a -Icomponents/exl3/include -Icomponents/moe/include \
//        -Icomponents/exl3/src components/exl3/tests/dense_smem_check.cu components/exl3/src/exl3.cu -o /tmp/dense_smem_check
#include <ds41/exl3.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

__global__ void flush_l2(uint4* p, size_t n, unsigned v) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        p[i] = make_uint4(v, v + 1, v + 2, v + 3);
}
__global__ void stream_read(const uint4* p, size_t n, unsigned* sink) {
    unsigned acc = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) *sink = acc;
}
static uint4* g_flush; static size_t g_flush_n; static unsigned g_flush_v = 1;
static void flush() { flush_l2<<<1024, 256>>>(g_flush, g_flush_n, g_flush_v++); CK(cudaGetLastError()); }
template <class F> static void time_it(F launch, double& cold, double& warm, int reps = 40) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    launch(); CK(cudaDeviceSynchronize());
    std::vector<float> each;
    for (int i = 0; i < reps; ++i) {
        flush();
        CK(cudaEventRecord(a)); launch(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); each.push_back(ms);
    }
    std::sort(each.begin(), each.end());
    cold = 0; for (int i = reps / 10; i < reps - reps / 10; ++i) cold += each[i]; cold = cold * 1000.0 / (reps - 2 * (reps / 10));
    CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) launch(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); warm = ms * 1000.0 / reps;
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
}

struct Case { const char* name; int n, k, bits, groups, xs, os, gx, go; };

int main() {
    g_flush_n = (size_t(256) << 20) / 16; CK(cudaMalloc(&g_flush, g_flush_n * 16));
    uint4* rd; const size_t rd_bytes = size_t(64) << 20; CK(cudaMalloc(&rd, rd_bytes)); CK(cudaMemset(rd, 1, rd_bytes));
    unsigned* sink; CK(cudaMalloc(&sink, 4));
    std::mt19937 rng(150);
    const Case cases[] = {{"wo_a 8x1024x4096 K5", 1024, 4096, 5, 8, 32768, 8192, 4096, 1024},
                          {"wo_b 5120x8192 K4", 5120, 8192, 4, 1, 0, 0, 0, 0}};
    // inputs: 4 rows of 32,768 BF16 values in [-1, 1)
    std::vector<__nv_bfloat16> hx(size_t(4) * 32768);
    for (auto& v : hx) v = __float2bfloat16(float(int(rng() % 2001) - 1000) / 1000.f);
    __nv_bfloat16 *x, *y0, *y1; CK(cudaMalloc(&x, hx.size() * 2)); CK(cudaMalloc(&y0, size_t(4) * 8192 * 2));
    CK(cudaMalloc(&y1, size_t(4) * 8192 * 2));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    float* partial; unsigned* counts; const size_t pf = size_t(16) << 20;
    CK(cudaMalloc(&partial, pf * 4)); CK(cudaMalloc(&counts, 1 << 16)); CK(cudaMemset(counts, 0, 1 << 16));
    const int settings[][2] = {{4, 4}, {4, 6}, {2, 4}, {2, 6}, {1, 4}, {1, 6}};
    int failures = 0;
    for (const auto& c : cases) {
        std::vector<ds41::DeviceExpert> tab(c.groups);
        size_t bytes = 0;
        for (int g = 0; g < c.groups; ++g) {
            const size_t words = size_t(c.k / 16) * (c.n / 16) * 8 * c.bits;
            std::vector<uint32_t> tr(words);
            for (auto& w : tr) w = rng();
            std::vector<half> sc(c.k + c.n);
            for (auto& v : sc) v = __float2half((rng() & 1 ? 1.f : -1.f) * (0.02f + float(rng() % 1000) / 25000.f));
            uint32_t* dtr; half* dsc;
            CK(cudaMalloc(&dtr, words * 4)); CK(cudaMalloc(&dsc, (c.k + c.n) * 2));
            CK(cudaMemcpy(dtr, tr.data(), words * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsc, sc.data(), (c.k + c.n) * 2, cudaMemcpyHostToDevice));
            tab[g].gate = reinterpret_cast<const uint8_t*>(dtr); tab[g].gate_scale = reinterpret_cast<const uint8_t*>(dsc);
            bytes += words * 4 + size_t(c.k + c.n) * 2;
        }
        ds41::DeviceExpert* dt; CK(cudaMalloc(&dt, tab.size() * sizeof(tab[0])));
        CK(cudaMemcpy(dt, tab.data(), tab.size() * sizeof(tab[0]), cudaMemcpyHostToDevice));
        const size_t slots = size_t(c.groups) * (c.n / 128);
        const size_t out_elems = size_t(4) * (c.os ? c.os : c.n);
        std::printf("\n%s (%.2f MB)\n%-22s %4s %9s %9s %9s  %s\n", c.name, bytes / 1e6, "kernel", "rows", "cold us", "warm us",
                    "floor us", "check");
        for (int m = 1; m <= 4; ++m) {
            ds41::GemmJob job{0, m, reinterpret_cast<const uint8_t*>(x), nullptr, nullptr};
            auto run = [&](__nv_bfloat16* out) {
                job.output = out;
                CK(ds41::exl3_dense(dt, job, c.n, c.k, c.bits, 0, c.xs, c.os, c.groups, c.gx, c.go, partial, pf, counts, slots));
            };
            ds41::exl3_dense_smem_config(0, 2, 6);
            CK(cudaMemset(y0, 0xff, out_elems * 2));
            run(y0); CK(cudaDeviceSynchronize());
            std::vector<uint16_t> ref(out_elems), got(out_elems);
            CK(cudaMemcpy(ref.data(), y0, out_elems * 2, cudaMemcpyDeviceToHost));
            double cold, warm, fc, fw;
            time_it([&] { run(y0); }, cold, warm);
            time_it([&] { stream_read<<<376, 256>>>(rd, std::min(bytes, rd_bytes) / 16, sink); CK(cudaGetLastError()); }, fc, fw);
            std::printf("%-22s %4d %9.1f %9.1f %9.1f\n", "decode_splitk", m, cold, warm, fc);
            for (const auto& s : settings) {
                ds41::exl3_dense_smem_config(1 << c.bits, s[0], s[1]);
                CK(cudaMemset(y1, 0xff, out_elems * 2));
                run(y1); CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(got.data(), y1, out_elems * 2, cudaMemcpyDeviceToHost));
                // compare the written rows' columns only (the rest of a wider row is the caller's)
                size_t diff = 0;
                for (int r = 0; r < m; ++r)
                    for (int g = 0; g < c.groups; ++g)
                        for (int col = 0; col < c.n; ++col) {
                            const size_t at = size_t(r) * (c.os ? c.os : c.n) + size_t(g) * c.go + col;
                            diff += ref[at] != got[at];
                        }
                // the counts must be left zeroed for the next launch
                std::vector<unsigned> hc(slots);
                CK(cudaMemcpy(hc.data(), counts, slots * 4, cudaMemcpyDeviceToHost));
                const bool zeroed = std::all_of(hc.begin(), hc.end(), [](unsigned v) { return v == 0; });
                time_it([&] { run(y1); }, cold, warm);
                char name[32]; std::snprintf(name, sizeof name, "smem wn %d st %d", s[0], s[1]);
                std::printf("%-22s %4d %9.1f %9.1f %9s  %s\n", name, m, cold, warm, "",
                            diff == 0 && zeroed ? "bit for bit" : diff ? "DIFFERS" : "counts left set");
                if (diff || !zeroed) { ++failures; if (diff) std::printf("  %zu of %d outputs differ\n", diff, m * c.groups * c.n); }
            }
        }
    }
    std::printf("\n%s\n", failures ? "FAILED" : "all bit for bit");
    return failures ? 1 : 0;
}
