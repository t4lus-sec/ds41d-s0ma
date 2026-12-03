// 0-ULP bit-for-bit check and timing benchmark for:
// 1) ds41_attn_sparse_qkpv_direct vs ds41_attn_gather_at + ds41_attn_sparse_split
// 2) ds41_attn_inv_rope_roundtrip_f8 vs ds41_dense_rope(inv=1) + ds41_attn_roundtrip(SWA_FP8)
// 3) ds41_attn_pack_ring_f8_at vs ds41_attn_pack(SWA_FP8) + ds41_attn_ring_write_at
#include "ds41/attention.h"
#include "ds41/dense.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { int e_ = int(x); if (e_) { std::printf("error %d at %s:%d\n", e_, __FILE__, __LINE__); std::exit(2); } } while (0)

int main() {
    std::mt19937 rng(157);
    auto unif = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };
    const int MAXR = 6, RING = 140, GCAP = 2048, K = 512, HEADS = 16;

    // 1) Direct-KV QK+PV check
    std::vector<__nv_bfloat16> hq(size_t(MAXR) * 64 * 512), hswa_bf(size_t(RING) * 512), hg_bf(size_t(GCAP) * 512);
    for (auto& v : hq) v = __float2bfloat16(unif(-1.f, 1.f));
    for (auto& v : hswa_bf) v = __float2bfloat16(unif(-1.f, 1.f));
    for (auto& v : hg_bf) v = __float2bfloat16(unif(-1.f, 1.f));
    std::vector<float> hsink(64), hfreq(size_t(MAXR) * 64);
    for (auto& v : hsink) v = unif(-2.f, 2.f);
    for (int i = 0; i < MAXR * 32; ++i) { float th = unif(-3.14f, 3.14f); hfreq[i*2] = cosf(th); hfreq[i*2+1] = sinf(th); }

    void *dq, *dswa_bf, *dswa, *dg_bf, *dg, *dgather, *do0, *do1;
    float *dsink, *dscores, *dfreq;
    int32_t *dtop, *dlocal;
    int64_t *dpos;
    unsigned *dcounts;
    CK(cudaMalloc(&dq, hq.size() * 2)); CK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dswa_bf, hswa_bf.size() * 2)); CK(cudaMemcpy(dswa_bf, hswa_bf.data(), hswa_bf.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dg_bf, hg_bf.size() * 2)); CK(cudaMemcpy(dg_bf, hg_bf.data(), hg_bf.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dswa, size_t(RING) * 528)); CK(cudaMalloc(&dg, size_t(GCAP) * 288));
    CK(ds41_attn_pack(dswa_bf, dswa, RING, DS41_SWA_FP8, 0));
    CK(ds41_attn_pack(dg_bf, dg, GCAP, DS41_GLOBAL_FP4, 0));
    CK(cudaMalloc(&dgather, size_t(MAXR) * (128 + K) * 512 * 2));
    CK(cudaMalloc(&do0, size_t(MAXR) * 64 * 512 * 2)); CK(cudaMalloc(&do1, size_t(MAXR) * 64 * 512 * 2));
    CK(cudaMalloc(&dsink, 64 * 4)); CK(cudaMemcpy(dsink, hsink.data(), 64 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dscores, size_t(MAXR) * 64 * (128 + K) * 4));
    CK(cudaMalloc(&dtop, size_t(MAXR) * K * 4)); CK(cudaMalloc(&dlocal, size_t(MAXR) * (128 + K) * 4));
    CK(cudaMalloc(&dpos, 8)); CK(cudaMalloc(&dcounts, MAXR * 4 * 4)); CK(cudaMemset(dcounts, 0, MAXR * 4 * 4));
    CK(cudaMalloc(&dfreq, hfreq.size() * 4)); CK(cudaMemcpy(dfreq, hfreq.data(), hfreq.size() * 4, cudaMemcpyHostToDevice));

    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    int failures = 0;
    std::printf("=== 1) Direct-KV QK+PV vs gather_at + sparse_split ===\n");
    std::printf("%4s %5s %10s %10s %8s  %s\n", "rows", "ratio", "old us", "direct us", "speedup", "check");
    for (int ratio : {1, 2}) {
        int64_t pos = 1200;
        CK(cudaMemcpy(dpos, &pos, 8, cudaMemcpyHostToDevice));
        std::vector<int32_t> htop(size_t(MAXR) * K);
        for (auto& v : htop) v = (rng() % 20 == 0) ? -1 : int(rng() % (pos / ratio));
        CK(cudaMemcpy(dtop, htop.data(), htop.size() * 4, cudaMemcpyHostToDevice));
        for (int rows : {1, 2, 4, 6}) {
            const size_t obytes = size_t(rows) * 64 * 512 * 2;
            CK(cudaMemset(do0, 0xaa, obytes)); CK(cudaMemset(do1, 0x55, obytes));
            CK(ds41_attn_gather_at(dswa, RING, dg, GCAP, dtop, K, dpos, rows, ratio, dgather, dlocal, 0));
            CK(ds41_attn_sparse_split(dq, dgather, dsink, dlocal, do0, dscores, rows, 128 + K, HEADS, 0));
            ds41_attn_kv_source src{dswa, RING, dg, GCAP, dtop, K, 0, dpos, ratio, 128, 0};
            CK(ds41_attn_sparse_qkpv_direct(dq, &src, dsink, do1, dscores, dcounts, rows, 128 + K, HEADS, 0));
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> r0(obytes / 2), r1(obytes / 2);
            CK(cudaMemcpy(r0.data(), do0, obytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r1.data(), do1, obytes, cudaMemcpyDeviceToHost));
            std::vector<unsigned> hc(rows * 4);
            CK(cudaMemcpy(hc.data(), dcounts, hc.size() * 4, cudaMemcpyDeviceToHost));
            bool zeroed = true; for (unsigned u : hc) zeroed = zeroed && u == 0;
            bool exact = std::memcmp(r0.data(), r1.data(), obytes) == 0 && zeroed;
            if (!exact) ++failures;

            const int reps = 150; float t0 = 0, t1 = 0;
            CK(cudaEventRecord(a));
            for (int i = 0; i < reps; ++i) {
                CK(ds41_attn_gather_at(dswa, RING, dg, GCAP, dtop, K, dpos, rows, ratio, dgather, dlocal, 0));
                CK(ds41_attn_sparse_split(dq, dgather, dsink, dlocal, do0, dscores, rows, 128 + K, HEADS, 0));
            }
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t0, a, b));
            CK(cudaEventRecord(a));
            for (int i = 0; i < reps; ++i)
                CK(ds41_attn_sparse_qkpv_direct(dq, &src, dsink, do1, dscores, dcounts, rows, 128 + K, HEADS, 0));
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t1, a, b));
            std::printf("%4d %5d %10.1f %10.1f %7.2fx  %s\n", rows, ratio, t0*1000/reps, t1*1000/reps, t0/t1,
                        exact ? "bit for bit" : "DIFFERS");
        }
    }

    // 2) Fused inverse-RoPE + SWA_FP8 roundtrip check
    std::printf("\n=== 2) Fused inv_rope + roundtrip_f8 ===\n");
    for (int rows : {1, 2, 4, 6}) {
        const size_t obytes = size_t(rows) * 64 * 512 * 2;
        CK(cudaMemcpy(do0, dq, obytes, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(do1, dq, obytes, cudaMemcpyDeviceToDevice));
        CK(ds41_dense_rope(do0, dfreq, rows, 64, 512, 64, 1, 0));
        CK(ds41_attn_roundtrip(do0, rows, 32768, DS41_SWA_FP8, 0));
        CK(ds41_attn_inv_rope_roundtrip_f8(do1, dfreq, rows, 0));
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> r0(obytes / 2), r1(obytes / 2);
        CK(cudaMemcpy(r0.data(), do0, obytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r1.data(), do1, obytes, cudaMemcpyDeviceToHost));
        bool exact = std::memcmp(r0.data(), r1.data(), obytes) == 0;
        if (!exact) ++failures;
        const int reps = 300; float t0 = 0, t1 = 0;
        CK(cudaEventRecord(a));
        for (int i = 0; i < reps; ++i) {
            CK(ds41_dense_rope(do0, dfreq, rows, 64, 512, 64, 1, 0));
            CK(ds41_attn_roundtrip(do0, rows, 32768, DS41_SWA_FP8, 0));
        }
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t0, a, b));
        CK(cudaEventRecord(a));
        for (int i = 0; i < reps; ++i) CK(ds41_attn_inv_rope_roundtrip_f8(do1, dfreq, rows, 0));
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t1, a, b));
        std::printf("rows=%d: old=%.1f us fused=%.1f us (%.2fx)  %s\n", rows, t0*1000/reps, t1*1000/reps, t0/t1,
                    exact ? "bit for bit" : "DIFFERS");
    }

    // 3) Fused pack_ring_f8_at check
    std::printf("\n=== 3) Fused pack_ring_f8_at ===\n");
    void *ring0, *ring1, *packed;
    CK(cudaMalloc(&ring0, size_t(RING) * 528)); CK(cudaMalloc(&ring1, size_t(RING) * 528));
    CK(cudaMalloc(&packed, size_t(MAXR) * 528));
    for (int rows : {1, 4, 6}) {
        int64_t pos = 137; CK(cudaMemcpy(dpos, &pos, 8, cudaMemcpyHostToDevice));
        CK(cudaMemset(ring0, 0x33, size_t(RING) * 528)); CK(cudaMemset(ring1, 0x33, size_t(RING) * 528));
        CK(ds41_attn_pack(dswa_bf, packed, rows, DS41_SWA_FP8, 0));
        CK(ds41_attn_ring_write_at(packed, ring0, 528, dpos, rows, RING, 0));
        CK(ds41_attn_pack_ring_f8_at(dswa_bf, ring1, dpos, rows, RING, 0));
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> r0(size_t(RING) * 528), r1(size_t(RING) * 528);
        CK(cudaMemcpy(r0.data(), ring0, r0.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r1.data(), ring1, r1.size(), cudaMemcpyDeviceToHost));
        bool exact = std::memcmp(r0.data(), r1.data(), r0.size()) == 0;
        if (!exact) ++failures;
        std::printf("rows=%d: %s\n", rows, exact ? "bit for bit" : "DIFFERS");
    }

    std::printf("\n%s\n", failures ? "FAILED" : "ALL BIT FOR BIT");
    return failures ? 1 : 0;
}
