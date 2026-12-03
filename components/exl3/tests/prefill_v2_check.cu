// 0-ULP bit-for-bit check and timing benchmark for prefill_rot_v2 (2-CTA/SM low-register streaming) vs prefill_rot.
#include <ds41/exl3.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

int main() {
    std::mt19937 rng(42);
    struct Shape { const char* name; int n, k; };
    const Shape shapes[] = {{"gate/up 2304x5120", 2304, 5120}, {"down 5120x2304", 5120, 2304}};
    const int MAXR = 256;
    __nv_bfloat16 *dx, *dy0, *dy1;
    half *drot;
    CK(cudaMalloc(&dx, size_t(MAXR) * 5120 * 2));
    CK(cudaMalloc(&drot, size_t(MAXR) * 5120 * 2));
    CK(cudaMalloc(&dy0, size_t(MAXR) * 5120 * 2));
    CK(cudaMalloc(&dy1, size_t(MAXR) * 5120 * 2));
    std::vector<__nv_bfloat16> hx(size_t(MAXR) * 5120);
    for (auto& v : hx) v = __float2bfloat16(std::uniform_real_distribution<float>(-1.f, 1.f)(rng));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

    ds41::DeviceExpert* dtab;
    ds41::GemmJob *dj0, *dj1;
    CK(cudaMalloc(&dtab, sizeof(ds41::DeviceExpert)));
    CK(cudaMalloc(&dj0, sizeof(ds41::GemmJob)));
    CK(cudaMalloc(&dj1, sizeof(ds41::GemmJob)));
    cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));

    int failures = 0;
    std::printf("%-18s %4s %4s %9s %9s %8s  %s\n", "shape", "bits", "rows", "v1 us", "v2 us", "speedup", "check");
    for (const auto& sh : shapes) {
        for (int bits : {2, 3, 4, 5}) {
            const size_t words = size_t(sh.k / 16) * (sh.n / 16) * 8 * bits;
            std::vector<uint32_t> tr(words);
            for (auto& w : tr) w = rng();
            std::vector<half> sc(sh.k + sh.n);
            for (auto& v : sc) v = __float2half((rng() & 1 ? 1.f : -1.f) * 0.05f);
            uint32_t* dtr; half* dsc;
            CK(cudaMalloc(&dtr, words * 4)); CK(cudaMalloc(&dsc, (sh.k + sh.n) * 2));
            CK(cudaMemcpy(dtr, tr.data(), words * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsc, sc.data(), (sh.k + sh.n) * 2, cudaMemcpyHostToDevice));
            ds41::DeviceExpert htab{};
            htab.gate = reinterpret_cast<const uint8_t*>(dtr);
            htab.gate_scale = reinterpret_cast<const uint8_t*>(dsc);
            CK(cudaMemcpy(dtab, &htab, sizeof(htab), cudaMemcpyHostToDevice));

            for (int rows : {1, 17, 64, 128, 256}) {
                ds41::GemmJob j0{ds41::ExpertId(0), rows, reinterpret_cast<const uint8_t*>(dx), nullptr, dy0};
                ds41::GemmJob j1{ds41::ExpertId(0), rows, reinterpret_cast<const uint8_t*>(dx), nullptr, dy1};
                CK(cudaMemcpy(dj0, &j0, sizeof(j0), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dj1, &j1, sizeof(j1), cudaMemcpyHostToDevice));
                CK(ds41::exl3_prefill_rotate(dtab, dj0, ds41::Projection::Gate, ds41::Projection::Gate, sh.k, rows, drot, nullptr, 0));

                const size_t out_bytes = size_t(rows) * sh.n * 2;
                CK(cudaMemset(dy0, 0xaa, out_bytes));
                CK(cudaMemset(dy1, 0x55, out_bytes));
                ds41::exl3_prefill_v2_config(0);
                CK(ds41::exl3_prefill_rotated(dtab, dj0, ds41::Projection::Gate, sh.n, sh.k, rows, bits, drot, 0));
                ds41::exl3_prefill_v2_config(1);
                CK(ds41::exl3_prefill_rotated(dtab, dj1, ds41::Projection::Gate, sh.n, sh.k, rows, bits, drot, 0));
                CK(cudaDeviceSynchronize());

                std::vector<uint16_t> h0(out_bytes / 2), h1(out_bytes / 2);
                CK(cudaMemcpy(h0.data(), dy0, out_bytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h1.data(), dy1, out_bytes, cudaMemcpyDeviceToHost));
                const bool exact = std::memcmp(h0.data(), h1.data(), out_bytes) == 0;
                if (!exact) ++failures;

                const int reps = rows >= 128 ? 60 : 120;
                float t0 = 0.f, t1 = 0.f;
                ds41::exl3_prefill_v2_config(0);
                CK(cudaEventRecord(ev0));
                for (int r = 0; r < reps; ++r)
                    CK(ds41::exl3_prefill_rotated(dtab, dj0, ds41::Projection::Gate, sh.n, sh.k, rows, bits, drot, 0));
                CK(cudaEventRecord(ev1)); CK(cudaEventSynchronize(ev1)); CK(cudaEventElapsedTime(&t0, ev0, ev1));

                ds41::exl3_prefill_v2_config(1);
                CK(cudaEventRecord(ev0));
                for (int r = 0; r < reps; ++r)
                    CK(ds41::exl3_prefill_rotated(dtab, dj1, ds41::Projection::Gate, sh.n, sh.k, rows, bits, drot, 0));
                CK(cudaEventRecord(ev1)); CK(cudaEventSynchronize(ev1)); CK(cudaEventElapsedTime(&t1, ev0, ev1));

                const double us0 = t0 * 1000.0 / reps, us1 = t1 * 1000.0 / reps;
                std::printf("%-18s K%-3d %4d %9.1f %9.1f %7.2fx  %s\n",
                            sh.name, bits, rows, us0, us1, us0 / us1, exact ? "bit for bit" : "DIFFERS");
            }
            cudaFree(dtr); cudaFree(dsc);
        }
    }
    std::printf("%s\n", failures ? "FAILED" : "ALL BIT FOR BIT");
    return failures ? 1 : 0;
}
