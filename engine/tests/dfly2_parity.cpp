#include "ds41/dfly2.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
float bf16_to_f32(uint16_t u) {
  uint32_t v = uint32_t(u) << 16;
  float f = 0;
  std::memcpy(&f, &v, 4);
  return f;
}
void check_stats(const char *label, const std::vector<uint16_t> &got,
                 const std::vector<uint16_t> &ref) {
  double sum_abs = 0, max_abs = 0, dot = 0, ng = 0, nr = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    double a = bf16_to_f32(got[i]);
    double b = bf16_to_f32(ref[i]);
    double d = std::abs(a - b);
    sum_abs += d;
    if (d > max_abs) max_abs = d;
    dot += a * b;
    ng += a * a;
    nr += b * b;
  }
  double cos = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
  double mean_abs = sum_abs / got.size();
  double rms_ref = std::sqrt(nr / got.size());
  std::cout << label << ": cos=" << cos << " mean_abs=" << mean_abs
            << " rel=" << (mean_abs / (rms_ref + 1e-30))
            << " max_abs=" << max_abs << " rms_got=" << std::sqrt(ng / got.size())
            << " rms_ref=" << rms_ref << "\n";
  const char *ex = std::getenv("DS41_DFLY2_EXL3");
  const double min_cos = (ex && *ex && std::string(ex) != "0") ? 0.70 : 0.995;
  if (cos < min_cos) {
    throw std::runtime_error(std::string("PARITY FAILED on ") + label + " cos=" + std::to_string(cos));
  }
}
} // namespace

int main(int argc, char **argv) {
  const std::string dfly_dir = argc > 1 ? argv[1] : "./models/DS-V4.1-Flash-DFly2-B6";
  const std::string fixture = argc > 2 ? argv[2] : "/tmp/dfly2_ref/parity_fixture.bin";
  const std::string rope_bin = argc > 3 ? argv[3] : "./generated/rope.bin";

  std::ifstream f(fixture, std::ios::binary);
  if (!f) { std::cerr << "Cannot open " << fixture << "\n"; return 1; }
  int32_t committed = 0, n_ctx = 0, k_glob = 0;
  f.read(reinterpret_cast<char *>(&committed), 4);
  f.read(reinterpret_cast<char *>(&n_ctx), 4);
  f.read(reinterpret_cast<char *>(&k_glob), 4);
  std::vector<int32_t> ctx_valid(static_cast<size_t>(n_ctx));
  f.read(reinterpret_cast<char *>(ctx_valid.data()), std::streamsize(n_ctx) * 4);

  auto read_bf16 = [&](size_t elems) {
    std::vector<uint16_t> v(elems);
    f.read(reinterpret_cast<char *>(v.data()), std::streamsize(elems) * 2);
    if (!f) throw std::runtime_error("short fixture read");
    return v;
  };
  constexpr int H = 5120, HDIM = 512, B = 6;
  auto anchor_emb = read_bf16(H);
  auto mask_emb = read_bf16(H);
  auto prev_embs = read_bf16(5 * H);
  auto last_hidden = read_bf16(H);
  std::vector<uint16_t> ctx_kvs[3];
  for (int l = 0; l < 3; ++l) ctx_kvs[l] = read_bf16(size_t(n_ctx) * HDIM);
  auto ref_h_final = read_bf16(B * H);
  auto ref_h_corr = read_bf16(5 * H);

  // Load compressed half of rope.bin (first 2048 rows)
  std::ifstream rmf(rope_bin + ".json");
  auto rmeta = nlohmann::json::parse(rmf);
  const int64_t rope_rows = rmeta.at("rows").get<int64_t>();
  std::ifstream rf(rope_bin, std::ios::binary);
  rf.seekg(std::streamoff(rope_rows * 64 * 4), std::ios::beg);
  std::vector<float> rope_host(2048 * 64);
  rf.read(reinterpret_cast<char *>(rope_host.data()), std::streamsize(rope_host.size()) * 4);

  cudaStream_t stream = nullptr;
  cublasHandle_t blas = nullptr;
  cudaStreamCreate(&stream);
  cublasCreate(&blas);
  cublasSetStream(blas, stream);

  auto to_dev = [&](const void *src, size_t bytes) {
    void *p = nullptr;
    cudaMalloc(&p, bytes);
    cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, stream);
    return p;
  };
  void *d_valid = to_dev(ctx_valid.data(), ctx_valid.size() * 4);
  void *d_anchor = to_dev(anchor_emb.data(), anchor_emb.size() * 2);
  void *d_mask = to_dev(mask_emb.data(), mask_emb.size() * 2);
  void *d_prev = to_dev(prev_embs.data(), prev_embs.size() * 2);
  void *d_last = to_dev(last_hidden.data(), last_hidden.size() * 2);
  void *d_ctx[3] = {to_dev(ctx_kvs[0].data(), ctx_kvs[0].size() * 2),
                    to_dev(ctx_kvs[1].data(), ctx_kvs[1].size() * 2),
                    to_dev(ctx_kvs[2].data(), ctx_kvs[2].size() * 2)};
  void *d_rope = to_dev(rope_host.data(), rope_host.size() * 4);
  void *d_out_final = nullptr, *d_out_corr = nullptr;
  cudaMalloc(&d_out_final, B * H * 2);
  cudaMalloc(&d_out_corr, 5 * H * 2);

  ds41e::Dfly2Engine::Init init{};
  init.dir = dfly_dir;
  init.stream = stream;
  init.blas = blas;
  init.embed_bf16 = d_anchor; // dummy non-null pointer; parity_run uses explicit emb pointers
  ds41e::Dfly2Engine eng(init);

  // Warmup + parity check + timing!
  eng.parity_run(committed, n_ctx, static_cast<const int32_t *>(d_valid),
                 d_anchor, d_mask, d_prev, d_last, d_ctx, static_cast<const float *>(d_rope),
                 d_out_final, d_out_corr);

  std::vector<uint16_t> got_final(B * H), got_corr(5 * H);
  cudaMemcpy(got_final.data(), d_out_final, B * H * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(got_corr.data(), d_out_corr, 5 * H * 2, cudaMemcpyDeviceToHost);

  check_stats("backbone h_final[0..5]", got_final, ref_h_final);
  for (int k = 0; k < 5; ++k) {
    std::vector<uint16_t> g(got_corr.begin() + k * H, got_corr.begin() + (k + 1) * H);
    std::vector<uint16_t> r(ref_h_corr.begin() + k * H, ref_h_corr.begin() + (k + 1) * H);
    std::string lbl = "hidden_correction slot " + std::to_string(k + 1) + " (draft k=" + std::to_string(k) + ")";
    check_stats(lbl.c_str(), g, r);
  }

  // Time 20 iterations of full DFly2 forward + 5 correction slots
  cudaEvent_t t0, t1;
  cudaEventCreate(&t0);
  cudaEventCreate(&t1);
  cudaEventRecord(t0, stream);
  for (int it = 0; it < 20; ++it) {
    eng.parity_run(committed, n_ctx, static_cast<const int32_t *>(d_valid),
                   d_anchor, d_mask, d_prev, d_last, d_ctx, static_cast<const float *>(d_rope),
                   d_out_final, d_out_corr);
  }
  cudaEventRecord(t1, stream);
  cudaEventSynchronize(t1);
  float ms = 0;
  cudaEventElapsedTime(&ms, t0, t1);
  std::cout << "DFly2 full backbone + 5 correction slots avg = " << (ms / 20.0f) << " ms\n";
  std::cout << "TEST DFLY2_PARITY: OK\n";
  return 0;
}
