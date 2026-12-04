#include "ds41/dfly2.hpp"
#include "ds41/attention.h"
#include "ds41/dense.h"
#include "ds41/exl3.cuh"
#include "ds41/kernels.cuh"
#include "ds41/spark.h"
#include "ds41/store.hpp"
#include "ds41/target_shared.h"
#include <nlohmann/json.hpp>

extern "C" int ds41_dense_head_compact(const float *x_f32, const void *w_bf16, float *y_f32,
                                       int M, int N, int K, cudaStream_t stream);
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds41e {
namespace {

using bf16 = __nv_bfloat16;
constexpr int H = 5120;
constexpr int I = 2304;
constexpr int HC = 4;
constexpr int HEADS = 64;
constexpr int HDIM = 512;
constexpr int B = 6;
constexpr int MASK_TOKEN_ID = 128799;
constexpr int MAX_CTX = 128 + 512;         // 640
constexpr int MAX_KV = MAX_CTX + B;        // 646
constexpr int MAX_BLOCK_SLOTS = 16;
constexpr float RMS_EPS = 1e-20f;
constexpr float HC_EPS = 1e-6f;

void ck_err(int e, const char *msg) {
  if (e) throw std::runtime_error(std::string("dfly2: ") + msg + " status=" + std::to_string(e));
}
#define DFLY_CK(x) ck_err(int(x), #x)

struct DevBuf {
  void *p = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  explicit DevBuf(size_t n) : bytes(n) {
    if (n) DFLY_CK(cudaMalloc(&p, n));
  }
  ~DevBuf() {
    if (p) cudaFree(p);
  }
  DevBuf(const DevBuf &) = delete;
  DevBuf &operator=(const DevBuf &) = delete;
  DevBuf(DevBuf &&o) noexcept : p(o.p), bytes(o.bytes) {
    o.p = nullptr;
    o.bytes = 0;
  }
  DevBuf &operator=(DevBuf &&o) noexcept {
    if (this != &o) {
      if (p) cudaFree(p);
      p = o.p;
      bytes = o.bytes;
      o.p = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  template <class T = void> T *as(size_t byte_off = 0) const {
    return reinterpret_cast<T *>(static_cast<char *>(p) + byte_off);
  }
};

// --- Tiny CUDA kernels for DFly2 ---

// Copy anchor_emb (row 0) and last_hidden (row 1) for MTP fusion input, and fill slots 1..5 with mask_emb.
__global__ void dfly2_gather_mtp_in(const bf16 *embed, const bf16 *last_hidden, int anchor,
                                    bf16 *e_anchor, bf16 *h_prev) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < H) {
    e_anchor[i] = embed[size_t(anchor) * H + i];
    h_prev[i] = last_hidden[i];
  }
}

// Concatenate [a (H), b (H)] -> out (2*H).
__global__ void dfly2_concat2h(const bf16 *a, const bf16 *b, bf16 *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 2 * H) {
    out[i] = i < H ? a[i] : b[i - H];
  }
}

// Initialize mHC streams h[6, 4, H] and initial pre[6, 4]:
//   slot 0 = anchor_emb + gate * f_mtp
//   slots 1..5 = mask_emb
__global__ void dfly2_init_block(const bf16 *embed, const bf16 *anchor_emb, const bf16 *f_mtp,
                                 const bf16 *gate, const bf16 *mask_emb_override,
                                 bf16 *h, float *pre) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < B * HC * H) {
    int slot = i / (HC * H);
    int col = i % H;
    bf16 v;
    if (slot == 0) {
      float a = __bfloat162float(anchor_emb[col]);
      float g = __bfloat162float(gate[col]);
      float f = __bfloat162float(f_mtp[col]);
      v = __float2bfloat16_rn(__fadd_rn(a, __fmul_rn(g, f)));
    } else {
      v = mask_emb_override ? mask_emb_override[col] : embed[size_t(MASK_TOKEN_ID) * H + col];
    }
    h[i] = v;
  }
  if (i < B * HC) {
    pre[i] = (i % HC == 0) ? 1.f : 0.f;
  }
}

// Fill tail of ctx_idx[n_ctx .. n_ctx + B - 1] with local key indices n_ctx .. n_ctx + B - 1.
__global__ void dfly2_append_block_idx(int32_t *idx, int n_ctx) {
  int t = threadIdx.x;
  if (t < B) idx[n_ctx + t] = n_ctx + t;
}

// Convert bool/int32 valid mask [n_ctx] -> local idx [n_ctx] (0..n_ctx-1 or -1).
__global__ void dfly2_mask_to_idx(const int32_t *valid, int32_t *idx, int n_ctx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_ctx) idx[i] = valid[i] ? i : -1;
}

// Shared-KV softmax with per-head sink over [rows, width] FP32 scores -> BF16 probs.
// Each block handles one row (m * HEADS + h). Max width <= 646, 256 threads/block.
__global__ void dfly2_attn_softmax(const float *scores, const int32_t *idx, const float *sink,
                                   bf16 *probs, int rows, int width) {
  int row = blockIdx.x;
  if (row >= rows) return;
  int h = row % HEADS;
  int t = threadIdx.x;
  const float *srow = scores + size_t(row) * width;
  bf16 *prow = probs + size_t(row) * width;

  float local_max = -1e38f;
  for (int j = t; j < width; j += blockDim.x) {
    if (idx[j] >= 0) {
      float v = srow[j];
      if (v > local_max) local_max = v;
    }
  }
  __shared__ float smem[256];
  smem[t] = local_max;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) smem[t] = fmaxf(smem[t], smem[t + s]);
    __syncthreads();
  }
  float m = smem[0];
  float sink_v = sink[h];
  if (m < -1e30f) {
    // No valid key -> output 0
    for (int j = t; j < width; j += blockDim.x) prow[j] = __float2bfloat16_rn(0.f);
    return;
  }
  float ref_m = fmaxf(m, sink_v);
  float local_sum = 0.f;
  for (int j = t; j < width; j += blockDim.x) {
    if (idx[j] >= 0) local_sum += expf(srow[j] - ref_m);
  }
  smem[t] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) smem[t] += smem[t + s];
    __syncthreads();
  }
  float denom = smem[0] + expf(sink_v - ref_m);
  float inv_denom = 1.f / denom;
  for (int j = t; j < width; j += blockDim.x) {
    float p = (idx[j] >= 0) ? (expf(srow[j] - ref_m) * inv_denom) : 0.f;
    prow[j] = __float2bfloat16_rn(p);
  }
}

// Fill 18 1-row GemmJobs directly on GPU for grouped_mxfp4_native_parallel (zero CPU sync).
__global__ void dfly2_fill_jobs(const int32_t *ids, const uint8_t *eq, const uint8_t *es,
                                bf16 *gate, bf16 *up, const uint8_t *act_q, const uint8_t *act_s,
                                bf16 *down, ds41::GemmJob *gj, ds41::GemmJob *uj, ds41::GemmJob *dj) {
  int i = threadIdx.x;
  if (i >= B * 3) return;
  int row = i / 3;
  uint32_t e = uint32_t(ids[i]);
  gj[i] = {e, 1, eq + size_t(row) * H, es + size_t(row) * (H / 32), gate + size_t(i) * I};
  uj[i] = {e, 1, eq + size_t(row) * H, es + size_t(row) * (H / 32), up + size_t(i) * I};
  dj[i] = {e, 1, act_q + size_t(i) * I, act_s + size_t(i) * (I / 32), down + size_t(i) * H};
}

// Fill 18 1-row GemmJobs directly on GPU for grouped_exl3_var_gu / grouped_exl3_var (BF16 inputs, zero CPU sync).
__global__ void dfly2_fill_jobs_exl3(const int32_t *ids, const bf16 *x_bf16, bf16 *gate, bf16 *up,
                                     const bf16 *act_bf16, bf16 *down, ds41::GemmJob *gj,
                                     ds41::GemmJob *uj, ds41::GemmJob *dj) {
  int i = threadIdx.x;
  if (i >= B * 3) return;
  int row = i / 3;
  uint32_t e = uint32_t(ids[i]);
  gj[i] = {e, 1, reinterpret_cast<const uint8_t *>(x_bf16 + size_t(row) * H), nullptr, gate + size_t(i) * I};
  uj[i] = {e, 1, reinterpret_cast<const uint8_t *>(x_bf16 + size_t(row) * H), nullptr, up + size_t(i) * I};
  dj[i] = {e, 1, reinterpret_cast<const uint8_t *>(act_bf16 + size_t(i) * I), nullptr, down + size_t(i) * H};
}

// In-place BF16 vector addition: dst[i] += src[i].
__global__ void dfly2_add_inplace_bf16(bf16 *dst, const bf16 *src, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
  }
}

// Unclamped SwiGLU for HiddenStatesCorrection MLP (5120 wide).
__global__ void dfly2_silu_mul(const bf16 *gate, const bf16 *up, bf16 *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float silu = g / (1.f + expf(-g));
    out[i] = __float2bfloat16_rn(silu * u);
  }
}

// Residual sum: out = a + b + c (all BF16[H]).
__global__ void dfly2_add3_bf16(const bf16 *a, const bf16 *b, const bf16 *c, bf16 *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < H) {
    float v = __bfloat162float(a[i]) + __bfloat162float(b[i]) + __bfloat162float(c[i]);
    out[i] = __float2bfloat16_rn(v);
  }
}

// Fused gated causal intra-block attention for DSV41AttentiveCorrection at slot s (1..5):
//   q: BF16[64, 512]
//   block_k: BF16[s+1, 512]
//   rel_bias: F32[64, 16]
//   block_sink: F32[64]
//   block_gate_lin: BF16[64]
//   block_gate_bias: F32[64, 16]
//   read_ctx: BF16[64, 512] (updated in-place: read_ctx += gate * block_read)
// 64 blocks (one per head), 256 threads per block (each thread handles 2 dims: d and d+256).
__global__ void dfly2_acorr_block_gated(const bf16 *q, const bf16 *block_k, const float *rel_bias,
                                        const float *block_sink, const bf16 *block_gate_lin,
                                        const float *block_gate_bias, bf16 *read_ctx, int slot) {
  int h = blockIdx.x;
  int t = threadIdx.x; // 0..255
  const bf16 *qh = q + size_t(h) * HDIM;
  float q0 = __bfloat162float(qh[t]);
  float q1 = __bfloat162float(qh[t + 256]);
  constexpr float scale = 0.044194173824159216f; // 512^-0.5

  __shared__ float smem[256];
  __shared__ float weights[B];

  float logits[B];
  for (int j = 0; j <= slot; ++j) {
    const bf16 *kj = block_k + size_t(j) * HDIM;
    float prod = q0 * __bfloat162float(kj[t]) + q1 * __bfloat162float(kj[t + 256]);
    smem[t] = prod;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (t < s) smem[t] += smem[t + s];
      __syncthreads();
    }
    if (t == 0) {
      logits[j] = smem[0] * scale + rel_bias[size_t(h) * MAX_BLOCK_SLOTS + (slot - j)];
    }
    __syncthreads();
  }
  if (t == 0) {
    float sink_v = block_sink[h];
    float m = sink_v;
    for (int j = 0; j <= slot; ++j) m = fmaxf(m, logits[j]);
    float sum = expf(sink_v - m);
    for (int j = 0; j <= slot; ++j) sum += expf(logits[j] - m);
    float inv_sum = 1.f / sum;
    float gate = tanhf(__bfloat162float(block_gate_lin[h]) +
                       block_gate_bias[size_t(h) * MAX_BLOCK_SLOTS + slot]);
    for (int j = 0; j <= slot; ++j) weights[j] = expf(logits[j] - m) * inv_sum * gate;
  }
  __syncthreads();

  float acc0 = 0.f, acc1 = 0.f;
  for (int j = 0; j <= slot; ++j) {
    const bf16 *kj = block_k + size_t(j) * HDIM;
    float w = weights[j];
    acc0 += w * __bfloat162float(kj[t]);
    acc1 += w * __bfloat162float(kj[t + 256]);
  }
  bf16 *out = read_ctx + size_t(h) * HDIM;
  out[t] = __float2bfloat16_rn(__bfloat162float(out[t]) + acc0);
  out[t + 256] = __float2bfloat16_rn(__bfloat162float(out[t + 256]) + acc1);
}

// Copy single row embed[token] -> out (BF16[H]).
__global__ void dfly2_gather_emb1(const bf16 *embed, int token, bf16 *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < H) out[i] = embed[size_t(token) * H + i];
}

struct Tensor {
  DevBuf buf;
  std::string dtype;
  std::vector<int64_t> shape;
  const void *ptr() const { return buf.p; }
  template <class T> const T *as() const { return buf.as<T>(); }
};

} // namespace

struct Dfly2Engine::Impl {
  Init init;
  cudaStream_t stream = nullptr;
  cublasHandle_t blas = nullptr;
  std::map<std::string, Tensor> w;
  size_t total_weight_bytes = 0;

  // Grouped expert tables per layer (3 x 128 DeviceExpert on GPU: native MXFP4 or EXL3 K2)
  DevBuf ready_one{sizeof(uint32_t)};
  DevBuf expert_tables[3];

  // Optional EXL3 quantized bank (DS41_DFLY2_EXL3=DIR): K2 routed experts + K4 dense matrices
  struct Exl3Dense {
    int index = 0;
    int n = 0;
    int k = 0;
    int bits = 0;
  };
  bool exl3_experts = false;
  int exl3_expert_bits = 0;
  DevBuf exl3_expert_blobs[3];
  DevBuf exl3_expert_bits_dev;
  DevBuf exl3_dense_blob;
  DevBuf exl3_dense_table;
  std::map<std::string, Exl3Dense> exl3_dense;
  std::map<std::string, int> exl3_woa_base;
  DevBuf exl3_split_partial;
  DevBuf exl3_split_counts;
  DevBuf exl3_tmp_add{H * 2};
  size_t exl3_weight_bytes = 0;

  // Runtime scratch buffers (~15 MiB total)
  DevBuf e_anchor{H * 2}, h_prev{H * 2}, mtp_in{2 * H * 2}, mtp_f{H * 2};
  DevBuf h{B * HC * H * 2}, h2{B * HC * H * 2};
  DevBuf pre{B * HC * 4}, ap{B * HC * 4}, fp{B * HC * 4};
  DevBuf post{B * HC * 4}, comb{B * HC * HC * 4}, mix{B * 24 * 4}, rstd{B * 4};
  DevBuf promoted{B * HC * H * 4};
  DevBuf x{B * H * 2}, y{B * H * 2};
  DevBuf qa{B * 1280 * 2}, q{B * HEADS * HDIM * 2}, dkv{B * HDIM * 2};
  DevBuf o{B * HEADS * HDIM * 2}, wo{B * 8192 * 2};
  DevBuf ctx_kv[3];     // [MAX_KV, 512] BF16 (layer 2 kept for attentive correction!)
  DevBuf ctx_idx[3];    // [MAX_KV] int32
  DevBuf attn_scores{size_t(B) * HEADS * MAX_KV * 4};
  DevBuf attn_probs{size_t(B) * HEADS * MAX_KV * 2};
  DevBuf router_in{B * H * 4}, router{B * 128 * 4}, unbiased{B * 128 * 4}, biased{B * 128 * 4};
  DevBuf ids{B * 3 * 4}, route{B * 3 * 4};
  DevBuf eq{B * H}, es{B * (H / 32)};
  DevBuf eg{B * 3 * I * 2}, eu{B * 3 * I * 2}, eact{B * 3 * I * 2};
  DevBuf eact_q{B * 3 * I}, eact_s{B * 3 * (I / 32)}, erouted{B * 3 * H * 2};
  DevBuf gj{B * 3 * sizeof(ds41::GemmJob)}, uj{B * 3 * sizeof(ds41::GemmJob)}, dj{B * 3 * sizeof(ds41::GemmJob)};
  DevBuf sg{B * I * 2}, su{B * I * 2}, sa{B * I * 2}, shared{B * H * 2};
  DevBuf h_final{B * H * 2};

  // Hidden correction & attentive correction scratch
  DevBuf block_k{B * HDIM * 2};
  DevBuf hc_hn{H * 2}, hc_en{H * 2}, hc_in{2 * H * 2};
  DevBuf hc_hn_all{B * H * 2};
  DevBuf hc_g_h{5 * H * 2}, hc_u_h{5 * H * 2};
  DevBuf ac_qa_h{5 * 1280 * 2}, ac_gate_h{5 * HEADS * 2};
  DevBuf hc_act{H * 2}, hc_mlp{H * 2};
  DevBuf ac_q{HEADS * HDIM * 2}, ac_o{HEADS * HDIM * 2};
  DevBuf ac_wo{8192 * 2}, ac_attn{H * 2};
  DevBuf h_corr{H * 2}, h_corr_f32{H * 4};
  DevBuf logits_out;

  // Saved state from last forward() for slot-by-slot step()
  bool drafted = false;
  int64_t draft_pos = 0;
  int last_n_ctx = 0;
  const float *last_rope = nullptr;
  int64_t last_rope_rows = 0;

  explicit Impl(const Init &in) : init(in) {
    stream = static_cast<cudaStream_t>(in.stream);
    blas = static_cast<cublasHandle_t>(in.blas);
    if (!blas || !in.embed_bf16) throw std::invalid_argument("dfly2: missing blas or embed");
    logits_out = DevBuf(size_t(in.vocab) * 4);
    for (int l = 0; l < 3; ++l) {
      ctx_kv[l] = DevBuf(size_t(MAX_KV) * HDIM * 2);
      ctx_idx[l] = DevBuf(size_t(MAX_KV) * 4);
    }
    uint32_t one = 1;
    DFLY_CK(cudaMemcpyAsync(ready_one.p, &one, sizeof(one), cudaMemcpyHostToDevice, stream));
    if (const char *ex = std::getenv("DS41_DFLY2_EXL3"); ex && *ex && std::string(ex) != "0") {
      load_exl3(ex);
    }
    load_safetensors(in.dir);
    if (!exl3_experts) build_expert_tables();
    DFLY_CK(cudaStreamSynchronize(stream));
    std::cerr << "DFly2 loaded from " << in.dir << " (" << (total_weight_bytes / 1e9)
              << " GB on GPU, " << w.size() << " native tensors";
    if (exl3_experts || !exl3_dense.empty()) {
      std::cerr << ", EXL3: " << (exl3_weight_bytes / 1e9) << " GB [experts="
                << (exl3_experts ? ("K" + std::to_string(exl3_expert_bits)) : "MXFP4")
                << ", dense=" << exl3_dense.size() << " tensors]";
    }
    std::cerr << ")\n";
  }

  void load_exl3(const std::string &exl3_dir) {
    namespace fs = std::filesystem;
    const fs::path root(exl3_dir);
    // 1. Optional EXL3 dense bank (dense.json + dense.bin)
    const fs::path dj_path = root / "dense.json";
    const fs::path db_path = root / "dense.bin";
    if (fs::exists(dj_path) && fs::exists(db_path)) {
      std::ifstream jf(dj_path);
      auto j = nlohmann::json::parse(jf);
      const uint64_t total_bytes = j.at("bytes").get<uint64_t>();
      std::ifstream bf(db_path, std::ios::binary);
      if (!bf) throw std::runtime_error("dfly2 EXL3: cannot open " + db_path.string());
      std::vector<char> host(total_bytes);
      bf.read(host.data(), std::streamsize(total_bytes));
      if (!bf) throw std::runtime_error("dfly2 EXL3: short read " + db_path.string());
      exl3_dense_blob = DevBuf(total_bytes);
      DFLY_CK(cudaMemcpyAsync(exl3_dense_blob.p, host.data(), total_bytes, cudaMemcpyHostToDevice, stream));
      total_weight_bytes += total_bytes;
      exl3_weight_bytes += total_bytes;

      const auto &tensors = j.at("tensors");
      std::vector<ds41::DeviceExpert> dt(tensors.size());
      size_t max_partial = 0, max_counts = 0;
      for (size_t i = 0; i < tensors.size(); ++i) {
        const auto &t = tensors[i];
        const std::string name = t.at("name").get<std::string>();
        const int n = t.at("n").get<int>();
        const int k = t.at("k").get<int>();
        const int bits = t.at("bits").get<int>();
        const uint64_t toff = t.at("trellis_off").get<uint64_t>();
        const uint64_t soff = t.at("scale_off").get<uint64_t>();
        auto &de = dt[i];
        de.gate = exl3_dense_blob.as<uint8_t>(toff);
        de.gate_scale = exl3_dense_blob.as<uint8_t>(soff);
        de.ready = ready_one.as<uint32_t>();
        de.generation = 1;
        de.slot = int(i);
        exl3_dense[name] = {int(i), n, k, bits};
        max_partial = std::max(max_partial, ds41::exl3_dense_splitk_floats(n, k, 1));
        max_counts = std::max(max_counts, size_t(n / 128));
      }
      // Register 8-slice grouped wo_a tensors
      const std::string suffix = ".slice.0";
      for (const auto &[name, d] : exl3_dense) {
        if (name.size() > suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
          std::string base = name.substr(0, name.size() - suffix.size());
          bool ok = true;
          for (int g = 0; g < 8; ++g) {
            auto it = exl3_dense.find(base + ".slice." + std::to_string(g));
            if (it == exl3_dense.end() || it->second.index != d.index + g ||
                it->second.n != 1024 || it->second.k != 4096 || it->second.bits != d.bits) {
              ok = false;
              break;
            }
          }
          if (!ok) throw std::runtime_error("dfly2 EXL3: non-contiguous wo_a slices for " + base);
          exl3_woa_base[base] = d.index;
          max_partial = std::max(max_partial, ds41::exl3_dense_splitk_floats(1024, 4096, 8));
          max_counts = std::max(max_counts, size_t(8 * (1024 / 128)));
        }
      }
      exl3_dense_table = DevBuf(dt.size() * sizeof(ds41::DeviceExpert));
      DFLY_CK(cudaMemcpyAsync(exl3_dense_table.p, dt.data(), dt.size() * sizeof(ds41::DeviceExpert),
                              cudaMemcpyHostToDevice, stream));
      if (max_partial) exl3_split_partial = DevBuf(max_partial * sizeof(float));
      if (max_counts) {
        exl3_split_counts = DevBuf(max_counts * sizeof(unsigned));
        DFLY_CK(cudaMemsetAsync(exl3_split_counts.p, 0, exl3_split_counts.bytes, stream));
      }
    }

    // 2. Optional EXL3 routed expert banks (bank-0.bin .. bank-2.bin + receipts.json)
    const fs::path r_path = root / "receipts.json";
    if (fs::exists(r_path) && fs::exists(root / "bank-0.bin") &&
        fs::exists(root / "bank-1.bin") && fs::exists(root / "bank-2.bin")) {
      std::ifstream rf(r_path);
      auto rj = nlohmann::json::parse(rf);
      if (rj.contains("0") && rj.contains("1") && rj.contains("2")) {
        const int bits = rj.at("0").at("bits").get<int>();
        const size_t tb = size_t(H / 16) * size_t(I / 16) * 16 * size_t(bits) * 2;
        const size_t sb = 2 * size_t(H + I);
        const size_t gate_off = 0, gate_sc = tb;
        const size_t up_off = tb + sb, up_sc = up_off + tb;
        const size_t down_off = up_sc + sb, down_sc = down_off + tb;
        const size_t rec = (down_sc + sb + 4095) / 4096 * 4096;
        const size_t layer_bytes = 128 * rec;
        std::vector<char> host(layer_bytes);
        for (int l = 0; l < 3; ++l) {
          fs::path bp = root / ("bank-" + std::to_string(l) + ".bin");
          if (rj.at(std::to_string(l)).at("bits").get<int>() != bits)
            throw std::runtime_error("dfly2 EXL3: mixed expert bit widths");
          std::ifstream bf(bp, std::ios::binary);
          if (!bf) throw std::runtime_error("dfly2 EXL3: cannot open " + bp.string());
          bf.read(host.data(), std::streamsize(layer_bytes));
          if (!bf) throw std::runtime_error("dfly2 EXL3: short read " + bp.string());
          exl3_expert_blobs[l] = DevBuf(layer_bytes);
          DFLY_CK(cudaMemcpyAsync(exl3_expert_blobs[l].p, host.data(), layer_bytes,
                                  cudaMemcpyHostToDevice, stream));
          total_weight_bytes += layer_bytes;
          exl3_weight_bytes += layer_bytes;

          std::vector<ds41::DeviceExpert> host_tbl(128);
          for (int e = 0; e < 128; ++e) {
            const size_t base = size_t(e) * rec;
            auto &de = host_tbl[size_t(e)];
            de.gate = exl3_expert_blobs[l].as<uint8_t>(base + gate_off);
            de.gate_scale = exl3_expert_blobs[l].as<uint8_t>(base + gate_sc);
            de.up = exl3_expert_blobs[l].as<uint8_t>(base + up_off);
            de.up_scale = exl3_expert_blobs[l].as<uint8_t>(base + up_sc);
            de.down = exl3_expert_blobs[l].as<uint8_t>(base + down_off);
            de.down_scale = exl3_expert_blobs[l].as<uint8_t>(base + down_sc);
            de.ready = ready_one.as<uint32_t>();
            de.generation = 1;
            de.slot = e;
          }
          expert_tables[l] = DevBuf(128 * sizeof(ds41::DeviceExpert));
          DFLY_CK(cudaMemcpyAsync(expert_tables[l].p, host_tbl.data(),
                                  128 * sizeof(ds41::DeviceExpert), cudaMemcpyHostToDevice, stream));
        }
        std::vector<uint8_t> bits_host(128, uint8_t(bits));
        exl3_expert_bits_dev = DevBuf(128);
        DFLY_CK(cudaMemcpyAsync(exl3_expert_bits_dev.p, bits_host.data(), 128,
                                cudaMemcpyHostToDevice, stream));
        exl3_experts = true;
        exl3_expert_bits = bits;
      }
    }
    DFLY_CK(cudaStreamSynchronize(stream));
  }

  void load_safetensors(const std::string &dir) {
    namespace fs = std::filesystem;
    fs::path idx_path = fs::path(dir) / "model.safetensors.index.json";
    std::vector<fs::path> shards;
    if (fs::exists(idx_path)) {
      std::ifstream f(idx_path);
      auto j = nlohmann::json::parse(f);
      std::map<std::string, bool> seen;
      for (auto &[k, v] : j.at("weight_map").items()) {
        std::string fn = v.get<std::string>();
        if (!seen[fn]) {
          seen[fn] = true;
          shards.push_back(fs::path(dir) / fn);
        }
      }
      std::sort(shards.begin(), shards.end());
    } else {
      shards.push_back(fs::path(dir) / "model.safetensors");
    }
    std::vector<char> host_tmp;
    for (const auto &sp : shards) {
      std::ifstream f(sp, std::ios::binary);
      if (!f) throw std::runtime_error("dfly2: cannot open " + sp.string());
      uint64_t hdr_len = 0;
      f.read(reinterpret_cast<char *>(&hdr_len), 8);
      if (!f || hdr_len > (1ull << 26)) throw std::runtime_error("dfly2: bad safetensors header in " + sp.string());
      std::string hdr_str(hdr_len, '\0');
      f.read(hdr_str.data(), std::streamsize(hdr_len));
      if (!f) throw std::runtime_error("dfly2: truncated header in " + sp.string());
      auto hdr = nlohmann::json::parse(hdr_str);
      const uint64_t data_base = 8 + hdr_len;
      for (auto &[name, meta] : hdr.items()) {
        if (name == "__metadata__") continue;
        // Skip vision-only router bias
        if (name.size() >= 8 && name.compare(name.size() - 8, 8, ".bias_vl") == 0) continue;
        // Skip tensors replaced by EXL3 bank
        if (exl3_experts && name.find(".ffn.experts.") != std::string::npos) continue;
        if (exl3_dense.count(name) || exl3_dense.count(name + ".h") || exl3_woa_base.count(name)) continue;
        const std::string dtype = meta.at("dtype").get<std::string>();
        const auto offsets = meta.at("data_offsets").get<std::vector<uint64_t>>();
        const uint64_t nbytes = offsets[1] - offsets[0];
        host_tmp.resize(nbytes);
        f.seekg(std::streamoff(data_base + offsets[0]), std::ios::beg);
        f.read(host_tmp.data(), std::streamsize(nbytes));
        if (!f) throw std::runtime_error("dfly2: short read for " + name);

        Tensor t;
        t.dtype = dtype;
        t.shape = meta.at("shape").get<std::vector<int64_t>>();
        // Promote router gate.weight from BF16 -> F32 on load (matching target/DSpark)
        bool promote_f32 = (dtype == "BF16") &&
                           (name.find(".ffn.gate.weight") != std::string::npos);
        // Split 2H-input hidden_correction weights into exact [N, H] h-branch (.h) and e-branch (.e) halves
        // so the h-branch is precomputed once per forward (m=5/6) instead of re-read on every correction slot.
        bool split_2h = (dtype == "BF16") && t.shape.size() == 2 && t.shape[1] == 2 * H &&
                        (name == "model.hidden_correction.gate_proj.weight" ||
                         name == "model.hidden_correction.up_proj.weight" ||
                         name == "model.hidden_correction.attention.q_in.weight" ||
                         name == "model.hidden_correction.attention.kv_in.weight" ||
                         name == "model.hidden_correction.attention.block_gate.weight");
        if (split_2h) {
          const int64_t rows = t.shape[0];
          const size_t half_row = size_t(H) * 2;
          const size_t half_bytes = size_t(rows) * half_row;
          std::vector<char> lh(half_bytes), rh(half_bytes);
          for (int64_t r = 0; r < rows; ++r) {
            std::memcpy(lh.data() + size_t(r) * half_row,
                        host_tmp.data() + size_t(r) * 2 * half_row, half_row);
            std::memcpy(rh.data() + size_t(r) * half_row,
                        host_tmp.data() + size_t(r) * 2 * half_row + half_row, half_row);
          }
          Tensor th, te;
          th.dtype = te.dtype = "BF16";
          th.shape = te.shape = {rows, H};
          th.buf = DevBuf(half_bytes);
          te.buf = DevBuf(half_bytes);
          DFLY_CK(cudaMemcpyAsync(th.buf.p, lh.data(), half_bytes, cudaMemcpyHostToDevice, stream));
          DFLY_CK(cudaMemcpyAsync(te.buf.p, rh.data(), half_bytes, cudaMemcpyHostToDevice, stream));
          DFLY_CK(cudaStreamSynchronize(stream));
          total_weight_bytes += 2 * half_bytes;
          w.emplace(name + ".h", std::move(th));
          w.emplace(name + ".e", std::move(te));
          continue;
        } else if (promote_f32) {
          DevBuf tmp_bf16(nbytes);
          DFLY_CK(cudaMemcpyAsync(tmp_bf16.p, host_tmp.data(), nbytes, cudaMemcpyHostToDevice, stream));
          t.buf = DevBuf(nbytes * 2);
          DFLY_CK(ds41_dense_promote(tmp_bf16.p, t.buf.as<float>(), int(nbytes / 2), stream));
          DFLY_CK(cudaStreamSynchronize(stream));
          t.dtype = "F32";
          total_weight_bytes += nbytes * 2;
        } else {
          t.buf = DevBuf(nbytes);
          DFLY_CK(cudaMemcpyAsync(t.buf.p, host_tmp.data(), nbytes, cudaMemcpyHostToDevice, stream));
          DFLY_CK(cudaStreamSynchronize(stream));
          total_weight_bytes += nbytes;
        }
        w.emplace(name, std::move(t));
      }
    }
  }

  const Tensor &wt(const std::string &name) const {
    auto it = w.find(name);
    if (it == w.end()) throw std::runtime_error("dfly2: missing tensor " + name);
    return it->second;
  }

  void build_expert_tables() {
    for (int l = 0; l < 3; ++l) {
      std::vector<ds41::DeviceExpert> host_tbl(128);
      for (int e = 0; e < 128; ++e) {
        std::string ep = "model.layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e);
        auto &de = host_tbl[size_t(e)];
        de.gate = wt(ep + ".w1.weight").as<uint8_t>();
        de.gate_scale = wt(ep + ".w1.scale").as<uint8_t>();
        de.up = wt(ep + ".w3.weight").as<uint8_t>();
        de.up_scale = wt(ep + ".w3.scale").as<uint8_t>();
        de.down = wt(ep + ".w2.weight").as<uint8_t>();
        de.down_scale = wt(ep + ".w2.scale").as<uint8_t>();
        de.ready = ready_one.as<uint32_t>();
        de.generation = 1;
        de.slot = e;
      }
      expert_tables[l] = DevBuf(128 * sizeof(ds41::DeviceExpert));
      DFLY_CK(cudaMemcpyAsync(expert_tables[l].p, host_tbl.data(), 128 * sizeof(ds41::DeviceExpert),
                              cudaMemcpyHostToDevice, stream));
    }
  }

  void run_exl3_dense(const Exl3Dense &d, const void *in, void *out, int m) const {
    const auto *table = exl3_dense_table.as<ds41::DeviceExpert>();
    const bool split = ds41::exl3_dense_splitk_floats(d.n, d.k, 1) > 0;
    const int cap = (split || d.k <= 5120) ? 8 : 4;
    for (int r = 0; r < m; r += cap) {
      ds41::GemmJob job{ds41::ExpertId(d.index), std::min(cap, m - r),
                        static_cast<const uint8_t *>(in) + size_t(r) * size_t(d.k) * 2, nullptr,
                        static_cast<bf16 *>(out) + size_t(r) * size_t(d.n)};
      DFLY_CK(ds41::exl3_dense(table, job, d.n, d.k, d.bits, stream, d.k, d.n, 1, 0, 0,
                               exl3_split_partial.as<float>(), exl3_split_partial.bytes / sizeof(float),
                               exl3_split_counts.as<unsigned>(), exl3_split_counts.bytes / sizeof(unsigned)));
    }
  }

  void linear(const std::string &name, const void *in, void *out, int m, int n, int k) const {
    auto it = exl3_dense.find(name);
    if (it != exl3_dense.end()) {
      if (it->second.n != n || it->second.k != k)
        throw std::runtime_error("dfly2 EXL3: shape mismatch on " + name);
      run_exl3_dense(it->second, in, out, m);
      return;
    }
    const auto &t = wt(name);
    if (t.shape.size() != 2 || t.shape[0] != n || t.shape[1] != k)
      throw std::runtime_error("dfly2: shape mismatch on " + name);
    DFLY_CK(ds41_dense_cublas(blas, in, t.ptr(), out, m, n, k, t.dtype == "F32", 1, stream));
  }

  // Exact BF16 accumulate GEMM: out[m, n] += in[m, k] @ W[n, k]^T (F32 accumulation)
  void linear_add(const std::string &name, const void *in, void *out, int m, int n, int k) const {
    auto it = exl3_dense.find(name);
    if (it != exl3_dense.end()) {
      if (m != 1 || n > H || it->second.n != n || it->second.k != k)
        throw std::runtime_error("dfly2 EXL3 linear_add: unsupported shape on " + name);
      run_exl3_dense(it->second, in, exl3_tmp_add.p, 1);
      dfly2_add_inplace_bf16<<<(n + 255) / 256, 256, 0, stream>>>(
          static_cast<bf16 *>(out), exl3_tmp_add.as<bf16>(), n);
      DFLY_CK(cudaGetLastError());
      return;
    }
    const auto &t = wt(name);
    if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[0] != n || t.shape[1] != k)
      throw std::runtime_error("dfly2: shape/dtype mismatch on " + name);
    const float one = 1.f;
    DFLY_CK(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                         &one, t.ptr(), CUDA_R_16BF, k,
                         in, CUDA_R_16BF, k,
                         &one, out, CUDA_R_16BF, n,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }

  void wo_a(const std::string &name, const void *o_in, void *wo_out, int m) const {
    auto it = exl3_woa_base.find(name);
    if (it != exl3_woa_base.end()) {
      const int base = it->second;
      const int bits = exl3_dense.at(name + ".slice.0").bits;
      ds41::GemmJob job{ds41::ExpertId(base), m, static_cast<const uint8_t *>(o_in), nullptr,
                        static_cast<bf16 *>(wo_out)};
      DFLY_CK(ds41::exl3_dense(exl3_dense_table.as<ds41::DeviceExpert>(), job, 1024, 4096, bits, stream,
                               32768, 8192, 8, 4096, 1024,
                               exl3_split_partial.as<float>(), exl3_split_partial.bytes / sizeof(float),
                               exl3_split_counts.as<unsigned>(), exl3_split_counts.bytes / sizeof(unsigned)));
      return;
    }
    DFLY_CK(ds41_dense_wo_a(blas, o_in, wt(name).ptr(), wo_out, m, 1024, 4096, 8, stream));
  }

  void rms(const std::string &name, const void *in, void *out, int m, int k) const {
    DFLY_CK(ds41_dense_rms(in, wt(name).ptr(), out, m, k, RMS_EPS, stream));
  }

  void hc_step(const std::string &lp, const char *kind, DevBuf &target_pre) {
    DFLY_CK(ds41_dense_hc_mixes(blas, h.p, wt(lp + ".hc_" + kind + "_fn").as<float>(),
                                wt(lp + ".hc_" + kind + "_scale").as<float>(),
                                wt(lp + ".hc_" + kind + "_base").as<float>(),
                                target_pre.as<float>(), post.as<float>(), comb.as<float>(),
                                promoted.as<float>(), mix.as<float>(), rstd.as<float>(),
                                B, H, RMS_EPS, HC_EPS, stream));
  }

  void shared_kv_attention(const void *q_ptr, const void *kv_ptr, const int32_t *idx_ptr,
                           const float *sink_ptr, void *o_ptr, int m_rows, int width) {
    // q_ptr: BF16[m_rows * HEADS, HDIM], kv_ptr: BF16[width, HDIM]
    const int q_total = m_rows * HEADS;
    const float alpha_qk = 0.044194173824159216f; // 512^-0.5
    const float zero = 0.f, one = 1.f;
    // S[q_total, width] (F32) = alpha_qk * Q[q_total, 512] @ K[width, 512]^T
    DFLY_CK(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, q_total, HDIM,
                         &alpha_qk, kv_ptr, CUDA_R_16BF, HDIM,
                         q_ptr, CUDA_R_16BF, HDIM,
                         &zero, attn_scores.p, CUDA_R_32F, width,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    dfly2_attn_softmax<<<q_total, 256, 0, stream>>>(attn_scores.as<float>(), idx_ptr, sink_ptr,
                                                    attn_probs.as<bf16>(), q_total, width);
    DFLY_CK(cudaGetLastError());
    // O[q_total, 512] (BF16) = P[q_total, width] @ K[width, 512]
    DFLY_CK(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HDIM, q_total, width,
                         &one, kv_ptr, CUDA_R_16BF, HDIM,
                         attn_probs.p, CUDA_R_16BF, width,
                         &zero, o_ptr, CUDA_R_16BF, HDIM,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }

  void run_backbone(int64_t pos, int n_ctx, const float *rope_base, int64_t rope_rows,
                    const bf16 *anchor_emb_ptr, const bf16 *mask_emb_override,
                    const bf16 *last_hidden_ptr) {
    if (pos < 1 || pos + B > rope_rows)
      throw std::invalid_argument("dfly2: position out of RoPE bounds");
    const float *freqs_b = rope_base + size_t(pos) * 64;

    // 1. MTP slot0 fusion: f = eh_proj(cat([enorm(E(anchor)), hnorm(last_hidden)]))
    rms("model.mtp_fusion.enorm.weight", anchor_emb_ptr, hc_hn.p, 1, H);
    rms("model.mtp_fusion.hnorm.weight", last_hidden_ptr, hc_en.p, 1, H);
    if (exl3_dense.count("model.mtp_fusion.eh_proj.weight.h")) {
      linear("model.mtp_fusion.eh_proj.weight.h", hc_hn.p, mtp_f.p, 1, H, H);
      linear_add("model.mtp_fusion.eh_proj.weight.e", hc_en.p, mtp_f.p, 1, H, H);
    } else {
      dfly2_concat2h<<<(2 * H + 255) / 256, 256, 0, stream>>>(hc_hn.as<bf16>(), hc_en.as<bf16>(), mtp_in.as<bf16>());
      DFLY_CK(cudaGetLastError());
      linear("model.mtp_fusion.eh_proj.weight", mtp_in.p, mtp_f.p, 1, H, 2 * H);
    }

    // 2. Initialize mHC copies h[6, 4, H] and pre[6, 4]
    dfly2_init_block<<<(B * HC * H + 255) / 256, 256, 0, stream>>>(
        static_cast<const bf16 *>(init.embed_bf16), anchor_emb_ptr, mtp_f.as<bf16>(),
        wt("model.mtp_fusion.gate").as<bf16>(), mask_emb_override, h.as<bf16>(), pre.as<float>());
    DFLY_CK(cudaGetLastError());

    // 3. Three MoE decoder layers
    const int width = n_ctx + B;
    for (int l = 0; l < 3; ++l) {
      std::string lp = "model.layers." + std::to_string(l);
      std::string ap_str = lp + ".attn";
      std::string fp_str = lp + ".ffn";

      // Attention sublayer
      hc_step(lp, "attn", ap);
      DFLY_CK(ds41_dense_hc_pre(h.p, pre.as<float>(), x.p, B, H, stream));
      rms(lp + ".attn_norm.weight", x.p, x.p, B, H);

      linear(ap_str + ".wq_a.weight", x.p, qa.p, B, 1280, H);
      rms(ap_str + ".q_norm.weight", qa.p, qa.p, B, 1280);
      linear(ap_str + ".wq_b.weight", qa.p, q.p, B, HEADS * HDIM, 1280);
      DFLY_CK(ds41_dense_rope(q.p, freqs_b, B, HEADS, HDIM, 64, 0, stream));

      linear(ap_str + ".wkv.weight", x.p, dkv.p, B, HDIM, H);
      rms(ap_str + ".kv_norm.weight", dkv.p, dkv.p, B, HDIM);
      DFLY_CK(ds41_dense_rope(dkv.p, freqs_b, B, 1, HDIM, 64, 0, stream));

      // Append block latents right after ctx_kv[l] (ctx_kv[l][0..n_ctx-1] stays intact for acorr!)
      DFLY_CK(cudaMemcpyAsync(ctx_kv[l].as<char>(size_t(n_ctx) * HDIM * 2), dkv.p,
                              size_t(B) * HDIM * 2, cudaMemcpyDeviceToDevice, stream));
      dfly2_append_block_idx<<<1, 32, 0, stream>>>(ctx_idx[l].as<int32_t>(), n_ctx);
      DFLY_CK(cudaGetLastError());

      shared_kv_attention(q.p, ctx_kv[l].p, ctx_idx[l].as<int32_t>(),
                          wt(ap_str + ".attn_sink").as<float>(), o.p, B, width);
      DFLY_CK(ds41_dense_rope(o.p, freqs_b, B, HEADS, HDIM, 64, 1, stream));
      wo_a(ap_str + ".wo_a.weight", o.p, wo.p, B);
      linear(ap_str + ".wo_b.weight", wo.p, y.p, B, H, 8192);

      DFLY_CK(ds41_dense_hc_post(y.p, h.p, post.as<float>(), comb.as<float>(), h2.p, B, H, stream));
      std::swap(h, h2);

      // FFN (MoE) sublayer
      hc_step(lp, "ffn", fp);
      DFLY_CK(ds41_dense_hc_pre(h.p, ap.as<float>(), x.p, B, H, stream));
      rms(lp + ".ffn_norm.weight", x.p, x.p, B, H);

      DFLY_CK(ds41_dense_promote(x.p, router_in.as<float>(), B * H, stream));
      linear(fp_str + ".gate.weight", router_in.p, router.p, B, 128, H);
      DFLY_CK(ds41_dense_router_scores(router.as<float>(), wt(fp_str + ".gate.bias").as<float>(),
                                       unbiased.as<float>(), biased.as<float>(), B, 128, stream));
      DFLY_CK(ds41_spark_topk3_gpu(biased.as<float>(), ids.as<int32_t>(), B, stream));
      DFLY_CK(ds41_dense_router_weights(unbiased.as<float>(), ids.as<int32_t>(), route.as<float>(),
                                        B, 128, 3, 1.5f, stream));

      // Routed experts: EXL3 K2 (BF16 direct, fused gate+up, OCC2) or native MXFP4
      if (exl3_experts) {
        dfly2_fill_jobs_exl3<<<1, 32, 0, stream>>>(ids.as<int32_t>(), x.as<bf16>(),
                                                   eg.as<bf16>(), eu.as<bf16>(),
                                                   eact.as<bf16>(), erouted.as<bf16>(),
                                                   gj.as<ds41::GemmJob>(), uj.as<ds41::GemmJob>(),
                                                   dj.as<ds41::GemmJob>());
        DFLY_CK(cudaGetLastError());
        DFLY_CK(ds41::grouped_exl3_var_gu(expert_tables[l].as<ds41::DeviceExpert>(),
                                          gj.as<ds41::GemmJob>(), uj.as<ds41::GemmJob>(),
                                          B * 3, I, H, exl3_expert_bits_dev.as<uint8_t>(), stream, 1));
        DFLY_CK(ds41::swiglu(eg.as<bf16>(), eu.as<bf16>(), route.as<float>(), eact.as<bf16>(),
                             B * 3, I, 10.f, stream));
        DFLY_CK(ds41::grouped_exl3_var(expert_tables[l].as<ds41::DeviceExpert>(),
                                       dj.as<ds41::GemmJob>(), B * 3, ds41::Projection::Down,
                                       H, I, exl3_expert_bits_dev.as<uint8_t>(), stream, 1));
      } else {
        DFLY_CK(ds41::quantize_mxfp8(x.as<bf16>(), eq.as<uint8_t>(), es.as<uint8_t>(), B, H, stream));
        dfly2_fill_jobs<<<1, 32, 0, stream>>>(ids.as<int32_t>(), eq.as<uint8_t>(), es.as<uint8_t>(),
                                              eg.as<bf16>(), eu.as<bf16>(),
                                              eact_q.as<uint8_t>(), eact_s.as<uint8_t>(),
                                              erouted.as<bf16>(), gj.as<ds41::GemmJob>(),
                                              uj.as<ds41::GemmJob>(), dj.as<ds41::GemmJob>());
        DFLY_CK(cudaGetLastError());
        DFLY_CK(ds41::grouped_mxfp4_native_parallel(expert_tables[l].as<ds41::DeviceExpert>(),
                                                    gj.as<ds41::GemmJob>(), B * 3,
                                                    ds41::Projection::Gate, I, H, stream));
        DFLY_CK(ds41::grouped_mxfp4_native_parallel(expert_tables[l].as<ds41::DeviceExpert>(),
                                                    uj.as<ds41::GemmJob>(), B * 3,
                                                    ds41::Projection::Up, I, H, stream));
        DFLY_CK(ds41::swiglu(eg.as<bf16>(), eu.as<bf16>(), route.as<float>(), eact.as<bf16>(),
                             B * 3, I, 10.f, stream));
        DFLY_CK(ds41::quantize_mxfp8(eact.as<bf16>(), eact_q.as<uint8_t>(), eact_s.as<uint8_t>(),
                                     B * 3, I, stream));
        DFLY_CK(ds41::grouped_mxfp4_native_parallel(expert_tables[l].as<ds41::DeviceExpert>(),
                                                    dj.as<ds41::GemmJob>(), B * 3,
                                                    ds41::Projection::Down, H, I, stream));
      }

      // Shared expert (BF16, swiglu_limit=10.0)
      linear(fp_str + ".shared_experts.w1.weight", x.p, sg.p, B, I, H);
      linear(fp_str + ".shared_experts.w3.weight", x.p, su.p, B, I, H);
      DFLY_CK(ds41::swiglu(sg.as<bf16>(), su.as<bf16>(), nullptr, sa.as<bf16>(), B, I, 10.f, stream));
      linear(fp_str + ".shared_experts.w2.weight", sa.p, shared.p, B, H, I);

      DFLY_CK(ds41::reduce_experts(erouted.as<bf16>(), ids.as<int32_t>(), shared.as<bf16>(),
                                   y.as<bf16>(), B, 3, H, stream));
      DFLY_CK(ds41_dense_hc_post(y.p, h.p, post.as<float>(), comb.as<float>(), h2.p, B, H, stream));
      std::swap(h, h2);
      std::swap(pre, fp);
    }

    // 4. Final collapse + final_norm
    DFLY_CK(ds41_dense_hc_pre(h.p, pre.as<float>(), x.p, B, H, stream));
    rms("model.final_norm.weight", x.p, h_final.p, B, H);

    // 5. Precompute hidden_correction h-branch projections for all slots once (m=6/m=5),
    //    and finish slot 0's block key for DSV41AttentiveCorrection (prev_token = anchor).
    rms("model.hidden_correction.hidden_norm.weight", h_final.p, hc_hn_all.p, B, H);
    const bf16 *hc_hn_slots = hc_hn_all.as<bf16>(size_t(H) * 2); // slots 1..5
    linear("model.hidden_correction.attention.kv_in.weight.h", hc_hn_all.p, block_k.p, B, HDIM, H);
    linear("model.hidden_correction.gate_proj.weight.h", hc_hn_slots, hc_g_h.p, 5, H, H);
    linear("model.hidden_correction.up_proj.weight.h", hc_hn_slots, hc_u_h.p, 5, H, H);
    linear("model.hidden_correction.attention.q_in.weight.h", hc_hn_slots, ac_qa_h.p, 5, 1280, H);
    linear("model.hidden_correction.attention.block_gate.weight.h", hc_hn_slots, ac_gate_h.p, 5, HEADS, H);

    rms("model.hidden_correction.embed_norm.weight", anchor_emb_ptr, hc_en.p, 1, H);
    linear_add("model.hidden_correction.attention.kv_in.weight.e", hc_en.p, block_k.p, 1, HDIM, H);
    rms("model.hidden_correction.attention.kv_norm.weight", block_k.p, block_k.p, 1, HDIM);
    DFLY_CK(ds41_dense_rope(block_k.p, freqs_b, 1, 1, HDIM, 64, 0, stream));

    drafted = true;
    draft_pos = pos;
    last_n_ctx = n_ctx;
    last_rope = rope_base;
    last_rope_rows = rope_rows;
  }

  void run_correction_slot(int slot, const bf16 *prev_emb_ptr) {
    // slot in 1..5 (draft k = slot - 1 in 0..4), pos = draft_pos + slot
    const int k = slot - 1;
    const float *freqs_s = last_rope + size_t(draft_pos + slot) * 64;
    const bf16 *h_s = h_final.as<bf16>(size_t(slot) * H * 2);

    // Embed branch only (h-branch was precomputed once in run_backbone)
    rms("model.hidden_correction.embed_norm.weight", prev_emb_ptr, hc_en.p, 1, H);

    // MLP branch (SwiGLU, NO clamp)
    bf16 *g_k = hc_g_h.as<bf16>(size_t(k) * H * 2);
    bf16 *u_k = hc_u_h.as<bf16>(size_t(k) * H * 2);
    linear_add("model.hidden_correction.gate_proj.weight.e", hc_en.p, g_k, 1, H, H);
    linear_add("model.hidden_correction.up_proj.weight.e", hc_en.p, u_k, 1, H, H);
    dfly2_silu_mul<<<(H + 255) / 256, 256, 0, stream>>>(g_k, u_k, hc_act.as<bf16>(), H);
    DFLY_CK(cudaGetLastError());
    linear("model.hidden_correction.down_proj.weight", hc_act.p, hc_mlp.p, 1, H, H);

    // Attentive correction branch (source_layer = -1 -> layer 2 = target layer 36)
    const std::string ac = "model.hidden_correction.attention";
    bf16 *qa_k = ac_qa_h.as<bf16>(size_t(k) * 1280 * 2);
    linear_add(ac + ".q_in.weight.e", hc_en.p, qa_k, 1, 1280, H);
    rms(ac + ".q_norm.weight", qa_k, qa_k, 1, 1280);
    linear(ac + ".wq_b.weight", qa_k, ac_q.p, 1, HEADS * HDIM, 1280);
    DFLY_CK(ds41_dense_rope(ac_q.p, freqs_s, 1, HEADS, HDIM, 64, 0, stream));

    // Finish slot s's block key
    bf16 *bk_s = block_k.as<bf16>(size_t(slot) * HDIM * 2);
    linear_add(ac + ".kv_in.weight.e", hc_en.p, bk_s, 1, HDIM, H);
    rms(ac + ".kv_norm.weight", bk_s, bk_s, 1, HDIM);
    DFLY_CK(ds41_dense_rope(bk_s, freqs_s, 1, 1, HDIM, 64, 0, stream));

    // Context attention over layer 2's context latents [0 .. last_n_ctx - 1] ONLY (no backbone block keys)
    shared_kv_attention(ac_q.p, ctx_kv[2].p, ctx_idx[2].as<int32_t>(),
                        wt(ac + ".attn_sink").as<float>(), ac_o.p, 1, last_n_ctx);

    // Gated causal intra-block attention over block_k[0..slot], added directly onto ac_o
    bf16 *gate_k = ac_gate_h.as<bf16>(size_t(k) * HEADS * 2);
    linear_add(ac + ".block_gate.weight.e", hc_en.p, gate_k, 1, HEADS, H);
    dfly2_acorr_block_gated<<<HEADS, 256, 0, stream>>>(
        ac_q.as<bf16>(), block_k.as<bf16>(), wt(ac + ".block_rel_bias").as<float>(),
        wt(ac + ".block_sink").as<float>(), gate_k,
        wt(ac + ".block_gate_bias").as<float>(), ac_o.as<bf16>(), slot);
    DFLY_CK(cudaGetLastError());

    // Inverse RoPE + grouped output
    DFLY_CK(ds41_dense_rope(ac_o.p, freqs_s, 1, HEADS, HDIM, 64, 1, stream));
    wo_a(ac + ".wo_a.weight", ac_o.p, ac_wo.p, 1);
    linear(ac + ".wo_b.weight", ac_wo.p, ac_attn.p, 1, H, 8192);

    // Residual: h_corr = h_s + delta_mlp + delta_attn
    dfly2_add3_bf16<<<(H + 255) / 256, 256, 0, stream>>>(h_s, hc_mlp.as<bf16>(), ac_attn.as<bf16>(),
                                                         h_corr.as<bf16>());
    DFLY_CK(cudaGetLastError());
  }

  void forward(const Forward::Dfly2TargetState &state, int anchor) {
    if (state.committed < 1 || anchor < 0 || anchor >= init.vocab)
      throw std::invalid_argument("dfly2: invalid state or anchor");
    const int k_glob = int(std::min<int64_t>(512, state.committed));
    const int n_ctx = 128 + k_glob;
    for (int l = 0; l < 3; ++l) {
      DFLY_CK(ds41_attn_gather(state.window[l], state.window_capacity,
                               state.global_kv, state.global_capacity,
                               k_glob ? state.top[l] : nullptr, k_glob,
                               state.committed - 1, 1, 1,
                               ctx_kv[l].p, ctx_idx[l].as<int32_t>(), stream));
    }
    dfly2_gather_mtp_in<<<(H + 255) / 256, 256, 0, stream>>>(
        static_cast<const bf16 *>(init.embed_bf16),
        static_cast<const bf16 *>(state.last_hidden), anchor,
        e_anchor.as<bf16>(), h_prev.as<bf16>());
    DFLY_CK(cudaGetLastError());
    run_backbone(state.committed, n_ctx, state.rope_compressed, state.rope_rows,
                 e_anchor.as<bf16>(), nullptr, h_prev.as<bf16>());
  }

  const float *step(int k, int previous) {
    if (!drafted || k < 0 || k > 4 || previous < 0 || previous >= init.vocab)
      throw std::invalid_argument("dfly2: invalid step/token");
    dfly2_gather_emb1<<<(H + 255) / 256, 256, 0, stream>>>(
        static_cast<const bf16 *>(init.embed_bf16), previous, e_anchor.as<bf16>());
    DFLY_CK(cudaGetLastError());
    run_correction_slot(k + 1, e_anchor.as<bf16>());

    // Shared target LM head
    if (init.head_fn) {
      DFLY_CK(init.head_fn(init.head_user, h_corr.p, logits_out.as<float>(), 1, stream));
    } else if (init.head_weight && init.head_dtype == DS41_TARGET_BF16) {
      DFLY_CK(ds41_dense_promote(h_corr.p, h_corr_f32.as<float>(), H, stream));
      DFLY_CK(ds41_dense_head_compact(h_corr_f32.as<float>(), init.head_weight,
                                      logits_out.as<float>(), 1, init.vocab, H, stream));
    } else if (init.head_weight && init.head_dtype == DS41_TARGET_F32) {
      DFLY_CK(ds41_dense_promote(h_corr.p, h_corr_f32.as<float>(), H, stream));
      DFLY_CK(ds41_dense_cublas(blas, h_corr_f32.p, init.head_weight, logits_out.p,
                                1, init.vocab, H, 1, 1, stream));
    } else {
      throw std::runtime_error("dfly2: no target LM head bound");
    }
    return logits_out.as<float>();
  }

  void parity_run(int64_t committed, int n_ctx, const int32_t *ctx_valid_dev,
                  const void *anchor_emb_bf16, const void *mask_emb_bf16,
                  const void *prev_embs_bf16, const void *last_hidden_bf16,
                  const void *const ctx_kvs_bf16[3], const float *rope_compressed,
                  void *out_h_final_bf16, void *out_h_corr_bf16) {
    for (int l = 0; l < 3; ++l) {
      DFLY_CK(cudaMemcpyAsync(ctx_kv[l].p, ctx_kvs_bf16[l], size_t(n_ctx) * HDIM * 2,
                              cudaMemcpyDeviceToDevice, stream));
      dfly2_mask_to_idx<<<(n_ctx + 255) / 256, 256, 0, stream>>>(ctx_valid_dev,
                                                                 ctx_idx[l].as<int32_t>(), n_ctx);
      DFLY_CK(cudaGetLastError());
    }
    run_backbone(committed, n_ctx, rope_compressed, committed + B + 64,
                 static_cast<const bf16 *>(anchor_emb_bf16),
                 static_cast<const bf16 *>(mask_emb_bf16),
                 static_cast<const bf16 *>(last_hidden_bf16));
    DFLY_CK(cudaMemcpyAsync(out_h_final_bf16, h_final.p, size_t(B) * H * 2,
                            cudaMemcpyDeviceToDevice, stream));
    for (int k = 0; k < 5; ++k) {
      const bf16 *pe = static_cast<const bf16 *>(prev_embs_bf16) + size_t(k) * H;
      run_correction_slot(k + 1, pe);
      DFLY_CK(cudaMemcpyAsync(static_cast<char *>(out_h_corr_bf16) + size_t(k) * H * 2,
                              h_corr.p, size_t(H) * 2, cudaMemcpyDeviceToDevice, stream));
    }
    DFLY_CK(cudaStreamSynchronize(stream));
  }
};

Dfly2Engine::Dfly2Engine(const Init &init) : impl_(std::make_unique<Impl>(init)) {}
Dfly2Engine::~Dfly2Engine() = default;
void Dfly2Engine::forward(const Forward::Dfly2TargetState &state, int anchor) { impl_->forward(state, anchor); }
const float *Dfly2Engine::step(int k, int previous) { return impl_->step(k, previous); }
size_t Dfly2Engine::weight_bytes() const { return impl_->total_weight_bytes; }
void Dfly2Engine::parity_run(int64_t committed, int n_ctx, const int32_t *ctx_valid_dev,
                             const void *anchor_emb_bf16, const void *mask_emb_bf16,
                             const void *prev_embs_bf16, const void *last_hidden_bf16,
                             const void *const ctx_kvs_bf16[3], const float *rope_compressed,
                             void *out_h_final_bf16, void *out_h_corr_bf16) {
  impl_->parity_run(committed, n_ctx, ctx_valid_dev, anchor_emb_bf16, mask_emb_bf16,
                    prev_embs_bf16, last_hidden_bf16, ctx_kvs_bf16, rope_compressed,
                    out_h_final_bf16, out_h_corr_bf16);
}

} // namespace ds41e
