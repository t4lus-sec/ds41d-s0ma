// The name adapter's product-key memory in the target forward (see include/ds41/memory_adapter.hpp).
// name_train.py's MemoryLayer, per token row x (BF16, the FFN input):
//   xc = x - mean;  q_h = qscale_h * (Wq_h xc)  (heads h, qdim each; halves of qdim/2)
//   per head and half: scores against the head's sub keys, top-k; the k x k sums, top-k; softmax over those k
//   slot = i1 * sub + i2; only trained slots (the sorted `slots` list) have values V; others are zero
//   out = sum over heads and their k slots of w * V[slot]   (gate "none")
#include "ds41/memory_adapter.hpp"

#include <cuda_bf16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ds41e {
namespace {

using Json = nlohmann::json;

void ck(cudaError_t e, const char *what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("memory adapter: ") + what + ": " + cudaGetErrorString(e));
}

struct Dev {
  void *p = nullptr;
  size_t bytes = 0;
  Dev() = default;
  explicit Dev(size_t n) : bytes(n) { ck(cudaMalloc(&p, n ? n : 1), "cudaMalloc"); }
  ~Dev() { if (p) cudaFree(p); }
  Dev(const Dev &) = delete;
  Dev &operator=(const Dev &) = delete;
  Dev(Dev &&o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; }
  Dev &operator=(Dev &&o) noexcept { std::swap(p, o.p); std::swap(bytes, o.bytes); return *this; }
  template <class T> T *as() const { return static_cast<T *>(p); }
};

constexpr int kRows = 256;   // rows per chunk (scratch capacity)
constexpr int kTile = 16;

// xc [m, dim] FP32 = x (BF16) - mean
__global__ void center_kernel(const __nv_bfloat16 *x, const float *mean, float *xc, int m, int dim) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size_t(m) * dim) xc[i] = __bfloat162float(x[i]) - mean[i % dim];
}

// q [m, n] = (xc [m, k] . W [n, k]^T) * scale [n], FP32 (tiled)
__global__ void query_kernel(const float *xc, const float *W, const float *scale, float *q, int m, int n, int k) {
  __shared__ float a[kTile][kTile + 1], b[kTile][kTile + 1];
  const int r = blockIdx.y * kTile + threadIdx.y, c = blockIdx.x * kTile + threadIdx.x;
  const int wr = blockIdx.x * kTile + threadIdx.y;   // the W row this thread loads
  float acc = 0.f;
  for (int t = 0; t < k; t += kTile) {
    a[threadIdx.y][threadIdx.x] = (r < m && t + threadIdx.x < k) ? xc[size_t(r) * k + t + threadIdx.x] : 0.f;
    b[threadIdx.y][threadIdx.x] = (wr < n && t + threadIdx.x < k) ? W[size_t(wr) * k + t + threadIdx.x] : 0.f;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < kTile; ++e) acc += a[threadIdx.y][e] * b[threadIdx.x][e];
    __syncthreads();
  }
  if (r < m && c < n) q[size_t(r) * n + c] = acc * scale[c];
}

// s [m, heads, 2, sub]: each head's two half-queries against its keys K1/K2 [heads, sub, half]
__global__ void scores_kernel(const float *q, const float *K1, const float *K2, float *s, int heads, int qdim,
                              int sub) {
  extern __shared__ float qs[];
  const int half = qdim / 2;
  const int r = blockIdx.x / (heads * 2), h = (blockIdx.x / 2) % heads, which = blockIdx.x % 2;
  const float *qr = q + size_t(r) * heads * qdim + size_t(h) * qdim + which * half;
  for (int e = threadIdx.x; e < half; e += blockDim.x) qs[e] = qr[e];
  __syncthreads();
  const float *K = (which ? K2 : K1) + size_t(h) * sub * half;
  float *out = s + size_t(blockIdx.x) * sub;
  for (int key = threadIdx.x; key < sub; key += blockDim.x) {
    const float *kr = K + size_t(key) * half;
    float acc = 0.f;
    for (int e = 0; e < half; ++e) acc += qs[e] * kr[e];
    out[key] = acc;
  }
}

// block-wide argmax of v[0..n) (ties: the lower index); blockDim.x a multiple of 32, <= 1024
__device__ void block_argmax(const float *v, int n, float &best, int &at, float *rv, int *ri) {
  float b = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (v[i] > b || (v[i] == b && i < bi)) { b = v[i]; bi = i; }
  for (int o = 16; o; o >>= 1) {
    float ob = __shfl_down_sync(0xffffffff, b, o);
    int oi = __shfl_down_sync(0xffffffff, bi, o);
    if (ob > b || (ob == b && oi < bi)) { b = ob; bi = oi; }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (!lane) { rv[warp] = b; ri[warp] = bi; }
  __syncthreads();
  if (!warp) {
    b = lane < warps ? rv[lane] : -INFINITY;
    bi = lane < warps ? ri[lane] : 0x7fffffff;
    for (int o = 16; o; o >>= 1) {
      float ob = __shfl_down_sync(0xffffffff, b, o);
      int oi = __shfl_down_sync(0xffffffff, bi, o);
      if (ob > b || (ob == b && oi < bi)) { b = ob; bi = oi; }
    }
    if (!lane) { rv[0] = b; ri[0] = bi; }
  }
  __syncthreads();
  best = rv[0];
  at = ri[0];
  __syncthreads();
}

// top-k of v [n] in place (v is destroyed): values and indices, best first
__device__ void block_topk(float *v, int n, int k, float *vals, int *idx, float *rv, int *ri) {
  for (int j = 0; j < k; ++j) {
    float b;
    int at;
    block_argmax(v, n, b, at, rv, ri);
    if (!threadIdx.x) { vals[j] = b; idx[j] = at; v[at] = -INFINITY; }
    __syncthreads();
  }
}

// per (row, head): the product-key choice; pos [m, heads * k] (value row, -1 for an untrained slot), w the softmax
__global__ void select_kernel(const float *s, const long long *slots, int R, int heads, int sub, int k, int *pos,
                              float *w) {
  extern __shared__ float sm[];
  float *a = sm;                      // [max(sub, k * k)]
  float *v1 = a + max(sub, k * k);    // [k]
  float *v2 = v1 + k, *tv = v2 + k;   // [k], [k]
  int *i1 = reinterpret_cast<int *>(tv + k), *i2 = i1 + k, *ti = i2 + k;
  float *rv = reinterpret_cast<float *>(ti + k);
  int *ri = reinterpret_cast<int *>(rv + 32);
  const int r = blockIdx.x / heads, h = blockIdx.x % heads;
  const float *s1 = s + (size_t(r) * heads + h) * 2 * sub, *s2 = s1 + sub;
  for (int i = threadIdx.x; i < sub; i += blockDim.x) a[i] = s1[i];
  __syncthreads();
  block_topk(a, sub, k, v1, i1, rv, ri);
  for (int i = threadIdx.x; i < sub; i += blockDim.x) a[i] = s2[i];
  __syncthreads();
  block_topk(a, sub, k, v2, i2, rv, ri);
  for (int i = threadIdx.x; i < k * k; i += blockDim.x) a[i] = v1[i / k] + v2[i % k];
  __syncthreads();
  block_topk(a, k * k, k, tv, ti, rv, ri);
  if (threadIdx.x < k) {
    const int j = threadIdx.x;
    float mx = tv[0], z = 0.f;
    for (int c = 0; c < k; ++c) z += expf(tv[c] - mx);
    const long long id = (long long)i1[ti[j] / k] * sub + i2[ti[j] % k];
    int lo = 0, hi = R;   // lower bound in the sorted slots
    while (lo < hi) { int mid = (lo + hi) >> 1; if (slots[mid] < id) lo = mid + 1; else hi = mid; }
    const size_t o = size_t(r) * heads * k + size_t(h) * k + j;
    pos[o] = (lo < R && slots[lo] == id) ? lo : -1;
    w[o] = expf(tv[j] - mx) / z;
  }
}

// out row r = sum over its n = heads * k choices of w * V[pos]; add: y = BF16(y + out), else out [m, dim] FP32
__global__ void combine_kernel(const int *pos, const float *w, const float *V, int n, int dim, __nv_bfloat16 *y,
                               float *out) {
  extern __shared__ int sp[];
  float *sw = reinterpret_cast<float *>(sp + n);
  const int r = blockIdx.y;
  for (int i = threadIdx.x; i < n; i += blockDim.x) { sp[i] = pos[size_t(r) * n + i]; sw[i] = w[size_t(r) * n + i]; }
  __syncthreads();
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  float acc = 0.f;
  for (int i = 0; i < n; ++i)
    if (sp[i] >= 0) acc += sw[i] * V[size_t(sp[i]) * dim + d];
  if (y) {
    __nv_bfloat16 &t = y[size_t(r) * dim + d];
    t = __float2bfloat16(__bfloat162float(t) + acc);
  } else {
    out[size_t(r) * dim + d] = acc;
  }
}

// t [m, r] FP32 = x [m, k] BF16 . A [r, k]^T    (one block a (row, j))
__global__ void lora_down_kernel(const __nv_bfloat16 *x, const float *A, float *t, int r, int k) {
  const int row = blockIdx.x / r, j = blockIdx.x % r;
  const __nv_bfloat16 *xr = x + size_t(row) * k;
  const float *a = A + size_t(j) * k;
  float acc = 0.f;
  for (int e = threadIdx.x; e < k; e += blockDim.x) acc += __bfloat162float(xr[e]) * a[e];
  __shared__ float red[256];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) t[blockIdx.x] = red[0];
}

// y [m, n] BF16 = BF16(y + scale * t [m, r] . B [n, r]^T)
__global__ void lora_up_kernel(const float *t, const float *B, __nv_bfloat16 *y, int n, int r, float scale) {
  extern __shared__ float tr[];
  const int row = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  for (int j = threadIdx.x; j < r; j += blockDim.x) tr[j] = t[size_t(row) * r + j];
  __syncthreads();
  if (c >= n) return;
  const float *b = B + size_t(c) * r;
  float acc = 0.f;
  for (int j = 0; j < r; ++j) acc += tr[j] * b[j];
  __nv_bfloat16 *o = y + size_t(row) * n + c;
  *o = __float2bfloat16(__bfloat162float(*o) + scale * acc);
}

struct Tensor {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t a = 0, b = 0;
};

}  // namespace

struct MemoryAdapter::Impl {
  std::string path, name;
  int layer = -1, heads = 0, qdim = 0, sub = 0, topk = 0, dim = 0, R = 0;
  Dev Wq, qscale, K1, K2, mean, slots, V;
  Dev xc, q, s, pos, w;
  int overlay_layer = -1;                 // the Engram overlay (host only: EngramAsync swaps the rows in)
  std::vector<int64_t> overlay_rows;
  std::vector<uint8_t> overlay_raw;
  struct Lora { Dev A, B; int r = 0, k = 0, n = 0; };
  std::map<std::string, Lora> lora;       // by ds41d's projection name, "layers.L.attn.wq_b"
  float lora_scale = 1.f;
  int lora_rank = 0;
  Dev lora_t;
  bool lora_trace = false;
  std::map<std::string, int> lora_seen;

  void run(const void *x, void *y, float *out, int m, cudaStream_t st) {
    for (int at = 0; at < m; at += kRows) {
      const int n = std::min(kRows, m - at);
      const auto *xr = static_cast<const __nv_bfloat16 *>(x) + size_t(at) * dim;
      const size_t total = size_t(n) * dim;
      center_kernel<<<unsigned((total + 255) / 256), 256, 0, st>>>(xr, mean.as<float>(), xc.as<float>(), n, dim);
      const int nq = heads * qdim;
      query_kernel<<<dim3((nq + kTile - 1) / kTile, (n + kTile - 1) / kTile), dim3(kTile, kTile), 0, st>>>(
          xc.as<float>(), Wq.as<float>(), qscale.as<float>(), q.as<float>(), n, nq, dim);
      scores_kernel<<<unsigned(n * heads * 2), 256, size_t(qdim / 2) * 4, st>>>(
          q.as<float>(), K1.as<float>(), K2.as<float>(), s.as<float>(), heads, qdim, sub);
      const size_t smem = (size_t(std::max(sub, topk * topk)) + 3 * topk) * 4 + 3 * size_t(topk) * 4 + 32 * 8;
      select_kernel<<<unsigned(n * heads), 1024, smem, st>>>(s.as<float>(), slots.as<long long>(), R, heads, sub,
                                                             topk, pos.as<int>(), w.as<float>());
      const int nc = heads * topk;
      combine_kernel<<<dim3((dim + 255) / 256, n), 256, size_t(nc) * 8, st>>>(
          pos.as<int>(), w.as<float>(), V.as<float>(), nc, dim,
          y ? static_cast<__nv_bfloat16 *>(y) + size_t(at) * dim : nullptr, out ? out + size_t(at) * dim : nullptr);
      ck(cudaGetLastError(), "launch");
    }
  }
};

MemoryAdapter::MemoryAdapter(const std::string &path) : p(std::make_unique<Impl>()) {
  p->path = path;
  std::ifstream mf(path + ".json");
  if (!mf) throw std::runtime_error("DS41_MEMORY_ADAPTER: cannot read " + path + ".json");
  const Json man = Json::parse(mf);
  p->name = man.value("name", path);
  const bool has_memory = man.contains("memory") && !man["memory"].is_null();
  const bool has_lora = man.contains("lora") && man["lora"].contains("sites") && !man["lora"]["sites"].empty();
  if (!has_memory && !has_lora) throw std::runtime_error("DS41_MEMORY_ADAPTER: " + path + " has no memory and no LoRA");
  if (has_lora)
    for (const auto &site : man["lora"]["sites"])
      if (site != "attn.wq_b" && site != "attn.wo_b")
        throw std::runtime_error("DS41_MEMORY_ADAPTER: " + p->name + " has LoRA site " + site.get<std::string>() +
                                 "; only attn.wq_b and attn.wo_b are supported (the prefill paths don't run the "
                                 "shared expert through the per-projection linears)");
  const Json mem = has_memory ? man["memory"] : Json::object();
  const std::string gate = mem.value("gate", std::string(has_memory ? "linear" : "none"));
  if (gate != "none")
    throw std::runtime_error("DS41_MEMORY_ADAPTER: " + p->name + " uses gate '" + gate + "'; only 'none' is supported");
  p->layer = has_memory ? mem.at("layer").get<int>() : -1;
  p->heads = mem.value("heads", 1);
  p->qdim = has_memory ? mem.at("qdim").get<int>() : 2;
  p->sub = has_memory ? mem.at("sub").get<int>() : 1;
  p->topk = has_memory ? mem.at("topk").get<int>() : 1;
  if (has_memory && p->layer < 0 || p->layer >= 40 || p->qdim % 2 || p->sub > 4096 || p->topk > 64 || p->topk * p->topk > 4096)
    throw std::runtime_error("DS41_MEMORY_ADAPTER: unsupported shape in " + p->name);

  const std::string st = path + ".safetensors";
  FILE *f = std::fopen(st.c_str(), "rb");
  if (!f) throw std::runtime_error("DS41_MEMORY_ADAPTER: cannot read " + st);
  struct Close { FILE *f; ~Close() { std::fclose(f); } } close{f};
  uint64_t hn = 0;
  if (std::fread(&hn, 8, 1, f) != 1 || hn > (64u << 20)) throw std::runtime_error("DS41_MEMORY_ADAPTER: bad header");
  std::string text(hn, '\0');
  if (std::fread(text.data(), 1, hn, f) != hn) throw std::runtime_error("DS41_MEMORY_ADAPTER: short header");
  const Json header = Json::parse(text);
  auto load = [&](const std::string &key, const char *dtype, std::vector<int64_t> shape, int free_dim = -1) {
    if (!header.contains(key)) throw std::runtime_error("DS41_MEMORY_ADAPTER: no " + key + " in " + st);
    const Json &t = header[key];
    if (t.at("dtype").get<std::string>() != dtype)
      throw std::runtime_error("DS41_MEMORY_ADAPTER: " + key + " is " + t.at("dtype").get<std::string>());
    auto got = t.at("shape").get<std::vector<int64_t>>();
    if (free_dim >= 0 && free_dim < int(shape.size()) && free_dim < int(got.size())) shape[free_dim] = got[free_dim];
    if (got != shape) throw std::runtime_error("DS41_MEMORY_ADAPTER: " + key + " has an unexpected shape");
    const uint64_t a = t.at("data_offsets").at(0).get<uint64_t>(), b = t.at("data_offsets").at(1).get<uint64_t>();
    std::vector<char> host(b - a);
#ifdef _WIN32
    if (_fseeki64(f, int64_t(8 + hn + a), SEEK_SET) || std::fread(host.data(), 1, b - a, f) != b - a)
#else
    if (std::fseek(f, long(8 + hn + a), SEEK_SET) || std::fread(host.data(), 1, b - a, f) != b - a)
#endif
      throw std::runtime_error("DS41_MEMORY_ADAPTER: short read of " + key);
    Dev d(b - a);
    ck(cudaMemcpy(d.p, host.data(), b - a, cudaMemcpyHostToDevice), "upload");
    return std::make_pair(std::move(d), got);
  };
  if (has_lora) {   // name_train.py's LoRA: lora.L{l}_attn_wq_b.A [rank, k], .B [n, rank], F32; scale
    const Json &lo = man["lora"];
    p->lora_rank = lo.value("rank", 16);
    p->lora_scale = lo.value("scale", 1.0f);
    for (int l : lo.at("layers").get<std::vector<int>>())
      for (const auto &site : lo["sites"]) {
        const std::string s = site.get<std::string>(), key = "lora.L" + std::to_string(l) + "_attn_" + s.substr(5);
        auto A = load(key + ".A", "F32", {p->lora_rank, -1}, 1);
        auto B = load(key + ".B", "F32", {-1, p->lora_rank}, 0);
        Impl::Lora L;
        L.r = p->lora_rank; L.k = int(A.second[1]); L.n = int(B.second[0]);
        L.A = std::move(A.first); L.B = std::move(B.first);
        p->lora["layers." + std::to_string(l) + ".attn." + s.substr(5)] = std::move(L);
      }
    if (p->lora_rank < 1 || p->lora_rank > 256) throw std::runtime_error("DS41_MEMORY_ADAPTER: LoRA rank out of range");
    p->lora_t = Dev(size_t(kRows) * p->lora_rank * 4);
    const char *tr = std::getenv("DS41_LORA_TRACE");
    p->lora_trace = tr && tr[0] == '1';
  }
  if (has_memory) {
  auto mean = load("memory.mean", "F32", {-1}, 0);
  p->dim = int(mean.second[0]);
  p->mean = std::move(mean.first);
  const int H = p->heads, Q = p->qdim, half = Q / 2;
  p->Wq = load("memory.Wq", "F32", {H, Q, p->dim}).first;
  p->qscale = load("memory.qscale", "F32", {H, Q}).first;
  p->K1 = load("memory.K1", "F32", {H, p->sub, half}).first;
  p->K2 = load("memory.K2", "F32", {H, p->sub, half}).first;
  auto slots = load("memory.slots", "I64", {-1}, 0);
  p->R = int(slots.second[0]);
  p->slots = std::move(slots.first);
  p->V = load("memory.V", "F32", {p->R, p->dim}).first;
  {   // the slot list must be sorted and unique (binary search)
    std::vector<long long> s(p->R);
    ck(cudaMemcpy(s.data(), p->slots.p, s.size() * 8, cudaMemcpyDeviceToHost), "slots");
    for (int i = 1; i < p->R; ++i)
      if (s[i] <= s[i - 1]) throw std::runtime_error("DS41_MEMORY_ADAPTER: slots not sorted");
  }
  if (man.contains("engram_overlay") && !man["engram_overlay"].is_null()) {
    // replacement Engram rows: kept on the host for EngramAsync (row ids sorted, unique; 264 raw bytes a row)
    const Json &ov = man["engram_overlay"];
    p->overlay_layer = ov.at("layer").get<int>();
    if ((p->overlay_layer != 1 && p->overlay_layer != 14) || ov.value("width", 256) != 256)
      throw std::runtime_error("DS41_MEMORY_ADAPTER: unsupported Engram overlay in " + p->name);
    auto rows = load("engram.rows", "I64", {-1}, 0);
    const size_t n = size_t(rows.second[0]);
    auto raw = load("engram.raw", "U8", {int64_t(n), 264});
    p->overlay_rows.resize(n);
    p->overlay_raw.resize(n * 264);
    ck(cudaMemcpy(p->overlay_rows.data(), rows.first.p, n * 8, cudaMemcpyDeviceToHost), "overlay rows");
    ck(cudaMemcpy(p->overlay_raw.data(), raw.first.p, n * 264, cudaMemcpyDeviceToHost), "overlay raw");
    for (size_t i = 1; i < n; ++i)
      if (p->overlay_rows[i] <= p->overlay_rows[i - 1])
        throw std::runtime_error("DS41_MEMORY_ADAPTER: Engram overlay rows not sorted");
  }
  }   // has_memory
  if (!has_memory) { p->name = man.value("name", path); return; }
  p->xc = Dev(size_t(kRows) * p->dim * 4);
  p->q = Dev(size_t(kRows) * p->heads * p->qdim * 4);
  p->s = Dev(size_t(kRows) * p->heads * 2 * p->sub * 4);
  p->pos = Dev(size_t(kRows) * p->heads * p->topk * 4);
  p->w = Dev(size_t(kRows) * p->heads * p->topk * 4);
  if (std::max(p->sub, p->topk * p->topk) * 4 + 6 * p->topk * 4 + 256 > 48 * 1024)
    throw std::runtime_error("DS41_MEMORY_ADAPTER: select needs more than 48 KiB of shared memory");
}

MemoryAdapter::~MemoryAdapter() = default;

std::unique_ptr<MemoryAdapter> MemoryAdapter::from_env() {
  const char *v = std::getenv("DS41_MEMORY_ADAPTER");
  if (!v || !*v || std::string(v) == "0") return nullptr;
  auto m = std::make_unique<MemoryAdapter>(v);
  std::fprintf(stderr, "%s\n", m->describe().c_str());
  return m;
}

int MemoryAdapter::layer() const { return p->layer; }
int MemoryAdapter::overlay_layer() const { return p->overlay_layer; }
const std::vector<int64_t> &MemoryAdapter::overlay_rows() const { return p->overlay_rows; }
const std::vector<uint8_t> &MemoryAdapter::overlay_raw() const { return p->overlay_raw; }

void MemoryAdapter::add(const void *x, void *y, int m, cudaStream_t stream) {
  if (m > 0) p->run(x, y, nullptr, m, stream);
}

void MemoryAdapter::output(const void *x, float *out, int m, cudaStream_t stream) {
  if (m > 0) p->run(x, nullptr, out, m, stream);
}

bool MemoryAdapter::has_lora() const { return !p->lora.empty(); }

void MemoryAdapter::lora(const std::string &name, const void *x, void *y, int m, cudaStream_t stream) {
  if (m <= 0 || p->lora.empty()) return;
  auto it = p->lora.find(name);
  if (it == p->lora.end()) return;
  const auto &L = it->second;
  if (p->lora_trace && p->lora_seen[name]++ < 2)
    std::fprintf(stderr, "lora: %s m=%d k=%d n=%d\n", name.c_str(), m, L.k, L.n);
  for (int at = 0; at < m; at += kRows) {
    const int rows = std::min(kRows, m - at);
    lora_down_kernel<<<unsigned(rows * L.r), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16 *>(x) + size_t(at) * L.k, L.A.as<float>(), p->lora_t.as<float>(), L.r, L.k);
    lora_up_kernel<<<dim3((L.n + 255) / 256, rows), 256, size_t(L.r) * 4, stream>>>(
        p->lora_t.as<float>(), L.B.as<float>(), static_cast<__nv_bfloat16 *>(y) + size_t(at) * L.n, L.n, L.r,
        p->lora_scale);
    ck(cudaGetLastError(), "lora launch");
  }
}

std::string MemoryAdapter::describe() const {
  std::ostringstream o;
  o << "adapter " << p->name << ": ";
  if (p->layer >= 0) o << "memory at layer " << p->layer << ", " << p->heads << " heads x top " << p->topk
    << " of " << p->sub << "^2 slots, " << p->R << " trained";
  else o << "no memory";
  if (!p->lora.empty()) o << "; LoRA rank " << p->lora_rank << " scale " << p->lora_scale << " on " << p->lora.size()
    << " projections";
  if (p->overlay_layer >= 0)
    o << "; Engram overlay at layer " << p->overlay_layer << ", " << p->overlay_rows.size() << " rows";
  o << " (" << p->path << ")";
  return o.str();
}

}  // namespace ds41e
