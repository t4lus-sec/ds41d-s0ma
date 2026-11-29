#include "ds41/dfly2.hpp"
#include "ds41/engine.hpp"
#include "ds41/spark.h"
#include "ds41/target_shared.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" size_t ds41_draft_draw_scratch_bytes();
extern "C" int ds41_draft_draw_gpu(const float *logits, int n, double temperature, uint64_t seed, uint64_t step,
                                   uint32_t slot, uint32_t purpose, double *q, void *scratch, void **result,
                                   cudaStream_t stream);
extern "C" size_t ds41_verify_draw_scratch_bytes();
extern "C" size_t ds41_verify_draw_result_bytes();
extern "C" int ds41_verify_draw_gpu(const float *logits, int n, int count, const double *const *q, const int32_t *d,
                                    double temperature, uint64_t seed, uint64_t step, double *p, void *scratch,
                                    void **result, cudaStream_t stream);

namespace ds41e {
namespace {

void cuda_ck(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("dfly2 CUDA: ") + cudaGetErrorString(e));
}

int gpu_verify_mode() {
  static const int mode = [] {
    const char *v = std::getenv("DS41_SPARK_GPU_VERIFY");
    if (!v || !*v || v[0] == '0') return 0;
    return std::string(v) == "check" ? 2 : 1;
  }();
  return mode;
}
bool gpu_verify_on() { return gpu_verify_mode() != 0; }

class Dfly2Target final : public Forward, public DraftProvider {
  std::unique_ptr<Forward> target_;
  std::unique_ptr<Dfly2Engine> dfly2_;
  ds41_target_weights_v2 weights_{};
  ds41_target_services_v1 services_{};
  int fixed_width_ = 0; // 0 => default 6 (5 drafts), else 1..6

  // GPU draft draw & verify buffers (same path as SparkTarget)
  double *draw_q_dev_ = nullptr;
  void *draw_scratch_ = nullptr;
  double *draw_q_host_ = nullptr;
  void *draw_result_host_ = nullptr;
  double *onehot_host_ = nullptr;
  bool q_tail_dirty_[5] = {true, true, true, true, true};
  double *verify_p_dev_ = nullptr;
  void *verify_scratch_ = nullptr;
  void *verify_result_host_ = nullptr;
  uint64_t gpu_verify_steps_ = 0, gpu_verify_fallbacks_ = 0, gpu_verify_mismatches_ = 0;
  uint64_t multi_drafts_ = 0;

  // Timing telemetry (DS41_SPARK_TIMING=1)
  bool timing_ = false, forward_timed_ = false;
  cudaEvent_t tev_[4] = {};
  double forward_gpu_ms_ = 0, draw_gpu_ms_ = 0;
  uint64_t forwards_timed_ = 0, draws_timed_ = 0;

  void timing_events() {
    if (tev_[0]) return;
    for (auto &e : tev_) cuda_ck(cudaEventCreate(&e));
  }

  void ensure_draw_buffers() {
    if (draw_q_dev_) return;
    const size_t n = size_t(vocab());
    cuda_ck(cudaMalloc(reinterpret_cast<void **>(&draw_q_dev_),
                       (gpu_verify_on() ? 5 : 1) * n * sizeof(double)));
    cuda_ck(cudaMalloc(&draw_scratch_, ds41_draft_draw_scratch_bytes()));
    cuda_ck(cudaMallocHost(reinterpret_cast<void **>(&draw_q_host_), n * sizeof(double)));
    cuda_ck(cudaMallocHost(&draw_result_host_, 64));
    std::fill(q_tail_dirty_, q_tail_dirty_ + 5, true);
    std::memset(draw_q_host_, 0, n * sizeof(double));
  }

public:
  Dfly2Target(std::unique_ptr<Forward> target, const std::string &dir, int fixed_width)
      : target_(std::move(target)), fixed_width_(fixed_width) {
    if (fixed_width < 0 || fixed_width > 6 || !target_)
      throw std::invalid_argument("DFly2 fixed width must be 0..6");
    if (ds41_target_query(target_.get(), DS41_TARGET_WEIGHTS, 2, &weights_, sizeof(weights_)) ||
        ds41_target_query(target_.get(), DS41_TARGET_SERVICES, 1, &services_, sizeof(services_)))
      throw std::runtime_error("DFly2: native target weights-v2/services unavailable");
    Dfly2TargetState probe{};
    if (!target_->dfly2_state(probe))
      throw std::runtime_error("DFly2: target does not expose dfly2_state (set DS41_DFLY2_DIR)");

    Dfly2Engine::Init init{};
    init.dir = dir;
    init.stream = weights_.cuda_stream;
    init.blas = weights_.blas_handle;
    init.embed_bf16 = weights_.embedding_bf16;
    init.vocab = target_->vocab();
    if (services_.head) {
      init.head_fn = services_.head;
      init.head_user = services_.user;
    } else {
      ds41_target_tensor_v1 view{};
      if (ds41_target_tensor(target_.get(), "head.weight", 1, &view, sizeof(view)))
        throw std::runtime_error("DFly2: missing shared target head.weight");
      init.head_weight = view.data;
      init.head_dtype = view.dtype;
    }
    dfly2_ = std::make_unique<Dfly2Engine>(init);
    if (const char *v = std::getenv("DS41_SPARK_TIMING"); v && v[0] == '1') timing_ = true;
  }

  ~Dfly2Target() override {
    if (weights_.cuda_stream)
      cudaStreamSynchronize(static_cast<cudaStream_t>(weights_.cuda_stream));
    for (auto e : tev_)
      if (e) cudaEventDestroy(e);
    if (draw_q_dev_) cudaFree(draw_q_dev_);
    if (draw_scratch_) cudaFree(draw_scratch_);
    if (draw_q_host_) cudaFreeHost(draw_q_host_);
    if (draw_result_host_) cudaFreeHost(draw_result_host_);
    if (onehot_host_) cudaFreeHost(onehot_host_);
    if (verify_p_dev_) cudaFree(verify_p_dev_);
    if (verify_scratch_) cudaFree(verify_scratch_);
    if (verify_result_host_) cudaFreeHost(verify_result_host_);
  }

  // --- Forward pass-throughs (DFly2 has zero private KV state!) ---
  int vocab() const override { return target_->vocab(); }
  int eos() const override { return target_->eos(); }
  void begin_request() override { target_->begin_request(); }
  void reset() override { target_->reset(); }
  void begin_prompt(int64_t rows, bool append) override { target_->begin_prompt(rows, append); }
  void end_prompt(bool complete) override { target_->end_prompt(complete); }
  bool supports_prefill(PrefillMode mode, size_t rows) const override {
    return target_->supports_prefill(mode, rows);
  }
  PrefillResult prefill(const std::vector<int> &ids, const PrefillOptions &o) override {
    return target_->prefill(ids, o);
  }
  std::vector<std::vector<float>> verify(const std::vector<int> &ids) override {
    return target_->verify(ids);
  }
  void commit(size_t count) override { target_->commit(count); }
  void rollback(int64_t position) override { target_->rollback(position); }
  std::shared_ptr<Snapshot> snapshot() override { return target_->snapshot(); }
  void restore(const Snapshot &s) override { target_->restore(s); }
  std::shared_ptr<Snapshot> save_conversation() override { return target_->save_conversation(); }
  void load_conversation(const Snapshot &s) override { target_->load_conversation(s); }
  bool write_conversation(const Snapshot &s, std::ostream &out) const override {
    return target_->write_conversation(s, out);
  }
  std::shared_ptr<Snapshot> read_conversation(std::istream &in) const override {
    return target_->read_conversation(in);
  }
  std::vector<int> cached_prefix() const override { return target_->cached_prefix(); }
  int live_slots() const override { return target_->live_slots(); }
  int64_t slot_context() const override { return target_->slot_context(); }
  int64_t committed_position() const override { return target_->committed_position(); }
  void swap_slot(int k) override { target_->swap_slot(k); }
  bool supports_verify_multi() const override { return target_->supports_verify_multi(); }
  std::vector<std::vector<std::vector<float>>> verify_multi(const std::vector<VerifyGroup> &g) override {
    return target_->verify_multi(g);
  }
  void commit_group(size_t g, size_t accepted) override { target_->commit_group(g, accepted); }
  bool supports_prefill_multi() const override { return target_->supports_prefill_multi(); }
  std::vector<PrefillResult> prefill_multi(const std::vector<PrefillGroup> &g,
                                           const std::function<void(size_t, bool)> &cb) override {
    return target_->prefill_multi(g, cb);
  }
  bool supports_scratch_prefill() const override { return target_->supports_scratch_prefill(); }
  int64_t scratch_context() const override { return target_->scratch_context(); }
  std::vector<ScoreOutput> score_batch(const std::vector<ScoreItem> &items, int topk,
                                       int cache_prefix_len, const PrefillOptions &o) override {
    return target_->score_batch(items, topk, cache_prefix_len, o);
  }
  std::map<std::string, std::vector<uint8_t>> live_state() override { return target_->live_state(); }
  ds41_target_weights_v2 shared_weights() const override { return target_->shared_weights(); }
  ds41_target_services_v1 services() override { return target_->services(); }
  ds41_target_tensor_v1 resident_tensor(const std::string &name) const override {
    return target_->resident_tensor(name);
  }
  std::vector<std::string> resident_names(const std::string &prefix) const override {
    return target_->resident_names(prefix);
  }
  ds41_target_capture_v1 captures() const override { return target_->captures(); }
  void set_capture_sink(ds41_target_capture_sink sink, void *user) override {
    target_->set_capture_sink(sink, user);
  }
  uint64_t prefetch_experts(const std::vector<uint32_t> &ids, PrefetchIntent intent) override {
    return target_->prefetch_experts(ids, intent);
  }
  void cancel_prefetch(uint64_t ticket) override { target_->cancel_prefetch(ticket); }
  DemandCounters demand_counters() const override { return target_->demand_counters(); }
  const float *device_logits(int &rows) const override { return target_->device_logits(rows); }
  bool dfly2_state(Dfly2TargetState &out) const override { return target_->dfly2_state(out); }
  DraftProvider *drafter() override { return this; }

  Json counters() const override {
    auto out = target_->counters();
    out["dfly2_active"] = true;
    out["dfly2_weight_bytes"] = dfly2_->weight_bytes();
    out["dfly2_fixed_width"] = fixed_width_;
    out["dfly2_multi_drafts"] = multi_drafts_;
    out["spark_native_candidate"] = true;
    out["spark_sampling_path"] =
        gpu_verify_on() ? "dfly2-device-fp64" : "dfly2-host-fp64";
    if (gpu_verify_on()) {
      out["spark_gpu_verify_steps"] = gpu_verify_steps_;
      out["spark_gpu_verify_fallbacks"] = gpu_verify_fallbacks_;
    }
    if (gpu_verify_mode() == 2) out["spark_gpu_verify_mismatches"] = gpu_verify_mismatches_;
    if (timing_) {
      out["spark_forward_gpu_ms"] = forward_gpu_ms_;
      out["spark_forwards_timed"] = forwards_timed_;
      out["spark_draw_gpu_ms"] = draw_gpu_ms_;
      out["spark_draws_timed"] = draws_timed_;
    }
    return out;
  }

  // --- DraftProvider implementation ---
  float last_confidence() const override { return std::numeric_limits<float>::quiet_NaN(); }
  int max_width() const override { return fixed_width_ ? fixed_width_ : 6; }

  int choose_width(int maximum) override {
    Dfly2TargetState st{};
    if (!target_->dfly2_state(st) || st.committed < 1 || st.committed + 6 > st.rope_rows)
      return 1;
    const int cap = fixed_width_ ? std::min(maximum, fixed_width_) : std::min(maximum, 6);
    return std::max(1, cap);
  }

  int prepare(const DraftContext &context) override { return choose_width(context.maximum_width); }

  void begin(int anchor) override {
    Dfly2TargetState st{};
    if (!target_->dfly2_state(st))
      throw std::runtime_error("dfly2: target state unavailable");
    auto stream = static_cast<cudaStream_t>(weights_.cuda_stream);
    if (timing_) {
      timing_events();
      cuda_ck(cudaEventRecord(tev_[0], stream));
    }
    dfly2_->forward(st, anchor);
    if (timing_) {
      cuda_ck(cudaEventRecord(tev_[1], stream));
      forward_timed_ = true;
    }
  }

  std::vector<float> logits(int k, int previous) override {
    const float *data = dfly2_->step(k, previous);
    std::vector<float> out(static_cast<size_t>(vocab()));
    auto stream = static_cast<cudaStream_t>(weights_.cuda_stream);
    cuda_ck(cudaMemcpyAsync(out.data(), data, out.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream));
    cuda_ck(cudaStreamSynchronize(stream));
    return out;
  }

  bool draw_gpu(int k, int previous, double temperature, double top_p, uint64_t seed, uint64_t step,
                uint32_t slot, uint32_t purpose, DraftDraw &out) override {
    static const bool on = [] {
      const char *v = std::getenv("DS41_SPARK_GPU_DRAW");
      return v && v[0] == '1';
    }();
    if (!on || top_p != 1.0 || !(temperature >= 0) || k < 0 || k > 4) return false;
    ensure_draw_buffers();
    auto stream = static_cast<cudaStream_t>(weights_.cuda_stream);
    const size_t n = size_t(vocab());
    const int cut = ds41_spark_vocab_cut();
    const size_t drawn = cut ? size_t(cut) : n;
    const int region = gpu_verify_on() ? k : 0;
    if (cut && q_tail_dirty_[region]) {
      cuda_ck(cudaMemsetAsync(draw_q_dev_ + size_t(region) * n + drawn, 0,
                              (n - drawn) * sizeof(double), stream));
      q_tail_dirty_[region] = false;
    }
    if (timing_) {
      timing_events();
      cuda_ck(cudaEventRecord(tev_[2], stream));
    }
    const float *data = dfly2_->step(k, previous);
    const double t = temperature > 0 ? std::max(temperature, 1e-5) : 0.0;
    void *result = nullptr;
    double *q_dev = draw_q_dev_ + (gpu_verify_on() ? size_t(k) * n : 0);
    cuda_ck(cudaError_t(ds41_draft_draw_gpu(data, int(drawn), t, seed, step, slot, purpose, q_dev,
                                            draw_scratch_, &result, stream)));
    if (timing_) cuda_ck(cudaEventRecord(tev_[3], stream));
    cuda_ck(cudaMemcpyAsync(draw_result_host_, result, 24, cudaMemcpyDeviceToHost, stream));
    if (t > 0 && !gpu_verify_on())
      cuda_ck(cudaMemcpyAsync(draw_q_host_, draw_q_dev_, drawn * sizeof(double),
                              cudaMemcpyDeviceToHost, stream));
    cuda_ck(cudaStreamSynchronize(stream));
    if (timing_) {
      float ms = 0;
      cuda_ck(cudaEventElapsedTime(&ms, tev_[2], tev_[3]));
      draw_gpu_ms_ += ms;
      ++draws_timed_;
      if (forward_timed_) {
        cuda_ck(cudaEventElapsedTime(&ms, tev_[0], tev_[1]));
        forward_gpu_ms_ += ms;
        ++forwards_timed_;
        forward_timed_ = false;
      }
    }
    const auto *r = static_cast<const char *>(draw_result_host_);
    int32_t token = -1;
    double c = 0;
    std::memcpy(&token, r, 4);
    std::memcpy(&c, r + 8, 8);
    if (token < 0 || size_t(token) >= drawn || !std::isfinite(c))
      throw std::runtime_error(token == -2 ? "DFly2 draft logits not finite"
                                           : "DFly2 GPU draft draw found no token");
    out.token = token;
    out.confidence = c;
    out.head = std::numeric_limits<float>::quiet_NaN();
    out.q = t > 0 && !gpu_verify_on() ? draw_q_host_ : nullptr;
    out.q_device = t > 0 && gpu_verify_on() ? q_dev : nullptr;
    return true;
  }

  bool verify_gpu(const std::vector<int> &proposals, const std::vector<const double *> &q,
                  double temperature, uint64_t seed, uint64_t step, std::vector<int> &emitted,
                  size_t &accepted, bool &rejected) override {
    if (!gpu_verify_on() || !(temperature > 0) || proposals.size() > 5 ||
        q.size() != proposals.size())
      return false;
    int rows = 0;
    const float *logits_dev = target_->device_logits(rows);
    const size_t n = size_t(vocab());
    const bool cut = rows == int(proposals.size());
    if (!logits_dev || (rows != int(proposals.size()) + 1 && !cut) || rows > 6) {
      ++gpu_verify_fallbacks_;
      return false;
    }
    if (!verify_p_dev_) {
      cuda_ck(cudaMalloc(reinterpret_cast<void **>(&verify_p_dev_), 6 * n * sizeof(double)));
      cuda_ck(cudaMalloc(&verify_scratch_, ds41_verify_draw_scratch_bytes()));
      cuda_ck(cudaMallocHost(&verify_result_host_, ds41_verify_draw_result_bytes()));
    }
    std::vector<int32_t> d(proposals.begin(), proposals.end());
    auto stream = static_cast<cudaStream_t>(weights_.cuda_stream);
    void *result = nullptr;
    cuda_ck(cudaError_t(ds41_verify_draw_gpu(logits_dev, int(n), int(d.size()), q.data(), d.data(),
                                             temperature, seed, step, verify_p_dev_,
                                             verify_scratch_, &result, stream)));
    cuda_ck(cudaMemcpyAsync(verify_result_host_, result, ds41_verify_draw_result_bytes(),
                            cudaMemcpyDeviceToHost, stream));
    cuda_ck(cudaStreamSynchronize(stream));
    int32_t r[10];
    std::memcpy(r, verify_result_host_, sizeof(r));
    if (r[9] || r[6] < 1 || r[6] > int32_t(proposals.size()) + 1 || r[7] < 0 || r[7] > r[6]) {
      ++gpu_verify_fallbacks_;
      return false;
    }
    for (int i = 0; i < r[6]; ++i)
      if (r[i] < 0 || size_t(r[i]) >= n) {
        ++gpu_verify_fallbacks_;
        return false;
      }
    emitted.assign(r, r + r[6]);
    accepted = size_t(r[7]);
    rejected = r[8] != 0;
    ++gpu_verify_steps_;
    if (gpu_verify_mode() == 2) {
      std::vector<std::vector<float>> x(static_cast<size_t>(rows + (cut ? 1 : 0)),
                                        std::vector<float>(n));
      for (int i = 0; i < int(x.size()); ++i)
        cuda_ck(cudaMemcpyAsync(x[i].data(), logits_dev + size_t(i) * n, n * 4,
                                cudaMemcpyDeviceToHost, stream));
      std::vector<Distribution> qh(q.size());
      for (size_t k = 0; k < q.size(); ++k) fetch_q(q[k], qh[k]);
      cuda_ck(cudaStreamSynchronize(stream));
      const auto host =
          reject_sample(proposals, qh, probabilities_rows(x, temperature, 1.0), Rng{seed}, step,
                        temperature);
      if (host.emitted != emitted || host.accepted != accepted || host.rejected != rejected) {
        ++gpu_verify_mismatches_;
        emitted = host.emitted;
        accepted = host.accepted;
        rejected = host.rejected;
      }
    }
    return true;
  }

  const double *onehot_q(int k, int token) override {
    if (!gpu_verify_on() || k < 0 || k > 4) return nullptr;
    const size_t n = size_t(vocab());
    if (token < 0 || size_t(token) >= n) return nullptr;
    ensure_draw_buffers();
    if (!onehot_host_) {
      void *h = nullptr;
      cuda_ck(cudaMallocHost(&h, sizeof(double)));
      onehot_host_ = static_cast<double *>(h);
      *onehot_host_ = 1.0;
    }
    auto stream = static_cast<cudaStream_t>(weights_.cuda_stream);
    double *q = draw_q_dev_ + size_t(k) * n;
    cuda_ck(cudaMemsetAsync(q, 0, n * sizeof(double), stream));
    cuda_ck(cudaMemcpyAsync(q + token, onehot_host_, sizeof(double), cudaMemcpyHostToDevice,
                            stream));
    q_tail_dirty_[k] = size_t(token) >= size_t(ds41_spark_vocab_cut());
    return q;
  }

  void fetch_q(const double *q_device, std::vector<double> &out) override {
    const size_t n = size_t(vocab());
    out.resize(n);
    auto stream = static_cast<cudaStream_t>(weights_.cuda_stream);
    cuda_ck(cudaMemcpyAsync(out.data(), q_device, n * sizeof(double), cudaMemcpyDeviceToHost,
                            stream));
    cuda_ck(cudaStreamSynchronize(stream));
  }

  bool draft_one(int slot, int anchor, double temperature, double top_p, uint64_t seed,
                 uint64_t step, int &token, std::vector<double> &q) override {
    if (slot < 0 || slot >= target_->live_slots()) return false;
    if (slot) target_->swap_slot(slot);
    struct Back {
      Forward &t;
      int k;
      ~Back() {
        if (k) {
          try {
            t.swap_slot(k);
          } catch (...) {
          }
        }
      }
    } back{*target_, slot};
    Dfly2TargetState st{};
    if (!target_->dfly2_state(st) || st.committed < 1 || st.committed + 6 > st.rope_rows)
      return false;
    begin(anchor);
    DraftDraw g;
    if (draw_gpu(0, anchor, temperature, top_p, seed, step, 0, uint32_t(Purpose::Draft), g)) {
      token = g.token;
      if (temperature > 0) {
        if (g.q)
          q.assign(g.q, g.q + vocab());
        else if (g.q_device)
          fetch_q(g.q_device, q);
        else
          return false;
      } else {
        q.clear();
      }
    } else {
      auto l = logits(0, anchor);
      if (temperature == 0) {
        token = argmax(l);
        q.clear();
      } else {
        q = probabilities(l, temperature, top_p);
        token = sample(q, Rng{seed}, step, 0, Purpose::Draft);
      }
    }
    ++multi_drafts_;
    return true;
  }

  void observe(const DraftObservation &) override {}
};

} // namespace

std::unique_ptr<Forward> make_dfly2_target(std::unique_ptr<Forward> target,
                                           const std::string &dir, int fixed_width) {
  return std::make_unique<Dfly2Target>(std::move(target), dir, fixed_width);
}

} // namespace ds41e
