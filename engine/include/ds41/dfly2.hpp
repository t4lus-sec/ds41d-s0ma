#pragma once
#include "ds41/engine.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace ds41e {

// Native CUDA implementation of AngelSlim/DS-V4.1-Flash-DFly2-B6:
//   - 3 MoE decoder layers (hc_mult=4, DSV41DraftAttention reading target's windows[28,32,36]
//     and globals[20] at top-512 picks, 128 MXFP4 routed experts top-3 + BF16 shared expert)
//   - MTP slot0 fusion (target post-final_norm hidden state at committed-1 + anchor embedding)
//   - Slot-by-slot HiddenStatesCorrection (MLP + DSV41AttentiveCorrection with layer-36 context
//     attention and gated causal intra-block attention) + shared target LM head.
class Dfly2Engine {
public:
  struct Init {
    std::string dir;
    void *stream = nullptr;
    void *blas = nullptr;
    const void *embed_bf16 = nullptr;   // [V, 5120] BF16 (device or mapped host)
    const void *head_weight = nullptr;  // optional native head (BF16 or F32)
    int head_dtype = -1;                // DS41_TARGET_BF16 or DS41_TARGET_F32
    ds41_target_head_fn head_fn = nullptr;
    void *head_user = nullptr;
    int vocab = 129280;
  };

  explicit Dfly2Engine(const Init &init);
  ~Dfly2Engine();
  Dfly2Engine(const Dfly2Engine &) = delete;
  Dfly2Engine &operator=(const Dfly2Engine &) = delete;

  // Run MTP slot0 fusion + 3-layer block-parallel backbone (B=6) + final_norm + slot 0 block key.
  void forward(const Forward::Dfly2TargetState &state, int anchor);

  // Run slot s = k + 1 (k in 0..4) HiddenStatesCorrection + DSV41AttentiveCorrection + LM head.
  // Returns device pointer to FP32[vocab] logits (valid on stream until next step() or forward()).
  const float *step(int k, int previous);

  // Total GPU weight bytes loaded from dir.
  size_t weight_bytes() const;

  // Standalone parity entry point (no target KV caches needed: takes pre-unpacked context KVs).
  void parity_run(int64_t committed, int n_ctx, const int32_t *ctx_valid_dev,
                  const void *anchor_emb_bf16, const void *mask_emb_bf16,
                  const void *prev_embs_bf16, const void *last_hidden_bf16,
                  const void *const ctx_kvs_bf16[3], const float *rope_compressed,
                  void *out_h_final_bf16, void *out_h_corr_bf16);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace ds41e
