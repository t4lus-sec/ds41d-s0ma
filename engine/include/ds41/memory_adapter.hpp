#pragma once
// The name adapter's product-key memory (~/.ds41/name/name_train.py, MemoryLayer), applied in the target forward.
// DS41_MEMORY_ADAPTER=PATH/adapter-NAME (PATH/adapter-NAME.safetensors and .json, as name_train.py saves them): at the
// adapter's layer, every FFN output row y gets y + memory(x), x that row's FFN input (after ffn_norm), in every path
// (one(), the batched hot path, the three prefill epilogues). Exact to name_train.py's forward up to FP32 summation
// order and one extra BF16 rounding (ds41d's y is BF16 when the memory adds; the port adds before rounding).
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ds41e {

class MemoryAdapter {
public:
  // nullptr unless DS41_MEMORY_ADAPTER is set (and not "0"); throws on a bad adapter
  static std::unique_ptr<MemoryAdapter> from_env();
  explicit MemoryAdapter(const std::string &path);
  ~MemoryAdapter();
  int layer() const;
  // the adapter's Engram overlay (name_train.py --engram-overlay), for EngramAsync::set_overlay: its Engram layer
  // (-1: none), the replaced row ids and their raw rows (264 bytes each, the store's format)
  int overlay_layer() const;
  const std::vector<int64_t> &overlay_rows() const;
  const std::vector<uint8_t> &overlay_raw() const;
  // y [m, dim] BF16 = BF16(y + memory(x)), x [m, dim] BF16; any m (chunked)
  void add(const void *x, void *y, int m, cudaStream_t stream);
  // out [m, dim] FP32 = memory(x) (the parity test)
  void output(const void *x, float *out, int m, cudaStream_t stream);
  std::string describe() const;
  // the adapter's LoRA (name_train.py --arms attn): y [m, n] BF16 = BF16(y + scale * (x A^T) B^T) for the projection
  // `name` ("layers.L.attn.wq_b" / ".wo_b"), x [m, k] BF16 its input; a no-op for projections without one
  bool has_lora() const;
  void lora(const std::string &name, const void *x, void *y, int m, cudaStream_t stream);

private:
  struct Impl;
  std::unique_ptr<Impl> p;
};

}  // namespace ds41e
