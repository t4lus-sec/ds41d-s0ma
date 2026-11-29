#pragma once
#include "ds41/engine.hpp"
#include <memory>
namespace ds41e {
// Optional additive host-store consumer. The library owns hashing/IO/cache;
// this class only keeps its C ABI, tickets and dynamic-library lifetime intact.
class EngramAsync {
  struct Impl;
  std::shared_ptr<Impl> impl;

public:
  class Ticket {
    friend class EngramAsync;
    std::shared_ptr<Impl> owner;
    void *ticket = nullptr;
    // the name adapter's Engram overlay: (row index in this ticket, replacement raw row), and the patched copy
    std::vector<std::pair<size_t, const uint8_t *>> overlay;
    std::vector<uint8_t> patched;
    Ticket(std::shared_ptr<Impl>, void *);

  public:
    ~Ticket();
    const void *wait(size_t expected_rows);
  };
  EngramAsync(const std::string &library, const Config &);
  std::unique_ptr<Ticket> submit(int layer, const std::vector<int64_t> &rows);
  // The name adapter's Engram overlay (DS41_MEMORY_ADAPTER's engram.raw): these rows of `layer` (1 or 14) read the
  // given raw rows (264 bytes each: E4M3[256] then E8M0[8], the store's format) instead of the store's, in every
  // ticket submitted from then on. Set once at load, before any submit.
  void set_overlay(int layer, const std::vector<int64_t> &rows, const std::vector<uint8_t> &raw);
  void dequant(const void *raw_device, void *bf16, int rows, void *stream);
  uint64_t cache_rows() const;   // s0ma change 119: the store's row cache, in rows
  Json stats() const;
};
} // namespace ds41e
