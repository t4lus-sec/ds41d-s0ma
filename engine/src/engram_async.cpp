#include "ds41/engram_async.hpp"
#include "ds41/engram.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef near
#undef far
#undef small
#undef interface
#undef ERROR
#undef DELETE
#else
#include <dlfcn.h>
#endif
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
namespace ds41e {
struct EngramAsync::Impl {
  void *library = nullptr;
  ds41_engram_store *store = nullptr;
  uint64_t cache_rows = 0;   // s0ma change 119
  // the name adapter's Engram overlay, per Engram layer (1, 14): row id -> its index in raw (read-only once set)
  std::unordered_map<int64_t, size_t> overlay_index[2];
  std::vector<uint8_t> overlay_raw[2];
  std::atomic<uint64_t> overlay_swapped{0};
  decltype(&ds41_engram_open) open;
  decltype(&ds41_engram_close) close;
  decltype(&ds41_engram_submit) submit;
  decltype(&ds41_engram_wait) wait;
  decltype(&ds41_engram_data) data;
  decltype(&ds41_engram_ticket_free) free;
  decltype(&ds41_engram_dequant) dequant;
  decltype(&ds41_engram_get_stats) stats;
  decltype(&ds41_engram_error) error;
  template <class T> T symbol(const char *name) {
#ifdef _WIN32
    auto p = GetProcAddress(reinterpret_cast<HMODULE>(library), name);
    if (!p)
      throw std::runtime_error(std::string("Engram symbol ") + name + ": Win32 error " +
                               std::to_string(GetLastError()));
    return reinterpret_cast<T>(p);
#else
    dlerror();
    auto p = dlsym(library, name);
    const char *e = dlerror();
    if (e || !p)
      throw std::runtime_error(std::string("Engram symbol ") + name + ": " +
                               (e ? e : "null"));
    return reinterpret_cast<T>(p);
#endif
  }
  explicit Impl(const std::string &path) {
#ifdef _WIN32
    library = reinterpret_cast<void *>(LoadLibraryA(path.c_str()));
    if (!library)
      throw std::runtime_error("Engram LoadLibrary failed (" + std::to_string(GetLastError()) + "): " + path);
#else
    library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library)
      throw std::runtime_error(std::string("Engram dlopen: ") + dlerror());
#endif
    try {
#define SYMBOL(name) name = symbol<decltype(name)>("ds41_engram_" #name)
      SYMBOL(open);
      SYMBOL(close);
      SYMBOL(submit);
      SYMBOL(wait);
      SYMBOL(data);
      free = symbol<decltype(free)>("ds41_engram_ticket_free");
      SYMBOL(dequant);
      stats = symbol<decltype(stats)>("ds41_engram_get_stats");
      SYMBOL(error);
#undef SYMBOL
    } catch (...) {
#ifdef _WIN32
      FreeLibrary(reinterpret_cast<HMODULE>(library));
#else
      dlclose(library);
#endif
      library = nullptr;
      throw;
    }
  }
  ~Impl() {
    if (store)
      close(store);
    if (library) {
#ifdef _WIN32
      FreeLibrary(reinterpret_cast<HMODULE>(library));
#else
      dlclose(library);
#endif
    }
  }
  void check(int rc) const {
    if (rc)
      throw std::runtime_error(std::string("Engram store: ") + error());
  }
};
EngramAsync::EngramAsync(const std::string &library, const Config &c)
    : impl(std::make_shared<Impl>(library)) {
  const std::string index = c.weights + "/model.safetensors.index.json";
  ds41_engram_config cfg{};
  cfg.struct_bytes = sizeof(cfg);
  cfg.abi_version = DS41_ENGRAM_ABI_VERSION;
  cfg.weight_root = c.weights.c_str();
  cfg.index_json = index.c_str();
  cfg.hash_json = c.engram.c_str();
  cfg.integrity_json = c.receipt.c_str();
  cfg.cache_rows = 65536;
  // s0ma change 97: the store's RAM cache of rows (264 B each, pinned), DS41_ENGRAM_CACHE_ROWS 0..16777216
  if (const char *v = std::getenv("DS41_ENGRAM_CACHE_ROWS")) {
    const long long n = std::strtoll(v, nullptr, 10);
    if (n >= 0 && n <= 16777216) cfg.cache_rows = uint64_t(n);
  }
  // s0ma change 95: reads in flight (DS41_ENGRAM_QD, 1..1024). 48 kept a fast NVMe
  // under-filled for prefill-sized tickets; what is read, and in what order it lands, is unchanged.
  cfg.queue_depth = 128;
  if (const char *v = std::getenv("DS41_ENGRAM_QD")) {
    const long qd = std::strtol(v, nullptr, 10);
    if (qd >= 1 && qd <= 1024) cfg.queue_depth = uint32_t(qd);
  }
  cfg.max_batch_rows = 4096;
  cfg.pin_memory = 1;
  impl->check(impl->open(&cfg, &impl->store));
  impl->cache_rows = cfg.cache_rows;
}
uint64_t EngramAsync::cache_rows() const { return impl->cache_rows; }
EngramAsync::Ticket::Ticket(std::shared_ptr<Impl> p, void *t)
    : owner(std::move(p)), ticket(t) {}
EngramAsync::Ticket::~Ticket() {
  owner->free(static_cast<ds41_engram_ticket *>(ticket));
}
const void *EngramAsync::Ticket::wait(size_t expected_rows) {
  auto t = static_cast<ds41_engram_ticket *>(ticket);
  owner->check(owner->wait(t));
  const void *data = nullptr;
  size_t count = 0;
  owner->check(owner->data(t, &data, &count));
  if (!data || count != expected_rows)
    throw std::runtime_error("Engram ticket shape mismatch");
  if (overlay.empty())
    return data;
  // the name adapter's overlay: a copy of the ticket's rows with the overlaid ones swapped in (pageable: every
  // consumer copies it outside graph capture, or restages it through pinned memory first)
  const size_t R = DS41_ENGRAM_ROW_BYTES;
  patched.assign(static_cast<const uint8_t *>(data), static_cast<const uint8_t *>(data) + count * R);
  for (const auto &[i, row] : overlay)
    std::memcpy(patched.data() + i * R, row, R);
  owner->overlay_swapped += overlay.size();
  return patched.data();
}
std::unique_ptr<EngramAsync::Ticket>
EngramAsync::submit(int layer, const std::vector<int64_t> &rows) {
  ds41_engram_ticket *ticket = nullptr;
  impl->check(
      impl->submit(impl->store, layer, rows.data(), rows.size(), &ticket));
  std::unique_ptr<Ticket> t(new Ticket(impl, ticket));
  if (layer == 1 || layer == 14) {
    const int k = layer == 1 ? 0 : 1;
    const auto &index = impl->overlay_index[k];
    if (!index.empty())
      for (size_t i = 0; i < rows.size(); ++i) {
        auto it = index.find(rows[i]);
        if (it != index.end())
          t->overlay.push_back({i, impl->overlay_raw[k].data() + it->second * DS41_ENGRAM_ROW_BYTES});
      }
  }
  return t;
}
void EngramAsync::set_overlay(int layer, const std::vector<int64_t> &rows, const std::vector<uint8_t> &raw) {
  if (layer != 1 && layer != 14)
    throw std::runtime_error("Engram overlay: layer " + std::to_string(layer) + " has no Engram");
  if (raw.size() != rows.size() * DS41_ENGRAM_ROW_BYTES)
    throw std::runtime_error("Engram overlay: " + std::to_string(raw.size()) + " bytes for " +
                             std::to_string(rows.size()) + " rows");
  const int k = layer == 1 ? 0 : 1;
  impl->overlay_raw[k] = raw;
  impl->overlay_index[k].clear();
  for (size_t i = 0; i < rows.size(); ++i)
    if (!impl->overlay_index[k].emplace(rows[i], i).second)
      throw std::runtime_error("Engram overlay: row " + std::to_string(rows[i]) + " twice");
}
void EngramAsync::dequant(const void *raw, void *bf16, int rows, void *stream) {
  impl->check(impl->dequant(raw, bf16, rows, stream));
}
Json EngramAsync::stats() const {
  ds41_engram_stats s{};
  impl->check(impl->stats(impl->store, &s));
  return {{"submitted_rows", s.submitted_rows},
          {"cache_hits", s.cache_hits},
          {"unique_misses", s.unique_misses},
          {"disk_pages", s.disk_pages},
          {"disk_bytes", s.disk_bytes},
          {"batches", s.batches},
          {"cache_capacity_rows", s.cache_capacity_rows},
          {"cache_live_rows", s.cache_live_rows},
          {"io_ms", s.io_ms},
          {"total_ms", s.total_ms},
          {"overlay_rows_swapped", impl->overlay_swapped.load()}};
}
} // namespace ds41e
