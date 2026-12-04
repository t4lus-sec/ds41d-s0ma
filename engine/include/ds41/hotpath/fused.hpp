#pragma once
#include "ds41/fuse.h"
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
#include <stdexcept>
#include <string>
namespace ds41e::hotpath {
// Optional C ABI module; loaded once before any capture and kept alive until
// every captured consumer has been destroyed. No caller uses a second cuBLAS
// handle or changes the target's M1 numerical profile.
struct FusedOps {
  void *library=nullptr;
  decltype(&ds41_fuse_norm_quant_decode) norm=nullptr;
  decltype(&ds41_fuse_hc_prepare) prepare=nullptr;
  decltype(&ds41_fuse_rms_rope_decode) rms_rope=nullptr;
  template<class T> T symbol(const char *name) {
#ifdef _WIN32
    auto result=reinterpret_cast<T>(GetProcAddress(reinterpret_cast<HMODULE>(library),name));
#else
    auto result=reinterpret_cast<T>(dlsym(library,name));
#endif
    if(!result) throw std::runtime_error(std::string("missing fusion symbol: ")+name);
    return result;
  }
  explicit FusedOps(const std::string &path) {
#ifdef _WIN32
    library=reinterpret_cast<void*>(LoadLibraryA(path.c_str()));
    if(!library) throw std::runtime_error("fusion library LoadLibrary failed ("+std::to_string(GetLastError())+"): "+path);
#else
    library=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
    if(!library) throw std::runtime_error(std::string("fusion library: ")+dlerror());
#endif
    try {
      norm=symbol<decltype(norm)>("ds41_fuse_norm_quant_decode");
      prepare=symbol<decltype(prepare)>("ds41_fuse_hc_prepare");
      rms_rope=symbol<decltype(rms_rope)>("ds41_fuse_rms_rope_decode");
    } catch(...) {
#ifdef _WIN32
      FreeLibrary(reinterpret_cast<HMODULE>(library));
#else
      dlclose(library);
#endif
      library=nullptr;throw;
    }
  }
  ~FusedOps() {
    if(library) {
#ifdef _WIN32
      FreeLibrary(reinterpret_cast<HMODULE>(library));
#else
      dlclose(library);
#endif
    }
  }
  FusedOps(const FusedOps &)=delete;
  FusedOps &operator=(const FusedOps &)=delete;
};
}
