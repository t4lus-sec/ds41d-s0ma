// The name adapter's memory on given FFN inputs (the parity check against name_train.py's MemoryLayer):
//   test_memory_adapter PATH/adapter-NAME x.bf16 m out.f32
// x.bf16: m rows of dim BF16 values; out.f32: memory(x), m rows of dim FP32 values; also y.bf16 beside out:
// BF16(y + memory(x)) for y read from y.bf16 if it exists (the add path)
#include "ds41/memory_adapter.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<char> slurp(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char **argv) try {
  if (argc != 5) { std::cerr << "usage: test_memory_adapter ADAPTER x.bf16 m out.f32\n"; return 2; }
  ds41e::MemoryAdapter mem(argv[1]);
  std::cerr << mem.describe() << "\n";
  const int m = std::stoi(argv[3]);
  auto x = slurp(argv[2]);
  const size_t dim = x.size() / 2 / m;
  void *dx = nullptr, *dy = nullptr; float *dout = nullptr;
  cudaMalloc(&dx, x.size()); cudaMalloc(&dout, size_t(m) * dim * 4); cudaMalloc(&dy, x.size());
  cudaMemcpy(dx, x.data(), x.size(), cudaMemcpyHostToDevice);
  mem.output(dx, dout, m, nullptr);
  std::vector<float> out(size_t(m) * dim);
  if (cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
    throw std::runtime_error("CUDA error");
  std::ofstream(argv[4], std::ios::binary).write(reinterpret_cast<char *>(out.data()), out.size() * 4);
  const std::string yp = std::string(argv[2]).substr(0, std::string(argv[2]).rfind('/') + 1) + "y.bf16";
  std::ifstream yf(yp, std::ios::binary);
  if (yf) {
    auto y = slurp(yp);
    cudaMemcpy(dy, y.data(), y.size(), cudaMemcpyHostToDevice);
    mem.add(dx, dy, m, nullptr);
    cudaMemcpy(y.data(), dy, y.size(), cudaMemcpyDeviceToHost);
    std::ofstream(std::string(argv[4]) + ".y.bf16", std::ios::binary).write(y.data(), y.size());
  }
  std::cerr << "wrote " << argv[4] << "\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "test_memory_adapter: " << e.what() << "\n";
  return 1;
}
