// Verify router: gemv_bf16_b (BT=2) over 40 layers of 257 x 2048 BF16, base (build/spv) vs candidate dir.
#include "../src/vk.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
struct Bf16BatchedPush { uint64_t w, x, y, yBias; uint32_t K, wStride, xStride, rows, yStride; };
int main(int argc, char **argv) {
  std::string cand = argc > 1 ? argv[1] : "build/spv";
  const uint32_t L = 40, R = 257, K = 2048, BT = 2;
  vk::Gpu gpu;
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<uint16_t> w(size_t(L) * R * K);
  for (auto &v : w) { float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = uint16_t(u >> 16); }
  std::vector<float> x(BT * K);
  for (auto &v : x) v = nd(rng) * 50.f;
  vk::Buffer W = gpu.alloc(w.size() * 2, "w"), X = gpu.alloc(x.size() * 4, "x"), Y = gpu.alloc(size_t(L) * BT * R * 4, "y");
  gpu.upload(W, 0, w.data(), w.size() * 2);
  gpu.upload(X, 0, x.data(), x.size() * 4);
  auto pb = gpu.pipeline("build/spv/gemv_bf16_b.spv", sizeof(Bf16BatchedPush), {BT, 0u});
  auto pc = gpu.pipeline(cand + "/gemv_bf16_b.spv", sizeof(Bf16BatchedPush), {BT, 0u});
  auto run = [&](const vk::Pipeline &pp, int reps) {
    gpu.begin(); gpu.write_ts(0);
    for (int r = 0; r < reps; ++r)
      for (uint32_t l = 0; l < L; ++l) {
        Bf16BatchedPush q{W.address + uint64_t(l) * R * K * 2, X.address, Y.address + uint64_t(l) * BT * R * 4, 0, K, K, K, R, R};
        gpu.dispatch(pp, q, (R + 3) / 4); gpu.barrier();
      }
    gpu.write_ts(1); gpu.submit_wait();
    return gpu.read_ts(2)[1] / 1e3 / reps;
  };
  std::vector<float> yb(size_t(L) * BT * R), yc(yb.size());
  run(pb, 1); gpu.download(Y, 0, yb.data(), yb.size() * 4);
  run(pc, 1); gpu.download(Y, 0, yc.data(), yc.size() * 4);
  double md = 0;
  for (size_t i = 0; i < yb.size(); ++i) md = std::max(md, double(std::fabs(yb[i] - yc[i])));
  double tb = 1e9, tc = 1e9;
  for (int i = 0; i < 5; ++i) { tb = std::min(tb, run(pb, 30)); tc = std::min(tc, run(pc, 30)); }
  std::printf("verify router BT=2, 40 layers: base %.0f us, candidate %.0f us, max |diff| %.2e\n", tb, tc, md);
  return md < 1e-3 ? 0 : 1;
}
