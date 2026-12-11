// Router decode cost: gemv_bf16 (257 x 2048 BF16) + topk over 40 layers of distinct weights, like one
// token of Qwen4 decode. Compares build/spv/gemv_bf16.spv with a candidate (argv[1]) for speed and output.
//   build/bench_router CANDIDATE_SPV_DIR
#include "../src/vk.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <cstdlib>

#include <cstdlib>
struct Bf16Push { uint64_t w, x, y; uint32_t K, rows; };
struct TopkPush { uint64_t logits, sel, wts; uint32_t E, K; };

int main(int argc, char **argv) {
  std::string cand = argc > 1 ? argv[1] : "build/spv";
  const uint32_t L = 40, R = std::getenv("NR") ? uint32_t(std::atoi(std::getenv("NR"))) : 257u, K = 2048, E = 256, KE = 8;
  vk::Gpu gpu;
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<uint16_t> w(size_t(L) * R * K);
  for (auto &v : w) { float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = uint16_t(u >> 16); }
  std::vector<float> x(K);
  for (auto &v : x) v = nd(rng) * 50.f;
  vk::Buffer W = gpu.alloc(w.size() * 2, "w"), X = gpu.alloc(K * 4, "x");
  vk::Buffer Y = gpu.alloc(size_t(L) * R * 4, "y"), S = gpu.alloc(L * KE * 4, "sel"), T = gpu.alloc(L * (KE + 1) * 4, "wts");
  gpu.upload(W, 0, w.data(), w.size() * 2);
  gpu.upload(X, 0, x.data(), K * 4);
  auto pBase = gpu.pipeline("build/spv/gemv_bf16.spv", sizeof(Bf16Push), {0u});
  const char *re = std::getenv("ROWS");
  const uint32_t rows = re ? uint32_t(std::atoi(re)) : 0u;  // 0: candidate has the original layout
  auto pCand = rows ? gpu.pipeline(cand + "/gemv_bf16.spv", sizeof(Bf16Push), {0u, rows})
                    : gpu.pipeline(cand + "/gemv_bf16.spv", sizeof(Bf16Push), {0u});
  const uint32_t candRows = rows ? 4 * rows : 4;
  auto pTopk = gpu.pipeline("build/spv/topk.spv", sizeof(TopkPush));
  std::vector<float> yb(size_t(L) * R), yc(size_t(L) * R);
  auto run = [&](const vk::Pipeline *g, bool topk, int reps) {
    gpu.begin();
    gpu.write_ts(0);
    for (int r = 0; r < reps; ++r)
      for (uint32_t l = 0; l < L; ++l) {
        if (g) {
          Bf16Push p{W.address + uint64_t(l) * R * K * 2, X.address, Y.address + uint64_t(l) * R * 4, K, R};
          uint32_t per = g == &pCand ? candRows : 4;
          gpu.dispatch(*g, p, (R + per - 1) / per);
          gpu.barrier();
        }
        if (topk) {
          TopkPush t{Y.address + uint64_t(l) * R * 4, S.address + l * KE * 4, T.address + l * (KE + 1) * 4, E, KE};
          gpu.dispatch(pTopk, t, 1);
          gpu.barrier();
        }
      }
    gpu.write_ts(1);
    gpu.submit_wait();
    return gpu.read_ts(2)[1] / 1e3 / reps;  // us per token (40 layers)
  };
  for (int i = 0; i < 3; ++i) run(&pBase, true, 20);
  double base = 1e9, candT = 1e9, gb = 1e9, gc = 1e9, tk = 1e9;
  for (int i = 0; i < 5; ++i) {
    base = std::min(base, run(&pBase, true, 50));
    gpu.download(Y, 0, yb.data(), yb.size() * 4);
    candT = std::min(candT, run(&pCand, true, 50));
    gpu.download(Y, 0, yc.data(), yc.size() * 4);
    gb = std::min(gb, run(&pBase, false, 50));
    gc = std::min(gc, run(&pCand, false, 50));
    tk = std::min(tk, run(nullptr, true, 50));
  }
  double md = 0;
  for (size_t i = 0; i < yb.size(); ++i) md = std::max(md, double(std::fabs(yb[i] - yc[i])));
  double mb = double(w.size()) * 2 / 1e6;
  std::printf("per token (40 layers, %.0f MB of router weights):\n", mb);
  std::printf("  gemv base %7.1f us (%5.1f GB/s)   candidate %7.1f us (%5.1f GB/s)\n", gb, mb / gb * 1e3, gc, mb / gc * 1e3);
  std::printf("  topk only %7.1f us\n", tk);
  std::printf("  gemv+topk base %7.1f us   candidate %7.1f us   max |diff| %.2e\n", base, candT, md);
  return md < 1e-3 ? 0 : 1;
}
