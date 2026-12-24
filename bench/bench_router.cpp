// Router decode cost: gemv_bf16 (257 x 2048 BF16) + topk over 40 layers of distinct weights, like one
// token of Qwen4 decode. Compares build/spv/gemv_bf16.spv with a candidate (argv[1]) for speed and output.
//   build/bench_router CANDIDATE_SPV_DIR
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <cstdlib>

#include <cstdlib>
struct Bf16Push { uint64_t w, x, y; uint32_t K, rows; };
struct TopkPush { uint64_t logits, sel, wts; uint32_t E, K, KTrain, pad; uint64_t stats; };

int main(int argc, char **argv) {
  std::string cand = argc > 1 ? argv[1] : "build/spv";
  const uint32_t L = 40, R = std::getenv("NR") ? uint32_t(std::atoi(std::getenv("NR"))) : 257u, K = 2048, E = 256, KE = 8, MaxK = 16;
  vk::Gpu gpu;
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<uint16_t> w(size_t(L) * R * K);
  for (auto &v : w) { float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = uint16_t(u >> 16); }
  std::vector<float> x(K);
  for (auto &v : x) v = nd(rng) * 50.f;
  vk::Buffer W = gpu.alloc(w.size() * 2, "w"), X = gpu.alloc(K * 4, "x");
  vk::Buffer Y = gpu.alloc(size_t(L) * R * 4, "y"), S = gpu.alloc(L * MaxK * 4, "sel"), T = gpu.alloc(L * (MaxK + 1) * 4, "wts");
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
          TopkPush t{Y.address + uint64_t(l) * R * 4, S.address + l * MaxK * 4, T.address + l * (MaxK + 1) * 4, E, KE, KE};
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
  // Validate reduced routing with token_alpha: top-4 weights must be divided
  // by the top-8 probability mass, while selecting the same first four experts.
  TopkPush calibrated{Y.address, S.address, T.address, E, 4, KE};
  gpu.begin();
  gpu.dispatch(pTopk, calibrated, 1);
  gpu.submit_wait();
  uint32_t selected[4]{};
  float weights[5]{};
  gpu.download(S, 0, selected, sizeof(selected));
  gpu.download(T, 0, weights, sizeof(weights));
  std::vector<uint32_t> order(E);
  for (uint32_t i = 0; i < E; ++i) order[i] = i;
  const float mx = *std::max_element(yb.begin(), yb.begin() + E);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return yb[a] == yb[b] ? a < b : yb[a] > yb[b];
  });
  float mass8 = 0;
  for (uint32_t i = 0; i < KE; ++i) mass8 += std::exp(yb[order[i]] - mx);
  double calibrationErr = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    calibrationErr = std::max(calibrationErr, double(selected[i] != order[i]));
    calibrationErr = std::max(calibrationErr, double(std::fabs(weights[i] - std::exp(yb[order[i]] - mx) / mass8)));
  }
  TopkPush expanded{Y.address, S.address, T.address, E, MaxK, MaxK};
  gpu.begin();
  gpu.dispatch(pTopk, expanded, 1);
  gpu.submit_wait();
  uint32_t selected16[MaxK]{};
  float weights16[MaxK + 1]{};
  gpu.download(S, 0, selected16, sizeof(selected16));
  gpu.download(T, 0, weights16, sizeof(weights16));
  float mass16 = 0;
  for (uint32_t i = 0; i < MaxK; ++i) mass16 += std::exp(yb[order[i]] - mx);
  double expandedErr = 0;
  for (uint32_t i = 0; i < MaxK; ++i) {
    expandedErr = std::max(expandedErr, double(selected16[i] != order[i]));
    expandedErr = std::max(expandedErr, double(std::fabs(weights16[i] - std::exp(yb[order[i]] - mx) / mass16)));
  }
  TopkPush expandedCal{Y.address, S.address, T.address, E, MaxK, KE};
  gpu.begin();
  gpu.dispatch(pTopk, expandedCal, 1);
  gpu.submit_wait();
  gpu.download(T, 0, weights16, sizeof(weights16));
  double expandedCalErr = 0;
  for (uint32_t i = 0; i < MaxK; ++i)
    expandedCalErr = std::max(expandedCalErr,
                              double(std::fabs(weights16[i] - std::exp(yb[order[i]] - mx) / mass8)));
  // Three tokens, tied logits inside each rank band. Check the physical
  // stride, calibrated tail, shared slot and both grouped dispatch layouts.
  auto dyn = gpu.pipeline("build/spv/topk.spv", sizeof(TopkPush), {1u});
  constexpr uint32_t N = 3, slots = N * MaxK;
  const float ratios[N] = {0.25f, 0.60f, 0.85f};
  std::vector<float> logits(N * (E + 1), -40.f);
  for (uint32_t t = 0; t < N; ++t) {
    for (uint32_t j = 0; j < MaxK; ++j)
      logits[t * (E + 1) + j] = j < KE ? 0.f : std::log(ratios[t]);
    logits[t * (E + 1) + E] = 0.f;
  }
  gpu.upload(Y, 0, logits.data(), logits.size() * 4);
  gpu.begin();
  gpu.dispatch(dyn, expandedCal, N);
  gpu.submit_wait();
  uint32_t ids[slots];
  float ws[N * (MaxK + 1)];
  gpu.download(S, 0, ids, sizeof(ids));
  gpu.download(T, 0, ws, sizeof(ws));
  for (uint32_t t = 0; t < N; ++t) {
    for (uint32_t j = 0; j <= MaxK; ++j) {
      bool live = j < 8 + 4 * t;
      if (j < MaxK && ids[t * MaxK + j] != (live ? j : UINT32_MAX)) return 1;
      float ref = j == MaxK ? 0.5f : !live ? 0.f : (j < KE ? 1.f : ratios[t]) / KE;
      if (!(std::fabs(ws[t * (MaxK + 1) + j] - ref) < 1e-5f)) return 1;
    }
  }
  auto buf = gpu.alloc(7 * E * 4, "groups");
  auto ptr = [&](uint32_t i) { return buf.address + i * E * 4; };
  for (bool small : {false, true}) {
    struct Group {
      uint64_t sel, cnt, off, tok, exp, pos, a, b;
      uint32_t n, k, e, gx, gy, tm;
    } g{S.address, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), small ? ptr(5) : ptr(6),
        small ? ptr(6) : ptr(5), N, MaxK, E, 4, 16, 64};
    auto group = gpu.pipeline(small ? "build/spv/group_small.spv" : "build/spv/group.spv", sizeof(g));
    gpu.begin();
    gpu.dispatch(group, g, 1);
    gpu.submit_wait();
    uint32_t out[7][E];
    gpu.download(buf, 0, out, sizeof(out));
    if (out[6][1] != 16 || out[6][4] != 16) return 1;
    for (uint32_t i = 0; i < slots; ++i) {
      if (i >= 36 && out[3][i] != UINT32_MAX) return 1;
      if (ids[i] == UINT32_MAX) continue;
      uint32_t r = out[4][i];
      if (r >= 36 || out[3][r] != ids[i] || out[2][r] != i / MaxK) return 1;
    }
  }
  std::puts("  dynamic 8/12/16 routing + group/group_small OK");
  double md = 0;
  for (size_t i = 0; i < yb.size(); ++i) md = std::max(md, double(std::fabs(yb[i] - yc[i])));
  double mb = double(w.size()) * 2 / 1e6;
  std::printf("per token (40 layers, %.0f MB of router weights):\n", mb);
  std::printf("  gemv base %7.1f us (%5.1f GB/s)   candidate %7.1f us (%5.1f GB/s)\n", gb, mb / gb * 1e3, gc, mb / gc * 1e3);
  std::printf("  topk only %7.1f us\n", tk);
  std::printf("  gemv+topk base %7.1f us   candidate %7.1f us   max |diff| %.2e\n", base, candT, md);
  std::printf("  top-4 / trained top-8 mass max error %.2e\n", calibrationErr);
  std::printf("  expanded top-16 routing max error %.2e\n", expandedErr);
  std::printf("  top-16 / trained top-8 token_alpha max error %.2e\n", expandedCalErr);
  return md < 1e-3 && calibrationErr < 1e-5 && expandedErr < 1e-5 && expandedCalErr < 1e-5 ? 0 : 1;
}
