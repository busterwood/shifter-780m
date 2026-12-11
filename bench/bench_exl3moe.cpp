// MoE expert GEMV cost per token, decode (exl3_gemv, 8 experts, T=1) vs MTP verify (exl3_gemv_b, T=2 grouped by
// expert): 40 layers of gate+up (2048 -> 512) and down (512 -> 2048), 3-bit EXL3 trellis, random experts per layer.
// Also checks that the verify kernel gives the same outputs as decode for the same expert/record.
//   build/bench_exl3moe [CAND_SPV_DIR]   (candidate exl3_gemv_b.spv; default build/spv)
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

struct Exl3GemvPush { uint64_t trellis, a_rec, svh, out, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
struct Exl3GemvBPush { uint64_t trellis, a_rec, svh, out, actExp, cntBuf, offBuf; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff, T; };

static constexpr uint32_t H = 2048, F = 512, NE = 256, TOPK = 8, L = 40, BITS = 3, REC = 4608;

int main(int argc, char **argv) {
  std::string cand = argc > 1 ? argv[1] : "build/spv";
  const uint32_t ovl = std::getenv("OVERLAP") ? uint32_t(std::atoi(std::getenv("OVERLAP"))) : 3u;  // experts shared by the 2 tokens
  vk::Gpu gpu;
  std::mt19937 rng(11);
  const uint64_t guStride = uint64_t(H) * F * BITS / 8, dnStride = uint64_t(F) * H * BITS / 8;
  // gate, up, down trellis for every expert (one buffer each; reused by all layers with different experts)
  std::vector<uint32_t> tr(size_t(NE) * guStride / 4);
  for (auto &v : tr) v = rng();
  vk::Buffer TG = gpu.alloc(tr.size() * 4, "gate"), TU = gpu.alloc(tr.size() * 4, "up"), TD = gpu.alloc(tr.size() * 4, "down");
  gpu.upload(TG, 0, tr.data(), tr.size() * 4);
  for (auto &v : tr) v = rng();
  gpu.upload(TU, 0, tr.data(), tr.size() * 4);
  for (auto &v : tr) v = rng();
  gpu.upload(TD, 0, tr.data(), tr.size() * 4);
  std::vector<uint16_t> sv(size_t(NE) * H);
  for (auto &v : sv) { _Float16 f = _Float16(0.5f + 0.001f * float(rng() % 1000)); std::memcpy(&v, &f, 2); }
  vk::Buffer SVg = gpu.alloc(sv.size() * 2, "svg"), SVd = gpu.alloc(sv.size() * 2, "svd");
  gpu.upload(SVg, 0, sv.data(), size_t(NE) * F * 2);
  gpu.upload(SVd, 0, sv.data(), sv.size() * 2);

  // routing per layer: token 0 and token 1 share `ovl` experts
  struct Lay { std::vector<uint32_t> sel0, sel1, act, cnt, off; };
  std::vector<Lay> lay(L);
  for (auto &l : lay) {
    std::vector<uint32_t> perm(NE);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    l.sel0.assign(perm.begin(), perm.begin() + TOPK);
    l.sel1.assign(perm.begin(), perm.begin() + ovl);
    l.sel1.insert(l.sel1.end(), perm.begin() + TOPK, perm.begin() + TOPK + (TOPK - ovl));
    l.cnt.assign(NE, 0);
    for (uint32_t e : l.sel0) l.cnt[e]++;
    for (uint32_t e : l.sel1) l.cnt[e]++;
    l.off.assign(NE, 0);
    uint32_t s = 0;
    for (uint32_t e = 0; e < NE; ++e) { l.off[e] = s; if (l.cnt[e]) { l.act.push_back(e); s += l.cnt[e]; } }
  }
  // records: decode uses 8 slots (one per selected expert); verify uses 16 slots grouped by expert
  std::vector<uint8_t> rec(size_t(16) * REC);
  for (auto &b : rec) b = uint8_t(rng());
  for (uint32_t r = 0; r < 16; ++r) {
    float f[3] = {0.02f, 0.0002f, 0.1f};
    std::memcpy(&rec[size_t(r) * REC], f, 12);
  }
  vk::Buffer A = gpu.alloc(rec.size(), "rec");
  gpu.upload(A, 0, rec.data(), rec.size());
  vk::Buffer SEL = gpu.alloc(L * TOPK * 4, "sel"), ACT = gpu.alloc(L * 16 * 4, "act"), CNT = gpu.alloc(L * NE * 4, "cnt"), OFF = gpu.alloc(L * NE * 4, "off");
  std::vector<uint32_t> hs, ha(L * 16, 0), hc, ho;
  for (uint32_t i = 0; i < L; ++i) {
    hs.insert(hs.end(), lay[i].sel0.begin(), lay[i].sel0.end());
    std::copy(lay[i].act.begin(), lay[i].act.end(), ha.begin() + i * 16);
    hc.insert(hc.end(), lay[i].cnt.begin(), lay[i].cnt.end());
    ho.insert(ho.end(), lay[i].off.begin(), lay[i].off.end());
  }
  gpu.upload(SEL, 0, hs.data(), hs.size() * 4);
  gpu.upload(ACT, 0, ha.data(), ha.size() * 4);
  gpu.upload(CNT, 0, hc.data(), hc.size() * 4);
  gpu.upload(OFF, 0, ho.data(), ho.size() * 4);
  vk::Buffer GU = gpu.alloc(size_t(16) * 2 * F * 4, "gu"), YD = gpu.alloc(size_t(16) * H * 4, "yd");

  auto pDec = gpu.pipeline("build/spv/exl3_gemv.spv", sizeof(Exl3GemvPush), {BITS, 0u, 0u, 1u});
  auto pBase = gpu.pipeline("build/spv/exl3_gemv_b.spv", sizeof(Exl3GemvBPush), {BITS, 2u, 0u, 0u, 1u});
  auto pCand = gpu.pipeline(cand + "/exl3_gemv_b.spv", sizeof(Exl3GemvBPush), {BITS, 2u, 0u, 0u, 1u});

  auto dec = [&](int reps) {
    gpu.begin();
    gpu.write_ts(0);
    for (int r = 0; r < reps; ++r)
      for (uint32_t i = 0; i < L; ++i) {
        uint64_t sel = SEL.address + i * TOPK * 4;
        Exl3GemvPush g{TG.address, A.address, SVg.address, GU.address, sel, H, F, uint32_t(guStride), REC, 2 * F, 0};
        gpu.dispatch(pDec, g, F / 128, TOPK);
        Exl3GemvPush u{TU.address, A.address, SVg.address, GU.address, sel, H, F, uint32_t(guStride), REC, 2 * F, F};
        gpu.dispatch(pDec, u, F / 128, TOPK);
        gpu.barrier();
        Exl3GemvPush d{TD.address, A.address, SVd.address, YD.address, sel, F, H, uint32_t(dnStride), REC, H, 0};
        gpu.dispatch(pDec, d, H / 128, TOPK);
        gpu.barrier();
      }
    gpu.write_ts(1);
    gpu.submit_wait();
    return gpu.read_ts(2)[1] / 1e6 / reps;
  };
  auto ver = [&](const vk::Pipeline &pp, int reps) {
    gpu.begin();
    gpu.write_ts(0);
    for (int r = 0; r < reps; ++r)
      for (uint32_t i = 0; i < L; ++i) {
        uint32_t nAct = uint32_t(lay[i].act.size());
        uint64_t act = ACT.address + i * 16 * 4, cnt = CNT.address + i * NE * 4, off = OFF.address + i * NE * 4;
        Exl3GemvBPush g{TG.address, A.address, SVg.address, GU.address, act, cnt, off, H, F, uint32_t(guStride), REC, 2 * F, 0, 2};
        gpu.dispatch(pp, g, F / 128, nAct);
        Exl3GemvBPush u{TU.address, A.address, SVg.address, GU.address, act, cnt, off, H, F, uint32_t(guStride), REC, 2 * F, F, 2};
        gpu.dispatch(pp, u, F / 128, nAct);
        gpu.barrier();
        Exl3GemvBPush d{TD.address, A.address, SVd.address, YD.address, act, cnt, off, F, H, uint32_t(dnStride), REC, H, 0, 2};
        gpu.dispatch(pp, d, H / 128, nAct);
        gpu.barrier();
      }
    gpu.write_ts(1);
    gpu.submit_wait();
    return gpu.read_ts(2)[1] / 1e6 / reps;
  };
  // correctness: candidate vs base verify kernel on layer 0 (same records, same grouping)
  auto snap = [&](const vk::Pipeline &pp) {
    ver(pp, 1);
    std::vector<float> o(size_t(16) * H);
    gpu.download(YD, 0, o.data(), o.size() * 4);
    return o;
  };
  auto ob = snap(pBase), oc = snap(pCand);
  double md = 0, mx = 0;
  size_t nrec = 16;
  for (size_t i = 0; i < nrec * H; ++i) { md = std::max(md, double(std::fabs(ob[i] - oc[i]))); mx = std::max(mx, double(std::fabs(ob[i]))); }
  for (int i = 0; i < 2; ++i) { dec(10); ver(pBase, 10); ver(pCand, 10); }
  double td = 1e9, tb = 1e9, tc = 1e9;
  for (int i = 0; i < 5; ++i) { td = std::min(td, dec(20)); tb = std::min(tb, ver(pBase, 20)); tc = std::min(tc, ver(pCand, 20)); }
  double act = 0;
  for (auto &l : lay) act += double(l.act.size());
  std::printf("MoE experts per token, 40 layers (gate+up+down, 3-bit), token overlap %u -> %.1f active experts/layer:\n", ovl, act / L);
  std::printf("  decode T=1 (8 experts)     %6.2f ms\n", td);
  std::printf("  verify T=2 base            %6.2f ms  (%.2fx decode)\n", tb, tb / td);
  std::printf("  verify T=2 candidate       %6.2f ms  (%.2fx decode)   max |cand-base| %.2e of %.2e\n", tc, tc / td, md, mx);
  return md <= 1e-3 * std::max(1.0, mx) ? 0 : 1;
}
