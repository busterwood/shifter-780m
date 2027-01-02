// Shared RDNA2 prefill KV reader checks for bench_kvq8 / bench_kvq4.
//   - dense attn_fa_rdna2: unsplit FP16/target vs CPU reference, and split-K +
//     attn_fa_merge vs unsplit (two pos0/kbPer configs);
//   - QSA qwen4_qsa_fa_rdna2: synthetic union table/masks (2 blocks/tile) plus
//     incomplete tail cells vs CPU reference.
// Each bench supplies its CPU quant_row/deq functions and row layout.
#pragma once
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace kv_rdna2_test {

struct Format {
  uint32_t rowBytes;
  uint32_t kq;
  const char *name;
  double fp16RelRms; // target-vs-FP16 relative RMS limit
  void (*quant)(const double *, uint8_t *);
  double (*deq)(const uint8_t *, int);
};

inline double h2d(uint16_t x) { _Float16 f; std::memcpy(&f, &x, 2); return double(f); }
inline uint16_t d2h(double v) { _Float16 f = _Float16(float(v)); uint16_t x; std::memcpy(&x, &f, 2); return x; }
// Match kv_ld8: dequantized values are packed to FP16 in the shader.
inline double deq_h8(const Format &fmt, const uint8_t *row, int d) {
  _Float16 f = _Float16(float(fmt.deq(row, d)));
  return double(f);
}

struct FaPush {
  uint64_t qh, kcache, vcache, gate, out;
  uint32_t nh, nkv, pos0, capacity, T, gateStride;
  uint64_t part = 0;
  uint32_t kbPer = 0, pad = 0;
};
struct FaMergePush {
  uint64_t part, gate, out;
  uint32_t splits, T, nh, gateStride;
};
struct QsaFaPush {
  uint64_t qh, kcache, vcache, unionBuf, unionCnt, gate, out;
  uint32_t nh, nkv, pos0, capacity, bt, gateStride, maxUnion;
};

struct ErrStats { double maxAbs = 0, maxRef = 0, maxRel = 0, relRms = 0; size_t nonFinite = 0; };
inline ErrStats estats(const std::vector<double> &ref, const std::vector<double> &got) {
  ErrStats s;
  double num = 0, den = 0;
  for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
    if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
      ++s.nonFinite;
      continue;
    }
    s.maxAbs = std::max(s.maxAbs, std::fabs(ref[i] - got[i]));
    s.maxRef = std::max(s.maxRef, std::fabs(ref[i]));
    num += (ref[i] - got[i]) * (ref[i] - got[i]);
    den += ref[i] * ref[i];
  }
  s.maxRel = s.maxAbs / std::max(s.maxRef, 1e-30);
  s.relRms = std::sqrt(num / std::max(den, 1e-300));
  return s;
}
inline void print_estats(const char *tag, const ErrStats &s) {
  std::printf("%s max_abs %.3e max_ref %.3e max_rel %.2e rel_rms %.2e nonfinite %zu\n", tag, s.maxAbs,
              s.maxRef, s.maxRel, s.relRms, s.nonFinite);
}

template <typename KFn, typename VFn>
inline void attn_cpu(uint32_t t, uint32_t h, uint32_t nh, uint32_t kvh,
                     const std::vector<uint32_t> &keys, const std::vector<uint16_t> &qh,
                     const std::vector<float> &gate, KFn kval, VFn vval,
                     std::vector<double> &out) {
  std::vector<double> sc(keys.size());
  double mx = -1e300;
  for (size_t i = 0; i < keys.size(); ++i) {
    double s = 0;
    for (uint32_t e = 0; e < 256; ++e)
      s += h2d(qh[(size_t(t) * nh + h) * 256 + e]) * kval(kvh, keys[i], e);
    sc[i] = s / 16.0;
    mx = std::max(mx, sc[i]);
  }
  double l = 0;
  std::vector<double> w(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) { w[i] = std::exp(sc[i] - mx); l += w[i]; }
  std::vector<double> acc(256, 0.0);
  for (size_t i = 0; i < keys.size(); ++i)
    for (uint32_t d = 0; d < 256; ++d) acc[d] += (w[i] / l) * vval(kvh, keys[i], d);
  for (uint32_t d = 0; d < 256; ++d) {
    double g = 1.0 / (1.0 + std::exp(-double(gate[(size_t(t) * nh + h) * 256 + d])));
    out[(size_t(t) * nh + h) * 256 + d] = acc[d] * g;
  }
}

inline int run_dense(vk::Gpu &gpu, const std::string &dir, std::mt19937 &rng,
                     const Format &fmt) {
  int fails = 0;
  std::normal_distribution<float> nd(0.f, 1.f);
  const uint32_t nh = 16, nkv = 2, cap = 256, GS = nh * 256;
  struct Case { const char *tag; uint32_t T, pos0, kbPer; };
  for (const Case &cs : {Case{"pos77_kb1", 13, 77, 1}, Case{"pos128_kb2", 16, 128, 2}}) {
    const uint32_t T = cs.T, pos0 = cs.pos0, kbPer = cs.kbPer;
    const size_t kvElems = size_t(nkv) * cap * 256;
    std::vector<uint16_t> kv16(size_t(2) * kvElems);
    for (auto &x : kv16) x = d2h(nd(rng) * (rng() % 31 == 0 ? 4.f : 1.f));
    std::vector<uint8_t> kvt(size_t(2) * nkv * cap * fmt.rowBytes);
    std::vector<double> rowv(256);
    for (uint32_t side = 0; side < 2; ++side)
      for (uint32_t kvh = 0; kvh < nkv; ++kvh)
        for (uint32_t t = 0; t < cap; ++t) {
          size_t r = (size_t(side) * nkv + kvh) * cap + t;
          for (int d = 0; d < 256; ++d) rowv[d] = h2d(kv16[r * 256 + d]);
          fmt.quant(rowv.data(), &kvt[r * fmt.rowBytes]);
        }
    std::vector<uint16_t> qh(size_t(T) * GS);
    for (auto &x : qh) x = d2h(nd(rng) * 1.5f);
    std::vector<float> gate(size_t(T) * GS);
    for (auto &x : gate) x = nd(rng);

    vk::Buffer kv16b = gpu.alloc(kv16.size() * 2, "kv16d");
    vk::Buffer kvtb = gpu.alloc(kvt.size(), "kvtd");
    vk::Buffer qhb = gpu.alloc(qh.size() * 2, "qhd");
    vk::Buffer gb = gpu.alloc(gate.size() * 4, "gated");
    vk::Buffer o16b = gpu.alloc(size_t(T) * GS * 2, "o16d");
    vk::Buffer otb = gpu.alloc(size_t(T) * GS * 2, "otd");
    vk::Buffer osb = gpu.alloc(size_t(T) * GS * 2, "osd");
    const uint32_t nkb = ((pos0 + T - 1u) >> 6) + 1u;
    const uint32_t splits = (nkb + kbPer - 1u) / kbPer;
    vk::Buffer pb = gpu.alloc(size_t(splits) * T * nh * 258 * 4, "partd");
    gpu.upload(kv16b, 0, kv16.data(), kv16.size() * 2);
    gpu.upload(kvtb, 0, kvt.data(), kvt.size());
    gpu.upload(qhb, 0, qh.data(), qh.size() * 2);
    gpu.upload(gb, 0, gate.data(), gate.size() * 4);
    auto p16 = gpu.pipeline(dir + "/attn_fa_rdna2.spv", sizeof(FaPush), {1u, 0u, 0u});
    auto pt = gpu.pipeline(dir + "/attn_fa_rdna2.spv", sizeof(FaPush), {1u, 0u, fmt.kq});
    auto pts = gpu.pipeline(dir + "/attn_fa_rdna2.spv", sizeof(FaPush), {1u, 1u, fmt.kq});
    auto pm = gpu.pipeline(dir + "/attn_fa_merge.spv", sizeof(FaMergePush), {1u});
    const uint64_t kvBytes16 = size_t(nkv) * cap * 512;
    const uint64_t kvBytesT = size_t(nkv) * cap * fmt.rowBytes;
    FaPush f16{qhb.address, kv16b.address, kv16b.address + kvBytes16, gb.address, o16b.address,
               nh, nkv, pos0, cap, T, GS};
    FaPush ft = f16;
    ft.kcache = kvtb.address;
    ft.vcache = kvtb.address + kvBytesT;
    ft.out = otb.address;
    gpu.begin();
    gpu.dispatch(p16, f16, (T + 15u) / 16u, nkv);
    gpu.barrier();
    gpu.dispatch(pt, ft, (T + 15u) / 16u, nkv);
    gpu.submit_wait();
    FaPush fs = ft;
    fs.out = osb.address;
    fs.part = pb.address;
    fs.kbPer = kbPer;
    gpu.begin();
    gpu.dispatch(pts, fs, (T + 15u) / 16u, nkv, splits);
    gpu.barrier();
    gpu.dispatch(pm, FaMergePush{pb.address, gb.address, osb.address, splits, T, nh, GS}, T, nh);
    gpu.submit_wait();
    std::vector<uint16_t> h16(size_t(T) * GS), ht(size_t(T) * GS), hs(size_t(T) * GS);
    gpu.download(o16b, 0, h16.data(), h16.size() * 2);
    gpu.download(otb, 0, ht.data(), ht.size() * 2);
    gpu.download(osb, 0, hs.data(), hs.size() * 2);

    auto kval = [&](uint32_t kvh, uint32_t pos, uint32_t d, bool q) -> double {
      if (q) return deq_h8(fmt, &kvt[((size_t(kvh) * cap + pos) * fmt.rowBytes)], int(d));
      return h2d(kv16[(size_t(kvh) * cap + pos) * 256 + d]);
    };
    auto vval = [&](uint32_t kvh, uint32_t pos, uint32_t d, bool q) -> double {
      if (q) return deq_h8(fmt, &kvt[((size_t(nkv) + kvh) * cap + pos) * fmt.rowBytes], int(d));
      return h2d(kv16[kvElems + (size_t(kvh) * cap + pos) * 256 + d]);
    };
    auto attn_row = [&](uint32_t t, uint32_t h, bool q, std::vector<double> &out) {
      std::vector<uint32_t> keys(pos0 + t + 1u);
      for (uint32_t k = 0; k <= pos0 + t; ++k) keys[k] = k;
      attn_cpu(t, h, nh, h / (nh / nkv), keys, qh, gate,
               [&](uint32_t kvh, uint32_t pos, uint32_t d) { return kval(kvh, pos, d, q); },
               [&](uint32_t kvh, uint32_t pos, uint32_t d) { return vval(kvh, pos, d, q); }, out);
    };
    std::vector<double> ref16(size_t(T) * GS), reft(size_t(T) * GS);
    std::vector<double> out16(h16.size()), outt(ht.size()), outs(hs.size());
    for (size_t i = 0; i < h16.size(); ++i) {
      out16[i] = h2d(h16[i]);
      outt[i] = h2d(ht[i]);
      outs[i] = h2d(hs[i]);
    }
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t h = 0; h < nh; ++h) {
        attn_row(t, h, false, ref16);
        attn_row(t, h, true, reft);
      }
    ErrStats s16 = estats(ref16, out16), st = estats(reft, outt);
    ErrStats sq = estats(out16, outt), ssplit = estats(outt, outs);
    bool ok16 = s16.nonFinite == 0 && s16.maxRel <= 5e-3;
    bool okt = st.nonFinite == 0 && st.maxRel <= 5e-3;
    bool okq = sq.nonFinite == 0 && sq.relRms <= fmt.fp16RelRms;
    bool oks = ssplit.nonFinite == 0 && ssplit.maxRel <= 2e-2;
    char buf[128];
    std::snprintf(buf, sizeof buf, "dense_fa[%s] fp16 vs cpu", cs.tag);
    print_estats(buf, s16);
    std::snprintf(buf, sizeof buf, "dense_fa[%s] %s vs cpu_%s", cs.tag, fmt.name, fmt.name);
    print_estats(buf, st);
    std::snprintf(buf, sizeof buf, "dense_fa[%s] %s vs fp16", cs.tag, fmt.name);
    print_estats(buf, sq);
    std::snprintf(buf, sizeof buf, "dense_fa[%s] split_%s vs unsplit_%s", cs.tag, fmt.name, fmt.name);
    print_estats(buf, ssplit);
    bool ok = ok16 && okt && okq && oks;
    std::printf("dense_fa[%s] %s T=%u pos0=%u kbPer=%u splits=%u  %s\n", cs.tag, fmt.name, T,
                pos0, kbPer, splits, ok ? "OK" : "FAIL");
    fails += !ok;
  }
  return fails;
}

inline int run_qsa(vk::Gpu &gpu, const std::string &dir, std::mt19937 &rng,
                   const Format &fmt) {
  std::normal_distribution<float> nd(0.f, 1.f);
  const uint32_t nh = 16, nkv = 2, cap = 512, bt = 21, pos0 = 205, maxUnion = 32, GS = nh * 256;
  const uint32_t tiles = (bt + 15u) / 16u;
  const size_t kvElems = size_t(nkv) * cap * 256;
  std::vector<uint16_t> kv16(size_t(2) * kvElems);
  for (auto &x : kv16) x = d2h(nd(rng) * (rng() % 31 == 0 ? 4.f : 1.f));
  std::vector<uint8_t> kvt(size_t(2) * nkv * cap * fmt.rowBytes);
  std::vector<double> rowv(256);
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t kvh = 0; kvh < nkv; ++kvh)
      for (uint32_t t = 0; t < cap; ++t) {
        size_t r = (size_t(side) * nkv + kvh) * cap + t;
        for (int d = 0; d < 256; ++d) rowv[d] = h2d(kv16[r * 256 + d]);
        fmt.quant(rowv.data(), &kvt[r * fmt.rowBytes]);
      }
  std::vector<uint16_t> qh(size_t(bt) * GS);
  for (auto &x : qh) x = d2h(nd(rng) * 1.5f);
  std::vector<float> gate(size_t(bt) * GS);
  for (auto &x : gate) x = nd(rng);
  std::vector<uint32_t> ub(size_t(tiles) * maxUnion * 2, 0u), ucnt(tiles, 0u);
  for (uint32_t tile = 0; tile < tiles; ++tile) {
    const uint32_t rows = std::min(16u, bt - tile * 16u);
    const uint32_t nUnion = tile == 0 ? 21u : 17u;
    ucnt[tile] = nUnion;
    for (uint32_t idx = 0; idx < nUnion; ++idx) {
      uint32_t mask = 0;
      for (uint32_t q = 0; q < rows; ++q)
        if (((q * 13u + idx * 7u + tile * 5u) % 4u) != 0u) mask |= 1u << q;
      ub[(size_t(tile) * maxUnion + idx) * 2] = idx;
      ub[(size_t(tile) * maxUnion + idx) * 2 + 1] = mask;
    }
  }
  vk::Buffer kv16b = gpu.alloc(kv16.size() * 2, "kv16q");
  vk::Buffer kvtb = gpu.alloc(kvt.size(), "kvtq");
  vk::Buffer qhb = gpu.alloc(qh.size() * 2, "qhq");
  vk::Buffer gb = gpu.alloc(gate.size() * 4, "gateq");
  vk::Buffer ubb = gpu.alloc(ub.size() * 4, "ubq");
  vk::Buffer ucb = gpu.alloc(ucnt.size() * 4, "ucq");
  vk::Buffer o16b = gpu.alloc(size_t(bt) * GS * 2, "o16q");
  vk::Buffer otb = gpu.alloc(size_t(bt) * GS * 2, "otq");
  gpu.upload(kv16b, 0, kv16.data(), kv16.size() * 2);
  gpu.upload(kvtb, 0, kvt.data(), kvt.size());
  gpu.upload(qhb, 0, qh.data(), qh.size() * 2);
  gpu.upload(gb, 0, gate.data(), gate.size() * 4);
  gpu.upload(ubb, 0, ub.data(), ub.size() * 4);
  gpu.upload(ucb, 0, ucnt.data(), ucnt.size() * 4);
  auto p16 = gpu.pipeline(dir + "/qwen4_qsa_fa_rdna2.spv", sizeof(QsaFaPush), {1u, 0u});
  auto pt = gpu.pipeline(dir + "/qwen4_qsa_fa_rdna2.spv", sizeof(QsaFaPush), {1u, fmt.kq});
  const uint64_t kvBytes16 = size_t(nkv) * cap * 512;
  const uint64_t kvBytesT = size_t(nkv) * cap * fmt.rowBytes;
  QsaFaPush f16{qhb.address, kv16b.address, kv16b.address + kvBytes16, ubb.address, ucb.address,
                gb.address, o16b.address, nh, nkv, pos0, cap, bt, GS, maxUnion};
  QsaFaPush ft = f16;
  ft.kcache = kvtb.address;
  ft.vcache = kvtb.address + kvBytesT;
  ft.out = otb.address;
  gpu.begin();
  gpu.dispatch(p16, f16, tiles, nkv);
  gpu.barrier();
  gpu.dispatch(pt, ft, tiles, nkv);
  gpu.submit_wait();
  std::vector<uint16_t> h16(size_t(bt) * GS), ht(size_t(bt) * GS);
  gpu.download(o16b, 0, h16.data(), h16.size() * 2);
  gpu.download(otb, 0, ht.data(), ht.size() * 2);

  auto kval = [&](uint32_t kvh, uint32_t pos, uint32_t d, bool q) -> double {
    if (q) return deq_h8(fmt, &kvt[((size_t(kvh) * cap + pos) * fmt.rowBytes)], int(d));
    return h2d(kv16[(size_t(kvh) * cap + pos) * 256 + d]);
  };
  auto vval = [&](uint32_t kvh, uint32_t pos, uint32_t d, bool q) -> double {
    if (q) return deq_h8(fmt, &kvt[((size_t(nkv) + kvh) * cap + pos) * fmt.rowBytes], int(d));
    return h2d(kv16[kvElems + (size_t(kvh) * cap + pos) * 256 + d]);
  };
  auto qsa_row = [&](uint32_t t, uint32_t h, bool q, std::vector<double> &out) -> bool {
    const uint32_t tile = t / 16u, qRow = t % 16u, posq = pos0 + t;
    std::vector<uint32_t> keys;
    for (uint32_t idx = 0; idx < ucnt[tile]; ++idx) {
      uint32_t mask = ub[(size_t(tile) * maxUnion + idx) * 2 + 1];
      if (mask & (1u << qRow)) {
        uint32_t pool = ub[(size_t(tile) * maxUnion + idx) * 2];
        for (uint32_t m = 0; m < 4u; ++m) keys.push_back(pool * 4u + m);
      }
    }
    const uint32_t qTailStart = (posq + 1u) & ~3u;
    for (uint32_t cell = qTailStart; cell <= posq; ++cell) keys.push_back(cell);
    if (keys.empty()) return false;
    attn_cpu(t, h, nh, h / (nh / nkv), keys, qh, gate,
             [&](uint32_t kvh, uint32_t pos, uint32_t d) { return kval(kvh, pos, d, q); },
             [&](uint32_t kvh, uint32_t pos, uint32_t d) { return vval(kvh, pos, d, q); }, out);
    return true;
  };
  std::vector<double> ref16(size_t(bt) * GS), reft(size_t(bt) * GS);
  std::vector<double> out16(h16.size()), outt(ht.size());
  for (size_t i = 0; i < h16.size(); ++i) {
    out16[i] = h2d(h16[i]);
    outt[i] = h2d(ht[i]);
  }
  bool keys_ok = true;
  for (uint32_t t = 0; t < bt; ++t)
    for (uint32_t h = 0; h < nh; ++h) {
      keys_ok &= qsa_row(t, h, false, ref16);
      keys_ok &= qsa_row(t, h, true, reft);
    }
  ErrStats s16 = estats(ref16, out16), st = estats(reft, outt), sq = estats(out16, outt);
  bool ok16 = s16.nonFinite == 0 && s16.maxRel <= 5e-3;
  bool okt = st.nonFinite == 0 && st.maxRel <= 5e-3;
  bool okq = sq.nonFinite == 0 && sq.relRms <= fmt.fp16RelRms;
  bool ok = keys_ok && ok16 && okt && okq;
  print_estats("qsa_fa fp16 vs cpu", s16);
  char buf[96];
  std::snprintf(buf, sizeof buf, "qsa_fa %s vs cpu_%s", fmt.name, fmt.name);
  print_estats(buf, st);
  std::snprintf(buf, sizeof buf, "qsa_fa %s vs fp16", fmt.name);
  print_estats(buf, sq);
  std::printf("qsa_fa %s bt=%u pos0=%u tiles=%u union_blocks=%u,%u keys_ok=%d  %s\n", fmt.name, bt,
              pos0, tiles, (ucnt[0] + 15u) / 16u, (ucnt[1] + 15u) / 16u, keys_ok ? 1 : 0,
              ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

inline int run(vk::Gpu &gpu, const std::string &dir, std::mt19937 &rng, const Format &fmt) {
  return run_dense(gpu, dir, rng, fmt) + run_qsa(gpu, dir, rng, fmt);
}

} // namespace kv_rdna2_test
