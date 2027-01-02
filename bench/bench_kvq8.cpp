// Q8 KV cache check (ENGINE_KV_Q8): writer (attn_prep KVQ8=1) and decode reader (attn_dec KVQ8=1).
//   build/bench_kvq8 [spv_dir]
// 1. attn_prep writes the same K/V rows as FP16 (KVQ8=0) and as Q8 rows (KVQ8=1); the Q8 rows are
//    decoded on the CPU and compared with the FP16 rows (error must stay within half a code step).
// 2. attn_dec reads an FP16 cache and the CPU-quantized Q8 copy of it; each is checked against exact
//    attention over the values it actually stores, and the Q8 result is also compared with FP16.
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kv_rdna2_test.hpp"

struct PrepPush {
  uint64_t x, qnorm, knorm, q, kcache, vcache, qh;
  uint32_t nh, nkv, pos0, capacity, rot, xStride;
  float eps, theta;
  uint64_t ropePosBuf = 0;
  int32_t ropeOffset = 0;
  uint32_t ropeBufBase = 0;
};
struct AttnPush {
  uint64_t q, kcache, vcache, part;
  uint32_t nh, nkv, n, capacity, chunks;
};

static constexpr uint32_t Row8 = 272;
static double h2d(uint16_t x) { _Float16 f; std::memcpy(&f, &x, 2); return double(f); }
static uint16_t d2h(double v) { _Float16 f = _Float16(float(v)); uint16_t x; std::memcpy(&x, &f, 2); return x; }

// CPU reference of kvq8_store: per 32-wide block, amax rounded to fp16, codes round(v / amax * 127).
static void quant_row(const double *v, uint8_t *row) {
  for (int b = 0; b < 8; ++b) {
    double am = 0;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(v[b * 32 + i]));
    uint16_t mh = d2h(am);
    double m = h2d(mh);
    for (int i = 0; i < 32; ++i) {
      int c = m > 0 ? int(std::lround(std::clamp(v[b * 32 + i] / m * 127.0, -127.0, 127.0))) : 0;
      row[b * 32 + i] = uint8_t(int8_t(c));
    }
    std::memcpy(row + 256 + b * 2, &mh, 2);
  }
}
static double deq(const uint8_t *row, int d) {
  uint16_t mh;
  std::memcpy(&mh, row + 256 + (d / 32) * 2, 2);
  return double(int8_t(row[d])) / 127.0 * h2d(mh);
}

int main(int argc, char **argv) {
  std::string dir = argc > 1 ? argv[1] : "build/spv";
  vk::Gpu gpu;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  int fails = 0;

  // ---------------------------------------------------------------- 1. writer
  {
    const uint32_t nh = 16, nkv = 2, cap = 4096, T = 64, pos0 = 100, QW = (2 * nh + 2 * nkv) * 256;
    vk::Buffer x = gpu.alloc(size_t(T) * QW * 4, "x");
    vk::Buffer nrm = gpu.alloc(256 * 2, "norm");
    vk::Buffer q = gpu.alloc(size_t(T) * nh * 256 * 4, "q");
    vk::Buffer kv16 = gpu.alloc(size_t(2) * nkv * cap * 512, "kv16");
    vk::Buffer kv8 = gpu.alloc(size_t(2) * nkv * cap * Row8, "kv8");
    std::vector<float> xf(size_t(T) * QW);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = nd(rng) * (i % 97 == 0 ? 8.f : 1.f); // some outliers
    gpu.upload(x, 0, xf.data(), xf.size() * 4);
    std::vector<uint16_t> zn(256, 0); // bf16 zeros -> RMSNorm weight (w + 1) = 1
    gpu.upload(nrm, 0, zn.data(), 512);
    auto p16 = gpu.pipeline(dir + "/attn_prep.spv", sizeof(PrepPush), {0u});
    auto p8 = gpu.pipeline(dir + "/attn_prep.spv", sizeof(PrepPush), {1u});
    const uint64_t kvb16 = uint64_t(nkv) * cap * 512, kvb8 = uint64_t(nkv) * cap * Row8;
    PrepPush a{x.address, nrm.address, nrm.address, q.address, kv16.address, kv16.address + kvb16, 0,
               nh, nkv, pos0, cap, 64, QW, 1e-6f, 1e7f};
    PrepPush b = a;
    b.kcache = kv8.address;
    b.vcache = kv8.address + kvb8;
    gpu.begin();
    gpu.dispatch(p16, a, nh + 2 * nkv, T);
    gpu.dispatch(p8, b, nh + 2 * nkv, T);
    gpu.submit_wait();
    std::vector<uint16_t> h16(size_t(2) * nkv * cap * 256);
    std::vector<uint8_t> h8(size_t(2) * nkv * cap * Row8);
    gpu.download(kv16, 0, h16.data(), h16.size() * 2);
    gpu.download(kv8, 0, h8.data(), h8.size());
    double worstStep = 0, relErr = 0, num = 0, den = 0;
    for (uint32_t kvSel = 0; kvSel < 2; ++kvSel)
      for (uint32_t kh = 0; kh < nkv; ++kh)
        for (uint32_t t = 0; t < T; ++t) {
          size_t r = (size_t(kvSel) * nkv + kh) * cap + pos0 + t;
          const uint8_t *row = &h8[r * Row8];
          for (int d = 0; d < 256; ++d) {
            uint16_t mh;
            std::memcpy(&mh, row + 256 + (d / 32) * 2, 2);
            double step = h2d(mh) / 127.0;
            double ref = h2d(h16[r * 256 + d]), got = deq(row, d);
            if (step > 0) worstStep = std::max(worstStep, std::fabs(ref - got) / step);
            num += (ref - got) * (ref - got);
            den += ref * ref;
          }
        }
    relErr = std::sqrt(num / den);
    bool ok = worstStep <= 0.6 && relErr < 1e-2; // 0.5 step + fp16 rounding of the FP16 reference
    fails += !ok;
    std::printf("writer: worst |fp16 - q8| = %.3f code steps (<= 0.6 allowed), rel rms err %.2e  %s\n",
                worstStep, relErr, ok ? "OK" : "FAIL");
  }

  // ---------------------------------------------------------------- 2. decode reader
  {
    const uint32_t cap = 16384, nkv = 2, nh = 16, CH = 128, reps = 50;
    const size_t kvb16 = size_t(nkv) * cap * 512, kvb8 = size_t(nkv) * cap * Row8;
    vk::Buffer kv16 = gpu.alloc(2 * kvb16, "kv16");
    vk::Buffer kv8 = gpu.alloc(2 * kvb8, "kv8");
    vk::Buffer q = gpu.alloc(nh * 256 * 4, "q");
    vk::Buffer part = gpu.alloc(size_t(nh) * (cap / 64) * 258 * 4, "part");
    std::vector<uint16_t> h(2 * kvb16 / 2);
    std::vector<uint8_t> h8(2 * kvb8);
    std::vector<double> rowv(256);
    for (size_t r = 0; r < size_t(2) * nkv * cap; ++r) {
      for (int d = 0; d < 256; ++d) {
        double v = nd(rng) * (d % 61 == 0 ? 6.0 : 1.0);
        h[r * 256 + d] = d2h(v);
        rowv[d] = h2d(h[r * 256 + d]);
      }
      quant_row(rowv.data(), &h8[r * Row8]);
    }
    gpu.upload(kv16, 0, h.data(), 2 * kvb16);
    gpu.upload(kv8, 0, h8.data(), 2 * kvb8);
    std::vector<float> qf(nh * 256);
    for (auto &x : qf) x = nd(rng) * 2.0f;
    gpu.upload(q, 0, qf.data(), qf.size() * 4);
    auto pipe16 = gpu.pipeline(dir + "/attn_dec.spv", sizeof(AttnPush), {0u});
    auto pipe8 = gpu.pipeline(dir + "/attn_dec.spv", sizeof(AttnPush), {1u});
    auto val16 = [&](size_t sel, uint32_t kvh, uint32_t t, int e) {
      return h2d(h[(sel * nkv * cap + size_t(kvh) * cap + t) * 256 + e]);
    };
    auto val8 = [&](size_t sel, uint32_t kvh, uint32_t t, int e) {
      return deq(&h8[(sel * nkv * cap + size_t(kvh) * cap + t) * Row8], e);
    };
    for (int w = 0; w < 2; ++w) { // warm-up
      bool q8 = w;
      uint32_t chunks = cap / CH;
      AttnPush p{q.address, q8 ? kv8.address : kv16.address, q8 ? kv8.address + kvb8 : kv16.address + kvb16,
                 part.address, nh, nkv, cap, cap, chunks};
      gpu.begin();
      for (int r = 0; r < 200; ++r) { gpu.dispatch(q8 ? pipe8 : pipe16, p, nkv, chunks); gpu.barrier(); }
      gpu.submit_wait();
    }
    for (uint32_t n : {300u, 2051u, 8192u, 16384u}) {
      uint32_t chunks = (n + CH - 1) / CH;
      double us[2], err[2];
      std::vector<std::vector<double>> outs(2);
      for (int mode = 0; mode < 2; ++mode) {
        bool q8 = mode == 1;
        AttnPush p{q.address, q8 ? kv8.address : kv16.address, q8 ? kv8.address + kvb8 : kv16.address + kvb16,
                   part.address, nh, nkv, n, cap, chunks};
        gpu.begin();
        gpu.write_ts(0);
        for (uint32_t r = 0; r < reps; ++r) { gpu.dispatch(q8 ? pipe8 : pipe16, p, nkv, chunks); gpu.barrier(); }
        gpu.write_ts(1);
        gpu.submit_wait();
        us[mode] = gpu.read_ts(2)[1] / 1e3 / reps;
        std::vector<float> pv(size_t(nh) * chunks * 258);
        gpu.download(part, 0, pv.data(), pv.size() * 4);
        double worst = 0;
        outs[mode].assign(size_t(nh) * 256, 0.0);
        for (uint32_t hd = 0; hd < nh; ++hd) {
          uint32_t kvh = hd / (nh / nkv);
          std::vector<double> sc(n), ref(256, 0.0), got(256, 0.0);
          double mx = -1e300, l = 0;
          for (uint32_t t = 0; t < n; ++t) {
            double s = 0;
            for (int e = 0; e < 256; ++e) s += double(qf[hd * 256 + e]) * (q8 ? val8(0, kvh, t, e) : val16(0, kvh, t, e));
            sc[t] = s / 16.0;
            mx = std::max(mx, sc[t]);
          }
          for (uint32_t t = 0; t < n; ++t) {
            double e = std::exp(sc[t] - mx);
            l += e;
            for (int k = 0; k < 256; ++k) ref[k] += e * (q8 ? val8(1, kvh, t, k) : val16(1, kvh, t, k));
          }
          double gm = -1e300, gl = 0;
          for (uint32_t c = 0; c < chunks; ++c) gm = std::max(gm, double(pv[(size_t(hd) * chunks + c) * 258]));
          for (uint32_t c = 0; c < chunks; ++c) {
            const float *pc = &pv[(size_t(hd) * chunks + c) * 258];
            double f = std::exp(double(pc[0]) - gm);
            gl += pc[1] * f;
            for (int k = 0; k < 256; ++k) got[k] += pc[2 + k] * f;
          }
          double num = 0, den = 0;
          for (int k = 0; k < 256; ++k) {
            double a = ref[k] / l, b = got[k] / gl;
            outs[mode][hd * 256 + k] = b;
            num += (a - b) * (a - b);
            den += a * a;
          }
          double e = std::sqrt(num / den);
          worst = std::isfinite(e) ? std::max(worst, e) : INFINITY;
        }
        err[mode] = worst;
      }
      double num = 0, den = 0;
      for (size_t i = 0; i < outs[0].size(); ++i) {
        num += (outs[0][i] - outs[1][i]) * (outs[0][i] - outs[1][i]);
        den += outs[0][i] * outs[0][i];
      }
      bool ok = err[0] < 5e-3 && err[1] < 5e-3;
      fails += !ok;
      std::printf("attn_dec n %5u  fp16 %7.1f us (err %.1e)  q8 %7.1f us (err %.1e)  q8 vs fp16 %.2e  %s\n",
                  n, us[0], err[0], us[1], err[1], std::sqrt(num / den), ok ? "OK" : "FAIL");
    }
  }
  fails += kv_rdna2_test::run(gpu, dir, rng,
                              kv_rdna2_test::Format{Row8, 1u, "q8", 0.05, quant_row, deq});
  std::printf(fails ? "FAILED (%d)\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
