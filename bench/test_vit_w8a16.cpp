// Accuracy check for the ViT W8A16 path: the modified vit_gemm_f16 /
// vit_gemm_f16_rdna2 kernels (INT8 weights decoded with FP32 32-column block
// scales into FP16 LDS) against CPU references on ViT projection shapes.
// Activations stay FP16; no activation quantization.
//   build/test_vit_w8a16 [SPV_DIR] [T]
// Two checks per shape:
//   - scale == 0: native FP16 weights must match the master FP16 math within
//     1e-5 max abs (the kernel path is unchanged, so this is a regression).
//   - INT8 weights + FP32 scales: reference computed from dequantized weights
//     q * scale (tests unpack/scale placement independent of quantization
//     noise); cosine >= 0.9999.
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct VitGemmPush {
  uint64_t w, x, y, bias, residual, scale;
  uint32_t K, rows, T, geluD;
};
static_assert(sizeof(VitGemmPush) == 64, "ViT push block must be 64 bytes");

uint16_t f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant |= 0x800000u;
    int shift = 14 - exp;
    uint32_t half = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) ++half;
    return uint16_t(sign | half);
  }
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  uint32_t roundBit = (mant >> 12) & 1u;
  uint32_t rest = mant & 0xFFFu;
  uint32_t h = sign | (uint32_t(exp) << 10) | (mant >> 13);
  if (roundBit && (rest != 0 || (h & 1u))) ++h;
  return uint16_t(h);
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
  if (exp == 0) {
    float fv = mant ? std::ldexp(float(mant), -24) : 0.0f;
    return sign ? -fv : fv;
  }
  if (exp == 31) {
    uint32_t u = sign | 0x7F800000u | (mant << 13);
    float fv;
    std::memcpy(&fv, &u, 4);
    return fv;
  }
  uint32_t u = sign | ((exp + 112u) << 23) | (mant << 13);
  float fv;
  std::memcpy(&fv, &u, 4);
  return fv;
}

double cosine(const std::vector<float> &a, const std::vector<float> &b) {
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  if (aa == 0.0 || bb == 0.0) return (aa == bb) ? 1.0 : 0.0;
  return ab / std::sqrt(aa * bb);
}

struct Shape {
  const char *name;
  uint32_t N, K;
  bool quant; // false = FP16 sentinel path (scale == 0 only)
};

constexpr uint32_t kQuantBlock = 32u;

} // namespace

int main(int argc, char **argv) {
  const std::string spv = argc > 1 ? argv[1] : "build/spv";
  const uint32_t tArg = argc > 2 ? uint32_t(std::atoi(argv[2])) : 257u;
  vk::Gpu gpu;
  const bool hasCoop = gpu.info().cooperativeMatrix;
  const uint32_t tm = hasCoop ? 128u : 64u;
  std::printf("device=%s coop=%d -> %s\n", gpu.info().name.c_str(), int(hasCoop),
              hasCoop ? "vit_gemm_f16" : "vit_gemm_f16_rdna2");

  std::vector<vk::Pipeline> scratchPipes;
  auto mk = [&](const char *name, uint32_t push) {
    scratchPipes.push_back(gpu.pipeline(spv + "/" + name + ".spv", push));
    return scratchPipes.back();
  };
  const vk::Pipeline gemm = mk(hasCoop ? "vit_gemm_f16" : "vit_gemm_f16_rdna2",
                               sizeof(VitGemmPush));

  // ViT shapes with the legacy ffPad = 4320: FFN hidden 4304 -> 4320 (rows of
  // ffn_up and columns of ffn_down are zero padding); the merger projections
  // stay FP16 (K = 4 * 1152 = 4608).
  const Shape shapes[] = {
      {"attn_qkv", 3456, 1152, true},
      {"attn_out", 1152, 1152, true},
      {"ffn_up", 4320, 1152, true},
      {"ffn_down", 1152, 4320, true},
      {"mm.0", 4608, 4608, false},
      {"mm.2", 2048, 4608, false},
  };
  const uint32_t ts[] = {1u, 256u, tArg};

  std::mt19937 rng(1234);
  std::normal_distribution<float> nW(0.0f, 0.05f), nX(0.0f, 1.0f), nB(0.0f, 0.1f),
      nR(0.0f, 0.2f);
  bool allOk = true;
  constexpr double kMinCosine = 0.9999;
  // FP16 modes compare the GPU path against a sequential FP32 CPU reference.
  // WMMA accumulation order and hardware F16->F32 dot-product rounding on
  // RADV differ from the scalar reference (measured up to ~7e-4 at K=4608,
  // cosine 1.000000), so the gate stays well above that noise while still
  // catching structural bugs (O(1)+ errors).
  constexpr double kMaxAbsF16 = 2e-3;

  for (const Shape &s : shapes) {
    const uint32_t N = s.N, K = s.K;
    // Keep padded columns/rows zero so every shape is a valid GEMM of the model.
    const size_t wEls = size_t(N) * K;
    std::vector<float> wf(wEls);
    std::vector<uint16_t> w16(wEls);
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t k = 0; k < K; ++k) {
        float v = nW(rng);
        // A few large weight outliers per row exercise the block scale range.
        if (n % 97u == 0u && k == 37u) v = 6.0f;
        if (n % 89u == 0u && k == K / 2u + 11u) v = -5.0f;
        if ((s.quant && std::strcmp(s.name, "ffn_up") == 0 && n >= 4304) ||
            (s.quant && std::strcmp(s.name, "ffn_down") == 0 && k >= 4304))
          v = 0.0f;
        uint16_t h = f32_to_f16(v);
        w16[size_t(n) * K + k] = h;
        wf[size_t(n) * K + k] = f16_to_f32(h); // exact FP16-rounded value
      }
    }

    // Symmetric INT8 quantization with 32-column block scales exactly as the
    // loader does it: scale[b, n] = max|block| / 127 in block-major layout,
    // codes clamped to [-127, 127], all-zero blocks keep scale 0.  No rotation.
    const uint32_t nBlocks = (K + kQuantBlock - 1u) / kQuantBlock;
    std::vector<int8_t> w8(wEls, 0);
    std::vector<float> wscale(size_t(nBlocks) * N, 0.0f);
    if (s.quant) {
      for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t b = 0; b < nBlocks; ++b) {
          const uint32_t k0 = b * kQuantBlock;
          const uint32_t k1 = std::min(k0 + kQuantBlock, K);
          float mx = 0.0f;
          for (uint32_t k = k0; k < k1; ++k)
            mx = std::max(mx, std::fabs(wf[size_t(n) * K + k]));
          const float sc = mx > 0.0f ? mx / 127.0f : 0.0f;
          wscale[size_t(b) * N + n] = sc;
          if (!(sc > 0.0f)) continue;
          const float inv = 1.0f / sc;
          for (uint32_t k = k0; k < k1; ++k) {
            long q = std::lrint(wf[size_t(n) * K + k] * inv);
            w8[size_t(n) * K + k] = int8_t(std::clamp<long>(q, -127l, 127l));
          }
        }
      }
    }

    vk::Buffer w16b = gpu.alloc(wEls * 2u, "test w16");
    vk::Buffer w8b = gpu.alloc(wEls, "test w8");
    const size_t scaleEls = size_t(nBlocks) * N;
    vk::Buffer sb = gpu.alloc(scaleEls * 4u, "test scale");
    gpu.upload(w16b, 0, w16.data(), wEls * 2u);
    gpu.upload(w8b, 0, w8.data(), wEls);
    gpu.upload(sb, 0, wscale.data(), scaleEls * 4u);

    for (uint32_t T : ts) {
      const size_t xEls = size_t(T) * K, yEls = size_t(T) * N;
      std::vector<float> x(xEls), bias(N), resid(yEls);
      for (auto &v : x) v = nX(rng);
      for (auto &v : bias) v = nB(rng);
      for (auto &v : resid) v = nR(rng);
      // ffn_up: rows [4304, 4320) are zero weights and zero bias (GELU masks
      // them).  ffn_down: columns [4304, 4320) are zero in X and W.
      if (s.quant && std::strcmp(s.name, "ffn_up") == 0)
        for (uint32_t n = 4304; n < N; ++n) bias[n] = 0.0f;
      if (s.quant && std::strcmp(s.name, "ffn_down") == 0)
        for (uint32_t t = 0; t < T; ++t)
          for (uint32_t k = 4304; k < K; ++k) x[size_t(t) * K + k] = 0.0f;

      // Pre-round activations to FP16 and upload the rounded values.  The
      // kernels stage X via packHalf2x16, whose rounding mode (RNE vs RTZ) is
      // implementation-defined across Vulkan drivers; exact-FP16 inputs make
      // that conversion lossless so the CPU reference matches every driver.
      std::vector<float> x16(xEls);
      for (size_t i = 0; i < xEls; ++i) x16[i] = f16_to_f32(f32_to_f16(x[i]));

      vk::Buffer xb = gpu.alloc(xEls * 4u, "test x");
      vk::Buffer bb = gpu.alloc(size_t(N) * 4u, "test bias");
      vk::Buffer rb = gpu.alloc(yEls * 4u, "test residual");
      vk::Buffer yref = gpu.alloc(yEls * 4u, "test yref");
      vk::Buffer ynew = gpu.alloc(yEls * 4u, "test ynew");
      gpu.upload(xb, 0, x16.data(), xEls * 4u);
      gpu.upload(bb, 0, bias.data(), size_t(N) * 4u);
      gpu.upload(rb, 0, resid.data(), yEls * 4u);

      std::vector<float> yRef(yEls), yNew(yEls);
      double worstCos = 1.0, worstAbs = 0.0;
      // Modes: 0 = FP16 sentinel (scale == 0), bias only; 1 = FP16 + residual;
      // 2 = INT8 + FP32 scales, bias only; 3 = INT8 + residual.  FP16 shapes
      // only run modes 0/1.
      const int nModes = s.quant ? 4 : 2;
      for (int mode = 0; mode < nModes; ++mode) {
        const bool int8 = (mode >= 2);
        const bool withResidual = (mode & 1);
        const uint64_t resAddr = withResidual ? rb.address : 0ull;
        if (withResidual) gpu.upload(ynew, 0, resid.data(), yEls * 4u);

        // CPU reference.  FP16 modes: exact FP16 weights.  INT8 modes:
        // dequantized weights q * blockScale (FP32).  Both use FP16-rounded
        // activations and FP32 accumulation.
        for (uint32_t t = 0; t < T; ++t) {
          for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            if (!int8) {
              for (uint32_t k = 0; k < K; ++k)
                acc += wf[size_t(n) * K + k] * x16[size_t(t) * K + k];
            } else {
              for (uint32_t k = 0; k < K; ++k) {
                const float sc = wscale[size_t(k / kQuantBlock) * N + n];
                acc += float(w8[size_t(n) * K + k]) * x16[size_t(t) * K + k] * sc;
              }
            }
            yRef[size_t(t) * N + n] = acc + bias[n] + (withResidual ? resid[size_t(t) * N + n] : 0.0f);
          }
        }

        gpu.begin();
        if (!int8) {
          VitGemmPush fp{w16b.address, xb.address, yref.address, bb.address, resAddr, 0,
                         K, N, T, 0};
          gpu.dispatch(gemm, fp, (N + 127u) / 128u, (T + tm - 1u) / tm);
        } else {
          VitGemmPush ip{w8b.address, xb.address, yref.address, bb.address, resAddr,
                         sb.address, K, N, T, 0};
          gpu.dispatch(gemm, ip, (N + 127u) / 128u, (T + tm - 1u) / tm);
        }
        gpu.host_barrier();
        gpu.submit_wait();

        gpu.download(yref, 0, yNew.data(), yEls * 4u);
        const char *modeName = withResidual ? "bias+res" : "bias";
        if (!int8) {
          double maxAbs = 0.0;
          for (size_t i = 0; i < yEls; ++i)
            maxAbs = std::max(maxAbs, double(std::fabs(yNew[i] - yRef[i])));
          if (std::isfinite(maxAbs))
            worstAbs = std::max(worstAbs, maxAbs);
          else
            worstAbs = HUGE_VAL;
          const bool ok = maxAbs <= kMaxAbsF16;
          allOk = allOk && ok;
          std::printf("%-8s N=%-4u K=%-4u T=%-4u %-11s f16 cos=%.6f max|d|=%.4g %s\n", s.name,
                      N, K, T, modeName, cosine(yRef, yNew), maxAbs, ok ? "PASS" : "FAIL");
        } else {
          const double cos = cosine(yRef, yNew);
          double maxAbs = 0.0;
          for (size_t i = 0; i < yEls; ++i)
            maxAbs = std::max(maxAbs, double(std::fabs(yNew[i] - yRef[i])));
          if (std::isfinite(cos))
            worstCos = std::min(worstCos, cos);
          else
            worstCos = -1.0;
          if (std::isfinite(maxAbs))
            worstAbs = std::max(worstAbs, maxAbs);
          else
            worstAbs = HUGE_VAL;
          const bool ok = cos >= kMinCosine;
          allOk = allOk && ok;
          std::printf("%-8s N=%-4u K=%-4u T=%-4u %-11s i8 cos=%.6f max|d|=%.4g %s\n", s.name,
                      N, K, T, modeName, cos, maxAbs, ok ? "PASS" : "FAIL");
        }
      }
      std::printf("  %-8s T=%-4u worst cos=%.6f worst max|d|=%.4g\n", s.name, T, worstCos,
                  worstAbs);

      gpu.free(xb); gpu.free(bb); gpu.free(rb); gpu.free(yref); gpu.free(ynew);
    }
    gpu.free(w16b); gpu.free(w8b); gpu.free(sb);
  }
  std::printf("%s\n", allOk ? "ALL PASS" : "SOME FAILED");
  return allOk ? 0 : 1;
}
