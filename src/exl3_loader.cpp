// Direct EXL3 (ExLlamaV3 safetensors directory) loader for Qwen4-35B-A3B.
// - Keeps routed MoE experts (gate, up, down) and lm_head in 100% native EXL3 trellis format
//   (zero-copy mmap -> GPU scatter upload, zero host RAM duplication).
// - Keeps token embeddings mmap'd in EXL3 ngram_codec format, decoded on-the-fly per token (~3 us).
// - Decodes small dense projections (GDN, QSA, shared expert, MTP dense, HC mixers, PLE) in
//   parallel across CPU threads at startup into shifter-780m's native INT8/BF16/F32 layout so
//   dense prefill/decode runs at full 9.5 TOPS / 79 GB/s with zero overhead.
#include "checkpoint.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace sq {

using json = nlohmann::json;

namespace {

inline float f16_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) out = sign;
    else {
      float f = std::ldexp(float(mant), -24);
      return (h & 0x8000u) ? -f : f;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

inline uint16_t f32_to_f16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int exp = int((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

inline float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(r >> 16);
}

const std::array<float, 65536> &mul1_lut() {
  static const auto lut = []() {
    std::array<float, 65536> t{};
    const float k_inv = f16_to_f32(0x1EEEu);
    const float k_bias = f16_to_f32(0xC931u);
    for (uint32_t s = 0; s < 65536u; ++s) {
      uint32_t h = s * 0x83DCD12Du;
      uint32_t bsum = (h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + ((h >> 24) & 0xFFu);
      float fv = f16_to_f32(uint16_t(0x6400u + bsum));
      t[s] = f16_to_f32(f32_to_f16(fv * k_inv + k_bias));
    }
    return t;
  }();
  return lut;
}

void fwht_inplace(float *x, uint32_t n) {
  for (uint32_t h = 1; h < n; h <<= 1) {
    for (uint32_t i = 0; i < n; i += h * 2) {
      for (uint32_t j = 0; j < h; ++j) {
        float u = x[i + j], v = x[i + j + h];
        x[i + j] = u + v;
        x[i + j + h] = u - v;
      }
    }
  }
  const float inv = 1.0f / std::sqrt(float(n));
  for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

struct StTensor {
  const uint8_t *data = nullptr;
  std::size_t size = 0;
  std::string dtype; // "F16", "BF16", "F32", "I16", "I32"
  std::vector<uint64_t> shape;
};

struct StStore {
  std::map<std::string, StTensor> tensors;

  bool has(const std::string &name) const { return tensors.count(name) != 0; }
  const StTensor &at(const std::string &name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw Error("EXL3 missing tensor: " + name);
    return it->second;
  }

  std::vector<float> read_f32(const std::string &name) const {
    const auto &t = at(name);
    uint64_t n = 1;
    for (auto d : t.shape) n *= d;
    std::vector<float> out(n);
    if (t.dtype == "F32") {
      std::memcpy(out.data(), t.data, n * 4);
    } else if (t.dtype == "F16") {
      const auto *p = reinterpret_cast<const uint16_t *>(t.data);
      for (uint64_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
    } else if (t.dtype == "BF16") {
      const auto *p = reinterpret_cast<const uint16_t *>(t.data);
      for (uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    } else {
      throw Error("EXL3 unsupported float dtype " + t.dtype + " on " + name);
    }
    return out;
  }
};

// Decode an EXL3 mul1 trellis matrix [KT, NT, 16*bits] + suh[K] + svh[N] into [N, K] FP32
// (standard row-major [out_features, in_features] matching PyTorch/GGUF).
std::vector<float> decode_exl3_matrix(const StStore &st, const std::string &prefix,
                                      uint32_t &outN, uint32_t &outK) {
  const auto &tr = st.at(prefix + ".trellis");
  if (tr.shape.size() != 3) throw Error("EXL3 trellis rank != 3: " + prefix);
  const uint32_t KT = uint32_t(tr.shape[0]);
  const uint32_t NT = uint32_t(tr.shape[1]);
  const uint32_t W16 = uint32_t(tr.shape[2]);
  if (W16 % 16 != 0) throw Error("EXL3 non-integer bitrate unsupported for dense decode: " + prefix);
  const uint32_t bits = W16 / 16u;
  const uint32_t words = bits * 8u;
  const uint32_t K = KT * 16u, N = NT * 16u;
  outN = N;
  outK = K;

  auto suh = st.read_f32(prefix + ".suh");
  auto svh = st.read_f32(prefix + ".svh");
  const auto &lut = mul1_lut();
  const uint32_t *u32 = reinterpret_cast<const uint32_t *>(tr.data);

  // Precompute bit extraction table for 256 tile elements
  uint32_t i0Tab[256], i1Tab[256], s0Tab[256], kTab[256], nTab[256];
  for (uint32_t t = 0; t < 256u; ++t) {
    uint32_t b0 = (t + 257u) * bits - 16u;
    uint32_t b1 = b0 + 16u;
    i0Tab[t] = (b0 >> 5) % words;
    i1Tab[t] = ((b1 - 1u) >> 5) % words;
    s0Tab[t] = (0u - b1) & 31u;
    uint32_t lane = t >> 3, j = t & 7;
    uint32_t m = lane & 3, col0 = lane >> 2;
    nTab[t] = col0 + ((j >> 2) * 8u);
    kTab[t] = (m * 2u) + (j & 1u) + (((j >> 1) & 1u) * 8u);
  }

  // Decode into W_kn[K, N]
  std::vector<float> Wkn(size_t(K) * N);
  for (uint32_t kt = 0; kt < KT; ++kt) {
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const uint32_t *ptr = u32 + (size_t(kt) * NT + nt) * words;
      for (uint32_t t = 0; t < 256u; ++t) {
        uint64_t merged = (uint64_t(ptr[i0Tab[t]]) << 32) | uint64_t(ptr[i1Tab[t]]);
        uint32_t s = uint32_t((merged >> s0Tab[t]) & 0xFFFFu);
        Wkn[size_t(kt * 16u + kTab[t]) * N + (nt * 16u + nTab[t])] = lut[s];
      }
    }
  }

  // Right-multiply by H128 along N (rows of Wkn) + scale by svh
  for (uint32_t k = 0; k < K; ++k) {
    float *row = &Wkn[size_t(k) * N];
    for (uint32_t n0 = 0; n0 < N; n0 += 128u) fwht_inplace(row + n0, 128u);
    for (uint32_t n = 0; n < N; ++n) row[n] *= svh[n];
  }

  // Transpose to W_nk[N, K], then right-multiply by H128 along K + scale by suh
  std::vector<float> Wnk(size_t(N) * K);
  for (uint32_t k = 0; k < K; ++k) {
    const float *src = &Wkn[size_t(k) * N];
    for (uint32_t n = 0; n < N; ++n) Wnk[size_t(n) * K + k] = src[n];
  }
  for (uint32_t n = 0; n < N; ++n) {
    float *row = &Wnk[size_t(n) * K];
    for (uint32_t k0 = 0; k0 < K; k0 += 128u) fwht_inplace(row + k0, 128u);
    for (uint32_t k = 0; k < K; ++k) row[k] *= suh[k];
  }
  return Wnk;
}

// Quantize row-major FP32 [N, K] -> per-output-channel INT8 + BF16 scales (exact shifter int8-channel-v1)
void quantize_i8_channel(const float *W, uint32_t N, uint32_t K,
                         std::vector<uint8_t> &codes, std::vector<uint8_t> &scalesBf16) {
  codes.resize(size_t(N) * K);
  scalesBf16.resize(size_t(N) * 2);
  int8_t *dst = reinterpret_cast<int8_t *>(codes.data());
  uint16_t *sc = reinterpret_cast<uint16_t *>(scalesBf16.data());
  for (uint32_t n = 0; n < N; ++n) {
    const float *row = W + size_t(n) * K;
    float amax = 0.0f;
    for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
    float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    uint16_t sb = f32_to_bf16(s);
    sc[n] = sb;
    float sf = bf16_to_f32(sb);
    float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    int8_t *drow = dst + size_t(n) * K;
    for (uint32_t k = 0; k < K; ++k) {
      int q = int(std::lrintf(row[k] * inv));
      drow[k] = int8_t(std::clamp(q, -127, 127));
    }
  }
}


// Rotated SQ{4,5}-G8A1S1 row quantization for the decode-only dense copies.
// Each 512-column block is multiplied by +-1 signs and a normalized Hadamard (the same
// transform quant.comp applies to the activation when given `signs`), so W x = W' x'.
// Per row: one BF16 scale, chosen among a few clipping factors by squared error;
// per group of 8: the best of the four G8A1S1 states.
void quantize_sq_rot(const float *W, uint32_t N, uint32_t K, uint32_t bits,
                     const std::vector<float> &signs, std::vector<uint8_t> &codes,
                     std::vector<uint8_t> &scalesBf16) {
  const uint32_t BB = 4u * bits + 1u, blocks = K / 32u;
  const int qmax = (1 << (bits - 1)) - 1, qmin = -(1 << (bits - 1));
  const float pmax = float((2 * qmax + 1) * 2);
  codes.assign(size_t(N) * blocks * BB, 0);
  scalesBf16.resize(size_t(N) * 2);
  uint16_t *sc = reinterpret_cast<uint16_t *>(scalesBf16.data());
  auto quant_group = [&](const float *y, int *q, uint32_t &st) {
    float best = 1e30f;
    for (uint32_t s = 0; s < 4u; ++s) {
      const float step = float(1u << (s >> 1)), off = float(s & 1u) * step;
      float err = 0.0f;
      int qt[8];
      for (uint32_t j = 0; j < 8u; ++j) {
        int v = std::clamp(int(std::lrintf((y[j] - off) / (2.0f * step))), qmin, qmax);
        qt[j] = v;
        float d = y[j] - (float(2 * v) * step + off);
        err += d * d;
      }
      if (err < best) {
        best = err, st = s;
        std::memcpy(q, qt, sizeof(qt));
      }
    }
    return best;
  };
  std::atomic<uint32_t> next{0};
  unsigned nTh = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nTh; ++t)
    th.emplace_back([&]() {
      std::vector<float> row(K), y(K);
      while (true) {
        uint32_t n = next.fetch_add(16u);
        if (n >= N) break;
        for (uint32_t r = n; r < std::min(N, n + 16u); ++r) {
          const float *src = W + size_t(r) * K;
          for (uint32_t k = 0; k < K; ++k) row[k] = src[k] * signs[k];
          for (uint32_t k0 = 0; k0 < K; k0 += 512u) fwht_inplace(&row[k0], 512u);
          float amax = 0.0f;
          for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
          float bestErr = 1e30f;
          uint16_t bestSb = f32_to_bf16(amax > 0.0f ? amax / pmax : 1.0f);
          if (amax > 0.0f)
            for (float f : {1.0f, 0.9f, 0.8f, 0.7f, 0.6f}) {
              uint16_t sb = f32_to_bf16(amax * f / pmax);
              float inv = 1.0f / bf16_to_f32(sb), err = 0.0f;
              int q[8];
              uint32_t st;
              for (uint32_t k = 0; k < K; ++k) y[k] = row[k] * inv;
              for (uint32_t g = 0; g < K / 8u; ++g) err += quant_group(&y[size_t(g) * 8u], q, st);
              err *= bf16_to_f32(sb) * bf16_to_f32(sb);
              if (err < bestErr) bestErr = err, bestSb = sb;
            }
          sc[r] = bestSb;
          const float inv = 1.0f / bf16_to_f32(bestSb);
          for (uint32_t k = 0; k < K; ++k) y[k] = row[k] * inv;
          uint8_t *d = codes.data() + size_t(r) * blocks * BB;
          for (uint32_t b = 0; b < blocks; ++b) {
            uint8_t *bp = d + size_t(b) * BB;
            uint8_t states = 0;
            for (uint32_t g = 0; g < 4u; ++g) {
              int q[8];
              uint32_t st = 0;
              quant_group(&y[size_t(b) * 32u + g * 8u], q, st);
              states |= uint8_t(st << (2u * g));
              for (uint32_t j = 0; j < 8u; ++j) {
                uint32_t e = g * 8u + j, bit = e * bits;
                uint32_t v = uint32_t(q[j]) & ((1u << bits) - 1u);
                uint32_t word = v << (bit & 7u);
                bp[bit >> 3] |= uint8_t(word & 0xFFu);
                if ((bit & 7u) + bits > 8u) bp[(bit >> 3) + 1] |= uint8_t(word >> 8);
              }
            }
            bp[4u * bits] = states;
          }
        }
      }
    });
  for (auto &t : th) t.join();
}

std::vector<float> dq_signs(uint32_t K, uint64_t seed) {
  std::vector<float> s(K);
  uint64_t x = seed * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull;
  for (uint32_t k = 0; k < K; ++k) {
    x ^= x >> 12, x ^= x << 25, x ^= x >> 27;
    s[k] = ((x * 0x2545F4914F6CDD1Dull) >> 63) ? -1.0f : 1.0f;
  }
  return s;
}

// GDN 32-value-head permutation: HF [16, 2, ...] -> GGUF/shifter [2, 16, ...]
inline uint32_t perm32_dst(uint32_t hHf) { return (hHf & 1u) * 16u + (hHf >> 1u); }

void perm32_rows(float *mat, uint32_t headDim, uint32_t K) {
  std::vector<float> tmp(size_t(32u) * headDim * K);
  for (uint32_t h = 0; h < 32u; ++h) {
    uint32_t hd = perm32_dst(h);
    std::memcpy(&tmp[size_t(hd) * headDim * K], &mat[size_t(h) * headDim * K],
                size_t(headDim) * K * sizeof(float));
  }
  std::memcpy(mat, tmp.data(), tmp.size() * sizeof(float));
}

void perm32_cols(float *mat, uint32_t N, uint32_t headDim) {
  const uint32_t K = 32u * headDim;
  std::vector<float> row(K);
  for (uint32_t n = 0; n < N; ++n) {
    float *p = mat + size_t(n) * K;
    for (uint32_t h = 0; h < 32u; ++h) {
      uint32_t hd = perm32_dst(h);
      std::memcpy(&row[size_t(hd) * headDim], &p[size_t(h) * headDim], headDim * sizeof(float));
    }
    std::memcpy(p, row.data(), K * sizeof(float));
  }
}

} // namespace

bool Checkpoint::embed_exl3(uint32_t token, float *dst) const {
  if (!exl3EmbedTrellis_) return false;
  if (token >= config_.vocab) throw Error("token id out of range");
  const auto &lut = mul1_lut();
  const uint32_t G = exl3EmbedGroups_; // 8
  const uint32_t K = exl3EmbedK_;      // 6
  const uint32_t groupWords = exl3EmbedRowWords_ / G; // 1 + 16*K = 97
  const uint32_t streamWords = groupWords - 1u;       // 96
  const uint32_t mask = (1u << K) - 1u;
  const uint16_t *rowBase = exl3EmbedTrellis_ + uint64_t(token) * exl3EmbedRowWords_;

  for (uint32_t g = 0; g < G; ++g) {
    const uint16_t *gp = rowBase + uint64_t(g) * groupWords;
    const float scale = f16_to_f32(gp[0]);
    const uint16_t *st = gp + 1;
    uint32_t syms[256];
    for (uint32_t i = 0; i < 256u; ++i) {
      uint32_t bit = i * K;
      uint32_t wi = bit >> 4u;
      uint32_t w = uint32_t(st[wi]) | (uint32_t(st[(wi + 1u == streamWords) ? 0u : (wi + 1u)]) << 16u);
      syms[i] = (w >> (bit & 15u)) & mask;
    }
    float vals[256];
    const uint32_t steps = (15u + K) / K;
    for (uint32_t i = 0; i < 256u; ++i) {
      uint32_t state = 0;
      for (uint32_t j = 0; j < steps; ++j)
        state |= syms[(i - j) & 255u] << (j * K);
      vals[i] = lut[state & 0xFFFFu] * scale;
    }
    fwht_inplace(vals, 256u);
    const float *sg = &exl3EmbedSigns_[size_t(g) * 256u];
    float *out = dst + size_t(g) * 256u;
    for (uint32_t i = 0; i < 256u; ++i) out[i] = vals[i] * sg[i];
  }
  return true;
}

void Checkpoint::release_owned(const std::vector<std::string> &names, const void *keep) {
  std::map<const uint8_t *, std::vector<uint8_t> *> byPtr;
  for (auto &b : owned_)
    if (!b.empty()) byPtr[b.data()] = &b;
  size_t freed = 0;
  for (const auto &n : names) {
    auto it = direct_.find(n);
    if (it == direct_.end() || !it->second.data || it->second.data == keep) continue;
    auto ob = byPtr.find(it->second.data);
    if (ob == byPtr.end()) continue;
    freed += ob->second->size();
    std::vector<uint8_t>().swap(*ob->second);
    byPtr.erase(ob);
    it->second.data = nullptr;
  }
  if (freed) std::fprintf(stderr, "exl3: released %.0f MiB of host tensor copies after upload\n", double(freed) / 1048576.0);
}

void Checkpoint::release_exl3_page_cache() const {
  if (!isExl3_) return;
  const uint8_t *embBeg = reinterpret_cast<const uint8_t *>(exl3EmbedTrellis_);
  const size_t embLen = embBeg ? size_t(config_.vocab) * exl3EmbedRowWords_ * sizeof(uint16_t) : 0;
  for (const auto &sh : shards_) {
    if (sh.fd < 0 || !sh.base || sh.size == 0) continue;
    if (embBeg && embBeg >= sh.base && embBeg < sh.base + sh.size) {
      size_t pre = size_t(embBeg - sh.base);
      size_t postOff = pre + embLen;
      if (pre > 0) posix_fadvise(sh.fd, 0, off_t(pre), POSIX_FADV_DONTNEED);
      if (postOff < sh.size) posix_fadvise(sh.fd, off_t(postOff), off_t(sh.size - postOff), POSIX_FADV_DONTNEED);
    } else {
      posix_fadvise(sh.fd, 0, off_t(sh.size), POSIX_FADV_DONTNEED);
    }
  }
}

void Checkpoint::decode_exl3_head_shortlist(const std::vector<uint32_t> &ids,
                                            std::vector<uint8_t> &outSq4,
                                            std::vector<uint16_t> &outScaleBf16) const {
  const Weight &hw = weight("text.output_head");
  const uint32_t K = uint32_t(hw.k);
  const uint32_t N = uint32_t(hw.n);
  const uint32_t bits = hw.exl3Bits;
  const uint32_t words = bits * 8u;
  const uint32_t KT = K / 16u, NT = N / 16u;
  const uint32_t blocks = K / 32u;
  const uint32_t rowBytes = blocks * 17u; // SQ4-G8A1S1: 16 code bytes + 1 state byte per 32 weights

  Bytes trB = tensor(hw.core);
  Bytes suhB = tensor(hw.suh);
  Bytes svhB = tensor(hw.svh);
  const uint32_t *u32 = reinterpret_cast<const uint32_t *>(trB.data);
  const uint16_t *suh16 = reinterpret_cast<const uint16_t *>(suhB.data);
  const uint16_t *svh16 = reinterpret_cast<const uint16_t *>(svhB.data);
  std::vector<float> suh(K), svh(N);
  for (uint32_t k = 0; k < K; ++k) suh[k] = f16_to_f32(suh16[k]);
  for (uint32_t n = 0; n < N; ++n) svh[n] = f16_to_f32(svh16[n]);

  // Group requested ids by 128-row H128 output block so we only decode blocks actually needed!
  std::map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> byBlk;
  for (uint32_t r = 0; r < uint32_t(ids.size()); ++r) {
    uint32_t id = ids[r];
    byBlk[id >> 7u].push_back({r, id & 127u});
  }
  std::vector<uint32_t> blkList;
  blkList.reserve(byBlk.size());
  for (auto &[b, _] : byBlk) blkList.push_back(b);

  uint32_t i0Tab[256], i1Tab[256], s0Tab[256], kTab[256], nTab[256];
  for (uint32_t t = 0; t < 256u; ++t) {
    uint32_t b0 = (t + 257u) * bits - 16u;
    uint32_t b1 = b0 + 16u;
    i0Tab[t] = (b0 >> 5) % words;
    i1Tab[t] = ((b1 - 1u) >> 5) % words;
    s0Tab[t] = (0u - b1) & 31u;
    uint32_t lane = t >> 3, j = t & 7;
    uint32_t m = lane & 3, col0 = lane >> 2;
    nTab[t] = col0 + ((j >> 2) * 8u);
    kTab[t] = (m * 2u) + (j & 1u) + (((j >> 1) & 1u) * 8u);
  }

  outSq4.resize(ids.size() * rowBytes);
  outScaleBf16.resize(ids.size());
  const auto &lut = mul1_lut();

  std::atomic<size_t> nextIdx{0};
  unsigned nTh = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> threads;
  for (unsigned ti = 0; ti < nTh; ++ti) {
    threads.emplace_back([&]() {
      std::vector<float> blkKN(size_t(K) * 128u);
      std::vector<float> rowBuf(K);
      while (true) {
        size_t idx = nextIdx.fetch_add(1);
        if (idx >= blkList.size()) break;
        uint32_t blk = blkList[idx];
        uint32_t nt0 = blk * 8u;
        for (uint32_t kt = 0; kt < KT; ++kt) {
          for (uint32_t ni = 0; ni < 8u; ++ni) {
            const uint32_t *ptr = u32 + (size_t(kt) * NT + nt0 + ni) * words;
            for (uint32_t t = 0; t < 256u; ++t) {
              uint64_t merged = (uint64_t(ptr[i0Tab[t]]) << 32) | uint64_t(ptr[i1Tab[t]]);
              uint32_t s = uint32_t((merged >> s0Tab[t]) & 0xFFFFu);
              blkKN[size_t(kt * 16u + kTab[t]) * 128u + (ni * 16u + nTab[t])] = lut[s];
            }
          }
        }
        // Right H128 along the 128 output cols + svh
        const float *svBlk = &svh[size_t(blk) * 128u];
        for (uint32_t k = 0; k < K; ++k) {
          float *r = &blkKN[size_t(k) * 128u];
          fwht_inplace(r, 128u);
          for (uint32_t c = 0; c < 128u; ++c) r[c] *= svBlk[c];
        }
        // Extract only the requested rows inside this 128-row block
        for (auto [dstRow, locCol] : byBlk.at(blk)) {
          for (uint32_t k = 0; k < K; ++k) rowBuf[k] = blkKN[size_t(k) * 128u + locCol];
          for (uint32_t k0 = 0; k0 < K; k0 += 128u) fwht_inplace(&rowBuf[k0], 128u);
          float amax = 0.0f;
          for (uint32_t k = 0; k < K; ++k) {
            rowBuf[k] *= suh[k];
            amax = std::max(amax, std::fabs(rowBuf[k]));
          }
          float sc = (amax > 0.0f) ? (amax / 30.0f) : 1.0f;
          uint16_t sb = f32_to_bf16(sc);
          outScaleBf16[dstRow] = sb;
          float inv = (bf16_to_f32(sb) > 0.0f) ? (1.0f / bf16_to_f32(sb)) : 0.0f;
          uint8_t *d = &outSq4[size_t(dstRow) * rowBytes];
          for (uint32_t b = 0; b < blocks; ++b) {
            uint8_t *bp = d + size_t(b) * 17u;
            uint8_t states = 0u;
            for (uint32_t g = 0; g < 4u; ++g) {
              const float *gp = &rowBuf[size_t(b) * 32u + g * 8u];
              float y[8];
              for (uint32_t j = 0; j < 8u; ++j) y[j] = gp[j] * inv;
              uint32_t bestSt = 0u;
              float bestErr = 1e30f;
              int bestQ[8];
              for (uint32_t st = 0; st < 4u; ++st) {
                const float step = (st >= 2u) ? 4.0f : 2.0f;
                const float invStep = (st >= 2u) ? 0.25f : 0.5f;
                const float off = (st & 1u) ? ((st >= 2u) ? 2.0f : 1.0f) : 0.0f;
                float err = 0.0f;
                int qtmp[8];
                for (uint32_t j = 0; j < 8u; ++j) {
                  int q = std::clamp(int(std::lrintf((y[j] - off) * invStep)), -8, 7);
                  qtmp[j] = q;
                  float diff = y[j] - (float(q) * step + off);
                  err += diff * diff;
                }
                if (err < bestErr) {
                  bestErr = err;
                  bestSt = st;
                  for (uint32_t j = 0; j < 8u; ++j) bestQ[j] = qtmp[j];
                }
              }
              states |= uint8_t(bestSt << (2u * g));
              for (uint32_t j = 0; j < 4u; ++j) {
                uint8_t lo = uint8_t(bestQ[2u * j] & 0xF);
                uint8_t hi = uint8_t(bestQ[2u * j + 1u] & 0xF);
                bp[g * 4u + j] = lo | uint8_t(hi << 4u);
              }
            }
            bp[16] = states;
          }
        }
      }
    });
  }
  for (auto &th : threads) th.join();
}

void Checkpoint::load_exl3_dir(const std::filesystem::path &dir) {
  auto tStart = std::chrono::steady_clock::now();
  isExl3_ = true;

  const auto cfgPath = dir / "config.json";
  const auto idxPath = dir / "model.safetensors.index.json";
  if (!std::filesystem::exists(cfgPath) || !std::filesystem::exists(idxPath))
    throw Error("EXL3 directory missing config.json or model.safetensors.index.json: " + dir.string());

  json cfg = json::parse(std::ifstream(cfgPath));
  const json &tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
  Config &k = config_;
  k.modelType = tc.value("model_type", "qwen4_moe_text");
  if (k.modelType != "qwen4_moe_text")
    throw Error("EXL3 loader currently supports qwen4_moe_text (got " + k.modelType + ")");

  k.hidden = tc["hidden_size"];
  k.layers = tc["num_hidden_layers"];
  k.heads = tc["num_attention_heads"];
  k.kvHeads = tc["num_key_value_heads"];
  k.headDim = tc["head_dim"];
  k.experts = tc["num_experts"];
  k.topK = tc["num_experts_per_tok"];
  k.expertFf = tc["moe_intermediate_size"];
  k.sharedFf = tc["shared_expert_intermediate_size"];
  k.vocab = tc["vocab_size"];
  k.eps = tc["rms_norm_eps"].get<float>();
  k.rotaryDim = uint32_t(k.headDim * tc["rope_parameters"]["partial_rotary_factor"].get<double>());
  k.ropeTheta = tc["rope_parameters"]["rope_theta"].get<float>();
  k.linKeyHeads = tc["linear_num_key_heads"];
  k.linValueHeads = tc["linear_num_value_heads"];
  k.linKeyDim = tc["linear_key_head_dim"];
  k.linValueDim = tc["linear_value_head_dim"];
  k.convKernel = tc["linear_conv_kernel_dim"];
  k.hcCount = tc["hc_count"];
  k.hcLowrank = tc["hc_lowrank"];
  k.indexerHeads = tc["indexer_n_heads"];
  k.indexerHeadDim = tc["indexer_head_dim"];
  k.indexerBudget = tc["indexer_budget"];
  k.indexerPool = tc["indexer_compress_ratio"];
  for (auto &lt : tc["layer_types"]) k.fullAttention.push_back(lt == "full_attention");

  // Qwen4 PLE hash parameters (ple_layer_ids is 1-indexed in HF config -> 0-indexed layer 1)
  if (tc.contains("ple_layer_ids") && !tc["ple_layer_ids"].empty()) {
    for (auto &lid : tc["ple_layer_ids"]) k.pleLayers.push_back(lid.get<uint32_t>() - 1u);
    k.pleNgramSize = tc.value("ngram_size", 3u);
    k.pleHeadsPerNgram = tc.value("heads_per_ngram", 8u);
    k.pleHeadDim = 128u;
    k.pleConvKernel = tc.value("ple_conv_kernel_size", 4u);
    k.pleEosTokenId = tc.value("eos_token_id", 248044);
    k.pleMultipliers = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    k.pleHeadOffsets = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
    k.pleHeadVocabSizes = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                           10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
  }

  // Open & mmap all safetensors shards (skipping ngram_embedding.safetensors if absent)
  json idx = json::parse(std::ifstream(idxPath));
  std::set<std::string> shardFiles;
  for (auto &[tname, fname] : idx["weight_map"].items()) {
    std::string fn = fname.get<std::string>();
    if (fn == "ngram_embedding.safetensors") continue;
    shardFiles.insert(fn);
  }
  // Pick up standalone mtp*.safetensors shards (e.g. mtp4.safetensors / mtp3.safetensors
  // when updated MTP weights are split out without rewriting model.safetensors.index.json).
  for (const auto &ent : std::filesystem::directory_iterator(dir)) {
    if (!ent.is_regular_file()) continue;
    std::string fn = ent.path().filename().string();
    if (fn.rfind("mtp", 0) == 0 && fn.size() > 12 &&
        fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
      shardFiles.insert(fn);
    }
  }

  StStore st;
  size_ = 0;
  for (const auto &fn : shardFiles) {
    auto p = dir / fn;
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) throw Error("EXL3 cannot open shard " + p.string());
    struct stat sb {};
    fstat(fd, &sb);
    std::size_t sz = std::size_t(sb.st_size);
    void *m = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
      ::close(fd);
      throw Error("EXL3 mmap failed for " + p.string());
    }
    const uint8_t *base = static_cast<const uint8_t *>(m);
    shards_.push_back({fd, base, sz});
    size_ += sz;

    uint64_t hdrLen = 0;
    std::memcpy(&hdrLen, base, 8);
    json hdr = json::parse(base + 8, base + 8 + hdrLen);
    const uint8_t *dataBase = base + 8 + hdrLen;
    for (auto &[name, info] : hdr.items()) {
      if (name == "__metadata__") continue;
      uint64_t o0 = info["data_offsets"][0], o1 = info["data_offsets"][1];
      StTensor t;
      t.data = dataBase + o0;
      t.size = std::size_t(o1 - o0);
      t.dtype = info["dtype"].get<std::string>();
      for (auto &d : info["shape"]) t.shape.push_back(d.get<uint64_t>());
      st.tensors[name] = std::move(t);
    }
  }

  // Thread-safe helpers for storing owned CPU-decoded buffers and Weight records
  std::mutex mu;
  auto store_owned = [&](const std::string &name, std::vector<uint8_t> &&buf) {
    std::lock_guard<std::mutex> lk(mu);
    owned_.push_back(std::move(buf));
    const auto &b = owned_.back();
    direct_[name] = {b.data(), b.size()};
  };
  auto reg_i8 = [&](const std::string &name, const float *W, uint32_t N, uint32_t K) {
    std::vector<uint8_t> c, s;
    quantize_i8_channel(W, N, K, c, s);
    store_owned(name + ".weight", std::move(c));
    store_owned(name + ".scale_out", std::move(s));
    std::lock_guard<std::mutex> lk(mu);
    Weight w;
    w.name = name;
    w.codec = Codec::I8;
    w.n = N;
    w.k = K;
    w.core = name + ".weight";
    w.outputScale = name + ".scale_out";
    weights_[name] = std::move(w);
  };
  const char *dqEnv = std::getenv("ENGINE_DENSE_SQ");
  const uint32_t dqBits = dqEnv ? uint32_t(std::atoi(dqEnv)) : 0u;
  if (dqBits && dqBits != 4u && dqBits != 5u) throw Error("ENGINE_DENSE_SQ must be 4 or 5");
  if (dqBits) std::fprintf(stderr, "exl3: decode-only rotated SQ%u copies for gdn/attention projections and the shared expert\n", dqBits);
  auto reg_dq = [&](const std::string &name, const float *W, uint32_t N, uint32_t K) {
    if (!dqBits || K % 512u) return;
    std::vector<float> sg = dq_signs(K, std::hash<std::string>{}(name));
    std::vector<uint8_t> c, s, sb(size_t(K) * 2);
    quantize_sq_rot(W, N, K, dqBits, sg, c, s);
    auto *p16 = reinterpret_cast<uint16_t *>(sb.data());
    for (uint32_t k = 0; k < K; ++k) p16[k] = f32_to_bf16(sg[k]);
    store_owned(name + ".dq", std::move(c));
    store_owned(name + ".dq_scale", std::move(s));
    store_owned(name + ".dq_signs", std::move(sb));
    std::lock_guard<std::mutex> lk(mu);
    Weight &w = weights_.at(name);
    w.dq = name + ".dq";
    w.dqScale = name + ".dq_scale";
    w.dqSigns = name + ".dq_signs";
    w.dqBits = dqBits;
  };
  auto reg_dense = [&](const std::string &name, const float *W, uint32_t N, uint32_t K) {
    if (!dqBits || K % 512u) {
      reg_i8(name, W, N, K);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      Weight w;
      w.name = name;
      w.codec = Codec::I8; // logical codec; storage is the rotated SQ copy only
      w.n = N;
      w.k = K;
      weights_[name] = std::move(w);
    }
    reg_dq(name, W, N, K);
  };
  auto reg_bf16 = [&](const std::string &name, const std::vector<float> &vals, uint32_t N, uint32_t K) {
    std::vector<uint8_t> buf(vals.size() * 2);
    auto *p = reinterpret_cast<uint16_t *>(buf.data());
    for (size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_bf16(vals[i]);
    store_owned(name, std::move(buf));
    std::lock_guard<std::mutex> lk(mu);
    Weight w;
    w.name = name;
    w.codec = Codec::BF16;
    w.n = N;
    w.k = K;
    w.core = name;
    weights_[name] = std::move(w);
  };
  auto reg_f32 = [&](const std::string &name, const std::vector<float> &vals, uint32_t N, uint32_t K) {
    std::vector<uint8_t> buf(vals.size() * 4);
    std::memcpy(buf.data(), vals.data(), buf.size());
    store_owned(name, std::move(buf));
    std::lock_guard<std::mutex> lk(mu);
    Weight w;
    w.name = name;
    w.codec = Codec::F32;
    w.n = N;
    w.k = K;
    w.core = name;
    weights_[name] = std::move(w);
  };
  auto add_one = [](std::vector<float> v) {
    for (float &x : v) x += 1.0f;
    return v;
  };

  // 1. Token embeddings (mmap'd EXL3 ngram_codec, decoded on-the-fly per token)
  {
    const auto &et = st.at("model.language_model.embed_tokens.trellis");
    const auto &es = st.at("model.language_model.embed_tokens.signs");
    exl3EmbedTrellis_ = reinterpret_cast<const uint16_t *>(et.data);
    exl3EmbedRowWords_ = uint32_t(et.shape[1]);
    exl3EmbedGroups_ = uint32_t(es.shape[0]);
    exl3EmbedK_ = (exl3EmbedRowWords_ / exl3EmbedGroups_ - 1u) / 16u;
    exl3EmbedSigns_ = st.read_f32("model.language_model.embed_tokens.signs");
    Weight w;
    w.name = "text.token_embedding";
    w.codec = Codec::EXL3;
    w.n = k.vocab;
    w.k = k.hidden;
    weights_["text.token_embedding"] = std::move(w);
  }

  // 2. Output head (native EXL3 trellis, zero-copy mmap!)
  {
    const auto &tr = st.at("lm_head.trellis");
    const auto &su = st.at("lm_head.suh");
    const auto &sv = st.at("lm_head.svh");
    direct_["text.output_head.trellis"] = {tr.data, tr.size};
    direct_["text.output_head.suh"] = {su.data, su.size};
    direct_["text.output_head.svh"] = {sv.data, sv.size};
    Weight w;
    w.name = "text.output_head";
    w.codec = Codec::EXL3;
    w.n = k.vocab;
    w.k = k.hidden;
    w.exl3Bits = uint32_t(tr.shape[2] / 16u);
    w.core = "text.output_head.trellis";
    w.suh = "text.output_head.suh";
    w.svh = "text.output_head.svh";
    weights_["text.output_head"] = std::move(w);
  }

  // 3. Register zero-copy native EXL3 MoE expert stacks (gate, up, down) for all trunk + MTP layers
  hasMtp_ = st.has("mtp.fc_embedding.trellis") && st.has("mtp.layers.0.self_attn.q_proj.trellis");
  const uint32_t totalLayers = k.layers + (hasMtp_ ? 1u : 0u);

  auto reg_exl3_experts = [&](const std::string &hfPrefix, const std::string &shPrefix) {
    struct Spec { const char *hfName; const char *shName; uint32_t N; uint32_t K; };
    Spec specs[] = {
        {"gate_proj", "moe.experts.0.gate", k.expertFf, k.hidden},
        {"up_proj",   "moe.experts.0.up",   k.expertFf, k.hidden},
        {"down_proj", "moe.experts.0.down", k.hidden,   k.expertFf},
    };
    for (const auto &sp : specs) {
      std::string wname = shPrefix + sp.shName;
      std::vector<Bytes> trVec, suhVec, svhVec;
      trVec.reserve(k.experts);
      suhVec.reserve(k.experts);
      svhVec.reserve(k.experts);
      uint32_t bits = 0;
      for (uint32_t e = 0; e < k.experts; ++e) {
        std::string ep = hfPrefix + "mlp.experts." + std::to_string(e) + "." + sp.hfName;
        const auto &tr = st.at(ep + ".trellis");
        const auto &su = st.at(ep + ".suh");
        const auto &sv = st.at(ep + ".svh");
        if (e == 0) bits = uint32_t(tr.shape[2] / 16u);
        // Ported from Keoian/shifter-windows-radeon-5500m@52dbf9c (2026-12-13):
        // the expert kernels decode 3, 4 or 5 bits a weight, one width per
        // tensor. A fractional rate (3.5 bpw is 56 trellis bits a tile of 16)
        // or a mixed tensor would be read as something else: refuse it.
        if (tr.shape[2] % 16u != 0 || uint32_t(tr.shape[2] / 16u) != bits || bits < 3u || bits > 5u)
          throw Error("EXL3 expert " + ep + " is " + std::to_string(double(tr.shape[2]) / 16.0) +
                      " bits a weight; this engine reads 3, 4 or 5 (one width per projection)");
        trVec.push_back({tr.data, tr.size});
        suhVec.push_back({su.data, su.size});
        svhVec.push_back({sv.data, sv.size});
      }
      scatter_[wname + ".trellis"] = std::move(trVec);
      scatter_[wname + ".suh"] = std::move(suhVec);
      scatter_[wname + ".svh"] = std::move(svhVec);
      Weight w;
      w.name = wname;
      w.codec = Codec::EXL3;
      w.n = uint64_t(k.experts) * sp.N;
      w.k = sp.K;
      w.exl3Bits = bits;
      w.core = wname + ".trellis";
      w.suh = wname + ".suh";
      w.svh = wname + ".svh";
      weights_[wname] = std::move(w);
    }
  };

  for (uint32_t L = 0; L < totalLayers; ++L) {
    bool isMtp = (L >= k.layers);
    std::string hfP = isMtp ? "mtp.layers.0." : ("model.language_model.layers." + std::to_string(L) + ".");
    std::string shP = isMtp ? "mtp.layers.0." : ("text.layers." + std::to_string(L) + ".");
    reg_exl3_experts(hfP, shP);
  }

  // 4. Decode all dense projections + HC + PLE + MTP dense in parallel across CPU threads!
  // Build per-layer work items: item L in [0..totalLayers-1] + item totalLayers for top-level/MTP head.
  const uint32_t H = k.hidden, HCD = k.hcCount * H, LR = k.hcLowrank;
  std::atomic<uint32_t> nextJob{0};
  const uint32_t nJobs = totalLayers + 1u;
  unsigned nTh = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> workers;
  std::exception_ptr errPtr;
  std::mutex errMu;

  for (unsigned ti = 0; ti < nTh; ++ti) {
    workers.emplace_back([&]() {
      try {
        while (true) {
          uint32_t job = nextJob.fetch_add(1);
          if (job >= nJobs) break;

          if (job == totalLayers) {
            // Top-level text.hc_head + MTP top-level (eh_proj, norms, mtp.hc_head)
            reg_f32("text.hc_head.norm", add_one(st.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight")), 1, HCD);
            auto hd = st.read_f32("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
            reg_i8("text.hc_head.down", hd.data(), LR, HCD);
            auto hu = st.read_f32("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
            reg_i8("text.hc_head.up", hu.data(), HCD, LR);

            if (hasMtp_) {
              reg_f32("mtp.embedding_norm", add_one(st.read_f32("mtp.pre_fc_norm_embedding.weight")), 1, H);
              reg_f32("mtp.hidden_norm", add_one(st.read_f32("mtp.pre_fc_norm_hidden.weight")), 1, HCD);
              reg_f32("mtp.hc_head.norm", add_one(st.read_f32("mtp.hyper_connection_mixer.hc_norm.weight")), 1, HCD);
              auto mhd = st.read_f32("mtp.hyper_connection_mixer.input_mix_weight_down.weight");
              reg_i8("mtp.hc_head.down", mhd.data(), LR, HCD);
              auto mhu = st.read_f32("mtp.hyper_connection_mixer.input_mix_weight_up.weight");
              reg_i8("mtp.hc_head.up", mhu.data(), HCD, LR);
              // mtp.input_projection [H, 2H] = horizontal concat [fc_embedding | fc_hidden]
              uint32_t ne = 0, ke = 0, nh = 0, kh = 0;
              auto fe = decode_exl3_matrix(st, "mtp.fc_embedding", ne, ke);
              auto fh = decode_exl3_matrix(st, "mtp.fc_hidden", nh, kh);
              std::vector<float> cat(size_t(H) * 2u * H);
              for (uint32_t r = 0; r < H; ++r) {
                std::memcpy(&cat[size_t(r) * 2u * H], &fe[size_t(r) * H], H * sizeof(float));
                std::memcpy(&cat[size_t(r) * 2u * H + H], &fh[size_t(r) * H], H * sizeof(float));
              }
              reg_i8("mtp.input_projection", cat.data(), H, 2u * H);
            }
            continue;
          }

          const uint32_t L = job;
          const bool isMtp = (L >= k.layers);
          const bool isFullAttn = isMtp || k.fullAttention[L];
          const std::string hfP = isMtp ? "mtp.layers.0." : ("model.language_model.layers." + std::to_string(L) + ".");
          const std::string shP = isMtp ? "mtp.layers.0." : ("text.layers." + std::to_string(L) + ".");

          // A. Hyper-Connections (attn + ffn): norm (+1), down_inject [260, 8192], up [8192, 256]
          for (auto [hfHc, shHc] : std::vector<std::pair<const char *, const char *>>{
                   {"attn_hyper_connection", "hc_attn"}, {"mlp_hyper_connection", "hc_ffn"}}) {
            std::string hp = hfP + hfHc + ".";
            std::string sp = shP + shHc + ".";
            reg_f32(sp + "norm", add_one(st.read_f32(hp + "hc_norm.weight")), 1, HCD);
            auto dn = st.read_f32(hp + "input_mix_weight_down.weight");
            auto inj = st.read_f32(hp + "block_inject_weight.weight");
            dn.insert(dn.end(), inj.begin(), inj.end());
            reg_i8(sp + "down_inject", dn.data(), LR + k.hcCount, HCD);
            auto up = st.read_f32(hp + "input_mix_weight_up.weight");
            reg_i8(sp + "up", up.data(), HCD, LR);
          }

          // B. Router [257, H] BF16 + Shared Expert (gate+up [1024, H], down [H, 512])
          {
            auto rt = st.read_f32(hfP + "mlp.gate.weight");
            auto sg = st.read_f32(hfP + "mlp.shared_expert_gate.weight");
            rt.insert(rt.end(), sg.begin(), sg.end());
            reg_bf16(shP + "moe.router", rt, k.experts + 1u, H);

            uint32_t n1 = 0, k1 = 0, n2 = 0, k2 = 0;
            auto wg = decode_exl3_matrix(st, hfP + "mlp.shared_expert.gate_proj", n1, k1);
            auto wu = decode_exl3_matrix(st, hfP + "mlp.shared_expert.up_proj", n2, k2);
            wg.insert(wg.end(), wu.begin(), wu.end());
            reg_i8(shP + "moe.shared.gate", wg.data(), n1 + n2, k1);
            reg_dq(shP + "moe.shared.gate", wg.data(), n1 + n2, k1);  // decode-only SQ copy; prefill/verify keep INT8

            auto wd = decode_exl3_matrix(st, hfP + "mlp.shared_expert.down_proj", n1, k1);
            reg_i8(shP + "moe.shared.down", wd.data(), n1, k1);
            reg_dq(shP + "moe.shared.down", wd.data(), n1, k1);
          }

          // C. PLE (layer 1)
          if (!isMtp && std::find(k.pleLayers.begin(), k.pleLayers.end(), L) != k.pleLayers.end()) {
            auto pk = st.read_f32(hfP + "ple.key_proj.weight");
            reg_i8(shP + "ple.key", pk.data(), HCD, H);
            auto pv = st.read_f32(hfP + "ple.value_proj.weight");
            reg_i8(shP + "ple.value", pv.data(), H, H);
            reg_f32(shP + "ple.norm_key", add_one(st.read_f32(hfP + "ple.norm_key.weight")), 1, HCD);
            reg_f32(shP + "ple.norm_query", add_one(st.read_f32(hfP + "ple.norm_query.weight")), 1, HCD);
            reg_f32(shP + "ple.norm_conv", add_one(st.read_f32(hfP + "ple.norm_conv.weight")), 1, HCD);
            auto rawC = st.read_f32(hfP + "ple.conv1d.weight"); // [8192, 1, 4]
            std::vector<float> trC(4u * HCD);
            for (uint32_t c = 0; c < HCD; ++c)
              for (uint32_t t = 0; t < 4u; ++t)
                trC[size_t(t) * HCD + c] = rawC[size_t(c) * 4u + t];
            reg_f32(shP + "ple.conv1d", trC, 4u, HCD);
          }

          // D. GDN or QSA Attention
          if (!isFullAttn) {
            uint32_t n1 = 0, k1 = 0, n2 = 0, k2 = 0;
            auto wqkv = decode_exl3_matrix(st, hfP + "linear_attn.in_proj_qkv", n1, k1); // [8192, 2048]
            auto wz = decode_exl3_matrix(st, hfP + "linear_attn.in_proj_z", n2, k2);     // [4096, 2048]
            perm32_rows(&wqkv[size_t(4096u) * H], 128u, H); // V part
            perm32_rows(wz.data(), 128u, H);                // Z part
            wqkv.insert(wqkv.end(), wz.begin(), wz.end());
            reg_dense(shP + "gdn.query", wqkv.data(), n1 + n2, H);

            auto wo = decode_exl3_matrix(st, hfP + "linear_attn.out_proj", n1, k1); // [2048, 4096]
            perm32_cols(wo.data(), n1, 128u);
            reg_dense(shP + "gdn.output", wo.data(), n1, k1);

            auto pa = st.read_f32(hfP + "linear_attn.in_proj_a.weight");
            auto pb = st.read_f32(hfP + "linear_attn.in_proj_b.weight");
            perm32_rows(pa.data(), 1u, H);
            perm32_rows(pb.data(), 1u, H);
            pa.insert(pa.end(), pb.begin(), pb.end());
            reg_bf16(shP + "gdn.a_projection", pa, 64u, H);

            auto alog = st.read_f32(hfP + "linear_attn.A_log");
            perm32_rows(alog.data(), 1u, 1u);
            reg_f32(shP + "gdn.a_log", alog, 1u, 32u);

            auto dtb = st.read_f32(hfP + "linear_attn.dt_bias");
            perm32_rows(dtb.data(), 1u, 1u);
            reg_f32(shP + "gdn.dt_bias", dtb, 1u, 32u);

            auto rawConv = st.read_f32(hfP + "linear_attn.conv1d.weight"); // [8192, 1, 4]
            perm32_rows(&rawConv[size_t(4096u) * 4u], 128u, 4u);
            std::vector<float> trConv(4u * 8192u);
            for (uint32_t c = 0; c < 8192u; ++c)
              for (uint32_t t = 0; t < 4u; ++t)
                trConv[size_t(t) * 8192u + c] = rawConv[size_t(c) * 4u + t];
            reg_bf16(shP + "gdn.convolution", trConv, 4u, 8192u);

            // linear_attn.norm is plain gamma (no +1)
            reg_bf16(shP + "gdn.norm", st.read_f32(hfP + "linear_attn.norm.weight"), 1u, 128u);
          } else {
            uint32_t nq = 0, kq = 0, nk = 0, kk = 0, nv = 0, kv = 0, no = 0, ko = 0;
            auto wq = decode_exl3_matrix(st, hfP + "self_attn.q_proj", nq, kq);
            auto wk = decode_exl3_matrix(st, hfP + "self_attn.k_proj", nk, kk);
            auto wv = decode_exl3_matrix(st, hfP + "self_attn.v_proj", nv, kv);
            const uint32_t qRows = k.heads * k.headDim;
            const uint32_t kvRows = k.kvHeads * k.headDim;
            std::vector<float> qkvg(size_t(2u * qRows + 2u * kvRows) * H);
            // Repack interleaved [q_h, gate_h] -> [q, k, gate, v] for attn_prep.comp
            for (uint32_t h = 0; h < k.heads; ++h) {
              std::memcpy(&qkvg[size_t(h * k.headDim) * H],
                          &wq[size_t(h * 2u * k.headDim) * H], size_t(k.headDim) * H * sizeof(float));
              std::memcpy(&qkvg[size_t(qRows + kvRows + h * k.headDim) * H],
                          &wq[size_t((h * 2u + 1u) * k.headDim) * H], size_t(k.headDim) * H * sizeof(float));
            }
            std::memcpy(&qkvg[size_t(qRows) * H], wk.data(), size_t(kvRows) * H * sizeof(float));
            std::memcpy(&qkvg[size_t(2u * qRows + kvRows) * H], wv.data(), size_t(kvRows) * H * sizeof(float));
            reg_dense(shP + "attention.query", qkvg.data(), 2u * qRows + 2u * kvRows, H);

            auto wo = decode_exl3_matrix(st, hfP + "self_attn.o_proj", no, ko);
            reg_dense(shP + "attention.output", wo.data(), no, ko);

            // attn_prep.comp adds +1.0 to query_norm / key_norm -> store HF weights directly!
            reg_bf16(shP + "attention.query_norm", st.read_f32(hfP + "self_attn.q_norm.weight"), 1u, k.headDim);
            reg_bf16(shP + "attention.key_norm", st.read_f32(hfP + "self_attn.k_norm.weight"), 1u, k.headDim);

            uint32_t niq = 0, kiq = 0;
            auto wiqk = decode_exl3_matrix(st, hfP + "self_attn.indexer.index_qk_proj", niq, kiq);
            reg_bf16(shP + "indexer.qk_proj", wiqk, niq, kiq);
            reg_f32(shP + "indexer.q_norm", add_one(st.read_f32(hfP + "self_attn.indexer.q_layernorm.weight")), 1u, 128u);
            reg_f32(shP + "indexer.k_norm", add_one(st.read_f32(hfP + "self_attn.indexer.k_layernorm.weight")), 1u, 128u);
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> lk(errMu);
        if (!errPtr) errPtr = std::current_exception();
      }
    });
  }
  for (auto &th : workers) th.join();
  if (errPtr) std::rethrow_exception(errPtr);

  // Build MTP proposal shortlist (include high-frequency markdown fence 71093 + BPE merge IDs 0..131071)
  if (hasMtp_) {
    mtpProposal_.clear();
    mtpProposal_.reserve(std::min<uint32_t>(131072u, k.vocab));
    if (71093u < k.vocab) mtpProposal_.push_back(71093u);
    for (uint32_t i = 0; i < std::min<uint32_t>(131072u, k.vocab); ++i)
      if (i != 71093u) mtpProposal_.push_back(i);
  }

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  std::fprintf(stderr, "exl3: loaded %s (%u layers%s, experts=%ubpw, head=%ubpw) in %.2f s\n",
               dir.filename().c_str(), k.layers, hasMtp_ ? " + MTP" : "",
               weights_.at("text.layers.0.moe.experts.0.gate").exl3Bits,
               weights_.at("text.output_head").exl3Bits, sec);
}

} // namespace sq
