// Per-Layer N-gram Embedding (PLE / Engram) row hash oracle + SSD-backed GGUF reader.
// Hash algorithm directly mirrors qwen-780m/native/ple-hash.hpp (exact llama.cpp qwen4exp spec).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ple {

inline constexpr int32_t missing_token = -1;
inline constexpr int32_t max_ngram_size = 8;
inline constexpr int32_t max_heads = 64;

struct Params {
  int32_t ngramSize = 3;
  int32_t headsPerNgram = 8;
  std::vector<uint64_t> multipliers;
  std::vector<int64_t> headVocabSizes;
  std::vector<int64_t> headOffsets;
  int32_t eosToken = 248044;
  uint32_t headDim = 128;

  int32_t head_count() const noexcept {
    if (ngramSize < 2 || headsPerNgram < 1) return 0;
    int64_t n = int64_t(ngramSize - 1) * headsPerNgram;
    return n > max_heads ? 0 : int32_t(n);
  }
};

inline bool compute_rows(const Params &p, int32_t current,
                         const int32_t *previousOldestFirst,
                         int32_t *rows) noexcept {
  if (p.ngramSize < 2 || p.ngramSize > max_ngram_size || p.headsPerNgram < 1)
    return false;
  const int32_t nHeads = p.head_count();
  if (nHeads < 1 || int32_t(p.multipliers.size()) < p.ngramSize ||
      int32_t(p.headVocabSizes.size()) < nHeads ||
      int32_t(p.headOffsets.size()) < nHeads || !rows || !previousOldestFirst)
    return false;
  if (current < 0 || p.eosToken < 0) return false;

  const int32_t nPrev = p.ngramSize - 1;
  int32_t window[max_ngram_size] = {};
  window[0] = current;
  bool cut = false;
  for (int32_t s = 1; s < p.ngramSize; ++s) {
    const int32_t t = cut ? missing_token : previousOldestFirst[nPrev - s];
    if (t < 0 || t == p.eosToken) {
      cut = true;
      window[s] = p.eosToken;
    } else {
      window[s] = t;
    }
  }

  for (int32_t gram = 2; gram <= p.ngramSize; ++gram) {
    uint64_t mixed = uint64_t(window[0]) * p.multipliers[0];
    for (int32_t k = 1; k < gram; ++k)
      mixed ^= uint64_t(window[k]) * p.multipliers[k];
    const int32_t base = (gram - 2) * p.headsPerNgram;
    for (int32_t slot = 0; slot < p.headsPerNgram; ++slot) {
      const int32_t h = base + slot;
      const uint64_t vocab = uint64_t(p.headVocabSizes[h]);
      rows[h] = int32_t(int64_t(mixed % vocab) + p.headOffsets[h]);
    }
  }
  return true;
}

namespace detail {

inline float f16_to_f32(uint16_t h) noexcept {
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

inline float bf16_to_f32(uint16_t h) noexcept {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// ggml IQ4_NL lookup table (16 non-linear levels)
inline constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline void pread_exact(int fd, void *buf, size_t n, uint64_t off) {
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(fd, static_cast<char *>(buf) + done, n - done, off_t(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) throw std::runtime_error("PLE pread failed at offset " + std::to_string(off));
    done += size_t(r);
  }
}

inline void dequant_row(uint32_t ggmlType, const uint8_t *src, uint32_t k, float *dst) {
  if (ggmlType == 8u) { // Q8_0: 34 B / 32 vals
    const uint32_t nb = k / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 34u;
      uint16_t dh;
      std::memcpy(&dh, blk, 2);
      float d = f16_to_f32(dh);
      const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
      for (uint32_t j = 0; j < 32u; ++j) dst[b * 32u + j] = d * float(qs[j]);
    }
    return;
  }
  if (ggmlType == 7u) { // Q5_1: 24 B / 32 vals (f16 d, f16 m, u32 qh, u8 qs[16])
    const uint32_t nb = k / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 24u;
      uint16_t dh, mh;
      uint32_t qh;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&mh, blk + 2, 2);
      std::memcpy(&qh, blk + 4, 4);
      float d = f16_to_f32(dh), m = f16_to_f32(mh);
      const uint8_t *qs = blk + 8;
      for (uint32_t j = 0; j < 16u; ++j) {
        uint8_t xh0 = uint8_t(((qh >> j) & 1u) << 4);
        uint8_t xh1 = uint8_t(((qh >> (j + 16u)) & 1u) << 4);
        int32_t x0 = int32_t((qs[j] & 0x0Fu) | xh0);
        int32_t x1 = int32_t((qs[j] >> 4) | xh1);
        dst[b * 32u + j] = float(x0) * d + m;
        dst[b * 32u + j + 16u] = float(x1) * d + m;
      }
    }
    return;
  }
  if (ggmlType == 20u) { // IQ4_NL: 18 B / 32 vals (f16 d, u8 qs[16])
    const uint32_t nb = k / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 18u;
      uint16_t dh;
      std::memcpy(&dh, blk, 2);
      float d = f16_to_f32(dh);
      const uint8_t *qs = blk + 2;
      for (uint32_t j = 0; j < 16u; ++j) {
        dst[b * 32u + j] = d * float(kvalues_iq4nl[qs[j] & 0x0Fu]);
        dst[b * 32u + j + 16u] = d * float(kvalues_iq4nl[qs[j] >> 4]);
      }
    }
    return;
  }
  if (ggmlType == 30u) { // BF16
    const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
    for (uint32_t i = 0; i < k; ++i) dst[i] = bf16_to_f32(p[i]);
    return;
  }
  if (ggmlType == 1u) { // F16
    const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
    for (uint32_t i = 0; i < k; ++i) dst[i] = f16_to_f32(p[i]);
    return;
  }
  if (ggmlType == 0u) { // F32
    std::memcpy(dst, src, size_t(k) * 4u);
    return;
  }
  throw std::runtime_error("unsupported PLE engram ggml_type " + std::to_string(ggmlType));
}

inline size_t row_bytes(uint32_t ggmlType, uint32_t k) {
  switch (ggmlType) {
  case 0u: return size_t(k) * 4u;
  case 1u:
  case 30u: return size_t(k) * 2u;
  case 7u: return size_t(k / 32u) * 24u;
  case 8u: return size_t(k / 32u) * 34u;
  case 20u: return size_t(k / 32u) * 18u;
  default: throw std::runtime_error("unsupported PLE engram ggml_type " + std::to_string(ggmlType));
  }
}

inline uint16_t load_u16_le(const uint8_t *p) noexcept {
  return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline uint64_t load_u64_le(const uint8_t *p) noexcept {
  uint64_t v = 0;
  for (uint32_t i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8u * i);
  return v;
}

inline uint16_t f32_to_f16_rne(float x) noexcept {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
  const uint32_t exp = (u >> 23) & 0xFFu;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (mant == 0) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | 0x7C00u | (mant >> 13) | 1u);
  }
  int32_t he = int32_t(exp) - 127 + 15;
  if (he >= 31) return uint16_t(sign | 0x7C00u);
  if (he <= 0) {
    if (he < -10) return sign;
    mant |= 0x800000u;
    const uint32_t shift = uint32_t(14 - he);
    uint32_t q = mant >> shift;
    const uint32_t rem = mant & ((uint32_t(1) << shift) - 1u);
    const uint32_t halfway = uint32_t(1) << (shift - 1u);
    if (rem > halfway || (rem == halfway && (q & 1u))) ++q;
    return uint16_t(sign | q);
  }
  uint32_t q = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
    ++q;
    if (q == 0x400u) {
      q = 0;
      if (++he >= 31) return uint16_t(sign | 0x7C00u);
    }
  }
  return uint16_t(sign | (uint16_t(he) << 10) | uint16_t(q));
}

inline const std::array<float, 65536> &exl3_mul1_lut() {
  static const auto lut = [] {
    std::array<float, 65536> t{};
    const float kInv = f16_to_f32(0x1EEEu);
    const float kBias = f16_to_f32(0xC931u);
    for (uint32_t s = 0; s < 65536u; ++s) {
      const uint32_t prod = s * 0x83DCD12Du;
      const uint32_t sum = (prod & 0xFFu) + ((prod >> 8) & 0xFFu) +
                           ((prod >> 16) & 0xFFu) + ((prod >> 24) & 0xFFu);
      const float h = 1024.0f + float(sum);
      volatile float scaled = h * kInv;
      const float value = scaled + kBias;
      t[s] = f16_to_f32(f32_to_f16_rne(value));
    }
    return t;
  }();
  return lut;
}

inline void dequant_exl3_ngram_row(const uint8_t *src, uint32_t dim, uint32_t K,
                                   const uint16_t *headBias, float *dst) {
  if (!src || !headBias || !dst || K != 4 || dim != 128)
    throw std::runtime_error("unsupported EXL3 N-gram row shape/codec");
  const float scale = f16_to_f32(load_u16_le(src));
  const auto &lut = exl3_mul1_lut();
  for (uint32_t i = 0; i < dim; ++i) {
    uint32_t state = 0;
    for (uint32_t m = 0; m < 16; ++m) {
      int32_t pos = int32_t(i) - int32_t(m / K);
      if (pos < 0) pos += int32_t(dim);
      const uint32_t sb = uint32_t(pos) * K + (m % K);
      const uint16_t word = load_u16_le(src + 2u + 2u * (sb >> 4));
      state |= uint32_t((word >> (sb & 15u)) & 1u) << m;
    }
    volatile float deq = lut[state] * scale;
    volatile float value = deq + f16_to_f32(headBias[i]);
    dst[i] = f16_to_f32(f32_to_f16_rne(value));
  }
}

} // namespace detail

// SSD-backed GGUF reader for per_layer_token_embd.weight.
class EngramTable {
public:
  EngramTable(const std::filesystem::path &path, const Params &params) : params_(params) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0)
      throw std::runtime_error("cannot open PLE engram file: " + path.string());
    struct stat st {};
    if (fstat(fd_, &st) != 0) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("fstat failed for PLE engram file: " + path.string());
    }
    fileSize_ = uint64_t(st.st_size);
    uint8_t magic[4];
    detail::pread_exact(fd_, magic, sizeof(magic), 0);
    if (std::memcmp(magic, "GGUF", 4) == 0) parse_gguf_header();
    else parse_safetensors_header();
    start_pool();
  }

  ~EngramTable() {
    stop_pool();
    if (fd_ >= 0) ::close(fd_);
  }
  EngramTable(const EngramTable &) = delete;
  EngramTable &operator=(const EngramTable &) = delete;

  uint32_t ggml_type() const { return type_; }
  const char *format_name() const noexcept { return exl3Ngram_ ? "EXL3-NGram" : "GGUF"; }
  uint64_t rows() const { return rows_; }
  uint32_t head_dim() const { return headDim_; }
  size_t row_bytes() const { return rowBytes_; }

  // Prefetch a single token's PLE embedding into the small ring cache using the persistent
  // parallel I/O pool (ideal for overlapping behind GPU MTP draft steps).
  void prefetch(uint32_t token, const int32_t prev2[2]) const {
    const uint32_t nHeads = uint32_t(params_.head_count());
    const uint32_t H = nHeads * headDim_;
    if (nHeads == 0 || H == 0) return;
    std::lock_guard<std::mutex> lk(callMtx_);
    for (const auto &e : cache_) {
      if (e.valid && e.tok == int32_t(token) && e.p0 == prev2[0] && e.p1 == prev2[1])
        return;
    }
    int32_t rowIds[max_heads];
    if (!compute_rows(params_, int32_t(token), prev2, rowIds))
      throw std::runtime_error("PLE compute_rows failed");
    auto &slot = cache_[cacheNext_++ & (kCacheSize - 1u)];
    slot.vec.resize(H);
    parallel_for_locked(nHeads, [&](size_t h) {
      uint8_t raw[256];
      uint64_t row = uint64_t(rowIds[h]);
      if (row >= rows_) throw std::runtime_error("PLE row out of range");
      detail::pread_exact(fd_, raw, rowBytes_, row_file_offset_(row));
      dequant_row_(raw, uint32_t(h), slot.vec.data() + h * headDim_);
    });
    slot.tok = int32_t(token);
    slot.p0 = prev2[0];
    slot.p1 = prev2[1];
    slot.valid = true;
  }

  // Gather T tokens' PLE embeddings into dst [T, nHeads * headDim] FP32.
  // prev2[0] = token at pos0 - 2 (or missing_token), prev2[1] = token at pos0 - 1 (or missing_token).
  void gather(const uint32_t *tokens, uint32_t T, const int32_t prev2[2], float *dst) const {
    const uint32_t nHeads = uint32_t(params_.head_count());
    const uint32_t H = nHeads * headDim_;
    if (T == 0) return;

    std::lock_guard<std::mutex> lk(callMtx_);

    if (T <= 8) {
      // Fast parallel path for decode (T=1) / speculative verify (T=2..5):
      // check ring cache first, then issue all remaining unique rows concurrently via the pool.
      struct Job { uint32_t t, h; uint64_t row; };
      Job jobs[8u * max_heads];
      uint32_t nJobs = 0;
      int32_t rowIds[max_heads];
      bool missed[8] = {};
      int32_t prevHist[8][2];

      for (uint32_t t = 0; t < T; ++t) {
        int32_t prev[2] = {
            (t >= 2) ? int32_t(tokens[t - 2]) : (t == 1 ? prev2[1] : prev2[0]),
            (t >= 1) ? int32_t(tokens[t - 1]) : prev2[1]};
        prevHist[t][0] = prev[0];
        prevHist[t][1] = prev[1];
        float *out = dst + uint64_t(t) * H;
        bool hit = false;
        for (const auto &e : cache_) {
          if (e.valid && e.tok == int32_t(tokens[t]) && e.p0 == prev[0] && e.p1 == prev[1]) {
            std::memcpy(out, e.vec.data(), size_t(H) * 4u);
            hit = true;
            break;
          }
        }
        if (hit) continue;
        missed[t] = true;
        if (!compute_rows(params_, int32_t(tokens[t]), prev, rowIds))
          throw std::runtime_error("PLE compute_rows failed");
        for (uint32_t h = 0; h < nHeads; ++h) {
          uint64_t row = uint64_t(rowIds[h]);
          if (row >= rows_) throw std::runtime_error("PLE row out of range");
          jobs[nJobs++] = {t, h, row};
        }
      }
      if (nJobs > 0) {
        std::sort(jobs, jobs + nJobs,
                  [](const Job &a, const Job &b) { return a.row < b.row; });
        parallel_for_locked(nJobs, [&](size_t idx) {
          uint8_t raw[256];
          const Job &j = jobs[idx];
          detail::pread_exact(fd_, raw, rowBytes_, row_file_offset_(j.row));
          dequant_row_(raw, j.h, dst + uint64_t(j.t) * H + uint64_t(j.h) * headDim_);
        });
        for (uint32_t t = 0; t < T; ++t) {
          if (!missed[t]) continue;
          auto &slot = cache_[cacheNext_++ & (kCacheSize - 1u)];
          slot.vec.assign(dst + uint64_t(t) * H, dst + uint64_t(t + 1u) * H);
          slot.tok = int32_t(tokens[t]);
          slot.p0 = prevHist[t][0];
          slot.p1 = prevHist[t][1];
          slot.valid = true;
        }
      }
      return;
    }

    // Batched prefill path: compute all row IDs, deduplicate unique rows,
    // pread unique rows concurrently across NVMe queues via persistent pool, then scatter-dequant.
    std::vector<int32_t> allRows(uint64_t(T) * nHeads);
    for (uint32_t t = 0; t < T; ++t) {
      int32_t prev[2] = {
          (t >= 2) ? int32_t(tokens[t - 2]) : (t == 1 ? prev2[1] : prev2[0]),
          (t >= 1) ? int32_t(tokens[t - 1]) : prev2[1]};
      if (!compute_rows(params_, int32_t(tokens[t]), prev, &allRows[uint64_t(t) * nHeads]))
        throw std::runtime_error("PLE compute_rows failed");
    }

    std::unordered_map<int32_t, uint32_t> uniqMap;
    uniqMap.reserve(allRows.size());
    std::vector<int32_t> uniqRows;
    uniqRows.reserve(allRows.size());
    std::vector<uint32_t> slotOf(allRows.size());
    for (size_t i = 0; i < allRows.size(); ++i) {
      int32_t r = allRows[i];
      auto [it, ins] = uniqMap.emplace(r, uint32_t(uniqRows.size()));
      if (ins) uniqRows.push_back(r);
      slotOf[i] = it->second;
    }

    const size_t nUniq = uniqRows.size();
    // Sort unique rows by ascending file offset for better NVMe/page-cache locality.
    std::vector<uint32_t> order(nUniq);
    for (size_t u = 0; u < nUniq; ++u) order[u] = uint32_t(u);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return uniqRows[a] < uniqRows[b]; });

    std::vector<float> uniqFloats(nUniq * headDim_);
    parallel_for_locked(nUniq, [&](size_t idx) {
      uint8_t raw[256];
      uint32_t u = order[idx];
      uint64_t row = uint64_t(uniqRows[u]);
      if (row >= rows_) throw std::runtime_error("PLE row out of range");
      detail::pread_exact(fd_, raw, rowBytes_, row_file_offset_(row));
      dequant_row_(raw, head_for_row_(uint32_t(uniqRows[u])), &uniqFloats[uint64_t(u) * headDim_]);
    });

    for (uint32_t t = 0; t < T; ++t) {
      float *out = dst + uint64_t(t) * H;
      for (uint32_t h = 0; h < nHeads; ++h) {
        uint32_t u = slotOf[uint64_t(t) * nHeads + h];
        std::memcpy(out + uint64_t(h) * headDim_, &uniqFloats[uint64_t(u) * headDim_],
                    size_t(headDim_) * 4u);
      }
    }
  }

private:
  struct TrellisShard { uint32_t id = 0; uint64_t firstRow = 0, rows = 0, fileOffset = 0; };

  uint32_t head_for_row_(uint32_t row) const {
    for (uint32_t h = 0; h < uint32_t(params_.head_count()); ++h) {
      const uint64_t begin = uint64_t(params_.headOffsets[h]);
      const uint64_t end = begin + uint64_t(params_.headVocabSizes[h]);
      if (row >= begin && row < end) return h;
    }
    throw std::runtime_error("PLE EXL3 row does not belong to a configured head");
  }

  uint64_t row_file_offset_(uint64_t row) const {
    if (!exl3Ngram_) return dataOffset_ + row * rowBytes_;
    auto it = std::upper_bound(trellisShards_.begin(), trellisShards_.end(), row,
        [](uint64_t r, const TrellisShard &s) { return r < s.firstRow; });
    if (it == trellisShards_.begin()) throw std::runtime_error("PLE EXL3 row precedes first shard");
    --it;
    if (row >= it->firstRow + it->rows) throw std::runtime_error("PLE EXL3 row outside shard");
    return it->fileOffset + (row - it->firstRow) * rowBytes_;
  }

  void dequant_row_(const uint8_t *raw, uint32_t head, float *dst) const {
    if (!exl3Ngram_) {
      detail::dequant_row(type_, raw, headDim_, dst);
      return;
    }
    if (head >= uint32_t(params_.head_count())) throw std::runtime_error("PLE EXL3 head out of range");
    detail::dequant_exl3_ngram_row(raw, headDim_, exl3K_,
        headBias_.data() + size_t(head) * headDim_, dst);
  }

  void parse_safetensors_header() {
    if (fileSize_ < 8) throw std::runtime_error("truncated PLE Safetensors file");
    uint8_t lenBytes[8];
    detail::pread_exact(fd_, lenBytes, sizeof(lenBytes), 0);
    const uint64_t headerLen = detail::load_u64_le(lenBytes);
    constexpr uint64_t kMaxHeader = 64u * 1024u * 1024u;
    if (headerLen == 0 || headerLen > kMaxHeader || headerLen + 8u > fileSize_)
      throw std::runtime_error("invalid PLE Safetensors header length");
    std::vector<char> bytes;
    bytes.resize(size_t(headerLen));
    detail::pread_exact(fd_, bytes.data(), bytes.size(), 8);
    const auto header = nlohmann::json::parse(bytes.begin(), bytes.end());
    const auto metadata = header.value("__metadata__", nlohmann::json::object());
    auto meta_u32 = [&](const char *key) -> uint32_t {
      if (!metadata.contains(key)) throw std::runtime_error(std::string("PLE Safetensors missing metadata ") + key);
      return uint32_t(std::stoul(metadata.at(key).get<std::string>()));
    };
    if (metadata.value("format", std::string()) != "exl3_ngram_trellis" || meta_u32("version") != 1u ||
        metadata.value("codebook", std::string()) != "mul1")
      throw std::runtime_error("unsupported PLE Safetensors format/version/codebook");
    exl3K_ = meta_u32("K");
    headDim_ = meta_u32("row_dim");
    if (exl3K_ != 4u || headDim_ != params_.headDim || headDim_ != 128u)
      throw std::runtime_error("PLE EXL3 codec requires K=4 and row_dim=128");
    const uint64_t expectedRows = std::stoull(metadata.at("rows").get<std::string>());
    const uint64_t shardRows = std::stoull(metadata.at("shard_rows").get<std::string>());
    const uint64_t dataBase = 8u + headerLen;
    const uint32_t nHeads = uint32_t(params_.head_count());
    if (nHeads != 16u) throw std::runtime_error("PLE EXL3 requires 16 heads");
    std::map<uint32_t, TrellisShard> shards;
    bool haveBias = false;
    bool haveOffsets = false, haveSizes = false, haveMultipliers = false;
    auto validate_i64_aux = [&](const nlohmann::json &info, const std::vector<uint64_t> &expected,
                                const char *label) {
      const auto shape = info.at("shape");
      const auto offsets = info.at("data_offsets");
      if (info.value("dtype", std::string()) != "I64" || shape.size() != 1 ||
          shape[0] != expected.size())
        throw std::runtime_error(std::string("invalid PLE EXL3 ") + label + " tensor");
      const uint64_t begin = offsets.at(0).get<uint64_t>();
      const uint64_t end = offsets.at(1).get<uint64_t>();
      if (end < begin || end - begin != expected.size() * 8u || dataBase + end > fileSize_)
        throw std::runtime_error(std::string("invalid PLE EXL3 ") + label + " offsets");
      std::vector<uint8_t> raw(expected.size() * 8u);
      detail::pread_exact(fd_, raw.data(), raw.size(), dataBase + begin);
      for (size_t i = 0; i < expected.size(); ++i)
        if (detail::load_u64_le(raw.data() + 8u * i) != expected[i])
          throw std::runtime_error(std::string("PLE EXL3 ") + label + " disagrees with model config");
    };
    std::vector<uint64_t> expectedOffsets, expectedSizes;
    expectedOffsets.reserve(nHeads);
    expectedSizes.reserve(nHeads);
    for (uint32_t h = 0; h < nHeads; ++h) {
      expectedOffsets.push_back(uint64_t(params_.headOffsets.at(h)));
      expectedSizes.push_back(uint64_t(params_.headVocabSizes.at(h)));
    }
    for (auto it = header.begin(); it != header.end(); ++it) {
      const std::string name = it.key();
      if (name == "__metadata__") continue;
      const auto &info = it.value();
      const std::string dtype = info.value("dtype", std::string());
      const auto shape = info.at("shape");
      const auto offsets = info.at("data_offsets");
      if (name.size() >= 9 && name.compare(name.size() - 9, 9, "head_bias") == 0) {
        if (haveBias || dtype != "F16" || shape.size() != 2 || shape[0] != nHeads || shape[1] != headDim_)
          throw std::runtime_error("invalid PLE EXL3 head_bias tensor");
        const uint64_t begin = offsets.at(0).get<uint64_t>();
        const uint64_t end = offsets.at(1).get<uint64_t>();
        if (end < begin || end - begin != uint64_t(nHeads) * headDim_ * 2u || dataBase + end > fileSize_)
          throw std::runtime_error("invalid PLE EXL3 head_bias offsets");
        std::vector<uint8_t> raw(size_t(end - begin));
        detail::pread_exact(fd_, raw.data(), raw.size(), dataBase + begin);
        headBias_.resize(size_t(nHeads) * headDim_);
        for (size_t i = 0; i < headBias_.size(); ++i) headBias_[i] = detail::load_u16_le(raw.data() + 2u * i);
        haveBias = true;
      }
      if (name.size() >= 12 && name.compare(name.size() - 12, 12, "head_offsets") == 0) {
        if (haveOffsets) throw std::runtime_error("duplicate PLE EXL3 head_offsets");
        validate_i64_aux(info, expectedOffsets, "head_offsets");
        haveOffsets = true;
      }
      if (name.size() >= 16 && name.compare(name.size() - 16, 16, "head_vocab_sizes") == 0) {
        if (haveSizes) throw std::runtime_error("duplicate PLE EXL3 head_vocab_sizes");
        validate_i64_aux(info, expectedSizes, "head_vocab_sizes");
        haveSizes = true;
      }
      if (name.size() >= 17 && name.compare(name.size() - 17, 17, "layer_multipliers") == 0) {
        if (haveMultipliers) throw std::runtime_error("duplicate PLE EXL3 layer_multipliers");
        validate_i64_aux(info, params_.multipliers, "layer_multipliers");
        haveMultipliers = true;
      }
      const size_t pos = name.rfind(".shard_");
      if (pos != std::string::npos && name.size() > pos + 7u && name.compare(name.size() - 8u, 8u, ".trellis") == 0) {
        const uint32_t id = uint32_t(std::stoul(name.substr(pos + 7u, name.size() - (pos + 7u) - 8u)));
        if (dtype != "I16" || shape.size() != 2 || shape[1] != 33u)
          throw std::runtime_error("invalid PLE EXL3 trellis shard shape/dtype");
        const uint64_t rows = shape[0].get<uint64_t>();
        const uint64_t begin = offsets.at(0).get<uint64_t>();
        const uint64_t end = offsets.at(1).get<uint64_t>();
        if (rows != shardRows || end < begin || end - begin != rows * 66u || dataBase + end > fileSize_)
          throw std::runtime_error("invalid PLE EXL3 trellis shard offsets");
        if (!shards.emplace(id, TrellisShard{id, 0, rows, dataBase + begin}).second)
          throw std::runtime_error("duplicate PLE EXL3 trellis shard");
      }
    }
    if (!haveBias || !haveOffsets || !haveSizes || !haveMultipliers || shards.empty())
      throw std::runtime_error("PLE Safetensors missing bias/hash metadata or trellis shards");
    uint64_t first = 0;
    uint64_t previousEnd = 0;
    for (auto &[id, shard] : shards) {
      if (id != trellisShards_.size() || (previousEnd && shard.fileOffset != previousEnd))
        throw std::runtime_error("PLE EXL3 shard ids/offsets are not contiguous");
      shard.firstRow = first;
      first += shard.rows;
      previousEnd = shard.fileOffset + shard.rows * 66u;
      trellisShards_.push_back(shard);
    }
    if (first != expectedRows) throw std::runtime_error("PLE EXL3 total shard rows mismatch");
    rows_ = first;
    rowBytes_ = 66u;
    exl3Ngram_ = true;
    type_ = 0xFFFFFFFFu;
  }

  void parse_gguf_header() {
    std::vector<uint8_t> hdr(64 * 1024);
    size_t toRead = size_t(std::min<uint64_t>(hdr.size(), fileSize_));
    detail::pread_exact(fd_, hdr.data(), toRead, 0);
    const uint8_t *p = hdr.data(), *end = hdr.data() + toRead;
    auto get_u32 = [&]() {
      uint32_t v;
      if (p + 4 > end) throw std::runtime_error("truncated engram GGUF");
      std::memcpy(&v, p, 4);
      p += 4;
      return v;
    };
    auto get_u64 = [&]() {
      uint64_t v;
      if (p + 8 > end) throw std::runtime_error("truncated engram GGUF");
      std::memcpy(&v, p, 8);
      p += 8;
      return v;
    };
    auto get_str = [&]() {
      uint64_t n = get_u64();
      if (p + n > end) throw std::runtime_error("truncated engram GGUF string");
      std::string s(reinterpret_cast<const char *>(p), n);
      p += n;
      return s;
    };
    auto skip = [&](auto &self, uint32_t kind) -> void {
      static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
      if (kind == 8) (void)get_str();
      else if (kind == 9) {
        uint32_t sub = get_u32();
        uint64_t n = get_u64();
        for (uint64_t i = 0; i < n; ++i) self(self, sub);
      } else if (kind < 13) {
        p += sz[kind];
      } else {
        throw std::runtime_error("bad engram GGUF kv type");
      }
    };
    if (std::memcmp(p, "GGUF", 4) != 0) throw std::runtime_error("engram file is not GGUF");
    p += 4;
    if (get_u32() != 3) throw std::runtime_error("engram GGUF v3 required");
    uint64_t nt = get_u64(), nf = get_u64();
    for (uint64_t i = 0; i < nf; ++i) {
      (void)get_str();
      skip(skip, get_u32());
    }
    bool found = false;
    uint64_t tOff = 0;
    for (uint64_t i = 0; i < nt; ++i) {
      std::string name = get_str();
      uint32_t nd = get_u32();
      std::vector<uint64_t> ne(nd);
      for (uint32_t d = 0; d < nd; ++d) ne[d] = get_u64();
      uint32_t gt = get_u32();
      uint64_t off = get_u64();
      if (name == "per_layer_token_embd.weight") {
        found = true;
        headDim_ = uint32_t(ne[0]);
        rows_ = ne[1];
        type_ = gt;
        tOff = off;
      }
    }
    if (!found) throw std::runtime_error("per_layer_token_embd.weight not found in engram GGUF");
    if (headDim_ != params_.headDim)
      throw std::runtime_error("engram head_dim mismatch");
    uint64_t dataStart = (uint64_t(p - hdr.data()) + 31u) / 32u * 32u;
    dataOffset_ = dataStart + tOff;
    rowBytes_ = detail::row_bytes(type_, headDim_);
    if (dataOffset_ + rows_ * rowBytes_ > fileSize_)
      throw std::runtime_error("engram file truncated");
  }

  void start_pool() {
    workers_.reserve(kWorkers);
    for (uint32_t w = 0; w < kWorkers; ++w) {
      workers_.emplace_back([this, w]() {
        uint64_t seenGen = 0;
        for (;;) {
          {
            std::unique_lock<std::mutex> lk(poolMtx_);
            cvWork_.wait(lk, [&] { return stop_ || (gen_ != seenGen && w < activeWorkers_); });
            if (stop_) return;
            seenGen = gen_;
          }
          try {
            for (;;) {
              size_t idx = nextIdx_.fetch_add(1, std::memory_order_relaxed);
              if (idx >= jobCount_) break;
              jobFn_(idx);
            }
          } catch (...) {
            std::lock_guard<std::mutex> elk(errMtx_);
            if (!jobErr_) jobErr_ = std::current_exception();
          }
          if (doneWorkers_.fetch_add(1, std::memory_order_acq_rel) + 1u == activeWorkers_) {
            std::lock_guard<std::mutex> lk(poolMtx_);
            cvDone_.notify_one();
          }
        }
      });
    }
  }

  void stop_pool() {
    {
      std::lock_guard<std::mutex> lk(poolMtx_);
      stop_ = true;
    }
    cvWork_.notify_all();
    for (auto &th : workers_)
      if (th.joinable()) th.join();
    workers_.clear();
  }

  void parallel_for_locked(size_t count, const std::function<void(size_t)> &fn) const {
    if (count == 0) return;
    if (count == 1 || workers_.empty()) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    const uint32_t nw = uint32_t(std::min<size_t>(workers_.size(), count - 1u));
    jobFn_ = fn;
    jobCount_ = count;
    jobErr_ = nullptr;
    nextIdx_.store(0, std::memory_order_relaxed);
    doneWorkers_.store(0, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(poolMtx_);
      activeWorkers_ = nw;
      ++gen_;
    }
    cvWork_.notify_all();
    try {
      for (;;) {
        size_t idx = nextIdx_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(idx);
      }
    } catch (...) {
      std::lock_guard<std::mutex> elk(errMtx_);
      if (!jobErr_) jobErr_ = std::current_exception();
    }
    {
      std::unique_lock<std::mutex> lk(poolMtx_);
      cvDone_.wait(lk, [&] { return doneWorkers_.load(std::memory_order_acquire) == nw; });
      activeWorkers_ = 0;
    }
    jobFn_ = nullptr;
    if (jobErr_) {
      auto err = jobErr_;
      jobErr_ = nullptr;
      std::rethrow_exception(err);
    }
  }

  static constexpr uint32_t kWorkers = 15;
  static constexpr uint32_t kCacheSize = 8;
  struct CacheEntry {
    bool valid = false;
    int32_t tok = -1, p0 = -1, p1 = -1;
    std::vector<float> vec;
  };

  Params params_;
  int fd_ = -1;
  uint64_t fileSize_ = 0;
  uint64_t dataOffset_ = 0;
  uint64_t rows_ = 0;
  uint32_t headDim_ = 0;
  uint32_t type_ = 0;
  size_t rowBytes_ = 0;
  bool exl3Ngram_ = false;
  uint32_t exl3K_ = 0;
  std::vector<uint16_t> headBias_;
  std::vector<TrellisShard> trellisShards_;

  mutable std::mutex callMtx_;
  mutable std::array<CacheEntry, kCacheSize> cache_;
  mutable uint32_t cacheNext_ = 0;

  std::vector<std::thread> workers_;
  mutable std::mutex poolMtx_;
  mutable std::mutex errMtx_;
  mutable std::condition_variable cvWork_;
  mutable std::condition_variable cvDone_;
  mutable uint64_t gen_ = 0;
  mutable uint32_t activeWorkers_ = 0;
  mutable bool stop_ = false;
  mutable std::atomic<size_t> nextIdx_{0};
  mutable std::atomic<uint32_t> doneWorkers_{0};
  mutable size_t jobCount_ = 0;
  mutable std::function<void(size_t)> jobFn_;
  mutable std::exception_ptr jobErr_;
};

} // namespace ple
