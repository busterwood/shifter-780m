// DSpark 3-layer dense block drafter + recurrent Markov head for Inkling-2-Mini.
#pragma once

#include "checkpoint.hpp"
#include "vk.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace eng {

struct DsparkConfig {
  uint32_t hidden = 2304;
  uint32_t intermediate = 9216;
  uint32_t layers = 3;
  uint32_t heads = 24;
  uint32_t kvHeads = 8;
  uint32_t headDim = 128;
  uint32_t blockSize = 8;
  uint32_t markovRank = 256;
  uint32_t swaWindow = 1024;
  uint32_t vocab = 201024;
  uint32_t unpaddedVocab = 200058;
  float eps = 1e-6f;
  float ropeTheta = 1000000.0f;
  float logitSoftcap = 30.0f;
  std::vector<bool> isLocal;
};

class DsparkEngine {
 public:
  DsparkEngine(const std::filesystem::path &ggufPath, const std::filesystem::path &spvDir,
               vk::Gpu &gpu, const sq::Checkpoint &targetCk, uint64_t targetLmCoreAddr,
               uint64_t targetLmScaleAddr, uint64_t targetTokNormAddr, uint32_t capacity,
               uint32_t mtpVocab, uint32_t maxPrefillChunk, bool verbose);
  ~DsparkEngine();
  DsparkEngine(const DsparkEngine &) = delete;
  DsparkEngine &operator=(const DsparkEngine &) = delete;

  const DsparkConfig &config() const { return cfg_; }
  uint32_t block_size() const { return cfg_.blockSize; }
  uint32_t max_draft() const { return cfg_.blockSize - 1u; }
  const std::vector<uint32_t> &shortlist() const { return shortlistIds_; }

  // Store DSpark context KV for `T` committed tokens at positions [pos0 .. pos0 + T - 1].
  // `tapBuf` holds 4 contiguous tap planes at `tapBaseOff`, each strided by `tapPlaneStrideFloats` floats.
  void store_context_kv(uint32_t T, uint32_t pos0, const vk::Buffer &tapBuf, uint64_t tapBaseOff,
                        uint64_t tapPlaneStrideFloats, bool submitNow = true);

  void save_last_taps(std::vector<float> &out) const;
  void load_last_taps(const std::vector<float> &in);
  void ensure_kv(uint32_t needPositions);
  uint64_t kv_snapshot_bytes(uint32_t pos) const;
  const vk::Buffer &kv_cache() const { return kvCache_; }
  void record_snapshot_kv(uint32_t pos, const vk::Buffer &dst) const;
  void record_restore_kv(uint32_t pos, const vk::Buffer &src);

  // Draft `K` tokens (1 <= K <= block_size - 1) from `anchorTok` at `pos0` given its raw target embedding.
  std::vector<uint32_t> draft_block(uint32_t anchorTok, const float *anchorEmb, uint32_t pos0,
                                    uint32_t K, std::vector<std::vector<float>> *outLogits = nullptr,
                                    bool adaptive = true);
  void set_timing(bool on) { timing_ = on; }
  const std::map<std::string, double> &last_timing() const { return lastTiming_; }

  uint64_t prefill_taps_addr() const { return prefillTaps_.address; }
  const vk::Buffer &prefill_taps_buf() const { return prefillTaps_; }
  uint64_t step_taps_addr() const { return stepTaps_.address; }
  const vk::Buffer &step_taps_buf() const { return stepTaps_; }

 private:
  struct TensorEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
  };
  struct Placed {
    uint32_t arena = 0;
    uint64_t off = 0;
    uint64_t size = 0;
  };
  uint64_t addr(const std::string &name) const;
  void stamp(const char *what);
  void linear_i8_b(const std::string &prefix, uint64_t inAddr, uint32_t T, uint32_t K, uint32_t N,
                   uint64_t outAddr, bool swiglu = false, const char *stage = nullptr);

  vk::Gpu &gpu_;
  DsparkConfig cfg_;
  bool timing_ = false;
  std::vector<const char *> stamps_;
  std::map<std::string, double> lastTiming_;
  uint32_t capacity_ = 0;
  uint32_t kvCommitted_ = 0;
  uint32_t vocabRows_ = 0; // active draft head row count (shortlist size or unpaddedVocab)
  uint64_t targetTokNormAddr_ = 0;

  std::map<std::string, vk::Pipeline> pipe_;
  std::vector<vk::Buffer> arenas_;
  std::map<std::string, Placed> placed_;

  vk::Buffer kvCache_;     // [layers, 2 (K,V), kvHeads, capacity, 128] FP16
  vk::Buffer lastTaps_;    // [4, H] FP32
  vk::Buffer stepTaps_;    // [4, H] FP32 (for single-step tap capture)
  vk::Buffer prefillTaps_; // [4, maxPrefillChunk, H] FP32
  vk::Buffer work_;        // scratch for draft & ctx KV
  vk::Buffer hostIo_;      // host-visible: anchor emb + draft IDs (+ optional logits)
  std::map<std::string, uint64_t> woff_;

  // Shortlist tables (or aliases to full tables when mtpVocab == 0)
  std::vector<uint32_t> shortlistIds_;
  vk::Buffer shortlistBuf_;
  vk::Buffer lmShortCore_, lmShortScale_;
  vk::Buffer foldShortCore_, foldShortScale_, foldShortBias_;
  uint64_t lmCoreAddr_ = 0, lmScaleAddr_ = 0;
  uint64_t foldCoreAddr_ = 0, foldScaleAddr_ = 0, foldBiasAddr_ = 0;
  uint64_t shortlistAddr_ = 0;

  // [4][4] already-softmaxed DFlare alphas
  float fuseAlpha_[4][4]{};
};

} // namespace eng
