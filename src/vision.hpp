#pragma once

#include "vk.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace eng {

// Qwen4 / Qwen3-VL F16 Vision Transformer + 2x2 spatial merger on Vulkan.
// Loads a standalone mmproj-F16.gguf / mmproj-BF16.gguf projector checkpoint and
// produces [nVisTokens, outHidden] FP32 embeddings in the text model's hidden space.
class VisionModel {
public:
  VisionModel(vk::Gpu &gpu, const std::filesystem::path &mmprojPath,
              const std::filesystem::path &spvDir, bool verbose = false);
  ~VisionModel();

  VisionModel(const VisionModel &) = delete;
  VisionModel &operator=(const VisionModel &) = delete;

  uint32_t patch_size() const { return patchSize_; }
  uint32_t spatial_merge() const { return spatialMerge_; }
  uint32_t out_hidden() const { return outHidden_; }
  const float *image_mean() const { return mean_; }
  const float *image_std() const { return std_; }

  // Encode an RGB image (uint8 [H, W, 3], row-major) into projected embeddings
  // outEmbeddings [(H / (patch*merge)) * (W / (patch*merge)), outHidden].
  // W and H must be positive multiples of patchSize_ * spatialMerge_ (32).
  void encode_rgb_u8(const uint8_t *rgb, uint32_t width, uint32_t height,
                     std::vector<float> &outEmbeddings);

  // Compute reference-compatible 3D MRoPE coordinates (t, y, x) for an image token
  // grid (nx = width / 32, ny = height / 32) starting at basePos.
  static void fill_mrope_coords(uint32_t basePos, uint32_t nx, uint32_t ny,
                                std::vector<uint32_t> &outTHW);

private:
  struct Weight {
    uint64_t addr = 0;  // INT8 codes [rows, cols] or native FP16 [rows, cols]
    // FP32 [ceil(cols / 32)][rows] block scales for INT8 weights; 0 = native
    // FP16 weights.
    uint64_t scale = 0;
    uint32_t rows = 0;
    uint32_t cols = 0; // K, padded to a multiple of 32
  };

  // Blocks kept on the native FP16 weight path: blk.0 (receives the patch
  // projection) and the last block (final residual/LN before the merger).
  // Middle blocks use symmetric INT8 weights with 32-column block scales.
  bool useF16Block(uint32_t il) const { return il == 0u || il + 1u == layers_; }

  void load_mmproj(const std::filesystem::path &path);
  void ensure_scratch(uint32_t nPatches);

  vk::Gpu &gpu_;
  bool verbose_ = false;

  uint32_t layers_ = 27;
  // Default 1 keeps each submission short enough for the amdgpu watchdog; 0 = a single submission.
  uint32_t layersPerSubmit_ = 1;
  uint32_t hidden_ = 1152;
  uint32_t heads_ = 16;
  uint32_t headDim_ = 72;
  uint32_t ff_ = 4304;
  uint32_t ffPad_ = 4320;
  uint32_t patchSize_ = 16;
  uint32_t spatialMerge_ = 2;
  uint32_t outHidden_ = 2048;
  uint32_t posGridSide_ = 48;
  float eps_ = 1e-6f;
  float ropeTheta_ = 10000.0f;
  float mean_[3] = {0.5f, 0.5f, 0.5f};
  float std_[3] = {0.5f, 0.5f, 0.5f};

  std::vector<float> posEmbCpu_; // [posGridSide_^2, hidden_] FP32

  vk::Buffer arena_;
  std::map<std::string, Weight> w_;

  vk::Buffer scratch_;
  uint32_t scratchPatches_ = 0;
  uint64_t scratchBytes_ = 0;
  std::map<std::string, uint64_t> soff_;

  std::map<std::string, vk::Pipeline> pipe_;

  // Optional LOAD_MMPROJ=<tech> load report (e.g. LOAD_MMPROJ=quant+w8a16).
  bool loadReport_ = false;
  std::string loadTech_;
  uint64_t legacyWeightBytes_ = 0;
  uint64_t weightBytes_ = 0;
};

} // namespace eng
