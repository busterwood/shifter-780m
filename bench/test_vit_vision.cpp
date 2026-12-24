// Multi-image driver for VisionModel tests: loads the mmproj once and encodes
// a sequence of deterministic RGB images through a single instance.  Used by
// tests/test_vit_w8a16.py to exercise scratch growth/reuse, repeated encodes,
// layers-per-submit consistency and warm/cold encode timing.
//   build/test_vit_vision SPV_DIR MMPROJ OUT_DIR SPEC...
// where SPEC is WxH:TAG (TAG selects a deterministic image pattern).
#include "../src/vision.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

uint64_t hash_tag(const std::string &s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

uint32_t xs32(uint64_t &s) {
  s ^= s >> 12;
  s ^= s << 25;
  s ^= s >> 27;
  return uint32_t((s * 2685821657736338717ull) >> 32);
}

void make_rgb(uint32_t w, uint32_t h, const std::string &tag, std::vector<uint8_t> &rgb) {
  const uint64_t seed = hash_tag(tag) ^ (uint64_t(w) << 32) ^ h;
  rgb.resize(size_t(w) * h * 3u);
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      uint64_t s = seed + uint64_t(y) * 0x9E3779B97F4A7C15ull + uint64_t(x) * 0xBF58476D1CE4E5B9ull;
      const uint8_t a = uint8_t(xs32(s));
      const uint8_t b = uint8_t(xs32(s));
      const uint8_t c = uint8_t(xs32(s));
      const size_t o = (size_t(y) * w + x) * 3u;
      rgb[o + 0] = uint8_t(a ^ uint8_t(x * 5u + y * 3u));
      rgb[o + 1] = uint8_t(b ^ uint8_t((x / 8u + y / 8u) & 1u ? 0x80u : 0x20u));
      rgb[o + 2] = uint8_t(c ^ uint8_t((x ^ y) & 0x3Fu));
    }
  }
}

bool parse_spec(const std::string &spec, uint32_t &w, uint32_t &h, std::string &tag) {
  const size_t xp = spec.find('x');
  const size_t cp = spec.find(':', xp == std::string::npos ? 0 : xp + 1);
  if (xp == std::string::npos || cp == std::string::npos || xp == 0 || cp == xp + 1)
    return false;
  try {
    w = uint32_t(std::stoul(spec.substr(0, xp)));
    h = uint32_t(std::stoul(spec.substr(xp + 1, cp - xp - 1)));
  } catch (...) {
    return false;
  }
  tag = spec.substr(cp + 1);
  return w > 0 && h > 0 && !tag.empty();
}

} // namespace

int main(int argc, char **argv) try {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s SPV_DIR MMPROJ OUT_DIR WxH:TAG...\n", argv[0]);
    return 2;
  }
  const std::filesystem::path spvDir = argv[1];
  const std::filesystem::path mmproj = argv[2];
  const std::filesystem::path outDir = argv[3];
  std::filesystem::create_directories(outDir);

  vk::Gpu gpu(false);
  eng::VisionModel vm(gpu, mmproj, spvDir, true);

  for (int i = 4; i < argc; ++i) {
    uint32_t w = 0, h = 0;
    std::string tag;
    if (!parse_spec(argv[i], w, h, tag))
      throw std::runtime_error("bad spec (expected WxH:TAG): " + std::string(argv[i]));
    std::vector<uint8_t> rgb;
    make_rgb(w, h, tag, rgb);
    std::vector<float> emb;
    const auto t0 = std::chrono::steady_clock::now();
    vm.encode_rgb_u8(rgb.data(), w, h, emb);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::filesystem::path out = outDir / (std::to_string(i - 4) + ".f32");
    std::ofstream f(out, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + out.string());
    f.write(reinterpret_cast<const char *>(emb.data()), std::streamsize(emb.size() * 4u));
    if (!f) throw std::runtime_error("short write " + out.string());
    std::printf("encoded %d %ux%u -> %zu floats in %.3f ms\n", i - 4, w, h, emb.size(), ms);
    std::fflush(stdout);
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
