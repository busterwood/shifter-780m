#include "ple.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char **argv) {
  if (argc == 2 && std::strcmp(argv[1], "--lut") == 0) {
    const auto &lut = ple::detail::exl3_mul1_lut();
    for (uint32_t i = 0; i < 65536; ++i) {
      uint32_t bits;
      std::memcpy(&bits, &lut[i], sizeof(bits));
      std::printf("%08x\n", bits);
    }
    return 0;
  }
  if (argc != 2) return 2;
  ple::Params p;
  p.ngramSize = 3;
  p.headsPerNgram = 8;
  p.multipliers = {23703573157769ull, 20109073645365ull, 8052911324071ull};
  p.headOffsets = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                   80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
  p.headVocabSizes = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                      10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
  p.eosToken = 248044;
  p.headDim = 128;

  ple::EngramTable table(argv[1], p);
  std::array<int32_t, 2> prev{31, 97};
  const std::array<uint32_t, 4> tokens{1u, 248044u, 248319u, 131071u};
  std::array<float, 16 * 128> out{};
  for (uint32_t tok : tokens) {
    table.gather(&tok, 1, prev.data(), out.data());
    int32_t rows[ple::max_heads]{};
    if (!ple::compute_rows(p, int32_t(tok), prev.data(), rows)) return 3;
    for (uint32_t h = 0; h < 16; ++h) {
      std::printf("R %u %u", h, uint32_t(rows[h]));
      for (uint32_t i = 0; i < 128; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &out[size_t(h) * 128 + i], sizeof(bits));
        std::printf(" %08x", bits);
      }
      std::putchar('\n');
    }
    prev[0] = prev[1];
    prev[1] = int32_t(tok);
  }
  std::fprintf(stderr, "format=%s rows=%llu row_bytes=%zu\n", table.format_name(),
               (unsigned long long)table.rows(), table.row_bytes());
  return 0;
}
