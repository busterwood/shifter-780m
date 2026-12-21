// Host-only unit test for Qwen4 EXL3 expert-width validation (no GPU needed).
// Compiled directly against build/checkpoint.o build/exl3_loader.o.
#include "../src/checkpoint.hpp"

#include <cstdio>
#include <exception>
#include <string>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s DIR\n", argv[0]);
    return 2;
  }
  try {
    sq::Checkpoint ck(argv[1]);
    std::fprintf(stderr, "FAIL: expected the loader to reject an invalid expert width\n");
    return 1;
  } catch (const std::exception &e) {
    std::string what = e.what();
    if (what.find("bits a weight") == std::string::npos ||
        what.find("reads 3, 4 or 5") == std::string::npos) {
      std::fprintf(stderr, "FAIL: unexpected error: %s\n", what.c_str());
      return 1;
    }
    std::printf("PASS (Qwen4 EXL3 expert width): rejected as expected: %s\n", what.c_str());
    return 0;
  }
}
