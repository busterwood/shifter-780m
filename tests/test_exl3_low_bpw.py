#!/usr/bin/env python3
"""Contract/source checks for native EXL3 2.0 and 2.5 bpw expert/head decode."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Exl3LowBpwTest(unittest.TestCase):
    def read(self, rel):
        return (ROOT / rel).read_text(encoding="utf-8")

    def test_loader_tracks_half_rates_and_accepts_low_bpw(self):
        hpp = self.read("src/checkpoint.hpp")
        self.assertIn("bool exl3Half", hpp)
        loader = self.read("src/exl3_loader.cpp")
        self.assertIn("struct Exl3Rate", loader)
        self.assertIn("native_exl3_rate", loader)
        self.assertIn("w == 32u", loader)
        self.assertIn("w == 40u", loader)
        self.assertIn("only 2, 2.5, 3, 4 and 5 bits", loader)
        self.assertGreaterEqual(loader.count("w.exl3Half = rate.half"), 2)
        self.assertIn("hw.exl3Half", loader)  # shortlist guard for unsupported low-bpw head

    def test_pipelines_and_dispatch_use_rate_and_half_suffix(self):
        q4 = self.read("src/qwen4.cpp")
        self.assertIn("exl3Bytes", q4)
        self.assertIn("exl3Key", q4)
        self.assertIn("for (uint32_t b : {2u, 3u, 4u, 5u})", q4)
        self.assertIn("if (hf && b != 2u) continue", q4)
        self.assertIn("{b, 0u, 0u, 1u, hf}", q4)
        self.assertIn("{b, ft, 1u, 1u, nwB, hf}", q4)
        self.assertIn("{b, 2u, 1u, 0u, 2u, hf}", q4)
        self.assertIn("{b, 64u, 1u, hf}", q4)
        self.assertIn("{b, 128u, 1u, hf}", q4)
        self.assertIn("exl3_gemv_\" + exl3Key", q4)
        self.assertIn("exl3_gemm_\" + exl3Key", q4)
        self.assertIn("exl3Key(hw)", q4)
        self.assertIn("cooperativeMatrix (RDNA3+)", q4)

    def test_shaders_support_bits2_and_half(self):
        for name in ("exl3_gemm.comp", "exl3_gemv.comp", "exl3_gemv_b.comp"):
            text = self.read("src/shaders/" + name)
            self.assertIn("const uint HALF", text)
            self.assertIn("(HALF != 0u) ? 20u : ((BITS == 2u) ? 16u : 8u * BITS)", text)
            self.assertIn("BITS == 2", text)
        gemv_b = self.read("src/shaders/exl3_gemv_b.comp")
        self.assertIn("decode_b2_i8", gemv_b)
        self.assertIn("decode_b2i_i8", gemv_b)
        # Integer 2 bpw path must not shadow the decoded word before use.
        self.assertNotIn("{\n          uint t;", self.read("src/shaders/exl3_gemv.comp"))
        self.assertNotIn("{\n        uint t;", self.read("src/shaders/exl3_gemm.comp"))


if __name__ == "__main__":
    unittest.main()
