#!/usr/bin/env python3
"""Unit tests for the QSA rawK ring/temp indexing protocol.

The ring holds 16 rows per QSA layer. Calls with T <= MaxVerify (8) write
directly to ring[pos & 15]; larger prefill/MTP calls write temp[0..T) and pool
reads old rows from the ring plus new rows from temp, then copies the last four
rows into the ring. These tests model that protocol and verify every completed
4-token pool reads the exact rawK rows for its positions, including wrap-around
and partial speculative commits.
"""
import unittest


class RingProtocol:
    def __init__(self, slots=1):
        self.ring = {s: {} for s in range(slots)}
        self.M = 16

    def write_prep(self, slot, pos0, T, maxverify=8):
        if T <= maxverify:
            for t in range(T):
                pos = pos0 + t
                self.ring[slot][pos % self.M] = pos
            return None
        tmp = [pos0 + t for t in range(T)]
        return tmp

    def pool_rows(self, slot, first_pos, tmp=None, tmp_pos0=None):
        rows = []
        for m in range(4):
            pos = first_pos + m
            if tmp is not None and pos >= tmp_pos0:
                rows.append(tmp[pos - tmp_pos0])
            else:
                rows.append(self.ring[slot].get(pos % self.M))
        return rows

    def finish_temp(self, slot, pos0, tmp):
        T = len(tmp)
        for k in range(4):
            pos = pos0 + T - 4 + k
            self.ring[slot][pos % self.M] = tmp[T - 4 + k]

    def call(self, slot, pos0, T):
        tmp = self.write_prep(slot, pos0, T)
        for first in range((pos0 >> 2), ((pos0 + T) >> 2)):
            first_pos = first * 4
            rows = self.pool_rows(slot, first_pos, tmp, pos0)
            if rows != [first_pos + m for m in range(4)]:
                raise AssertionError(
                    f"slot={slot} pos0={pos0} T={T} pool={first} rows={rows}")
        if tmp is not None:
            self.finish_temp(slot, pos0, tmp)


class TestQsaRawRing(unittest.TestCase):
    def test_decode_wraparound_one_token_calls(self):
        r = RingProtocol()
        pos = 0
        for _ in range(70):
            r.call(0, pos, 1)
            pos += 1

    def test_spec_batch_ring_direct_old_rows_preserved(self):
        # Four slots, each call advances 4 tokens (K=3); old 3 rows plus 4 new
        # rows fit in the 16-row ring without clobbering the completed pool.
        r = RingProtocol(4)
        pos = [1, 2, 3, 7]
        for s in range(4):
            for p in range(pos[s]):
                r.call(s, p, 1)
        for _ in range(5):
            for s in range(4):
                r.call(s, pos[s], 4)
                pos[s] += 4

    def test_verify_partial_rollback_then_actual(self):
        r = RingProtocol()
        r.call(0, 0, 5)
        # Speculative 8-token verify at pos=5; commit only keeppos=3.
        tmp = r.write_prep(0, 5, 8)
        for first in range(5 >> 2, (5 + 8) >> 2):
            rows = r.pool_rows(0, first * 4)
            self.assertEqual(rows, [first * 4 + m for m in range(4)])
        # keep=3 -> actual pos=8; ring still has speculative 8..12 at 8..12,
        # but actual tail overwrites them before pools complete.
        pos = 8
        for _ in range(8):
            r.call(0, pos, 1)
            pos += 1

    def test_large_prefill_temp_plus_ring_boundary(self):
        r = RingProtocol()
        # Build old boundary rows, then a >MaxVerify call at an unaligned pos0.
        pos = 0
        for T in (3, 5, 8, 1):
            r.call(0, pos, T)
            pos += T
        self.assertEqual(pos % 4, 1)
        r.call(0, pos, 512)
        pos += 512
        for T in (1, 2, 7, 9, 16, 3):
            r.call(0, pos, T)
            pos += T

    def test_multiple_prefill_chunks_temp_mode(self):
        r = RingProtocol()
        pos = 0
        for T in (9, 9, 10, 64, 1, 1, 1, 4):
            r.call(0, pos, T)
            pos += T

    def test_shader_and_engine_wire_ring(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        prep = (root / "src/shaders/qwen4_qsa_prep.comp").read_text()
        pool = (root / "src/shaders/qwen4_qsa_pool.comp").read_text()
        q4 = (root / "src/qwen4.cpp").read_text()
        hpp = (root / "src/model.hpp").read_text()
        self.assertIn("pos & 15u", prep)
        self.assertIn("p.rawRing", prep)
        self.assertIn("p0 & 15u", pool)
        self.assertIn("p.rawTmp", pool)
        self.assertIn("p.tmpPos0", pool)
        self.assertIn("QsaRawRingRows = 16", hpp)
        self.assertIn("qsaRawRing_", q4)
        self.assertIn("qsaRawTmp_", q4)
        self.assertNotIn("qsaRawK_", q4)
        model_cpp = (root / "src/model.cpp").read_text()
        self.assertIn("uint64_t(qsaLayers_) * 64u", model_cpp)
        self.assertIn("qsaRawRing", model_cpp)
        self.assertIn("SHFTKVR2", model_cpp)
        self.assertNotIn("qsaRawK", model_cpp)


if __name__ == "__main__":
    unittest.main()
