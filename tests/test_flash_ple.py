"""Check the packed PLE gather and its overlap across reader boundaries."""
import ctypes as C
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_next import FlashNext


class PLETest(unittest.TestCase):
    def test_hash_and_history(self):
        # Each synthetic row records its own index. Include uint64 overflow,
        # EOS masking, distinct per-head offsets and two partial chunks.
        rows = np.arange(16*53, dtype=np.float32)
        lib = SimpleNamespace(ggml_row_size=lambda typ, k: 4,
                              fn_rows=lambda typ, src, dst, n: C.memmove(dst, src, 4*n) and 0)
        m = FlashNext.__new__(FlashNext)
        m.w = SimpleNamespace(lib=lib, parts=[SimpleNamespace(data=rows)],
            desc={"per_layer_token_embd.weight": dict(dtype=0, shape=(1,len(rows)),part=0,offset=0)})
        mul = [2**63-13, -137, 131]
        m.meta = {"test.ple.layer_multipliers": mul, "test.ple.eos_token_id": 7,
                  "test.ple.head_vocab_sizes": list(range(37,53)),
                  "test.ple.head_offsets": [53*i for i in range(16)]}
        for prefix in ([],[11],[13,7],[12,3]):
            tokens = [int(i) for i in np.random.default_rng(42).integers(0,31,257)]
            result = m._ple_embeddings(tokens,prefix)
            expected = []
            seq = [7,7]+prefix
            for t in tokens:
                one = seq[-1]
                two = seq[-2] if one!=7 else 7
                pair = (t*mul[0]) ^ (one*mul[1])
                hashes = [pair, pair ^ (two*mul[2])]
                expected.append([53*i+((hashes[i//8] & (2**64-1)) % (37+i)) for i in range(16)])
                seq.append(t)
            np.testing.assert_array_equal(result,expected)
            split = [m._ple_embeddings(tokens[i:i+33],(prefix+tokens[:i])[-2:])
                     for i in range(0,len(tokens),33)]
            np.testing.assert_array_equal(result,np.concatenate(split))
