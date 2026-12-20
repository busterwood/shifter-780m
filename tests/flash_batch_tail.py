"""Verify every remainder on cached dense Q8 and Q6 against single-token rows."""
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flash_next import Weights

w = Weights(sys.argv[1],sys.argv[2])
rng = np.random.default_rng(42)
for name in ("blk.0.attn_qkv.weight","blk.0.attn_gate.weight"):
    k,n = w.desc[name]["shape"]
    x = rng.standard_normal((67,k)).astype(np.float32)
    reference = np.stack([w.project(name,v) for v in x])
    for count in (*range(1,17),63,64,65,66,67):
        actual = w.batch(name,x[:count])
        np.testing.assert_allclose(actual,reference[:count],rtol=2e-4,atol=5e-5)
    print("ok",name)
