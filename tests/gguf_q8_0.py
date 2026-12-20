"""Numerically check native Vulkan matvecs against three real Flash-Next tensors."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

def verify(index, binary, shader):
    data = json.loads(Path(index).read_text())
    for name in ("blk.0.attn_qkv.weight", "blk.0.hc_attn_up.weight", "blk.0.ssm_out.weight"):
        descriptor = data["tensors"][name]
        columns = descriptor["shape"][0]
        rows = 11
        assert descriptor["dtype"] == 8
        with open(data["parts"][descriptor["part"]], "rb") as part:
            part.seek(descriptor["offset"])
            raw = part.read(rows * (columns // 32) * 34)
        blocks = np.frombuffer(raw, np.uint8).reshape(rows, -1, 34)
        scales = blocks[:, :, :2].copy().view(np.float16).astype(np.float32)
        weights = (scales * blocks[:, :, 2:].view(np.int8)).reshape(rows, columns)
        inputs = np.random.default_rng(42).standard_normal((3, columns)).astype(np.float32)
        result = subprocess.check_output([binary, shader, str(columns), str(rows), "3"],
                                         input=raw + inputs.tobytes())
        actual = np.frombuffer(result, np.float32).reshape(3, rows)
        expected = inputs @ weights.T
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-5)
        print(name, columns, float(np.max(np.abs(actual - expected))))

if __name__ == "__main__":
    verify(*sys.argv[1:])
