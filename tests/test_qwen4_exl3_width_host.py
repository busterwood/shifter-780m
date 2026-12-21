#!/usr/bin/env python3
"""Host-only synthetic fixture test for Qwen4 EXL3 expert-width rejection.

Zero weight downloads, zero GPU touch, zero package installs (stdlib + numpy only).
"""
import json
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_safetensors(path: str, tensors: dict):
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int16): "I16",
        np.dtype(np.uint16): "U16",
        np.dtype(np.int32): "I32",
    }
    header = {}
    chunks = []
    off = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        dt = dtype_map[arr.dtype]
        raw = arr.tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(raw)],
        }
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def build_bad_width_qwen4(out_dir: str, expert_words: int):
    """Minimal Qwen4 config + tensors reaching the expert registration loop.

    Expert 0's gate_proj trellis has `expert_words` words per tile: 56 = 3.5
    bits a weight (fractional), 32 = 2-bit, 96 = 6-bit. All must be refused.
    """
    os.makedirs(out_dir, exist_ok=True)
    H, V, F = 256, 8, 128
    cfg = {
        "model_type": "qwen4_moe_text",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": H,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "num_experts": 1,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": F,
            "shared_expert_intermediate_size": F,
            "vocab_size": V,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000.0},
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 1,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 8,
            "indexer_n_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "layer_types": ["full_attention"],
        },
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 3.5, "head_bits": 3},
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f)

    rng = np.random.default_rng(20261221)
    # Token embedding: G=1 group of 97 words (6-bit ngram codec), signs [1, 256].
    emb = rng.integers(-32768, 32767, size=(V, 97), dtype=np.int16)
    signs = np.full((1, 256), 0.25, dtype=np.float16)
    # Output head: 3-bit EXL3, padded N=128.
    head = rng.integers(-32768, 32767, size=(H // 16, 128 // 16, 48), dtype=np.int16)
    head_suh = np.full(H, 0.5, dtype=np.float16)
    head_svh = np.full(128, 0.5, dtype=np.float16)
    # Invalid expert gate_proj width (fractional / below / above the 3-5 range).
    bad = rng.integers(-32768, 32767, size=(H // 16, F // 16, expert_words), dtype=np.int16)
    suh = np.full(H, 0.5, dtype=np.float16)
    svh = np.full(F, 0.5, dtype=np.float16)
    tensors = {
        "model.language_model.embed_tokens.trellis": emb,
        "model.language_model.embed_tokens.signs": signs,
        "lm_head.trellis": head,
        "lm_head.suh": head_suh,
        "lm_head.svh": head_svh,
        "model.language_model.layers.0.mlp.experts.0.gate_proj.trellis": bad,
        "model.language_model.layers.0.mlp.experts.0.gate_proj.suh": suh,
        "model.language_model.layers.0.mlp.experts.0.gate_proj.svh": svh,
    }
    write_safetensors(os.path.join(out_dir, "model.safetensors"), tensors)
    index = {"weight_map": {k: "model.safetensors" for k in tensors}}
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f)


def main():
    tmp = tempfile.mkdtemp(prefix="shifter_qwen4_width_test_")
    try:
        bad_dirs = []
        for label, words in (("frac_3_5bpw", 56), ("low_2bit", 32), ("high_6bit", 96)):
            d = os.path.join(tmp, "bad_qwen4_" + label)
            build_bad_width_qwen4(d, words)
            bad_dirs.append(d)
        ckpt_o = os.path.join(REPO, "build", "checkpoint.o")
        loader_o = os.path.join(REPO, "build", "exl3_loader.o")
        if not (os.path.exists(ckpt_o) and os.path.exists(loader_o)):
            print("SKIP: build/checkpoint.o or build/exl3_loader.o missing (run make first)")
            return
        bin_path = os.path.join(tmp, "test_qwen4_exl3_width_loader")
        cmd = [
            "g++", "-O2", "-std=c++20", "-Wall", "-Wextra",
            f"-I{os.path.join(REPO, 'third_party')}",
            os.path.join(REPO, "tests", "test_qwen4_exl3_width_loader.cpp"),
            ckpt_o,
            loader_o,
            "-o", bin_path,
        ]
        subprocess.run(cmd, check=True)
        for d in bad_dirs:
            subprocess.run([bin_path, d], check=True)
        print("ALL QWEN4 EXL3 WIDTH HOST TESTS PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
