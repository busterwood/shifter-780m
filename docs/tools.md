# Development tools (`shifter_tools`)

The `shifter_tools` package ships inside the `shifter-780m` distribution next to
`shifter_serve`. It collects the project's development and maintenance scripts:
reference oracles, checkpoint packers and patchers, verifiers, MTP-draft vocabulary
builders, and inspection/benchmark helpers. None of it is required to run the server —
`shifter_tools` depends on `shifter_serve`, never the other way around — so packagers may
ship it as an optional subpackage.

## Running a tool

Every tool is a module in the package, so run it with the interpreter's module flag:

```
python -m shifter_tools.<tool> [options]
```

After `uv sync` (or `pip install -e .`) the package lives in `.venv`:

```
.venv/bin/python -m shifter_tools.gguf_dump path/to/model.gguf --tensors
```

Any interpreter with the distribution installed works the same way. Each module's
docstring documents its inputs and options; the argparse-based tools also answer
`--help`.

> The C++ converters (`tools/make_shi4.cpp`, `tools/convert_*_shi4.cpp`) are built by the
> `Makefile` and are not part of this package.

## Tool reference

### Reference oracles

| Tool | Description |
| --- | --- |
| `qwen4_ref` | Exact NumPy float64 reference oracle for Qwen4-35B-A3B (SHI4 + I8 + SSD PLE engram). |
| `inkling_ref` | Float64 reference oracle for Inkling-2-Mini over a Shifter SHI4+I8 GGUF. |
| `dspark_ref` | Reference oracle for Inkling-2-Mini DSpark on `Inkling-2-Mini-SHI4.gguf`. |
| `a4ref` | NumPy reference of Shifter's A4 three-product profile for one SHI4 weight. |

### Checkpoint packing & patching

| Tool | Description |
| --- | --- |
| `assemble_shi4` | Assemble a SHI4 checkpoint: the SQ4 GGUF with the weights fitted by `make_shi4`. |
| `pack_qwen4_shi4` | Pack a Qwen4-35B-A3B SHI4+I8 checkpoint from `convert_qwen4_shi4` parts. |
| `pack_inkling_shi4` | Pack an Inkling-2-Mini SHI4+I8 checkpoint from `convert_inkling_shi4` parts. |
| `pack_dspark` | Pack Inkling-2-Mini-dspark (`mtp.safetensors`) into a compact GGUF v3 draft checkpoint. |
| `patch_qwen4_sq6_head` | Replace `text.output_head` in an existing Shifter Qwen4 GGUF. |
| `patch_qwen4_mtp` | Patch all MTP (`mtp.*`) tensors in an existing Shifter Qwen4 GGUF. |

### Verification & cross-checks

| Tool | Description |
| --- | --- |
| `verify_inkling_shi4` | Verify an Inkling-2-Mini SHI4+I8 checkpoint against its source GGUF. |
| `check_mapping` | Check `make_shi4`'s BF16 → model-map row mapping against the SQ4 checkpoint. |
| `check_ggml_ref` | Cross-check `src/ggml_ref.hpp` against gguf-py's reference dequantizers. |
| `trace_compare` | Per-layer residual comparison: GPU trace (`engine --trace`) vs the reference. |

### MTP draft vocabulary

| Tool | Description |
| --- | --- |
| `build_mtp_vocab` | Build a language-specific MTP draft shortlist for `ENGINE_MTP_VOCAB_FILE`. |
| `build_qwen4_cyrillic_vocab` | Build a Cyrillic-aware Qwen4 MTP proposal order without reading conversations. |
| `build_qwen36_cyrillic_vocab` | Generate a Qwen3.6 MTP shortlist from GGUF metadata; never reads weight tensors. |
| `mtp_vocab_sources` | Convert the public datasets behind `vocab/qwen4_mtp_it.txt` into plain text. |

### Inspection, benchmarking & charts

| Tool | Description |
| --- | --- |
| `gguf_dump` | Dump a GGUF v3 header: metadata (long values abbreviated) and tensor table. |
| `bench_ctx_curve` | Measure Qwen4 prefill, incremental prefill, decode, and snapshot curves. |
| `eval_compaction` | Evaluation harness for transparent context compaction. |
| `gen_charts` | Generate light and dark SVG bar charts for `README.md`. |

See [`docs/mtp-vocab.md`](mtp-vocab.md) for the MTP vocabulary workflow, and the
per-model docs ([`qwen4.md`](qwen4.md), [`inkling2.md`](inkling2.md),
[`qwen36.md`](qwen36.md)) for the oracle and conversion tooling in context.