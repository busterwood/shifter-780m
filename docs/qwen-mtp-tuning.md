# Measuring Qwen proposal coverage

A small draft head can exclude tokens that the target would often select.
The two utilities below preserve the selected baseline IDs, then add tokens
containing Cyrillic characters. They work from model metadata alone. They
do not inspect chat history or change model weights. Other languages may
benefit from the existing frequency-based [vocabulary builder](mtp-vocab.md).

Run from the checkout using the same Python environment as the server.
Choose a fresh output path and regenerate the list for each tokenizer.

```sh
python tools/build_qwen4_cyrillic_vocab.py --tokenizer "$MODEL/tokenizer.json" \
    --base-size 65536 --size 83768 --out q4.txt
python tools/build_qwen36_cyrillic_vocab.py --model "$SQ4_MODEL" \
    --base-size 65536 --out q36.txt
```

For Qwen4 EXL3 set `ENGINE_MTP_VOCAB_FILE` to the absolute path of
`q4.txt` and pass `--mtp-vocab 83768` to serve.py. Qwen3.6 reads the
embedded proposal table from its Shifter SQ4 GGUF. Set
`ENGINE_MTP_VOCAB_FILE` to the absolute path of `q36.txt` and pass the
reported aligned size as `--mtp-vocab`. The two
engines prioritize different control IDs. Do not mix their lists.

Start with `--spec-k 3`. Compare with the default at the same context
length and clock settings. Use both code and natural language, preserve
the same input token IDs, and check acceptance and wall time. Compare
greedy output against `--spec-k 0` separately. Speculative verification
can differ numerically from sequential execution. A higher acceptance
rate alone does not establish a speed or quality improvement.

The following independent Qwen4 switches default to off. They adapt
the kernels from [PR #46](https://github.com/busterwood/shifter-780m/pull/46)
to the native Qwen4 path. They do not require a separate GGUF loader.

| Setting | Change |
| --- | --- |
| `QWEN4_I8_ILP=1` | Unroll independent batched INT8 projection loads |
| `QWEN4_HC_SPLIT=1` | Split the hyper-connection projection work |
| `QWEN4_GDN_SPLIT=1` | Separate the recurrent update from normalization and gating |

The [Flash Next](flash-next.md) executor uses a separate draft graph.
Inkling uses DSpark. Neither consumes these Qwen vocabulary files.

## Server measurements

A JSON response and the end of a streaming response both carry
`timings`. Add `cache_n` and `prompt_n` for the whole prompt. Only
`prompt_n` contributes to prompt speed. Decode speed counts
`max(predicted_n - 1, 0)` timed steps. Token usage still includes the
first token produced by the prefill logits.

With speculative decoding, `draft_n` counts proposals, `draft_n_accepted`
counts accepted proposals and `draft_rounds` counts rounds with at least
one proposal. A call that falls back to a target-only step adds no round.
The worker's `/metrics` endpoint exposes cumulative counters and the latest
prompt and decode rates. For instance, divide the change in
`shifter_draft_n_accepted_total` by the change in
`shifter_draft_rounds_total` over the same interval for accepted tokens
per round. Ignore intervals with zero rounds or a worker restart.
