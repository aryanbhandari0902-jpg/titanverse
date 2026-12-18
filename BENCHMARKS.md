# Titanverse Benchmarks

All numbers **measured on a real NVIDIA DGX Spark (GB10, SM121)** serving the live
engine over the OpenAI-compatible HTTP API.

**Engine config:** Mistral 5 Nano `NemoChonk-Nano-95B-A7B-Preview` (NVFP4 experts,
mixed NVFP4/FP8 trunk, FP8 head), MTP depth 2, max context 1,048,576, prefix cache on.

**Reproduce:**
```bash
# start the server first (./serve.sh start), then:
python3 tools/bench.py            # core prefill/decode/temp/cache suite
python3 tools/bench_extreme.py    # full workload + effort + context + concurrency suite
```
Raw outputs land in `/tmp/titanverse-bench.json` and `/tmp/titanverse-extreme.json`.

---

## 1. Decode speed by workload *(temperature 1.0, reasoning_effort high)*

| Workload | Decode | Tokens | MTP acceptance* |
|---|---:|---:|---:|
| Prose (narrative) | 57.5 tok/s | 511 | ~51% |
| Code (Python + pytest) | 66.5 tok/s | 511 | ~47% |
| Math (word problem) | 69.6 tok/s | 510 | ~52% |
| Reasoning (logic) | 70.8 tok/s | 511 | ~69% |
| Chat (advice) | 61.1 tok/s | 511 | — |
| Summarization | 58.2 tok/s | 511 | — |
| Translation (EN→FR) | 61.3 tok/s | 319 | — |
| Extraction (JSON) | 71.5 tok/s | 511 | — |
| Tool calling | 72.4 tok/s | 96 | ~76% |
| Vision (image QA) | 62.4 tok/s | 199 | ~53% |

\* MTP acceptance varies by content; observed range **47–76%**, ~50–70% typical.

**Quality checks passed:** math → exact `24/7` fraction; translation → flawless formal
French; tool call → valid `get_weather({"city":"Paris","units":"c"})`; vision → all four
quadrants correct; reasoning puzzle → correct deduction.

## 2. Temperature sweep *(poem, 192 tokens)*

| T | Decode | Determinism |
|---:|---:|---|
| 0.0 | 54.5 tok/s | ✅ byte-identical across runs |
| 0.3 | 54.7 tok/s | — |
| 0.7 | 53.6 tok/s | — |
| 1.0 | 52.5 tok/s | — |
| 1.5 | 52.4 tok/s | — |

Speed is **temperature-invariant** (~52–55 tok/s). Greedy (`T=0`) is verified deterministic.

## 3. Reasoning-effort sweep *(math, per-request)*

| effort | Decode | Tokens | Reasoning | Answer |
|---|---:|---:|---:|---|
| none | 62.8 tok/s | 158 | 466 ch | ✅ |
| low | 70.0 tok/s | 170 | 437 ch | ✅ |
| high | 63.1 tok/s | 438 | 1,449 ch | ✅ |
| max | 69.8 tok/s | 511 | 1,801 ch | ✅ |

Per-token speed constant; higher effort emits more reasoning tokens.

## 4. Prefill / context *(cold, unique prompts)*

| Prompt tokens | TTFT | Prefill |
|---:|---:|---:|
| 2,625 | 0.72 s | 3,646 tok/s |
| 29,128 | 8.33 s | 3,497 tok/s |
| 149,700 | 49.4 s | 3,029 tok/s |
| 300,377 | 136.1 s | 2,206 tok/s |

## 5. Prefix cache

| Run | Prompt | TTFT | Hit |
|---|---:|---:|---:|
| Cold | 149,685 | 49.7 s | 0% |
| Warm (identical) | 149,685 | **0.037 s** | **100%** |

**1,347× faster resume.**

## 6. Concurrency *(single stream — requests serialize)*

| Users | Wall | Aggregate |
|---:|---:|---:|
| 1 | 1.9 s | 66.0 tok/s |
| 2 | 3.6 s | 70.3 tok/s |
| 4 | 7.0 s | 72.7 tok/s |

Wall time scales linearly → one request at a time. Aggregate stays ~66–73 tok/s.

## 7. Sustained decode & thermals

- **1,535 tokens @ 61.2 tok/s** over 25.2 s — stable, no drift.
- GPU: **61 °C idle → 72 °C under load** (~64 W). **No throttling.**

---

## Reference: vLLM recipe comparison

The [vLLM DGX Spark recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark)
for the same checkpoint reports **50.8 tok/s single, 121 tok/s @ 4 users**. Titanverse
trades multi-user batching for **higher single-stream speed + a far more aggressive prefix
cache**. See the [README comparison table](README.md#-why-titanverse).
