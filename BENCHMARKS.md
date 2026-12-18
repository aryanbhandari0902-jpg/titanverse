# Titanverse Benchmarks

Measured on **NVIDIA DGX Spark (GB10, sm_121a)** serving **NemoChonk-Nano-95B-A7B-Preview-NVFP4**
(MoE, 95B total / 7B active), trunk NVFP4, head FP8, MTP depth 2, max context 1,048,576.

Reproduce with `python3 tools/bench.py` against a running server (see `serve.sh`).

## Prefill (cold cache, unique prompts)

| Prompt tokens | TTFT | Prefill speed |
|---:|---:|---:|
| 3,350 | 1.06 s | 3,168 tok/s |
| 14,434 | 4.04 s | 3,574 tok/s |
| 60,766 | 17.8 s | 3,412 tok/s |
| 245,932 | 96.8 s | 2,540 tok/s |

Prefill peaks around **3.5K tok/s** at 14K–60K prompts; long-context attention
(246K tokens) reduces it to ~2.5K tok/s.

## Decode (streaming, temperature 1.0)

| Scenario | Prompt | Output | Decode speed | MTP acceptance |
|---|---:|---:|---:|---:|
| Short context | 3.4K | 32 | 54 tok/s | 47% |
| Medium context | 14.4K | 32 | 64 tok/s | 61% |
| Long context | 60.8K | 32 | 57 tok/s | 53% |
| Very long context | 245.9K | 32 | 52 tok/s | 61% |
| 30K prompt, 512 out | 29.9K | 494 | 62 tok/s | 59% |
| Short prompt (24 tok) | 24 | 53–60 | 68–76 tok/s | 63–76% |

Single-stream decode is **~52–76 tok/s** depending on context length and MTP
acceptance. The engine serializes requests (single GPU stream); concurrent
clients queue.

## Temperature behavior

- `temperature=0` (greedy, fixed seed): **identical output across repeated runs** — deterministic.
- `temperature=1.0`: outputs vary between runs as expected; decode speed is
  unchanged by temperature (68–76 tok/s on short prompts at both T=0 and T=1).

## Prefix caching

| Run | Prompt | TTFT |
|---|---:|---:|
| Cold (first sight) | 245,897 tokens | 97.3 s |
| Warm (identical prompt again) | 245,897 tokens | **39 ms** |

The hybrid prefix cache turns a 97-second cold prefill into a **39 ms resume**
(~2,500× faster) for repeated long contexts (system prompts, tool schemas,
agent histories).

## Thermals (GB10)

| State | GPU temp | Power |
|---|---:|---:|
| Idle | 61 °C | 15 W |
| Under decode load | 70–72 °C | ~64 W |

Well within thermal headroom; no throttling observed during benchmark runs.
