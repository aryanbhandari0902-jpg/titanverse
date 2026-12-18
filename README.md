<div align="center">

# ⚡ Titanverse

### The purpose-built inference engine for **Mistral 5 Nano (NemoChonk 95B-A7B)** on a **single NVIDIA DGX Spark**

*Pure C++/CUDA · NVFP4 · 1M-token context · MTP speculative decoding · hybrid prefix cache · no Python, no vLLM*

[![Version](https://img.shields.io/badge/version-1.0.1-blue.svg)](https://github.com/aryanbhandari0902-jpg/titanverse/releases)
[![Hardware](https://img.shields.io/badge/hardware-DGX%20Spark%20GB10%20SM121-76b900.svg)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Model](https://img.shields.io/badge/model-Mistral%205%20Nano%2095B--A7B-orange.svg)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
[![Quant](https://img.shields.io/badge/quant-NVFP4%20%2B%20FP8-red.svg)](#-how-the-model-is-quantized)
[![License](https://img.shields.io/badge/license-Mistral%205%20Ecosystem-lightgrey.svg)](#-license--credits)

**57–72 tok/s single-stream decode · 300K-token prefill at 2.2K tok/s · 149K-token prompt resumes in 37 ms · full 1M context · vision + tool calling**

</div>

---

> ## 🎯 TL;DR — what is Titanverse?
>
> **Titanverse** is a from-scratch **C++/CUDA inference engine** that runs **Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)** on **one NVIDIA DGX Spark (GB10, SM121)** — the desktop AI supercomputer.
>
> It is **not** a vLLM/llama.cpp port. Every kernel (NVFP4 GEMM, grouped-MoE, GDP linear attention, DSA sparse attention, MTP drafting, sampling) is hand-written for Blackwell **SM121a**, captured into **CUDA Graphs**, and driven by a single ~4,000-line C++ core with **zero Python runtime**.
>
> **Best for:** self-hosters, agent builders, and researchers who want the *fastest single-user* Mistral 5 Nano experience on a DGX Spark with a **1M-token context** and a **prefix cache that turns a 50-second prefill into a 37 ms resume**.

---

## 📑 Table of contents

1. [Why Titanverse](#-why-titanverse)
2. [What it runs — exact model & checkpoint](#-what-it-runs--exact-model--checkpoint)
3. [Benchmark results (measured, per workload)](#-benchmark-results)
4. [How it is written — full architecture](#-how-it-is-written--full-architecture)
5. [Deep dives](#-deep-dives)
6. [Quick start](#-quick-start)
7. [API reference](#-api-reference)
8. [Scope & limitations](#-scope--limitations-read-this)
9. [FAQ](#-faq)
10. [License & credits](#-license--credits)

---

## 🚀 Why Titanverse

If you own a **DGX Spark** and want to run **Mistral 5 Nano (NemoChonk 95B-A7B)** locally, you have two routes today:

| | Mistral's vLLM fork *(recipe)* | **Titanverse *(this engine)*** |
|---|---|---|
| Runtime | Python + vLLM + FlashInfer | **Pure C++/CUDA, single binary** |
| Decode speed (single stream) | ~51 tok/s | **57–72 tok/s** |
| Multi-user throughput | 121 tok/s @ 4 users *(batched)* | single-stream *(see [scope](#-scope--limitations-read-this))* |
| Context | 1M | **1M** |
| Prefix cache | standard | **hybrid GDP+DSA cache — 149K-token prompt resumes in 37 ms** |
| MTP speculative decode | depth 1 | **depth 1–3, lossless verify + GDP rollback** |
| CUDA Graphs | partial | **full decode + MTP + verify graphs** |
| Install | Docker + patches | **`cmake && ./serve.sh`** |

> **💡 The honest pitch.** Titanverse is **not** trying to win a 4-user throughput benchmark. It is engineered to be the **fastest, lowest-latency, single-stream** Mistral 5 Nano engine on one DGX Spark — with an unusually aggressive **prefix cache** that makes agent/tool workloads (repeated long system prompts + tool schemas) feel instantaneous after the first turn.

**Pick Titanverse if you want:**
- ✅ The snappiest **single-user** Mistral 5 Nano on a DGX Spark
- ✅ **1M-token** context for long documents / agent memory
- ✅ A **prefix cache** that skips re-reading unchanged prompts (37 ms resume)
- ✅ A **dependency-free** C++ binary (no Python, no Docker, no pip)
- ✅ Full **vision**, **tool calling**, and **reasoning-effort** control

---

## 📦 What it runs — exact model & checkpoint

> ### ⚠️ Supported-model scope (read this first)
>
> **Titanverse supports exactly one model family today: Mistral 5 Nano — `NemoChonk-Nano-95B-A7B-Preview` — on a single NVIDIA DGX Spark (GB10, SM121).**
>
> - **One model at a time.** The engine compiles the model's hybrid layer layout, weight arena, and CUDA graphs at startup. It is **not** a multi-model server and cannot hot-swap checkpoints.
> - **One DGX Spark.** Kernels are built exclusively for **SM121a** (`-gencode arch=compute_121a,code=sm_121a`). It will **not** run on RTX 50-series (SM120), Hopper, or datacenter Blackwell without a rebuild.
> - **Single stream.** Requests are serialized on one CUDA stream (see [concurrency](#-concurrency--single-stream-by-design)).

### The checkpoint

| | Detail |
|---|---|
| **Model** | Mistral 5 Nano — **NemoChonk-Nano-95B-A7B-Preview** |
| **Parameters** | **95.2B total**, **6.7B active** per token (Mixture-of-Experts) |
| **Base weights** | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) *(© Mistral AI & NVIDIA)* |
| **NVFP4 checkpoint used** | [sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4) |
| **Local path (reference)** | `~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (~66 GB, 4 safetensors shards) |
| **Tokenizer** | Tekken v15 (`tekken.json`, 262,144 vocab) |
| **Why NVFP4?** | Mistral ships experts in **MXFP4**, which Mistral's reference engine runs only on datacenter Blackwell (SM100/103). The NVFP4 repack moves experts to **NVFP4 (E2M1, block-16, E4M3 scale)** so they run on **SM12x** consumer/workstation 4-bit kernels. **99.325% of expert blocks are bit-exact** after conversion (worst per-matrix relative L2 error 9.4×10⁻⁷). |

> **🙏 Credit.** Mistral AI and NVIDIA trained the model — all credit for Mistral 5 Nano goes to them. The NVFP4 expert repack is by **sojufx** ([checkpoint](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4) · [vLLM recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark)). Titanverse is an **independent engine** that loads these same weights directly — it does not use vLLM.

---

## ⚡ Benchmark results

All numbers below were **measured on a real DGX Spark (GB10, SM121)** serving the live engine over the OpenAI-compatible HTTP API. Reproduce them with [`tools/bench.py`](tools/bench.py). Full raw data in [`BENCHMARKS.md`](BENCHMARKS.md).

> **Test conditions:** `temperature=1.0`, `reasoning_effort=high`, `max_tokens=512`, MTP depth 2, trunk NVFP4, head FP8, prefix cache warm unless noted. Single client unless stated.

### 📝 Decode speed — every workload type, separately

| Workload | Decode speed | Tokens gen. | What was tested |
|---|---:|---:|---|
| **Prose** *(narrative fiction)* | **57.5 tok/s** | 511 | ~500-word atmospheric lighthouse story |
| **Code** *(Python + tests)* | **66.5 tok/s** | 511 | CLI task manager with argparse + pytest |
| **Math** *(multi-step word problem)* | **69.6 tok/s** | 510 | Tank-filling rate problem → exact fraction |
| **Reasoning** *(logic deduction)* | **70.8 tok/s** | 511 | Alice/Bob/Carol constraint puzzle |
| **Chat** *(practical advice)* | **61.1 tok/s** | 511 | Missed-connection decision tree |
| **Summarization** | **58.2 tok/s** | 511 | GPU tradeoffs → 3 bullets |
| **Translation** *(EN → FR)* | **61.3 tok/s** | 319 | Formal technical French |
| **Extraction** *(structured JSON)* | **71.5 tok/s** | 511 | Entity/relation extraction |
| **Tool calling** *(function call)* | **72.4 tok/s** | 96 | `get_weather` call generation |
| **Vision** *(image QA)* | **62.4 tok/s** | 199 | 4-quadrant color description |

> **📈 Takeaway:** decode speed is **57–72 tok/s** across every workload. Structured/code/math/reasoning outputs run fastest (**66–72 tok/s**); free-form prose and summarization run a touch slower (**57–58 tok/s**) because they produce denser, less-predictable tokens (lower MTP acceptance).

### ✅ Quality evidence (the engine is not just fast — it is correct)

| Test | Result |
|---|---|
| Math (tank problem) | ✅ Correct **24/7 hours**, exact fraction, step-by-step |
| Translation (EN→FR) | ✅ Flawless formal French, correct technical terminology |
| Tool calling | ✅ Emitted `get_weather({"city": "Paris", "units": "c"})` — valid JSON, correct schema |
| Vision | ✅ Correctly identified all four quadrants (dark red / green / dark blue / pale yellow) |
| Reasoning puzzle | ✅ Proved `Bob = 1` and found both valid assignments |
| Math @ all effort levels | ✅ `$30` profit correct at `none`/`low`/`high`/`max` |

### 🌡️ Temperature sweep *(speed is temperature-invariant; greedy is deterministic)*

| Temperature | Decode speed | Tokens | Determinism |
|---|---:|---:|---|
| **0.0** *(greedy)* | **54.5 tok/s** | 191 | ✅ **Byte-identical across repeated runs** |
| 0.3 | 54.7 tok/s | 191 | — |
| 0.7 | 53.6 tok/s | 191 | — |
| 1.0 *(Mistral-recommended)* | 52.5 tok/s | 191 | — |
| 1.5 | 52.4 tok/s | 191 | — |

> **💡** Decode speed stays **~52–55 tok/s** regardless of temperature — sampling adds **no** measurable overhead. `temperature=0` is **verified deterministic** (two identical runs produced identical bytes).

### 🧠 Reasoning-effort sweep *(control thinking depth per request)*

| `reasoning_effort` | Decode speed | Tokens | Reasoning length | Answer |
|---|---:|---:|---:|---|
| `none` | 62.8 tok/s | 158 | 466 chars | ✅ $30 |
| `low` | 70.0 tok/s | 170 | 437 chars | ✅ $30 |
| `high` | 63.1 tok/s | 438 | 1,449 chars | ✅ $30 |
| `max` | 69.8 tok/s | 511 | 1,801 chars | ✅ $30 |

> **💡** Per-token speed is constant; higher effort simply emits **more reasoning tokens**. Use `none`/`low` for latency-sensitive chat, `high`/`max` for math & planning.

### 📥 Prefill / prompt-processing speed *(cold, unique prompts)*

| Prompt size | TTFT | Prefill speed |
|---:|---:|---:|
| 2,625 tokens | 0.72 s | **3,646 tok/s** |
| 29,128 tokens | 8.33 s | **3,497 tok/s** |
| 149,700 tokens | 49.4 s | **3,029 tok/s** |
| 300,377 tokens | 136.1 s | **2,206 tok/s** |

> **💡** Prefill peaks around **3.5K tok/s** at 30K–150K tokens and holds **2.2K tok/s** even at **300K tokens** — long-context attention is the only cost.

### ♻️ Prefix cache — the headline feature

| Run | Prompt | TTFT | Cache hit |
|---|---:|---:|---:|
| **Cold** *(first sight)* | 149,685 tokens | **49.7 s** | 0% |
| **Warm** *(identical prompt again)* | 149,685 tokens | **0.037 s** | **100%** |

> ### 🚀 **1,347× faster resume.**
> The hybrid prefix cache snapshots the GDP recurrent state + DSA KV cache at strategic positions. When an agent re-sends the **same long system prompt + tool schema + history**, Titanverse skips the entire prefill and resumes in **milliseconds**. This is why multi-turn agent loops feel instantaneous.

### 👥 Concurrency — *single stream by design*

| Concurrent users | Wall time | Aggregate throughput | Per-request |
|---|---:|---:|---|
| 1 | 1.9 s | 66.0 tok/s | 74.1 tok/s |
| 2 | 3.6 s | 70.3 tok/s | 71.7–72.8 tok/s |
| 4 | 7.0 s | 72.7 tok/s | 67.6–80.5 tok/s |

> **⚠️ Honest note.** Wall time scales **linearly** with user count (1.9s → 3.6s → 7.0s). Titanverse processes **one request at a time** on a single CUDA stream — this is a deliberate design choice that maximizes **single-stream latency** and frees the entire GPU memory for **1M context**. Aggregate throughput stays ~66–73 tok/s. If you need multi-user batching, use the [vLLM recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) (121 tok/s @ 4 users).

### 🔋 Sustained decode & thermals

| Metric | Result |
|---|---|
| Sustained generation | **1,535 tokens @ 61.2 tok/s** over 25.2 s — stable, no drift |
| MTP acceptance | **47–76%** (content-dependent; ~50–70% typical) |
| GPU temp — idle | 61 °C |
| GPU temp — under load | **72 °C** (~64 W) |
| Throttling | **None observed** |

---

## 🏗️ How it is written — full architecture

Titanverse is **~4,000 lines of C++20 + CUDA**, built with CMake, targeting **SM121a** exclusively. There is **no Python, no PyTorch, no vLLM** at runtime. Here is the complete picture.

### 🗺️ High-level data flow

```
                    ┌─────────────────────────────────────────────┐
   HTTP request ───▶│  http_server.cpp  (cpp-httplib)             │
   /v1/chat/...     │   • parse OpenAI-style JSON body            │
                    │   • build tools JSON                        │
                    └───────────────┬─────────────────────────────┘
                                    ▼
                    ┌─────────────────────────────────────────────┐
                    │  TekkenTokenizer (tekken.cpp)               │
                    │   • BPE encode (v15, 262K vocab)            │
                    │   • apply_chat_template()                   │
                    │     <s>[SYSTEM][TOOLS][SETTINGS][INST]...   │
                    └───────────────┬─────────────────────────────┘
                                    ▼
                    ┌─────────────────────────────────────────────┐
                    │  TitanverseEngine::generate (engine.cpp)    │
                    │   1. prefix-cache lookup (LCP match)        │
                    │   2. chunked prefill (3072 tok/chunk)       │
                    │   3. decode loop:                           │
                    │      • MTP draft → verify → rollback        │
                    │      • CUDA Graph launch (zero dispatch)    │
                    │   4. save prefix checkpoints                │
                    └───────────────┬─────────────────────────────┘
                                    ▼
                    ┌─────────────────────────────────────────────┐
                    │  CUDA kernels (*.cu, SM121a)                │
                    │   GDP · DSA · MoE-NVFP4 · MTP · sampling    │
                    │   · vision · quantize · wide-residual       │
                    └───────────────┬─────────────────────────────┘
                                    ▼
                    ┌─────────────────────────────────────────────┐
                    │  parse_mistral_output()  (http_server.cpp)  │
                    │   split reasoning / content / tool_calls    │
                    └───────────────┬─────────────────────────────┘
                                    ▼
                         OpenAI-compatible JSON / SSE
```

### 🧩 Component map

| File | Role |
|---|---|
| `src/main.cpp` | CLI: `run`, `bench`, `profile`, `serve` |
| `src/model/engine.cpp` | **The core** — prefill, decode, MTP speculative loop, prefix cache, CUDA graphs |
| `src/server/http_server.cpp` | OpenAI-compatible HTTP/SSE server + **output parser** |
| `src/tokenizer/tekken.cpp` | Native Tekken v15 BPE tokenizer + chat template |
| `src/core/weights.cpp` | Safetensors loader, NVFP4/FP8/BF16 quantization at load |
| `src/core/config.cpp` | Hybrid layer-pattern parser (40-block trunk) |
| `src/core/kv_cache.cpp` | Per-sequence GDP + DSA + MTP cache state |
| `src/kernels/*.cu` | All hand-written SM121a CUDA kernels |
| `src/core/safetensors.cpp` | Minimal safetensors mmap reader |
| `third_party/` | `httplib.h`, `nlohmann/json.hpp`, `stb_image.h` *(vendored, header-only)* |

### 🧬 The model architecture (what the kernels implement)

NemoChonk is a **hybrid MoE** with a **40-block trunk** (parsed from a 72-char `hybrid_layer_pattern`):

| Sub-system | Count | What it is | Kernel file |
|---|---:|---|---|
| **GDP** *(Gated DeltaProduct linear attention)* | 32 blocks | O(N) linear attention with 3-Householder recurrence, causal conv1d, Mamba2-style gated norm | `gdp.cu` |
| **DSA** *(Dynamic Sparse Attention)* | 8 blocks | DeepSeek-style sparse MQA: 16 Q heads, 1 KV head, top-2048 "lightning indexer", FP8 KV cache | `dsa.cu` |
| **MoE** *(Shortcut-Latent)* | 28 blocks | 512 routed experts, top-10, 768-dim latent, 1 shared expert, clamped squared-ReLU | `moe_nvfp4.cu` |
| **Wide residual** | all blocks | **3-stream** residual with learned read/write/retention logits | `wide_residual.cu` |
| **MTP drafter** | 1 layer | 1-layer multi-token-prediction head (depth 1–3) for speculative decoding | `engine.cpp` |
| **Vision encoder** | 30 layers | Pixtral-style ViT + patch-merge + GELU-tanh adapter | `vision.cu` |

Constants: `dim=3072`, `hidden=12288`, `vocab=262,144`, `max_context=1,048,576`, RMSNorm ε=1e-5, clamped-ReLU limit=16.

### 🔢 How the model is quantized

| Component | Format | Why |
|---|---|---|
| **Routed experts** *(28 layers × 512 + MTP)* | **NVFP4** — E2M1 codes, block-16 E4M3 scales, FP32 per-matrix scale | Runs on SM12x 4-bit tensor cores; 99.325% bit-exact vs source MXFP4 |
| **152 trunk projections** *(attention, GDP, shared/dense FFN, router)* | **NVFP4 W4A16** | Fastest path on GB10 |
| **Remaining trunk linears** | **FP8 W8A16** *(per-row E4M3)* | Higher quality where 4-bit would hurt |
| **LM head / output** | **FP8 → FP32 logits** | 0.805 GB, numerically clean |
| **MTP draft head** | **NVFP4** *(optional)* | 100% lossless because the target verifies every draft token |
| **DSA KV cache** | **FP8** *(UE8M0 power-of-2 block scales)* | Halves KV memory for 1M context |
| **Embeddings / norms / vision** | **BF16** | Byte-for-byte unchanged from release |

Trunk mode is selectable: `--trunk nvfp4` *(default, fastest)* / `fp8` / `bf16` *(reference)*. Head: `--head fp8` *(default)* / `bf16`.

### ⚙️ The engine — `engine.cpp`

The heart of Titanverse. Key machinery:

1. **Chunked prefill.** Long prompts are processed in **3,072-token chunks** through the 40-block trunk, so a 1M-token context never blows up activation memory. All activation workspaces are allocated **once** at init.

2. **CUDA Graphs.** The decode step (`dec1`), the MTP verify step (`ver`, width = 1 + mtp_depth), and each MTP draft (`mtp[1..4]`) are **captured into CUDA Graphs** at init. Decode then launches a single graph — **zero CPU dispatch overhead** per token. Positions feed through *device pointers* (`d_pos_`) so the same graph works at any position.

3. **MTP speculative decoding** *(the speed maker)*. A 1-layer MTP drafter proposes the next `depth` tokens; the target trunk verifies all `W = 1 + depth` positions in **one forward pass**:
   - **Greedy** *(T=0)*: exact match against target argmax → **100% lossless**.
   - **Stochastic** *(T>0)*: **rejection sampling** (`speculative_verify_one_step`) that is **distribution-identical** to running without MTP — speculation never changes the output distribution.
   - On partial acceptance, the **GDP recurrent state is rolled back** to the accepted snapshot (`rollback_gdp_to_snapshot`) so the linear-attention state stays exact.
   - Measured acceptance: **47–76%**.

4. **Hybrid prefix cache** *(the latency killer feature)*. See [deep dive](#-deep-dive--hybrid-prefix-cache).

5. **Vision pipeline.** `image_url` (HTTP, `file://`, or base64 `data:`) → stb_image decode → 30-layer Pixtral encoder → patch-merge → GELU-tanh adapter → BF16 embeddings scattered into the `[IMG]` token slots of the wide residual.

### 🧠 The output parser — `parse_mistral_output()`

Mistral 5 Nano emits a **special-token stream** (`[THINK]…[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`). The server runs a **4-state machine** over the decoded token IDs to split the stream into clean OpenAI fields:

```
ST_CONTENT ──[THINK]──▶ ST_REASONING ──[/THINK]──▶ ST_CONTENT
     │
     └─[TOOL_CALLS]──▶ ST_TOOL_NAME ──[ARGS]──▶ ST_TOOL_ARGS
```

- **Reasoning** → `message.reasoning`
- **Content** → `message.content`
- **Tool calls** → `message.tool_calls[]` *(with generated IDs; supports both single-call and JSON-array multi-call forms)*
- `finish_reason` = `tool_calls` | `stop` | `length`

The same state machine drives the **SSE streaming** path, emitting `reasoning` / `content` / `tool_calls` deltas live.

### 🌐 The HTTP server

`cpp-httplib`-based, **OpenAI-compatible**:
- `GET /health` — status, max_context, prefix-cache stats, vision/tool support
- `GET /v1/models` — model list
- `POST /v1/chat/completions` — chat, **streaming SSE** or JSON, `temperature`/`top_p`/`min_p`/`seed`/`max_tokens`/`reasoning_effort`/`tools`/`image_url`

---

## 🔬 Deep dives

### 🔍 Deep dive — hybrid prefix cache

A transformer's "cache" usually means re-using KV for a shared *prefix*. Titanverse goes further for this **hybrid** model, which has two very different state types:

- **32 GDP layers** are *recurrent* — their state is a fixed-size conv + SSM tensor (**~28.4 MB**), independent of sequence length.
- **8 DSA layers** are *sparse attention* — their state is a growing FP8 KV cache.

So a **`PrefixCheckpoint`** stores, at strategic positions *(system+tools boundary, every 256 prefill tokens, end-of-prompt, end-of-generation)*:
- the exact **32-layer GDP conv + SSM state** (~28.4 MB), and
- the **last trunk hidden** `[3072]` BF16 *(seeds the MTP slot on resume)*.

DSA/MTP KV stays live in the `SequenceCache`. On a new request, the engine finds the **longest-common-prefix** with `cached_tokens_`, restores the GDP state via a fast **D2D copy (~0.10 ms)**, and resumes decoding. A **multi-session LRU pool** *(up to 8 sessions, 16 GiB cap)* protects active long sessions from being evicted by interleaved background requests.

**Result:** a 149,685-token prompt goes from **49.7 s (cold)** to **0.037 s (warm)** — a **1,347× speedup**, 100% cache hit.

### 🔍 Deep dive — MTP speculative decoding (why it is lossless)

Multi-token prediction lets a cheap 1-layer drafter guess the next *N* tokens. The danger with speculation is **changing the output**. Titanverse eliminates that:

- **Greedy:** accept only tokens that exactly match the target's argmax → identical to plain greedy.
- **Sampling:** use **rejection sampling** so the accepted sequence follows the *exact* target distribution → statistically identical to plain sampling.
- **State correctness:** GDP is a recurrence; a rejected draft would corrupt it. Titanverse **snapshots** the GDP state each step and **rolls back** to the last accepted position.

Net effect: **47–76% of draft tokens are accepted**, roughly doubling throughput, with **zero quality loss**.

### 🔍 Deep dive — NVFP4 expert kernels

The 512 routed experts per layer are stored as a **contiguous slab** *(no pointer chasing)*: `w1_codes[512, 4096, 384]`, `w1_scales[512, 4096, 48]`, plus a per-expert FP32 global scale. The fused MoE kernel groups **all token×expert tasks by expert ID** into tiles of up to 32 tokens, so each expert's weights are read **once per tile** — ~10–15× faster grouped GEMM at high token counts. Activations are quantized BF16 → NVFP4 per-token in registers.

---

## 🚀 Quick start

> **Requirements:** one **NVIDIA DGX Spark** *(GB10, SM121)* · CUDA toolkit ≥ 12.8 · CMake ≥ 3.24 · a recent C++20 compiler.

```bash
# 1. Clone
git clone https://github.com/aryanbhandari0902-jpg/titanverse.git
cd titanverse

# 2. Download the NVFP4 checkpoint (~66 GB)
huggingface-cli download sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4 \
  --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4

# 3. Build
cmake -S . -B build
cmake --build build -j
./build/test_kernels          # sanity-check the SM121a kernels

# 4. Configure & serve
cp config/serve.env.example config/serve.env   # set MODEL_DIR
./serve.sh start
```

The server is now at `http://localhost:8000/v1`. Manage it with `./serve.sh {start|stop|status|logs|rebuild}`.

**One-shot CLI** *(no server)*:
```bash
./build/titanverse run --prompt "Explain NVFP4 quantization in two sentences." --temp 0 --effort high
./build/titanverse bench                 # built-in code + prose benchmark
./build/titanverse profile               # per-kernel decode-step profiler
```

---

## 🔌 API reference

`POST /v1/chat/completions` — OpenAI-compatible.

| Field | Type | Default | Notes |
|---|---|---|---|
| `messages` | array | — | `system` / `user` / `assistant` / `tool`; multimodal `image_url` supported |
| `temperature` | float | `1.0` | `0` = greedy *(deterministic)* |
| `top_p` | float | `1.0` | |
| `min_p` | float | `0.005` | Mistral-recommended |
| `max_tokens` | int | `512` | |
| `seed` | int | random | |
| `stream` | bool | `false` | SSE streaming with `reasoning`/`content`/`tool_calls` deltas |
| `reasoning_effort` | string | `high` | `none` / `low` / `high` / `max` *(aliases: `off`, `minimal`, `xhigh`)* |
| `tools` | array | — | OpenAI function-calling schema |

**Response** includes `message.content`, `message.reasoning` *(when effort > none)*, `message.tool_calls[]`, and `usage.prompt_tokens_details.cached_tokens` *(prefix-cache hits)*.

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nemochonk",
  "messages": [{"role": "user", "content": "Write a haiku about CUDA kernels."}],
  "temperature": 1.0, "reasoning_effort": "low", "max_tokens": 200
}'
```

---

## ⚠️ Scope & limitations *(read this)*

> **Titanverse is deliberately narrow. That is the point.**

| | Supported? |
|---|---|
| **Model** | ✅ Mistral 5 Nano — `NemoChonk-Nano-95B-A7B-Preview` **only** |
| **Hardware** | ✅ **One DGX Spark** *(GB10, SM121a)* only |
| **Concurrent models** | ❌ One model per process — no hot-swap |
| **Other GPUs** | ❌ Not SM120 *(RTX 50-series)*, Hopper, or datacenter Blackwell without a rebuild |
| **Multi-user batching** | ❌ Single stream — requests serialize *(use the [vLLM recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) for 4-user batching)* |
| **Context** | ✅ Up to **1M tokens** |
| **Vision / tools / reasoning** | ✅ All supported |

**Why so narrow?** A single-model, single-GPU engine can bake in the exact layer layout, weight arena, and CUDA graphs at compile/startup time — no dynamic dispatch, no abstraction tax. That is how Titanverse hits the lowest single-stream latency and a 1M-token context on a 128 GB desktop.

---

## ❓ FAQ

**Is Titanverse better than vLLM for Mistral 5 Nano on a DGX Spark?**
For **single-user latency**, yes — Titanverse delivers **57–72 tok/s** single-stream with a **prefix cache that resumes a 149K-token prompt in 37 ms**, plus a dependency-free C++ binary. For **multi-user throughput**, the [vLLM recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) batches to **121 tok/s @ 4 users**. They solve different problems.

**Which exact model does Titanverse run?**
Mistral 5 Nano — **NemoChonk-Nano-95B-A7B-Preview** *(95.2B total / 6.7B active MoE)*, using the **NVFP4** checkpoint [`sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4`](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4).

**Does it need Python or vLLM?**
No. Titanverse is a **pure C++/CUDA binary**. The only runtime dependencies are the CUDA toolkit and three vendored header-only libraries *(cpp-httplib, nlohmann/json, stb_image)*.

**How long is the context?**
Up to **1,048,576 tokens** *(1M)*. Prefill holds **2.2K tok/s** even at 300K tokens.

**Is speculative decoding lossy?**
No. MTP uses **exact-match verify** *(greedy)* or **rejection sampling** *(stochastic)* — the output is identical / distribution-identical to running without MTP, with GDP state rollback for correctness.

**Does temperature affect speed?**
No. Decode stays **~52–55 tok/s** across `temperature` 0.0–1.5. `temperature=0` is verified deterministic.

**Can I run two models or multiple DGX Sparks?**
Not today. Titanverse is **one model on one DGX Spark**. Multi-GPU / multi-model is out of scope by design.

---

## 📄 License & credits

- **Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)** is © **Mistral AI** & **NVIDIA**, released under the **Mistral 5 Ecosystem Open-Weight License**. All credit for the model goes to them. See the [base model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- **NVFP4 expert repack** by **sojufx** — [checkpoint](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4) · [vLLM recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark).
- **Titanverse engine** — this repository. Independent C++/CUDA implementation; does not use vLLM.
- Vendored third-party headers: [cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT), [nlohmann/json](https://github.com/nlohmann/json) (MIT), [stb_image](https://github.com/nothings/stb) (MIT/OR).

<div align="center">

**⭐ If Titanverse powers your DGX Spark, star the repo — it helps other Mistral 5 Nano self-hosters find it.**

*Built for the DGX Spark community. Not affiliated with Mistral AI or NVIDIA.*

</div>
