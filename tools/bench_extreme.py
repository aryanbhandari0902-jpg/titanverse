#!/usr/bin/env python3
"""Titanverse extreme benchmark: workload types, temperature, effort, context,
prefix cache, concurrency, sustained decode. Hits the live OpenAI-compatible API."""
import json, os, time, random, struct, zlib, threading, urllib.request, urllib.error, sys

BASE = os.environ.get("TV_URL", "http://127.0.0.1:8000")
URL = BASE + "/v1/chat/completions"
MODEL = os.environ.get("TV_MODEL", "nemochonk")
OUT = os.environ.get("TV_OUT", "/tmp/titanverse-extreme.json")
results = []

def post(body, timeout=900):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def stream_chat(messages, max_tokens=384, temperature=1.0, extra=None, tools=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "stream": True}
    if tools: body["tools"] = tools
    if extra: body.update(extra)
    t0 = time.perf_counter()
    with post(body) as r:
        t_first = None; n = 0; t_last = None
        text = ""; reasoning = ""; tool_name = None; tool_args = ""
        in_tool = False
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            now = time.perf_counter()
            try: obj = json.loads(data)
            except Exception: continue
            ch = (obj.get("choices") or [{}])[0]
            d = ch.get("delta", {})
            if d.get("content"):
                if t_first is None: t_first = now
                t_last = now; text += d["content"]; n += 1
            if d.get("reasoning"):
                if t_first is None: t_first = now
                t_last = now; reasoning += d["reasoning"]; n += 1
            if d.get("tool_calls"):
                if t_first is None: t_first = now
                t_last = now; n += 1
                for tc in d["tool_calls"]:
                    fn = tc.get("function", {})
                    if fn.get("name"): tool_name = fn["name"]; in_tool = True
                    if fn.get("arguments"): tool_args += fn["arguments"]
            if ch.get("finish_reason"): pass
        t_end = time.perf_counter()
        decode_s = (t_last - t_first) if (t_last and t_first and t_last > t_first) else 0.0
        return {
            "ttft_s": round((t_first - t0) if t_first else (t_end - t0), 3),
            "total_s": round(t_end - t0, 3),
            "gen_tokens": n,
            "decode_tps": round((n - 1) / decode_s, 1) if decode_s > 0 else 0.0,
            "text": text, "reasoning": reasoning,
            "tool_name": tool_name, "tool_args": tool_args,
        }

def record(name, category, r, note=""):
    row = {"test": name, "category": category, **r, "note": note}
    results.append(row)
    print(f"[{category}] {name}: prompt~? ttft={r['ttft_s']}s decode={r['decode_tps']}tok/s "
          f"gen={r['gen_tokens']} total={r['total_s']}s {note}", flush=True)
    return row

def unique_prompt(n_words):
    return " ".join(f"w{i}_{random.getrandbits(31)}" for i in range(n_words))

def make_png(w, h, quadrants):
    # quadrants: list of 4 (r,g,b) for TL TR BL BR
    hw, hh = w // 2, h // 2
    rows = []
    for y in range(h):
        row = bytearray()
        row.append(0)  # filter none
        for x in range(w):
            qi = (0 if x < hw else 1) + (0 if y < hh else 2)
            row += bytes(quadrants[qi])
        rows.append(bytes(row))
    raw = b"".join(rows)
    def chunk(typ, data):
        c = struct.pack(">I", len(data)) + typ + data
        return c + struct.pack(">I", zlib.crc32(typ + data) & 0xffffffff)
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit RGB
    idat = zlib.compress(raw, 9)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")

U = lambda s: {"role": "user", "content": s}

# ============ 1. WORKLOAD TYPES (T=1.0, effort=high) ============
print("=== WORKLOAD TYPES ===", flush=True)
workloads = [
    ("prose", "Write a ~500-word atmospheric short story about a lighthouse keeper facing a midnight storm. Rich sensory detail."),
    ("code", "Write a Python CLI task manager (add/list/complete/del) with argparse and pytest unit tests. Include docstrings."),
    ("math", "Solve step by step: A tank fills in 6 hours. A second tank fills the same tank in 4 hours. A drain empties it in 8 hours. All three run together. How long to fill the tank? Show your reasoning and give the exact fraction."),
    ("reasoning", "Solve: Alice, Bob, and Carol each have a distinct number from {1,2,3}. Alice's number is not 1. Bob's number is 3 or 1. Carol's number is 2 or 3. Who has which number? Explain the deduction."),
    ("chat", "My flight got delayed and I'm going to miss my connection. Help me think through what to do next. Be concise and practical."),
    ("summarize", "Summarize in 3 bullets the key tradeoffs of training large models on consumer GPUs versus datacenter GPUs, covering memory, interconnect, quantization, and cost."),
    ("translate", "Translate to formal French: 'The inference engine must balance latency and throughput while preserving numerical fidelity under low-precision quantization.'"),
    ("extraction", "Extract as JSON the entities and relations from: 'On March 3rd, Ada Lovelace published notes on Analytical Engine, which Charles Babbage designed, and which included computing the Bernoulli numbers.'"),
]
for name, prompt in workloads:
    r = stream_chat([U(prompt)], max_tokens=512, temperature=1.0, extra={"reasoning_effort": "high"})
    record(name, "workload", r, note=r["text"][:90].replace("\n", " "))

# ============ 2. TOOL CALLING ============
print("=== TOOL CALLING ===", flush=True)
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]
r = stream_chat([U("What's the weather in Paris right now? Use the tool.")],
                max_tokens=256, temperature=1.0, tools=tools, extra={"reasoning_effort": "high"})
record("tool_call_get_weather", "tool", r, note=f"tool={r['tool_name']} args={r['tool_args'][:80]}")

# ============ 3. VISION ============
print("=== VISION ===", flush=True)
png = make_png(256, 256, [(255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 255, 0)])
import base64
data_url = "data:image/png;base64," + base64.b64encode(png).decode()
msg = [{"role": "user", "content": [
    {"type": "text", "text": "Describe the colors in the four quadrants of this image (top-left, top-right, bottom-left, bottom-right)."},
    {"type": "image_url", "image_url": {"url": data_url}}]}]
try:
    r = stream_chat(msg, max_tokens=200, temperature=1.0, extra={"reasoning_effort": "high"})
    record("vision_quadrants", "vision", r, note=r["text"][:90].replace("\n", " "))
except Exception as e:
    record("vision_quadrants", "vision", {"ttft_s": 0, "total_s": 0, "gen_tokens": 0, "decode_tps": 0, "text": "", "reasoning": ""}, note=f"ERROR {e}")

# ============ 4. TEMPERATURE SWEEP ============
print("=== TEMPERATURE ===", flush=True)
tprompt = "Write a short poem about the ocean at dusk."
det_a = det_b = None
for T in (0.0, 0.3, 0.7, 1.0, 1.5):
    r = stream_chat([U(tprompt)], max_tokens=192, temperature=T, extra={"reasoning_effort": "high"})
    record(f"temp_{T}", "temperature", r)
    if T == 0.0:
        det_a = r["text"]
        r2 = stream_chat([U(tprompt)], max_tokens=192, temperature=0.0, extra={"reasoning_effort": "high"})
        det_b = r2["text"]
results.append({"test": "temp0_determinism", "category": "temperature",
                "note": f"identical={det_a == det_b}", "identical": det_a == det_b})
print(f"temp0 deterministic: {det_a == det_b}", flush=True)

# ============ 5. REASONING EFFORT SWEEP ============
print("=== REASONING EFFORT ===", flush=True)
eprompt = "A merchant buys horses for 60 dollars and sells them for 75. Then buys one for 90 and sells for 105. What is the total profit? Think carefully."
for eff in ("none", "low", "high", "max"):
    r = stream_chat([U(eprompt)], max_tokens=512, temperature=1.0, extra={"reasoning_effort": eff})
    record(f"effort_{eff}", "effort", r, note=f"reasoning_chars={len(r['reasoning'])}")

# ============ 6. CONTEXT / PREFILL SWEEP (cold, unique) ============
print("=== CONTEXT PREFILL ===", flush=True)
for n_words, label in ((400, "1k"), (4000, "10k"), (20000, "50k"), (40000, "100k")):
    p = unique_prompt(n_words)
    r = stream_chat([U(p + "\n\nReply with the single word: ready.")], max_tokens=8, temperature=1.0)
    # estimate prompt tokens from text length (rough): reuse usage not in stream; compute ttft-based
    record(f"prefill_{label}", "context", r, note=f"words={n_words}")

# ============ 7. PREFIX CACHE ============
print("=== PREFIX CACHE ===", flush=True)
warm = unique_prompt(20000)
r_cold = stream_chat([U(warm + "\n\nSummarize the above in one word.")], max_tokens=8, temperature=1.0)
record("cache_cold_50k", "cache", r_cold)
r_warm = stream_chat([U(warm + "\n\nSummarize the above in one word.")], max_tokens=8, temperature=1.0)
record("cache_warm_50k", "cache", r_warm, note=f"speedup_vs_cold={round(r_cold['ttft_s']/r_warm['ttft_s'],1) if r_warm['ttft_s']>0 else 'inf'}x")

# ============ 8. CONCURRENCY (single-stream serialization check) ============
print("=== CONCURRENCY ===", flush=True)
def conc_req(idx, out_list):
    r = stream_chat([U("Count from 1 to 40 slowly, one number per line.")], max_tokens=128, temperature=0.7)
    out_list.append(r)
for nc in (1, 2, 4):
    out_list = []
    threads = [threading.Thread(target=conc_req, args=(i, out_list)) for i in range(nc)]
    t0 = time.perf_counter()
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.perf_counter() - t0
    total_tok = sum(x["gen_tokens"] for x in out_list)
    per_tps = [x["decode_tps"] for x in out_list]
    record(f"conc_{nc}", "concurrency",
           {"ttft_s": 0, "total_s": round(wall, 2), "gen_tokens": total_tok,
            "decode_tps": round(total_tok / wall, 1) if wall > 0 else 0},
           note=f"per_req_tps={per_tps} wall={round(wall,1)}s aggregate_tps={round(total_tok/wall,1)}")

# ============ 9. SUSTAINED DECODE ============
print("=== SUSTAINED DECODE ===", flush=True)
r = stream_chat([U("Write a very detailed 1000-word essay about the history of computation, from the abacus to modern GPUs.")],
                max_tokens=1536, temperature=1.0, extra={"reasoning_effort": "high"})
record("sustained_1536", "sustained", r, note=f"gen={r['gen_tokens']}")

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)
print("DONE", flush=True)
