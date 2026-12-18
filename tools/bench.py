#!/usr/bin/env python3
"""Titanverse benchmark: prefill, decode, temperature, prefix cache."""
import json, os, time, random, subprocess, threading, urllib.request, sys

URL = os.environ.get("TITANVERSE_URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = os.environ.get("TITANVERSE_MODEL", "nemochonk")
results = []

def gpu_sample(stop_evt):
    out = []
    while not stop_evt.is_set():
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                out.append(r.stdout.strip())
        except Exception:
            pass
        stop_evt.wait(2)
    with open("/tmp/titanverse-gpu-samples.txt", "w") as f:
        f.write("\n".join(out))
    return out

def unique_prompt(n_tokens):
    return " ".join(f"w{i}_{random.getrandbits(31)}" for i in range(n_tokens))

def chat(prompt, max_tokens=32, temperature=1.0, stream=True, extra=None):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "stream": stream}
    if extra: body.update(extra)
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.load(r)
        t1 = time.perf_counter()
        usage = resp.get("usage", {})
        return {"ttft_s": t1 - t0, "total_s": t1 - t0, "gen_tokens": usage.get("completion_tokens", 0),
                "prompt_tokens": usage.get("prompt_tokens", 0), "text": resp["choices"][0]["message"].get("content", "")}
    with urllib.request.urlopen(req, timeout=600) as r:
        t_first = None; n_chunks = 0; t_last = None; text = ""
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            now = time.perf_counter()
            try: obj = json.loads(data)
            except Exception: continue
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta", {})
            if delta.get("content") or delta.get("reasoning"):
                if t_first is None: t_first = now
                t_last = now
                text += delta.get("content", "") or ""
                n_chunks += 1
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
                pt = usage.get("prompt_tokens", 0)
        t_end = time.perf_counter()
        gen = max(n_chunks, 1)
        decode_s = (t_last - t_first) if t_last and t_first and t_last > t_first else 0.0
        return {"ttft_s": (t_first - t0) if t_first else (t_end - t0),
                "total_s": t_end - t0, "gen_tokens": gen, "prompt_tokens": pt,
                "decode_s": decode_s, "decode_tps": (gen - 1) / decode_s if decode_s > 0 else 0.0,
                "text": text[:120]}

def run(name, prompt, **kw):
    r = chat(prompt, **kw)
    r["name"] = name
    results.append(r)
    pt = r.get("prompt_tokens", 0)
    prefill_tps = pt / r["ttft_s"] if r["ttft_s"] > 0 else 0
    print(f"{name}: prompt={pt} ttft={r['ttft_s']*1000:.0f}ms prefill={prefill_tps:.0f}tok/s "
          f"gen={r['gen_tokens']} decode={r.get('decode_tps',0):.1f}tok/s total={r['total_s']:.1f}s", flush=True)
    return r

stop = threading.Event()
gpu_thread = threading.Thread(target=gpu_sample, args=(stop,))
gpu_thread.start()

# 1. Cold prefill sweep (unique prompts defeat prefix cache)
for n in (512, 2048, 8192, 32768):
    run(f"prefill_{n}", unique_prompt(n), max_tokens=32)

# 2. Decode speed (4K prompt, 512 tokens out)
run("decode_4k_t1.0", unique_prompt(4096), max_tokens=512, temperature=1.0)

# 3. Temperature: greedy determinism + sampling behavior
g_prompt = "Write exactly one sentence about the sea."
a = chat(g_prompt, max_tokens=64, temperature=0.0, extra={"seed": 42})
b = chat(g_prompt, max_tokens=64, temperature=0.0, extra={"seed": 42})
c = chat(g_prompt, max_tokens=64, temperature=1.0, extra={"seed": 42})
d = chat(g_prompt, max_tokens=64, temperature=1.0, extra={"seed": 99})
greedy_same = a["text"] == b["text"]
print(f"temp0_greedy_identical={greedy_same}", flush=True)
results.append({"name": "temp_greedy_1", **a, "decode_tps": 0})
results.append({"name": "temp_greedy_2", **b, "decode_tps": 0})
results.append({"name": "temp_sample_1", **c, "decode_tps": 0})
results.append({"name": "temp_sample_2", **d, "decode_tps": 0})
results.append({"name": "temp_note", "greedy_identical": greedy_same,
                "sample_diff": c["text"] != d["text"]})

# 4. Prefix cache: same 32K prompt twice (2nd should hit cache)
warm = unique_prompt(32768)
run("cache_cold_32k", warm, max_tokens=8)
run("cache_warm_32k", warm, max_tokens=8)

stop.set(); gpu_thread.join()
with open("/tmp/titanverse-bench.json", "w") as f:
    json.dump(results, f, indent=2)
print("DONE")
