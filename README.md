# Titanverse

CUDA inference engine for NVIDIA DGX Spark GB10 (Blackwell sm_121a).

## Build

```bash
cmake -S . -B build
cmake --build build -j
./build/test_kernels
```

## Serve

```bash
cp config/serve.env.example config/serve.env
# Edit config/serve.env, especially MODEL_DIR
./serve.sh start
```

Use `./serve.sh status`, `./serve.sh stop`, or `./serve.sh logs` to manage the server.

The server exposes an OpenAI-compatible API at `http://localhost:8000/v1`
(`POST /v1/chat/completions` with streaming, `temperature`, `seed`, and
`reasoning_effort`).

## Benchmarks

See [BENCHMARKS.md](BENCHMARKS.md) for measured prefill/decode speeds, prefix
cache speedup, temperature behavior, and thermals on DGX Spark. Reproduce with
`python3 tools/bench.py` against a running server.
