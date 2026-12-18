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
