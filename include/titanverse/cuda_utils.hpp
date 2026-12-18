#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>

#define TV_CUDA_CHECK(call)                                                                 \
    do {                                                                                    \
        cudaError_t err__ = (call);                                                         \
        if (err__ != cudaSuccess) {                                                         \
            fprintf(stderr, "[TITANVERSE CUDA ERROR] %s:%d: %s (%d)\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err__), (int)err__);             \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

#define TV_CUBLAS_CHECK(call)                                                               \
    do {                                                                                    \
        cublasStatus_t st__ = (call);                                                       \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                \
            fprintf(stderr, "[TITANVERSE CUBLAS ERROR] %s:%d: status=%d\n",                 \
                    __FILE__, __LINE__, (int)st__);                                         \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace titanverse {

inline size_t align_up(size_t n, size_t align = 256) {
    return (n + align - 1) & ~(align - 1);
}

// Simple contiguous GPU slab allocator for zero-fragmentation weight storage
class GpuArena {
public:
    GpuArena() = default;
    ~GpuArena() { reset(); }

    GpuArena(const GpuArena&) = delete;
    GpuArena& operator=(const GpuArena&) = delete;

    GpuArena(GpuArena&& o) noexcept : base_(o.base_), cap_(o.cap_), off_(o.off_) {
        o.base_ = nullptr; o.cap_ = 0; o.off_ = 0;
    }
    GpuArena& operator=(GpuArena&& o) noexcept {
        if (this != &o) {
            reset();
            base_ = o.base_; cap_ = o.cap_; off_ = o.off_;
            o.base_ = nullptr; o.cap_ = 0; o.off_ = 0;
        }
        return *this;
    }

    void init(size_t bytes) {
        reset();
        cap_ = align_up(bytes, 4096);
        TV_CUDA_CHECK(cudaMalloc(&base_, cap_));
        off_ = 0;
    }

    void reset() {
        if (base_) {
            cudaFree(base_);
            base_ = nullptr;
        }
        cap_ = 0;
        off_ = 0;
    }

    void* alloc(size_t bytes, size_t align = 256) {
        size_t pos = align_up(off_, align);
        if (pos + bytes > cap_) {
            fprintf(stderr, "[TITANVERSE] GpuArena OOM: need %zu, have %zu / %zu\n",
                    pos + bytes, cap_ - pos, cap_);
            std::abort();
        }
        void* p = static_cast<uint8_t*>(base_) + pos;
        off_ = pos + bytes;
        return p;
    }

    template <typename T>
    T* alloc_t(size_t count, size_t align = 256) {
        return static_cast<T*>(alloc(count * sizeof(T), align));
    }

    size_t used() const { return off_; }
    size_t capacity() const { return cap_; }
    void* base() const { return base_; }

private:
    void* base_ = nullptr;
    size_t cap_ = 0;
    size_t off_ = 0;
};

struct GpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    GpuBuf() = default;
    explicit GpuBuf(size_t n) { alloc(n); }
    ~GpuBuf() { free(); }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    GpuBuf& operator=(GpuBuf&& o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n > 0) {
            TV_CUDA_CHECK(cudaMalloc(&ptr, n));
            bytes = n;
        }
    }
    void zero(cudaStream_t stream = nullptr) {
        if (ptr && bytes) TV_CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, stream));
    }
    void free() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
    template <typename T> T* as() const { return static_cast<T*>(ptr); }
};

}  // namespace titanverse
