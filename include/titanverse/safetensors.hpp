#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace titanverse {

enum class TensorDType : uint8_t {
    UNKNOWN = 0,
    BF16,
    F16,
    F32,
    F8_E4M3,
    U8,
    I32,
};

struct TensorInfo {
    std::string name;
    TensorDType dtype = TensorDType::UNKNOWN;
    std::vector<int64_t> shape;
    int shard_idx = -1;
    size_t data_offset = 0;  // offset from start of mmap shard file
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

struct MappedShard {
    std::string path;
    int fd = -1;
    uint8_t* addr = nullptr;
    size_t file_size = 0;
};

class SafeTensorsArchive {
public:
    SafeTensorsArchive() = default;
    ~SafeTensorsArchive();

    SafeTensorsArchive(const SafeTensorsArchive&) = delete;
    SafeTensorsArchive& operator=(const SafeTensorsArchive&) = delete;

    // Scans all *.safetensors files in model_dir, parses headers, mmaps shards
    bool open_dir(const std::string& model_dir);
    void close();

    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& require(const std::string& name) const;
    bool has(const std::string& name) const { return tensors_.count(name) > 0; }

    // Direct zero-copy pointer into mmap shard
    const uint8_t* data_ptr(const TensorInfo& info) const;

    // Release OS page cache for a shard after copying to GPU (keeps unified RAM low!)
    void advise_dontneed(int shard_idx);
    void advise_dontneed_all();

    size_t num_shards() const { return shards_.size(); }
    size_t num_tensors() const { return tensors_.size(); }
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

private:
    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

}  // namespace titanverse
