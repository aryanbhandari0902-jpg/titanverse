#include "titanverse/safetensors.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace titanverse {

using json = nlohmann::json;

static TensorDType parse_dtype(const std::string& s) {
    if (s == "BF16") return TensorDType::BF16;
    if (s == "F16") return TensorDType::F16;
    if (s == "F32") return TensorDType::F32;
    if (s == "F8_E4M3") return TensorDType::F8_E4M3;
    if (s == "U8") return TensorDType::U8;
    if (s == "I32") return TensorDType::I32;
    return TensorDType::UNKNOWN;
}

SafeTensorsArchive::~SafeTensorsArchive() {
    close();
}

void SafeTensorsArchive::close() {
    for (auto& s : shards_) {
        if (s.addr && s.addr != MAP_FAILED) {
            madvise(s.addr, s.file_size, MADV_DONTNEED);
            munmap(s.addr, s.file_size);
        }
        if (s.fd >= 0) ::close(s.fd);
    }
    shards_.clear();
    tensors_.clear();
}

bool SafeTensorsArchive::open_dir(const std::string& model_dir) {
    close();
    DIR* dir = opendir(model_dir.c_str());
    if (!dir) {
        fprintf(stderr, "[TITANVERSE] Cannot open model dir: %s\n", model_dir.c_str());
        return false;
    }
    std::vector<std::string> files;
    while (struct dirent* ent = readdir(dir)) {
        std::string name(ent->d_name);
        if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
            files.push_back(model_dir + "/" + name);
        }
    }
    closedir(dir);
    std::sort(files.begin(), files.end());

    if (files.empty()) {
        fprintf(stderr, "[TITANVERSE] No .safetensors files in %s\n", model_dir.c_str());
        return false;
    }

    tensors_.reserve(100000);

    for (size_t si = 0; si < files.size(); ++si) {
        int fd = ::open(files[si].c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[TITANVERSE] Failed to open %s\n", files[si].c_str());
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) {
            ::close(fd);
            return false;
        }
        size_t fsize = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            fprintf(stderr, "[TITANVERSE] mmap failed for %s\n", files[si].c_str());
            ::close(fd);
            return false;
        }
        uint8_t* base = static_cast<uint8_t*>(p);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (8 + hdr_len > fsize) {
            munmap(p, fsize);
            ::close(fd);
            return false;
        }

        // Parse JSON header directly from mmap
        json hdr = json::parse(base + 8, base + 8 + hdr_len);
        size_t data_base = 8 + static_cast<size_t>(hdr_len);

        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& v = it.value();
            TensorInfo ti;
            ti.name = it.key();
            ti.dtype = parse_dtype(v.at("dtype").get<std::string>());
            ti.shape = v.at("shape").get<std::vector<int64_t>>();
            auto offs = v.at("data_offsets").get<std::vector<size_t>>();
            ti.shard_idx = static_cast<int>(si);
            ti.data_offset = data_base + offs[0];
            ti.nbytes = offs[1] - offs[0];
            tensors_.emplace(ti.name, std::move(ti));
        }

        shards_.push_back(MappedShard{files[si], fd, base, fsize});
    }

    return true;
}

const TensorInfo* SafeTensorsArchive::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorInfo& SafeTensorsArchive::require(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        fprintf(stderr, "[TITANVERSE] Missing required tensor: %s\n", name.c_str());
        std::abort();
    }
    return it->second;
}

const uint8_t* SafeTensorsArchive::data_ptr(const TensorInfo& info) const {
    return shards_[info.shard_idx].addr + info.data_offset;
}

void SafeTensorsArchive::advise_dontneed(int shard_idx) {
    if (shard_idx >= 0 && shard_idx < (int)shards_.size()) {
        auto& s = shards_[shard_idx];
        madvise(s.addr, s.file_size, MADV_DONTNEED);
    }
}

void SafeTensorsArchive::advise_dontneed_all() {
    for (int i = 0; i < (int)shards_.size(); ++i) advise_dontneed(i);
}

}  // namespace titanverse
