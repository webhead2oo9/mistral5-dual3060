#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mistral5 {

enum class StDtype { Unknown, F32, F16, BF16, U8, F8_E4M3 };

struct StTensorInfo {
    std::string          name;
    int                  shard_idx = 0;
    StDtype              dtype     = StDtype::Unknown;
    std::vector<int64_t> shape;
    uint64_t             file_offset = 0; // absolute byte offset inside shard file
    uint64_t             nbytes      = 0;

    int64_t numel() const {
        int64_t p = 1;
        for (int64_t s : shape) {
            if (s < 0) return -1;
            if (s != 0 && p > INT64_MAX / s) return -1;
            p *= s;
        }
        return p;
    }
    static size_t dtype_elem_bytes(StDtype dt) {
        switch (dt) {
            case StDtype::F32: return 4;
            case StDtype::F16:
            case StDtype::BF16: return 2;
            case StDtype::U8:
            case StDtype::F8_E4M3: return 1;
            default: return 0;
        }
    }
};

// Multi-shard zero-dependency Safetensors reader with thread-safe Windows overlapped pread.
class SafetensorsSet {
public:
    SafetensorsSet() = default;
    ~SafetensorsSet();
    SafetensorsSet(const SafetensorsSet&) = delete;
    SafetensorsSet& operator=(const SafetensorsSet&) = delete;

    // Opens all safetensors shards in model_dir (via consolidated.safetensors.index.json or *.safetensors)
    void open_dir(const std::string& model_dir);

    bool has(const std::string& name) const { return map_.find(name) != map_.end(); }
    const StTensorInfo& require(const std::string& name) const;
    const StTensorInfo* find(const std::string& name) const;

    // Thread-safe exact read of a tensor's raw bytes into dst (optional max_bytes bounds check)
    void read_raw(const StTensorInfo& info, void* dst, size_t max_bytes = 0) const;
    void read_raw(const std::string& name, void* dst, size_t max_bytes = 0) const {
        read_raw(require(name), dst, max_bytes);
    }

    // Convenience: read any F32 or BF16 tensor into host float vector
    std::vector<float> read_as_f32(const std::string& name) const;

    size_t tensor_count() const { return map_.size(); }
    size_t shard_count()  const { return shards_.size(); }

private:
    struct Shard {
        std::string path;
#ifdef _WIN32
        void*       handle = nullptr; // Win32 HANDLE
#else
        int         fd = -1;          // POSIX file descriptor
#endif
        uint64_t    file_size = 0;
    };

    void parse_shard_header(int shard_idx);

    std::vector<Shard> shards_;
    std::unordered_map<std::string, StTensorInfo> map_;
};

} // namespace mistral5
