#include "safetensors.h"
#include "common.h"
#include "json.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <set>
#include <stdexcept>

namespace fs = std::filesystem;

namespace mistral5 {

static StDtype parse_dtype(const std::string& s) {
    if (s == "F32")     return StDtype::F32;
    if (s == "F16")     return StDtype::F16;
    if (s == "BF16")    return StDtype::BF16;
    if (s == "U8")      return StDtype::U8;
    if (s == "F8_E4M3") return StDtype::F8_E4M3;
    return StDtype::Unknown;
}

#ifdef _WIN32
static void pread_exact(HANDLE h, uint64_t offset, void* dst, uint64_t nbytes, const char* path) {
    uint8_t* p = (uint8_t*)dst;
    uint64_t left = nbytes;
    uint64_t pos = offset;
    while (left > 0) {
        DWORD chunk = (left > (1ULL << 30)) ? (1U << 30) : (DWORD)left;
        OVERLAPPED ov{};
        ov.Offset     = (DWORD)(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(pos >> 32);
        DWORD got = 0;
        if (!ReadFile(h, p, chunk, &got, &ov)) {
            DWORD err = GetLastError();
            throw std::runtime_error(strfmt("ReadFile failed on %s at offset %llu (err=%lu)",
                                            path, (unsigned long long)pos, (unsigned long)err));
        }
        if (got == 0) {
            throw std::runtime_error(strfmt("unexpected EOF on %s at offset %llu",
                                            path, (unsigned long long)pos));
        }
        p += got;
        pos += got;
        left -= got;
    }
}

SafetensorsSet::~SafetensorsSet() {
    for (auto& s : shards_) {
        if (s.handle && s.handle != INVALID_HANDLE_VALUE) {
            CloseHandle((HANDLE)s.handle);
        }
    }
}
#else
static void pread_exact(int fd, uint64_t offset, void* dst, uint64_t nbytes, const char* path) {
    uint8_t* p = (uint8_t*)dst;
    uint64_t left = nbytes;
    uint64_t pos = offset;
    while (left > 0) {
        size_t chunk = (left > (1ULL << 30)) ? (1ULL << 30) : (size_t)left;
        ssize_t got = ::pread(fd, p, chunk, static_cast<off_t>(pos));
        if (got < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(strfmt("pread failed on %s at offset %llu (%s)",
                                            path, (unsigned long long)pos, std::strerror(errno)));
        }
        if (got == 0) {
            throw std::runtime_error(strfmt("unexpected EOF on %s at offset %llu",
                                            path, (unsigned long long)pos));
        }
        p += got;
        pos += (uint64_t)got;
        left -= (uint64_t)got;
    }
}

SafetensorsSet::~SafetensorsSet() {
    for (auto& s : shards_) {
        if (s.fd >= 0) ::close(s.fd);
    }
}
#endif

void SafetensorsSet::open_dir(const std::string& model_dir) {
    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(model_dir)) {
        if (!entry.is_regular_file()) continue;
        auto ext = entry.path().extension().string();
        if (ext == ".safetensors") {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        throw std::runtime_error(strfmt("no .safetensors files found in %s", model_dir.c_str()));
    }

    shards_.reserve(files.size());
    for (const auto& fpath : files) {
#ifdef _WIN32
        std::wstring wpath = fs::path(fpath).wstring();
        HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            throw std::runtime_error(strfmt("CreateFileW failed for %s (err=%lu)",
                                            fpath.c_str(), (unsigned long)GetLastError()));
        }
        LARGE_INTEGER sz{};
        GetFileSizeEx(h, &sz);
        int idx = (int)shards_.size();
        shards_.push_back({fpath, (void*)h, (uint64_t)sz.QuadPart});
#else
        int fd = ::open(fpath.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error(strfmt("open failed for %s (%s)",
                                            fpath.c_str(), std::strerror(errno)));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            int e = errno;
            ::close(fd);
            throw std::runtime_error(strfmt("fstat failed for %s (%s)",
                                            fpath.c_str(), std::strerror(e)));
        }
#ifdef POSIX_FADV_RANDOM
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
        int idx = (int)shards_.size();
        shards_.push_back({fpath, fd, (uint64_t)st.st_size});
#endif
        parse_shard_header(idx);
    }
}

void SafetensorsSet::parse_shard_header(int shard_idx) {
    const auto& sh = shards_[shard_idx];
    uint64_t hdr_len = 0;
#ifdef _WIN32
    pread_exact((HANDLE)sh.handle, 0, &hdr_len, 8, sh.path.c_str());
#else
    pread_exact(sh.fd, 0, &hdr_len, 8, sh.path.c_str());
#endif
    if (hdr_len == 0 || hdr_len > 256ULL * 1024 * 1024) {
        throw std::runtime_error(strfmt("invalid safetensors header length %llu in %s",
                                        (unsigned long long)hdr_len, sh.path.c_str()));
    }
    std::string hdr_str(hdr_len, '\0');
#ifdef _WIN32
    pread_exact((HANDLE)sh.handle, 8, hdr_str.data(), hdr_len, sh.path.c_str());
#else
    pread_exact(sh.fd, 8, hdr_str.data(), hdr_len, sh.path.c_str());
#endif

    Json j;
    std::string err;
    if (!Json::parse(hdr_str, j, &err) || !j.is_object()) {
        throw std::runtime_error(strfmt("failed parsing safetensors header in %s: %s",
                                        sh.path.c_str(), err.c_str()));
    }

    const uint64_t data_base = 8 + hdr_len;
    for (const auto& kv : j.obj) {
        if (kv.first == "__metadata__") continue;
        const Json& tv = kv.second;
        const Json* dt = tv.find("dtype");
        const Json* sp = tv.find("shape");
        const Json* of = tv.find("data_offsets");
        if (!dt || !sp || !of || !of->is_array() || of->arr.size() != 2) continue;

        StTensorInfo info;
        info.name = kv.first;
        info.shard_idx = shard_idx;
        info.dtype = parse_dtype(dt->as_string());
        for (const auto& d : sp->arr) {
            int64_t dv = d.as_int(-1);
            if (dv < 0) {
                throw std::runtime_error(strfmt("negative shape dim for tensor %s in %s",
                                                info.name.c_str(), sh.path.c_str()));
            }
            info.shape.push_back(dv);
        }
        int64_t o0_s = of->arr[0].as_int(-1);
        int64_t o1_s = of->arr[1].as_int(-1);
        if (o0_s < 0 || o1_s < o0_s) {
            throw std::runtime_error(strfmt("invalid data_offsets for tensor %s in %s",
                                            info.name.c_str(), sh.path.c_str()));
        }
        uint64_t off0 = (uint64_t)o0_s;
        uint64_t off1 = (uint64_t)o1_s;
        if (off1 > sh.file_size || data_base > sh.file_size - off1) {
            throw std::runtime_error(strfmt("tensor %s out of shard bounds in %s",
                                            info.name.c_str(), sh.path.c_str()));
        }
        info.file_offset = data_base + off0;
        info.nbytes = off1 - off0;
        const int64_t nel = info.numel();
        if (nel < 0) {
            throw std::runtime_error(strfmt("shape overflow for tensor %s in %s",
                                            info.name.c_str(), sh.path.c_str()));
        }
        const size_t eb = StTensorInfo::dtype_elem_bytes(info.dtype);
        if (eb > 0 && ((uint64_t)nel > UINT64_MAX / eb || (uint64_t)nel * eb != info.nbytes)) {
            throw std::runtime_error(strfmt("byte size mismatch for tensor %s in %s (nbytes=%llu, expected=%llu)",
                                            info.name.c_str(), sh.path.c_str(),
                                            (unsigned long long)info.nbytes,
                                            (unsigned long long)((uint64_t)nel * eb)));
        }
        map_.emplace(info.name, std::move(info));
    }
}

const StTensorInfo* SafetensorsSet::find(const std::string& name) const {
    auto it = map_.find(name);
    return it == map_.end() ? nullptr : &it->second;
}

const StTensorInfo& SafetensorsSet::require(const std::string& name) const {
    const StTensorInfo* p = find(name);
    if (!p) throw std::runtime_error(strfmt("missing safetensors tensor: %s", name.c_str()));
    return *p;
}

void SafetensorsSet::read_raw(const StTensorInfo& info, void* dst, size_t max_bytes) const {
    if (max_bytes > 0 && info.nbytes > max_bytes) {
        throw std::runtime_error(strfmt("read_raw buffer overflow for %s: need %llu bytes, capacity %zu",
                                        info.name.c_str(), (unsigned long long)info.nbytes, max_bytes));
    }
    const auto& sh = shards_[info.shard_idx];
#ifdef _WIN32
    pread_exact((HANDLE)sh.handle, info.file_offset, dst, info.nbytes, sh.path.c_str());
#else
    pread_exact(sh.fd, info.file_offset, dst, info.nbytes, sh.path.c_str());
#endif
}

std::vector<float> SafetensorsSet::read_as_f32(const std::string& name) const {
    const auto& info = require(name);
    int64_t n = info.numel();
    if (n < 0) throw std::runtime_error(strfmt("read_as_f32 invalid shape for %s", name.c_str()));
    std::vector<float> out((size_t)n);
    if (info.dtype == StDtype::F32) {
        read_raw(info, out.data(), out.size() * sizeof(float));
    } else if (info.dtype == StDtype::BF16) {
        std::vector<uint16_t> tmp((size_t)n);
        read_raw(info, tmp.data(), tmp.size() * sizeof(uint16_t));
        for (int64_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)tmp[i] << 16;
            std::memcpy(&out[i], &u, 4);
        }
    } else {
        throw std::runtime_error(strfmt("read_as_f32 unsupported dtype for %s", name.c_str()));
    }
    return out;
}

} // namespace mistral5
