#include "vision.h"
#include "common.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

#ifdef _WIN32
#include <windows.h>
#include <wincodec.h>
#include <winhttp.h>
#else
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#ifdef MISTRAL5_HAVE_CURL
#include <curl/curl.h>
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mistral5 {

uint64_t hash_bytes64(std::span<const uint8_t> bytes) {
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t b : bytes) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<uint8_t> base64_decode(std::string_view b64) {
    static constexpr int8_t kTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        const int8_t v = kTable[c];
        if (v < 0) throw std::runtime_error("invalid base64 character in image data URI");
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

namespace {

#ifdef _WIN32
bool decode_wic(std::span<const uint8_t> bytes, RgbImage& out) {
    const HRESULT hr_co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool uninit = (hr_co == S_OK || hr_co == S_FALSE);
    struct CoGuard { bool u; ~CoGuard() { if (u) CoUninitialize(); } } cg{uninit};

    IWICImagingFactory* factory = nullptr;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)))) {
        return false;
    }
    IWICStream* stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;
    bool ok = false;
    do {
        if (FAILED(factory->CreateStream(&stream))) break;
        if (FAILED(stream->InitializeFromMemory(const_cast<BYTE*>(bytes.data()), static_cast<DWORD>(bytes.size())))) break;
        if (FAILED(factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder))) break;
        if (FAILED(decoder->GetFrame(0, &frame))) break;
        UINT w = 0, h = 0;
        if (FAILED(frame->GetSize(&w, &h)) || w == 0 || h == 0) break;
        if (FAILED(factory->CreateFormatConverter(&conv))) break;
        if (FAILED(conv->Initialize(frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom))) break;
        out.width = static_cast<int>(w);
        out.height = static_cast<int>(h);
        out.rgb.resize(static_cast<size_t>(w) * h * 3);
        if (FAILED(conv->CopyPixels(nullptr, w * 3, static_cast<UINT>(out.rgb.size()), out.rgb.data()))) break;
        ok = true;
    } while (false);

    if (conv) conv->Release();
    if (frame) frame->Release();
    if (decoder) decoder->Release();
    if (stream) stream->Release();
    if (factory) factory->Release();
    return ok;
}

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) throw std::runtime_error("invalid UTF-8 in image URL");
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::vector<uint8_t> http_get(std::string_view url) {
    constexpr size_t kMaxImageBytes = 64 * 1024 * 1024;
    const std::wstring wurl = utf8_to_wide(url);
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwSchemeLength = static_cast<DWORD>(-1);
    uc.dwHostNameLength = static_cast<DWORD>(-1);
    uc.dwUrlPathLength = static_cast<DWORD>(-1);
    uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        throw std::runtime_error("invalid image URL");
    }
    const bool is_https = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    if (!is_https && uc.nScheme != INTERNET_SCHEME_HTTP) {
        throw std::runtime_error("image URL must be data:, http://, or https://");
    }
    const std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring path(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    if (path.empty()) path = L"/";

    HINTERNET hSession = WinHttpOpen(L"mistral5/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) throw std::runtime_error("WinHttpOpen failed");
    struct HGuard { HINTERNET h; ~HGuard() { if (h) WinHttpCloseHandle(h); } } g1{hSession};
    WinHttpSetTimeouts(hSession, 10000, 10000, 15000, 30000);
    HINTERNET hConnect = WinHttpConnect(hSession, host.c_str(), uc.nPort, 0);
    if (!hConnect) throw std::runtime_error("failed to connect to image host");
    HGuard g2{hConnect};
    HINTERNET hReq = WinHttpOpenRequest(hConnect, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                        WINHTTP_DEFAULT_ACCEPT_TYPES, is_https ? WINHTTP_FLAG_SECURE : 0);
    if (!hReq) throw std::runtime_error("WinHttpOpenRequest failed");
    HGuard g3{hReq};
    if (!WinHttpSendRequest(hReq, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(hReq, nullptr)) {
        throw std::runtime_error("failed to fetch image URL");
    }
    DWORD status = 0, status_sz = sizeof(status);
    WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_sz, WINHTTP_NO_HEADER_INDEX);
    if (status < 200 || status >= 300) {
        throw std::runtime_error(strfmt("image URL returned HTTP %lu", static_cast<unsigned long>(status)));
    }
    std::vector<uint8_t> out;
    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hReq, &avail)) throw std::runtime_error("WinHttpQueryDataAvailable failed");
        if (avail == 0) break;
        if (out.size() + avail > kMaxImageBytes) throw std::runtime_error("image download exceeds 64 MB limit");
        const size_t off = out.size();
        out.resize(off + avail);
        DWORD read = 0;
        if (!WinHttpReadData(hReq, out.data() + off, avail, &read)) throw std::runtime_error("WinHttpReadData failed");
        out.resize(off + read);
    }
    if (out.empty()) throw std::runtime_error("image URL returned empty body");
    return out;
}
#else
bool decode_wic(std::span<const uint8_t>, RgbImage&) { return false; }

std::vector<uint8_t> http_get(std::string_view url) {
    constexpr size_t kMaxImageBytes = 64 * 1024 * 1024;
    std::string url_s(url);
#ifdef MISTRAL5_HAVE_CURL
    CURL* curl = curl_easy_init();
    if (!curl) throw std::runtime_error("curl_easy_init failed");
    struct CurlGuard { CURL* c; ~CurlGuard() { if (c) curl_easy_cleanup(c); } } cg{curl};
    struct BufState { std::vector<uint8_t> out; bool overflow = false; } state;
    auto write_cb = +[](char* ptr, size_t size, size_t nmemb, void* ud) -> size_t {
        auto* st = static_cast<BufState*>(ud);
        size_t n = size * nmemb;
        if (st->out.size() + n > kMaxImageBytes) { st->overflow = true; return 0; }
        st->out.insert(st->out.end(), reinterpret_cast<uint8_t*>(ptr), reinterpret_cast<uint8_t*>(ptr) + n);
        return n;
    };
    curl_easy_setopt(curl, CURLOPT_URL, url_s.c_str());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "mistral5/1.0");
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &state);
    CURLcode res = curl_easy_perform(curl);
    if (state.overflow) throw std::runtime_error("image download exceeds 64 MB limit");
    if (res != CURLE_OK) throw std::runtime_error(std::string("failed to fetch image URL: ") + curl_easy_strerror(res));
    if (state.out.empty()) throw std::runtime_error("image URL returned empty body");
    return state.out;
#else
    // Dependency-free safe POSIX execvp("curl", ...) fallback (zero shell interpolation)
    int pipefd[2];
    if (::pipe(pipefd) != 0) throw std::runtime_error("pipe() failed for image download");
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]); ::close(pipefd[1]);
        throw std::runtime_error("fork() failed for image download");
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::close(pipefd[1]);
        const char* argv[] = {"curl", "-fsSL", "--max-time", "30", "--max-filesize", "67108864", "--", url_s.c_str(), nullptr};
        ::execvp("curl", const_cast<char* const*>(argv));
        ::_exit(127);
    }
    ::close(pipefd[1]);
    std::vector<uint8_t> out;
    uint8_t tmp[16384];
    bool overflow = false;
    for (;;) {
        ssize_t n = ::read(pipefd[0], tmp, sizeof(tmp));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        if (out.size() + static_cast<size_t>(n) > kMaxImageBytes) { overflow = true; break; }
        out.insert(out.end(), tmp, tmp + n);
    }
    ::close(pipefd[0]);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (overflow) throw std::runtime_error("image download exceeds 64 MB limit");
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("failed to fetch image URL via curl (install curl or libcurl4-openssl-dev)");
    }
    if (out.empty()) throw std::runtime_error("image URL returned empty body");
    return out;
#endif
}
#endif

RgbImage resize_pillow_bicubic(const RgbImage& src, int target_w, int target_h) {
    if (src.width == target_w && src.height == target_h) return src;
    constexpr int kPrecBits = 22;
    auto cubic = [](double x) -> double {
        if (x < 0.0) x = -x;
        constexpr double a = -0.5;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    };
    auto clip8 = [](int v) -> uint8_t { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); };
    auto precompute = [&](int in_sz, int out_sz, std::vector<int>& bounds, std::vector<int32_t>& weights) -> int {
        const double scale = static_cast<double>(in_sz) / out_sz;
        const double filterscale = scale < 1.0 ? 1.0 : scale;
        const double support = 2.0 * filterscale;
        const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
        std::vector<double> pre(static_cast<size_t>(out_sz) * ksize, 0.0);
        bounds.resize(static_cast<size_t>(out_sz) * 2);
        for (int xx = 0; xx < out_sz; ++xx) {
            const double center = (xx + 0.5) * scale;
            const double ss = 1.0 / filterscale;
            int xmin = std::max(0, static_cast<int>(center - support + 0.5));
            int xmax = std::min(in_sz, static_cast<int>(center + support + 0.5));
            const int xcnt = xmax - xmin;
            double ww = 0.0;
            for (int x = 0; x < xcnt; ++x) {
                const double w = cubic((x + xmin - center + 0.5) * ss);
                pre[static_cast<size_t>(xx) * ksize + x] = w;
                ww += w;
            }
            if (ww != 0.0) {
                for (int x = 0; x < xcnt; ++x) pre[static_cast<size_t>(xx) * ksize + x] /= ww;
            }
            bounds[xx * 2 + 0] = xmin;
            bounds[xx * 2 + 1] = xcnt;
        }
        weights.resize(static_cast<size_t>(out_sz) * ksize);
        const double fxp_scale = std::ldexp(1.0, kPrecBits);
        for (size_t i = 0; i < pre.size(); ++i) {
            weights[i] = static_cast<int32_t>(pre[i] * fxp_scale + (pre[i] < 0.0 ? -0.5 : 0.5));
        }
        return ksize;
    };

    std::vector<uint8_t> horiz;
    const uint8_t* mid_ptr = src.rgb.data();
    const int mid_w = target_w;
    if (src.width != target_w) {
        std::vector<int> hb;
        std::vector<int32_t> hw;
        const int hk = precompute(src.width, target_w, hb, hw);
        horiz.resize(static_cast<size_t>(target_w) * src.height * 3);
        for (int yy = 0; yy < src.height; ++yy) {
            const uint8_t* srow = src.rgb.data() + static_cast<size_t>(yy) * src.width * 3;
            uint8_t* drow = horiz.data() + static_cast<size_t>(yy) * target_w * 3;
            for (int xx = 0; xx < target_w; ++xx) {
                const int xmin = hb[xx * 2 + 0], xcnt = hb[xx * 2 + 1];
                const int32_t* k = hw.data() + static_cast<size_t>(xx) * hk;
                const uint8_t* p = srow + static_cast<size_t>(xmin) * 3;
                int32_t s0 = 1 << (kPrecBits - 1), s1 = s0, s2 = s0;
                for (int x = 0; x < xcnt; ++x) {
                    const int32_t w = k[x];
                    s0 += p[x * 3 + 0] * w; s1 += p[x * 3 + 1] * w; s2 += p[x * 3 + 2] * w;
                }
                drow[xx * 3 + 0] = clip8(s0 >> kPrecBits);
                drow[xx * 3 + 1] = clip8(s1 >> kPrecBits);
                drow[xx * 3 + 2] = clip8(s2 >> kPrecBits);
            }
        }
        mid_ptr = horiz.data();
    }

    RgbImage dst;
    dst.width = target_w;
    dst.height = target_h;
    if (src.height == target_h) { dst.rgb = std::move(horiz); return dst; }
    std::vector<int> vb;
    std::vector<int32_t> vw;
    const int vk = precompute(src.height, target_h, vb, vw);
    dst.rgb.resize(static_cast<size_t>(target_w) * target_h * 3);
    for (int yy = 0; yy < target_h; ++yy) {
        const int ymin = vb[yy * 2 + 0], ycnt = vb[yy * 2 + 1];
        const int32_t* k = vw.data() + static_cast<size_t>(yy) * vk;
        uint8_t* drow = dst.rgb.data() + static_cast<size_t>(yy) * target_w * 3;
        for (int xx = 0; xx < target_w; ++xx) {
            int32_t s0 = 1 << (kPrecBits - 1), s1 = s0, s2 = s0;
            for (int y = 0; y < ycnt; ++y) {
                const int32_t w = k[y];
                const uint8_t* p = mid_ptr + (static_cast<size_t>(ymin + y) * mid_w + xx) * 3;
                s0 += p[0] * w; s1 += p[1] * w; s2 += p[2] * w;
            }
            drow[xx * 3 + 0] = clip8(s0 >> kPrecBits);
            drow[xx * 3 + 1] = clip8(s1 >> kPrecBits);
            drow[xx * 3 + 2] = clip8(s2 >> kPrecBits);
        }
    }
    return dst;
}

} // namespace

RgbImage decode_image_bytes(std::span<const uint8_t> bytes) {
    if (bytes.empty()) throw std::runtime_error("empty image payload");
    int w = 0, h = 0, comp = 0;
    uint8_t* data = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 3);
    if (data != nullptr) {
        RgbImage img;
        img.width = w;
        img.height = h;
        img.rgb.assign(data, data + static_cast<size_t>(w) * h * 3);
        stbi_image_free(data);
        return img;
    }
    RgbImage img;
    if (decode_wic(bytes, img)) return img;
    const char* reason = stbi_failure_reason();
    throw std::runtime_error(strfmt("failed to decode image (%s)", reason ? reason : "unsupported format"));
}

std::vector<uint8_t> fetch_image_url(std::string_view url, bool allow_file) {
    if (url.empty()) throw std::runtime_error("empty image URL");
    if (url.starts_with("data:")) {
        const size_t comma = url.find(',');
        if (comma == std::string_view::npos) throw std::runtime_error("malformed data: URI (missing comma)");
        const std::string_view meta = url.substr(0, comma);
        const std::string_view body = url.substr(comma + 1);
        if (meta.find(";base64") != std::string_view::npos) return base64_decode(body);
        return std::vector<uint8_t>(body.begin(), body.end());
    }
    if (url.starts_with("http://") || url.starts_with("https://")) return http_get(url);
    if (allow_file) {
        std::string path(url);
#ifdef _WIN32
        if (path.starts_with("file:///")) path = path.substr(8);
        else if (path.starts_with("file://")) path = path.substr(7);
        std::ifstream f(std::filesystem::path(utf8_to_wide(path)), std::ios::binary | std::ios::ate);
#else
        if (path.starts_with("file:///")) path = path.substr(7); // preserve leading '/' on POSIX
        else if (path.starts_with("file://")) path = path.substr(7);
        std::ifstream f(std::filesystem::path(path), std::ios::binary | std::ios::ate);
#endif
        if (!f) throw std::runtime_error("cannot open image file: " + path);
        const std::streamsize sz = f.tellg();
        if (sz <= 0) throw std::runtime_error("empty image file: " + path);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
            throw std::runtime_error("failed reading image file: " + path);
        }
        return buf;
    }
    throw std::runtime_error("unsupported image URL scheme (expected data:..., http://, or https://)");
}

// Exact Mistral3 / Pixtral resize rule (matches vllm_mistral3.py Mistral3HFEncoderInfo::get_patch_grid_size)
RgbImage VisionEncoder::resize_for_pixtral(const RgbImage& src, int& out_ncols, int& out_nrows) const {
    if (src.width <= 0 || src.height <= 0) throw std::runtime_error("invalid image dimensions");
    double w = static_cast<double>(src.width);
    double h = static_cast<double>(src.height);
    double ratio = std::max(w / max_img_size_, h / max_img_size_);
    if (ratio > 1.0) {
        w = std::floor(w / ratio);
        h = std::floor(h / ratio);
    }
    const int merged_patch = patch_size_ * merge_size_; // 28
    out_ncols = std::max(1, (static_cast<int>(w) - 1) / merged_patch + 1);
    out_nrows = std::max(1, (static_cast<int>(h) - 1) / merged_patch + 1);
    return resize_pillow_bicubic(src, out_ncols * merged_patch, out_nrows * merged_patch);
}

} // namespace mistral5
