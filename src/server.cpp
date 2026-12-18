#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using m5_sock_t = SOCKET;
static constexpr m5_sock_t kInvalidSock = INVALID_SOCKET;
static inline void m5_close_sock(m5_sock_t s) { if (s != kInvalidSock) ::closesocket(s); }
static constexpr int kSendFlags = 0;
#else
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
using m5_sock_t = int;
static constexpr m5_sock_t kInvalidSock = -1;
static inline void m5_close_sock(m5_sock_t s) { if (s != kInvalidSock) ::close(s); }
#ifdef MSG_NOSIGNAL
static constexpr int kSendFlags = MSG_NOSIGNAL;
#else
static constexpr int kSendFlags = 0;
#endif
#endif

#include "server.h"

#include "chat.h"
#include "common.h"
#include "engine.h"
#include "json.h"
#include "tokenizer.h"
#include "vision.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mistral5 {

namespace {

using clock_t_ = std::chrono::steady_clock;

double ms_since(clock_t_::time_point t) {
    return std::chrono::duration<double, std::milli>(clock_t_::now() - t).count();
}

struct HttpRequest {
    std::string                                  method, path;
    std::unordered_map<std::string, std::string> headers;
    std::string                                  body;
};

std::string lower_str(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string trim_str(std::string_view s) {
    const char* ws = " \t\r\n";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string_view::npos) return {};
    return std::string(s.substr(a, s.find_last_not_of(ws) + 1 - a));
}

bool send_all(m5_sock_t sock, std::string_view data) {
    while (!data.empty()) {
        const auto chunk = std::min<size_t>(data.size(), 1 << 20);
#ifdef _WIN32
        const int n = ::send(sock, data.data(), static_cast<int>(chunk), kSendFlags);
        if (n <= 0) return false;
#else
        const ssize_t n = ::send(sock, data.data(), chunk, kSendFlags);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
#endif
        data.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}

int recv_some(m5_sock_t sock, char* buf, size_t cap) {
    for (;;) {
#ifdef _WIN32
        return ::recv(sock, buf, static_cast<int>(cap), 0);
#else
        ssize_t n = ::recv(sock, buf, cap, 0);
        if (n < 0 && errno == EINTR) continue;
        return static_cast<int>(n);
#endif
    }
}

constexpr const char* kCors = "Access-Control-Allow-Origin: *\r\n"
                              "Access-Control-Allow-Headers: *\r\n"
                              "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

void send_json(m5_sock_t sock, int status, const char* status_text, const Json& body) {
    const std::string b = body.dump();
    send_all(sock, strfmt("HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: %zu\r\n"
                          "%sConnection: close\r\n\r\n",
                          status, status_text, b.size(), kCors) + b);
}

void send_error(m5_sock_t sock, int status, const char* status_text, const std::string& msg,
                const char* type = "invalid_request_error", const char* code = nullptr) {
    Json err = Json::object();
    err.set("message", msg);
    err.set("type", type);
    err.set("param", nullptr);
    err.set("code", code ? Json(code) : Json(nullptr));
    Json root = Json::object();
    root.set("error", std::move(err));
    send_json(sock, status, status_text, root);
}

class EventStream {
public:
    explicit EventStream(m5_sock_t sock) : sock_(sock) {}
    bool started() const { return started_; }
    bool alive() const { return alive_; }
    bool start() {
        started_ = true;
        alive_ = send_all(sock_, std::string("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
                                             "Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n") +
                                     kCors + "Connection: close\r\n\r\n");
        return alive_;
    }
    bool send(const Json& j) { return chunk("data: " + j.dump() + "\n\n"); }
    void end() {
        if (chunk("data: [DONE]\n\n")) send_all(sock_, "0\r\n\r\n");
    }
    void finish_chunked() {
        if (alive_) send_all(sock_, "0\r\n\r\n");
    }

private:
    bool chunk(const std::string& payload) {
        if (!alive_) return false;
        alive_ = send_all(sock_, strfmt("%zx\r\n", payload.size()) + payload + "\r\n");
        return alive_;
    }
    m5_sock_t sock_;
    bool   started_ = false;
    bool   alive_   = true;
};

int read_http_request(m5_sock_t sock, HttpRequest& req, std::string& err) {
    constexpr size_t kMaxHeader = 64 * 1024;
    constexpr size_t kMaxBody   = 64 * 1024 * 1024;
    std::string buf;
    char tmp[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        int n = recv_some(sock, tmp, sizeof(tmp));
        if (n <= 0) { err = "client closed connection"; return 400; }
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > kMaxHeader && hdr_end == std::string::npos) { err = "headers too large"; return 431; }
    }

    const std::string_view head(buf.data(), hdr_end);
    size_t line_end = head.find("\r\n");
    if (line_end == std::string_view::npos) line_end = head.size();
    std::string_view req_line = head.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) { err = "bad request line"; return 400; }
    req.method = std::string(req_line.substr(0, sp1));
    std::string raw_path(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    size_t qpos = raw_path.find('?');
    req.path = (qpos == std::string::npos) ? raw_path : raw_path.substr(0, qpos);

    size_t pos = line_end + 2;
    while (pos < head.size()) {
        size_t e = head.find("\r\n", pos);
        if (e == std::string_view::npos) e = head.size();
        std::string_view line = head.substr(pos, e - pos);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            req.headers[lower_str(trim_str(line.substr(0, colon)))] = trim_str(line.substr(colon + 1));
        }
        pos = e + 2;
    }

    std::string raw_body = buf.substr(hdr_end + 4);
    if (auto te_it = req.headers.find("transfer-encoding"); te_it != req.headers.end()) {
        std::string te = lower_str(te_it->second);
        if (te.find("chunked") == std::string::npos) {
            err = "unsupported transfer-encoding: " + te_it->second;
            return 501;
        }
        // Bounded RFC 9112 chunked transfer decoding
        auto ensure_bytes = [&](size_t need) -> bool {
            while (raw_body.size() < need) {
                int n = recv_some(sock, tmp, sizeof(tmp));
                if (n <= 0) return false;
                raw_body.append(tmp, static_cast<size_t>(n));
                if (raw_body.size() > kMaxBody + 65536) return false;
            }
            return true;
        };
        size_t pos_c = 0;
        req.body.clear();
        for (;;) {
            size_t crlf = std::string::npos;
            while ((crlf = raw_body.find("\r\n", pos_c)) == std::string::npos) {
                int n = recv_some(sock, tmp, sizeof(tmp));
                if (n <= 0) { err = "truncated chunked header"; return 400; }
                raw_body.append(tmp, static_cast<size_t>(n));
                if (raw_body.size() - pos_c > 4096) { err = "chunk header too long"; return 400; }
            }
            std::string sz_str = trim_str(std::string_view(raw_body).substr(pos_c, crlf - pos_c));
            size_t semi = sz_str.find(';');
            if (semi != std::string::npos) sz_str.resize(semi);
            size_t chunk_sz = 0;
            try { chunk_sz = std::stoull(sz_str, nullptr, 16); } catch (...) { err = "invalid chunk size"; return 400; }
            pos_c = crlf + 2;
            if (chunk_sz == 0) break;
            if (req.body.size() + chunk_sz > kMaxBody) { err = "body too large"; return 413; }
            if (!ensure_bytes(pos_c + chunk_sz + 2)) { err = "truncated chunked body"; return 400; }
            req.body.append(raw_body, pos_c, chunk_sz);
            pos_c += chunk_sz;
            if (raw_body.compare(pos_c, 2, "\r\n") != 0) { err = "missing chunk CRLF"; return 400; }
            pos_c += 2;
            if (pos_c > 65536) { raw_body.erase(0, pos_c); pos_c = 0; }
        }
        return 0;
    }

    size_t content_len = 0;
    if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
        try { content_len = std::stoull(it->second); } catch (...) { err = "invalid content-length"; return 400; }
    }
    if (content_len > kMaxBody) { err = "body too large"; return 413; }

    req.body = std::move(raw_body);
    while (req.body.size() < content_len) {
        int n = recv_some(sock, tmp, sizeof(tmp));
        if (n <= 0) { err = "truncated body"; return 400; }
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return 0;
}

bool check_auth(const HttpRequest& req, const std::string& api_key) {
    if (api_key.empty()) return true;
    auto it = req.headers.find("authorization");
    if (it == req.headers.end()) return false;
    const std::string& v = it->second;
    if (v.size() <= 7 || lower_str(v.substr(0, 7)) != "bearer ") return false;
    return trim_str(v.substr(7)) == api_key;
}

std::string random_id(const char* prefix) {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    uint64_t a = rng(), b = rng();
    return strfmt("%s-%016llx%08llx", prefix, (unsigned long long)a, (unsigned long long)(b & 0xFFFFFFFFULL));
}

SampleParams parse_sampling(const Json& body, const SampleParams& def, bool has_default_seed) {
    SampleParams sp = def;
    if (!has_default_seed) {
        static thread_local std::mt19937_64 rng(std::random_device{}());
        sp.seed = rng();
    }
    auto gf = [&](const char* k, float& dst) {
        if (const Json* v = body.find(k); v && v->is_number()) dst = (float)v->as_double(dst);
    };
    auto gi = [&](const char* k, int32_t& dst) {
        if (const Json* v = body.find(k); v && v->is_number()) dst = (int32_t)v->as_int(dst);
    };
    gf("temperature",       sp.temperature);
    gi("top_k",             sp.top_k);
    gf("top_p",             sp.top_p);
    gf("min_p",             sp.min_p);
    gf("repeat_penalty",    sp.repeat_penalty);
    gf("presence_penalty",  sp.presence_penalty);
    gf("frequency_penalty", sp.frequency_penalty);
    gi("penalty_last_n",    sp.penalty_last_n);
    if (const Json* v = body.find("seed"); v && v->is_number()) {
        sp.seed = static_cast<uint64_t>(v->as_int(0));
    }
    return sp;
}

std::vector<std::string> parse_stops(const Json& body) {
    std::vector<std::string> stops;
    if (const Json* st = body.find("stop")) {
        if (st->is_string() && !st->sval.empty()) stops.push_back(st->sval);
        else if (st->is_array()) {
            for (const auto& s : st->arr) if (s.is_string() && !s.sval.empty()) stops.push_back(s.sval);
        }
    }
    return stops;
}

Json tool_call_json(const ToolCall& tc, int index, bool for_delta) {
    Json fn = Json::object();
    fn.set("name", tc.name);
    fn.set("arguments", tc.arguments_json);
    Json obj = Json::object();
    if (for_delta) obj.set("index", index);
    obj.set("id", tc.id);
    obj.set("type", "function");
    obj.set("function", std::move(fn));
    return obj;
}

Json usage_json(int prompt_toks, int comp_toks, double prefill_ms, double decode_ms, int cached_toks) {
    Json u = Json::object();
    u.set("prompt_tokens", prompt_toks);
    u.set("completion_tokens", comp_toks);
    u.set("total_tokens", prompt_toks + comp_toks);
    Json pd = Json::object();
    pd.set("cached_tokens", cached_toks);
    u.set("prompt_tokens_details", std::move(pd));
    Json t = Json::object();
    t.set("prefill_ms", prefill_ms);
    t.set("decode_ms", decode_ms);
    t.set("prefill_tok_per_s", prefill_ms > 0 ? (prompt_toks - cached_toks) * 1000.0 / prefill_ms : 0.0);
    t.set("decode_tok_per_s", decode_ms > 0 ? comp_toks * 1000.0 / decode_ms : 0.0);
    u.set("timings", std::move(t));
    return u;
}

struct BatchJob {
    // Request metadata (immutable after enqueue, except embeds populated on admission)
    bool is_chat       = true;
    bool stream        = false;
    bool include_usage = false;
    bool has_tools     = false;
    bool has_images    = false;
    bool use_mtp       = false;
    int  max_tokens    = 32768;
    std::string path;
    std::string req_id;
    int64_t     created = 0;
    SampleParams sp;
    std::vector<std::string> stops;

    // Input representation
    std::vector<PromptPiece>                pieces;      // for multimodal chat (materialized on scheduler thread)
    std::vector<std::pair<RgbImage, uint64_t>> decoded_imgs; // fetched & decoded off-scheduler on HTTP thread!
    std::vector<int32_t>                    prompt_ids;
    std::vector<uint16_t>                   prompt_embeds;

    // Scheduler-owned state (only touched by scheduler thread)
    enum State { PENDING, PREFILLING, DECODING, DONE };
    State   state        = PENDING;
    int     prefill_done = 0;
    int     gen_count    = 0;
    int32_t last_tok     = 0;
    clock_t_::time_point t_pre0;
    clock_t_::time_point t_dec0;

    // Shared output queue (protected by mtx)
    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<int32_t>     out_tokens;
    bool                    started_decode = false;
    bool                    done           = false;
    bool                    hit_eos        = false;
    int                     http_err_code  = 0;
    std::string             err_msg;
    int                     cached_toks    = 0;
    int                     prompt_len     = 0;
    double                  prefill_ms     = 0.0;
    double                  decode_ms      = 0.0;
    std::atomic<bool>       cancelled{false};
};

} // namespace

int run_server(std::function<std::unique_ptr<Engine>()> make_engine,
               const Tokenizer& tok,
               const ServerOptions& opts)
{
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        throw std::runtime_error("WSAStartup failed");
    }
    struct WsaGuard { ~WsaGuard() { WSACleanup(); } } wg;
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif

    std::unique_ptr<Engine> eng = make_engine();
    const int max_slots = eng->n_slots();
    std::atomic<bool> eng_loaded{true};
    std::atomic<int>  active_count{0};
    std::atomic<int>  queued_count{0};
    std::atomic<bool> stop_sched{false};

    std::mutex sched_mtx;
    std::condition_variable sched_cv;
    std::deque<std::shared_ptr<BatchJob>> pending_q;

    // Single dedicated Engine Scheduler Thread (owns Engine exclusively — zero CUDA races!)
    std::thread sched_thread([&]() {
        std::vector<std::shared_ptr<BatchJob>> slots((size_t)max_slots);
        clock_t_::time_point last_used = clock_t_::now();
        int step_counter = 0;

        auto ensure_engine = [&]() -> Engine& {
            if (!eng) {
                std::printf("[server] reloading engine on demand...\n");
                eng = make_engine();
                eng_loaded.store(true, std::memory_order_relaxed);
            }
            last_used = clock_t_::now();
            return *eng;
        };

        auto fail_job = [&](const std::shared_ptr<BatchJob>& job, int code, const std::string& msg) {
            std::lock_guard<std::mutex> lk(job->mtx);
            job->http_err_code = code;
            job->err_msg = msg;
            job->done = true;
            job->cv.notify_all();
        };

        auto push_job_tok = [&](const std::shared_ptr<BatchJob>& job, int32_t tk) -> bool {
            bool fin = false;
            {
                std::lock_guard<std::mutex> lk(job->mtx);
                if (tk == tok.eos_id()) {
                    job->hit_eos = true;
                    job->done = true;
                    job->decode_ms = ms_since(job->t_dec0);
                    fin = true;
                } else {
                    job->out_tokens.push_back(tk);
                    ++job->gen_count;
                    if (job->gen_count >= job->max_tokens) {
                        job->done = true;
                        job->decode_ms = ms_since(job->t_dec0);
                        fin = true;
                    }
                }
                job->cv.notify_one();
            }
            return !fin;
        };

        while (!stop_sched.load(std::memory_order_relaxed)) {
        try {
            // 1. Reap cancelled or completed slots
            int n_active = 0;
            for (int sl = 0; sl < max_slots; ++sl) {
                if (!slots[sl]) continue;
                if (slots[sl]->state == BatchJob::DONE || slots[sl]->cancelled.load(std::memory_order_relaxed)) {
                    {
                        std::lock_guard<std::mutex> lk(slots[sl]->mtx);
                        if (!slots[sl]->done) {
                            slots[sl]->done = true;
                            if (slots[sl]->started_decode) slots[sl]->decode_ms = ms_since(slots[sl]->t_dec0);
                        }
                        slots[sl]->cv.notify_all();
                    }
                    if (eng) {
                        try {
                            eng->reset_slot(sl);
                        } catch (const std::exception& ex) {
                            std::fprintf(stderr, "[server] reset_slot(%d) failed (%s); resetting engine\n", sl, ex.what());
                            eng.reset();
                            eng_loaded.store(false, std::memory_order_relaxed);
                        }
                    }
                    slots[sl].reset();
                } else {
                    ++n_active;
                }
            }

            // 2. Admit pending requests into free slots (prefer lowest slot so solo requests use slot 0 + MTP!)
            {
                std::unique_lock<std::mutex> lk(sched_mtx);
                if (n_active == 0 && pending_q.empty()) {
                    active_count.store(0, std::memory_order_relaxed);
                    queued_count.store(0, std::memory_order_relaxed);
                    sched_cv.wait_for(lk, std::chrono::seconds(1), [&]() {
                        return !pending_q.empty() || stop_sched.load(std::memory_order_relaxed);
                    });
                    if (stop_sched.load(std::memory_order_relaxed)) break;
                    if (pending_q.empty()) {
                        lk.unlock();
                        if (opts.idle_unload_min > 0.0 && eng &&
                            ms_since(last_used) >= opts.idle_unload_min * 60000.0) {
                            std::printf("[server] idle %.1f min -> unloading engine to free VRAM/RAM\n",
                                        opts.idle_unload_min);
                            eng.reset();
                            eng_loaded.store(false, std::memory_order_relaxed);
                        }
                        continue;
                    }
                }
                for (int sl = 0; sl < max_slots && !pending_q.empty(); ++sl) {
                    if (slots[sl]) continue;
                    while (!pending_q.empty()) {
                        auto job = pending_q.front();
                        pending_q.pop_front();
                        if (job->cancelled.load(std::memory_order_relaxed)) continue;
                        slots[sl] = job;
                        ++n_active;
                        break;
                    }
                }
                active_count.store(n_active, std::memory_order_relaxed);
                queued_count.store((int)pending_q.size(), std::memory_order_relaxed);
            }

            // 3. Initialize newly admitted (PENDING) slots
            for (int sl = 0; sl < max_slots; ++sl) {
                auto& job = slots[sl];
                if (!job || job->state != BatchJob::PENDING) continue;
                try {
                    Engine& e = ensure_engine();
                    job->t_pre0 = clock_t_::now();
                    if (job->has_images) {
                        const int dim = e.config().dim;
                        const uint16_t* emb_table = e.weights().tok_embeddings();
                        std::vector<EncodedImage> encoded_imgs;
                        encoded_imgs.reserve(job->decoded_imgs.size());
                        for (const auto& di : job->decoded_imgs) {
                            encoded_imgs.push_back(opts.vision->encode_rgb(di.first, di.second));
                        }
                        for (const auto& p : job->pieces) {
                            if (p.image_idx >= 0) {
                                const auto& im = encoded_imgs[(size_t)p.image_idx];
                                const int32_t tok_img   = e.config().vis_img_tok;
                                const int32_t tok_break = e.config().vis_img_break_tok;
                                const int32_t tok_end   = e.config().vis_img_end_tok;
                                for (int r = 0; r < im.nrows; ++r) {
                                    for (int c = 0; c < im.ncols; ++c) {
                                        job->prompt_ids.push_back(tok_img);
                                        const uint16_t* vptr = im.embd_bf16.data() + (size_t)(r * im.ncols + c) * dim;
                                        job->prompt_embeds.insert(job->prompt_embeds.end(), vptr, vptr + dim);
                                    }
                                    int32_t sep = (r + 1 < im.nrows) ? tok_break : tok_end;
                                    job->prompt_ids.push_back(sep);
                                    const uint16_t* sptr = emb_table + (size_t)sep * dim;
                                    job->prompt_embeds.insert(job->prompt_embeds.end(), sptr, sptr + dim);
                                }
                            } else {
                                auto seg = tok.encode(p.text, false, p.special);
                                for (int32_t id : seg) {
                                    job->prompt_ids.push_back(id);
                                    const uint16_t* ptr = emb_table + (size_t)id * dim;
                                    job->prompt_embeds.insert(job->prompt_embeds.end(), ptr, ptr + dim);
                                }
                            }
                        }
                        job->pieces.clear();
                        job->decoded_imgs.clear();
                        job->decoded_imgs.shrink_to_fit();
                    }

                    if (job->prompt_ids.empty()) {
                        fail_job(job, 400, "empty prompt");
                        slots[sl].reset();
                        continue;
                    }
                    const int ctx_avail = e.options().max_ctx - (int)job->prompt_ids.size() - 4;
                    if (ctx_avail < 1) {
                        fail_job(job, 400,
                                 "prompt length (" + std::to_string(job->prompt_ids.size()) +
                                 ") exceeds context window (" + std::to_string(e.options().max_ctx) + ")");
                        slots[sl].reset();
                        continue;
                    }
                    if (job->max_tokens > ctx_avail) job->max_tokens = ctx_avail;

                    e.set_slot_sample_params(sl, job->sp);
                    job->use_mtp = (opts.mtp_draft > 0 && e.has_mtp());
                    int cached = 0;
                    if (!job->has_images) {
                        cached = e.restore_longest_prefix_slot(sl, job->prompt_ids, /*restore_mtp_kv=*/(sl == 0 && job->use_mtp));
                    } else {
                        e.reset_slot(sl);
                    }
                    job->prefill_done = cached;
                    {
                        std::lock_guard<std::mutex> lk(job->mtx);
                        job->cached_toks = cached;
                        job->prompt_len  = (int)job->prompt_ids.size();
                    }
                    job->state = BatchJob::PREFILLING;
                } catch (const std::exception& ex) {
                    fail_job(job, 500, ex.what());
                    slots[sl].reset();
                }
            }

            // 4. Count decoding vs prefilling slots
            int n_dec = 0, pre_slot = -1;
            for (int sl = 0; sl < max_slots; ++sl) {
                if (!slots[sl]) continue;
                if (slots[sl]->state == BatchJob::DECODING) ++n_dec;
                else if (slots[sl]->state == BatchJob::PREFILLING && pre_slot < 0) pre_slot = sl;
            }

            // 5. Chunked prefill (full prompt when solo; 1024-tok interleaved chunk when other slots are decoding!)
            if (pre_slot >= 0) {
                auto& job = slots[pre_slot];
                try {
                    Engine& e = ensure_engine();
                    const int total_len = (int)job->prompt_ids.size();
                    const int rem = total_len - job->prefill_done;
                    const int chunk = (n_dec > 0) ? std::min(rem, 1024) : rem;
                    const bool is_last = (job->prefill_done + chunk >= total_len);
                    const bool keep_mtp = job->use_mtp && (pre_slot == 0);
                    int32_t next_tok = -1;
                    if (!job->has_images) {
                        next_tok = e.prefill_slot(pre_slot, job->prompt_ids.data() + job->prefill_done,
                                                  chunk, keep_mtp, is_last);
                    } else {
                        const int dim = e.config().dim;
                        next_tok = e.prefill_embeds_slot(pre_slot,
                                                         job->prompt_embeds.data() + (size_t)job->prefill_done * dim,
                                                         job->prompt_ids.data() + job->prefill_done,
                                                         chunk, keep_mtp, is_last);
                    }
                    job->prefill_done += chunk;
                    if (is_last) {
                        if (!job->has_images && job->prompt_ids.size() >= 32) {
                            e.save_prefix_slot(pre_slot, job->prompt_ids);
                        }
                        if (opts.cache_rebalance && n_dec == 0) {
                            e.rebalance_expert_cache(24, 0.5f);
                        }
                        job->prompt_embeds.clear();
                        job->prompt_embeds.shrink_to_fit();
                        job->t_dec0 = clock_t_::now();
                        {
                            std::lock_guard<std::mutex> lk(job->mtx);
                            job->prefill_ms = ms_since(job->t_pre0);
                            job->started_decode = true;
                        }
                        job->last_tok = next_tok;
                        if (push_job_tok(job, next_tok)) {
                            job->state = BatchJob::DECODING;
                        } else {
                            job->state = BatchJob::DONE;
                        }
                    }
                } catch (const std::exception& ex) {
                    fail_job(job, 500, ex.what());
                    slots[pre_slot].reset();
                }
            }

            // 6. Decode step across all DECODING slots in ONE batched pass (or solo MTP K=1 on slot 0!)
            int dec_slots[kMaxBatchT];
            int32_t dec_toks[kMaxBatchT];
            int B = 0;
            for (int sl = 0; sl < max_slots; ++sl) {
                if (slots[sl] && slots[sl]->state == BatchJob::DECODING &&
                    !slots[sl]->cancelled.load(std::memory_order_relaxed)) {
                    dec_slots[B] = sl;
                    dec_toks[B]  = slots[sl]->last_tok;
                    ++B;
                }
            }

            if (B > 0) {
                try {
                    Engine& e = ensure_engine();
                    if (B == 1 && dec_slots[0] == 0 && slots[0]->use_mtp && e.slot_mtp_valid(0)) {
                        std::vector<int32_t> emitted;
                        int acc = 0;
                        e.spec_round(dec_toks[0], opts.mtp_draft, emitted, acc);
                        for (int32_t tk : emitted) {
                            slots[0]->last_tok = tk;
                            if (!push_job_tok(slots[0], tk)) {
                                slots[0]->state = BatchJob::DONE;
                                break;
                            }
                            if (slots[0]->cancelled.load(std::memory_order_relaxed)) {
                                slots[0]->state = BatchJob::DONE;
                                break;
                            }
                        }
                    } else {
                        int32_t picks[kMaxBatchT];
                        e.step_batch(dec_slots, dec_toks, B, picks);
                        for (int b = 0; b < B; ++b) {
                            int sl = dec_slots[b];
                            slots[sl]->last_tok = picks[b];
                            if (!push_job_tok(slots[sl], picks[b])) {
                                slots[sl]->state = BatchJob::DONE;
                            }
                        }
                    }
                    ++step_counter;
                    if (opts.cache_rebalance && (step_counter % 64 == 0)) {
                        e.rebalance_expert_cache(4, 1.5f);
                    }
                } catch (const std::exception& ex) {
                    for (int b = 0; b < B; ++b) {
                        int sl = dec_slots[b];
                        fail_job(slots[sl], 500, ex.what());
                        slots[sl].reset();
                    }
                }
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[server] scheduler unexpected error (%s); failing active slots & resetting engine\n", ex.what());
            for (int sl = 0; sl < max_slots; ++sl) {
                if (slots[sl]) {
                    fail_job(slots[sl], 500, ex.what());
                    slots[sl].reset();
                }
            }
            eng.reset();
            eng_loaded.store(false, std::memory_order_relaxed);
        }
        }
    });
    struct SchedGuard {
        std::atomic<bool>& stop;
        std::condition_variable& cv;
        std::thread& th;
        ~SchedGuard() {
            stop.store(true);
            cv.notify_all();
            if (th.joinable()) th.join();
        }
    } sched_guard{stop_sched, sched_cv, sched_thread};

    m5_sock_t listen_sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listen_sock == kInvalidSock) {
        throw std::runtime_error("socket() failed");
    }
    struct ListenGuard {
        m5_sock_t s;
        ~ListenGuard() { m5_close_sock(s); }
    } listen_guard{listen_sock};

    int yes = 1;
    ::setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(opts.port));
    if (opts.host == "0.0.0.0" || opts.host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) != 1) {
        throw std::runtime_error("invalid bind host: " + opts.host);
    }
    if (::bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        throw std::runtime_error(strfmt("bind(%s:%d) failed", opts.host.c_str(), opts.port));
    }
    if (::listen(listen_sock, 32) != 0) {
        throw std::runtime_error("listen() failed");
    }

    std::printf("[server] listening on http://%s:%d (model=%s, slots=%d, mtp_draft=%d, vision=%s)\n",
                opts.host.c_str(), opts.port, opts.model_alias.c_str(), max_slots, opts.mtp_draft,
                opts.vision ? "enabled" : "off");
    std::fflush(stdout);

    auto handle_client = [&](m5_sock_t client) {
        struct SockGuard { m5_sock_t s; ~SockGuard() { m5_close_sock(s); } } sg{client};

        HttpRequest req;
        std::string rerr;
        int rc = read_http_request(client, req, rerr);
        if (rc != 0) {
            send_error(client, rc, "Bad Request", rerr);
            return;
        }
        if (req.method == "OPTIONS") {
            send_all(client, std::string("HTTP/1.1 204 No Content\r\n") + kCors + "Content-Length: 0\r\nConnection: close\r\n\r\n");
            return;
        }
        if (req.path == "/health" && req.method == "GET") {
            Json h = Json::object();
            h.set("status", "ok");
            h.set("model", opts.model_alias);
            h.set("loaded", eng_loaded.load(std::memory_order_relaxed));
            h.set("vision", opts.vision != nullptr);
            h.set("slots", (int64_t)max_slots);
            h.set("active_slots", (int64_t)active_count.load(std::memory_order_relaxed));
            h.set("queued", (int64_t)queued_count.load(std::memory_order_relaxed));
            send_json(client, 200, "OK", h);
            return;
        }
        if (!check_auth(req, opts.api_key)) {
            send_error(client, 401, "Unauthorized", "invalid or missing bearer token", "authentication_error");
            return;
        }
        if (req.path == "/v1/models" && req.method == "GET") {
            Json m = Json::object();
            m.set("id", opts.model_alias);
            m.set("object", "model");
            m.set("created", (int64_t)std::time(nullptr));
            m.set("owned_by", "mistral5");
            Json arr = Json::array();
            arr.push(std::move(m));
            Json root = Json::object();
            root.set("object", "list");
            root.set("data", std::move(arr));
            send_json(client, 200, "OK", root);
            return;
        }

        if (req.method != "POST") {
            send_error(client, 405, "Method Not Allowed", "expected POST");
            return;
        }

        Json body;
        std::string perr;
        if (!Json::parse(req.body, body, &perr) || !body.is_object()) {
            send_error(client, 400, "Bad Request", "invalid JSON body: " + perr);
            return;
        }

        try {
            if (req.path == "/tokenize") {
                const Json* content = body.find("content");
                if (!content || !content->is_string()) { send_error(client, 400, "Bad Request", "missing content"); return; }
                bool add_bos = body.find("add_special") ? body.find("add_special")->as_bool(false) : false;
                auto ids = tok.encode(content->sval, add_bos, true);
                Json arr = Json::array();
                for (int32_t id : ids) arr.push((int64_t)id);
                Json resp = Json::object();
                resp.set("tokens", std::move(arr));
                send_json(client, 200, "OK", resp);
                return;
            }
            if (req.path == "/detokenize") {
                const Json* tokens = body.find("tokens");
                if (!tokens || !tokens->is_array()) { send_error(client, 400, "Bad Request", "missing tokens array"); return; }
                std::vector<int32_t> ids;
                for (const auto& t : tokens->arr) ids.push_back((int32_t)t.as_int(0));
                Json resp = Json::object();
                resp.set("content", tok.decode(ids, false));
                send_json(client, 200, "OK", resp);
                return;
            }
            if (req.path == "/apply-template") {
                const Json* msgs = body.find("messages");
                if (!msgs) { send_error(client, 400, "Bad Request", "missing messages"); return; }
                const Json* tools = body.find("tools");
                ChatOptions copts = chat_options_from_request(body, opts.default_effort);
                std::vector<std::string> img_urls;
                auto pieces = render_chat(*msgs, tools, copts, img_urls);
                Json resp = Json::object();
                resp.set("prompt", flatten_prompt(pieces));
                send_json(client, 200, "OK", resp);
                return;
            }

            if (req.path != "/v1/chat/completions" && req.path != "/v1/completions") {
                send_error(client, 404, "Not Found", "unknown endpoint: " + req.path);
                return;
            }

            auto job = std::make_shared<BatchJob>();
            job->path    = req.path;
            job->is_chat = (req.path == "/v1/chat/completions");
            job->stream  = body.find("stream") ? body.find("stream")->as_bool(false) : false;
            if (const Json* so = body.find("stream_options"); so && so->is_object()) {
                if (const Json* iu = so->find("include_usage")) job->include_usage = iu->as_bool(false);
            }
            job->max_tokens = 32768;
            if (const Json* mt = body.find("max_completion_tokens"); mt && mt->is_number()) job->max_tokens = (int)mt->as_int(job->max_tokens);
            else if (const Json* mt = body.find("max_tokens"); mt && mt->is_number()) job->max_tokens = (int)mt->as_int(job->max_tokens);
            if (job->max_tokens < 1) job->max_tokens = 1;

            job->sp    = parse_sampling(body, opts.default_sampling, opts.has_default_seed);
            job->stops = parse_stops(body);
            const Json* tools = job->is_chat ? body.find("tools") : nullptr;
            job->has_tools = (tools && tools->is_array() && !tools->arr.empty());
            job->req_id    = random_id(job->is_chat ? "chatcmpl" : "cmpl");
            job->created   = (int64_t)std::time(nullptr);

            if (job->is_chat) {
                const Json* msgs = body.find("messages");
                if (!msgs) { send_error(client, 400, "Bad Request", "missing messages"); return; }
                ChatOptions copts = chat_options_from_request(body, opts.default_effort);
                std::vector<std::string> img_urls;
                auto pieces = render_chat(*msgs, tools, copts, img_urls);
                if (!img_urls.empty()) {
                    if (!opts.vision) {
                        send_error(client, 400, "Bad Request", "server started without --vision; cannot process image_url");
                        return;
                    }
                    // Fetch & decode image bytes on this HTTP thread so slow URLs never stall active decoding slots!
                    job->decoded_imgs.reserve(img_urls.size());
                    for (const auto& u : img_urls) {
                        auto bytes = fetch_image_url(u, false);
                        uint64_t h = hash_bytes64(bytes);
                        job->decoded_imgs.emplace_back(decode_image_bytes(bytes), h);
                    }
                    job->has_images = true;
                    job->pieces     = std::move(pieces);
                } else {
                    for (const auto& p : pieces) {
                        auto seg = tok.encode(p.text, false, p.special);
                        job->prompt_ids.insert(job->prompt_ids.end(), seg.begin(), seg.end());
                    }
                    if (job->prompt_ids.empty()) { send_error(client, 400, "Bad Request", "empty prompt"); return; }
                }
            } else {
                const Json* pr = body.find("prompt");
                if (!pr || !pr->is_string()) { send_error(client, 400, "Bad Request", "missing prompt"); return; }
                job->prompt_ids = tok.encode(pr->sval, true, true);
                if (job->prompt_ids.empty()) { send_error(client, 400, "Bad Request", "empty prompt"); return; }
            }

            // Enqueue into continuous-batching scheduler
            {
                std::lock_guard<std::mutex> lk(sched_mtx);
                pending_q.push_back(job);
                queued_count.store((int)pending_q.size(), std::memory_order_relaxed);
            }
            sched_cv.notify_one();

            // Wait until either prefill finishes (first token / decode started) or admission fails
            {
                std::unique_lock<std::mutex> lk(job->mtx);
                job->cv.wait(lk, [&]() { return job->started_decode || job->done; });
                if (job->http_err_code != 0) {
                    send_error(client, job->http_err_code,
                               job->http_err_code == 400 ? "Bad Request" : "Internal Server Error",
                               job->err_msg,
                               job->http_err_code == 400 ? "invalid_request_error" : "server_error");
                    return;
                }
            }

            StreamParser parser(job->has_tools, job->stops);
            EventStream sse(client);
            if (job->stream) {
                sse.start();
                if (job->is_chat) {
                    Json delta = Json::object();
                    delta.set("role", "assistant");
                    Json ch = Json::object();
                    ch.set("index", 0);
                    ch.set("delta", std::move(delta));
                    ch.set("finish_reason", nullptr);
                    Json choices = Json::array();
                    choices.push(std::move(ch));
                    Json chunk = Json::object();
                    chunk.set("id", job->req_id);
                    chunk.set("object", "chat.completion.chunk");
                    chunk.set("created", job->created);
                    chunk.set("model", opts.model_alias);
                    chunk.set("choices", std::move(choices));
                    sse.send(chunk);
                }
            }

            std::string acc_reasoning, acc_content;
            std::vector<ToolCall> acc_tools;
            int comp_toks = 0;
            bool hit_stop = false;
            bool hit_eos  = false;

            auto emit_delta = [&](const StreamParser::Delta& d) {
                acc_reasoning += d.reasoning;
                acc_content   += d.content;
                for (const auto& tc : d.tool_calls) acc_tools.push_back(tc);
                if (!job->stream) return;
                if (job->is_chat) {
                    if (d.reasoning.empty() && d.content.empty() && d.tool_calls.empty()) return;
                    Json delta = Json::object();
                    if (!d.reasoning.empty()) delta.set("reasoning_content", d.reasoning);
                    if (!d.content.empty())   delta.set("content", d.content);
                    if (!d.tool_calls.empty()) {
                        Json tcs = Json::array();
                        int base_idx = (int)(acc_tools.size() - d.tool_calls.size());
                        for (size_t i = 0; i < d.tool_calls.size(); ++i) {
                            tcs.push(tool_call_json(d.tool_calls[i], base_idx + (int)i, true));
                        }
                        delta.set("tool_calls", std::move(tcs));
                    }
                    Json ch = Json::object();
                    ch.set("index", 0);
                    ch.set("delta", std::move(delta));
                    ch.set("finish_reason", nullptr);
                    Json choices = Json::array();
                    choices.push(std::move(ch));
                    Json chunk = Json::object();
                    chunk.set("id", job->req_id);
                    chunk.set("object", "chat.completion.chunk");
                    chunk.set("created", job->created);
                    chunk.set("model", opts.model_alias);
                    chunk.set("choices", std::move(choices));
                    sse.send(chunk);
                } else {
                    std::string txt = d.reasoning + d.content;
                    if (txt.empty()) return;
                    Json ch = Json::object();
                    ch.set("index", 0);
                    ch.set("text", txt);
                    ch.set("finish_reason", nullptr);
                    Json choices = Json::array();
                    choices.push(std::move(ch));
                    Json chunk = Json::object();
                    chunk.set("id", job->req_id);
                    chunk.set("object", "text_completion");
                    chunk.set("created", job->created);
                    chunk.set("model", opts.model_alias);
                    chunk.set("choices", std::move(choices));
                    sse.send(chunk);
                }
            };

            // Drain tokens produced by the continuous-batching scheduler in real time
            for (;;) {
                std::deque<int32_t> batch;
                bool is_done = false;
                {
                    std::unique_lock<std::mutex> lk(job->mtx);
                    job->cv.wait(lk, [&]() { return !job->out_tokens.empty() || job->done; });
                    batch.swap(job->out_tokens);
                    is_done = job->done;
                    hit_eos = job->hit_eos;
                }
                for (int32_t tk : batch) {
                    ++comp_toks;
                    StreamParser::Delta d;
                    if (parser.feed(tok.decode_token(tk), d)) hit_stop = true;
                    emit_delta(d);
                    if (hit_stop || comp_toks >= job->max_tokens || (job->stream && !sse.alive())) {
                        job->cancelled.store(true, std::memory_order_relaxed);
                        is_done = true;
                        break;
                    }
                }
                if (is_done) break;
            }
            {
                StreamParser::Delta d;
                parser.finish(d);
                emit_delta(d);
            }

            int prompt_len = 0, cached_toks = 0, final_err_code = 0;
            std::string final_err_msg;
            double prefill_ms = 0.0, decode_ms = 0.0;
            {
                std::lock_guard<std::mutex> lk(job->mtx);
                prompt_len     = job->prompt_len;
                cached_toks    = job->cached_toks;
                prefill_ms     = job->prefill_ms;
                decode_ms      = (job->decode_ms > 0.0) ? job->decode_ms : ms_since(job->t_dec0);
                hit_eos        = hit_eos || job->hit_eos;
                final_err_code = job->http_err_code;
                final_err_msg  = job->err_msg;
            }

            if (final_err_code != 0) {
                std::fprintf(stderr, "[server] decode error (%d) on %s: %s\n",
                             final_err_code, job->path.c_str(), final_err_msg.c_str());
                if (job->stream) {
                    Json err_obj = Json::object();
                    err_obj.set("message", final_err_msg);
                    err_obj.set("type", "server_error");
                    Json ev = Json::object();
                    ev.set("error", std::move(err_obj));
                    sse.send(ev);
                    sse.finish_chunked();
                } else {
                    send_error(client, final_err_code, "Internal Server Error", final_err_msg, "server_error");
                }
                return;
            }

            const char* finish_reason = !acc_tools.empty() ? "tool_calls"
                                      : (hit_eos || hit_stop) ? "stop"
                                      : "length";

            std::printf("[server] %s prompt=%d(cached=%d) gen=%d | pre=%.0fms dec=%.0fms (%.1f tok/s) finish=%s\n",
                        job->path.c_str(), prompt_len, cached_toks, comp_toks,
                        prefill_ms, decode_ms,
                        decode_ms > 0 ? comp_toks * 1000.0 / decode_ms : 0.0,
                        finish_reason);
            std::fflush(stdout);

            if (job->stream) {
                Json ch = Json::object();
                ch.set("index", 0);
                if (job->is_chat) ch.set("delta", Json::object());
                else              ch.set("text", "");
                ch.set("finish_reason", finish_reason);
                Json choices = Json::array();
                choices.push(std::move(ch));
                Json chunk = Json::object();
                chunk.set("id", job->req_id);
                chunk.set("object", job->is_chat ? "chat.completion.chunk" : "text_completion");
                chunk.set("created", job->created);
                chunk.set("model", opts.model_alias);
                chunk.set("choices", std::move(choices));
                if (job->include_usage) chunk.set("usage", usage_json(prompt_len, comp_toks, prefill_ms, decode_ms, cached_toks));
                sse.send(chunk);
                sse.end();
            } else if (job->is_chat) {
                Json msg = Json::object();
                msg.set("role", "assistant");
                msg.set("content", acc_content);
                if (!acc_reasoning.empty()) msg.set("reasoning_content", acc_reasoning);
                if (!acc_tools.empty()) {
                    Json tcs = Json::array();
                    for (size_t i = 0; i < acc_tools.size(); ++i) tcs.push(tool_call_json(acc_tools[i], (int)i, false));
                    msg.set("tool_calls", std::move(tcs));
                }
                Json ch = Json::object();
                ch.set("index", 0);
                ch.set("message", std::move(msg));
                ch.set("finish_reason", finish_reason);
                Json choices = Json::array();
                choices.push(std::move(ch));
                Json resp = Json::object();
                resp.set("id", job->req_id);
                resp.set("object", "chat.completion");
                resp.set("created", job->created);
                resp.set("model", opts.model_alias);
                resp.set("choices", std::move(choices));
                resp.set("usage", usage_json(prompt_len, comp_toks, prefill_ms, decode_ms, cached_toks));
                send_json(client, 200, "OK", resp);
            } else {
                Json ch = Json::object();
                ch.set("index", 0);
                ch.set("text", acc_reasoning + acc_content);
                ch.set("finish_reason", finish_reason);
                Json choices = Json::array();
                choices.push(std::move(ch));
                Json resp = Json::object();
                resp.set("id", job->req_id);
                resp.set("object", "text_completion");
                resp.set("created", job->created);
                resp.set("model", opts.model_alias);
                resp.set("choices", std::move(choices));
                resp.set("usage", usage_json(prompt_len, comp_toks, prefill_ms, decode_ms, cached_toks));
                send_json(client, 200, "OK", resp);
            }
        } catch (const std::exception& ex) {
            send_error(client, 500, "Internal Server Error", ex.what(), "server_error");
        }
    };

    for (;;) {
        m5_sock_t client = ::accept(listen_sock, nullptr, nullptr);
        if (client == kInvalidSock) continue;
        try {
            std::thread(handle_client, client).detach();
        } catch (const std::exception& ex) {
            send_error(client, 503, "Service Unavailable",
                       std::string("failed to spawn worker thread: ") + ex.what(), "server_error");
            m5_close_sock(client);
        }
    }

    return 0;
}

} // namespace mistral5
