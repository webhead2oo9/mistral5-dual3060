#include "tokenizer.h"
#include "common.h"
#include "unicode_table.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace mistral5 {

static std::string b64_decode(const char* s, size_t len) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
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
    std::string out;
    out.reserve((len * 3) / 4);
    int val = 0, valb = -8;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '=') break;
        int d = T[c];
        if (d < 0) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((char)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

// Fast streaming JSON helpers for 33 MB tekken.json (avoids 262k Json DOM nodes)
static void skip_ws(const char*& p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
}

static std::string parse_json_str(const char*& p, const char* end) {
    if (p >= end || *p != '"') throw std::runtime_error("tekken.json: expected string");
    ++p;
    std::string out;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) {
            ++p;
            char c = *p++;
            switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 <= end) {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = p[k];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                        }
                        p += 4;
                        if (cp < 0x80) out.push_back((char)cp);
                        else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                    }
                    break;
                }
                default: out.push_back(c); break;
            }
        } else {
            out.push_back(*p++);
        }
    }
    if (p < end && *p == '"') ++p;
    return out;
}

static int64_t parse_json_int(const char*& p, const char* end) {
    skip_ws(p, end);
    bool neg = false;
    if (p < end && *p == '-') { neg = true; ++p; }
    int64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
    return neg ? -v : v;
}

static void skip_json_val(const char*& p, const char* end) {
    skip_ws(p, end);
    if (p >= end) return;
    if (*p == '"') {
        ++p;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) p += 2;
            else ++p;
        }
        if (p < end) ++p;
    } else if (*p == '{' || *p == '[') {
        char open = *p++, close = (open == '{') ? '}' : ']';
        int depth = 1;
        while (p < end && depth > 0) {
            if (*p == '"') { skip_json_val(p, end); continue; }
            if (*p == open) ++depth;
            else if (*p == close) --depth;
            ++p;
        }
    } else {
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t')
            ++p;
    }
}

void Tokenizer::load_tekken_json(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(strfmt("cannot open tokenizer %s", path.c_str()));
    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    const char* p = buf.data();
    const char* end = p + buf.size();
    skip_ws(p, end);
    if (p >= end || *p != '{') throw std::runtime_error("tekken.json: expected object");
    ++p;

    struct RawVocab { int32_t rank; std::string bytes; };
    struct RawSpecial { int32_t rank; std::string str; };
    std::vector<RawVocab> raw_vocab;
    std::vector<RawSpecial> raw_specials;
    raw_vocab.reserve(262144);

    while (p < end) {
        skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { ++p; continue; }
        std::string key = parse_json_str(p, end);
        skip_ws(p, end);
        if (p < end && *p == ':') ++p;
        skip_ws(p, end);

        if (key == "config" && p < end && *p == '{') {
            ++p;
            while (p < end) {
                skip_ws(p, end);
                if (*p == '}') { ++p; break; }
                if (*p == ',') { ++p; continue; }
                std::string ck = parse_json_str(p, end);
                skip_ws(p, end); if (*p == ':') ++p; skip_ws(p, end);
                if (ck == "default_vocab_size" || ck == "num_vocab_tokens") {
                    vocab_size_ = (int32_t)parse_json_int(p, end);
                } else if (ck == "default_num_special_tokens") {
                    num_special_ = (int32_t)parse_json_int(p, end);
                } else {
                    skip_json_val(p, end);
                }
            }
        } else if (key == "vocab" && p < end && *p == '[') {
            ++p;
            while (p < end) {
                skip_ws(p, end);
                if (*p == ']') { ++p; break; }
                if (*p == ',') { ++p; continue; }
                if (*p != '{') { skip_json_val(p, end); continue; }
                ++p;
                int32_t rank = -1;
                std::string b64;
                while (p < end) {
                    skip_ws(p, end);
                    if (*p == '}') { ++p; break; }
                    if (*p == ',') { ++p; continue; }
                    std::string vk = parse_json_str(p, end);
                    skip_ws(p, end); if (*p == ':') ++p; skip_ws(p, end);
                    if (vk == "rank") rank = (int32_t)parse_json_int(p, end);
                    else if (vk == "token_bytes") b64 = parse_json_str(p, end);
                    else skip_json_val(p, end);
                }
                if (rank >= 0) {
                    raw_vocab.push_back({rank, b64_decode(b64.data(), b64.size())});
                }
            }
        } else if (key == "special_tokens" && p < end && *p == '[') {
            ++p;
            while (p < end) {
                skip_ws(p, end);
                if (*p == ']') { ++p; break; }
                if (*p == ',') { ++p; continue; }
                if (*p != '{') { skip_json_val(p, end); continue; }
                ++p;
                int32_t rank = -1;
                std::string sstr;
                while (p < end) {
                    skip_ws(p, end);
                    if (*p == '}') { ++p; break; }
                    if (*p == ',') { ++p; continue; }
                    std::string sk = parse_json_str(p, end);
                    skip_ws(p, end); if (*p == ':') ++p; skip_ws(p, end);
                    if (sk == "rank") rank = (int32_t)parse_json_int(p, end);
                    else if (sk == "token_str") sstr = parse_json_str(p, end);
                    else skip_json_val(p, end);
                }
                if (rank >= 0 && !sstr.empty()) {
                    raw_specials.push_back({rank, std::move(sstr)});
                }
            }
        } else {
            skip_json_val(p, end);
        }
    }

    int32_t max_id = vocab_size_;
    for (const auto& s : raw_specials) max_id = std::max(max_id, s.rank + 1);
    for (const auto& v : raw_vocab)    max_id = std::max(max_id, num_special_ + v.rank + 1);
    vocab_size_ = max_id;

    id_to_bytes_.assign(vocab_size_, "");
    is_special_.assign(vocab_size_, false);
    bytes_to_rank_.clear();
    bytes_to_rank_.reserve(raw_vocab.size() * 2);
    special_to_id_.clear();
    specials_sorted_.clear();

    for (const auto& s : raw_specials) {
        if (s.rank >= 0 && s.rank < vocab_size_) {
            id_to_bytes_[s.rank] = s.str;
            is_special_[s.rank] = true;
            special_to_id_[s.str] = s.rank;
            if (s.str.rfind("<SPECIAL_", 0) != 0) {
                specials_sorted_.push_back({s.str, s.rank});
            }
        }
    }
    std::sort(specials_sorted_.begin(), specials_sorted_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    for (const auto& v : raw_vocab) {
        int32_t id = num_special_ + v.rank;
        if (id >= 0 && id < vocab_size_) {
            id_to_bytes_[id] = v.bytes;
            bytes_to_rank_[v.bytes] = v.rank;
        }
    }

    bos_id_ = special_id("<s>", 1);
    eos_id_ = special_id("</s>", 2);
}

int32_t Tokenizer::special_id(const std::string& name, int32_t fallback) const {
    auto it = special_to_id_.find(name);
    return it == special_to_id_.end() ? fallback : it->second;
}

static inline uint32_t decode_utf8(const std::string& s, size_t& pos) {
    unsigned char c = (unsigned char)s[pos];
    if (c < 0x80) { ++pos; return c; }
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((c & 0x1F) << 6) | ((unsigned char)s[pos + 1] & 0x3F);
        pos += 2; return cp;
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((c & 0x0F) << 12) | (((unsigned char)s[pos + 1] & 0x3F) << 6) | ((unsigned char)s[pos + 2] & 0x3F);
        pos += 3; return cp;
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((c & 0x07) << 18) | (((unsigned char)s[pos + 1] & 0x3F) << 12) |
                      (((unsigned char)s[pos + 2] & 0x3F) << 6) | ((unsigned char)s[pos + 3] & 0x3F);
        pos += 4; return cp;
    }
    ++pos;
    return c;
}

static inline uint8_t cp_flags(uint32_t cp) {
    return mistral5::unicode::flags(cp);
}

// Pre-tokenize text according to Tekken v15 regex pattern (letter/mark runs, 1-3 digit runs,
// punctuation runs, newline/whitespace runs).
static std::vector<std::string> tekken_pretokenize(const std::string& text) {
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    size_t p = 0;
    while (p < text.size()) {
        offs.push_back(p);
        cps.push_back(decode_utf8(text, p));
    }
    offs.push_back(text.size());
    const size_t n = cps.size();

    auto is_L = [&](size_t i) { return (cp_flags(cps[i]) & mistral5::unicode::kLetter) != 0; };
    auto is_M = [&](size_t i) { return (cp_flags(cps[i]) & mistral5::unicode::kMark) != 0; };
    auto is_N = [&](size_t i) { return (cp_flags(cps[i]) & mistral5::unicode::kNumber) != 0; };
    auto is_S = [&](size_t i) { return (cp_flags(cps[i]) & mistral5::unicode::kSpace) != 0; };
    auto is_NL = [&](size_t i) { return cps[i] == '\r' || cps[i] == '\n'; };

    std::vector<std::string> chunks;
    size_t i = 0;
    while (i < n) {
        size_t start = i;
        // 1. Optional non-[\r\n\p{L}\p{N}] followed by letters/marks
        if (!is_NL(i) && !is_L(i) && !is_N(i) && i + 1 < n && (is_L(i + 1) || is_M(i + 1))) {
            ++i;
            while (i < n && (is_L(i) || is_M(i))) ++i;
            chunks.push_back(text.substr(offs[start], offs[i] - offs[start]));
            continue;
        }
        if (is_L(i) || is_M(i)) {
            while (i < n && (is_L(i) || is_M(i))) ++i;
            chunks.push_back(text.substr(offs[start], offs[i] - offs[start]));
            continue;
        }
        // 2. Numbers: groups of 3 from the right (\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))) in O(L) linear time
        if (is_N(i)) {
            size_t j = i;
            while (j < n && is_N(j)) ++j;
            size_t take = (j - i) % 3;
            if (take == 0) take = 3;
            while (i < j) {
                size_t s_idx = i;
                i += take;
                chunks.push_back(text.substr(offs[s_idx], offs[i] - offs[s_idx]));
                take = 3;
            }
            continue;
        }
        // 3. Whitespace + newlines: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_S(i)) {
            size_t j = i;
            size_t last_nl = std::string::npos;
            while (j < n && is_S(j)) {
                if (is_NL(j)) last_nl = j;
                ++j;
            }
            if (last_nl != std::string::npos) {
                i = last_nl + 1;
            } else if (j < n && j > i + 1) {
                // \s+(?!\S): leave last space for the next token
                i = j - 1;
            } else {
                i = j;
            }
            chunks.push_back(text.substr(offs[start], offs[i] - offs[start]));
            continue;
        }
        // 4. Punctuation / symbols: [^\s\p{L}\p{N}]+[\r\n/]*
        if (cps[i] == ' ' && i + 1 < n && !is_S(i + 1) && !is_L(i + 1) && !is_N(i + 1)) ++i;
        while (i < n && !is_S(i) && !is_L(i) && !is_N(i)) ++i;
        while (i < n && (is_NL(i) || cps[i] == '/')) ++i;
        if (i == start) ++i;
        chunks.push_back(text.substr(offs[start], offs[i] - offs[start]));
    }
    return chunks;
}

void Tokenizer::bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;
    // Direct whole-chunk lookup fast path
    auto it_all = bytes_to_rank_.find(chunk);
    if (it_all != bytes_to_rank_.end()) {
        out.push_back(num_special_ + it_all->second);
        return;
    }

    // Tiktoken BPE: represent parts as byte spans [parts[i], parts[i+1])
    std::vector<size_t> parts;
    parts.reserve(chunk.size() + 1);
    for (size_t i = 0; i <= chunk.size(); ++i) parts.push_back(i);

    auto get_rank = [&](size_t idx) -> int32_t {
        if (idx + 2 >= parts.size()) return INT32_MAX;
        std::string sub = chunk.substr(parts[idx], parts[idx + 2] - parts[idx]);
        auto it = bytes_to_rank_.find(sub);
        return it == bytes_to_rank_.end() ? INT32_MAX : it->second;
    };

    while (parts.size() > 2) {
        int32_t best_rank = INT32_MAX;
        size_t best_i = 0;
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            int32_t r = get_rank(i);
            if (r < best_rank) {
                best_rank = r;
                best_i = i;
            }
        }
        if (best_rank == INT32_MAX) break;
        parts.erase(parts.begin() + (ptrdiff_t)(best_i + 1));
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        std::string piece = chunk.substr(parts[i], parts[i + 1] - parts[i]);
        auto it = bytes_to_rank_.find(piece);
        if (it != bytes_to_rank_.end()) {
            out.push_back(num_special_ + it->second);
        } else {
            for (unsigned char b : piece) out.push_back(num_special_ + (int32_t)b);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);

    size_t pos = 0;
    while (pos < text.size()) {
        size_t next_sp = std::string::npos;
        size_t sp_len = 0;
        int32_t sp_id = -1;
        if (parse_special) {
            // Find earliest matching special token (longest match on tie)
            for (const auto& kv : specials_sorted_) {
                size_t f = text.find(kv.first, pos);
                if (f != std::string::npos) {
                    if (f < next_sp || (f == next_sp && kv.first.size() > sp_len)) {
                        next_sp = f;
                        sp_len = kv.first.size();
                        sp_id = kv.second;
                    }
                }
            }
        }

        size_t seg_end = (next_sp == std::string::npos) ? text.size() : next_sp;
        if (seg_end > pos) {
            std::string seg = text.substr(pos, seg_end - pos);
            for (const auto& ch : tekken_pretokenize(seg)) {
                bpe_encode_chunk(ch, out);
            }
        }
        if (next_sp != std::string::npos) {
            out.push_back(sp_id);
            pos = next_sp + sp_len;
        } else {
            break;
        }
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= (int32_t)id_to_bytes_.size()) return "";
    return id_to_bytes_[id];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || id >= (int32_t)id_to_bytes_.size()) continue;
        if (skip_special && is_special_[id]) continue;
        out += id_to_bytes_[id];
    }
    return out;
}

std::string Tokenizer::format_chat(const std::string& system_prompt,
                                   const std::string& user_prompt,
                                   const std::string& reasoning_effort) const {
    std::string s = "<s>";
    if (!system_prompt.empty()) {
        s += "[SYSTEM_PROMPT]" + system_prompt + "[/SYSTEM_PROMPT]";
    }
    s += "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + reasoning_effort + "\"}[/MODEL_SETTINGS]";
    s += "[INST]" + user_prompt + "[/INST]";
    return s;
}

} // namespace mistral5
