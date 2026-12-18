#include "chat.h"
#include "common.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace mistral5 {

namespace {

std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return std::string(s.substr(a, b - a));
}

size_t complete_utf8_prefix(std::string_view s) {
    if (s.empty()) return 0;
    size_t n = s.size();
    // Walk back up to 3 bytes to check if the trailing byte sequence is an incomplete UTF-8 codepoint
    size_t start = (n > 4) ? (n - 4) : 0;
    size_t i = start;
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        size_t need = 1;
        if ((c & 0x80) == 0)       need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { ++i; continue; } // stray continuation byte
        if (i + need > n) return i;
        i += need;
    }
    return n;
}

void render_content(const Json& msg, const std::string& role,
                    std::vector<PromptPiece>& out,
                    std::vector<std::string>& image_urls)
{
    const Json* c = msg.find("content");
    if (!c || c->is_null()) return;
    if (c->is_string()) {
        if (!c->sval.empty()) out.push_back({c->sval, false, -1});
        return;
    }
    if (!c->is_array()) {
        throw std::runtime_error("message content must be a string or array");
    }
    for (const auto& part : c->arr) {
        if (!part.is_object()) continue;
        const Json* tp = part.find("type");
        const std::string type = (tp && tp->is_string()) ? tp->sval : "";
        if (type == "text") {
            const Json* tx = part.find("text");
            if (tx && tx->is_string() && !tx->sval.empty()) {
                out.push_back({tx->sval, false, -1});
            }
        } else if ((type == "image_url" || type == "image") && (role == "user" || role == "tool")) {
            std::string url;
            if (const Json* iu = part.find("image_url")) {
                if (iu->is_string()) url = iu->sval;
                else if (iu->is_object()) {
                    if (const Json* u = iu->find("url"); u && u->is_string()) url = u->sval;
                }
            } else if (const Json* u = part.find("url"); u && u->is_string()) {
                url = u->sval;
            }
            if (url.empty()) throw std::runtime_error("image_url part missing url");
            int idx = (int)image_urls.size();
            image_urls.push_back(std::move(url));
            out.push_back({"[IMG]", true, idx});
        } else if (type == "thinking" && role == "assistant") {
            const Json* th = part.find("thinking");
            const std::string t = (th && th->is_string()) ? th->sval : "";
            out.push_back({"[THINK]", true, -1});
            if (!t.empty()) out.push_back({t, false, -1});
            const Json* cl = part.find("closed");
            if (!cl || cl->as_bool(true)) {
                out.push_back({"[/THINK]", true, -1});
            }
        }
    }
}

} // namespace

ChatOptions chat_options_from_request(const Json& body, const std::string& default_effort) {
    ChatOptions o;
    o.reasoning_effort = default_effort.empty() ? "high" : default_effort;

    if (const Json* re = body.find("reasoning_effort"); re && re->is_string() && !re->sval.empty()) {
        o.reasoning_effort = re->sval;
    }
    if (const Json* kw = body.find("chat_template_kwargs"); kw && kw->is_object()) {
        if (const Json* re = kw->find("reasoning_effort"); re && re->is_string() && !re->sval.empty()) {
            o.reasoning_effort = re->sval;
        }
        if (const Json* et = kw->find("enable_thinking"); et && et->is_bool() && !et->as_bool(true)) {
            o.reasoning_effort = "low";
        }
    }
    if (o.reasoning_effort == "none" || o.reasoning_effort == "off" || o.reasoning_effort == "minimal") {
        o.reasoning_effort = "low";
    } else if (o.reasoning_effort == "medium") {
        o.reasoning_effort = "high";
    }
    if (o.reasoning_effort != "low" && o.reasoning_effort != "high" && o.reasoning_effort != "max") {
        throw std::runtime_error("reasoning_effort must be low, high, or max");
    }

    if (const Json* rf = body.find("response_format"); rf && rf->is_object()) {
        const Json* tp = rf->find("type");
        if (tp && tp->is_string() && tp->sval == "json_schema") {
            if (const Json* js = rf->find("json_schema"); js && js->is_object()) {
                if (const Json* sch = js->find("schema")) o.json_schema = sch;
            }
        }
    }
    if (const Json* cf = body.find("continue_final_message"); cf && cf->is_bool()) {
        o.continue_final = cf->as_bool(false);
    }
    return o;
}

std::vector<PromptPiece> render_chat(const Json& messages, const Json* tools, const ChatOptions& opts,
                                     std::vector<std::string>& out_image_urls)
{
    if (!messages.is_array()) throw std::runtime_error("messages must be an array");
    std::vector<PromptPiece> out;
    out_image_urls.clear();

    out.push_back({"<s>", true, -1});
    bool first_user = true;

    for (size_t mi = 0; mi < messages.arr.size(); ++mi) {
        const auto& msg = messages.arr[mi];
        if (!msg.is_object()) throw std::runtime_error("each message must be an object");
        const Json* rp = msg.find("role");
        const std::string role = (rp && rp->is_string()) ? rp->sval : "";

        if (role == "system" || role == "developer") {
            out.push_back({"[SYSTEM_PROMPT]", true, -1});
            render_content(msg, "system", out, out_image_urls);
            out.push_back({"[/SYSTEM_PROMPT]", true, -1});
        } else if (role == "user") {
            if (first_user) {
                first_user = false;
                if (tools && tools->is_array() && !tools->arr.empty()) {
                    out.push_back({"[AVAILABLE_TOOLS]", true, -1});
                    out.push_back({"[", false, -1});
                    for (size_t ti = 0; ti < tools->arr.size(); ++ti) {
                        const auto& tool = tools->arr[ti];
                        const Json* fn = tool.find("function");
                        if (!fn || !fn->is_object()) continue;
                        Json spec = Json::object();
                        spec.set("name", fn->find("name") ? *fn->find("name") : Json(""));
                        spec.set("description", fn->find("description") ? *fn->find("description") : Json(""));
                        spec.set("parameters", fn->find("parameters") ? *fn->find("parameters") : Json::object());
                        Json entry = Json::object();
                        entry.set("type", "function");
                        entry.set("function", std::move(spec));
                        out.push_back({entry.dump(), false, -1});
                        if (ti + 1 < tools->arr.size()) out.push_back({", ", false, -1});
                    }
                    out.push_back({"]", false, -1});
                    out.push_back({"[/AVAILABLE_TOOLS]", true, -1});
                }
                Json settings = Json::object();
                if (opts.json_schema && !opts.json_schema->is_null()) {
                    settings.set("json_schema", *opts.json_schema);
                }
                settings.set("reasoning_effort", opts.reasoning_effort);
                out.push_back({"[MODEL_SETTINGS]", true, -1});
                out.push_back({settings.dump(), false, -1});
                out.push_back({"[/MODEL_SETTINGS]", true, -1});
            }
            out.push_back({"[INST]", true, -1});
            render_content(msg, "user", out, out_image_urls);
            out.push_back({"[/INST]", true, -1});
        } else if (role == "assistant") {
            if (const Json* rc = msg.find("reasoning_content"); rc && rc->is_string() && !rc->sval.empty()) {
                out.push_back({"[THINK]", true, -1});
                out.push_back({rc->sval, false, -1});
                out.push_back({"[/THINK]", true, -1});
            }
            render_content(msg, "assistant", out, out_image_urls);
            if (const Json* tcs = msg.find("tool_calls"); tcs && tcs->is_array()) {
                for (const auto& call : tcs->arr) {
                    const Json* fn = call.find("function");
                    if (!fn || !fn->is_object()) continue;
                    const Json* nm = fn->find("name");
                    const std::string name = (nm && nm->is_string()) ? nm->sval : "";
                    const Json* ar = fn->find("arguments");
                    std::string args_str = "{}";
                    if (ar) args_str = ar->is_string() ? ar->sval : ar->dump();
                    out.push_back({"[TOOL_CALLS]", true, -1});
                    out.push_back({name, false, -1});
                    out.push_back({"[ARGS]", true, -1});
                    out.push_back({args_str, false, -1});
                }
            }
            const bool is_last = (mi + 1 == messages.arr.size());
            const Json* pref = msg.find("prefix");
            const bool is_prefix = (pref && pref->as_bool(false)) || (is_last && opts.continue_final);
            if (!is_prefix) {
                out.push_back({"</s>", true, -1});
            }
        } else if (role == "tool") {
            out.push_back({"[TOOL_RESULTS]", true, -1});
            render_content(msg, "tool", out, out_image_urls);
            out.push_back({"[/TOOL_RESULTS]", true, -1});
        } else {
            throw std::runtime_error("unsupported message role: " + role);
        }
    }
    return out;
}

std::string flatten_prompt(const std::vector<PromptPiece>& pieces) {
    std::string s;
    for (const auto& p : pieces) s += p.text;
    return s;
}

// --- Streaming Parser ------------------------------------------------------------------------------------------

StreamParser::StreamParser(bool has_tools, std::vector<std::string> stops)
    : has_tools_(has_tools), stops_(std::move(stops))
{
    stops_.erase(std::remove_if(stops_.begin(), stops_.end(), [](const std::string& s) { return s.empty(); }),
                 stops_.end());
}

void StreamParser::flush_utf8(std::string& pending, std::string& dst, bool eof) {
    if (pending.empty()) return;
    size_t n = complete_utf8_prefix(pending);
    if (n > 0) {
        dst.append(pending, 0, n);
        pending.erase(0, n);
    }
    if (eof && !pending.empty()) {
        // Replace any truncated/invalid trailing UTF-8 bytes with U+FFFD so JSON/SSE stays valid UTF-8 (RFC 8259)
        dst.append("\xEF\xBF\xBD");
        pending.clear();
    }
}

void StreamParser::emit_tool_calls_from_buf(Delta& d) {
    // Parse one or more "[TOOL_CALLS]<name>[ARGS]<json>" sequences inside tool_buf_,
    // skipping "[TOOL_CALLS]" markers that appear inside JSON string literals and rejecting truncated JSON!
    const std::string kTC = "[TOOL_CALLS]";
    const std::string kAR = "[ARGS]";
    auto find_outside_strings = [&](const std::string& s, const std::string& pat, size_t from) -> size_t {
        bool in_str = false;
        bool esc = false;
        for (size_t i = from; i < s.size(); ++i) {
            char ch = s[i];
            if (in_str) {
                if (esc) { esc = false; }
                else if (ch == '\\') { esc = true; }
                else if (ch == '"') { in_str = false; }
            } else {
                if (ch == '"') { in_str = true; }
                else if (s.compare(i, pat.size(), pat) == 0) { return i; }
            }
        }
        return std::string::npos;
    };

    size_t pos = 0;
    while (pos < tool_buf_.size()) {
        size_t s = tool_buf_.find(kTC, pos);
        if (s == std::string::npos) break;
        size_t name_start = s + kTC.size();
        size_t args_pos = tool_buf_.find(kAR, name_start);
        size_t next_tc  = (args_pos != std::string::npos)
                              ? find_outside_strings(tool_buf_, kTC, args_pos + kAR.size())
                              : tool_buf_.find(kTC, name_start);
        size_t block_end = (next_tc == std::string::npos) ? tool_buf_.size() : next_tc;
        if (args_pos == std::string::npos || args_pos >= block_end) {
            // Malformed: keep as content
            utf8_c_ += tool_buf_.substr(s, block_end - s);
            pos = block_end;
            continue;
        }
        std::string name = trim_ws(std::string_view(tool_buf_).substr(name_start, args_pos - name_start));
        std::string args = trim_ws(std::string_view(tool_buf_).substr(args_pos + kAR.size(), block_end - (args_pos + kAR.size())));
        if (name.empty()) {
            utf8_c_ += tool_buf_.substr(s, block_end - s);
            pos = block_end;
            continue;
        }
        Json parsed;
        if (args.empty()) args = "{}";
        if (!Json::parse(args, parsed) || !parsed.is_object()) {
            // Truncated or malformed JSON arguments: preserve as content rather than emitting broken tool_calls
            utf8_c_ += tool_buf_.substr(s, block_end - s);
            pos = block_end;
            continue;
        }
        ToolCall tc;
        tc.id = strfmt("call_%d", ++tool_counter_);
        tc.name = std::move(name);
        tc.arguments_json = parsed.dump();
        d.tool_calls.push_back(std::move(tc));
        pos = block_end;
    }
    tool_buf_.clear();
}

void StreamParser::process(bool eof, Delta& d) {
    static constexpr std::string_view kThinkOpen  = "[THINK]";
    static constexpr std::string_view kThinkClose = "[/THINK]";
    static constexpr std::string_view kToolCalls  = "[TOOL_CALLS]";

    auto longest_suffix_prefix = [](std::string_view s, std::string_view tag) -> size_t {
        size_t lim = std::min(s.size(), tag.size() - 1);
        for (size_t k = lim; k > 0; --k) {
            if (s.substr(s.size() - k) == tag.substr(0, k)) return k;
        }
        return 0;
    };

    for (;;) {
        if (state_ == State::Init) {
            // Skip any leading whitespace before checking for [THINK] or [TOOL_CALLS]
            size_t i = 0;
            while (i < buf_.size() && (buf_[i] == ' ' || buf_[i] == '\n' || buf_[i] == '\r' || buf_[i] == '\t')) ++i;
            std::string_view rem(buf_.data() + i, buf_.size() - i);
            if (rem.starts_with(kThinkOpen)) {
                buf_.erase(0, i + kThinkOpen.size());
                state_ = State::Reasoning;
                continue;
            }
            if (has_tools_ && rem.starts_with(kToolCalls)) {
                buf_.erase(0, i);
                state_ = State::ToolCall;
                continue;
            }
            if (!eof && (kThinkOpen.starts_with(rem) || (has_tools_ && kToolCalls.starts_with(rem)))) {
                break; // wait for more characters
            }
            state_ = State::Content;
            continue;
        }

        if (state_ == State::Reasoning) {
            size_t p = buf_.find(kThinkClose);
            if (p != std::string::npos) {
                utf8_r_.append(buf_, 0, p);
                flush_utf8(utf8_r_, d.reasoning, true);
                buf_.erase(0, p + kThinkClose.size());
                state_ = State::Content;
                continue;
            }
            if (has_tools_) {
                size_t pt = buf_.find(kToolCalls);
                if (pt != std::string::npos) {
                    utf8_r_.append(buf_, 0, pt);
                    flush_utf8(utf8_r_, d.reasoning, true);
                    buf_.erase(0, pt);
                    state_ = State::ToolCall;
                    continue;
                }
            }
            size_t hold = eof ? 0 : longest_suffix_prefix(buf_, kThinkClose);
            if (!eof && has_tools_) hold = std::max(hold, longest_suffix_prefix(buf_, kToolCalls));
            size_t emit_n = buf_.size() - hold;
            if (emit_n > 0) {
                utf8_r_.append(buf_, 0, emit_n);
                buf_.erase(0, emit_n);
                flush_utf8(utf8_r_, d.reasoning, eof);
            }
            if (eof) flush_utf8(utf8_r_, d.reasoning, true);
            break;
        }

        if (state_ == State::Content) {
            if (has_tools_) {
                size_t pt = buf_.find(kToolCalls);
                if (pt != std::string::npos) {
                    utf8_c_.append(buf_, 0, pt);
                    flush_utf8(utf8_c_, d.content, true);
                    buf_.erase(0, pt);
                    state_ = State::ToolCall;
                    continue;
                }
            }
            size_t hold = (!eof && has_tools_) ? longest_suffix_prefix(buf_, kToolCalls) : 0;
            size_t emit_n = buf_.size() - hold;
            if (emit_n > 0) {
                utf8_c_.append(buf_, 0, emit_n);
                buf_.erase(0, emit_n);
                flush_utf8(utf8_c_, d.content, eof);
            }
            if (eof) flush_utf8(utf8_c_, d.content, true);
            break;
        }

        if (state_ == State::ToolCall) {
            tool_buf_ += buf_;
            buf_.clear();
            if (eof) {
                emit_tool_calls_from_buf(d);
                flush_utf8(utf8_c_, d.content, true);
            }
            break;
        }
    }
}

bool StreamParser::feed(std::string_view piece, Delta& d) {
    if (stopped_ || done_) return stopped_;
    if (stops_.empty()) {
        buf_.append(piece);
        process(false, d);
        return false;
    }

    stop_buf_.append(piece);
    size_t best_pos = std::string::npos;
    for (const auto& st : stops_) {
        size_t p = stop_buf_.find(st);
        if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
            best_pos = p;
        }
    }
    if (best_pos != std::string::npos) {
        buf_.append(stop_buf_, 0, best_pos);
        stop_buf_.clear();
        stopped_ = true;
        done_ = true;
        process(true, d);
        return true;
    }

    // Hold back the longest suffix that could be a prefix of any stop string
    size_t hold = 0;
    for (const auto& st : stops_) {
        size_t lim = std::min(stop_buf_.size(), st.size() - 1);
        for (size_t k = lim; k > hold; --k) {
            if (stop_buf_.compare(stop_buf_.size() - k, k, st, 0, k) == 0) {
                hold = k;
                break;
            }
        }
    }
    size_t safe = stop_buf_.size() - hold;
    if (safe > 0) {
        buf_.append(stop_buf_, 0, safe);
        stop_buf_.erase(0, safe);
        process(false, d);
    }
    return false;
}

void StreamParser::finish(Delta& d) {
    if (done_) return;
    done_ = true;
    if (!stop_buf_.empty()) {
        buf_.append(stop_buf_);
        stop_buf_.clear();
    }
    process(true, d);
}

ParsedOutput parse_output(std::string_view generated, bool has_tools) {
    StreamParser sp(has_tools, {});
    StreamParser::Delta d;
    sp.feed(generated, d);
    sp.finish(d);
    return {std::move(d.reasoning), std::move(d.content), std::move(d.tool_calls)};
}

} // namespace mistral5
