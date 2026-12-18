#pragma once

#include "json.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mistral5 {

// Prompt rendering and incremental output parsing for Mistral 5 ("NemoChonk"),
// matching official mistralai-NemoChonk.jinja:
//   <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
//   [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
//   [MODEL_SETTINGS]{"reasoning_effort":"low"|"high"|"max"}[/MODEL_SETTINGS]
//   [INST]...[/INST]
//   [THINK]...[/THINK]...([TOOL_CALLS]<name>[ARGS]<json>)*</s>
//   [TOOL_RESULTS]...[/TOOL_RESULTS]

struct PromptPiece {
    std::string text;
    bool        special = false; // true = control tokens allowed; false = raw user/assistant text
    int         image_idx = -1;  // >= 0: placeholder for encoded image #image_idx
};

struct ChatOptions {
    std::string  reasoning_effort = "high"; // "low", "high", or "max"
    const Json*  json_schema      = nullptr;
    bool         continue_final   = false;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ParsedOutput {
    std::string           reasoning;
    std::string           content;
    std::vector<ToolCall> tool_calls;
};

// Extract ChatOptions from an OpenAI /v1/chat/completions JSON body.
ChatOptions chat_options_from_request(const Json& body, const std::string& default_effort = "high");

// Render OpenAI messages + tools into PromptPieces, collecting image_url strings into out_image_urls.
std::vector<PromptPiece> render_chat(const Json& messages, const Json* tools, const ChatOptions& opts,
                                     std::vector<std::string>& out_image_urls);

std::string flatten_prompt(const std::vector<PromptPiece>& pieces);

// Parse complete generated text into reasoning, content, and tool_calls.
ParsedOutput parse_output(std::string_view generated, bool has_tools);

// Incremental streaming parser for Mistral 5 outputs:
// Splits [THINK]...[/THINK] into reasoning_content, [TOOL_CALLS]<name>[ARGS]<json> into tool_calls,
// respects stop sequences, and never splits multi-byte UTF-8 characters mid-codepoint.
class StreamParser {
public:
    StreamParser(bool has_tools, std::vector<std::string> stops);

    struct Delta {
        std::string           reasoning;
        std::string           content;
        std::vector<ToolCall> tool_calls;
    };

    // Feed next decoded piece; returns true if a stop sequence matched.
    bool feed(std::string_view piece, Delta& d);
    // Flush any buffered bytes/tool calls at end of generation.
    void finish(Delta& d);
    bool stopped() const { return stopped_; }

private:
    enum class State { Init, Reasoning, Content, ToolCall };

    void process(bool eof, Delta& d);
    void flush_utf8(std::string& pending, std::string& dst, bool eof);
    void emit_tool_calls_from_buf(Delta& d);

    bool                     has_tools_ = false;
    std::vector<std::string> stops_;
    std::string              stop_buf_;
    std::string              buf_;
    std::string              utf8_r_;
    std::string              utf8_c_;
    std::string              tool_buf_;
    State                    state_ = State::Init;
    bool                     stopped_ = false;
    bool                     done_ = false;
    int                      tool_counter_ = 0;
};

} // namespace mistral5
