#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mistral5 {

// Tekken v15 byte-level BPE tokenizer (262,144 vocab, 1,000 special tokens).
class Tokenizer {
public:
    void load_tekken_json(const std::string& path);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id) const;

    int32_t special_id(const std::string& name, int32_t fallback = -1) const;
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t vocab_size() const { return vocab_size_; }
    int32_t num_special() const { return num_special_; }

    // Format a simple single-turn chat prompt using Mistral 5's exact template
    std::string format_chat(const std::string& system_prompt,
                            const std::string& user_prompt,
                            const std::string& reasoning_effort = "high") const;

private:
    void bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const;

    int32_t vocab_size_ = 262144;
    int32_t num_special_ = 1000;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;

    std::vector<std::string> id_to_bytes_;
    std::vector<bool>        is_special_;
    std::unordered_map<std::string, int32_t> bytes_to_rank_;  // raw bytes -> BPE rank (0..vocab-num_special-1)
    std::unordered_map<std::string, int32_t> special_to_id_;  // "[INST]" -> 3, etc.
    std::vector<std::pair<std::string, int32_t>> specials_sorted_; // longest-first for greedy special matching
};

} // namespace mistral5
