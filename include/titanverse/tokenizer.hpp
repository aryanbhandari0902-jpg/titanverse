#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace titanverse {

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments;  // JSON string
};

struct ChatMessage {
    std::string role;     // "system", "user", "assistant", "tool"
    std::string content;
    std::string reasoning;
    std::vector<ToolCallSpec> tool_calls;
    std::string tool_call_id;
    std::vector<int32_t> token_ids;  // Optional pre-tokenized multimodal sequence
};

// Native C++ Tekken v15 BPE Tokenizer for Mistral 5 Nano
class TekkenTokenizer {
public:
    TekkenTokenizer() = default;

    bool load(const std::string& tekken_json_path);

    // Encode plain text (without adding BOS/EOS)
    std::vector<int32_t> encode(const std::string& text, bool allow_special = false) const;

    // Decode token IDs back to UTF-8 string
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id, bool skip_special = false) const;

    // Format Mistral 5 Nano (Tekken v15) chat messages with optional tools JSON & reasoning_effort
    std::vector<int32_t> apply_chat_template(
        const std::vector<ChatMessage>& messages,
        const std::string& reasoning_effort = "low",
        const std::string& tools_json = "") const;

    int32_t bos_id() const { return 1; }         // <s>
    int32_t eos_id() const { return 2; }         // </s>
    int32_t inst_start_id() const { return 3; }  // [INST]
    int32_t inst_end_id() const { return 4; }    // [/INST]
    int32_t tools_start_id() const { return 5; } // [AVAILABLE_TOOLS]
    int32_t tools_end_id() const { return 6; }   // [/AVAILABLE_TOOLS]
    int32_t tool_res_start_id() const { return 7; } // [TOOL_RESULTS]
    int32_t tool_res_end_id() const { return 8; }   // [/TOOL_RESULTS]
    int32_t tool_calls_id() const { return 9; }  // [TOOL_CALLS]
    int32_t args_id() const { return 32; }       // [ARGS]
    int32_t call_id_tok() const { return 33; }   // [CALL_ID]
    int32_t sys_start_id() const { return 17; }  // [SYSTEM_PROMPT]
    int32_t sys_end_id() const { return 18; }    // [/SYSTEM_PROMPT]
    int32_t think_start_id() const { return 34; }// [THINK]
    int32_t think_end_id() const { return 35; }  // [/THINK]
    int32_t settings_start_id() const { return 36; } // [MODEL_SETTINGS]
    int32_t settings_end_id() const { return 37; }   // [/MODEL_SETTINGS]
    int vocab_size() const { return vocab_size_; }

private:
    void bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const;
    static std::vector<std::string> pretokenize(const std::string& text);

    int vocab_size_ = 262144;
    int num_special_ = 1000;
    std::vector<std::string> id_to_bytes_;  // size 262144
    std::vector<bool> is_control_;          // size 262144
    std::unordered_map<std::string, int32_t> bytes_to_rank_;
    std::unordered_map<std::string, int32_t> special_to_id_;
};

}  // namespace titanverse
