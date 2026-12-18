#include "titanverse/tokenizer.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <fstream>
#include <limits>

namespace titanverse {

using json = nlohmann::json;

namespace {

std::string base64_decode(const std::string& in) {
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
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (T[c] == -1) break;
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(char((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

inline bool is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
inline bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }
inline bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
inline bool is_non_ascii_lead(unsigned char c) { return c >= 0x80; }

// Decode one UTF-8 character byte length
inline size_t utf8_char_len(const std::string& s, size_t i) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return std::min<size_t>(2, s.size() - i);
    if ((c & 0xF0) == 0xE0) return std::min<size_t>(3, s.size() - i);
    if ((c & 0xF8) == 0xF0) return std::min<size_t>(4, s.size() - i);
    return 1;
}

inline bool is_letter_at(const std::string& s, size_t i) {
    unsigned char c = (unsigned char)s[i];
    return is_ascii_letter(c) || is_non_ascii_lead(c);
}

}  // namespace

bool TekkenTokenizer::load(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        fprintf(stderr, "[TITANVERSE] Failed to open tokenizer: %s\n", path.c_str());
        return false;
    }

    json j;
    ifs >> j;
    auto& cfg = j.at("config");
    vocab_size_ = cfg.value("default_vocab_size", 262144);
    num_special_ = cfg.value("default_num_special_tokens", 1000);

    id_to_bytes_.assign(vocab_size_, "");
    is_control_.assign(vocab_size_, false);
    bytes_to_rank_.clear();
    bytes_to_rank_.reserve(vocab_size_);
    special_to_id_.clear();

    for (const auto& sp : j.at("special_tokens")) {
        int32_t rk = sp.at("rank").get<int32_t>();
        std::string s = sp.at("token_str").get<std::string>();
        bool ctrl = sp.value("is_control", true);
        if (rk >= 0 && rk < num_special_) {
            id_to_bytes_[rk] = s;
            is_control_[rk] = ctrl;
            special_to_id_[s] = rk;
        }
    }

    const int max_bpe = vocab_size_ - num_special_;
    for (const auto& v : j.at("vocab")) {
        int32_t rk = v.at("rank").get<int32_t>();
        if (rk < 0 || rk >= max_bpe) continue;
        std::string raw = base64_decode(v.at("token_bytes").get<std::string>());
        int32_t id = num_special_ + rk;
        id_to_bytes_[id] = raw;
        bytes_to_rank_.emplace(std::move(raw), rk);
    }

    fprintf(stderr, "[TITANVERSE] Loaded Tekken v15 tokenizer (%d vocab, %d special)\n",
            vocab_size_, num_special_);
    return true;
}

// Fast Tekken-compatible pre-tokenizer (matches Tekken pattern: optional leading space/punct + letters,
// 1-3 digit runs, punctuation + newlines, whitespace runs)
std::vector<std::string> TekkenTokenizer::pretokenize(const std::string& s) {
    std::vector<std::string> pieces;
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        // Newlines with optional preceding spaces handled cleanly
        if (c == '\r' || c == '\n') {
            size_t st = i;
            while (i < n && (s[i] == '\r' || s[i] == '\n')) ++i;
            pieces.push_back(s.substr(st, i - st));
            continue;
        }
        // Optional non-letter non-digit non-newline prefix followed by letters
        if (c != '\r' && c != '\n' && !is_letter_at(s, i) && !is_ascii_digit(c)) {
            size_t clen = utf8_char_len(s, i);
            if (i + clen < n && is_letter_at(s, i + clen)) {
                size_t st = i;
                i += clen;
                while (i < n && is_letter_at(s, i)) i += utf8_char_len(s, i);
                pieces.push_back(s.substr(st, i - st));
                continue;
            }
        }
        // Letters
        if (is_letter_at(s, i)) {
            size_t st = i;
            while (i < n && is_letter_at(s, i)) i += utf8_char_len(s, i);
            pieces.push_back(s.substr(st, i - st));
            continue;
        }
        // Digits in chunks of up to 3 (matching \p{N}{1,3})
        if (is_ascii_digit(c)) {
            size_t st = i;
            size_t end_d = i;
            while (end_d < n && is_ascii_digit((unsigned char)s[end_d])) ++end_d;
            size_t total = end_d - st;
            size_t first = total % 3;
            if (first == 0) first = 3;
            pieces.push_back(s.substr(st, first));
            i = st + first;
            while (i < end_d) {
                pieces.push_back(s.substr(i, 3));
                i += 3;
            }
            continue;
        }
        // Whitespace
        if (is_ascii_space(c)) {
            size_t st = i;
            while (i < n && is_ascii_space((unsigned char)s[i]) && s[i] != '\r' && s[i] != '\n') ++i;
            if (i < n && (s[i] == '\r' || s[i] == '\n')) {
                while (i < n && (s[i] == '\r' || s[i] == '\n')) ++i;
                pieces.push_back(s.substr(st, i - st));
            } else if (i - st > 1 && i < n) {
                // \s+(?!\S) -> leave trailing single space to attach to next token!
                pieces.push_back(s.substr(st, i - st - 1));
                i -= 1;
            } else {
                pieces.push_back(s.substr(st, i - st));
            }
            continue;
        }
        // Punctuation / symbols (with optional trailing / or newline)
        {
            size_t st = i;
            while (i < n) {
                unsigned char ch = (unsigned char)s[i];
                if (is_ascii_space(ch) || is_letter_at(s, i) || is_ascii_digit(ch)) break;
                i += utf8_char_len(s, i);
            }
            while (i < n && (s[i] == '\r' || s[i] == '\n' || s[i] == '/')) ++i;
            pieces.push_back(s.substr(st, i - st));
        }
    }
    return pieces;
}

void TekkenTokenizer::bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    // Fast path: whole piece already in vocab
    auto whole = bytes_to_rank_.find(piece);
    if (whole != bytes_to_rank_.end()) {
        out.push_back(num_special_ + whole->second);
        return;
    }

    // Standard tiktoken BPE merge over byte spans: parts[k] = start offset in piece
    std::vector<size_t> parts;
    parts.reserve(piece.size() + 1);
    for (size_t i = 0; i <= piece.size(); ++i) parts.push_back(i);

    auto pair_rank = [&](size_t idx) -> int32_t {
        if (idx + 2 >= parts.size()) return INT32_MAX;
        std::string sub = piece.substr(parts[idx], parts[idx + 2] - parts[idx]);
        auto it = bytes_to_rank_.find(sub);
        return (it == bytes_to_rank_.end()) ? INT32_MAX : it->second;
    };

    std::vector<int32_t> ranks(piece.size(), INT32_MAX);
    for (size_t i = 0; i + 1 < piece.size(); ++i) {
        ranks[i] = pair_rank(i);
    }

    while (parts.size() > 2) {
        int32_t min_rank = INT32_MAX;
        size_t min_idx = 0;
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            if (ranks[i] < min_rank) {
                min_rank = ranks[i];
                min_idx = i;
            }
        }
        if (min_rank == INT32_MAX) break;
        // Merge parts[min_idx] and parts[min_idx + 1] by removing boundary parts[min_idx + 1]
        parts.erase(parts.begin() + (min_idx + 1));
        ranks.erase(ranks.begin() + (min_idx + 1));
        if (min_idx > 0) ranks[min_idx - 1] = pair_rank(min_idx - 1);
        ranks[min_idx] = pair_rank(min_idx);
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        std::string tok = piece.substr(parts[i], parts[i + 1] - parts[i]);
        auto it = bytes_to_rank_.find(tok);
        if (it != bytes_to_rank_.end()) {
            out.push_back(num_special_ + it->second);
        } else {
            // Fallback raw bytes
            for (unsigned char b : tok) out.push_back(num_special_ + (int32_t)b);
        }
    }
}

std::vector<int32_t> TekkenTokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    if (!allow_special) {
        for (const auto& p : pretokenize(text)) bpe_encode_piece(p, out);
        return out;
    }

    // Split on recognized control special tokens like [INST], [THINK], etc.
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        int32_t best_id = -1;
        size_t best_len = 0;
        for (const auto& kv : special_to_id_) {
            if (kv.first.empty() || kv.first.rfind("<SPECIAL_", 0) == 0) continue;
            size_t found = text.find(kv.first, pos);
            if (found != std::string::npos && (found < best_pos || (found == best_pos && kv.first.size() > best_len))) {
                best_pos = found;
                best_id = kv.second;
                best_len = kv.first.size();
            }
        }
        if (best_pos == std::string::npos) {
            for (const auto& p : pretokenize(text.substr(pos))) bpe_encode_piece(p, out);
            break;
        }
        if (best_pos > pos) {
            for (const auto& p : pretokenize(text.substr(pos, best_pos - pos))) bpe_encode_piece(p, out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string TekkenTokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || id >= vocab_size_) return "";
    if (skip_special && is_control_[id]) return "";
    return id_to_bytes_[id];
}

std::string TekkenTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string res;
    for (int32_t id : ids) res += decode_token(id, skip_special);
    return res;
}

std::vector<int32_t> TekkenTokenizer::apply_chat_template(
    const std::vector<ChatMessage>& messages,
    const std::string& reasoning_effort,
    const std::string& tools_json) const
{
    // Exact InstructTokenizerV15 token layout:
    // <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]...[/MODEL_SETTINGS][INST]...[/INST]...
    std::vector<int32_t> ids;
    ids.push_back(bos_id());  // <s>

    bool emitted_first_user_header = false;
    auto emit_tools_and_settings = [&]() {
        if (emitted_first_user_header) return;
        emitted_first_user_header = true;
        if (!tools_json.empty()) {
            ids.push_back(tools_start_id());  // [AVAILABLE_TOOLS]
            auto tt = encode(tools_json, false);
            ids.insert(ids.end(), tt.begin(), tt.end());
            ids.push_back(tools_end_id());    // [/AVAILABLE_TOOLS]
        }
        if (!reasoning_effort.empty()) {
            ids.push_back(settings_start_id());  // [MODEL_SETTINGS]
            std::string cfg_str = "{\"reasoning_effort\": \"" + reasoning_effort + "\"}";
            auto ctoks = encode(cfg_str, false);
            ids.insert(ids.end(), ctoks.begin(), ctoks.end());
            ids.push_back(settings_end_id());    // [/MODEL_SETTINGS]
        }
    };

    for (const auto& m : messages) {
        if (m.role == "system" || m.role == "developer") {
            ids.push_back(sys_start_id());
            auto t = encode(m.content, false);
            ids.insert(ids.end(), t.begin(), t.end());
            ids.push_back(sys_end_id());
        } else if (m.role == "user") {
            emit_tools_and_settings();
            ids.push_back(inst_start_id());
            if (!m.token_ids.empty()) {
                ids.insert(ids.end(), m.token_ids.begin(), m.token_ids.end());
            } else {
                auto t = encode(m.content, false);
                ids.insert(ids.end(), t.begin(), t.end());
            }
            ids.push_back(inst_end_id());
        } else if (m.role == "assistant") {
            emit_tools_and_settings();
            if (!m.reasoning.empty()) {
                ids.push_back(think_start_id());
                auto rt = encode(m.reasoning, false);
                ids.insert(ids.end(), rt.begin(), rt.end());
                ids.push_back(think_end_id());
            }
            if (!m.content.empty()) {
                auto t = encode(m.content, false);
                ids.insert(ids.end(), t.begin(), t.end());
            }
            for (const auto& tc : m.tool_calls) {
                ids.push_back(tool_calls_id());  // [TOOL_CALLS]
                auto nt = encode(tc.name, false);
                ids.insert(ids.end(), nt.begin(), nt.end());
                ids.push_back(args_id());        // [ARGS]
                std::string args = tc.arguments.empty() ? "{}" : tc.arguments;
                auto at = encode(args, false);
                ids.insert(ids.end(), at.begin(), at.end());
            }
            ids.push_back(eos_id());
        } else if (m.role == "tool") {
            emit_tools_and_settings();
            ids.push_back(tool_res_start_id());  // [TOOL_RESULTS]
            if (!m.token_ids.empty()) {
                ids.insert(ids.end(), m.token_ids.begin(), m.token_ids.end());
            } else {
                auto t = encode(m.content, false);
                ids.insert(ids.end(), t.begin(), t.end());
            }
            ids.push_back(tool_res_end_id());    // [/TOOL_RESULTS]
        }
    }
    emit_tools_and_settings();
    return ids;
}

}  // namespace titanverse
