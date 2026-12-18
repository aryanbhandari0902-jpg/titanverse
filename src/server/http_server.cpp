#include "titanverse/server.hpp"
#include "httplib.h"
#include "nlohmann/json.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#include "stb_image.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace titanverse {

using json = nlohmann::json;

namespace {

std::string make_id() {
    auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    char buf[64];
    snprintf(buf, sizeof(buf), "chatcmpl-tv-%llx", (unsigned long long)now);
    return std::string(buf);
}

// Mistral-compatible 9-character alphanumeric tool call ID
std::string make_tool_call_id() {
    static const char kAlnum[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    static std::atomic<uint64_t> counter{0};
    uint64_t seed = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count()
                  ^ (counter.fetch_add(1, std::memory_order_relaxed) * 0x9E3779B97F4A7C15ULL);
    std::mt19937_64 rng(seed);
    std::string id(9, 'a');
    for (int i = 0; i < 9; ++i) id[i] = kAlnum[rng() % 62];
    return id;
}

int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// Serialize JSON with Python json.dumps(..., ensure_ascii=False) spacing (", " and ": ")
// so [AVAILABLE_TOOLS] and tool arguments match mistral_common InstructTokenizerV15 token-for-token!
void dump_python_json_impl(const json& j, std::string& out) {
    if (j.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += json(it.key()).dump(-1, ' ', false, json::error_handler_t::replace);
            out += ": ";
            dump_python_json_impl(it.value(), out);
        }
        out.push_back('}');
    } else if (j.is_array()) {
        out.push_back('[');
        for (size_t i = 0; i < j.size(); ++i) {
            if (i > 0) out += ", ";
            dump_python_json_impl(j[i], out);
        }
        out.push_back(']');
    } else {
        out += j.dump(-1, ' ', false, json::error_handler_t::replace);
    }
}

std::string dump_python_json(const json& j) {
    std::string out;
    dump_python_json_impl(j, out);
    return out;
}

std::string trim_ws(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char)s[b])) ++b;
    while (e > b && std::isspace((unsigned char)s[e - 1])) --e;
    return s.substr(b, e - b);
}

// Normalize OpenAI `tools` JSON array into exact Mistral [AVAILABLE_TOOLS] format
std::string build_mistral_tools_json(const json& body) {
    if (!body.contains("tools") || !body["tools"].is_array() || body["tools"].empty()) return "";

    std::string forced_name;
    if (body.contains("tool_choice")) {
        const auto& tc = body["tool_choice"];
        if (tc.is_string() && tc.get<std::string>() == "none") return "";
        if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
            forced_name = tc["function"].value("name", "");
        }
    }

    // Preserve exact key order matching mistral_common: {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
    std::string out = "[";
    bool first = true;
    for (const auto& t : body["tools"]) {
        if (!t.is_object()) continue;
        const json& fn = (t.contains("function") && t["function"].is_object()) ? t["function"] : t;
        std::string name = fn.value("name", "");
        if (name.empty()) continue;
        if (!forced_name.empty() && name != forced_name) continue;
        std::string desc = fn.value("description", "");
        json params = fn.contains("parameters") ? fn["parameters"] : json{{"type", "object"}, {"properties", json::object()}};

        if (!first) out += ", ";
        first = false;
        out += "{\"type\": \"function\", \"function\": {\"name\": ";
        out += json(name).dump(-1, ' ', false, json::error_handler_t::replace);
        out += ", \"description\": ";
        out += json(desc).dump(-1, ' ', false, json::error_handler_t::replace);
        out += ", \"parameters\": ";
        dump_python_json_impl(params, out);
        out += "}}";
    }
    out += "]";
    return first ? "" : out;
}

std::vector<uint8_t> base64_decode(const std::string& in) {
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
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (T[c] == -1) {
            if (c == '=') break;
            continue;
        }
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

bool fetch_url_bytes(const std::string& url, std::vector<uint8_t>& out) {
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) return false;
    int pipefd[2];
    if (pipe(pipefd) != 0) return false;
    pid_t pid = fork();
    if (pid < 0) { close(pipefd[0]); close(pipefd[1]); return false; }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        const char* argv[] = {"curl", "-fsSL", "--max-time", "15", "--max-filesize", "33554432", "--", url.c_str(), nullptr};
        execvp("curl", const_cast<char* const*>(argv));
        _exit(127);
    }
    close(pipefd[1]);
    uint8_t buf[16384];
    ssize_t n;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        out.insert(out.end(), buf, buf + n);
        if (out.size() > 33554432) break;
    }
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 && !out.empty();
}

bool load_image_from_url(const std::string& url, std::vector<uint8_t>& rgb_out, int& h_out, int& w_out) {
    std::vector<uint8_t> raw;
    if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) return false;
        raw = base64_decode(url.substr(comma + 1));
    } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
        if (!fetch_url_bytes(url, raw)) return false;
    } else {
        std::string path = (url.rfind("file://", 0) == 0) ? url.substr(7) : url;
        int w = 0, h = 0, c = 0;
        unsigned char* data = stbi_load(path.c_str(), &w, &h, &c, 3);
        if (!data || w <= 0 || h <= 0) return false;
        rgb_out.assign(data, data + (size_t)w * h * 3);
        stbi_image_free(data);
        h_out = h; w_out = w;
        return true;
    }
    if (raw.empty()) return false;
    int w = 0, h = 0, c = 0;
    unsigned char* data = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &c, 3);
    if (!data || w <= 0 || h <= 0) return false;
    rgb_out.assign(data, data + (size_t)w * h * 3);
    stbi_image_free(data);
    h_out = h; w_out = w;
    return true;
}

// ==================== Exact Mistral v15 Output Parser (Reasoning + Parallel Tool Calls) ====================

struct ParsedOutput {
    std::string reasoning;
    std::string content;
    std::vector<ToolCallSpec> tool_calls;
};

void finalize_tool_call(const std::string& raw_name, const std::string& raw_args, std::vector<ToolCallSpec>& out) {
    std::string name = trim_ws(raw_name);
    std::string args = trim_ws(raw_args);
    if (name.empty() && !args.empty() && args[0] == '[') {
        try {
            json arr = json::parse(args);
            if (arr.is_array()) {
                for (const auto& item : arr) {
                    if (!item.is_object()) continue;
                    ToolCallSpec tc;
                    tc.id = make_tool_call_id();
                    tc.name = item.value("name", "");
                    if (item.contains("arguments")) {
                        tc.arguments = item["arguments"].is_string()
                            ? item["arguments"].get<std::string>()
                            : item["arguments"].dump();
                    } else {
                        tc.arguments = "{}";
                    }
                    if (!tc.name.empty()) out.push_back(std::move(tc));
                }
                return;
            }
        } catch (...) {}
    }
    if (name.empty()) return;
    if (args.empty()) args = "{}";
    ToolCallSpec tc;
    tc.id = make_tool_call_id();
    tc.name = std::move(name);
    tc.arguments = std::move(args);
    out.push_back(std::move(tc));
}

ParsedOutput parse_mistral_output(const TekkenTokenizer& tok, const std::vector<int32_t>& ids) {
    enum State { ST_CONTENT, ST_REASONING, ST_TOOL_NAME, ST_TOOL_ARGS };
    State st = ST_CONTENT;
    ParsedOutput res;
    std::string cur_name, cur_args;

    for (int32_t id : ids) {
        if (id == tok.eos_id()) break;
        if (id == tok.think_start_id()) {
            st = ST_REASONING;
            continue;
        }
        if (id == tok.think_end_id()) {
            if (st == ST_REASONING) st = ST_CONTENT;
            continue;
        }
        if (id == tok.tool_calls_id()) {
            if (st == ST_TOOL_NAME || st == ST_TOOL_ARGS) {
                finalize_tool_call(cur_name, cur_args, res.tool_calls);
                cur_name.clear();
                cur_args.clear();
            }
            st = ST_TOOL_NAME;
            continue;
        }
        if (id == tok.args_id()) {
            if (st == ST_TOOL_NAME) st = ST_TOOL_ARGS;
            continue;
        }
        if (id == tok.call_id_tok()) {
            continue;
        }

        std::string piece = tok.decode_token(id, true);
        if (piece.empty()) continue;

        if (st == ST_REASONING) {
            res.reasoning += piece;
        } else if (st == ST_CONTENT) {
            res.content += piece;
        } else if (st == ST_TOOL_NAME) {
            size_t brace = piece.find('{');
            size_t brack = (cur_name.empty()) ? piece.find('[') : std::string::npos;
            size_t split = std::min(brace, brack);
            if (split != std::string::npos) {
                cur_name += piece.substr(0, split);
                cur_args += piece.substr(split);
                st = ST_TOOL_ARGS;
            } else {
                cur_name += piece;
            }
        } else if (st == ST_TOOL_ARGS) {
            cur_args += piece;
        }
    }

    if (st == ST_TOOL_NAME || st == ST_TOOL_ARGS) {
        finalize_tool_call(cur_name, cur_args, res.tool_calls);
    }
    res.reasoning = trim_ws(res.reasoning);
    if (!res.tool_calls.empty() && trim_ws(res.content).empty()) {
        res.content.clear();
    }
    return res;
}

}  // namespace

void run_http_server(
    TitanverseEngine& engine,
    const std::string& host,
    int port,
    const std::string& served_model_name)
{
    httplib::Server svr;
    svr.set_payload_max_length(64 * 1024 * 1024);
    std::mutex eng_mu;

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        json resp = {
            {"status", "ok"},
            {"model", served_model_name},
            {"max_context", engine.config().max_context},
            {"vision", engine.weights().vision.loaded},
            {"mtp_depth", engine.config().mtp_depth},
            {"prefix_caching", true},
            {"prefix_cache_tokens", engine.prefix_cache_tokens()},
            {"prefix_cache_checkpoints", engine.prefix_cache_checkpoints()},
            {"tool_calling", "mistral_v15"}
        };
        res.set_content(resp.dump(), "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json resp = {
            {"object", "list"},
            {"data", json::array({{
                {"id", served_model_name},
                {"object", "model"},
                {"created", unix_now()},
                {"owned_by", "titanverse"},
                {"max_model_len", engine.config().max_context},
                {"vision", engine.weights().vision.loaded}
            }})}
        };
        res.set_content(resp.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }

        const auto& cfg = engine.config();
        const auto& tok = engine.tokenizer();
        std::vector<ChatMessage> msgs;
        std::vector<uint16_t> mm_embeds_bf16;
        std::string tools_json = build_mistral_tools_json(body);

        if (body.contains("messages") && body["messages"].is_array()) {
            for (const auto& m : body["messages"]) {
                ChatMessage cm;
                cm.role = m.value("role", "user");
                if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                    cm.tool_call_id = m["tool_call_id"].get<std::string>();
                }
                if (m.contains("content") && !m["content"].is_null()) {
                    if (m["content"].is_string()) {
                        cm.content = m["content"].get<std::string>();
                    } else if (m["content"].is_array()) {
                        bool has_image = false;
                        for (const auto& part : m["content"]) {
                            std::string ptype = part.value("type", "");
                            if (ptype == "image_url" || ptype == "input_image") { has_image = true; break; }
                        }
                        if (!has_image) {
                            for (const auto& part : m["content"]) {
                                std::string ptype = part.value("type", "");
                                if (ptype == "text" || ptype == "input_text") {
                                    cm.content += part.value("text", "");
                                } else if (ptype == "thinking") {
                                    cm.reasoning += part.value("thinking", "");
                                }
                            }
                        } else {
                            if (!engine.weights().vision.loaded) {
                                res.status = 400;
                                res.set_content("{\"error\":\"Vision encoder is not enabled (start server with --vision)\"}", "application/json");
                                return;
                            }
                            for (const auto& part : m["content"]) {
                                std::string ptype = part.value("type", "");
                                if (ptype == "text" || ptype == "input_text") {
                                    auto t = tok.encode(part.value("text", ""), false);
                                    cm.token_ids.insert(cm.token_ids.end(), t.begin(), t.end());
                                } else if (ptype == "image_url" || ptype == "input_image") {
                                    std::string url;
                                    if (part.contains("image_url")) {
                                        if (part["image_url"].is_string()) url = part["image_url"].get<std::string>();
                                        else if (part["image_url"].is_object()) url = part["image_url"].value("url", "");
                                    } else if (part.contains("url")) {
                                        url = part.value("url", "");
                                    }
                                    std::vector<uint8_t> rgb;
                                    int ih = 0, iw = 0;
                                    if (!load_image_from_url(url, rgb, ih, iw)) {
                                        res.status = 400;
                                        res.set_content("{\"error\":\"Failed to decode image_url\"}", "application/json");
                                        return;
                                    }
                                    int hm = 0, wm = 0;
                                    bool ok = false;
                                    {
                                        std::lock_guard<std::mutex> lk(eng_mu);
                                        ok = engine.encode_image_rgb(rgb.data(), ih, iw, hm, wm, mm_embeds_bf16);
                                    }
                                    if (!ok) {
                                        res.status = 500;
                                        res.set_content("{\"error\":\"Vision encoder failed\"}", "application/json");
                                        return;
                                    }
                                    for (int r = 0; r < hm; ++r) {
                                        for (int c = 0; c < wm; ++c) cm.token_ids.push_back(cfg.vision_image_token_id);
                                        cm.token_ids.push_back((r == hm - 1) ? cfg.vision_image_end_id : cfg.vision_image_break_id);
                                    }
                                }
                            }
                        }
                    } else if (m["content"].is_object()) {
                        cm.content = dump_python_json(m["content"]);
                    }
                }
                if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    cm.reasoning = m["reasoning"].get<std::string>();
                } else if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    cm.reasoning = m["reasoning_content"].get<std::string>();
                }
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"]) {
                        if (!tc.is_object()) continue;
                        ToolCallSpec spec;
                        spec.id = tc.value("id", "");
                        const json& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                        spec.name = fn.value("name", "");
                        if (fn.contains("arguments")) {
                            if (fn["arguments"].is_string()) {
                                std::string raw_a = fn["arguments"].get<std::string>();
                                try {
                                    spec.arguments = dump_python_json(json::parse(raw_a));
                                } catch (...) {
                                    spec.arguments = raw_a;
                                }
                            } else {
                                spec.arguments = dump_python_json(fn["arguments"]);
                            }
                        } else {
                            spec.arguments = "{}";
                        }
                        if (!spec.name.empty()) cm.tool_calls.push_back(std::move(spec));
                    }
                }
                msgs.push_back(std::move(cm));
            }
        }

        std::string reasoning_effort = "high";
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            reasoning_effort = body["reasoning_effort"].get<std::string>();
        } else if (body.contains("reasoning") && body["reasoning"].is_object() &&
                   body["reasoning"].contains("effort") && body["reasoning"]["effort"].is_string()) {
            reasoning_effort = body["reasoning"]["effort"].get<std::string>();
        }
        // Map OpenAI / pi aliases to official Mistral v15 ModelSettings values (none, low, medium, high, max)
        if (reasoning_effort == "off" || reasoning_effort == "disabled") reasoning_effort = "none";
        else if (reasoning_effort == "minimal") reasoning_effort = "low";
        else if (reasoning_effort == "xhigh") reasoning_effort = "max";
        if (reasoning_effort != "none" && reasoning_effort != "low" &&
            reasoning_effort != "medium" && reasoning_effort != "high" && reasoning_effort != "max") {
            reasoning_effort = "high";
        }

        SamplingParams sp;
        sp.temperature = body.value("temperature", 1.0f);
        sp.top_p = body.value("top_p", 1.0f);
        sp.min_p = body.value("min_p", 0.005f);
        sp.max_tokens = body.value("max_tokens", body.value("max_completion_tokens", 512));
        sp.seed = body.value("seed", (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());

        bool stream_mode = body.value("stream", false);
        auto prompt_ids = tok.apply_chat_template(msgs, reasoning_effort, tools_json);
        std::string cid = make_id();
        int64_t created = unix_now();
        const std::vector<uint16_t>* mm_ptr = mm_embeds_bf16.empty() ? nullptr : &mm_embeds_bf16;

        if (!stream_mode) {
            GenerationStats stats;
            std::vector<int32_t> out_ids;
            auto t_enq = std::chrono::steady_clock::now();
            double wait_ms = 0.0;
            {
                std::lock_guard<std::mutex> lk(eng_mu);
                wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enq).count();
                out_ids = engine.generate(prompt_ids, sp, &stats, nullptr, mm_ptr);
            }
            ParsedOutput parsed = parse_mistral_output(tok, out_ids);
            bool hit_eos = (!out_ids.empty() && out_ids.back() == tok.eos_id());
            std::string finish = !parsed.tool_calls.empty() ? "tool_calls" : (hit_eos ? "stop" : "length");

            json msg_obj = {{"role", "assistant"}};
            if (!parsed.tool_calls.empty() && parsed.content.empty()) {
                msg_obj["content"] = nullptr;
            } else {
                msg_obj["content"] = parsed.content;
            }
            if (!parsed.reasoning.empty()) {
                msg_obj["reasoning"] = parsed.reasoning;
            }
            if (!parsed.tool_calls.empty()) {
                json tc_arr = json::array();
                for (const auto& tc : parsed.tool_calls) {
                    tc_arr.push_back({
                        {"id", tc.id},
                        {"type", "function"},
                        {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}
                    });
                }
                msg_obj["tool_calls"] = std::move(tc_arr);
            }

            const char* slot_s = (stats.cache_slot_hit == 1) ? "active" : (stats.cache_slot_hit == 2 ? "swap" : "cold");
            fprintf(stderr,
                    "[REQ] prompt=%d lcp=%d cached=%d (%.0f%% %s/%d) | wait=%.0fms TTFT=%.1fms | gen=%d (%.1f tok/s, mtp=%.0f%%) | effort=%s T=%.2f tools=%zu\n",
                    stats.prompt_tokens, stats.lcp_tokens, stats.cached_tokens,
                    stats.prompt_tokens > 0 ? (100.0 * stats.cached_tokens / stats.prompt_tokens) : 0.0,
                    slot_s, stats.saved_sessions,
                    wait_ms, stats.ttft_ms, stats.generated_tokens, stats.decode_tok_s(),
                    100.0 * stats.mtp_accept_rate(),
                    reasoning_effort.c_str(), sp.temperature, parsed.tool_calls.size());

            json resp = {
                {"id", cid},
                {"object", "chat.completion"},
                {"created", created},
                {"model", served_model_name},
                {"choices", json::array({{
                    {"index", 0},
                    {"message", msg_obj},
                    {"finish_reason", finish}
                }})},
                {"usage", {
                    {"prompt_tokens", stats.prompt_tokens},
                    {"completion_tokens", stats.generated_tokens},
                    {"total_tokens", stats.prompt_tokens + stats.generated_tokens},
                    {"prompt_tokens_details", {{"cached_tokens", stats.cached_tokens}}}
                }}
            };
            res.set_content(resp.dump(), "application/json");
        } else {
            auto mm_copy = std::move(mm_embeds_bf16);
            res.set_chunked_content_provider(
                "text/event-stream",
                [&, prompt_ids, sp, cid, created, served_model_name, reasoning_effort, t_enq = std::chrono::steady_clock::now(), mm_copy = std::move(mm_copy)](size_t, httplib::DataSink& sink) {
                    std::lock_guard<std::mutex> lk(eng_mu);
                    double wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enq).count();
                    const auto& tk = engine.tokenizer();
                    enum StreamState { SS_CONTENT, SS_REASONING, SS_TOOL_NAME, SS_TOOL_ARGS };
                    StreamState st = SS_CONTENT;
                    int tc_idx = -1;
                    std::string tc_id, tc_name;
                    bool tc_header_sent = false;
                    GenerationStats stats;
                    const std::vector<uint16_t>* mp = mm_copy.empty() ? nullptr : &mm_copy;

                    auto emit_delta = [&](const json& delta) -> bool {
                        json chunk = {
                            {"id", cid},
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", served_model_name},
                            {"choices", json::array({{
                                {"index", 0},
                                {"delta", delta},
                                {"finish_reason", nullptr}
                            }})}
                        };
                        std::string line = "data: " + chunk.dump() + "\n\n";
                        return sink.write(line.data(), line.size());
                    };

                    auto flush_tc_header = [&](const std::string& initial_args) -> bool {
                        if (tc_header_sent) return true;
                        tc_header_sent = true;
                        json delta = {
                            {"tool_calls", json::array({{
                                {"index", tc_idx},
                                {"id", tc_id},
                                {"type", "function"},
                                {"function", {{"name", trim_ws(tc_name)}, {"arguments", initial_args}}}
                            }})}
                        };
                        return emit_delta(delta);
                    };

                    auto out_ids = engine.generate(prompt_ids, sp, &stats, [&](int32_t id) -> bool {
                        if (id == tk.eos_id()) return false;
                        if (id == tk.think_start_id()) { st = SS_REASONING; return true; }
                        if (id == tk.think_end_id()) { if (st == SS_REASONING) st = SS_CONTENT; return true; }
                        if (id == tk.tool_calls_id()) {
                            if (st == SS_TOOL_NAME && !tc_header_sent && !trim_ws(tc_name).empty()) {
                                if (!flush_tc_header("{}")) return false;
                            }
                            tc_idx++;
                            tc_id = make_tool_call_id();
                            tc_name.clear();
                            tc_header_sent = false;
                            st = SS_TOOL_NAME;
                            return true;
                        }
                        if (id == tk.args_id()) {
                            if (st == SS_TOOL_NAME) {
                                st = SS_TOOL_ARGS;
                                return flush_tc_header("");
                            }
                            return true;
                        }
                        if (id == tk.call_id_tok()) return true;

                        std::string piece = tk.decode_token(id, true);
                        if (piece.empty()) return true;

                        if (st == SS_REASONING) {
                            return emit_delta(json{{"reasoning", piece}});
                        } else if (st == SS_CONTENT) {
                            return emit_delta(json{{"content", piece}});
                        } else if (st == SS_TOOL_NAME) {
                            size_t brace = piece.find('{');
                            if (brace != std::string::npos) {
                                tc_name += piece.substr(0, brace);
                                st = SS_TOOL_ARGS;
                                return flush_tc_header(piece.substr(brace));
                            }
                            tc_name += piece;
                            return true;
                        } else if (st == SS_TOOL_ARGS) {
                            json delta = {
                                {"tool_calls", json::array({{
                                    {"index", tc_idx},
                                    {"function", {{"arguments", piece}}}
                                }})}
                            };
                            return emit_delta(delta);
                        }
                        return true;
                    }, mp);

                    if (st == SS_TOOL_NAME && !tc_header_sent && !trim_ws(tc_name).empty()) {
                        flush_tc_header("{}");
                    }

                    bool hit_eos = (!out_ids.empty() && out_ids.back() == tk.eos_id());
                    std::string finish = (tc_idx >= 0) ? "tool_calls" : (hit_eos ? "stop" : "length");
                    const char* slot_s = (stats.cache_slot_hit == 1) ? "active" : (stats.cache_slot_hit == 2 ? "swap" : "cold");
                    fprintf(stderr,
                            "[REQ:SSE] prompt=%d lcp=%d cached=%d (%.0f%% %s/%d) | wait=%.0fms TTFT=%.1fms | gen=%d (%.1f tok/s, mtp=%.0f%%) | effort=%s T=%.2f tools=%d\n",
                            stats.prompt_tokens, stats.lcp_tokens, stats.cached_tokens,
                            stats.prompt_tokens > 0 ? (100.0 * stats.cached_tokens / stats.prompt_tokens) : 0.0,
                            slot_s, stats.saved_sessions,
                            wait_ms, stats.ttft_ms, stats.generated_tokens, stats.decode_tok_s(),
                            100.0 * stats.mtp_accept_rate(),
                            reasoning_effort.c_str(), sp.temperature, tc_idx + 1);

                    json done_chunk = {
                        {"id", cid},
                        {"object", "chat.completion.chunk"},
                        {"created", created},
                        {"model", served_model_name},
                        {"choices", json::array({{
                            {"index", 0},
                            {"delta", json::object()},
                            {"finish_reason", finish}
                        }})},
                        {"usage", {
                            {"prompt_tokens", stats.prompt_tokens},
                            {"completion_tokens", stats.generated_tokens},
                            {"total_tokens", stats.prompt_tokens + stats.generated_tokens},
                            {"prompt_tokens_details", {{"cached_tokens", stats.cached_tokens}}}
                        }}
                    };
                    std::string end_str = "data: " + done_chunk.dump() + "\n\ndata: [DONE]\n\n";
                    sink.write(end_str.data(), end_str.size());
                    sink.done();
                    return false;
                });
        }
    });

    fprintf(stderr, "[TITANVERSE] Serving %s on http://%s:%d (OpenAI API | max_ctx=%d | vision=%s | mtp=%d | prefix_cache=on | tools=v15)\n",
            served_model_name.c_str(), host.c_str(), port,
            engine.config().max_context,
            engine.weights().vision.loaded ? "enabled" : "off",
            engine.config().mtp_depth);
    svr.listen(host, port);
}

}  // namespace titanverse
