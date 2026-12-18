#include "titanverse/config.hpp"
#include "titanverse/engine.hpp"
#include "titanverse/server.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace titanverse;

static void print_usage() {
    fprintf(stderr,
        "Titanverse — Custom C++/CUDA SM121a Inference Engine for Mistral 5 Nano (NemoChonk 95B-A7B NVFP4)\n"
        "Usage:\n"
        "  titanverse run     [options] --prompt \"...\"\n"
        "  titanverse bench   [options]\n"
        "  titanverse profile [options]\n"
        "  titanverse serve   [options] --port 8000\n"
        "\nOptions:\n"
        "  --model-dir PATH       Default: /home/aryan/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4\n"
        "  --trunk MODE           nvfp4 (default) | fp8 | bf16\n"
        "  --head MODE            fp8 (default) | bf16\n"
        "  --mtp N                0 | 1 (default)\n"
        "  --max-context N        KV cache context length (default: 32768, max: 1048576)\n"
        "  --vision               Enable 30-layer Pixtral Vision encoder (multimodal image_url)\n"
        "  --no-graph             Disable CUDA Graph capture\n"
        "  --max-tokens N         Output tokens (default: 512)\n"
        "  --temp F               Temperature (default: 0.0 greedy)\n"
        "  --effort LEVEL         low | high (default) | max\n"
        "  --prompt TEXT          Prompt string\n"
        "  --host ADDR            Server bind host (default: 0.0.0.0)\n"
        "  --port N               Server port (default: 8000)\n"
        "  --model-name NAME      Served model name (default: nemochonk)\n");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    std::string model_dir = "/home/aryan/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4";
    std::string fp4_json = "/home/aryan/titanverse/config/fp4-modules.json";
    std::string trunk_str = "nvfp4";
    std::string head_str = "fp8";
    std::string mtp_head_str = "nvfp4";
    int mtp_depth = 1;
    int max_ctx = 32768;
    bool use_graph = true;
    bool enable_vision = false;
    int max_tokens = 512;
    float temp = 0.0f;
    std::string effort = "high";
    std::string prompt = "What is 17 times 19? Explain briefly.";
    std::string host = "0.0.0.0";
    int port = 8000;
    std::string model_name = "nemochonk";

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next_arg = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model-dir") model_dir = next_arg();
        else if (a == "--fp4-json") fp4_json = next_arg();
        else if (a == "--trunk") trunk_str = next_arg();
        else if (a == "--head") head_str = next_arg();
        else if (a == "--mtp-head") mtp_head_str = next_arg();
        else if (a == "--mtp") mtp_depth = std::stoi(next_arg());
        else if (a == "--max-context") max_ctx = std::stoi(next_arg());
        else if (a == "--no-graph") use_graph = false;
        else if (a == "--vision") enable_vision = true;
        else if (a == "--max-tokens") max_tokens = std::stoi(next_arg());
        else if (a == "--temp") temp = std::stof(next_arg());
        else if (a == "--effort") effort = next_arg();
        else if (a == "--prompt") prompt = next_arg();
        else if (a == "--host") host = next_arg();
        else if (a == "--port") port = std::stoi(next_arg());
        else if (a == "--model-name") model_name = next_arg();
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
    }

    ModelConfig cfg;
    if (trunk_str == "nvfp4") cfg.trunk_quant = TrunkQuantMode::NVFP4_MIXED;
    else if (trunk_str == "fp8") cfg.trunk_quant = TrunkQuantMode::FP8;
    else if (trunk_str == "bf16") cfg.trunk_quant = TrunkQuantMode::BF16;
    else { fprintf(stderr, "Unknown --trunk %s\n", trunk_str.c_str()); return 1; }

    if (head_str == "fp8") cfg.head_quant = HeadQuantMode::FP8;
    else if (head_str == "bf16") cfg.head_quant = HeadQuantMode::BF16;
    else { fprintf(stderr, "Unknown --head %s\n", head_str.c_str()); return 1; }

    cfg.mtp_depth = mtp_depth;
    cfg.mtp_nvfp4_head = (mtp_head_str == "nvfp4");
    cfg.max_context = max_ctx;
    cfg.use_cuda_graph = use_graph;
    cfg.enable_vision = enable_vision;

    if (!cfg.load_from_dir(model_dir, fp4_json)) return 1;

    TitanverseEngine engine;
    if (!engine.init(cfg)) return 1;

    if (cmd == "profile") {
        engine.profile_decode_step();
        return 0;
    }

    if (cmd == "run") {
        auto prompt_ids = engine.tokenizer().apply_chat_template({{"user", prompt, ""}}, effort);
        SamplingParams sp;
        sp.temperature = temp;
        sp.max_tokens = max_tokens;
        GenerationStats stats;
        engine.generate(prompt_ids, sp, &stats, [&](int32_t id) {
            std::string s = engine.tokenizer().decode_token(id, false);
            fwrite(s.data(), 1, s.size(), stdout);
            fflush(stdout);
            return true;
        });
        printf("\n\n");
        fprintf(stderr,
                "[STATS] prompt=%d gen=%d | prefill=%.1fms (%.1f tok/s) | decode=%.1fms (%.2f tok/s) | mtp_acc=%.1f%% (%d/%d)\n",
                stats.prompt_tokens, stats.generated_tokens,
                stats.prefill_ms, stats.prefill_tok_s(),
                stats.decode_ms, stats.decode_tok_s(),
                stats.mtp_accept_rate() * 100.0, stats.mtp_accepted, stats.mtp_drafted);
        return 0;
    }

    if (cmd == "bench") {
        // Exact prompts from Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark/README.md!
        struct Case { const char* name; const char* prompt; };
        Case cases[] = {
            {"code",  "write a CLI task manager with tests"},
            {"prose", "write a 900-word narrative"},
        };
        engine.profile_decode_step();
        for (const auto& c : cases) {
            auto prompt_ids = engine.tokenizer().apply_chat_template({{"user", c.prompt, ""}}, effort);
            SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens = max_tokens;
            GenerationStats stats;
            auto ids = engine.generate(prompt_ids, sp, &stats);
            std::string preview = engine.tokenizer().decode(
                std::vector<int32_t>(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), 40)), false);
            fprintf(stderr,
                    "[BENCH:%s] prompt=%d gen=%d | TTFT=%.1fms | decode=%.2f tok/s | mtp=%.1f%% (%d/%d)\n  preview: %s\n",
                    c.name, stats.prompt_tokens, stats.generated_tokens,
                    stats.ttft_ms, stats.decode_tok_s(),
                    stats.mtp_accept_rate() * 100.0, stats.mtp_accepted, stats.mtp_drafted,
                    preview.c_str());
        }
        return 0;
    }

    if (cmd == "serve") {
        run_http_server(engine, host, port, model_name);
        return 0;
    }

    print_usage();
    return 1;
}
