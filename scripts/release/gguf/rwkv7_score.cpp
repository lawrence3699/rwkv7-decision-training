// Part of RWKV7-Decision-2.9B-GGUF (Apache-2.0).
// rwkv7-score-v1: next-token logits of chosen tokens at chosen positions of an RWKV-7 GGUF model, with STOCK libllama
// (no patches). It is the llama.cpp side of rwkv7_decision_gguf.py, which renders the text, picks the option-code
// tokens and turns the logits into calibrated probabilities exactly as the PyTorch runtime does.
// Build: sh build_rwkv7_score.sh /path/to/llama.cpp   (-> ./build/rwkv7-score)
//
// Protocol (must match the PyTorch scorer):
//   * a request is one state ("prefix": token ids, read once into sequence 0) and several answer parts
//     ("questions"); every answer part continues from the state after the prefix: seq_cp(0 -> 1), decode its ids
//     into sequence 1, read the logits at its "final" position, seq_rm(1). RWKV-7 is recurrent, so the state after
//     the prefix is a fixed-size vector per layer and the copy is exact;
//   * tokens are decoded in chunks of at most n_batch; for a recurrent model the chunking does not change a value;
//   * no token is added: the ids are used as given (no BOS);
//   * readout: the FP32 logits of the tokens in "rows" (the option codes), and the log-sum-exp over the whole
//     vocabulary at that position (for the share of probability that sits on the codes).
//   * exact-prefix reuse: with keep_prefix an identical prefix in the next request reuses sequence 0.
//
// Persistent JSON-lines server. Start:
//   rwkv7-score --model model.gguf [--n-ctx 131072] [--n-batch 2048] [--ngl 999] [--threads 8]
// It prints {"ready":true,"protocol":"rwkv7-score-v1",...}. Each stdin line is one request:
//   {"prefix":[ids], "questions":[{"ids":[ids of the answer part], "final": index into ids (default: last),
//                                  "rows":[token ids]}], "keep_prefix":true}
// Response:
//   {"results":[{"logits":[one per row, null if non-finite], "lse": log-sum-exp over the vocabulary, "finite":bool}],
//    "prefix_reused":bool, "n_prefix":N, "timing":{"prefix_ms":..,"question_ms":[..],"total_ms":..}}
// {"cmd":"reset"} clears the memory; {"cmd":"info"} reports the context; {"cmd":"vocab","ids":[..]} returns the GGUF
// vocabulary text of those token ids (tokenizer check); {"cmd":"quit"} exits.

#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using clk = std::chrono::steady_clock;

static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

struct Scorer {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    int n_ctx = 0, n_batch = 0, n_vocab = 0;
    std::vector<llama_token> cached_prefix;   // content of sequence 0
    bool cached_valid = false;
    long n_decodes = 0;

    void clear() {
        llama_memory_clear(llama_get_memory(ctx), true);
        cached_prefix.clear();
        cached_valid = false;
    }

    // Decode ids[0 .. n) at positions pos0.. into seq, in chunks of n_batch. Logits are requested at index `want`
    // (-1: nowhere); returns the batch index of that position inside the LAST decode that held it, or -1.
    // The caller reads the logits right after this returns, so `want` must lie in the last chunk or be read here.
    bool decode(const std::vector<llama_token> & ids, int pos0, llama_seq_id seq, int want, std::vector<float> & out_logits) {
        const int n = (int) ids.size();
        bool got = false;
        for (int off = 0; off < n; off += n_batch) {
            const int len = std::min(n_batch, n - off);
            llama_batch batch = llama_batch_init(len, 0, 1);
            batch.n_tokens = len;
            int at = -1;
            for (int j = 0; j < len; ++j) {
                batch.token[j] = ids[off + j];
                batch.pos[j] = pos0 + off + j;
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = seq;
                batch.logits[j] = 0;
            }
            if (want >= off && want < off + len) {
                at = want - off;
                batch.logits[at] = 1;
            }
            const int rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            ++n_decodes;
            if (rc != 0) throw std::runtime_error("llama_decode failed with code " + std::to_string(rc));
            if (at >= 0) {
                const float * lg = llama_get_logits_ith(ctx, at);
                if (!lg) throw std::runtime_error("no logits at the requested position");
                out_logits.assign(lg, lg + n_vocab);       // copied now: the next decode overwrites them
                got = true;
            }
        }
        return got;
    }

    json handle(const json & req) {
        const auto t_total = clk::now();
        const std::vector<llama_token> prefix = req.value("prefix", std::vector<llama_token>{});
        const int n_prefix = (int) prefix.size();
        const bool keep = req.value("keep_prefix", true);
        const json & qs = req.at("questions");
        llama_memory_t mem = llama_get_memory(ctx);

        struct Q { std::vector<llama_token> ids; int final_at; std::vector<llama_token> rows; };
        std::vector<Q> Qs;
        for (const auto & q : qs) {
            Q x;
            x.ids = q.at("ids").get<std::vector<llama_token>>();
            if (x.ids.empty()) throw std::runtime_error("empty answer part");
            x.final_at = q.value("final", (int) x.ids.size() - 1);
            x.rows = q.at("rows").get<std::vector<llama_token>>();
            if (x.final_at < 0 || x.final_at >= (int) x.ids.size()) throw std::runtime_error("final position outside the answer part");
            if (n_prefix + (int) x.ids.size() > n_ctx)
                throw std::runtime_error("input of " + std::to_string(n_prefix + (int) x.ids.size()) + " tokens exceeds n_ctx=" +
                                         std::to_string(n_ctx) + "; nothing truncated (restart with a larger --n-ctx)");
            for (llama_token t : x.ids)
                if (t < 0 || t >= n_vocab) throw std::runtime_error("token id out of range");
            for (llama_token t : x.rows)
                if (t < 0 || t >= n_vocab) throw std::runtime_error("row token id out of range");
            Qs.push_back(std::move(x));
        }
        for (llama_token t : prefix)
            if (t < 0 || t >= n_vocab) throw std::runtime_error("token id out of range");

        const bool reused = keep && cached_valid && n_prefix > 0 && cached_prefix == prefix;
        double prefix_ms = 0.0;
        std::vector<float> lg;
        if (!reused) {
            const auto t0 = clk::now();
            clear();
            if (n_prefix > 0) decode(prefix, 0, 0, -1, lg);
            llama_synchronize(ctx);
            prefix_ms = ms_since(t0);
            if (n_prefix > 0) { cached_prefix = prefix; cached_valid = true; }
        }

        json results = json::array();
        json q_ms = json::array();
        for (const auto & x : Qs) {
            const auto t0 = clk::now();
            llama_memory_seq_rm(mem, 1, -1, -1);
            if (n_prefix > 0) llama_memory_seq_cp(mem, 0, 1, -1, -1);
            if (!decode(x.ids, n_prefix, 1, x.final_at, lg)) throw std::runtime_error("internal: final position not decoded");
            llama_memory_seq_rm(mem, 1, -1, -1);
            // log-sum-exp over the vocabulary in double precision
            double mx = -INFINITY;
            for (int v = 0; v < n_vocab; ++v) if (lg[v] > mx) mx = lg[v];
            double acc = 0.0;
            for (int v = 0; v < n_vocab; ++v) acc += std::exp((double) lg[v] - mx);
            const double lse = mx + std::log(acc);
            bool finite = std::isfinite(lse);
            json lj = json::array();
            for (llama_token t : x.rows) {
                const float v = lg[t];
                if (!std::isfinite(v)) finite = false;
                lj.push_back(std::isfinite(v) ? json(v) : json(nullptr));
            }
            results.push_back({{"logits", lj}, {"lse", std::isfinite(lse) ? json(lse) : json(nullptr)}, {"finite", finite}});
            q_ms.push_back(ms_since(t0));
        }
        if (!keep) clear();
        json out;
        out["results"] = results;
        out["prefix_reused"] = reused;
        out["n_prefix"] = n_prefix;
        out["timing"] = {{"prefix_ms", prefix_ms}, {"question_ms", q_ms}, {"total_ms", ms_since(t_total)}};
        return out;
    }
};

static void usage() {
    fprintf(stderr, "usage: rwkv7-score --model PATH [--n-ctx N] [--n-batch N] [--ngl N] [--threads N]\n");
}

int main(int argc, char ** argv) {
    std::string model_path;
    int n_ctx = 131072, n_batch = 2048, ngl = 999, threads = 8;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); exit(2); }
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--n-ctx") n_ctx = std::stoi(next());
        else if (a == "--n-batch") n_batch = std::stoi(next());
        else if (a == "--ngl") ngl = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else { usage(); return 2; }
    }
    if (model_path.empty() || n_batch < 1) { usage(); return 2; }

    const auto t0 = clk::now();
    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    Scorer S;
    S.model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!S.model) { std::cout << json{{"ready", false}, {"error", "model load failed"}}.dump() << std::endl; return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_batch;
    cp.n_seq_max = 2;                // seq 0 = state, seq 1 = current answer part
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.no_perf = true;
    cp.embeddings = false;
    S.ctx = llama_init_from_model(S.model, cp);
    if (!S.ctx) { std::cout << json{{"ready", false}, {"error", "context init failed"}}.dump() << std::endl; return 1; }
    S.n_ctx = (int) llama_n_ctx(S.ctx);
    S.n_batch = (int) llama_n_batch(S.ctx);
    S.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(S.model));
    char desc[256];
    llama_model_desc(S.model, desc, sizeof(desc));
    const bool gpu_offload = llama_supports_gpu_offload() && ngl > 0;
    const json info = {{"ready", true}, {"protocol", "rwkv7-score-v1"}, {"gpu_offload", gpu_offload}, {"ngl", ngl},
                       {"n_threads", threads}, {"n_ctx", S.n_ctx}, {"n_batch", S.n_batch},
                       {"n_seq_max", (int) llama_n_seq_max(S.ctx)}, {"n_vocab", S.n_vocab}, {"desc", desc},
                       {"load_ms", ms_since(t0)}, {"system_info", llama_print_system_info()}};
    std::cout << info.dump() << std::endl;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json resp;
        try {
            json req = json::parse(line);
            const std::string cmd = req.value("cmd", "");
            if (cmd == "quit") break;
            if (cmd == "reset") { S.clear(); resp = {{"ok", true}}; }
            else if (cmd == "info") { resp = info; resp["n_decodes"] = S.n_decodes; resp["cached_prefix"] = S.cached_prefix.size(); }
            else if (cmd == "vocab") {
                const llama_vocab * vocab = llama_model_get_vocab(S.model);
                json toks = json::array();
                for (const auto & t : req.at("ids")) {
                    const int id = t.get<int>();
                    if (id < 0 || id >= S.n_vocab) throw std::runtime_error("token id out of range");
                    toks.push_back(std::string(llama_vocab_get_text(vocab, id)));
                }
                resp = {{"tokens", toks}, {"n_vocab", S.n_vocab}};
            }
            else resp = S.handle(req);
        } catch (const std::exception & e) {
            try { S.clear(); } catch (...) {}
            resp = {{"error", e.what()}};
        }
        std::cout << resp.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
    }
    llama_free(S.ctx);
    llama_model_free(S.model);
    llama_backend_free();
    return 0;
}
