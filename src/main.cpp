#include "chat.h"
#include "common.h"
#include "config.h"
#include "engine.h"
#include "json.h"
#include "safetensors.h"
#include "server.h"
#include "tokenizer.h"
#include "vision.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace mistral5;

static std::vector<float> read_f32_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::streampos pos = f.tellg();
    if (pos < 0 || ((size_t)pos % sizeof(float)) != 0) {
        throw std::runtime_error("invalid f32 binary file size: " + path);
    }
    size_t sz = (size_t)pos;
    f.seekg(0);
    std::vector<float> v(sz / sizeof(float));
    if (sz > 0 && !f.read((char*)v.data(), (std::streamsize)sz)) {
        throw std::runtime_error("short read on " + path);
    }
    return v;
}

static double cosine_sim(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

static bool test_chat_and_parser() {
    // Verify Mistral 5 chat template & incremental StreamParser across 1-byte splits!
    std::string raw = "[THINK]Let me check weather.[/THINK]Calling tool.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}";
    auto full = parse_output(raw, true);
    if (full.reasoning != "Let me check weather." || full.content != "Calling tool." ||
        full.tool_calls.size() != 1 || full.tool_calls[0].name != "get_weather") {
        std::fprintf(stderr, "parse_output mismatch!\n");
        return false;
    }
    StreamParser sp(true, {});
    std::string sr, sc;
    std::vector<ToolCall> stc;
    for (size_t i = 0; i < raw.size(); ++i) {
        StreamParser::Delta d;
        sp.feed(std::string_view(raw.data() + i, 1), d);
        sr += d.reasoning; sc += d.content;
        for (auto& tc : d.tool_calls) stc.push_back(tc);
    }
    {
        StreamParser::Delta d;
        sp.finish(d);
        sr += d.reasoning; sc += d.content;
        for (auto& tc : d.tool_calls) stc.push_back(tc);
    }
    if (sr != full.reasoning || sc != full.content || stc.size() != 1 || stc[0].name != "get_weather") {
        std::fprintf(stderr, "StreamParser 1-byte split mismatch!\n");
        return false;
    }
    // Truncated tool call JSON must NOT emit a broken ToolCall
    auto trunc = parse_output("[TOOL_CALLS]example[ARGS]{\"value\":", true);
    if (!trunc.tool_calls.empty()) {
        std::fprintf(stderr, "Truncated tool call erroneously emitted!\n");
        return false;
    }
    // Marker inside JSON string literal must not split tool call
    auto nested = parse_output("[TOOL_CALLS]echo[ARGS]{\"txt\":\"[TOOL_CALLS]fake\"}", true);
    if (nested.tool_calls.size() != 1 || nested.tool_calls[0].name != "echo") {
        std::fprintf(stderr, "Quoted [TOOL_CALLS] marker split tool call!\n");
        return false;
    }
    // Truncated UTF-8 at EOF must be replaced with U+FFFD (valid UTF-8)
    auto badu = parse_output(std::string("hi\xF0\x9F", 4), false);
    if (badu.content != "hi\xEF\xBF\xBD") {
        std::fprintf(stderr, "Truncated UTF-8 EOF handling mismatch!\n");
        return false;
    }
    return true;
}

static int run_parity(const std::string& model_dir, EngineOptions eopts) {
    if (!test_chat_and_parser()) return 1;

    const std::filesystem::path mdir(model_dir);
    auto c = Mistral5Config::load_params_json((mdir / "params.json").string());
    SafetensorsSet st;
    st.open_dir(model_dir);

    std::ifstream mf(mdir / "ref_meta.json");
    std::string mtxt((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    Json meta;
    std::string err;
    if (!Json::parse(mtxt, meta, &err)) throw std::runtime_error("parse ref_meta.json: " + err);

    std::vector<int32_t> tokens;
    for (const auto& t : meta.find("tokens")->arr) tokens.push_back((int32_t)t.as_int());
    auto ref_logits = read_f32_bin((mdir / "ref_logits.bin").string());
    auto ref_mtp    = read_f32_bin((mdir / "ref_mtp_logits.bin").string());

    const int V = c.vocab_size;
    const int T = (int)tokens.size();
    if (ref_logits.size() != (size_t)T * V) {
        throw std::runtime_error(strfmt("ref_logits size mismatch: got %zu, expected %zu", ref_logits.size(), (size_t)T * V));
    }
    if (ref_mtp.size() != (size_t)T * V) {
        throw std::runtime_error(strfmt("ref_mtp_logits size mismatch: got %zu, expected %zu", ref_mtp.size(), (size_t)T * V));
    }

    double worst_mad = 0.0, worst_cos = 1.0, worst_blk_cos = 1.0;
    double mtp_worst_mad = 0.0, mtp_worst_cos = 1.0;
    bool all_finite = true;
    int matches = 0, mtp_matches = 0;
    bool spec_ok = true, pf_ok = true;
    {
    Engine eng(st, c, eopts);
    std::vector<float> got;
    std::vector<int32_t> trunk_picks;

    for (int pos = 0; pos < T; ++pos) {
        if (pos == T - 1) {
            eng.set_block_hook([&](int blk, int lid, const std::vector<float>& R) {
                std::string dp = (mdir / strfmt("ref_blk%d_lid%d.bin", blk, lid)).string();
                auto ref_r = read_f32_bin(dp);
                if (ref_r.size() != R.size()) {
                    throw std::runtime_error(strfmt("block ref size mismatch (%zu vs %zu) in %s", ref_r.size(), R.size(), dp.c_str()));
                }
                double mad = 0.0;
                for (size_t i = 0; i < R.size(); ++i) {
                    if (!std::isfinite(R[i])) all_finite = false;
                    mad = std::max(mad, (double)std::fabs(R[i] - ref_r[i]));
                }
                double cos = cosine_sim(R.data(), ref_r.data(), (int)R.size());
                worst_blk_cos = std::min(worst_blk_cos, cos);
                std::printf("  [block %d lid=%d] mad=%.3e cos=%.7f\n", blk, lid, mad, cos);
            });
        }
        int32_t pick = eng.step(tokens[pos], true);
        trunk_picks.push_back(pick);
        eng.copy_logits(got);
        const float* ref = ref_logits.data() + (size_t)pos * V;
        double mad = 0.0;
        int ref_arg = 0;
        for (int i = 0; i < V; ++i) {
            if (!std::isfinite(got[i])) all_finite = false;
            mad = std::max(mad, (double)std::fabs(got[i] - ref[i]));
            if (ref[i] > ref[ref_arg]) ref_arg = i;
        }
        double cos = cosine_sim(got.data(), ref, V);
        worst_mad = std::max(worst_mad, mad);
        worst_cos = std::min(worst_cos, cos);
        if (pick == ref_arg) ++matches;
        std::printf("  [trunk pos=%d tok=%3d] pick=%3d ref=%3d mad=%.3e cos=%.7f\n",
                    pos, tokens[pos], pick, ref_arg, mad, cos);
        if (pos == 3) {
            int sw = eng.rebalance_expert_cache(4, 0.5f);
            if (sw > 0) std::printf("  [cache] live-promoted %d hot experts into VRAM\n", sw);
        }
    }
    eng.set_block_hook(nullptr);

    eng.reset();
    for (int pos = 0; pos < T; ++pos) {
        int32_t tp = eng.step(tokens[pos], pos == T - 1);
        int32_t next_tok = (pos + 1 < T) ? tokens[pos + 1] : tp;
        int32_t mpick = eng.mtp_step(next_tok);
        eng.copy_logits(got);
        const float* ref = ref_mtp.data() + (size_t)pos * V;
        double mad = 0.0;
        int ref_arg = 0;
        for (int i = 0; i < V; ++i) {
            if (!std::isfinite(got[i])) all_finite = false;
            mad = std::max(mad, (double)std::fabs(got[i] - ref[i]));
            if (ref[i] > ref[ref_arg]) ref_arg = i;
        }
        double cos = cosine_sim(got.data(), ref, V);
        mtp_worst_mad = std::max(mtp_worst_mad, mad);
        mtp_worst_cos = std::min(mtp_worst_cos, cos);
        if (mpick == ref_arg) ++mtp_matches;
        std::printf("  [mtp   pos=%d nxt=%3d] pick=%3d ref=%3d mad=%.3e cos=%.7f\n",
                    pos, next_tok, mpick, ref_arg, mad, cos);
    }

    const int kGenLen = 16;
    for (int mode = 0; mode < 2; ++mode) {
        SampleParams sp;
        if (mode == 0) {
            sp.temperature = 0.0f;
        } else {
            sp.temperature = 1.0f;
            sp.top_p = 1.0f;
            sp.min_p = 0.005f;
            sp.seed = 42ULL;
        }
        eng.set_sample_params(sp);

        eng.reset();
        int32_t nxt = 0;
        for (int i = 0; i < T; ++i) nxt = eng.step(tokens[i], i + 1 == T);
        std::vector<int32_t> base_gen;
        base_gen.push_back(nxt);
        for (int i = 1; i < kGenLen; ++i) {
            nxt = eng.step(nxt, true);
            base_gen.push_back(nxt);
        }

        for (int K = 1; K <= 3; ++K) {
            eng.reset();
            int32_t last = 0;
            for (int i = 0; i < T; ++i) {
                if (i > 0) eng.mtp_kv_catchup_one(tokens[i]);
                last = eng.step(tokens[i], i + 1 == T);
            }
            std::vector<int32_t> spec_gen;
            spec_gen.push_back(last);
            int total_acc = 0, rounds = 0;
            while ((int)spec_gen.size() < kGenLen) {
                std::vector<int32_t> emitted;
                int acc = 0;
                eng.spec_round(spec_gen.back(), K, emitted, acc);
                total_acc += acc;
                ++rounds;
                for (int32_t tk : emitted) {
                    if ((int)spec_gen.size() < kGenLen) spec_gen.push_back(tk);
                }
            }
            int eq = 0;
            for (int i = 0; i < kGenLen; ++i) if (spec_gen[i] == base_gen[i]) ++eq;
            if (eq != kGenLen) spec_ok = false;
            std::printf("  [spec %s K=%d] exact_match=%d/%d rounds=%d total_acc=%d\n",
                        mode == 0 ? "greedy" : "stoch ", K, eq, kGenLen, rounds, total_acc);
        }
    }

    {
        eng.reset();
        SampleParams gsp; gsp.temperature = 0.0f;
        eng.set_sample_params(gsp);
        int32_t pf_pick = eng.prefill(tokens.data(), T, true, true);
        eng.copy_logits(got);
        const float* ref_last = ref_logits.data() + (size_t)(T - 1) * V;
        double mad = 0.0;
        int ref_arg = 0;
        for (int i = 0; i < V; ++i) {
            mad = std::max(mad, (double)std::fabs(got[i] - ref_last[i]));
            if (ref_last[i] > ref_last[ref_arg]) ref_arg = i;
        }
        double cos = cosine_sim(got.data(), ref_last, V);
        int32_t pf_mpick = eng.mtp_step(pf_pick);
        std::vector<float> got_mtp;
        eng.copy_logits(got_mtp);
        const float* ref_mtp_last = ref_mtp.data() + (size_t)(T - 1) * V;
        double mtp_cos = cosine_sim(got_mtp.data(), ref_mtp_last, V);
        int mtp_ref_arg = 0;
        for (int i = 0; i < V; ++i) if (ref_mtp_last[i] > ref_mtp_last[mtp_ref_arg]) mtp_ref_arg = i;
        std::printf("  [prefill T=%d] pick=%3d ref=%3d mad=%.3e cos=%.7f | mtp_after_pf=%3d ref=%3d cos=%.7f\n",
                    T, pf_pick, ref_arg, mad, cos, pf_mpick, mtp_ref_arg, mtp_cos);
        if (pf_pick != ref_arg || pf_mpick != mtp_ref_arg) pf_ok = false;

        eng.reset();
        int half = T / 2;
        std::vector<int32_t> pfx(tokens.begin(), tokens.begin() + half);
        eng.prefill(pfx.data(), half, true, false);
        eng.save_prefix(pfx);
        eng.reset();
        int matched = eng.restore_longest_prefix(tokens);
        int32_t rc_pick = eng.prefill(tokens.data() + matched, T - matched, true, true);
        eng.copy_logits(got);
        double rc_cos = cosine_sim(got.data(), ref_last, V);
        std::printf("  [prefix cache] matched=%d/%d pick=%3d ref=%3d cos=%.7f\n",
                    matched, half, rc_pick, ref_arg, rc_cos);
        if (matched != half || rc_pick != ref_arg) pf_ok = false;
    }
    } // destroy single-slot Engine (frees GPU1 persistent cooperative kernel before B=4 Engine!)

    // Multi-slot continuous-batching parity test (B=4 independent slots: mixed lengths spanning <dsa_topk and >dsa_topk + mixed sampling!)
    bool batch_ok = true;
    {
        EngineOptions bopts = eopts;
        bopts.n_slots = 4;
        Engine beng(st, c, bopts);

        const int B = 4;
        const int n_steps = 12;
        std::vector<std::vector<int32_t>> prompts(B);
        // Slot 0: short (3 toks, dense SDSA); Slot 1: crosses dsa_topk (dsa_topk + 6 toks, sparse SDSA);
        // Slot 2: medium (dsa_topk - 2 toks, transitions dense->sparse mid-batch!); Slot 3: sparse (dsa_topk + 15 toks)
        const int lens[B] = {3, c.dsa_topk + 6, std::max(2, c.dsa_topk - 2), c.dsa_topk + 15};
        for (int b = 0; b < B; ++b) {
            prompts[b].resize((size_t)lens[b]);
            for (int i = 0; i < lens[b]; ++i) {
                prompts[b][i] = (int32_t)(((b * 97 + i * 31 + 7) % (c.vocab_size - 4)) + 3);
            }
        }
        SampleParams sps[B];
        sps[0].temperature = 0.0f;                                          // greedy
        sps[1].temperature = 0.0f;                                          // greedy sparse
        sps[2].temperature = 0.8f; sps[2].min_p = 0.05f; sps[2].seed = 123; // stochastic dense->sparse
        sps[3].temperature = 0.9f; sps[3].min_p = 0.05f; sps[3].seed = 456; // stochastic sparse

        // Reference: run each sequence solo in slot 0 using prefill_slot(0) + sequential step()
        std::vector<std::vector<int32_t>> ref_seq(B);
        for (int b = 0; b < B; ++b) {
            beng.reset_slot(0);
            beng.set_slot_sample_params(0, sps[b]);
            int32_t tok = beng.prefill_slot(0, prompts[b].data(), (int)prompts[b].size(), false, true);
            ref_seq[b].push_back(tok);
            for (int s = 0; s < n_steps; ++s) {
                tok = beng.step(tok, true);
                ref_seq[b].push_back(tok);
            }
        }

        // Batched: prefill all 4 slots independently, then decode all 4 simultaneously with step_batch(B=4)!
        beng.reset();
        int slot_ids[B] = {0, 1, 2, 3};
        int32_t cur_toks[B];
        std::vector<std::vector<int32_t>> got_seq(B);
        for (int b = 0; b < B; ++b) {
            beng.set_slot_sample_params(b, sps[b]);
            cur_toks[b] = beng.prefill_slot(b, prompts[b].data(), (int)prompts[b].size(), b == 0, true);
            got_seq[b].push_back(cur_toks[b]);
        }
        for (int s = 0; s < n_steps; ++s) {
            int32_t picks[B];
            beng.step_batch(slot_ids, cur_toks, B, picks);
            for (int b = 0; b < B; ++b) {
                cur_toks[b] = picks[b];
                got_seq[b].push_back(picks[b]);
            }
        }
        // Also verify slot 0 MTP remained valid after participating in B=4 batch!
        bool mtp_after_batch = beng.slot_mtp_valid(0);
        int tot_toks = B * (n_steps + 1);
        int eq_toks  = 0;
        int per_slot[B] = {};
        for (int b = 0; b < B; ++b) {
            for (size_t i = 0; i < ref_seq[b].size(); ++i) {
                if (got_seq[b][i] == ref_seq[b][i]) { ++eq_toks; ++per_slot[b]; }
            }
        }
        std::printf("  [batch B=4 mixed dense+sparse+sampling] exact_match=%d/%d (s0=%d s1=%d s2=%d s3=%d /%d) | slot0_mtp_valid=%s\n",
                    eq_toks, tot_toks, per_slot[0], per_slot[1], per_slot[2], per_slot[3], n_steps + 1,
                    mtp_after_batch ? "yes" : "no");
        if (eq_toks != tot_toks || !mtp_after_batch) batch_ok = false;
    }

    const double min_cos     = eopts.exact_mxfp4 ? (eopts.kv_q8 ? 0.9999 : 0.99999) : 0.985;
    const double min_blk_cos = eopts.exact_mxfp4 ? min_cos : 0.999;
    const int    min_matches = eopts.exact_mxfp4 ? T : std::max(1, T - 1);
    const bool   num_ok      = all_finite && (worst_cos >= min_cos) && (mtp_worst_cos >= min_cos) && (worst_blk_cos >= min_blk_cos);

    std::printf("\nSUMMARY (%s): trunk argmax=%d/%d mad=%.3e cos=%.7f | mtp argmax=%d/%d mad=%.3e cos=%.7f | blk_cos=%.7f num=%s | spec_equiv=%s | prefill+cache=%s | batch4=%s | chat=PASS\n",
                eopts.exact_mxfp4 ? "exact_f32" : "dp4a+vnni",
                matches, T, worst_mad, worst_cos,
                mtp_matches, T, mtp_worst_mad, mtp_worst_cos,
                worst_blk_cos, num_ok ? "PASS" : "FAIL",
                spec_ok ? "PASS" : "FAIL",
                pf_ok ? "PASS" : "FAIL",
                batch_ok ? "PASS" : "FAIL");
    return (matches >= min_matches && mtp_matches >= min_matches && num_ok && spec_ok && pf_ok && batch_ok) ? 0 : 1;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        bool serve_mode = false;
        int arg_start = 1;
        if (argc > 1 && std::string(argv[1]) == "serve") {
            serve_mode = true;
            arg_start = 2;
        }

        std::string model_dir;
        std::string prompt;
        std::string system_prompt;
        std::string image_path;
        std::string effort = serve_mode ? "high" : "low";
        bool parity = false;
        bool cache_rebalance = true;
        bool do_profile = false;
        bool do_diag_mtp = false;
        bool enable_vision = false;
        int max_tokens = 128;
        int mtp_draft = serve_mode ? 1 : 0;
        int prefill_bench = 0;

        SampleParams sp;
        sp.temperature = serve_mode ? 1.0f : 0.0f;
        sp.top_p       = 1.0f;
        sp.min_p       = 0.005f;

        EngineOptions eopts;
        bool explicit_dense = false;
        if (serve_mode) {
            eopts.dense_mode  = DenseMode::Q8;
            eopts.kv_q8       = true;
            eopts.max_ctx     = 65536;
            eopts.draft_vocab = 65536;
        }
        ServerOptions sopts;

        for (int i = arg_start; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "-m" || a == "--model")           model_dir = next();
            else if (a == "--parity")                  parity = true;
            else if (a == "--exact-mxfp4")             eopts.exact_mxfp4 = true;
            else if (a == "--no-vnni")                 eopts.force_no_vnni = true;
            else if (a == "--no-pin-cpu")              eopts.pin_cpu_pool = false;
            else if (a == "--no-graph")                eopts.use_graph = false;
            else if (a == "--no-cache-rebalance")      cache_rebalance = false;
            else if (a == "--profile")                 { do_profile = true; eopts.profile_prefill = true; }
            else if (a == "--diag-mtp")                do_diag_mtp = true;
            else if (a == "--vision")                  enable_vision = true;
            else if (a == "--image")                   { image_path = next(); enable_vision = true; }
            else if (a == "--dense") {
                std::string dm = next();
                explicit_dense = true;
                if (dm == "bf16")       eopts.dense_mode = DenseMode::BF16;
                else if (dm == "mxfp8") eopts.dense_mode = DenseMode::MXFP8;
                else if (dm == "q8")    eopts.dense_mode = DenseMode::Q8;
                else throw std::runtime_error("unknown --dense mode: " + dm);
            }
            else if (a == "--kv") {
                std::string km = next();
                if (km == "fp16" || km == "f16")      eopts.kv_q8 = false;
                else if (km == "q8" || km == "q8_0")  eopts.kv_q8 = true;
                else throw std::runtime_error("unknown --kv mode: " + km + " (expected fp16 or q8)");
            }
            else if (a == "--no-gpu1")                 eopts.use_gpu1 = false;
            else if (a == "--no-mtp")                  eopts.load_mtp = false;
            else if (a == "--mtp-draft")               mtp_draft = std::stoi(next());
            else if (a == "--draft-vocab")             eopts.draft_vocab = std::stoi(next());
            else if (a == "--prefill-bench")           prefill_bench = std::stoi(next());
            else if (a == "--temp")                    sp.temperature = std::stof(next());
            else if (a == "--top-k")                   sp.top_k = std::stoi(next());
            else if (a == "--top-p")                   sp.top_p = std::stof(next());
            else if (a == "--min-p")                   sp.min_p = std::stof(next());
            else if (a == "--seed")                    { sp.seed = std::stoull(next()); sopts.has_default_seed = true; }
            else if (a == "--ctx")                     eopts.max_ctx = std::stoi(next());
            else if (a == "--slots") {
                eopts.n_slots = std::stoi(next());
                if (eopts.n_slots < 1 || eopts.n_slots > kMaxSlots) {
                    throw std::runtime_error(strfmt("--slots must be between 1 and %d (got %d)", kMaxSlots, eopts.n_slots));
                }
            }
            else if (a == "--threads")                 eopts.cpu_threads = std::stoi(next());
            else if (a == "--gpu0-reserve")            eopts.gpu0_reserve_gib = std::stod(next());
            else if (a == "--gpu1-reserve")            eopts.gpu1_reserve_gib = std::stod(next());
            else if (a == "--max-gpu0-experts")        eopts.max_gpu0_experts = std::stoi(next());
            else if (a == "--max-gpu1-experts")        eopts.max_gpu1_experts = std::stoi(next());
            else if (a == "-p" || a == "--prompt")     prompt = next();
            else if (a == "-s" || a == "--system")     system_prompt = next();
            else if (a == "--effort")                  effort = next();
            else if (a == "-n" || a == "--max-tokens") max_tokens = std::stoi(next());
            else if (a == "--host")                    sopts.host = next();
            else if (a == "--port")                    sopts.port = std::stoi(next());
            else if (a == "--alias")                   sopts.model_alias = next();
            else if (a == "--api-key")                 sopts.api_key = next();
            else if (a == "--idle-unload")             sopts.idle_unload_min = std::stod(next());
            else throw std::runtime_error("unknown arg: " + a);
        }

        if (model_dir.empty()) {
            std::fprintf(stderr,
                "Usage:\n"
                "  mistral5 -m <model_dir> [--parity] [--dense bf16|mxfp8|q8] [--kv fp16|q8] [--threads N] [--no-vnni] [--no-pin-cpu] [--mtp-draft 0..3] [--vision] [--image <file>] [-p <prompt>] [-n <max_tokens>]\n"
                "  mistral5 serve -m <model_dir> [--host 0.0.0.0] [--port 4850] [--slots 1..4] [--ctx 65536] [--dense q8] [--kv q8] [--mtp-draft 1] [--vision] [--idle-unload 30]\n");
            return 1;
        }

        if (parity) {
            if (!explicit_dense) eopts.dense_mode = DenseMode::MXFP8;
            return run_parity(model_dir, eopts);
        }

        const std::filesystem::path mdir(model_dir);
        auto c = Mistral5Config::load_params_json((mdir / "params.json").string());
        Tokenizer tok;
        tok.load_tekken_json((mdir / "tekken.json").string());
        std::printf("[tokenizer] loaded vocab=%d special=%d bos=%d eos=%d\n",
                    tok.vocab_size(), tok.num_special(), tok.bos_id(), tok.eos_id());

        SafetensorsSet st;
        st.open_dir(model_dir);
        std::printf("[safetensors] opened %zu shards, %zu tensors\n", st.shard_count(), st.tensor_count());

        std::unique_ptr<VisionEncoder> vision;
        if (enable_vision && c.has_vision) {
            vision = std::make_unique<VisionEncoder>(st, c, 0);
        }

        if (serve_mode) {
            sopts.default_effort   = effort;
            sopts.mtp_draft        = mtp_draft;
            sopts.cache_rebalance  = cache_rebalance;
            sopts.default_sampling = sp;
            sopts.vision           = vision.get();
            auto make_eng = [&]() { return std::make_unique<Engine>(st, c, eopts); };
            return run_server(make_eng, tok, sopts);
        }

        Engine eng(st, c, eopts);
        eng.set_sample_params(sp);

        if (prefill_bench > 0) {
            // Build realistic high-entropy multi-domain technical document (activates full MoE router diversity!)
            static const char* kParas[] = {
                "In distributed storage engines, write-ahead logs ensure crash durability by appending mutation records sequentially before mutating in-memory B-tree pages. Checkpoints flush dirty buffers to NVMe SSDs so recovery latency stays bounded under heavy write workloads.",
                "Modern out-of-order CPUs rely on deep reorder buffers, speculative branch prediction, and inclusive or victim caches to hide DRAM latency. Hardware prefetchers detect strided access across 64-byte cache lines while AVX-512 executes 16 FP32 FMAs per cycle.",
                "Oceanic thermohaline circulation transports warm surface currents toward polar basins, where evaporative cooling and sea-ice brine rejection raise salinity and density, driving abyssal overturning currents across centuries.",
                "Compiler register allocators formulate live-range interference as graph coloring, coalescing move instructions and spilling values to stack frames whenever chromatic pressure exceeds architectural register files on x86-64 or ARM64.",
                "Precipitation hardening in aerospace aluminum-lithium alloys nucleates coherent nanoscale intermetallic particles that impede dislocation glide along slip planes, raising yield strength without severe fracture toughness loss.",
                "Laser interferometers detect sub-picometer mirror displacements by superposing coherent beams split across orthogonal vacuum arms, converting gravitational strain into optical phase shifts at balanced photodiodes.",
                "In Riemannian geometry, parallel transport of a tangent vector along a closed geodesic loop yields a holonomy rotation proportional to the integrated Gaussian curvature enclosed by the surface patch.",
                "Asynchronous CUDA streams overlap PCIe 4.0 host-to-device DMA transfers with Tensor Core matrix multiplications using device-side event waits, eliminating host synchronization bubbles on Windows WDDM drivers."
            };
            std::string doc;
            doc.reserve((size_t)prefill_bench * 5);
            for (int sec = 1; (int)doc.size() < prefill_bench * 5; ++sec) {
                doc += strfmt("\n[Section %04d | Ref %X] %s\n", sec, sec * 2654435761u, kParas[(sec - 1) % 8]);
            }
            std::string full_prompt = tok.format_chat("You are a concise technical analyst.", doc, effort);
            auto bench_ids = tok.encode(full_prompt, false, true);
            if ((int)bench_ids.size() > prefill_bench) bench_ids.resize((size_t)prefill_bench);
            auto tb0 = std::chrono::steady_clock::now();
            int32_t tok0 = eng.prefill(bench_ids.data(), (int)bench_ids.size(), true, true);
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
            std::printf("[prefill-bench] %zu toks in %.3fs = %.2f tok/s (next_tok=%d)\n",
                        bench_ids.size(), s, bench_ids.size() / s, tok0);
            auto ts0 = std::chrono::steady_clock::now();
            eng.save_prefix(bench_ids);
            double save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            bench_ids.push_back(tok0);
            eng.reset();
            auto tr0 = std::chrono::steady_clock::now();
            int matched = eng.restore_longest_prefix(bench_ids);
            double rest_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            std::printf("[prefix-cache] save=%.1f ms | restore(%d toks)=%.1f ms\n", save_ms, matched, rest_ms);
            return 0;
        }

        const bool use_mtp = (mtp_draft > 0 && eng.has_mtp());
        int32_t next_tok = 0;
        size_t prompt_len = 0;

        auto t_pre0 = std::chrono::steady_clock::now();
        if (!image_path.empty() && vision) {
            EncodedImage im = vision->encode_url(image_path, true);
            std::printf("[vision] encoded %s -> %dx%d merged tokens (%d total) in %.1f ms\n",
                        image_path.c_str(), im.ncols, im.nrows, im.n_total_tokens(), im.encode_ms);

            std::string user_text = prompt.empty() ? "Describe this image concisely." : prompt;
            std::string prefix_txt = "<s>";
            if (!system_prompt.empty()) prefix_txt += "[SYSTEM_PROMPT]" + system_prompt + "[/SYSTEM_PROMPT]";
            prefix_txt += "[MODEL_SETTINGS]{\"reasoning_effort\":\"" + effort + "\"}[/MODEL_SETTINGS][INST]";
            std::string suffix_txt = "\n" + user_text + "[/INST]";

            auto pfx_ids = tok.encode(prefix_txt, false, true);
            auto sfx_ids = tok.encode(suffix_txt, false, true);
            const uint16_t* emb_table = eng.weights().tok_embeddings();
            const int dim = c.dim;
            std::vector<int32_t> all_ids;
            std::vector<uint16_t> all_emb;
            auto append_tok = [&](int32_t id) {
                all_ids.push_back(id);
                const uint16_t* p = emb_table + (size_t)id * dim;
                all_emb.insert(all_emb.end(), p, p + dim);
            };
            for (int32_t id : pfx_ids) append_tok(id);
            for (int r = 0; r < im.nrows; ++r) {
                for (int col = 0; col < im.ncols; ++col) {
                    all_ids.push_back(c.vis_img_tok);
                    const uint16_t* vp = im.embd_bf16.data() + (size_t)(r * im.ncols + col) * dim;
                    all_emb.insert(all_emb.end(), vp, vp + dim);
                }
                append_tok((r + 1 < im.nrows) ? c.vis_img_break_tok : c.vis_img_end_tok);
            }
            for (int32_t id : sfx_ids) append_tok(id);
            prompt_len = all_ids.size();
            t_pre0 = std::chrono::steady_clock::now();
            next_tok = eng.prefill_embeds(all_emb.data(), all_ids.data(), (int)all_ids.size(), use_mtp, true);
        } else {
            std::string full_prompt = prompt.empty()
                ? tok.format_chat("", "Write a short haiku about parallel GPUs.", effort)
                : tok.format_chat(system_prompt, prompt, effort);
            auto ids = tok.encode(full_prompt, false, true);
            prompt_len = ids.size();
            std::printf("[prompt] %zu tokens (mtp_draft=%d, draft_vocab=%d, temp=%.2f)\n",
                        ids.size(), mtp_draft, eng.draft_vocab(), sp.temperature);
            if (do_diag_mtp) {
                eng.diag_mtp(ids, max_tokens);
                return 0;
            }
            t_pre0 = std::chrono::steady_clock::now();
            next_tok = eng.prefill(ids.data(), (int)ids.size(), use_mtp, true);
        }
        auto t_pre1 = std::chrono::steady_clock::now();
        double pre_s = std::chrono::duration<double>(t_pre1 - t_pre0).count();
        std::printf("[prefill] %zu toks in %.3fs (%.2f tok/s)\n", prompt_len, pre_s, prompt_len / pre_s);

        if (cache_rebalance) {
            auto t_rb0 = std::chrono::steady_clock::now();
            int sw = eng.rebalance_expert_cache(32, 0.5f);
            double rb_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rb0).count();
            std::printf("[cache] post-prefill promoted %d hot experts in %.1f ms\n", sw, rb_ms);
        }
        std::printf("\n");
        eng.reset_hit_stats();

        auto t_dec0 = std::chrono::steady_clock::now();
        int gen = 0, dec_swaps = 0, spec_rounds = 0, spec_accepted = 0;
        int acc_hist[4] = {0, 0, 0, 0};
        int next_rb_at = 32;

        if (!use_mtp) {
            for (; gen < max_tokens; ++gen) {
                if (next_tok == tok.eos_id()) break;
                std::string piece = tok.decode_token(next_tok);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                if (gen + 1 < max_tokens) {
                    next_tok = eng.step(next_tok, true);
                }
                if (cache_rebalance && gen >= next_rb_at) {
                    dec_swaps += eng.rebalance_expert_cache(next_rb_at == 32 ? 8 : 3, 1.5f);
                    next_rb_at += 128;
                }
            }
        } else {
            if (next_tok != tok.eos_id() && gen < max_tokens) {
                std::string piece = tok.decode_token(next_tok);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                ++gen;
            }
            std::vector<int32_t> emitted;
            while (gen < max_tokens && next_tok != tok.eos_id()) {
                int acc = 0;
                eng.spec_round(next_tok, mtp_draft, emitted, acc);
                ++spec_rounds;
                spec_accepted += acc;
                if (acc >= 0 && acc < 4) ++acc_hist[acc];
                bool hit_eos = false;
                for (int32_t tk : emitted) {
                    if (gen >= max_tokens) break;
                    if (tk == tok.eos_id()) { hit_eos = true; break; }
                    std::string piece = tok.decode_token(tk);
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                    ++gen;
                    next_tok = tk;
                }
                if (hit_eos) break;
                if (cache_rebalance && gen >= next_rb_at) {
                    dec_swaps += eng.rebalance_expert_cache(next_rb_at == 32 ? 8 : 3, 1.5f);
                    next_rb_at += 128;
                }
            }
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        uint64_t h0 = 0, h1 = 0, h2 = 0;
        eng.get_hit_stats(h0, h1, h2);
        uint64_t htot = h0 + h1 + h2;
        double vram_pct = htot ? 100.0 * (double)(h0 + h1) / (double)htot : 100.0;
        if (use_mtp && spec_rounds > 0) {
            double avg_acc = (double)spec_accepted / (double)spec_rounds;
            double tok_per_rnd = (double)(spec_accepted + spec_rounds) / (double)spec_rounds;
            std::printf("\n\n[decode MTP K=%d] %d toks in %.3fs (%.2f tok/s) | rounds=%d avg_acc=%.2f/%.0f (%.2f tok/rnd, %.1f ms/rnd) hist=[%d,%d,%d,%d] | hits: GPU0=%.1f%% GPU1=%.1f%% CPU=%.1f%% (VRAM=%.1f%%, dec_swaps=%d)\n",
                        mtp_draft, gen, dec_s, (gen > 0 && dec_s > 0) ? (gen / dec_s) : 0.0,
                        spec_rounds, avg_acc, (double)mtp_draft, tok_per_rnd, 1000.0 * dec_s / spec_rounds,
                        acc_hist[0], acc_hist[1], acc_hist[2], acc_hist[3],
                        htot ? 100.0 * h0 / htot : 0.0,
                        htot ? 100.0 * h1 / htot : 0.0,
                        htot ? 100.0 * h2 / htot : 0.0,
                        vram_pct, dec_swaps);
        } else {
            std::printf("\n\n[decode] %d toks in %.3fs (%.2f tok/s) | hits: GPU0=%.1f%% GPU1=%.1f%% CPU=%.1f%% (VRAM=%.1f%%, dec_swaps=%d)\n",
                        gen, dec_s, (gen > 0 && dec_s > 0) ? (gen / dec_s) : 0.0,
                        htot ? 100.0 * h0 / htot : 0.0,
                        htot ? 100.0 * h1 / htot : 0.0,
                        htot ? 100.0 * h2 / htot : 0.0,
                        vram_pct, dec_swaps);
        }
        if (do_profile && eng.pos() < eng.options().max_ctx) eng.profile_step(next_tok);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
