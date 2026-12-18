#pragma once

#include "sample.h"

#include <functional>
#include <memory>
#include <string>

namespace mistral5 {

class Engine;
class Tokenizer;
class VisionEncoder;

struct ServerOptions {
    std::string    host             = "127.0.0.1";
    int            port             = 4850;
    std::string    model_alias      = "mistral5-nano-95b";
    std::string    api_key;
    std::string    default_effort   = "high"; // low, high, max
    int            mtp_draft        = 1;      // 0..3 (default 1 = fastest on 3-way 4090+3060+CPU)
    bool           cache_rebalance  = true;
    SampleParams   default_sampling;          // defaults: temp=1.0, top_p=1.0, min_p=0.005
    bool           has_default_seed = false;  // true if --seed was explicitly passed
    double         idle_unload_min  = 0.0;    // 0 = stay loaded
    VisionEncoder* vision           = nullptr;
};

int run_server(std::function<std::unique_ptr<Engine>()> make_engine,
               const Tokenizer& tok,
               const ServerOptions& opts);

} // namespace mistral5
