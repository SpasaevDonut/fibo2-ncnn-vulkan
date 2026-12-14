#pragma once

#include "pipeline.h"
#include "runtime.h"

#include <string>

namespace fibo2 {

struct UiServerConfig {
    std::string host = "127.0.0.1";
    int port = 7860;
    std::string output_dir = "outputs";
    std::string ui_dir; // optional override directory containing index.html
    EnhanceConfig default_enhance;
};

// Runs the built-in Studio Web UI HTTP+SSE server (blocks until SIGINT/SIGTERM).
int run_ui_server(const ModelPaths& paths,
                  const RuntimeConfig& rcfg,
                  const UiServerConfig& ucfg);

} // namespace fibo2
