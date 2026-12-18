#pragma once

#include "titanverse/engine.hpp"
#include <string>

namespace titanverse {

void run_http_server(
    TitanverseEngine& engine,
    const std::string& host,
    int port,
    const std::string& served_model_name = "nemochonk");

}  // namespace titanverse
