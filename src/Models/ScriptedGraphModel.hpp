#pragma once

#include "Model.hpp"

// Scripted modules describe a graph; the framework owns its parameters,
// execution and differentiation. The same builder reconstructs MPK graphs.
class ScriptedGraphModel : public Model {
  public:
    explicit ScriptedGraphModel(const nlohmann::json &descriptor);
};
