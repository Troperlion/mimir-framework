#include "test_utils.hpp"
#include "viz/ComponentUsageTree.hpp"
int main() {
  using namespace MimirViz;
  ComponentUsages roots{{"Model", {10, 5, 100, 50}},
                        {"Model/Sub", {2, 0, 20, 0}}};
  ComponentUsages leaves{{"Model/prefix/block1/attention", {3, 2, 30, 10}},
                         {"Model/prefix/block1/mlp", {2, 1, 20, 10}},
                         {"Model/prefix/block2", {5, 2, 50, 30}},
                         {"Model/Sub/conv/activation", {2, 0, 20, 0}}};
  auto trees = componentUsageTree(roots, leaves);
  TASSERT_TRUE(trees.size() == 2 && trees.at("Model").usage.timeMs() == 15);
  const auto &branch = componentTreeBranch(trees.at("Model"));
  TASSERT_TRUE(branch.label == "prefix" && branch.children.size() == 2);
  const auto &b1 = branch.children.at("block1");
  TASSERT_TRUE(b1.usage.timeMs() == 8 && b1.usage.memoryBytes() == 70);
  TASSERT_TRUE(b1.children.size() == 2 && b1.id == "Model/prefix/block1");
  TASSERT_TRUE(trees.at("Model/Sub").children.at("conv").usage.timeMs() == 2);
  // A real layer can own both allocations and a nested activation layer.
  leaves["Model/prefix/block1"] = {1, 0, 5, 0};
  auto expanded = componentUsageTree(roots, leaves);
  TASSERT_TRUE(expanded.at("Model").usage.timeMs() ==
               15); // No double-counting root totals.
  TASSERT_TRUE(expanded.at("Model")
                   .children.at("prefix")
                   .children.at("block1")
                   .usage.timeMs() == 9);
  auto only = componentUsageTree(
      {{"One", {3, 0, 1, 0}}},
      {{"One/conv", {2, 0, 1, 0}}, {"One/conv/act", {1, 0, 0, 0}}});
  TASSERT_TRUE(componentTreeBranch(only.at("One")).id == "One");
  const auto metrics = componentDetailMetrics(leaves);
  const auto decoded = componentDetails(metrics);
  TASSERT_TRUE(decoded.size() == leaves.size());
  for (const auto &[key, value] : leaves)
    TASSERT_TRUE(decoded.at(key).memoryBytes() == value.memoryBytes());
  std::cout << "COMPONENT_USAGE_TREE_MODEL_OK aggregation, namespaces, "
               "separate models and roundtrip\n";
}
