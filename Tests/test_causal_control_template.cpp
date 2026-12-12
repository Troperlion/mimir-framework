#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Models/NLP/CausalControlTemplate.hpp"
#include <cassert>
#include <iostream>

int main() {
    using T = Mimir::CausalControlTemplate;
    using J = nlohmann::json;
    const auto dialogue = T::parse(J{{"name", "dialogue"},
                                     {"tokens",
                                      {"<SYSTEM>", "<USER>", "<CONTEXT>", "</CONTEXT>", "<REFLECT>",
                                       "<ASSISTANT>", "<FINAL>"}}});
    auto phase = dialogue.initialPhase();
    assert(phase == "assistant");
    assert(!dialogue.allows(phase, "<REFLECT>") && dialogue.allows(phase, "<FINAL>"));
    for (const auto *forbidden : {"<SYSTEM>", "<USER>", "<CONTEXT>", "</CONTEXT>", "<ASSISTANT>"})
        assert(!dialogue.allows(phase, forbidden));
    phase = "reflect";
    assert(dialogue.allows(phase, "<ASSISTANT>") && dialogue.allows(phase, "<FINAL>"));
    dialogue.advance(phase, "<ASSISTANT>");
    assert(phase == "assistant" && !dialogue.allows(phase, "<REFLECT>"));
    dialogue.advance(phase, "<FINAL>");
    assert(phase == "final");
    for (const auto &marker : dialogue.tokens)
        assert(!dialogue.allows(phase, marker));

    const auto reflection =
        T::parse(J{{"name", "reflection"}, {"tokens", {"<REFLECT>", "<FINAL>"}}});
    assert(reflection.initialPhase() == "reflect");
    assert(reflection.allows("reflect", "<FINAL>"));
    const auto custom = T::parse(J{{"name", "custom-reflection"},
                                   {"mode", "reflection"},
                                   {"tokens", {"<THINK>", "<ANSWER>"}},
                                   {"roles", {{"reflect", "<THINK>"}, {"final", "<ANSWER>"}}}});
    assert(custom.token("reflect") == "<THINK>" && custom.allows("reflect", "<ANSWER>"));
    assert(!custom.allows("reflect", "<FINAL>"));
    const auto after_assistant = T::parse(
        J{{"name", "dialogue"}, {"tokens", {"<USER>", "<ASSISTANT>", "<REFLECT>", "<FINAL>"}}});
    assert(after_assistant.allows("assistant", "<REFLECT>"));
    const auto plain = T::parse(J{{"name", "plain"}, {"tokens", J::array()}});
    assert(plain.initialPhase() == "plain" && !plain.allows("plain", "<FINAL>"));
    assert(!T::parse(nullptr).declared);
    for (const auto &invalid :
         std::vector<J>{J{{"name", "reflection"}, {"tokens", {"<REFLECT>", "<REFLECT>"}}},
                        J{{"name", "reflection"}, {"tokens", {"<REFLECT>"}}},
                        J{{"name", "reflection"}, {"tokens", {"<FINAL>", "<REFLECT>"}}},
                        J{{"name", "plain"}, {"tokens", {"<FINAL>"}}},
                        J{{"name", "dialogue"}, {"tokens", {"<BOS>", "<USER>", "<ASSISTANT>"}}},
                        J{{"name", "unknown"}, {"tokens", J::array()}}}) {
        bool failed = false;
        try {
            (void)T::parse(invalid);
        } catch (const std::exception &) {
            failed = true;
        }
        assert(failed);
    }
    std::cout << "CAUSAL_CONTROL_TEMPLATE_OK schemas, custom roles, strict phase transitions\n";
}
