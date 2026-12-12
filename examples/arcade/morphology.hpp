#pragma once
#include "player_style.hpp"
namespace arcade {
enum class Morphology { Biped, Quadruped, Apode, Hexapod, Octopod, Decapod, Myriapod };
inline const char *morphSlug(Morphology m) {
    static const char *names[] = {"biped",   "quadruped", "apode",   "hexapod",
                                  "octopod", "decapod",   "myriapod"};
    return names[int(m)];
}
inline const char *morphTitle(Morphology m) {
    static const char *names[] = {"BIPÈDE",   "QUADRUPÈDE", "APODE",    "HEXAPODE",
                                  "OCTOPODE", "DÉCAPODE",   "MYRIAPODE"};
    return names[int(m)];
}
inline int morphLegs(Morphology m) {
    static constexpr int counts[] = {2, 4, 0, 6, 8, 10, 20};
    return counts[int(m)];
}
inline Morphology parseMorph(const std::string &name) {
    for (int i = 0; i < 7; ++i)
        if (name == morphSlug(Morphology(i)))
            return Morphology(i);
    throw std::runtime_error(
        "Morphologie : biped, quadruped, apode, hexapod, octopod, decapod ou myriapod");
}
} // namespace arcade
