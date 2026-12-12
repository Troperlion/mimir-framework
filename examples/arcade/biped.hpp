#pragma once
#include "locomotion.hpp"
namespace arcade {
struct BipedWorld : ArticulatedWorld {
    BipedWorld() : ArticulatedWorld(Morphology::Biped) {}
};
struct BipedSession : LocomotionSession {
    explicit BipedSession(unsigned seed) : LocomotionSession(Morphology::Biped, seed) {}
};
} // namespace arcade
