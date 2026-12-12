#pragma once

// Native SHA-256 backend discovery. SHA-NI uses XMM registers and does not
// depend on AVX, AVX2, or OS-enabled YMM/ZMM state.
namespace Mimir::Sha256Acceleration {
bool available();
// MIMIR_CPU_SHA=auto|scalar|sha. Invalid requests and a forced unsupported
// hardware backend throw std::invalid_argument before processing a message.
const char *selectedBackend();
}
