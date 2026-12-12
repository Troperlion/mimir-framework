#pragma once
#include <cstdint>
#include <string>
namespace Mimir::CpuHardware {
struct Capabilities {
    std::string vendor, brand;
    bool sha = false, clzero = false, rdpru = false, ibs = false, waitpkg = false, cldemote = false;
    bool avx_vnni = false, avx512_vnni = false, avx512_bf16 = false, avx512_fp16 = false;
    bool amx_tile = false, amx_int8 = false, amx_bf16 = false, amx_fp16 = false;
    bool amx_os_supported = false;
    unsigned cache_line_bytes = 0;
    std::uint64_t xcr0 = 0;
};
const Capabilities &capabilities();
// Lazy opt-in, only when a real AMX kernel is about to run. Failure is a
// declined acceleration, never an attempt to execute an illegal instruction.
bool requestAmxPermission();
bool amxPermitted();
}
