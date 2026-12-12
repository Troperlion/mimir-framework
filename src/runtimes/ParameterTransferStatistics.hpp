#pragma once
#include <cstddef>
#include <cstdint>
namespace Mimir::GpuMemory {
struct ParameterTransferStatistics {
    uint64_t uploads = 0, uploaded_bytes = 0, hits = 0, avoided_upload_bytes = 0, evictions = 0,
             admission_bypasses = 0, volatile_bypasses = 0;
    size_t resident_bytes = 0, shadow_bytes = 0;
};
}
