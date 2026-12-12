#pragma once
#include <cstddef>
#include <functional>

namespace CpuOutputEpilogue {
// The scope is local to the submitting thread. Kernels capture the pointer
// before entering their worker teams; workers never consult thread-local state.
struct Context {
    std::function<void(size_t)> initialize;
    std::function<float(size_t, float)> store;
    std::function<void(size_t, float *, size_t)> span;
    bool invoked = false;
};
inline thread_local Context *active = nullptr;
struct Scope {
    Context *previous;
    explicit Scope(Context &context) : previous(active) { active = &context; }
    ~Scope() { active = previous; }
    Scope(const Scope &) = delete;
};
inline Context *prepare(size_t size) {
    auto *context = active;
    if (context) {
        context->initialize(size);
        context->invoked = true;
    }
    return context;
}
inline void finishSpan(Context *context, size_t offset, float *values, size_t count) {
    if (context)
        context->span(offset, values, count);
}
inline float store(Context *context, size_t index, float value) {
    return context ? context->store(index, value) : value;
}
}
