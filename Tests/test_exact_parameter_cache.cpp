#include "runtimes/ExactParameterCache.hpp"
#include <array>
#include <iostream>
#include <stdexcept>

static void check(bool valid, const char *why) {
    if (!valid)
        throw std::runtime_error(why);
}
struct FakeBuffer {
    std::vector<unsigned char> data;
};
int main() {
    try {
        auto &guard = MemoryGuard::instance();
        const auto previous = guard.getLimit();
        guard.setLimit(1024 * 1024);
        Mimir::GpuMemory::ExactParameterCache<FakeBuffer> cache;
        bool fail_allocate = false, fail_upload = false;
        size_t uploads = 0;
        auto make = [&](size_t bytes) {
            if (fail_allocate)
                return std::unique_ptr<FakeBuffer>{};
            auto value = std::make_unique<FakeBuffer>();
            value->data.resize(bytes);
            return value;
        };
        auto upload = [&](FakeBuffer &buffer, const void *source, size_t bytes) {
            ++uploads;
            std::memcpy(buffer.data.data(), source, bytes);
            return !fail_upload;
        };
        std::array<uint32_t, 4> weights{{0, 0x80000000u, 0x7fc00001u, 0x3f800000u}},
            other{{1, 2, 3, 4}};
        auto first = cache.acquire(weights.data(), sizeof(weights), make, upload);
        check(bool(first), "cold cache refused");
        const auto original = first->data;
        auto warm = cache.acquire(weights.data(), sizeof(weights), make, upload);
        check(warm == first && uploads == 1, "warm bytes uploaded again");
        check(cache.statistics().avoided_upload_bytes == sizeof(weights), "avoided byte counter");
        auto second = cache.acquire(other.data(), sizeof(other), make, upload);
        check(bool(second), "second resident");
        check(cache.acquire(weights.data(), sizeof(weights), make, upload) == first && uploads == 2,
              "interleaved weight reuse");
        weights[1] = 0; // +0 differs from -0 even though float equality would pass.
        check(!cache.acquire(weights.data(), sizeof(weights), make, upload),
              "in-place signed-zero mutation returned stale buffer");
        check(first->data == original, "eviction invalidated an in-flight lease");
        for (int i = 0; i < 64; ++i)
            check(!cache.acquire(weights.data(), sizeof(weights), make, upload),
                  "volatile cooldown was ignored");
        auto refreshed = cache.acquire(weights.data(), sizeof(weights), make, upload);
        check(bool(refreshed), "stable input never re-admitted");
        check(std::memcmp(refreshed->data.data(), weights.data(), sizeof(weights)) == 0,
              "refreshed payload mismatch");
        weights[2] = 0x7fc00002u;
        check(!cache.acquire(weights.data(), sizeof(weights), make, upload),
              "NaN payload mutation was ignored");
        cache.clear();
        fail_allocate = true;
        check(!cache.acquire(other.data(), sizeof(other), make, upload),
              "failed device allocation accepted");
        check(cache.statistics().resident_bytes == 0, "failed allocation retained cache");
        fail_allocate = false;
        fail_upload = true;
        check(!cache.acquire(other.data(), sizeof(other), make, upload),
              "failed upload was published");
        fail_upload = false;
        cache.clear();
        guard.setLimit(1024); // 32-byte parameter budget.
        check(bool(cache.acquire(weights.data(), sizeof(weights), make, upload)),
              "first bounded admission");
        check(bool(cache.acquire(other.data(), sizeof(other), make, upload)),
              "second bounded admission");
        std::array<uint32_t, 4> third{{5, 6, 7, 8}};
        check(!cache.acquire(third.data(), sizeof(third), make, upload),
              "cache exceeded combined budget");
        check(cache.statistics().resident_bytes == 32 && cache.statistics().shadow_bytes == 32,
              "bounded accounting");
        check(bool(cache.acquire(weights.data(), sizeof(weights), make, upload)),
              "streaming miss displaced a stable resident");
        guard.setLimit(64);
        check(!cache.acquire(weights.data(), sizeof(weights), make, upload),
              "shrunk budget was ignored");
        check(cache.statistics().resident_bytes == 0, "budget reduction retained residents");
        guard.setLimit(previous);
        const auto charged_before = guard.getCurrentBytes();
        std::shared_ptr<FakeBuffer> outstanding;
        {
            Mimir::GpuMemory::ExactParameterCache<FakeBuffer> leased;
            outstanding = leased.acquire(other.data(), sizeof(other), make, upload);
            check(bool(outstanding), "lease accounting fixture");
            leased.clear();
            check(guard.getCurrentBytes() == charged_before + 2 * sizeof(other),
                  "eviction released a live reservation");
        }
        check(guard.getCurrentBytes() == charged_before + 2 * sizeof(other),
              "cache destruction invalidated an outstanding lease");
        outstanding.reset();
        check(guard.getCurrentBytes() == charged_before,
              "last lease leaked MemoryGuard reservation");
        std::cout
            << "EXACT_PARAMETER_CACHE_OK byte identity mutation cooldown admission pressure leases budget\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
