#include "runtimes/cpu/SimdDispatch.hpp"
#include "runtimes/cpu/Parallel.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
using RuntimeSimd::Isa;
using RuntimeSimd::IsaScope;
static void check(bool b, const char *message) {
    if (!b)
        throw std::runtime_error(message);
}
static bool same(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}
int main(int argc, char **argv) {
    try {
        RuntimeSimd::clearIsaRequest();
        const auto base = RuntimeSimd::selectedIsa();
        if (argc > 1 && std::string(argv[1]) == "--fixed") {
            check(RuntimeSimd::selectionIsFixed(), "explicit ISA request not fixed");
            check(RuntimeSimd::calibrationCandidates() == std::vector<Isa>{base},
                  "explicit ISA request must not be retuned");
            const auto alternate =
                base == Isa::Scalar && RuntimeSimd::supported(Isa::SSE2) ? Isa::SSE2 : Isa::Scalar;
            {
                IsaScope ignored(alternate);
                check(RuntimeSimd::selectedIsa() == base, "scope overrode explicit ISA env");
            }
            std::cout << "CPU_ISA_FIXED_OK " << RuntimeSimd::isaName(base) << '\n';
            return 0;
        }
        check(!RuntimeSimd::selectionIsFixed(), "run scope test with MIMIR_CPU_ISA=auto");
        {
            IsaScope outer(Isa::Scalar);
            check(RuntimeSimd::selectedIsa() == Isa::Scalar, "outer ISA scope");
            {
                IsaScope inner(base);
                check(RuntimeSimd::selectedIsa() == base, "inner ISA scope");
            }
            check(RuntimeSimd::selectedIsa() == Isa::Scalar, "nested ISA restoration");
            std::atomic<bool> independent{false};
            std::thread worker([&] { independent = RuntimeSimd::selectedIsa() == base; });
            worker.join();
            check(independent, "ISA override leaked to another thread");
            std::vector<Isa> observed(63, base);
            RuntimeParallel::forEach(observed.size(), 3,
                                     [&](size_t i) { observed[i] = RuntimeSimd::selectedIsa(); });
            for (auto isa : observed)
                check(isa == Isa::Scalar, "ISA not propagated into OpenMP workers");
        }
        check(RuntimeSimd::selectedIsa() == base, "scope leaked after parallel work");
        bool rejected = false;
        try {
            IsaScope invalid(static_cast<Isa>(99));
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected && RuntimeSimd::selectedIsa() == base,
              "unsupported scoped ISA changed selection");
        auto choices = RuntimeSimd::calibrationCandidates();
        check(!choices.empty(), "empty ISA candidate list");
        for (auto isa : choices)
            check(RuntimeSimd::supported(isa), "unsupported ISA candidate");
        std::vector<float> x(263), initial(263), expected;
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = float(int(i % 23) - 11) * .125f;
            initial[i] = float(int(i % 31) - 15) * .0625f;
        }
        for (bool fused : {false, true}) {
            {
                IsaScope scalar(Isa::Scalar);
                expected = initial;
                RuntimeSimd::preparedAxpy(fused)(expected.data(), x.data(), .37f, x.size());
            }
            for (auto isa : choices) {
                IsaScope scope(isa);
                auto actual = initial;
                RuntimeSimd::preparedAxpy(fused)(actual.data(), x.data(), .37f, x.size());
                check(same(actual, expected),
                      "prepared AXPY must preserve strict semantics and tails");
            }
        }
        check(RuntimeSimd::requestIsa(Isa::Scalar), "programmatic scalar request");
        {
            IsaScope ignored(base);
            check(RuntimeSimd::selectedIsa() == Isa::Scalar &&
                      RuntimeSimd::calibrationCandidates() == std::vector<Isa>{Isa::Scalar},
                  "scope overrode programmatic ISA lock");
        }
        RuntimeSimd::clearIsaRequest();
        if (argc > 1 && std::string(argv[1]) == "--benchmark") {
            const size_t size = 256;
            std::vector<float> a(size * size), b(a.size()), c(a.size()), reference;
            for (size_t i = 0; i < a.size(); ++i) {
                a[i] = float(int(i % 31) - 15) * .03125f;
                b[i] = float(int(i % 29) - 14) * .0625f;
            }
            std::cout << "{\"dimension\":256,\"workers\":1,\"strict_bit_exact\":true,\"rows\":[";
            bool comma = false;
            for (auto isa : choices) {
                IsaScope scope(isa);
                RuntimeSimd::matmul(c.data(), a.data(), b.data(), size, size, size, false, false,
                                    1);
                if (reference.empty())
                    reference = c;
                else
                    check(same(c, reference), "GEMM ISA comparison changed output bits");
                std::vector<double> samples;
                for (int trial = 0; trial < 7; ++trial) {
                    const auto begin = std::chrono::steady_clock::now();
                    for (int r = 0; r < 3; ++r)
                        RuntimeSimd::matmul(c.data(), a.data(), b.data(), size, size, size, false,
                                            false, 1);
                    samples.push_back(std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - begin)
                                          .count() /
                                      3.);
                }
                std::sort(samples.begin(), samples.end());
                if (comma)
                    std::cout << ',';
                comma = true;
                std::cout << "{\"isa\":\"" << RuntimeSimd::isaName(isa)
                          << "\",\"median_ms\":" << samples[3] << '}';
            }
            std::cout << "]}\n";
        } else
            std::cout << "CPU_ISA_SCOPE_OK native=" << RuntimeSimd::isaName(base)
                      << " candidates=" << choices.size() << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
