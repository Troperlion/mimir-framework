#include "Planning/CpuTopology.hpp"
#include <iostream>
#include <stdexcept>
namespace T = Mimir::Planning::CpuTopology;
static void check(bool b, const char *message) {
    if (!b)
        throw std::runtime_error(message);
}
int main() {
    try {
        std::vector<T::Cpu> six;
        for (int id = 0; id < 12; ++id)
            six.push_back({id, 0, 0, id / 2, id < 6 ? "0-5" : "6-11", 0});
        auto t = T::describe(six);
        check(t.physical_cores == 6, "six physical cores");
        check(t.physical_first == std::vector<int>({0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11}),
              "physical-first order");
        check(t.cache_core_counts == std::vector<int>{3}, "L3 counts physical cores, not siblings");
        check(T::workerCounts(t, 12) == std::vector<int>({1, 2, 3, 4, 6, 8, 12}),
              "workers include cache and physical counts");
        check(T::workerCounts(t, 4) == std::vector<int>({1, 2, 3, 4}), "respect maximum workers");
        check(T::workerCounts(t, 12, true) == std::vector<int>{1},
              "ordered reductions remain serial");
        auto subset = T::describe({six[1], six[2], six[3], six[6]});
        check(subset.physical_first == std::vector<int>({1, 2, 6, 3}),
              "restricted cpuset preserves allowed siblings");
        check(subset.physical_cores == 3, "restricted cpuset physical core count");
        check(T::workerCounts(subset, 12) == std::vector<int>({1, 2, 3, 4}),
              "worker search must not oversubscribe an explicit cpuset");
        auto sockets = T::describe({{0, 0, 0, 0, "0", 0}, {1, 1, 0, 0, "1", 0}});
        check(sockets.physical_cores == 2, "same core IDs on different sockets are distinct");
        auto dies = T::describe({{0, 0, 0, 0, "0", 0}, {1, 0, 1, 0, "1", 0}});
        check(dies.physical_cores == 2, "same core IDs on different dies are distinct");
        auto unknown = T::describe({{0, 0, 0, 0, "", 0, false}, {1, 0, 0, 1, "", 0, false}});
        check(unknown.physical_cores == 0 && unknown.cache_core_counts.empty(),
              "unknown topology is not reported as physical cores");
        check(T::parseList("1,3-5,9") == std::vector<int>({1, 3, 4, 5, 9}), "CPU-list parsing");
        check(T::parseList("4-2").empty() && T::parseList("1,x").empty(), "bad CPU-list rejected");
        const auto live = T::discover();
        check(!live.cpus.empty(), "live allowed CPUs");
        std::set<int> ids;
        for (const auto &c : live.cpus)
            ids.insert(c.id);
        for (int id : live.physical_first)
            check(ids.count(id), "ordering must never escape the cpuset");
        std::cout << "CPU_TOPOLOGY_OK logical=" << live.cpus.size()
                  << " physical=" << live.physical_cores << " candidates=";
        for (int n : T::workerCounts(live, 12))
            std::cout << n << ',';
        std::cout << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
