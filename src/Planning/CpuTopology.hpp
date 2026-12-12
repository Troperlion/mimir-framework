#pragma once
// Process-local CPU topology. Respect affinity/cpuset restrictions and query
// OpenMP places after binding, when the main thread itself may see one CPU.
#include <algorithm>
#include <cerrno>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace Mimir::Planning::CpuTopology {
struct Cpu {
    int id = 0, package = 0, die = 0, core = 0;
    std::string cache;
    int kind = 0;
    bool core_known = true;
};
struct Topology {
    std::vector<Cpu> cpus;
    std::vector<int> physical_first;
    int physical_cores = 0;
    std::vector<int> cache_core_counts;
};
inline std::vector<int> parseList(const std::string &list) {
    std::set<int> result;
    std::istringstream input(list);
    std::string field;
    while (std::getline(input, field, ',')) {
        const auto dash = field.find('-');
        int first = 0, last = 0;
        try {
            size_t used = 0;
            first = std::stoi(field.substr(0, dash), &used);
            if (used != field.substr(0, dash).size())
                return {};
            if (dash == std::string::npos)
                last = first;
            else {
                const auto tail = field.substr(dash + 1);
                last = std::stoi(tail, &used);
                if (used != tail.size())
                    return {};
            }
        } catch (...) {
            return {};
        }
        if (first < 0 || last < first || last - first > 1048576)
            return {};
        for (int id = first;; ++id) {
            result.insert(id);
            if (id == last)
                break;
        }
    }
    return {result.begin(), result.end()};
}
inline int readInt(const std::string &path, int fallback) {
    std::ifstream f(path);
    int n = 0;
    return f >> n ? n : fallback;
}
inline std::string readText(const std::string &path) {
    std::ifstream f(path);
    std::string s;
    std::getline(f, s);
    return s;
}
inline Topology describe(std::vector<Cpu> cpus) {
    Topology topology;
    std::sort(cpus.begin(), cpus.end(), [](const Cpu &a, const Cpu &b) { return a.id < b.id; });
    std::set<int> ids;
    using Core = std::tuple<int, int, int>;
    std::map<Core, std::vector<int>> cores;
    std::map<std::pair<int, std::string>, std::set<Core>> caches;
    for (const auto &cpu : cpus)
        if (cpu.id >= 0 && ids.insert(cpu.id).second) {
            topology.cpus.push_back(cpu);
            const Core key{cpu.package, cpu.die, cpu.core};
            cores[key].push_back(cpu.id);
            if (!cpu.cache.empty())
                caches[{cpu.package, cpu.cache}].insert(key);
        }
    const bool known = std::all_of(topology.cpus.begin(), topology.cpus.end(),
                                   [](const Cpu &c) { return c.core_known; });
    topology.physical_cores = known ? int(cores.size()) : 0;
    // Preserve stable core order, then add the second SMT lane, etc.
    for (size_t lane = 0;; ++lane) {
        bool added = false;
        for (const auto &core : cores)
            if (lane < core.second.size()) {
                topology.physical_first.push_back(core.second[lane]);
                added = true;
            }
        if (!added)
            break;
    }
    std::set<int> counts;
    if (known)
        for (const auto &cache : caches)
            counts.insert(int(cache.second.size()));
    topology.cache_core_counts.assign(counts.begin(), counts.end());
    return topology;
}
inline std::vector<int> allowedCpus() {
    std::set<int> ids;
#if defined(_OPENMP) && _OPENMP >= 201307
    if (omp_get_proc_bind() != omp_proc_bind_false) {
        const int places = omp_get_num_places();
        for (int place = 0; place < places; ++place) {
            const int count = omp_get_place_num_procs(place);
            if (count <= 0)
                continue;
            std::vector<int> cpus(static_cast<size_t>(count));
            omp_get_place_proc_ids(place, cpus.data());
            for (int id : cpus)
                if (id >= 0)
                    ids.insert(id);
        }
    }
#endif
#ifdef __linux__
    if (ids.empty()) {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (!sched_getaffinity(0, sizeof(allowed), &allowed))
            for (int id = 0; id < CPU_SETSIZE; ++id)
                if (CPU_ISSET(id, &allowed))
                    ids.insert(id);
    }
    if (ids.empty()) {
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line))
            if (line.rfind("Cpus_allowed_list:", 0) == 0) {
                const auto first = line.find_first_of("0123456789");
                if (first != std::string::npos) {
                    auto cpus = parseList(line.substr(first));
                    ids.insert(cpus.begin(), cpus.end());
                }
                break;
            }
    }
#endif
    if (ids.empty()) {
        const unsigned count = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned id = 0; id < count; ++id)
            ids.insert(int(id));
    }
    return {ids.begin(), ids.end()};
}
inline Topology discover() {
    std::vector<Cpu> cpus;
    for (int id : allowedCpus()) {
        Cpu cpu;
        cpu.id = id;
        cpu.core = id;
#ifdef __linux__
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(id);
        cpu.package = readInt(base + "/topology/physical_package_id", 0);
        cpu.die = readInt(base + "/topology/die_id", 0);
        const int core = readInt(base + "/topology/core_id", -1);
        cpu.core_known = core >= 0;
        cpu.core = core >= 0 ? core : id;
        cpu.kind = readInt(base + "/topology/core_type", 0);
        int last = 0;
        for (int index = 0; index < 16; ++index) {
            const auto cache = base + "/cache/index" + std::to_string(index);
            const int level = readInt(cache + "/level", 0);
            const auto type = readText(cache + "/type");
            if (level > last && (type == "Unified" || type == "Data")) {
                const auto shared = readText(cache + "/shared_cpu_list");
                if (!shared.empty()) {
                    cpu.cache = shared;
                    last = level;
                }
            }
        }
#endif
        cpus.push_back(std::move(cpu));
    }
    return describe(std::move(cpus));
}
inline std::vector<int> workerCounts(const Topology &topology, int maximum, bool ordered = false) {
    if (ordered)
        return {1};
    maximum = std::max(1, maximum);
    if (!topology.cpus.empty())
        maximum = std::min(maximum, int(topology.cpus.size()));
    std::set<int> counts{1, maximum};
    for (int n = 2; n < maximum;) {
        counts.insert(n);
        if (n > maximum / 2)
            break;
        n *= 2;
    }
    if (topology.physical_cores > 0 && topology.physical_cores <= maximum)
        counts.insert(topology.physical_cores);
    for (int n : topology.cache_core_counts)
        if (n > 0 && n <= maximum)
            counts.insert(n);
    // Also measure a partial physical team: the cache-friendly alternative to
    // waking all cores for medium work (e.g. 3/6/12 on a six-core SMT CPU).
    if (topology.physical_cores > 2 && topology.physical_cores / 2 <= maximum)
        counts.insert(topology.physical_cores / 2);
    return {counts.begin(), counts.end()};
}
}
