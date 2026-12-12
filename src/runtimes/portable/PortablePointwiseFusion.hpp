#pragma once
#include "runtimes/GpuPointwiseFusion.hpp"
#include "PortableDevice.hpp"
#include "PortableWorkBudget.hpp"
#include "PointwiseFusionIds.hpp"
#include <mutex>

namespace Mimir::GpuFusion {
class PortableExecutor {
    std::unique_ptr<PortableStaging::Device> device;
    std::mutex mutex;

  public:
    bool run(Program &program, const char *backend, int index) {
        if (!program.n)
            return true;
        std::lock_guard<std::mutex> lock(mutex);
        if (!device)
            device = PortableStaging::createDevice(backend, index);
        if (!device)
            return false;
        const auto &p = program;
        const int blocks = (p.n + 255) / 256;
        std::vector<int> args =
            p.backward
                ? std::vector<int>{backward_kernel_id, 256,      blocks, p.input, p.snapshots,
                                   p.operations,       p.output, p.n,    p.stages}
                : std::vector<int>{forward_kernel_id, 256, blocks,   p.input,      p.operations,
                                   p.output,          p.n, p.stages, int(p.retain)};
        if (!PortableStaging::parallelDispatchFits(p.memory.size(), args))
            return false;
        std::vector<std::vector<int>> commands;
        for (size_t stage = 0; stage < p.preparations.size(); ++stage) {
            const auto preparation = p.preparations[stage];
            const int id = p.producer_kind == 22 ? fusion_norm_statistics_id
                           : stage == 0          ? fusion_attention_project_id
                           : stage == 1          ? fusion_attention_probabilities_id
                                                 : fusion_attention_context_id;
            std::vector<int> command{id,
                                     256,
                                     (preparation.first + 255) / 256,
                                     p.input,
                                     p.operations,
                                     p.stages,
                                     preparation.first,
                                     preparation.second};
            if (!PortableStaging::parallelDispatchFits(p.memory.size(), command))
                return false;
            commands.push_back(std::move(command));
        }
        commands.push_back(std::move(args));
        return device->runBatch(program.memory, commands, {{size_t(p.output), p.output_count}});
    }
};
}
