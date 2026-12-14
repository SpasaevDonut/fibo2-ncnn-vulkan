#pragma once

#include <string>
#include <vector>

namespace fibo2 {

enum class SchedulerType {
    Simple, // ModelSamplingFlux(shift) + simple_scheduler (default in official Fibo 2.0 workflows)
    Flux2,  // Flux2Scheduler with empirical mu shift
};

SchedulerType parse_scheduler_type(const std::string& name);

// Compute sigma schedule (length = steps + 1, ending at 0.0).
// Matches ComfyUI's ModelSamplingFlux(shift=1.15) + simple_scheduler or Flux2Scheduler.
std::vector<float> compute_sigmas(SchedulerType type, int steps, float shift, int width, int height);

} // namespace fibo2
