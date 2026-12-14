#include "scheduler.h"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace fibo2 {

namespace {

double flux_time_shift(double mu, double sigma, double t) {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    const double emu = std::exp(mu);
    return emu / (emu + std::pow(1.0 / t - 1.0, sigma));
}

double compute_empirical_mu(int image_seq_len, int num_steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333;
    const double a2 = 0.00016927, b2 = 0.45666666;
    if (image_seq_len > 4300)
        return a2 * image_seq_len + b2;
    const double m_200 = a2 * image_seq_len + b2;
    const double m_10 = a1 * image_seq_len + b1;
    const double a = (m_200 - m_10) / 190.0;
    const double b = m_200 - 200.0 * a;
    return a * num_steps + b;
}

} // namespace

SchedulerType parse_scheduler_type(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (unsigned char c : name) lower.push_back((char)std::tolower(c));
    if (lower == "flux2" || lower == "flux")
        return SchedulerType::Flux2;
    return SchedulerType::Simple;
}

std::vector<float> compute_sigmas(SchedulerType type, int steps, float shift, int width, int height) {
    steps = std::max(1, steps);
    std::vector<float> sigmas;
    sigmas.reserve((size_t)steps + 1);

    if (type == SchedulerType::Flux2) {
        const int seq_len = (int)std::lround((double)width * (double)height / 256.0);
        const double mu = compute_empirical_mu(seq_len, steps);
        for (int i = 0; i <= steps; i++) {
            const double t = 1.0 - (double)i / (double)steps;
            sigmas.push_back((float)flux_time_shift(mu, 1.0, t));
        }
        sigmas.back() = 0.0f;
        return sigmas;
    }

    // ComfyUI ModelSamplingFlux(shift, timesteps=10000) + simple_scheduler(steps)
    constexpr int kTimesteps = 10000;
    std::vector<float> table(kTimesteps);
    for (int i = 0; i < kTimesteps; i++) {
        const double t = (double)(i + 1) / (double)kTimesteps;
        table[i] = (float)flux_time_shift((double)shift, 1.0, t);
    }
    const double ss = (double)kTimesteps / (double)steps;
    for (int x = 0; x < steps; x++) {
        int idx = kTimesteps - 1 - (int)(x * ss);
        idx = std::max(0, std::min(kTimesteps - 1, idx));
        sigmas.push_back(table[idx]);
    }
    sigmas.push_back(0.0f);
    return sigmas;
}

} // namespace fibo2
