// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host test of nm_gpu_times.h with a made-up GPU whose counter lies anywhere on the host's clock. Build and run:
//   c++ -std=c++20 -Wall -Wextra tests/nm_gpu_times_test.cpp -o /tmp/nm_gpu_times_test && /tmp/nm_gpu_times_test
#include "../nm_gpu_times.h"

#include <cmath>
#include <cstdio>
#include <initializer_list>

static int failures = 0;
static void check(bool ok, const char *what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

struct Gpu {
    double distance;  // host minus counter, seconds
    uint64_t count(double host) const { return (uint64_t)std::llround((host - distance) * kNmGpuCounterHz); }
};

int main() {
    // Handed over, waits for the GPU, runs, is noticed a little later: the start and the end come out right.
    for (double distance : {-7000.25, 0.0, 12.5}) {
        const Gpu gpu{distance};
        NmGpuClock clock{};
        double now = 5000.0, start = 0, end = 0, last = 0;
        for (int i = 0; i < 200; ++i) {
            const double wait = (i % 7 == 0) ? 0.00005 : 0.003 + 0.001 * (i % 5), run = 0.002 + 0.0005 * (i % 9);
            const double notice = (i % 5 == 0) ? 0.00004 : 0.0009;
            const double from = now + wait, to = from + run;
            check(nm_gpu_clock_place(&clock, now, to + notice, gpu.count(from), gpu.count(to), &start, &end), "taken");
            check(std::fabs((end - start) - run) < 2e-7, "the length is the GPU's");
            check(start >= now - 1e-9 && end <= to + notice && start <= end, "inside what the host saw");
            check(start >= last, "after the one before it");
            last = end;
            if (i >= 8) check(std::fabs(start - from) < 6e-5 && std::fabs(end - to) < 6e-5, "start and end to 60 us");
            now = to + notice + 0.001;
        }
        check(clock.lo <= distance + 1e-7 && clock.hi >= distance - 1e-7, "the true distance is between the bounds");
    }

    // Two command buffers handed over together: the second begins when the first ends, not when it was handed over.
    {
        const Gpu gpu{100.0};
        NmGpuClock clock{};
        double s0, e0, s1, e1;
        nm_gpu_clock_place(&clock, 200.0, 200.00505, gpu.count(200.00005), gpu.count(200.005), &s0, &e0);
        nm_gpu_clock_place(&clock, 200.0, 200.00805, gpu.count(200.005), gpu.count(200.008), &s1, &e1);
        check(std::fabs(s1 - e0) < 1e-4 && std::fabs((e1 - s1) - 0.003) < 1e-6, "waiting is not running");
    }

    // Twenty handed over together, 10 us each, while the bounds are still wide: in order, none over another.
    {
        const Gpu gpu{-3.0};
        NmGpuClock clock{};
        double last = 0, s, e;
        for (int i = 0; i < 20; ++i) {
            const double from = 50.004 + i * 1e-5, to = from + 1e-5, before = 50.0 + i * 1.9e-4;
            check(nm_gpu_clock_place(&clock, before, 50.006 - i * 5e-5, gpu.count(from), gpu.count(to), &s, &e), "taken");
            check(s >= last - 1e-9 && e >= s, "not backwards while the bounds are wide");
            last = e;
        }
    }

    // The host's clock stood still for an hour: the next command buffer does not fit, and the search starts again.
    {
        NmGpuClock clock{};
        double s, e;
        Gpu gpu{100.0};
        nm_gpu_clock_place(&clock, 200.0, 200.0021, gpu.count(200.0001), gpu.count(200.002), &s, &e);
        gpu.distance -= 3600.0;
        check(nm_gpu_clock_place(&clock, 201.0, 201.0021, gpu.count(201.0001), gpu.count(201.002), &s, &e), "taken after a sleep");
        check(std::fabs(s - 201.0001) < 1.1e-4 && std::fabs((e - s) - 0.0019) < 1e-6, "right after a sleep");
        check(clock.hi < 100.0 - 3599.0, "the old distance is forgotten");
    }

    // Counts that cannot be of this command buffer change nothing.
    NmGpuClock clock{1.0, 2.0, true};
    double s = -1, e = -1;
    check(!nm_gpu_clock_place(&clock, 10.0, 10.1, 0, 100, &s, &e), "never written");
    check(!nm_gpu_clock_place(&clock, 10.0, 10.1, 100, 99, &s, &e), "ends before it begins");
    check(!nm_gpu_clock_place(&clock, 10.0, 10.1, 1, 19200000, &s, &e), "longer than the host waited");
    check(clock.lo == 1.0 && clock.hi == 2.0 && s == -1 && e == -1, "nothing changed");

    if (failures) return std::fprintf(stderr, "nm_gpu_times_test: %d failures\n", failures), 1;
    std::printf("nm_gpu_times_test: PASS\n");
    return 0;
}
