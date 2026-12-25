// SPDX-License-Identifier: BSD-2-Clause-Patent
// GPUStartTime and GPUEndTime of a command buffer, from the GPU's own counter.
//
// The command stream writes the always-on counter (19.2 MHz) when the work before the command buffer is done and when its own
// is. How that counter lies on the host's clock is not known: nothing reads both at one moment, the counter the kernel reads is
// another one, and the host's clock stands still while the machine sleeps. But every finished command buffer says something: it
// began after it was handed over and ended before its end was seen. That bounds the distance between the clocks from both sides.
// The lower bound is used, the quickest start seen so far: it only rises, so times never go backwards from one command buffer to
// the next, and it is too early by no more than that start took. A command buffer that does not fit (the machine slept, the GPU
// was reset) starts the search again. Lengths never depend on it. Pure functions, shared by the front end and its host test.
#ifndef NM_GPU_TIMES_H
#define NM_GPU_TIMES_H

#include <stdint.h>

static constexpr double kNmGpuCounterHz = 19200000.0;
static constexpr double kNmGpuCounterTick = 1.0 / kNmGpuCounterHz;

struct NmGpuClock {
    double lo, hi;  // host seconds minus counter seconds lies between them
    bool known;
};

// One command buffer: handed over after `before` and seen finished at `after` (host seconds), counter `begin` and `end`. Gives
// where it lay on the host's clock, always within before..after. False: the counts cannot be from this command buffer.
static inline bool nm_gpu_clock_place(NmGpuClock *clock, double before, double after, uint64_t begin, uint64_t end,
                                      double *outStart, double *outEnd) {
    if (begin == 0u || end < begin || after < before) return false;
    const double b = (double)begin * kNmGpuCounterTick, e = (double)end * kNmGpuCounterTick;
    if (e - b > after - before + 2.0 * kNmGpuCounterTick) return false;
    double lo = before - b, hi = after - e;
    if (hi < lo) hi = lo;  // the two ticks allowed above
    if (clock->known && lo <= clock->hi && hi >= clock->lo) {
        if (lo < clock->lo) lo = clock->lo;
        if (hi > clock->hi) hi = clock->hi;
    }
    *clock = NmGpuClock{lo, hi, true};
    const double start = b + lo, stop = e + lo;
    *outEnd = stop < after ? stop : after;
    *outStart = start < *outEnd ? start : *outEnd;
    return true;
}

#endif  // NM_GPU_TIMES_H
