// SPDX-License-Identifier: BSD-2-Clause-Patent
// How many threads a threadgroup may have when its kernel has a barrier. All its waves have to be on the GPU at once, or those
// that are there wait for ever for those that find no place. Pure functions, shared by the front end and its host test.
#ifndef NM_BARRIER_LIMIT_H
#define NM_BARRIER_LIMIT_H

#include <stdint.h>

static constexpr uint64_t kNmMaxThreadsPerThreadgroup = 1024u;

// `waves` fit at once (the compiler counts only whole pairs, as the GPU starts them), each with `lanes` threads.
// Without a count the answer is a careful 256.
static inline uint64_t nm_barrier_thread_limit(uint32_t waves, uint32_t lanes) {
    if (waves == 0u) return 256u;
    const uint64_t threads = (uint64_t)waves * lanes;
    return threads < kNmMaxThreadsPerThreadgroup ? threads : kNmMaxThreadsPerThreadgroup;
}

// A side of the threadgroup is no longer than the grid's when the grid is given in threads; `grid` is 0 when it is not.
static inline uint64_t nm_threadgroup_side(uint64_t threadgroup, uint64_t grid) {
    return grid != 0u && grid < threadgroup ? grid : threadgroup;
}

// width * height * depth <= limit, whatever the numbers are.
static inline bool nm_threadgroup_fits(uint64_t width, uint64_t height, uint64_t depth, uint64_t limit) {
    if (width == 0u || height == 0u || depth == 0u) return true;
    return width <= limit && height <= limit / width && depth <= limit / width / height;
}

#endif  // NM_BARRIER_LIMIT_H
