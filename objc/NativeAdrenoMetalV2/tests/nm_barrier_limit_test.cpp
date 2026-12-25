// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host test of nm_barrier_limit.h. Build and run:
//   c++ -std=c++20 -Wall -Wextra tests/nm_barrier_limit_test.cpp -o /tmp/nm_barrier_limit_test && /tmp/nm_barrier_limit_test
#include "../nm_barrier_limit.h"

#include <cstdio>
#include <initializer_list>

static int failures = 0;
static void check(bool ok, const char *what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

int main() {
    check(nm_barrier_thread_limit(6, 64) == 384 && nm_barrier_thread_limit(6, 128) == 768, "waves times lanes");
    check(nm_barrier_thread_limit(2, 64) == 128, "one pair of waves is no more than it holds");
    check(nm_barrier_thread_limit(16, 64) == 1024 && nm_barrier_thread_limit(32, 128) == 1024, "never more than 1024");
    check(nm_barrier_thread_limit(0, 64) == 256, "an unknown number of waves");
    check(nm_barrier_thread_limit(UINT32_MAX, 128) == 1024, "no overflow");

    check(nm_threadgroup_fits(32, 12, 1, 384) && !nm_threadgroup_fits(32, 13, 1, 384), "12 rows of 32 threads, not 13");
    check(nm_threadgroup_fits(384, 1, 1, 384) && !nm_threadgroup_fits(385, 1, 1, 384), "one long row");
    check(!nm_threadgroup_fits(1, 1, 385, 384), "one deep column");
    check(nm_threadgroup_fits(0, 5000, 1, 384), "an empty threadgroup starts nothing");
    const uint64_t big = uint64_t(1) << 32;
    check(!nm_threadgroup_fits(big, big, 1, 384) && !nm_threadgroup_fits(1, big, big, 384), "2^64 threads are not 0");
    check(!nm_threadgroup_fits(UINT64_MAX, UINT64_MAX, UINT64_MAX, 1024), "the largest numbers");
    for (uint64_t limit : {1ull, 64ull, 100ull, 1024ull})
        for (uint64_t w = 0; w < 40; ++w) for (uint64_t h = 0; h < 40; ++h) for (uint64_t d = 0; d < 40; ++d)
            check(nm_threadgroup_fits(w, h, d, limit) == (w * h * d <= limit), "as the product where that cannot overflow");

    // dispatchThreads: with a grid smaller than the threadgroup starts as many threads as the grid has.
    check(nm_threadgroup_side(1024, 100) == 100 && nm_threadgroup_side(64, 100) == 64, "the smaller of the two");
    check(nm_threadgroup_side(1024, 0) == 1024, "a grid in threadgroups");

    if (failures) return std::fprintf(stderr, "nm_barrier_limit_test: %d failures\n", failures), 1;
    std::printf("nm_barrier_limit_test: PASS\n");
    return 0;
}
