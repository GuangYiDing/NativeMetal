// SPDX-License-Identifier: BSD-2-Clause-Patent
// Pure inline-commit offload ceiling resolver (shared with tests/nm_commit_offload_test.cpp).
// Uses explicit presence booleans so BOTH `0` (always offload) and `UINT32_MAX` (always inline)
// are honored without sentinel collision on Gen8 or Gen7.
#pragma once

#include <stdbool.h>
#include <stdint.h>

static inline uint32_t nm_resolve_commit_offload_ops(
    bool gen8,
    bool pureCompute,
    bool hasEnvOps,
    uint32_t envOps,
    bool hasEnvCompute,
    uint32_t envCompute,
    bool hasBootOps,
    uint32_t bootOps) {
    if (pureCompute && hasEnvCompute) return envCompute;
    if (hasEnvOps && (!pureCompute || gen8)) return envOps;
    if (hasBootOps) return bootOps;
    return gen8 ? 16u : (pureCompute ? 128u : 0u);
}
