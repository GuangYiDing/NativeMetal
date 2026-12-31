// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <cassert>
#include <cstdio>
#include "../nm_commit_offload.h"

int main() {
    // 1. Built-in defaults when neither env nor boot-arg is set:
    assert(nm_resolve_commit_offload_ops(true, false, false, 0u, false, 0u, false, 0u) == 16u);
    assert(nm_resolve_commit_offload_ops(true, true, false, 0u, false, 0u, false, 0u) == 16u);
    assert(nm_resolve_commit_offload_ops(false, false, false, 0u, false, 0u, false, 0u) == 0u);
    assert(nm_resolve_commit_offload_ops(false, true, false, 0u, false, 0u, false, 0u) == 128u);

    // 2. Fail-before-Fix regression: `nm-commit-offload=0` on Gen8 MUST return 0 (not fall back to 16!).
    assert(nm_resolve_commit_offload_ops(true, false, false, 0u, false, 0u, true, 0u) == 0u);
    assert(nm_resolve_commit_offload_ops(true, true, false, 0u, false, 0u, true, 0u) == 0u);
    assert(nm_resolve_commit_offload_ops(false, true, false, 0u, false, 0u, true, 0u) == 0u);

    // 3. Cold-Diff OPEN-2 regression: explicit UINT32_MAX (e.g. `nm-commit-offload=4294967295` or clamped overflow)
    //    MUST NOT collide with an absent sentinel and MUST return UINT32_MAX (always inline):
    assert(nm_resolve_commit_offload_ops(true, false, false, 0u, false, 0u, true, UINT32_MAX) == UINT32_MAX);
    assert(nm_resolve_commit_offload_ops(false, false, false, 0u, false, 0u, true, UINT32_MAX) == UINT32_MAX);
    assert(nm_resolve_commit_offload_ops(true, false, true, UINT32_MAX, false, 0u, false, 0u) == UINT32_MAX);
    assert(nm_resolve_commit_offload_ops(true, true, false, 0u, true, UINT32_MAX, false, 0u) == UINT32_MAX);

    // 4. Non-zero boot-arg override works on both Gen8 and Gen7:
    assert(nm_resolve_commit_offload_ops(true, false, false, 0u, false, 0u, true, 4u) == 4u);
    assert(nm_resolve_commit_offload_ops(false, false, false, 0u, false, 0u, true, 8u) == 8u);

    // 5. Environment overrides take precedence over boot-arg (including env=0):
    assert(nm_resolve_commit_offload_ops(true, false, true, 0u, false, 0u, true, 32u) == 0u);
    assert(nm_resolve_commit_offload_ops(true, true, true, 0u, false, 0u, true, 32u) == 0u);
    assert(nm_resolve_commit_offload_ops(true, true, true, 8u, true, 0u, true, 32u) == 0u);
    assert(nm_resolve_commit_offload_ops(false, true, true, 8u, false, 0u, true, 32u) == 32u); // Gen7 pureCompute ignores envOps
    assert(nm_resolve_commit_offload_ops(false, true, true, 8u, true, 64u, true, 32u) == 64u);

    std::puts("nm_commit_offload_test: OK");
    return 0;
}
