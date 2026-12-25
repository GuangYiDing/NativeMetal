// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host test of the rule who waits for the GPU after an IOSurface write (nm_surface_sync.h). That the wait happens, and only after
// such a write, is tested in nmv2_objc_runtime_test.mm (test_wait_until_scheduled_covers_iosurface_writes).
#include <cstdio>

#include "../nm_surface_sync.h"

int main() {
    const struct {
        const char *process;
        bool on;
        bool kernelLockWaits;
        NmSurfaceWait want;
    } cases[] = {
        {"WindowServer", true, false, NM_SURFACE_WAIT_NONE},
        {"com.apple.WebKit.GPU", true, false, NM_SURFACE_WAIT_BEFORE_SCHEDULED},
        {"com.apple.WebKit.WebContent", true, false, NM_SURFACE_WAIT_BEFORE_SCHEDULED},
        {"com.apple.WebKit.GPU", false, false, NM_SURFACE_WAIT_NONE},
        {"com.apple.WebKitLegacy", true, false, NM_SURFACE_WAIT_IN_WAIT_UNTIL_SCHEDULED},
        {"Safari", true, false, NM_SURFACE_WAIT_IN_WAIT_UNTIL_SCHEDULED},
        {"replayd", true, false, NM_SURFACE_WAIT_IN_WAIT_UNTIL_SCHEDULED},
        {nullptr, true, false, NM_SURFACE_WAIT_IN_WAIT_UNTIL_SCHEDULED},
        {"Safari", false, false, NM_SURFACE_WAIT_NONE},
        // the kernel's IOSurfaceLock waits by itself
        {"Safari", true, true, NM_SURFACE_WAIT_NONE},
        {nullptr, true, true, NM_SURFACE_WAIT_NONE},
        {"WindowServer", true, true, NM_SURFACE_WAIT_NONE},
        {"com.apple.WebKit.GPU", true, true, NM_SURFACE_WAIT_BEFORE_SCHEDULED},
        {"com.apple.WebKit.GPU", false, true, NM_SURFACE_WAIT_NONE},
    };
    int fail = 0;
    for (const auto &c : cases) {
        const NmSurfaceWait got = nm_surface_wait_rule(c.process, c.on, c.kernelLockWaits);
        if (got == c.want) continue;
        std::fprintf(stderr, "FAIL: %s, %s, kernel %s: rule %d, want %d\n", c.process ? c.process : "(no name)", c.on ? "on" : "off",
                     c.kernelLockWaits ? "waits" : "does not", got, c.want);
        ++fail;
    }
    if (fail == 0) std::printf("PASS: IOSurface write rule, %zu cases\n", sizeof(cases) / sizeof(cases[0]));
    return fail != 0;
}
