// SPDX-License-Identifier: BSD-2-Clause-Patent
// Who waits for the GPU after a command buffer wrote an IOSurface.
//
// Metal lets a caller read an IOSurface once the command buffer that wrote it is scheduled: Apple's IOSurface lock waits for the
// GPU. Where the kernel's lock does not, the driver has to. In an ordinary process -waitUntilScheduled waits, as the
// metal2vulkan front end of UniXNU does (drivers/AdrenoMetal NativeBridgeMetalFrontend.mm, "3D-5"). WebKit's processes pass on the
// surfaces they drew into without that call, as soon as the drawing is committed; there the buffer is finished before it reports
// scheduled. WindowServer is left alone: its captures have a rule of their own (nm_ws_capture_skip.h), and its frames must not wait.
//
// A kernel that sets NM_ABI_SURFACE_LOCK_WAITS (abi.rs SURFACE_LOCK_WAITS) waits in the lock, and other programs' GPU work comes
// after ours on the one ring: nothing is left to do for an ordinary process. It matters because Core Animation calls
// -waitUntilScheduled for every frame a view draws: on the Adreno 829 a scrolling text went from 119 to 85 frames/s with the wait.
// WebKit keeps its wait: it was needed there for a reason that was not the lock alone (half white pages).
// Method of github.com/Weverses/NativeMetal-A829, commit 8828831 (MIT). Pure functions, shared by the front end and its host test.
#ifndef NM_SURFACE_SYNC_H
#define NM_SURFACE_SYNC_H

#include <stdint.h>
#include <string.h>

#define NM_ABI_SURFACE_LOCK_WAITS (1u << 24)

enum NmSurfaceWait : uint8_t {
    NM_SURFACE_WAIT_NONE = 0,
    NM_SURFACE_WAIT_IN_WAIT_UNTIL_SCHEDULED = 1,  // -waitUntilScheduled returns when the GPU is done
    NM_SURFACE_WAIT_BEFORE_SCHEDULED = 2,         // the buffer reports scheduled when the GPU is done
};

static inline NmSurfaceWait nm_surface_wait_rule(const char *process, bool on, bool kernelLockWaits) {
    if (!on) return NM_SURFACE_WAIT_NONE;
    if (process != nullptr && strcmp(process, "WindowServer") == 0) return NM_SURFACE_WAIT_NONE;
    if (process != nullptr && strncmp(process, "com.apple.WebKit.", 17) == 0) return NM_SURFACE_WAIT_BEFORE_SCHEDULED;
    return kernelLockWaits ? NM_SURFACE_WAIT_NONE : NM_SURFACE_WAIT_IN_WAIT_UNTIL_SCHEDULED;
}

#endif  // NM_SURFACE_SYNC_H
