// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// The bindless safety word as the AIR compiler sees it. NATIVE_METAL_BINDLESS_SAFE=1 (boot word nm-bindless-safe=1,
// bridged to this env var by the ObjC runtime at dylib load), read once per process. Off, every compile is the compile of
// before: same NIR, same cache revision.
#ifndef AIR_TO_NIR_BINDLESS_SAFE_H
#define AIR_TO_NIR_BINDLESS_SAFE_H

#include <cstdlib>

namespace nm_air {
inline bool bindless_safe_on() {
    static const bool on = []() {
        const char *e = std::getenv("NATIVE_METAL_BINDLESS_SAFE");
        return e && e[0] == '1';
    }();
    return on;
}
// Gen8: whether shaders check the number of a texture or sampler that they read from memory. NM_AIR_HEAP_CHECKS=0: no.
inline bool heap_checks_on() {
    static const bool on = []() {
        const char *e = std::getenv("NM_AIR_HEAP_CHECKS");
        return bindless_safe_on() || !(e && e[0] == '0');
    }();
    return on;
}
} // namespace nm_air

#endif
