// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// One reader for the boot-line off-words of the compiler library. A word is whole-word matched
// in kern.bootargs (a named sysctl, never a full dump), as nm_air_a840_imm_preamble_enabled does; the env name turns
// the same switch off for one process. Both are read once per process by the caller (function-local static).
#ifndef NM_AIR_WORDS_HPP
#define NM_AIR_WORDS_HPP

#include <cstdlib>
#include <cstring>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace nm_air_words {

// True when `off_word` (for example "nm-ro-prune=0") is on the boot line as a whole word, or `env` is "1".
inline bool off([[maybe_unused]] const char *off_word, const char *env) {
#if defined(__APPLE__)
    char args[2048];
    size_t len = sizeof(args) - 1;
    if (sysctlbyname("kern.bootargs", args, &len, nullptr, 0) == 0) {
        args[(len < sizeof(args)) ? len : (sizeof(args) - 1)] = '\0';
        const size_t wordLen = std::strlen(off_word);
        for (const char *w = std::strstr(args, off_word); w; w = std::strstr(w + 1, off_word)) {
            const bool startsWord = (w == args) || (w[-1] == ' ');
            const char after = w[wordLen];
            if (startsWord && (after == '\0' || after == ' ')) return true;
        }
    }
#endif
    const char *e = env ? std::getenv(env) : nullptr;
    return e && e[0] == '1';
}

} // namespace nm_air_words

// What the effects framework behind Weather's sky needs of the compiler (air_to_nir.cpp): the vertex amplification inputs,
// a null test of a buffer in a drawing stage, an atomic compare-and-exchange that takes its expected value by address.
// Method: UniXNU/NativeMetal pull request 81, 89b22a0 (BSD-2-Clause-Patent). Off, such a shader is refused as before; the
// compiler revision then carries "+novfx", so the cache never hands out one compiled with it. Read once per process.
inline bool nm_air_vfx_off() {
    static const bool v = nm_air_words::off("nm-vfx=0", "NATIVE_METAL_DISABLE_VFX");
    return v;
}

// read-only pruning of never-written device buffer arguments (air_to_nir.cpp). Read once per process.
inline bool nm_air_ro_prune_off() {
    static const bool v = nm_air_words::off("nm-ro-prune=0", "NATIVE_METAL_DISABLE_RO_PRUNE");
    return v;
}

#endif
