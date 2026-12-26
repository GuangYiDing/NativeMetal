// SPDX-License-Identifier: MIT
// Which programs get ray tracing. Nobody does by default: a program that hears YES may use all of it, and parts are missing.
#pragma once

#include <cstring>

// Programs that get it without asking, by the name of their executable. Empty: each has to be tried first.
static constexpr const char *kNmRayPrograms[] = {nullptr};

// `environment`: NATIVE_METAL_RAYTRACING, 0 or 1 decides for one process. `bootargs`: the boot word nm-rt=<name>,<name> decides for the
// programs with these names, to try one that the Finder starts.
static inline bool nm_ray_switch(const char *environment, const char *program, const char *bootargs) {
    if (environment && (environment[0] == '0' || environment[0] == '1')) return environment[0] == '1';
    if (!program || !*program) return false;
    for (const char *listed : kNmRayPrograms) if (listed && !strcmp(listed, program)) return true;
    static constexpr char kWord[] = "nm-rt=";
    const size_t length = strlen(program);
    for (const char *w = bootargs ? strstr(bootargs, kWord) : nullptr; w; w = strstr(w + 1, kWord)) {
        if (w != bootargs && w[-1] != ' ') continue;
        for (const char *name = w + sizeof(kWord) - 1;; ++name) {
            const size_t size = strcspn(name, ", ");
            if (size == length && !memcmp(name, program, size)) return true;
            name += size;
            if (*name != ',') break;
        }
    }
    return false;
}
