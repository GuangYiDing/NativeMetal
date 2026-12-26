// SPDX-License-Identifier: BSD-2-Clause-Patent
// Part of tools/compare-bundles: bundle_shaders <library of a bundle> <file with a Metal library>...
// Compiles every function of the Metal libraries with the compiler inside the bundle, for the Adreno 829, and prints one line for each: file,
// function, stage, size and hash of the machine code, or the refusal. No GPU is used and nothing is written.
#include "air_to_nir/air_to_nir_cabi.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iterator>
#include <vector>

template <typename F> static F *symbol(void *lib, const char *name) {
    void *p = dlsym(lib, name);
    if (!p) { std::fprintf(stderr, "%s is missing in this bundle\n", name); std::exit(1); }
    return reinterpret_cast<F *>(p);
}

int main(int argc, char **argv) {
    if (argc < 3) return std::fprintf(stderr, "bundle_shaders <library of a bundle> <file with a Metal library>...\n"), 2;
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) return std::fprintf(stderr, "%s\n", dlerror()), 1;
    auto *create = symbol<decltype(nm_air_compiler_create)>(lib, "nm_air_compiler_create");
    auto *list = symbol<decltype(nm_air_metallib_list_functions)>(lib, "nm_air_metallib_list_functions");
    auto *compile = symbol<decltype(nm_air_compile)>(lib, "nm_air_compile");
    auto *release = symbol<decltype(nm_air_shader_free)>(lib, "nm_air_shader_free");
    NmAirCompiler *c = nullptr;
    if (create(NM_AIR_CHIP_ADRENO_829, &c) != NM_AIR_OK) return std::fprintf(stderr, "this bundle has no compiler for the Adreno 829\n"), 1;
    for (int i = 2; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        std::vector<uint8_t> file((std::istreambuf_iterator<char>(f)), {});
        static const char magic[] = "MTLB"; // a file for several platforms has a header in front of its libraries
        const auto start = std::search(file.begin(), file.begin() + std::min<size_t>(file.size(), 4096), magic, magic + 4);
        const char *base = std::strrchr(argv[i], '/'); base = base ? base + 1 : argv[i];
        NmAirFunctionDesc *fn = nullptr; uint32_t n = 0;
        const uint8_t *data = file.data() + (start - file.begin()); const size_t size = file.end() - start;
        if (!size || list(data, size, 0, &fn, &n) != NM_AIR_OK) { std::printf("%s - no Metal library\n", base); continue; }
        for (uint32_t k = 0; k < n; ++k) {
            NmAirCompileRequest req{}; req.metallib_bytes = data; req.metallib_size = size; req.function_name = fn[k].name;
            req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
            NmAirCompiledShader sh{};
            const NmAirStatus st = compile(c, &req, &sh);
            uint64_t h = 0xcbf29ce484222325u; // FNV-1a
            for (size_t b = 0; b < sh.ir3_byte_count; ++b) h = (h ^ sh.ir3_bytes[b]) * 0x100000001b3u;
            if (st == NM_AIR_OK) std::printf("%s %s stage=%u bytes=%zu code=%016llx\n", base, fn[k].name, sh.reflection.stage, sh.ir3_byte_count, (unsigned long long)h);
            else std::printf("%s %s refused %d\n", base, fn[k].name, int(st));
            std::fflush(stdout); // a crash names the function after the last line
            release(&sh);
        }
    }
    return 0;
}
