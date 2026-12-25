// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// Function names of every length a metallib can hold come back whole from nm_air_metallib_list_functions, and the
// function is found by that name. Core Image joins the names of the filters it fuses into one (287, 365 and 441 bytes
// were seen) and asks for the function by the whole name; the table kept 255 bytes before.
// Needs no Mesa: link mtlb_parser.cpp, bitcode_reader.cpp, air_metadata.cpp, air_to_nir_cabi.cpp and air_cache.cpp.
#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/air_to_nir.hpp"
#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/mtlb_parser.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef NM_AIR_HAS_MESA
// nm_air_compile's back end lives in the files that need Mesa. No test here compiles a shader.
namespace nm::air {
LoweringResult compile_air_entry_to_ir3(void *, uint32_t, const AirModule &, const AirEntryPointMeta &,
                                        const LoweringOptions &, void *) {
    return {};
}
} // namespace nm::air
#endif

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const char *what, size_t n) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s (%zu)\n", what, n);
    }
}

void put(std::vector<uint8_t> &v, uint64_t x, int bytes) {
    for (int i = 0; i < bytes; ++i) v.push_back(static_cast<uint8_t>(x >> (8 * i)));
}

struct Fn {
    std::string name;
    uint32_t stage;
};

// One bitcode module (the magic and a few bytes; nothing here parses its contents) shared by all functions.
std::vector<uint8_t> make_metallib(const std::vector<Fn> &fns, uint8_t sha[32]) {
    std::vector<uint8_t> mod = {'B', 'C', 0xC0, 0xDE};
    for (uint8_t i = 0; i < 12; ++i) mod.push_back(static_cast<uint8_t>(0x40u + i));
    nm::air::sha256_bytes(mod.data(), mod.size(), sha);

    std::vector<uint8_t> list;
    for (const Fn &f : fns) {
        std::vector<uint8_t> rec;
        auto tag = [&](const char *t, const void *p, size_t len) {
            rec.insert(rec.end(), t, t + 4);
            put(rec, len, 2);
            const auto *b = static_cast<const uint8_t *>(p);
            rec.insert(rec.end(), b, b + len);
        };
        const uint8_t type = static_cast<uint8_t>(f.stage);
        const uint8_t offt[24] = {};
        std::vector<uint8_t> mdsz;
        put(mdsz, mod.size(), 8);
        tag("NAME", f.name.c_str(), f.name.size() + 1u);
        tag("TYPE", &type, 1);
        tag("HASH", sha, 32);
        tag("OFFT", offt, sizeof(offt));
        tag("MDSZ", mdsz.data(), 8);
        rec.insert(rec.end(), {'E', 'N', 'D', 'T'});
        put(list, rec.size() + 4u, 4);
        list.insert(list.end(), rec.begin(), rec.end());
    }

    std::vector<uint8_t> lib = {'M', 'T', 'L', 'B'};
    put(lib, 0x8001, 2);
    put(lib, 2, 2);
    put(lib, 7, 2);
    put(lib, 0x8100, 2);
    put(lib, 26, 2);
    put(lib, 0, 2);
    const uint64_t bc = 88u + 4u + list.size();
    put(lib, bc + mod.size(), 8);
    put(lib, 88, 8);
    put(lib, list.size(), 8);
    for (int i = 0; i < 4; ++i) put(lib, 0, 8);
    put(lib, bc, 8);
    put(lib, mod.size(), 8);
    put(lib, fns.size(), 4);
    lib.insert(lib.end(), list.begin(), list.end());
    lib.insert(lib.end(), mod.begin(), mod.end());
    return lib;
}

} // namespace

int main() {
    // The kind of name Core Image builds, then lengths around the old limit and up to the most a name tag can hold
    // (a 16-bit length that counts the closing NUL).
    std::string fused = "ci_affine_clamp_to_alpha_premul_linear_to_srgb_unpremul_linearDodgeBlendMode";
    while (fused.size() < 287u) fused += "_innerGorS";
    fused.resize(287u);
    std::vector<Fn> fns = {{fused, NM_AIR_STAGE_COMPUTE}, {"f", NM_AIR_STAGE_VERTEX}};
    for (size_t n : {2u, 254u, 255u, 256u, 257u, 365u, 441u, 511u, 512u, 1024u, 4096u, 65534u}) {
        std::string s = "n" + std::to_string(n) + "_";
        s.resize(n, 'x');
        fns.push_back({s, n % 2u ? NM_AIR_STAGE_FRAGMENT : NM_AIR_STAGE_COMPUTE});
    }
    // Two names that differ only after byte 255: the cut table filed both under one name.
    fns.push_back({std::string(255u, 'p') + "_left", NM_AIR_STAGE_VERTEX});
    fns.push_back({std::string(255u, 'p') + "_right", NM_AIR_STAGE_FRAGMENT});

    uint8_t sha[32];
    const std::vector<uint8_t> lib = make_metallib(fns, sha);

    NmAirFunctionDesc *got = nullptr;
    uint32_t count = 0;
    const NmAirStatus st = nm_air_metallib_list_functions(lib.data(), lib.size(), 1, &got, &count);
    check(st == NM_AIR_OK && got && count == fns.size(), "the library is listed", count);
    if (st != NM_AIR_OK || !got || count != fns.size()) return 1;

    nm::air::MtlbArchive arc;
    std::string err;
    check(nm::air::parse_mtlb(lib.data(), lib.size(), true, arc, err), "the library parses", 0);
    NmAirCacheKey prev{};
    for (size_t i = 0; i < fns.size(); ++i) {
        const size_t n = fns[i].name.size();
        check(fns[i].name == got[i].name, "the name comes back whole", n);
        check(got[i].stage == fns[i].stage && got[i].bitcode_size == 16u && std::memcmp(got[i].sha256, sha, 32) == 0,
              "stage, size and hash stay with their name", n);
        const nm::air::MtlbFunctionEntry *fe = arc.find_function(got[i].name);
        check(fe != nullptr && fe->name == fns[i].name && fe->type == fns[i].stage, "the compiler finds it by that name", n);
        NmAirFuncConstInfo *fcs = nullptr;
        uint32_t fcCount = 0;
        const NmAirStatus fst =
            nm_air_metallib_list_function_constants(lib.data(), lib.size(), got[i].name, &fcs, &fcCount);
        check(fst != NM_AIR_ERR_FUNCTION_NOT_FOUND, "the constants query finds it by that name", n);
        nm_air_metallib_free_function_constants(fcs);
        NmAirCompileRequest req{};
        req.metallib_bytes = lib.data();
        req.metallib_size = lib.size();
        req.function_name = got[i].name;
        NmAirCacheKey key{};
        check(nm_air_cache_compute_key(0x44050a31u, &req, &key) == NM_AIR_OK, "the disk cache takes the name", n);
        check(i == 0 || std::memcmp(key.bytes, prev.bytes, sizeof(key.bytes)) != 0, "each name has its own cache key", n);
        prev = key;
    }
    nm_air_metallib_free_functions(got);   // ASan: one free releases the names too
    nm_air_metallib_free_functions(nullptr);

    std::printf("%s: AIR function names: %d checks, %d failed (%zu functions, longest name %zu bytes)\n",
                g_fails ? "FAIL" : "PASS", g_checks, g_fails, fns.size(), size_t{65534});
    return g_fails ? 1 : 0;
}
