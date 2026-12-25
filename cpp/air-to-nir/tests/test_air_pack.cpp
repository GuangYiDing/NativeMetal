// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// The store and pack side of test_air_pack.py: a small stand-in for the driver, without Mesa. Its build tag
// (-DNM_AIR_BUILD_TAG) is its driver version.
//   store DIR CHIP FIRST COUNT   entries of the programs FIRST ... FIRST + COUNT - 1, as the driver stores them
//   read PACK CHIP FIRST COUNT   asks the pack for them; prints how each request ended
//   info PACK CHIP               what the pack says about itself
#include "program_fixture.hpp"

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc < 4) return 2;
    const uint32_t chip = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 0));
    if (mode == "info") {
        NmAirPackInfo info{};
        const NmAirCacheStatus st = nm_air_cache_pack_info(argv[2], chip, 1, &info);
        std::printf("%s programs=%u bytes=%llu revision=%s\n",
                    st == NM_AIR_CACHE_HIT ? "fits" : st == NM_AIR_CACHE_ERR_MISMATCH ? "other" : st == NM_AIR_CACHE_MISS ? "none" : "broken",
                    info.programs, static_cast<unsigned long long>(info.bytes), info.revision);
        return 0;
    }
    if (argc < 6) return 2;
    const uint32_t first = static_cast<uint32_t>(std::atoi(argv[4])), count = static_cast<uint32_t>(std::atoi(argv[5]));
    uint32_t right = 0u, wrong = 0u, miss = 0u, mismatch = 0u, corrupt = 0u, stored = 0u;
    for (uint32_t n = first; n < first + count; ++n) {
        const Program p(chip, n);
        NmAirCacheKey key{};
        if (nm_air_cache_compute_key(chip, &p.req, &key) != NM_AIR_OK) return 1;
        if (mode == "store") {
            if (nm_air_cache_store_ex(argv[2], &key, &p.shader, &p.req) == NM_AIR_CACHE_STORED) ++stored;
            continue;
        }
        NmAirCompiledShader s{};
        const NmAirCacheStatus st = nm_air_cache_load_pack_ex(argv[2], chip, &key, 1, &s);
        if (st == NM_AIR_CACHE_HIT) {
            const bool same = s.ir3_byte_count == p.ir3.size() && std::memcmp(s.ir3_bytes, p.ir3.data(), p.ir3.size()) == 0 &&
                              s.reflection.binding_count == 1u && std::strcmp(s.reflection.bindings[0].name, p.binding.name) == 0;
            ++(same ? right : wrong);
        } else {
            ++(st == NM_AIR_CACHE_MISS ? miss : st == NM_AIR_CACHE_ERR_MISMATCH ? mismatch : corrupt);
        }
        nm_air_shader_free(&s);
    }
    if (mode == "store") std::printf("stored=%u\n", stored);
    else std::printf("right=%u wrong=%u miss=%u mismatch=%u corrupt=%u\n", right, wrong, miss, mismatch, corrupt);
    return 0;
}
