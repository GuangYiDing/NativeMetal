// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// For the tests of the shader store that need neither Mesa nor a real program: stand-ins for the compiler and numbered
// programs. The build tag (-DNM_AIR_BUILD_TAG) is the driver version. Include it once in a test program.
#pragma once

#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/compiler_revision.h"
#include "air_to_nir/mtlb_parser.hpp"
#include "cleanroom_sibling_mtlb_fixture.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" const char *nm_air_compiler_revision(void) { return NM_AIR_COMPILER_REVISION; }
extern "C" int nm_air_a840_imm_preamble_enabled(void) { return 1; }
extern "C" void nm_air_shader_free(NmAirCompiledShader *shader) {   // what the store fills
    if (!shader) return;
    const NmAirReflection &r = shader->reflection;
    for (void *p : {(void *)shader->ir3_bytes, (void *)r.bindings, (void *)r.inputs, (void *)r.outputs, (void *)r.func_constants,
                    (void *)r.ubo_ranges, (void *)r.inline_samplers, (void *)r.imm_words}) {
        std::free(p);
    }
    std::memset(shader, 0, sizeof(*shader));
}
extern "C" NmAirStatus nm_air_compile(NmAirCompiler *, const NmAirCompileRequest *, NmAirCompiledShader *) { std::abort(); }
extern "C" uint32_t nm_air_compiler_chip_id(const NmAirCompiler *) { std::abort(); }

namespace {
// Program n is the function "f<n>" of a library of its own, with n % 4 constants.
struct Program {
    std::vector<uint8_t> code, library, ir3;
    std::string name;
    std::vector<NmAirFuncConstValue> constants;
    NmAirBinding binding{};
    NmAirCompileRequest req{};
    NmAirCompiledShader shader{};

    Program(uint32_t chip, uint32_t n) : code(64u + n % 7u, static_cast<uint8_t>(n)), ir3(256u + 8u * (n % 50u)), name("f" + std::to_string(n)) {
        static constexpr uint8_t kMagic[4] = {'B', 'C', 0xc0, 0xde};
        std::memcpy(code.data(), kMagic, sizeof(kMagic));
        std::memcpy(code.data() + 4, &n, sizeof(n));
        library = nm_test_fixture::build_synthetic_mtlb({{name, 1, code.data(), code.size(), true}});
        for (size_t i = 0; i < ir3.size(); ++i) ir3[i] = static_cast<uint8_t>(n * 13u + i);
        for (uint32_t i = 0; i < n % 4u; ++i) {
            NmAirFuncConstValue v{};
            v.index = 10u * i + 1u;
            v.type = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 1);
            v.size = 4u;
            std::memcpy(v.data, &n, 4u);
            constants.push_back(v);
        }
        req.metallib_bytes = library.data();
        req.metallib_size = library.size();
        req.function_name = name.c_str();
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        req.local_size_override[0] = n % 3u;
        req.func_constants = constants.data();
        req.func_constant_count = static_cast<uint32_t>(constants.size());
        shader.ir3_bytes = ir3.data();
        shader.ir3_byte_count = ir3.size();
        shader.reflection.chip_id = chip;
        shader.reflection.binary_bytes = static_cast<uint32_t>(ir3.size());
        nm::air::sha256_bytes(ir3.data(), ir3.size(), shader.reflection.binary_sha256);
        std::snprintf(binding.name, sizeof(binding.name), "b%u", n);
        shader.reflection.bindings = &binding;
        shader.reflection.binding_count = 1u;
    }
};
} // namespace
