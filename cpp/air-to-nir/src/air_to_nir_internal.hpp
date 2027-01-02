// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include "air_to_nir/air_to_nir.hpp"

#ifdef NM_AIR_HAS_MESA
/* Match Mesa 1b7dfc3d56f4 release build ABI exactly (prevent PACKED/ENUM_PACKED struct drift!). */
#ifndef HAVE_FUNC_ATTRIBUTE_PACKED
#define HAVE_FUNC_ATTRIBUTE_PACKED 1
#endif
#ifndef MESA_DEBUG
#define MESA_DEBUG 0
#endif
#ifndef UTIL_ARCH_LITTLE_ENDIAN
#define UTIL_ARCH_LITTLE_ENDIAN 1
#endif
#ifndef UTIL_ARCH_BIG_ENDIAN
#define UTIL_ARCH_BIG_ENDIAN 0
#endif
#ifndef HAVE_PTHREAD
#define HAVE_PTHREAD 1
#endif
#ifndef HAVE_TIMESPEC_GET
#define HAVE_TIMESPEC_GET 1
#endif
#ifndef HAVE_STRUCT_TIMESPEC
#define HAVE_STRUCT_TIMESPEC 1
#endif
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_format_convert.h"
#include "freedreno/common/freedreno_dev_info.h"
#include "freedreno/ir3/ir3_compiler.h"
#include "freedreno/ir3/ir3_nir.h"
#include "freedreno/ir3/ir3_shader.h"
#include "util/ralloc.h"
static_assert(sizeof(nir_instr_type) == 1, "ENUM_PACKED mismatch with Mesa libnir.a!");
#endif

namespace nm::air {

// The larger set of NIR passes and the emitter of structured branches were tuned on gen7. gen8 has the smaller pipeline that was
// tested on that hardware; NATIVE_METAL_AIR_GEN8_PASSES=1 gives it the larger one to compare (part of the compiler revision).
inline bool gen8_passes_on() {
    static const bool on = []() {
        const char *e = std::getenv("NATIVE_METAL_AIR_GEN8_PASSES");
        return e && e[0] == '1';
    }();
    return on;
}

#ifdef NM_AIR_HAS_MESA
inline bool tuned_passes_on(const struct ir3_compiler *compiler) { return compiler->gen < 8 || gen8_passes_on(); }

// Every compiler of this library comes from here. Mesa says that a dispatch has at most 65535 threadgroups in each direction, which is
// Vulkan's limit, and multiplies their numbers as 16 bits. Metal and the GPU have no such limit; 0 is "unknown".
inline struct ir3_compiler *new_ir3_compiler(const struct fd_dev_id *id, const struct fd_dev_info *info, const struct ir3_compiler_options *opts) {
    struct ir3_compiler *c = ir3_compiler_create(nullptr, id, info, opts);
    if (c) for (unsigned &n : c->nir_options.max_workgroup_count) n = 0;
    return c;
}

struct NirBuildOutput {
    NmAirStatus status = NM_AIR_OK;
    std::string error_detail;
    nir_shader *nir = nullptr;
    LoweredReflectionMeta meta;
};

NirBuildOutput lower_air_to_nir(struct ir3_compiler *compiler,
                                const AirModule &mod,
                                const AirEntryPointMeta &entry,
                                const LoweringOptions &opts);

LoweringResult compile_ycbcr_csc_cs(void *mesa_ir3_compiler,
                                    uint32_t chip_id,
                                    uint32_t matrix,
                                    bool full_range,
                                    bool is_p010);
#endif

} // namespace nm::air
