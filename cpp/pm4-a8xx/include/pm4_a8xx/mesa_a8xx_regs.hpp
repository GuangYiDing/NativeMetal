// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// Mesa's generated register and PM4 headers for the A8XX emitter (cpp/pm4-a740/third_party/mesa-registers-a8xx, Mesa
// 1b7dfc3d56f45fedf0c2c76cf12c6804b3c45e49, manifests/mesa_pin_a8xx.json). They are newer than the ones of cpp/pm4-a740 and
// have the same file names and guards: include them by path, and never both in one source file.
#pragma once

#include <bit>
#include <cassert>
#include <cstdint>

// Use hardpin/direct VA mode in Mesa pack structs (same as Turnip TU_CS_H).
#ifndef TU_CS_H
#define TU_CS_H 1
#endif

#ifndef FD_NO_DEPRECATED_PACK
#define FD_NO_DEPRECATED_PACK 1
#endif

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wpedantic"
#endif

// Mesa's float-bits-to-uint32 helper used by float register pack builders.
static constexpr inline uint32_t fui(float f) {
    return std::bit_cast<uint32_t>(f);
}

// Required struct fd_reg_pair definition consumed by Mesa's a6xx-pack.xml.h & adreno-pm4-pack.xml.h.
struct fd_reg_pair {
    uint32_t reg;
    uint64_t value;
    void *bo;
    bool is_address;
    uint32_t bo_offset;
    uint32_t bo_shift;
    uint32_t bo_low;
};

#ifndef __bo_type
#define __bo_type void *
#endif

#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/adreno_common.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/adreno_pm4.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/a6xx_enums.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/a7xx_enums.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/a8xx_enums.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/a6xx_descriptors.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/a8xx_descriptors.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/a6xx.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/a6xx-pack.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/adreno-pm4-pack.xml.h"
#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/freedreno_pm4.h"

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

#include "pm4_a8xx/pm4_chip.hpp"
