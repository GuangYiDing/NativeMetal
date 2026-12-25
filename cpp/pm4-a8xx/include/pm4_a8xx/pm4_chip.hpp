// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// What the A8XX PM4 emitter knows of its chips (Adreno 829, 840, 830).
//
// The sources of the emitter began as the A7XX emitter's (cpp/pm4-a740), and every register is built through Mesa's
// per-chip pack templates (`FOO(NM_PM4_CHIP, ...)`, `__FOO<NM_PM4_CHIP>`). They are separate files, so that work on one
// generation cannot change the commands of the other.
#pragma once

#define NM_PM4_CHIP A8XX

// A register that exists only up to A7XX (a6xx.xml variants exclude A8XX): the builder is not even called (it would assert
// "invalid variant") and the slot is { .reg = 0 }, which the emit loops skip.
#define NM_PM4_GEN7_ONLY(...) (fd_reg_pair{})

#include <cstdint>

#include "../../../pm4-a740/third_party/mesa-registers-a8xx/generated/adreno_common.xml.h"
#include "native_metal/resource_contract.h"

namespace nm {
inline constexpr enum chip kPm4Chip = NM_PM4_CHIP;

// Chip-profile values the emitter instance bakes in (rust backend chip.rs mirrors them):
// the address base of a GMEM (TILE6_2) read as a texture (fb fetch, MSAA A2D resolve), and the chip an
// instance plans for when none is given. A7XX reads GMEM at its GPU VA (gmem_base 0x0100_0000 + offset);
// gen8 takes the raw GMEM offset when the tile mode is TILE6_2 (Turnip tu_emit_input_attachments /
// tu_clear_blit.cc: "For gen8, address is simply gmem_offset", CHIP < A8XX adds gmem_base).
inline constexpr uint64_t kPm4GmemBase = 0ULL;
inline constexpr uint32_t kPm4DefaultChipId = NM_ADRENO840_CHIP_ID;
// Depth buffers whose LRZ state a batch keeps at the same time (nm_pm4_lrz_active_slots says the same to the planner).
inline constexpr uint32_t kPm4LrzSlots = 4u;
static_assert(NM_ADRENO830_GMEM_BASE == NM_ADRENO840_GMEM_BASE, "one GMEM base per A8XX instance");

// Gen8 GMEM / CCU / VPC carve-out of one mode (Mesa 85fda3b fd6_gmem_cache.h __calc_gmem_cache_offsets
// for chip 8, freedreno_devices.py a8xx_gen1 / a8xx_gen2; mirrors rust backend chip.rs Gen8CcuLayout).
struct A8xxCcuConfig {
    uint32_t vpc_attr_buf_size, vpc_attr_buf_offset;
    uint32_t vpc_pos_buf_size, vpc_pos_buf_offset;
    uint32_t vpc_bv_pos_buf_size, vpc_bv_pos_buf_offset;
    uint32_t color_cache_fraction, color_ccu_offset;   // enum a6xx_ccu_cache_size value
    uint32_t depth_cache_fraction, depth_ccu_offset;
    uint32_t usable_gmem_bytes;                         // GMEM below the carve-out
};

inline constexpr A8xxCcuConfig a8xx_ccu_config(uint32_t chip_id, bool gmem_mode) {
    const bool a829 = chip_id == NM_ADRENO829_CHIP_ID;       // a8xx_gen2 with 4 CCUs and the medium VPC caches
    const bool a840 = a829 || chip_id == NM_ADRENO840_CHIP_ID;       // a8xx_gen2; else A830 a8xx_gen1
    const uint32_t gmem_bytes = a829 ? NM_ADRENO829_GMEM_BYTES
                              : a840 ? NM_ADRENO840_GMEM_BYTES : NM_ADRENO830_GMEM_BYTES;
    const uint32_t num_ccu = a829 ? NM_ADRENO829_NUM_CCU : 6u;       // A830 and A840: 6
    A8xxCcuConfig c{};
    uint32_t color_per_ccu = 0, depth_per_ccu = 0;
    if (gmem_mode) {
        c.vpc_attr_buf_size = 49152u; c.vpc_pos_buf_size = 24576u; c.vpc_bv_pos_buf_size = 32768u;
        c.color_cache_fraction = 3u /* EIGHTH */; color_per_ccu = 16u * 1024u;
        c.depth_cache_fraction = 0u /* FULL */;   depth_per_ccu = 256u * 1024u;
    } else {
        c.vpc_attr_buf_size = 131072u; c.vpc_pos_buf_size = 65536u; c.vpc_bv_pos_buf_size = 32768u;
        c.color_cache_fraction = 0u /* FULL */; color_per_ccu = 128u * 1024u;
        // a8xx_gen2: THREE_QUARTER (value 3 on gen2) and 192 KiB; a8xx_gen1: FULL 256 KiB.
        c.depth_cache_fraction = a840 ? 3u : 0u;  depth_per_ccu = a840 ? 192u * 1024u : 256u * 1024u;
    }
    if (a829) {                                              // a8xx_vpc_cache_med
        c.vpc_bv_pos_buf_size = 24576u;
        if (!gmem_mode) c.vpc_pos_buf_size = 49152u;
    }
    uint32_t off = gmem_bytes;
    off -= num_ccu * c.vpc_bv_pos_buf_size; c.vpc_bv_pos_buf_offset = off;
    off -= num_ccu * c.vpc_attr_buf_size;   c.vpc_attr_buf_offset = off;
    off -= num_ccu * c.vpc_pos_buf_size;    c.vpc_pos_buf_offset = off;
    off -= num_ccu * color_per_ccu;         c.color_ccu_offset = off;
    off -= num_ccu * depth_per_ccu;         c.depth_ccu_offset = off;
    c.usable_gmem_bytes = off;
    return c;
}
static_assert(a8xx_ccu_config(NM_ADRENO840_CHIP_ID, true).usable_gmem_bytes == NM_ADRENO840_GMEM_USABLE_BYTES,
              "A840 GMEM-mode carve-out must match schema / chip.rs");
static_assert(a8xx_ccu_config(NM_ADRENO829_CHIP_ID, true).usable_gmem_bytes == NM_ADRENO829_GMEM_USABLE_BYTES,
              "A829 GMEM-mode carve-out must match schema / chip.rs");
} // namespace nm
