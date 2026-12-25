/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* What a post-tessellation vertex function reads. The front end divides the patches on the CPU and draws their triangles with
 * instances: one vertex is a position in the patch, one instance a patch of one instance of the program's draw. The compiler
 * turns the inputs of the function into five vertex attributes and into loads from the patch's record.
 *
 * A record holds one 16-byte vector of 32-bit floats or integers for each attribute, converted from the vertex format already:
 * first the attributes of the patch, then those of control point 0, 1 and so on, each group in the order of the locations. */
#ifndef NATIVE_METAL_PATCH_LAYOUT_H
#define NATIVE_METAL_PATCH_LAYOUT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum NmPatchInput {               /* vertex attribute */
    NM_PATCH_IN_POSITION = 0,     /* 3 floats per vertex; the third is 0 in a quad */
    NM_PATCH_IN_RECORD = 1,       /* the fields of NmPatchInstance */
    NM_PATCH_IN_PATCH_ID = 2,
    NM_PATCH_IN_INSTANCE_ID = 3,
    NM_PATCH_IN_BASE_INSTANCE = 4,
};

typedef struct NmPatchInstance {
    uint32_t record[2];           /* GPU address, the low word first */
    uint32_t patch_id;
    uint32_t instance_id;         /* of the program's draw, with its base instance */
    uint32_t base_instance;
    uint32_t reserved;
} NmPatchInstance;

/* The attributes a function takes from a patch and from a control point: one bit per location. */
typedef struct NmPatchAttributes {
    uint32_t patch;
    uint32_t control_point;
} NmPatchAttributes;

static inline uint32_t nm_patch_count_bits(uint32_t v) {
    uint32_t n = 0;
    for (; v; v &= v - 1u) ++n;
    return n;
}
/* Which vector of its group a location is. */
static inline uint32_t nm_patch_rank(uint32_t mask, uint32_t location) {
    return nm_patch_count_bits(mask & ((1u << location) - 1u));
}
static inline uint32_t nm_patch_control_point_stride(NmPatchAttributes a) { return 16u * nm_patch_count_bits(a.control_point); }
static inline uint32_t nm_patch_control_points_offset(NmPatchAttributes a) { return 16u * nm_patch_count_bits(a.patch); }
static inline uint32_t nm_patch_record_size(NmPatchAttributes a, uint32_t control_points) {
    return nm_patch_control_points_offset(a) + control_points * nm_patch_control_point_stride(a);
}

#ifdef __cplusplus
}
static_assert(sizeof(NmPatchInstance) == 24, "read by the vertex fetch");
#endif

#endif /* NATIVE_METAL_PATCH_LAYOUT_H */
