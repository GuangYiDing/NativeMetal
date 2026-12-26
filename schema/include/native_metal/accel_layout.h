/* SPDX-License-Identifier: MIT */
/* What the memory of an acceleration structure looks like. Three parties use it: the front end, which builds one
 * (NativeAdrenoMetalV2/nm_accel.h), the shader compiler, which walks through it (air_ray_query.hpp), and the tests.
 *
 * The nodes are what the ray_intersection instruction of Adreno 740 and later reads; everything around them is a matter between
 * the builder and the shader. Both follow Mesa's turnip, so that its shaders can take the place of the builder one day:
 * src/freedreno/vulkan/bvh/tu_bvh_defines.h (Copyright 2021 Bas Nieuwenhuizen, 2024 Valve Corporation, MIT). The nodes are
 * described at https://gitlab.freedesktop.org/freedreno/freedreno/-/wikis/a7xx-ray-tracing.
 *
 *   header (128 bytes) | parents, counted downwards from the root | padding | nodes of 64 bytes, node 0 is the root
 *
 * The handle in a shader is the GPU address of the header, 0 for none. The parent of node n is the uint32_t at
 * nodes - 4 * n - 4, NM_ACCEL_NO_NODE for the root. */
#ifndef NATIVE_METAL_ACCEL_LAYOUT_H
#define NATIVE_METAL_ACCEL_LAYOUT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NM_ACCEL_NO_NODE 0xffffffffu
#define NM_ACCEL_NODE_BYTES 64u
#define NM_ACCEL_WIDTH 8u /* children of an internal node, at most */

typedef struct NmAccelHeader {
    float bounds_min[3];
    float bounds_max[3];
    uint64_t nodes; /* GPU address of node 0, a multiple of 64; 0: nothing was built, no ray hits it */
    uint32_t instance_flags; /* NmAccelInstanceFlags for the instances of this structure */
    uint32_t copy_dispatch_size[3];
    uint64_t compacted_size;
    uint64_t serialization_size;
    uint64_t size;
    uint64_t instance_count;
    uint64_t self;
    uint32_t reserved[10];
} NmAccelHeader;

/* NmAccelLeaf.type: bits 24 to 27 are the hardware's */
enum NmAccelNodeType {
    NM_ACCEL_NODE_INSTANCES = 1u << 24, /* belongs to a structure of instances */
    NM_ACCEL_NODE_LEAF = 1u << 25,
    NM_ACCEL_NODE_NON_OPAQUE = 1u << 26,
    NM_ACCEL_NODE_BOX = 1u << 27, /* a bounding box and not a triangle */
};

enum NmAccelInstanceFlags {
    NM_ACCEL_INSTANCE_ALL_OPAQUE = 1u << 2,
    NM_ACCEL_INSTANCE_ALL_NON_OPAQUE = 1u << 3,
    NM_ACCEL_INSTANCE_ALL_BOXES = 1u << 6,
};

typedef struct NmAccelLeaf {
    uint32_t id; /* number of the primitive in its geometry */
    float vertices[3][3];
    uint32_t geometry; /* not looked at by the hardware */
    uint32_t reserved[4];
    uint32_t type;
} NmAccelLeaf;

/* A bound of child c is base + mantissa * 2^(exponent - 134); a base is the upper half of a float. */
typedef struct NmAccelInternal {
    uint32_t first_child; /* the others follow it */
    uint16_t bases[3];
    uint8_t mantissas[NM_ACCEL_WIDTH][2][3]; /* minimum and maximum; those without a child have minimum > maximum */
    uint8_t exponents[3];
    uint8_t child_count;
    uint16_t type; /* NmAccelNodeType >> 16 */
} NmAccelInternal;

#ifdef __cplusplus
}
static_assert(sizeof(NmAccelHeader) == 128 && offsetof(NmAccelHeader, nodes) == 24, "NmAccelHeader");
static_assert(sizeof(NmAccelLeaf) == 64 && offsetof(NmAccelLeaf, geometry) == 40 && offsetof(NmAccelLeaf, type) == 60, "NmAccelLeaf");
static_assert(sizeof(NmAccelInternal) == 64 && offsetof(NmAccelInternal, exponents) == 58 && offsetof(NmAccelInternal, type) == 62, "NmAccelInternal");
#endif

#endif
