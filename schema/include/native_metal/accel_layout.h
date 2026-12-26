/* SPDX-License-Identifier: MIT */
/* What the memory of an acceleration structure looks like. Three parties use it: the front end, which builds one
 * (NativeAdrenoMetalV2/nm_accel.h), the shader compiler, which walks through it (air_ray_query.hpp), and the tests.
 *
 * The nodes are what the ray_intersection instruction of Adreno 740 and later reads; everything around them is a matter between
 * the builder and the shader. Both follow Mesa's turnip, so that its shaders can take the place of the builder one day:
 * src/freedreno/vulkan/bvh/tu_bvh_defines.h (Copyright 2021 Bas Nieuwenhuizen, 2024 Valve Corporation, MIT). The nodes are
 * described at https://gitlab.freedesktop.org/freedreno/freedreno/-/wikis/a7xx-ray-tracing.
 *
 *   header (128 bytes) | instances of 128 bytes | parents, counted downwards from the root | padding | nodes of 64 bytes, node 0
 *   is the root
 *
 * The handle in a shader is the GPU address of the header, 0 for none. The parent of node n is the uint32_t at
 * nodes - 4 * n - 4, NM_ACCEL_NO_NODE for the root. A structure of instances names the nodes of others by their address, so these
 * have to stay where they are; it can be moved itself, and so can one without instances that no other names. */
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
    uint32_t flags; /* NmAccelFlags */
    uint32_t copy_dispatch_size[3];
    uint64_t compacted_size;
    uint64_t serialization_size;
    uint64_t size;
    uint64_t instance_count;
    uint64_t self;
    uint32_t node_count;
    uint32_t reserved[9];
} NmAccelHeader;

/* NmAccelLeaf.type: bits 24 to 27 are the hardware's */
enum NmAccelNodeType {
    NM_ACCEL_NODE_INSTANCES = 1u << 24, /* belongs to a structure of instances */
    NM_ACCEL_NODE_LEAF = 1u << 25,
    NM_ACCEL_NODE_NON_OPAQUE = 1u << 26,
    NM_ACCEL_NODE_BOX = 1u << 27, /* a bounding box and not a triangle */
};

enum NmAccelFlags {
    /* The lowest 8 bits go to the instances of this structure, where the hardware reads them. Both of the first two: it is empty. */
    NM_ACCEL_ALL_OPAQUE = 1u << 2,
    NM_ACCEL_ALL_NON_OPAQUE = 1u << 3,
    NM_ACCEL_ALL_BOXES = 1u << 6,
    NM_ACCEL_OF_INSTANCES = 1u << 8,
    NM_ACCEL_WIDE_MASKS = 1u << 9, /* The masks of instances have 32 bits, not 8. The hardware knows only 8: the shader has to look. */
};

/* NmAccelInstance.flags, as Vulkan and Metal number them */
enum NmAccelInstanceFlags {
    NM_ACCEL_INSTANCE_NO_FACE_CULLING = 1u << 24,
    NM_ACCEL_INSTANCE_FLIP_FACING = 1u << 25,
    NM_ACCEL_INSTANCE_OPAQUE = 1u << 26,
    NM_ACCEL_INSTANCE_NON_OPAQUE = 1u << 27,
};

/* Instance n follows the header at 128 * (n + 1). The matrices are three rows of four. */
typedef struct NmAccelInstance {
    uint64_t nodes; /* of the structure that it is an instance of */
    uint32_t user_id;
    uint32_t flags;
    float world_to_object[3][4];
    uint32_t mask; /* 0: nothing hits it, and the other fields may be nonsense */
    uint32_t table_offset; /* into a table of intersection functions */
    uint64_t structure; /* the handle */
    float object_to_world[3][4];
} NmAccelInstance;

typedef struct NmAccelLeaf {
    uint32_t id; /* number of the primitive in its geometry, or of the instance */
    float vertices[3][3]; /* A box: the lower corner, the upper one. An instance: then flags (bits 0 to 7) and mask (8 to 15) */
    uint32_t geometry; /* from here to type not looked at by the hardware */
    uint32_t table_offset; /* of the geometry, into a table of intersection functions */
    uint32_t reserved[3];
    uint32_t type;
} NmAccelLeaf;

/* A table of intersection functions. Its handle in a shader is the GPU address of this, 0 for none. Behind it follows a uint32_t for
 * each of its places: the NmAirLinkedFunction.intersection_function of the function there, or 0 for none. Without a function a
 * triangle counts, as an opaque one does, and a bounding box does not. */
#define NM_ACCEL_TABLE_BUFFERS 31u
typedef struct NmAccelTable {
    uint32_t count;
    uint32_t reserved;
    uint64_t buffers[NM_ACCEL_TABLE_BUFFERS]; /* GPU address of [[buffer(n)]] of the functions, 0: none */
} NmAccelTable;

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
static_assert(sizeof(NmAccelHeader) == 128 && offsetof(NmAccelHeader, nodes) == 24 && offsetof(NmAccelHeader, flags) == 32, "NmAccelHeader");
static_assert(sizeof(NmAccelInstance) == 128 && offsetof(NmAccelInstance, mask) == 64 && offsetof(NmAccelInstance, object_to_world) == 80, "NmAccelInstance");
static_assert(sizeof(NmAccelLeaf) == 64 && offsetof(NmAccelLeaf, geometry) == 40 && offsetof(NmAccelLeaf, table_offset) == 44 && offsetof(NmAccelLeaf, type) == 60, "NmAccelLeaf");
static_assert(sizeof(NmAccelTable) == 256 && offsetof(NmAccelTable, buffers) == 8, "NmAccelTable");
static_assert(sizeof(NmAccelInternal) == 64 && offsetof(NmAccelInternal, exponents) == 58 && offsetof(NmAccelInternal, type) == 62, "NmAccelInternal");
#endif

#endif
