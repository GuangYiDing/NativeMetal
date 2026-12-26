// SPDX-License-Identifier: MIT
// Rays through an acceleration structure (native_metal/accel_layout.h): intersection_query and intersector of the Metal Shading
// Language, the latter without the calls of intersection functions (air_ray_call.inc). The hardware tests one node at a time with the ray_intersection
// instruction; the loop around it, the stack and the way into an instance are code of the shader.
//
// The loop is that of Mesa's turnip, src/freedreno/vulkan/tu_nir_lower_ray_query.cc:
//
//   Copyright (c) 2024 Valve Corporation
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
//   files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
//   modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
//   Software is furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice (including the next paragraph) shall be included in all copies or
//   substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
//   WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
//   COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
//   ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#pragma once

#include "air_to_nir_internal.hpp"
// Relative, so that nothing that builds this directory needs another include path.
#include "../../../schema/include/native_metal/accel_layout.h"

#ifdef NM_AIR_HAS_MESA

#include <array>
#include <cstddef>
#include <vector>

namespace nm::air {

class RayQueries {
public:
    explicit RayQueries(nir_builder *b) : b_(b) {}

    // intersection_params, with the numbers of the enumerations in Metal's specification
    struct Params {
        nir_def *winding = nullptr;        // 0 clockwise, 1 counterclockwise
        nir_def *triangle_cull = nullptr;  // 0 none, 1 front, 2 back
        nir_def *geometry_cull = nullptr;  // 1 triangles, 2 bounding boxes
        nir_def *opacity_cull = nullptr;   // 1 opaque, 2 non-opaque
        nir_def *forced_opacity = nullptr; // 1 opaque, 2 non-opaque
        nir_def *others[4] = {};           // Geometry type and three for curves. They change nothing here, param() hands them out again
        nir_def *accept_any = nullptr;     // bool
        nir_def *assume_identity = nullptr; // bool, of an intersection_query of instances. A hint that changes nothing here
        nir_def *mask = nullptr;           // for instances
        bool no_boxes = false;
    };

    // of_instances: for an instance_acceleration_structure, whose instances are primitive ones. with_table: table_offset() is asked for
    uint32_t allocate(bool of_instances, bool with_table = false) {
        Query q{};
        q.of_instances = of_instances;
        const auto var = [&](const glsl_type *t, const char *name) { return nir_local_variable_create(b_->impl, t, name); };
        const glsl_type *word = glsl_uint_type(), *vec3 = glsl_vec_type(3);
        q.incomplete = var(glsl_bool_type(), "rq_incomplete");
        q.nodes = var(glsl_uint64_t_type(), "rq_nodes");
        q.origin = var(vec3, "rq_origin");
        q.direction = var(vec3, "rq_direction");
        q.t_min = var(glsl_float_type(), "rq_t_min");
        q.flags = var(word, "rq_flags");
        q.node = var(word, "rq_node");
        q.previous = var(word, "rq_previous");
        q.depth = var(word, "rq_depth");
        q.lost = var(word, "rq_lost");
        q.stack = var(glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 2), kStack, 0), "rq_stack");
        for (Hit *h : {&q.candidate, &q.committed}) {
            h->type = var(word, "rq_hit_type");
            h->t = var(glsl_float_type(), "rq_hit_t");
            h->primitive = var(word, "rq_hit_primitive");
            h->geometry = var(word, "rq_hit_geometry");
            h->coord = var(glsl_vec_type(2), "rq_hit_coord");
            if (of_instances) h->instance = var(word, "rq_hit_instance");
        }
        if (with_table) q.geometry_table_offset = var(word, "rq_table_offset");
        for (nir_variable *&p : q.params) p = var(word, "rq_param");
        if (of_instances) {
            q.structure = var(glsl_uint64_t_type(), "rq_structure");
            q.top_nodes = var(glsl_uint64_t_type(), "rq_top_nodes");
            q.world_origin = var(vec3, "rq_world_origin");
            q.world_direction = var(vec3, "rq_world_direction");
            q.mask = var(word, "rq_mask");
            q.for_all = var(word, "rq_for_all");
            q.top_node = var(word, "rq_top_node");
            q.top_depth = var(word, "rq_top_depth");
            q.assume_identity = var(glsl_bool_type(), "rq_identity");
        }
        // An object that was never reset has no ray: next() is false.
        nir_builder at_start = nir_builder_at(nir_before_impl(b_->impl));
        nir_store_var(&at_start, q.incomplete, nir_imm_false(&at_start), 1);
        queries_.push_back(q);
        return static_cast<uint32_t>(queries_.size()) - 1;
    }
    size_t size() const { return queries_.size(); }
    bool of_instances(uint32_t n) const { return queries_[n].of_instances; }

    void reset(uint32_t n, nir_def *origin, nir_def *direction, nir_def *t_min, nir_def *t_max, nir_def *structure, const Params &p) {
        const Query &q = queries_[n];
        nir_def *const given[] = {p.winding, p.triangle_cull, p.geometry_cull, p.opacity_cull, p.forced_opacity, p.others[0], p.others[1], p.others[2], p.others[3]};
        for (size_t i = 0; i < q.params.size(); ++i) set(q.params[i], given[i] ? given[i] : nir_imm_int(b_, 0));
        // The instruction takes the flags of SPIR-V's rays in bits 4 to 15, a mask for instances in 16 to 23, the flags of the
        // instance in 24 to 31, and in 0 to 3 which primitives of a compressed leaf are left.
        nir_def *flags = nir_imm_int(b_, q.of_instances ? 0xf : 0x00ff000f);
        const auto add = [&](nir_def *v) { flags = nir_ior(b_, flags, v); };
        add(nir_ishl_imm(b_, nir_iand_imm(b_, p.forced_opacity, 3), 4));                                 // Opaque, NoOpaque
        add(nir_ishl_imm(b_, nir_b2i32(b_, p.accept_any), kTerminateBit));
        add(nir_ishl_imm(b_, nir_b2i32(b_, nir_ieq_imm(b_, p.triangle_cull, 2)), 4 + 4));                // CullBackFacingTriangles
        add(nir_ishl_imm(b_, nir_b2i32(b_, nir_ieq_imm(b_, p.triangle_cull, 1)), 4 + 5));                // CullFrontFacingTriangles
        add(nir_ishl_imm(b_, nir_iand_imm(b_, p.opacity_cull, 3), 4 + 6));                               // CullOpaque, CullNoOpaque
        add(nir_ishl_imm(b_, nir_iand_imm(b_, p.geometry_cull, 2), 4 + 8));                              // SkipAABBs
        if (p.no_boxes) flags = nir_ior_imm(b_, flags, 0x200 << 4);
        nir_def *for_all = nir_ior(b_, nir_ishl_imm(b_, nir_b2i32(b_, nir_ieq_imm(b_, p.winding, 1)), 25), // TriangleFlipFacing
                                   nir_ishl_imm(b_, nir_iand_imm(b_, p.geometry_cull, 1), 4 + 8));         // SkipTriangles

        // A null structure, and one that was never built, has nothing to hit.
        set(q.nodes, nir_imm_int64(b_, 0));
        if (q.of_instances) {
            set(q.structure, structure);
            set(q.mask, p.mask);
            // Not the one for triangles before the ray is in an instance: the hardware takes one that has triangles and boxes for one
            // of triangles, and would leave it out.
            set(q.for_all, for_all);
            set(q.flags, flags);
        } else {
            set(q.flags, nir_ior(b_, flags, for_all));
        }
        nir_push_if(b_, nir_ine_imm(b_, structure, 0));
        if (q.of_instances) {
            nir_def *h = load_global(nir_iadd_imm(b_, structure, offsetof(NmAccelHeader, nodes)), 3, 32, 8);
            static_assert(offsetof(NmAccelHeader, flags) == offsetof(NmAccelHeader, nodes) + 8);
            set(q.nodes, nir_pack_64_2x32(b_, nir_channels(b_, h, 3)));
            // The hardware compares 8 bits. With masks of 32 it lets everything pass, and enter() looks.
            nir_def *mask = nir_bcsel(b_, nir_test_mask(b_, nir_channel(b_, h, 2), NM_ACCEL_WIDE_MASKS), nir_imm_int(b_, 0xff), nir_iand_imm(b_, p.mask, 0xff));
            set(q.flags, nir_ior(b_, flags, nir_ishl_imm(b_, mask, 16)));
        } else {
            set(q.nodes, load_global(nir_iadd_imm(b_, structure, offsetof(NmAccelHeader, nodes)), 1, 64));
        }
        nir_pop_if(b_, nullptr);
        set(q.incomplete, nir_ine_imm(b_, get(q.nodes), 0));
        if (q.of_instances) {
            set(q.top_nodes, get(q.nodes));
            set(q.world_origin, origin);
            set(q.world_direction, direction);
            set(q.top_node, nir_imm_int(b_, 0));
            set(q.top_depth, none());
            set(q.assume_identity, p.assume_identity ? p.assume_identity : nir_imm_false(b_));
            for (const Hit *h : {&q.candidate, &q.committed}) set(h->instance, nir_imm_int(b_, 0));
        }

        set(q.origin, origin);
        set(q.direction, direction);
        set(q.t_min, t_min);
        set(q.node, nir_imm_int(b_, 0));
        set(q.previous, none());
        set(q.depth, nir_imm_int(b_, 0));
        set(q.lost, nir_imm_int(b_, 0));
        for (const Hit *h : {&q.candidate, &q.committed}) {
            set(h->type, nir_imm_int(b_, kNothing));
            set(h->t, t_max);
            set(h->primitive, nir_imm_int(b_, 0));
            set(h->geometry, nir_imm_int(b_, 0));
            set(h->coord, nir_imm_vec2(b_, 0, 0));
        }
    }

    // Goes on until there is a candidate for the shader to decide on (true) or nothing is left. Opaque triangles are committed
    // on the way; with `every_triangle` all of them are.
    nir_def *next(uint32_t n, bool every_triangle = false) {
        const Query &q = queries_[n];
        nir_push_if(b_, get(q.incomplete));
        nir_push_loop(b_);
        {
            pick_node(q);

            nir_def *node = get(q.node), *back_from = get(q.previous), *nodes = get(q.nodes);
            set(q.previous, node);
            set(q.node, none());
            nir_def *o = get(q.origin), *d = get(q.direction);
            nir_def *ray[8] = {nir_channel(b_, o, 0), nir_channel(b_, o, 1), nir_channel(b_, o, 2), get(q.t_min),
                               nir_channel(b_, d, 0), nir_channel(b_, d, 1), nir_channel(b_, d, 2), get(q.committed.t)};
            nir_def *r = nir_ray_intersection_ir3(b_, 32, nir_unpack_64_2x32(b_, nodes), node, nir_vec(b_, ray, 8), get(q.flags));
            nir_def *word = nir_channel(b_, r, 0), *hits = nir_ubitfield_extract_imm(b_, word, 4, 4);

            nir_push_if(b_, nir_test_mask(b_, word, kLeaf));
            leaf(q, r, node, nodes, every_triangle);
            nir_push_else(b_, nullptr);
            nir_push_if(b_, nir_ine_imm(b_, hits, 0));
            inner(q, r, hits, back_from);
            nir_pop_if(b_, nullptr);
            nir_pop_if(b_, nullptr);
        }
        nir_pop_loop(b_, nullptr);
        nir_pop_if(b_, nullptr);
        return get(q.incomplete);
    }

    void abort(uint32_t n) { set(queries_[n].incomplete, nir_imm_false(b_)); }
    void commit_triangle(uint32_t n) {
        const Query &q = queries_[n];
        commit(q, get(q.candidate.t));
        nir_push_if(b_, accepts_any(q));
        set(q.incomplete, nir_imm_false(b_));
        nir_pop_if(b_, nullptr);
    }
    // A bounding box counts only when the distance is one that the ray still has. Returns whether it does.
    nir_def *commit_box(uint32_t n, nir_def *t) {
        const Query &q = queries_[n];
        nir_def *in_range = nir_iand(b_, nir_fge(b_, get(q.committed.t), t), nir_fge(b_, t, get(q.t_min)));
        nir_push_if(b_, in_range);
        commit(q, t);
        nir_push_if(b_, accepts_any(q));
        set(q.incomplete, nir_imm_false(b_));
        nir_pop_if(b_, nullptr);
        nir_pop_if(b_, nullptr);
        return in_range;
    }

    nir_def *type(uint32_t n, bool committed) { // intersection_type: 0 none, 1 triangle, 2 bounding box
        nir_def *t = get(hit(n, committed).type);
        return nir_bcsel(b_, nir_test_mask(b_, t, kNothing), nir_imm_int(b_, 0), nir_bcsel(b_, nir_test_mask(b_, t, kBox), nir_imm_int(b_, 2), nir_imm_int(b_, 1)));
    }
    nir_def *is_opaque(uint32_t n) { return nir_inot(b_, nir_test_mask(b_, get(hit(n, false).type), kNonOpaque)); }
    nir_def *is_non_opaque_box(uint32_t n) { return nir_ieq_imm(b_, nir_iand_imm(b_, get(hit(n, false).type), kNothing | kBox | kNonOpaque), kBox | kNonOpaque); }
    nir_def *front_facing(uint32_t n, bool committed) { return nir_ieq_imm(b_, nir_iand_imm(b_, get(hit(n, committed).type), kNothing | kBack), 0); }
    nir_def *distance(uint32_t n, bool committed) { return get(hit(n, committed).t); }
    nir_def *primitive(uint32_t n, bool committed) { return get(hit(n, committed).primitive); }
    nir_def *geometry(uint32_t n, bool committed) { return get(hit(n, committed).geometry); }
    nir_def *coord(uint32_t n, bool committed) { return get(hit(n, committed).coord); }
    nir_def *origin(uint32_t n) { return get(queries_[n].of_instances ? queries_[n].world_origin : queries_[n].origin); }
    nir_def *direction(uint32_t n) { return get(queries_[n].of_instances ? queries_[n].world_direction : queries_[n].direction); }
    // The ray in the space of the object that was hit
    nir_def *object_ray(uint32_t n, bool committed, bool direction) {
        const Query &q = queries_[n];
        if (!q.of_instances || !committed) return get(direction ? q.direction : q.origin); // A candidate is where the ray is now
        nir_def *ray = get(direction ? q.world_direction : q.world_origin);
        nir_push_if(b_, is_hit(n, committed));
        nir_def *rows[3];
        load_rows(record(q, get(q.committed.instance)), offsetof(NmAccelInstance, world_to_object), rows);
        nir_def *there = transform(rows, ray, !direction);
        nir_pop_if(b_, nullptr);
        return nir_if_phi(b_, there, ray);
    }

    // Of an instance that was hit; without a hit all of this is zero. Not for a query that has none.
    nir_def *instance(uint32_t n, bool committed) { return get(hit(n, committed).instance); }
    nir_def *user_instance(uint32_t n, bool committed) {
        return if_hit(n, committed, [&](nir_def *at) { return load_global(nir_iadd_imm(b_, at, offsetof(NmAccelInstance, user_id)), 1, 32); }, 1);
    }
    // Four columns of three
    void matrix(uint32_t n, bool committed, bool to_world, nir_def *columns[4]) {
        nir_def *rows[3];
        for (uint32_t i = 0; i < 3; ++i)
            rows[i] = if_hit(n, committed, [&](nir_def *at) {
                return load_global(nir_iadd_imm(b_, at, (to_world ? offsetof(NmAccelInstance, object_to_world) : offsetof(NmAccelInstance, world_to_object)) + 16 * i), 4, 32, 16);
            }, 4);
        for (uint32_t c = 0; c < 4; ++c) columns[c] = nir_vec3(b_, nir_channel(b_, rows[0], c), nir_channel(b_, rows[1], c), nir_channel(b_, rows[2], c));
    }
    // What a structure of instances says about itself. 0 for the null structure
    nir_def *instance_count(nir_def *structure) {
        nir_def *zero = nir_imm_int(b_, 0);
        nir_push_if(b_, nir_ine_imm(b_, structure, 0));
        nir_def *count = load_global(nir_iadd_imm(b_, structure, offsetof(NmAccelHeader, instance_count)), 1, 32);
        nir_pop_if(b_, nullptr);
        return nir_if_phi(b_, count, zero);
    }
    nir_def *structure_of_instance(nir_def *structure, nir_def *number) {
        nir_def *null = nir_imm_int64(b_, 0);
        nir_push_if(b_, nir_ult(b_, number, instance_count(structure)));
        nir_def *handle = load_global(nir_iadd_imm(b_, record_at(structure, number), offsetof(NmAccelInstance, structure)), 1, 64);
        nir_pop_if(b_, nullptr);
        return nir_if_phi(b_, handle, null);
    }
    // Which place of a table of intersection functions a candidate has: what its geometry says and what its instance does
    nir_def *geometry_table_offset(uint32_t n) { return get(queries_[n].geometry_table_offset); }
    nir_def *instance_table_offset(uint32_t n) {
        const Query &q = queries_[n];
        return load_global(nir_iadd_imm(b_, record(q, get(q.candidate.instance)), offsetof(NmAccelInstance, table_offset)), 1, 32);
    }
    // Number i of what Params begins with, as it came
    static constexpr uint32_t kParams = 9;
    nir_def *param(uint32_t n, uint32_t i) { return get(queries_[n].params[i]); }
    // A table of intersection functions, NmAccelTable. The program may write to it, so these loads stay where they are.
    nir_def *table_count(nir_def *table) { // 0 without a table
        nir_def *zero = nir_imm_int(b_, 0);
        nir_push_if(b_, nir_ine_imm(b_, table, 0));
        nir_def *count = load_global(nir_iadd_imm(b_, table, offsetof(NmAccelTable, count)), 1, 32, 0, false);
        nir_pop_if(b_, nullptr);
        return nir_if_phi(b_, count, zero);
    }
    nir_def *table_function(nir_def *table, nir_def *place) { // Its number, 0 where there is none
        nir_def *zero = nir_imm_int(b_, 0);
        nir_push_if(b_, nir_ult(b_, place, table_count(table)));
        nir_def *number = load_global(nir_iadd(b_, nir_iadd_imm(b_, table, sizeof(NmAccelTable)), nir_u2u64(b_, nir_ishl_imm(b_, place, 2))), 1, 32, 0, false);
        nir_pop_if(b_, nullptr);
        return nir_if_phi(b_, number, zero);
    }
    nir_def *table_buffer_place(nir_def *table, nir_def *buffer) { return nir_iadd(b_, nir_iadd_imm(b_, table, offsetof(NmAccelTable, buffers)), nir_u2u64(b_, nir_ishl_imm(b_, buffer, 3))); }
    nir_def *table_buffer(nir_def *table, nir_def *buffer) { return load_global(table_buffer_place(table, buffer), 1, 64, 0, false); }
    nir_def *accepts_any(uint32_t n) { return accepts_any(queries_[n]); }
    nir_def *assumes_identity(uint32_t n) { return get(queries_[n].assume_identity); }
    nir_def *t_min(uint32_t n) { return get(queries_[n].t_min); }

private:
    static constexpr uint32_t kStack = 8;
    static constexpr uint32_t kSkipTriangles = 0x100u << 4;
    static constexpr uint32_t kTerminateBit = 4 + 2; // TerminateOnFirstHit is the shader's business, the hardware does not look at it
    // Of the first word of the answer. The last one is not the hardware's.
    static constexpr uint32_t kInstance = 1u << 8, kLeaf = 1u << 9, kNonOpaque = 1u << 10, kBox = 1u << 11, kBack = 1u << 12, kNothing = 1u << 31;

    struct Hit { nir_variable *type, *t, *primitive, *geometry, *coord, *instance; };
    struct Query {
        nir_variable *incomplete, *nodes, *origin, *direction, *t_min, *flags;
        nir_variable *node;      // Where to go next, NM_ACCEL_NO_NODE: back up
        nir_variable *previous;  // The last node that was tested
        nir_variable *stack;     // Number of the first child, and those children that are still to be visited, as the hardware gives them
        nir_variable *depth;     // Entries of the stack, which holds the last kStack of them
        nir_variable *lost;      // Entries below this one were overwritten
        Hit candidate, committed;
        std::array<nir_variable *, kParams> params;
        nir_variable *geometry_table_offset; // Of the candidate; null without a table

        // With instances. The nodes, the origin and the direction above are those of the instance that the ray is in.
        bool of_instances;
        nir_variable *structure, *top_nodes, *world_origin, *world_direction;
        nir_variable *mask;
        nir_variable *for_all;   // Flags that belong to those of every instance
        nir_variable *top_node;  // The leaf of the instance that the ray is in
        nir_variable *assume_identity;
        nir_variable *top_depth; // Entries of the stack that lie outside of the instance; NM_ACCEL_NO_NODE: the ray is in none
    };

    nir_builder *b_;
    std::vector<Query> queries_;

    nir_def *get(nir_variable *v) { return nir_load_var(b_, v); }
    void set(nir_variable *v, nir_def *value) { nir_store_var(b_, v, value, nir_component_mask(value->num_components)); }
    nir_def *none() { return nir_imm_int(b_, static_cast<int>(NM_ACCEL_NO_NODE)); }
    const Hit &hit(uint32_t n, bool committed) const { return committed ? queries_[n].committed : queries_[n].candidate; }
    nir_def *accepts_any(const Query &q) { return nir_test_mask(b_, get(q.flags), 1u << kTerminateBit); }
    nir_def *load_global(nir_def *address, uint32_t components, uint32_t bits, uint32_t align = 0, bool constant = true) {
        struct _nir_load_global_indices i{};
        i.align_mul = align ? align : bits / 8;
        if (constant) i.access = static_cast<gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
        return _nir_build_load_global(b_, components, bits, address, i);
    }
    nir_def *is_hit(uint32_t n, bool committed) { return nir_inot(b_, nir_test_mask(b_, get(hit(n, committed).type), kNothing)); }
    nir_def *record_at(nir_def *structure, nir_def *instance) { // Up to 2^24 of them, so 32 bits are enough
        static_assert(sizeof(NmAccelInstance) == 128 && sizeof(NmAccelHeader) == 128);
        return nir_iadd(b_, structure, nir_u2u64(b_, nir_ishl_imm(b_, nir_iadd_imm(b_, instance, 1), 7)));
    }
    nir_def *record(const Query &q, nir_def *instance) { return record_at(get(q.structure), instance); }
    template <class Load> nir_def *if_hit(uint32_t n, bool committed, const Load &load, uint32_t components) {
        nir_def *zero = nir_imm_zero(b_, components, 32);
        nir_push_if(b_, is_hit(n, committed));
        nir_def *there = load(record(queries_[n], get(hit(n, committed).instance)));
        nir_pop_if(b_, nullptr);
        return nir_if_phi(b_, there, zero);
    }
    void load_rows(nir_def *record, uint32_t offset, nir_def *rows[3]) {
        for (uint32_t i = 0; i < 3; ++i) rows[i] = load_global(nir_iadd_imm(b_, record, offset + 16 * i), 4, 32, 16);
    }
    nir_def *transform(nir_def *const rows[3], nir_def *v, bool place) {
        nir_def *r[3];
        for (uint32_t i = 0; i < 3; ++i) {
            r[i] = nir_fmul(b_, nir_channel(b_, rows[i], 0), nir_channel(b_, v, 0));
            for (uint32_t c = 1; c < 3; ++c) r[i] = nir_fadd(b_, r[i], nir_fmul(b_, nir_channel(b_, rows[i], c), nir_channel(b_, v, c)));
            if (place) r[i] = nir_fadd(b_, r[i], nir_channel(b_, rows[i], 3));
        }
        return nir_vec(b_, r, 3);
    }
    void commit(const Query &q, nir_def *t) {
        if (q.of_instances) set(q.committed.instance, get(q.candidate.instance));
        for (auto part : {&Hit::type, &Hit::primitive, &Hit::geometry, &Hit::coord}) set(q.committed.*part, get(q.candidate.*part));
        set(q.committed.t, t);
    }
    void finish(const Query &q) {
        set(q.incomplete, nir_imm_false(b_));
        nir_jump(b_, nir_jump_break);
    }

    // Leaves the next node to test in q.node, or the loop. q.previous stays only when that node is the parent of the previous one
    // and is tested again to find out which child comes next.
    void pick_node(const Query &q) {
        nir_push_if(b_, nir_ieq_imm(b_, get(q.node), NM_ACCEL_NO_NODE));
        {
            nir_def *depth = get(q.depth);
            nir_push_if(b_, nir_ieq_imm(b_, depth, 0));
            finish(q);
            nir_pop_if(b_, nullptr);

            if (q.of_instances) {
                // Out of the instance, when its entries of the stack are used up or, without them, the last node was its root
                nir_def *outside = get(q.top_depth), *used_up = nir_uge(b_, outside, depth), *root = nir_ieq_imm(b_, get(q.previous), 0);
                nir_push_if(b_, nir_iand(b_, nir_ine_imm(b_, outside, NM_ACCEL_NO_NODE), nir_ior(b_, used_up, root)))->control = nir_selection_control_dont_flatten;
                set(q.top_depth, none());
                set(q.previous, get(q.top_node));
                set(q.nodes, get(q.top_nodes));
                set(q.origin, get(q.world_origin));
                set(q.direction, get(q.world_direction));
                set(q.flags, nir_iand_imm(b_, get(q.flags), ~kSkipTriangles));
                nir_pop_if(b_, nullptr);
            }

            nir_push_if(b_, nir_uge(b_, get(q.lost), depth));
            {
                nir_def *address = nir_isub(b_, get(q.nodes), nir_u2u64(b_, nir_iadd_imm(b_, nir_imul_imm(b_, get(q.previous), 4), 4)));
                nir_def *parent = load_global(address, 1, 32);
                nir_push_if(b_, nir_ieq_imm(b_, parent, NM_ACCEL_NO_NODE));
                finish(q);
                nir_pop_if(b_, nullptr);
                set(q.node, parent);
            }
            nir_push_else(b_, nullptr);
            {
                nir_def *top = nir_iadd_imm(b_, depth, -1);
                nir_deref_instr *entry = nir_build_deref_array(b_, nir_build_deref_var(b_, q.stack), nir_iand_imm(b_, top, kStack - 1));
                nir_def *e = nir_load_deref(b_, entry), *children = nir_channel(b_, e, 1);
                nir_def *place = nir_iadd_imm(b_, nir_iand_imm(b_, children, 0x1f), -3); // of the nearest that is left
                set(q.node, nir_iadd(b_, nir_channel(b_, e, 0), nir_iand_imm(b_, nir_ushr(b_, children, place), 7)));
                nir_push_if(b_, nir_ieq_imm(b_, place, kFirstPlace));
                set(q.depth, top);
                nir_push_else(b_, nullptr);
                nir_store_deref(b_, entry, nir_vec2(b_, nir_channel(b_, e, 0), nir_ior(b_, nir_iand_imm(b_, children, ~0x1fu), place)), 3);
                nir_pop_if(b_, nullptr);
                set(q.previous, none());
            }
            nir_pop_if(b_, nullptr);
        }
        nir_push_else(b_, nullptr);
        set(q.previous, none());
        nir_pop_if(b_, nullptr);
    }

    void leaf(const Query &q, nir_def *r, nir_def *node, nir_def *nodes, bool every_triangle) {
        // A node of several compressed triangles is tested until none of them is left.
        nir_def *word = nir_channel(b_, r, 0), *left = nir_iand_imm(b_, word, 0xf), *done = nir_ieq_imm(b_, left, 0);
        set(q.node, nir_bcsel(b_, done, none(), node));
        set(q.flags, nir_ior(b_, nir_iand_imm(b_, get(q.flags), ~0xfu), nir_bcsel(b_, done, nir_imm_int(b_, 0xf), left)));

        nir_push_if(b_, nir_ine_imm(b_, nir_iand_imm(b_, word, 0xf0), 0));
        {
            if (q.of_instances) {
                nir_push_if(b_, nir_test_mask(b_, word, kInstance));
                enter(q, nir_channel(b_, r, 1), node);
                nir_push_else(b_, nullptr);
            }
            set(q.candidate.type, nir_iand_imm(b_, word, kBox | kNonOpaque | kBack));
            set(q.candidate.primitive, nir_channel(b_, r, 1));
            nir_def *offset = nir_ior_imm(b_, nir_imul_imm(b_, nir_u2u64(b_, node), NM_ACCEL_NODE_BYTES), offsetof(NmAccelLeaf, geometry));
            static_assert(offsetof(NmAccelLeaf, table_offset) == offsetof(NmAccelLeaf, geometry) + 4);
            nir_def *geometry = load_global(nir_iadd(b_, nodes, offset), q.geometry_table_offset ? 2 : 1, 32, 8);
            set(q.candidate.geometry, nir_channel(b_, geometry, 0));
            if (q.geometry_table_offset) set(q.geometry_table_offset, nir_channel(b_, geometry, 1));
            nir_push_if(b_, nir_test_mask(b_, word, kBox));
            nir_jump(b_, nir_jump_break);
            nir_pop_if(b_, nullptr);
            set(q.candidate.t, nir_channel(b_, r, 2));
            set(q.candidate.coord, nir_channels(b_, r, 0x18));
            if (!every_triangle) {
                nir_push_if(b_, nir_test_mask(b_, word, kNonOpaque));
                nir_jump(b_, nir_jump_break);
                nir_pop_if(b_, nullptr);
            }
            commit(q, get(q.candidate.t));
            nir_push_if(b_, accepts_any(q));
            finish(q);
            nir_pop_if(b_, nullptr);
            if (q.of_instances) nir_pop_if(b_, nullptr);
        }
        nir_pop_if(b_, nullptr);
    }

    // On with the root of the instance, in its space. `node` is its leaf in the structure of instances.
    void enter(const Query &q, nir_def *instance, nir_def *node) {
        nir_def *at = record(q, instance), *mask = load_global(nir_iadd_imm(b_, at, offsetof(NmAccelInstance, mask)), 1, 32);
        nir_push_if(b_, nir_ine_imm(b_, nir_iand(b_, mask, get(q.mask)), 0));
        {
            nir_def *first = load_global(at, 4, 32, 16), *rows[3];
            static_assert(offsetof(NmAccelInstance, nodes) == 0 && offsetof(NmAccelInstance, flags) == 12);
            load_rows(at, offsetof(NmAccelInstance, world_to_object), rows);
            set(q.candidate.instance, instance);
            set(q.flags, nir_ior(b_, nir_iand_imm(b_, get(q.flags), 0x00ffffff), nir_ior(b_, nir_iand_imm(b_, nir_channel(b_, first, 3), 0xff000000u), get(q.for_all))));
            set(q.top_depth, get(q.depth));
            set(q.top_node, node);
            set(q.nodes, nir_pack_64_2x32(b_, nir_channels(b_, first, 3)));
            set(q.node, nir_imm_int(b_, 0));
            set(q.origin, transform(rows, get(q.world_origin), true));
            set(q.direction, transform(rows, get(q.world_direction), false));
        }
        nir_pop_if(b_, nullptr);
    }

    // Word 3 has 3 bits for each child that was hit, from bit 8 on, the nearest last, and in its low 5 bits the place of that one.
    static constexpr uint32_t kFirstPlace = 8;
    void inner(const Query &q, nir_def *r, nir_def *hits, nir_def *back_from) {
        nir_def *first = nir_channel(b_, r, 1), *children = nir_channel(b_, r, 3), *nearest = nir_iand_imm(b_, children, 0x1f);
        nir_push_if(b_, nir_ieq_imm(b_, back_from, NM_ACCEL_NO_NODE));
        {
            set(q.node, nir_iadd(b_, first, nir_iand_imm(b_, nir_ushr(b_, children, nearest), 7)));
            nir_push_if(b_, nir_ige_imm(b_, hits, 2));
            {
                nir_def *depth = get(q.depth), *more = nir_iadd_imm(b_, depth, 1);
                nir_store_deref(b_, nir_build_deref_array(b_, nir_build_deref_var(b_, q.stack), nir_iand_imm(b_, depth, kStack - 1)),
                                nir_vec2(b_, first, children), 3);
                set(q.depth, more);
                set(q.lost, nir_imax(b_, get(q.lost), nir_iadd_imm(b_, more, -static_cast<int>(kStack))));
            }
            nir_pop_if(b_, nullptr);
        }
        nir_push_else(b_, nullptr);
        {
            // Back at a node whose entry of the stack is gone: find the child that this came from among those that were hit. x has
            // zeros in its place, and the lowest field of zeros is the lowest that has bit 2 set in (x - ones) & ~x (Hacker's
            // Delight, 6.1, with fields of 3 bits instead of bytes).
            constexpr uint32_t ones = 0b1001001001001001001001u << kFirstPlace;
            nir_def *x = nir_ixor(b_, nir_imul_imm(b_, nir_isub(b_, back_from, first), ones), children);
            nir_def *zero = nir_find_lsb(b_, nir_iand_imm(b_, nir_iand(b_, nir_iadd_imm(b_, x, -static_cast<int64_t>(ones)), nir_inot(b_, x)), ones << 2));
            nir_def *place = nir_iadd_imm(b_, zero, -2);
            // The next one is a place below. There is none below the first. And the child is not in the list at all when a hit has
            // made the ray shorter since: then only nearer ones, which were visited before it, are in the list.
            nir_def *there = nir_iand(b_, nir_ilt(b_, nir_imm_int(b_, kFirstPlace), place), nir_ige(b_, nearest, place));
            nir_def *next = nir_iadd(b_, first, nir_iand_imm(b_, nir_ushr(b_, children, nir_iadd_imm(b_, place, -3)), 7));
            set(q.node, nir_bcsel(b_, there, next, none()));
        }
        nir_pop_if(b_, nullptr);
    }
};

} // namespace nm::air

#endif // NM_AIR_HAS_MESA
