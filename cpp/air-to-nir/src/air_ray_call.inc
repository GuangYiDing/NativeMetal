// SPDX-License-Identifier: MIT
// The AIR functions of ray tracing, on top of air_ray_query.hpp: rays through a primitive_acceleration_structure in a kernel, with
// intersection_query<> and intersection_query<triangle_data>, and with intersector<> and intersector<triangle_data> without a
// table of intersection functions. Everything else is refused by name.
//
// air.intersect.triangle_data is known from programs of macOS. The functions of intersection_query are known by name and from the
// declarations in Metal's header; no program at hand has them. So the arguments are told apart by what they are, and a function
// with others than expected is refused with a description of what it has.

static bool is_ray_call(const std::string &name) {
    return name.compare(0, 14, "air.intersect.") == 0 || name == "air.intersect" || name.find("_intersection_query") != std::string::npos ||
           name.find("_acceleration_structure") != std::string::npos || name.find("null_intersection_function_table") != std::string::npos;
}

struct RayCallArgs {
    std::vector<const AirVal *> pointers;
    std::vector<nir_def *> vectors; // of three floats
    std::vector<nir_def *> t;       // the two floats behind the vectors
    std::vector<nir_def *> words, flags;
    std::string text;
};
static RayCallArgs sort_ray_args(const std::vector<AirVal> &args) {
    RayCallArgs r;
    for (const AirVal &a : args) {
        if (!r.text.empty()) r.text += ", ";
        if (a.is_ptr) {
            r.pointers.push_back(&a);
            r.text += "ptr";
        } else if (!a.ssa) {
            r.text += "?";
        } else {
            r.text += std::to_string(a.ssa->num_components) + "x" + std::to_string(a.ssa->bit_size);
            if (a.ssa->bit_size == 1) r.flags.push_back(a.ssa);
            else if (a.ssa->num_components == 3) r.vectors.push_back(a.ssa);
            else if (a.ssa->bit_size == 32 && r.vectors.size() == 2 && r.t.size() < 2) r.t.push_back(a.ssa);
            else if (a.ssa->bit_size == 32) r.words.push_back(a.ssa);
        }
    }
    return r;
}

// What both ways to start a ray have in common. The words are winding, triangle cull mode, geometry cull mode, opacity cull mode,
// forced opacity, geometry type and, since Metal 3.1, three for curves; accept_any_intersection is the last flag.
bool start_ray(uint32_t query, const RayCallArgs &a, const AirVal *structure, bool no_boxes) {
    if (a.vectors.size() != 2 || a.vectors[0]->bit_size != 32 || a.vectors[1]->bit_size != 32 || a.t.size() != 2 || a.flags.empty() || !structure ||
        (a.words.size() != 6 && a.words.size() != 9))
        return false;
    nir_def *address = points_to_nothing(structure->ptr) ? nir_imm_int64(&b_, 0) : materialize_buffer_va(structure->ptr);
    if (!address) return false;
    RayQueries::Params p;
    p.winding = a.words[0];
    p.triangle_cull = a.words[1];
    p.geometry_cull = a.words[2];
    p.opacity_cull = a.words[3];
    p.forced_opacity = a.words[4];
    p.accept_any = a.flags.back();
    p.no_boxes = no_boxes;
    rays_->reset(query, a.vectors[0], a.vectors[1], a.t[0], a.t[1], address, p);
    return true;
}

bool lower_ray_call(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out) {
    const auto refuse = [&](const std::string &why) { return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + ": " + why); };
    if (!opts_.ray_tracing) return refuse("ray tracing is off");
    if (entry_.stage != AirStage::Compute || !opts_.bindless || !compiler_->info->props.has_ray_intersection) return refuse("only in kernels, and on a GPU with rays");
    if (!rays_) rays_ = std::make_unique<RayQueries>(&b_);
    const RayCallArgs a = sort_ray_args(args);
    const auto unexpected = [&] { return refuse("unexpected arguments (" + a.text + ")"); };

    if (name == "air.get_null_intersection_function_table" || name == "air.get_null_primitive_acceleration_structure") {
        out = make_zero_val(inst.type_id);
        return true;
    }
    if (name == "air.is_null_primitive_acceleration_structure" || name == "air.is_null_intersection_function_table") {
        if (a.pointers.size() != 1) return unexpected();
        const PointerRef &p = a.pointers[0]->ptr;
        nir_def *address = points_to_nothing(p) ? nir_imm_int64(&b_, 0) : materialize_buffer_va(p);
        if (!address) return unexpected();
        out.ssa = nir_ieq_imm(&b_, address, 0);
        return true;
    }

    if (starts_with(name, "air.intersect")) {
        const bool triangle_data = name == "air.intersect.triangle_data";
        if (!triangle_data && name != "air.intersect") return refuse("only rays through triangles, without instances, motion and curves");
        // origin, direction, t_min, t_max, structure, table, payload, size of the payload, words, accept_any
        if (a.pointers.size() != 3) return unexpected();
        if (!points_to_nothing(a.pointers[1]->ptr)) return refuse("tables of intersection functions are not supported");
        if (inst.type_id >= cur_mod_->types.size() || cur_mod_->types[inst.type_id].kind != TypeKind::Struct ||
            cur_mod_->types[inst.type_id].fields.size() != (triangle_data ? 7u : 5u))
            return refuse("unexpected result");
        if (intersector_ == UINT32_MAX) intersector_ = rays_->allocate();
        const uint32_t q = intersector_;
        if (!start_ray(q, a, a.pointers[0], true)) return unexpected();
        rays_->next(q, true);
        // Without a table every triangle counts, and no bounding box does. The result of a ray that hits nothing is that of the
        // constructor of intersection_result: all zero.
        nir_def *type = rays_->type(q, true), *hit = nir_ine_imm(&b_, type, 0);
        nir_def *fields[] = {type, nir_bcsel(&b_, hit, rays_->distance(q, true), nir_imm_float(&b_, 0)), rays_->primitive(q, true), rays_->geometry(q, true),
                             nullptr, rays_->coord(q, true), nir_iand(&b_, hit, rays_->front_facing(q, true))};
        out = make_zero_val(inst.type_id); // Field 4 is a pointer to the data of the primitive: there is none
        for (size_t i = 0; i < out.agg.size(); ++i) if (fields[i]) out.agg[i].ssa = fields[i];
        return true;
    }

    static const std::string query = "_intersection_query";
    const size_t at = name.find(query);
    if (at == std::string::npos) return refuse("only structures of triangles are supported");
    const std::string call = name.substr(4, at - 4), tags = name.substr(at + query.size());
    if (!tags.empty() && tags != ".triangle_data") return refuse("only rays through triangles, without instances and curves");
    if (call == "allocate") {
        out = make_zero_val(inst.type_id);
        if (!out.is_ptr) return refuse("unexpected result");
        out.ptr = PointerRef{};
        out.ptr.kind = PtrKind::RayQuery;
        out.ptr.metal_index = rays_->allocate();
        out.ptr.byte_offset = nir_imm_int(&b_, 0);
        return true;
    }
    if (call == "deallocate") return true;
    if (a.pointers.empty()) return unexpected();
    if (a.pointers[0]->ptr.kind != PtrKind::RayQuery) return refuse("it is not known which of several objects this is");
    const uint32_t q = a.pointers[0]->ptr.metal_index;

    if (call == "reset") {
        RayCallArgs r = a;
        // Before the others comes the mask for instances, which means nothing here
        if (r.words.size() == 7 || r.words.size() == 10) r.words.erase(r.words.begin());
        if (r.pointers.size() != 2 || !start_ray(q, r, r.pointers[1], false)) return unexpected();
        return true;
    }
    if (call == "commit_bounding_box_intersection") {
        if (args.size() != 2 || !args[1].ssa || args[1].ssa->bit_size != 32 || args[1].ssa->num_components != 1) return unexpected();
        rays_->commit_box(q, args[1].ssa);
        return true;
    }
    if (call == "next") { // A number of levels may follow, which only instances have
        out.ssa = rays_->next(q);
        return true;
    }
    if (args.size() != 1) return unexpected();
    if (call == "abort") return rays_->abort(q), true;
    if (call == "commit_triangle_intersection") return rays_->commit_triangle(q), true;
    if (call == "is_candidate_non_opaque_bounding_box") out.ssa = rays_->is_non_opaque_box(q);
    else if (call == "get_candidate_triangle_distance") out.ssa = rays_->distance(q, false);
    else if (call == "get_committed_distance") out.ssa = rays_->distance(q, true);
    else if (call == "get_ray_min_distance") out.ssa = rays_->t_min(q);
    else if (call == "get_world_space_ray_origin") out.ssa = rays_->origin(q);
    else if (call == "get_world_space_ray_direction") out.ssa = rays_->direction(q);
    else for (const bool committed : {false, true}) {
        const std::string which = committed ? "committed_" : "candidate_";
        if (call == "get_" + which + "intersection_type") out.ssa = rays_->type(q, committed);
        else if (call == "get_" + which + "primitive_id") out.ssa = rays_->primitive(q, committed);
        else if (call == "get_" + which + "geometry_id") out.ssa = rays_->geometry(q, committed);
        else if (call == "get_" + which + "triangle_barycentric_coord") out.ssa = rays_->coord(q, committed);
        else if (call == "is_" + which + "triangle_front_facing") out.ssa = rays_->front_facing(q, committed);
        else if (call == "get_" + which + "ray_origin") out.ssa = rays_->origin(q); // Those of the object, which are the world's
        else if (call == "get_" + which + "ray_direction") out.ssa = rays_->direction(q);
    }
    return out.ssa || refuse("not supported");
}
