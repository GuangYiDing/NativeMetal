// SPDX-License-Identifier: MIT
// The AIR functions of ray tracing, on top of air_ray_query.hpp: rays through structures of triangles and bounding boxes and through
// one level of instances of them, with intersection_query and with intersector without a table of intersection functions. Everything
// else (motion, curves, more levels, tables, data of primitives) is refused by name.
//
// The functions of intersector are known from programs of macOS. Those of intersection_query are known by name and from the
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
bool start_ray(uint32_t query, const RayCallArgs &a, const AirVal *structure, nir_def *mask, bool no_boxes) {
    if (a.vectors.size() != 2 || a.vectors[0]->bit_size != 32 || a.vectors[1]->bit_size != 32 || a.t.size() != 2 || a.flags.empty() || !structure ||
        (a.words.size() != 6 && a.words.size() != 9))
        return false;
    nir_def *address = ray_structure(*structure);
    if (!address) return false;
    RayQueries::Params p;
    p.winding = a.words[0];
    p.triangle_cull = a.words[1];
    p.geometry_cull = a.words[2];
    p.opacity_cull = a.words[3];
    p.forced_opacity = a.words[4];
    p.accept_any = a.flags.back();
    p.mask = mask;
    p.no_boxes = no_boxes;
    rays_->reset(query, a.vectors[0], a.vectors[1], a.t[0], a.t[1], address, p);
    return true;
}

// The part of a name behind a function's: ".instancing.triangle_data", as Metal's compiler orders them.
struct RayTags { bool known = true, instancing = false, triangle_data = false, world_space_data = false; };
static RayTags ray_tags(std::string text) {
    RayTags t;
    for (const auto &[name, field] : {std::pair{".instancing", &RayTags::instancing}, std::pair{".triangle_data", &RayTags::triangle_data}, std::pair{".world_space_data", &RayTags::world_space_data}})
        if (starts_with(text, name)) t.*field = true, text.erase(0, std::strlen(name));
    // .extended_limits says that masks may have 32 bits; the structure itself says whether they do.
    t.known = text.empty() || text == ".extended_limits";
    return t;
}
static constexpr const char *kRayTagsThatAreThere = "only instancing with one level, triangle_data, world_space_data and extended_limits are supported";

// The address of a structure, 0 for the null structure
nir_def *ray_structure(const AirVal &v) { return points_to_nothing(v.ptr) ? nir_imm_int64(&b_, 0) : materialize_buffer_va(v.ptr); }

bool store_ray_column(const AirVal &to, nir_def *column) {
    AirVal v;
    v.ssa = column;
    for (const AirType &t : cur_mod_->types) {
        if (t.kind == TypeKind::Vector && t.count == 3 && t.elem_type < cur_mod_->types.size() && cur_mod_->types[t.elem_type].kind == TypeKind::Float)
            v.type_id = static_cast<uint32_t>(&t - cur_mod_->types.data());
    }
    return lower_store(to.ptr, v, 16);
}

bool lower_ray_call(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out) {
    const auto refuse = [&](const std::string &why) { return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + ": " + why); };
    if (!opts_.ray_tracing) return refuse("ray tracing is off");
    if (!opts_.bindless || !compiler_->info->props.has_ray_intersection) return refuse("this GPU has no rays");
    if (!rays_) rays_ = std::make_unique<RayQueries>(&b_);
    const RayCallArgs a = sort_ray_args(args);
    const auto unexpected = [&] { return refuse("unexpected arguments (" + a.text + ")"); };

    if (name == "air.get_null_intersection_function_table" || name == "air.get_null_primitive_acceleration_structure" || name == "air.get_null_instance_acceleration_structure") {
        out = make_zero_val(inst.type_id);
        return true;
    }
    if (name == "air.is_null_primitive_acceleration_structure" || name == "air.is_null_instance_acceleration_structure" || name == "air.is_null_intersection_function_table") {
        nir_def *address = a.pointers.size() == 1 ? ray_structure(*a.pointers[0]) : nullptr;
        if (!address) return unexpected();
        out.ssa = nir_ieq_imm(&b_, address, 0);
        return true;
    }
    if (name == "air.get_instance_count_instance_acceleration_structure") {
        nir_def *address = a.pointers.size() == 1 ? ray_structure(*a.pointers[0]) : nullptr;
        if (!address) return unexpected();
        out.ssa = rays_->instance_count(address);
        return true;
    }
    if (name == "air.get_primitive_acceleration_structure_instance_acceleration_structure") {
        nir_def *address = a.pointers.size() == 1 && a.words.size() == 1 ? ray_structure(*a.pointers[0]) : nullptr;
        if (!address) return unexpected();
        out = make_zero_val(inst.type_id);
        if (!out.is_ptr) return refuse("unexpected result");
        out.ptr = PointerRef{};
        out.ptr.kind = PtrKind::GlobalAddr;
        out.ptr.global_va = rays_->structure_of_instance(address, a.words[0]);
        out.ptr.byte_offset = nir_imm_int(&b_, 0);
        return true;
    }

    if (starts_with(name, "air.intersect.") || name == "air.intersect") {
        const RayTags tags = ray_tags(name.substr(13));
        if (!tags.known) return refuse(kRayTagsThatAreThere);
        // origin, direction, t_min, t_max, structure, with instances a mask, table, payload, size of the payload, words, with
        // instances assume_identity_transforms, accept_any
        if (a.pointers.size() != 3) return unexpected();
        if (!points_to_nothing(a.pointers[1]->ptr)) return refuse("tables of intersection functions are not supported");
        const size_t fields = 5 + (tags.instancing ? 2 : 0) + (tags.triangle_data ? 2 : 0) + (tags.world_space_data ? 8 : 0);
        if (inst.type_id >= cur_mod_->types.size() || cur_mod_->types[inst.type_id].kind != TypeKind::Struct || cur_mod_->types[inst.type_id].fields.size() != fields)
            return refuse("unexpected result");
        RayCallArgs r = a;
        nir_def *mask = nullptr;
        if (tags.instancing) {
            if (r.words.size() != 10) return unexpected();
            mask = r.words[0];
            r.words.erase(r.words.begin());
        }
        uint32_t &q = intersector_[tags.instancing];
        if (q == UINT32_MAX) q = rays_->allocate(tags.instancing);
        if (!start_ray(q, r, a.pointers[0], mask, true)) return unexpected();
        rays_->next(q, true);
        // Without a table every triangle counts, and no bounding box does. The result of a ray that hits nothing is that of the
        // constructor of intersection_result: all zero.
        nir_def *type = rays_->type(q, true), *hit = nir_ine_imm(&b_, type, 0);
        std::vector<nir_def *> values{type, nir_bcsel(&b_, hit, rays_->distance(q, true), nir_imm_float(&b_, 0)), rays_->primitive(q, true), rays_->geometry(q, true),
                                      nullptr}; // A pointer to the data of the primitive: there is none
        if (tags.instancing) values.push_back(rays_->instance(q, true)), values.push_back(rays_->user_instance(q, true));
        if (tags.triangle_data) values.push_back(rays_->coord(q, true)), values.push_back(nir_iand(&b_, hit, rays_->front_facing(q, true)));
        if (tags.world_space_data) for (const bool to_world : {false, true}) {
            if (!tags.instancing) return refuse("world_space_data without instancing");
            nir_def *columns[4];
            rays_->matrix(q, true, to_world, columns);
            values.insert(values.end(), columns, columns + 4);
        }
        out = make_zero_val(inst.type_id);
        for (size_t i = 0; i < out.agg.size(); ++i) if (values[i]) out.agg[i].ssa = values[i];
        return true;
    }

    static const std::string query = "_intersection_query";
    const size_t at = name.find(query);
    if (at == std::string::npos) return refuse("not supported");
    const std::string call = name.substr(4, at - 4);
    const RayTags tags = ray_tags(name.substr(at + query.size()));
    if (!tags.known) return refuse(kRayTagsThatAreThere);
    if (call == "allocate") {
        out = make_zero_val(inst.type_id);
        if (!out.is_ptr) return refuse("unexpected result");
        out.ptr = PointerRef{};
        out.ptr.kind = PtrKind::RayQuery;
        out.ptr.metal_index = rays_->allocate(tags.instancing);
        out.ptr.byte_offset = nir_imm_int(&b_, 0);
        return true;
    }
    if (call == "deallocate") return true;
    if (a.pointers.empty()) return unexpected();
    if (a.pointers[0]->ptr.kind != PtrKind::RayQuery) return refuse("it is not known which of several objects this is");
    const uint32_t q = a.pointers[0]->ptr.metal_index;
    if (rays_->of_instances(q) != tags.instancing) return refuse("an object of another type");

    if (call == "reset") {
        RayCallArgs r = a;
        nir_def *mask = nir_imm_int(&b_, -1);
        // Before the others comes the mask for instances, which means nothing without them
        if (r.words.size() == 7 || r.words.size() == 10) mask = r.words[0], r.words.erase(r.words.begin());
        if (r.pointers.size() != 2 || !start_ray(q, r, r.pointers[1], mask, false)) return unexpected();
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
    if (tags.instancing) for (const bool committed : {false, true}) {
        const std::string which = std::string("get_") + (committed ? "committed_" : "candidate_");
        // The level of the instance follows, and there is only 0
        if (call == which + "instance_id" && args.size() == 2) return out.ssa = rays_->instance(q, committed), true;
        if (call == which + "user_instance_id" && args.size() == 2) return out.ssa = rays_->user_instance(q, committed), true;
        const bool to_world = call == which + "object_to_world_transform";
        if (!to_world && call != which + "world_to_object_transform") continue;
        nir_def *columns[4];
        rays_->matrix(q, committed, to_world, columns);
        if (a.pointers.size() == 5 && args.size() == 5) { // A place for each column
            for (uint32_t c = 0; c < 4; ++c) if (!store_ray_column(*a.pointers[c + 1], columns[c])) return false;
            return true;
        }
        out = make_zero_val(inst.type_id);
        if (args.size() != 1 || out.agg.size() != 4) return unexpected();
        for (uint32_t c = 0; c < 4; ++c) out.agg[c].ssa = columns[c];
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
        else if (call == "get_" + which + "ray_origin") out.ssa = rays_->object_ray(q, committed, false);
        else if (call == "get_" + which + "ray_direction") out.ssa = rays_->object_ray(q, committed, true);
    }
    return out.ssa || refuse("not supported");
}
