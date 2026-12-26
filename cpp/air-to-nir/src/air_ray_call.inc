// SPDX-License-Identifier: MIT
// The AIR functions of ray tracing, on top of air_ray_query.hpp: rays through structures of triangles and bounding boxes and through
// one level of instances of them, with intersection_query and with intersector, which calls the functions of an
// intersection_function_table. What there cannot be in a structure (curves, data of primitives) is answered as if there was none.
// Everything else (motion, more levels, intersection function buffers) is refused by name.
//
// The functions of intersector are known from programs of macOS, those of intersection_query from what Metal's compiler (macOS 27.3)
// makes of a test that calls all of them. The arguments are told apart by what they are, and a function with others than expected is
// refused with a description of what it has.

static bool is_ray_call(const std::string &name) {
    return name.compare(0, 14, "air.intersect.") == 0 || name == "air.intersect" || name.find("_intersection_query") != std::string::npos ||
           name.find("_acceleration_structure") != std::string::npos || name.find("_intersection_function_table") != std::string::npos;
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
    for (size_t i = 5; i < a.words.size(); ++i) p.others[i - 5] = a.words[i];
    p.accept_any = a.flags.back();
    if (a.flags.size() > 1) p.assume_identity = a.flags.front();
    p.mask = mask;
    p.no_boxes = no_boxes;
    rays_->reset(query, a.vectors[0], a.vectors[1], a.t[0], a.t[1], address, p);
    return true;
}

// The part of a name behind a function's: ".instancing.triangle_data", as Metal's compiler orders them.
struct RayTags { bool known = true, instancing = false, triangle_data = false, curve_data = false, world_space_data = false; };
static RayTags ray_tags(std::string text) {
    RayTags t;
    for (const auto &[name, field] : {std::pair{".instancing", &RayTags::instancing}, std::pair{".triangle_data", &RayTags::triangle_data},
                                      std::pair{".curve_data", &RayTags::curve_data}, std::pair{".world_space_data", &RayTags::world_space_data}})
        if (starts_with(text, name)) t.*field = true, text.erase(0, std::strlen(name));
    // .extended_limits says that masks may have 32 bits; the structure itself says whether they do.
    t.known = text.empty() || text == ".extended_limits";
    return t;
}
static constexpr const char *kRayTagsThatAreThere = "only instancing with one level, triangle_data, curve_data, world_space_data and extended_limits are supported";

// The address of a structure or of a table, 0 for the null one. A program may choose between some of them, and none, when it runs.
nir_def *ray_structure(const PointerRef &p) {
    nir_def *null = nir_imm_int64(&b_, 0), *address = null;
    if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
        PointerRef t = *p.sel_true, f = *p.sel_false;
        t.byte_offset = f.byte_offset = p.byte_offset; // One for all places
        nir_def *at = ray_structure(t), *af = ray_structure(f);
        address = at && af ? nir_bcsel(&b_, p.sel_cond, at, af) : nullptr;
    } else if (!points_to_nothing(p)) {
        address = materialize_buffer_va(p);
    }
    return address && p.null_tex_cond ? nir_bcsel(&b_, p.null_tex_cond, null, address) : address;
}
nir_def *ray_structure(const AirVal &v) { return ray_structure(v.ptr); }

bool store_ray_column(const AirVal &to, nir_def *column) {
    AirVal v;
    v.ssa = column;
    for (const AirType &t : cur_mod_->types) {
        if (t.kind == TypeKind::Vector && t.count == 3 && t.elem_type < cur_mod_->types.size() && cur_mod_->types[t.elem_type].kind == TypeKind::Float)
            v.type_id = static_cast<uint32_t>(&t - cur_mod_->types.data());
    }
    return lower_store(to.ptr, v, 16);
}

// ---- Intersection functions

struct IntersectionFunction {
    uint32_t number;
    const LinkedFunctionTarget *target;
    const AirFunction *fn;
    const AirEntryPointMeta *entry;
    bool box;
};

// Those of the pipeline's that a ray with these tags and this payload can call. Metal leaves open what one with others does in a
// table that such a ray uses; here it counts as none.
std::vector<IntersectionFunction> intersection_functions(const RayTags &tags, uint64_t payload_bytes) {
    std::vector<IntersectionFunction> r;
    for (const IntersectionFunctionTarget &f : opts_.intersection_functions) {
        const AirFunction *fn = f.function.module ? f.function.module->find_function_by_name(f.function.entry_name) : nullptr;
        if (!fn || fn->is_declaration) continue;
        for (const AirEntryPointMeta &e : f.function.module->entries) {
            if (e.stage != AirStage::Intersection || e.func_val_id != fn->value_id) continue;
            bool fits = true, box = false, instancing = false;
            for (const std::string &tag : e.intersection_tags) {
                if (tag == "air.bounding_box") box = true;
                else if (tag == "air.instancing") instancing = true;
                else if (tag != "air.triangle" && tag != "air.triangle_data" && tag != "air.curve_data" && tag != "air.world_space_data" && tag != "air.extended_limits") fits = false;
            }
            for (const AirArgMeta &a : e.inputs) if (a.stage_io_tag == "air.payload" && a.type_size != 0 && a.type_size != payload_bytes) fits = false;
            if (fits && instancing == tags.instancing) r.push_back({f.number, &f.function, fn, &e, box});
        }
    }
    return r;
}

// One argument of an intersection function that is called for the candidate of query q. v has its type and is zero.
bool intersection_argument(const AirArgMeta &a, uint32_t type_id, uint32_t q, bool instancing, nir_def *table, const PointerRef &payload, AirVal &v) {
    if (a.kind == AirArgKind::Buffer || a.kind == AirArgKind::ArgumentBuffer) { // As the table has it
        uint32_t n = a.location_index;
        (void)eval_static_global_u32(a.location_index_global_val_id, n);
        if (n >= NM_ACCEL_TABLE_BUFFERS) return fail_unsupported_arg(a);
        PointerRef p;
        p.kind = PtrKind::GlobalAddr;
        p.global_va = rays_->table_buffer(table, nir_imm_int(&b_, static_cast<int>(n)));
        p.byte_offset = nir_imm_int(&b_, 0);
        p.access = a.access ? a.access : static_cast<uint32_t>(NM_AIR_ACCESS_READ);
        p.address_space = a.address_space;
        p.is_constant_space = a.address_space == 2;
        if (!v.is_ptr) return lower_load(p, type_id, a.type_align ? a.type_align : 4, v);
        p.pointee_tid = v.ptr.pointee_tid;
        v.ptr = p;
        return true;
    }
    const std::string &word = a.stage_io_tag;
    if (word == "air.payload") {
        if (!v.is_ptr) return fail_unsupported_arg(a);
        const uint32_t pointee = v.ptr.pointee_tid;
        v.ptr = payload;
        v.ptr.pointee_tid = pointee;
        return true;
    }
    if (word == "air.primitive_data") return true; // There is none
    const bool to_world = word == "air.object_to_world_transform";
    if (to_world || word == "air.world_to_object_transform") {
        if (!instancing || !v.is_ptr) return fail_unsupported_arg(a);
        nir_def *columns[4];
        rays_->matrix(q, false, to_world, columns);
        // Metal's compiler passes it as ptr byval([4 x <3 x float>]): private memory of the function, in which a column has 16 bytes
        nir_variable *memory = create_temp_var(glsl_array_type(glsl_uint_type(), 16, 0), "rq_matrix");
        for (uint32_t i = 0; i < 12; ++i)
            nir_store_deref(&b_, nir_build_deref_array_imm(&b_, nir_build_deref_var(&b_, memory), i / 3 * 4 + i % 3), nir_channel(&b_, columns[i / 3], i % 3), 1);
        PointerRef p;
        p.kind = PtrKind::LocalAlloca;
        p.pointee_tid = v.ptr.pointee_tid;
        p.byte_offset = nir_imm_int(&b_, 0);
        p.local_var = memory;
        v.ptr = p;
        return true;
    }
    nir_def *s = nullptr;
    if (word == "air.origin") s = rays_->object_ray(q, false, false);
    else if (word == "air.direction") s = rays_->object_ray(q, false, true);
    else if (word == "air.world_space_origin") s = rays_->origin(q);
    else if (word == "air.world_space_direction") s = rays_->direction(q);
    else if (word == "air.min_distance") s = rays_->t_min(q);
    else if (word == "air.max_distance") s = rays_->distance(q, true); // The nearest until now
    else if (word == "air.distance") s = rays_->distance(q, false);
    else if (word == "air.primitive_id") s = rays_->primitive(q, false);
    else if (word == "air.geometry_id") s = rays_->geometry(q, false);
    else if (word == "air.barycentric_coord") s = rays_->coord(q, false);
    else if (word == "air.front_facing") s = rays_->front_facing(q, false);
    else if (word == "air.opaque_primitive") s = rays_->is_opaque(q);
    else if (word == "air.geometry_intersection_function_table_offset") s = rays_->geometry_table_offset(q);
    else if (word == "air.curve_parameter") s = nir_imm_float(&b_, 0);
    else if (instancing && word == "air.instance_id") s = rays_->instance(q, false);
    else if (instancing && word == "air.user_instance_id") s = rays_->user_instance(q, false);
    else if (word == "air.instance_intersection_function_table_offset") s = instancing ? rays_->instance_table_offset(q) : nir_imm_int(&b_, 0);
    if (!s || !v.ssa) return fail_unsupported_arg(a);
    v.ssa = cast_sysval_to_type(s, type_id);
    return true;
}

// What an intersection function has decided about the candidate
struct IntersectionDecision { nir_variable *accept, *distance, *go_on; };

bool call_intersection_function(const IntersectionFunction &f, uint32_t q, bool instancing, nir_def *table, const PointerRef &payload, const IntersectionDecision &d) {
    const AirModule *module = cur_mod_;
    const auto *constants = cur_func_constants_;
    cur_mod_ = f.target->module.get();
    cur_func_constants_ = &f.target->func_constants;
    std::vector<AirVal> args;
    for (uint32_t t : f.fn->arg_type_ids) args.push_back(make_zero_val(t));
    bool ok = true;
    for (const AirArgMeta &a : f.entry->inputs)
        if (ok && !a.unused && a.arg_index < args.size()) ok = intersection_argument(a, f.fn->arg_type_ids[a.arg_index], q, instancing, table, payload, args[a.arg_index]);
    cur_mod_ = module;
    cur_func_constants_ = constants;
    AirVal result; // Of no type in this module
    if (!ok || !inline_call_target(*f.target->module, *f.fn, args, UINT32_MAX, result, &f.target->func_constants)) return false;
    for (const AirOutputMeta &o : f.entry->outputs) {
        const AirVal *v = !result.is_agg ? &result : o.struct_elem_index < result.agg.size() ? &result.agg[o.struct_elem_index] : nullptr;
        nir_variable *to = o.stage_io_tag == "air.accept_intersection" ? d.accept : o.stage_io_tag == "air.distance" ? d.distance : o.stage_io_tag == "air.continue_search" ? d.go_on : nullptr;
        if (!to || !v || !v->ssa) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, f.fn->name + ": unexpected result " + o.stage_io_tag);
        nir_store_var(&b_, to, to != d.distance && v->ssa->bit_size != 1 ? nir_i2b(&b_, v->ssa) : v->ssa, 1);
    }
    return true;
}

// The loop of an intersector with a table of functions: every candidate goes to the function of its geometry in its instance. Without
// one a triangle counts and a bounding box does not.
bool ask_intersection_functions(const std::vector<IntersectionFunction> &functions, uint32_t q, bool instancing, nir_def *table, const PointerRef &payload) {
    const IntersectionDecision d{nir_local_variable_create(b_.impl, glsl_bool_type(), "rq_accept"), nir_local_variable_create(b_.impl, glsl_float_type(), "rq_box_distance"),
                                 nir_local_variable_create(b_.impl, glsl_bool_type(), "rq_go_on")};
    nir_push_loop(&b_);
    nir_push_if(&b_, nir_inot(&b_, rays_->next(q)));
    nir_jump(&b_, nir_jump_break);
    nir_pop_if(&b_, nullptr);
    nir_def *box = nir_ieq_imm(&b_, rays_->type(q, false), 2), *place = rays_->geometry_table_offset(q);
    if (instancing) place = nir_iadd(&b_, place, rays_->instance_table_offset(q));
    nir_def *number = rays_->table_function(table, place);
    nir_store_var(&b_, d.accept, nir_inot(&b_, box), 1);
    nir_store_var(&b_, d.distance, rays_->distance(q, false), 1);
    nir_store_var(&b_, d.go_on, nir_imm_true(&b_), 1);
    for (const IntersectionFunction &f : functions) {
        nir_push_if(&b_, nir_iand(&b_, nir_ieq_imm(&b_, number, f.number), f.box ? box : nir_inot(&b_, box)));
        if (!call_intersection_function(f, q, instancing, table, payload, d)) return false;
        nir_pop_if(&b_, nullptr);
    }
    nir_push_if(&b_, nir_load_var(&b_, d.accept));
    nir_def *of_triangle = nir_imm_true(&b_);
    nir_push_if(&b_, box);
    nir_def *in_range = rays_->commit_box(q, nir_load_var(&b_, d.distance));
    nir_push_else(&b_, nullptr);
    rays_->commit_triangle(q);
    nir_pop_if(&b_, nullptr);
    // A distance outside of min_distance to max_distance makes the results undefined, says Metal's specification (5.2.3.8). The choice
    // here: such a hit is none, as with commit_bounding_box_intersection(), so it does not end the search either.
    nir_def *counts = nir_if_phi(&b_, in_range, of_triangle);
    nir_push_if(&b_, nir_iand(&b_, counts, nir_inot(&b_, nir_load_var(&b_, d.go_on))));
    rays_->abort(q);
    nir_pop_if(&b_, nullptr);
    nir_pop_if(&b_, nullptr);
    nir_pop_loop(&b_, nullptr);
    return true;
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
    // The program's handle as a number, and one that only this structure has
    if (starts_with(name, "air.get_resource_id_") || starts_with(name, "air.get_unique_identifier_")) {
        nir_def *address = a.pointers.size() == 1 && args.size() == 1 ? ray_structure(*a.pointers[0]) : nullptr;
        if (!address) return unexpected();
        out = make_zero_val(inst.type_id);
        AirVal *v = &out;
        while (v->is_agg && v->agg.size() == 1) v = &v->agg[0];
        if (!v->ssa || v->ssa->bit_size != 64) return refuse("unexpected result");
        v->ssa = address;
        return true;
    }
    static const std::string of_table = "_intersection_function_table";
    if (const size_t at = name.find(of_table); at != std::string::npos) { // The type of a pointer may follow: ".p1i8"
        const std::string call = name.substr(4, at - 4);
        nir_def *table = a.pointers.empty() ? nullptr : ray_structure(*a.pointers[0]);
        if (!table) return unexpected();
        if (call == "get_size" && args.size() == 1) return out.ssa = rays_->table_count(table), true;
        if (call == "get_buffer" && a.pointers.size() <= 2 && a.words.size() == 1) { // The other pointer is only a type
            out = make_zero_val(inst.type_id);
            if (!out.is_ptr) return refuse("unexpected result");
            const uint32_t pointee = out.ptr.pointee_tid;
            out.ptr = PointerRef{};
            out.ptr.kind = PtrKind::GlobalAddr;
            out.ptr.pointee_tid = pointee;
            out.ptr.global_va = rays_->table_buffer(table, a.words[0]);
            out.ptr.byte_offset = nir_imm_int(&b_, 0);
            return true;
        }
        if (call == "set_buffer" && a.pointers.size() == 2 && a.words.size() == 1) {
            nir_def *address = ray_structure(*a.pointers[1]);
            if (!address) return refuse("the address of this buffer is not known");
            struct _nir_store_global_indices i{};
            i.write_mask = 1;
            i.align_mul = 8;
            note_global_write();
            _nir_build_store_global(&b_, address, rays_->table_buffer_place(table, a.words[0]), i);
            return true;
        }
        return refuse("not supported");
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
        const size_t fields = 5 + (tags.instancing ? 2 : 0) + (tags.triangle_data ? 2 : 0) + (tags.curve_data ? 1 : 0) + (tags.world_space_data ? 8 : 0);
        if (inst.type_id >= cur_mod_->types.size() || cur_mod_->types[inst.type_id].kind != TypeKind::Struct || cur_mod_->types[inst.type_id].fields.size() != fields)
            return refuse("unexpected result");
        RayCallArgs r = a;
        nir_def *mask = nullptr;
        if (tags.instancing) {
            if (r.words.size() != 10) return unexpected();
            mask = r.words[0];
            r.words.erase(r.words.begin());
        }
        std::vector<IntersectionFunction> functions;
        nir_def *table = nullptr;
        if (!points_to_nothing(a.pointers[1]->ptr)) {
            uint64_t payload_bytes = 0;
            for (const AirVal &v : args) if (!v.is_ptr && v.ssa && v.ssa->bit_size == 64 && !eval_const_u64(v.ssa, payload_bytes)) return refuse("a payload of unknown size");
            table = ray_structure(*a.pointers[1]);
            if (!table) return refuse("the address of the table is not known");
            functions = intersection_functions(tags, payload_bytes);
        }
        const bool ask = !functions.empty(); // Without functions every triangle counts, and no bounding box does.
        uint32_t &q = intersector_[tags.instancing][ask];
        if (q == UINT32_MAX) q = rays_->allocate(tags.instancing, ask);
        if (!start_ray(q, r, a.pointers[0], mask, !ask)) return unexpected();
        if (!ask) rays_->next(q, true);
        else if (!ask_intersection_functions(functions, q, tags.instancing, table, a.pointers[2]->ptr)) return false;
        // The result of a ray that hits nothing is that of the constructor of intersection_result: all zero.
        nir_def *type = rays_->type(q, true), *hit = nir_ine_imm(&b_, type, 0);
        std::vector<nir_def *> values{type, nir_bcsel(&b_, hit, rays_->distance(q, true), nir_imm_float(&b_, 0)), rays_->primitive(q, true), rays_->geometry(q, true),
                                      nullptr}; // A pointer to the data of the primitive: there is none
        if (tags.instancing) values.push_back(rays_->instance(q, true)), values.push_back(rays_->user_instance(q, true));
        if (tags.triangle_data) values.push_back(rays_->coord(q, true)), values.push_back(nir_iand(&b_, hit, rays_->front_facing(q, true)));
        if (tags.curve_data) values.push_back(nullptr);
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
        // The level of the instance follows only when there can be several (Apple's compiler leaves it out, the header has it)
        if (call == which + "instance_id" && args.size() <= 2) return out.ssa = rays_->instance(q, committed), true;
        if (call == which + "user_instance_id" && args.size() <= 2) return out.ssa = rays_->user_instance(q, committed), true;
        const bool to_world = call == which + "object_to_world_transform";
        if (!to_world && call != which + "world_to_object_transform") continue;
        nir_def *columns[4];
        rays_->matrix(q, committed, to_world, columns);
        if (a.pointers.size() == 5 && args.size() <= 6) { // A place for each column
            for (uint32_t c = 0; c < 4; ++c) if (!store_ray_column(*a.pointers[c + 1], columns[c])) return false;
            return true;
        }
        out = make_zero_val(inst.type_id);
        if (args.size() != 1 || out.agg.size() != 4) return unexpected();
        for (uint32_t c = 0; c < 4; ++c) out.agg[c].ssa = columns[c];
        return true;
    }
    if (args.size() != 1) return unexpected();
    if (call == "get_intersection_params") { // A structure of what start_ray() got: the words, with instances assume_identity_transforms, accept_any_intersection
        out = make_zero_val(inst.type_id);
        if (out.agg.size() != RayQueries::kParams + (tags.instancing ? 2u : 1u)) return refuse("unexpected result");
        for (uint32_t i = 0; i < RayQueries::kParams; ++i) out.agg[i].ssa = rays_->param(q, i);
        if (tags.instancing) out.agg[RayQueries::kParams].ssa = rays_->assumes_identity(q);
        out.agg.back().ssa = rays_->accepts_any(q);
        return true;
    }
    if (call == "commit_curve_intersection") return true; // No candidate is one
    if (call == "get_candidate_primitive_data" || call == "get_committed_primitive_data") {
        out = make_zero_val(inst.type_id);
        return out.is_ptr || refuse("unexpected result");
    }
    if (call == "abort") return rays_->abort(q), true;
    if (call == "commit_triangle_intersection") return rays_->commit_triangle(q), true;
    if (call == "is_candidate_non_opaque_bounding_box") out.ssa = rays_->is_non_opaque_box(q);
    else if (call == "get_candidate_triangle_distance") out.ssa = rays_->distance(q, false);
    else if (call == "get_committed_distance") out.ssa = rays_->distance(q, true);
    else if (call == "get_ray_min_distance") out.ssa = rays_->t_min(q);
    else if (call == "get_world_space_ray_origin") out.ssa = rays_->origin(q);
    else if (call == "get_world_space_ray_direction") out.ssa = rays_->direction(q);
    else if (call == "get_candidate_curve_distance" || call == "get_candidate_curve_parameter" || call == "get_committed_curve_parameter") out.ssa = nir_imm_float(&b_, 0);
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
