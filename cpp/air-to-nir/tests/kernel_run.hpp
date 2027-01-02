// SPDX-License-Identifier: BSD-2-Clause-Patent
// A kernel "for every thread i: out[i] = body(in0[i], in1[i], ...)", built as AIR, compiled by the real pipeline for an Adreno and
// run on the CPU just before ir3 takes over (nir_exec.hpp).
#pragma once

#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir_internal.hpp"
#include "mod_builder.hpp"
#include "nir_exec.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace nm::air::test {

// The driver's compiler (air_to_nir_cabi.cpp) for one chip; it lives as long as the process.
inline struct ir3_compiler *test_compiler(uint32_t chip) {
    struct Destroy { void operator()(struct ir3_compiler *c) const { ir3_compiler_destroy(c); } };
    struct Made { struct fd_dev_info info{}; std::unique_ptr<struct ir3_compiler, Destroy> compiler; }; // The compiler keeps a pointer to info
    static std::map<uint32_t, Made> made;
    auto &[info, c] = made[chip];
    if (c) return c.get();
    glsl_type_singleton_init_or_ref();
    struct fd_dev_id id{};
    id.chip_id = chip;
    info = *fd_dev_info_raw(&id);
    info.props.load_shader_consts_via_preamble = false;
    struct ir3_compiler_options opts{};
    opts.disable_cache = true;
    opts.push_ubo_with_preamble = true;
    opts.bindless_fb_read_descriptor = -1;
    opts.bindless_fb_read_slot = -1;
    opts.storage_16bit = info.props.storage_16bit;
    opts.storage_8bit = false;
    opts.uche_trap_base = 0x0001fffffffff000ull;
    c.reset(new_ir3_compiler(&id, &info, &opts));
    return c.get();
}

// The A7XX has no slots for single levels of the textures in the heap.
inline bool has_level_slots(uint32_t chip) { return chip != NM_AIR_CHIP_ADRENO_740 && chip != NM_AIR_CHIP_ADRENO_750; }

// NM_AIR_TEST_CHIP=43050a01 runs the tests that name no chip on the Adreno 740.
inline uint32_t default_chip() {
    const char *e = std::getenv("NM_AIR_TEST_CHIP");
    return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 16)) : NM_AIR_CHIP_ADRENO_829;
}

enum class Scalar : uint8_t { Int, BF16, F16, F32 };
struct Type {
    Scalar s = Scalar::Int;
    uint32_t bits = 32; // Of an integer: 1 to 128
    uint32_t n = 1;
    bool operator<(const Type &o) const { return std::tie(s, bits, n) < std::tie(o.s, o.bits, o.n); }
    uint32_t scalar_bytes() const { return bits <= 8 ? 1u : bits <= 16 ? 2u : bits <= 32 ? 4u : 8u; }
    uint32_t bytes() const { return scalar_bytes() * (n == 3 ? 4 : n); }
    Type of(uint32_t lanes) const { return {s, bits, lanes}; }
};
constexpr Type I1{Scalar::Int, 1}, I8{Scalar::Int, 8}, I16{Scalar::Int, 16}, I32{Scalar::Int, 32}, I64{Scalar::Int, 64};
constexpr Type BF16{Scalar::BF16, 16}, F16{Scalar::F16, 16}, F32{Scalar::F32, 32};

using Bytes = std::vector<uint8_t>;
template <class T> Bytes to_bytes(const std::vector<T> &v) {
    Bytes b(v.size() * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}
template <class T> std::vector<T> from_bytes(const Bytes &b) {
    std::vector<T> v(b.size() / sizeof(T));
    if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
    return v;
}

constexpr uint32_t kFast = 0xFEu; // The bits LLVM's "fast" sets in a bitcode record

class Kernel {
public:
    using Values = std::vector<uint32_t>; // Value ids
    using Body = std::function<Values(Kernel &, const Values &)>;

    bool fast_math = false;           // The module is compiled with fast math
    bool hardware = false;            // NirExec::hardware
    uint32_t workgroup = 64;
    uint32_t first_workgroup = 0;     // Of a row of threads; out has nothing from those before it
    std::array<uint32_t, 3> grid{};         // Threads to dispatch, instead of a row of count threads; thread i is the one at i in x, y, z order
    std::array<uint32_t, 3> grid_group{};   // and their threadgroups' size
    uint32_t wave = 64;               // Lanes of the hardware's wave: 64 or, not on every chip, 128
    std::vector<AirArgKind> builtins; // uint arguments after the inputs
    std::vector<AirArgKind> builtins3; // uint3 arguments after those
    struct StageInArg { AirArgKind kind; uint32_t location; Type type; const char *type_name; };
    std::vector<StageInArg> stage_in; // Arguments after those
    const NmAirStageIn *stage_in_from = nullptr; // LoweringOptions::stage_in
    std::map<uint32_t, Bytes> memory; // Buffers that no argument names. 31 is the table of the others' addresses
    bool input_is_constant = false;   // Input 0 is a `constant` array of 64 KiB
    bool input_is_argbuf = false;     // Input 0 is a `device` argument buffer
    uint32_t global_buffers = 0;      // LoweringOptions::global_addr_buffer_mask
    std::vector<uint32_t> structures; // Arguments primitive_acceleration_structure [[buffer(n)]], whose bytes are in memory
    std::set<uint32_t> of_instances;  // and those of them that are instance_acceleration_structure
    std::vector<uint32_t> tables;     // Arguments intersection_function_table [[buffer(n)]], behind the structures, whose bytes are in memory
    std::vector<IntersectionFunctionTarget> functions; // LoweringOptions::intersection_functions
    std::map<uint32_t, Bytes> memory_after; // What the last run has made of memory
    bool ray_tracing = false;         // LoweringOptions::ray_tracing
    uint32_t xr10_colors = 0;         // LoweringOptions::xr10_color_mask
    uint64_t rays_tested = 0, leaves_again = 0; // NirExec's, of the last run
    struct TextureArg { Texture texture; uint32_t access = 1; bool shader_write = true; }; // access: 0 sample, 1 read, 2 write, 3 read_write; shader_write: MTLTextureUsageShaderWrite
    std::vector<TextureArg> textures; // [[texture(n)]]; run() writes to them
    bool texture_levels = true;       // LoweringOptions::texture_level_slots
    bool textures_in_heap = false;    // The textures are not arguments: they are in the heap, one right after the other, and heap_id(n) is their resource id
    bool vertex = false;              // A vertex function: its argument is the number of the vertex, then the structures; out[0] the position and the rest user(locn0), ...
    bool fragment = false;            // A fragment function: its arguments are the structures, out its colors. Not together with `vertex`
    bool invariant = false;           // [[position, invariant]]
    uint32_t chip = default_chip();
    LoweringResult compiled;          // Of the last run
    std::set<uint64_t> constant_buffers; // and the buffers that it read through the descriptor of a constant buffer

    uint32_t type(Type t) {
        auto it = types_.find(t);
        if (it != types_.end()) return it->second;
        uint32_t id = 0;
        if (t.n > 1) id = mb_->t_vec(type(t.of(1)), t.n);
        else if (t.s == Scalar::Int) id = mb_->t_int(t.bits);
        else if (t.s == Scalar::F16) id = mb_->t_half();
        else if (t.s == Scalar::F32) id = mb_->t_float();
        else {
            AirType b;
            b.kind = TypeKind::BFloat16;
            id = mb_->add_type(b);
        }
        return types_[t] = id;
    }
    uint32_t pointer(Type t, uint32_t address_space) {
        const auto key = std::make_pair(t, address_space);
        auto it = pointers_.find(key);
        return it != pointers_.end() ? it->second : pointers_[key] = mb_->t_ptr(type(t), address_space);
    }
    uint32_t constant(Type t, uint64_t bits) { // The same in every lane; an integer of up to 64 bits as LLVM stores it: sign-extended
        if (t.s == Scalar::Int && t.bits < 64) bits = static_cast<uint64_t>(static_cast<int64_t>(bits << (64 - t.bits)) >> (64 - t.bits));
        const auto key = std::make_pair(t, bits);
        auto it = constants_.find(key);
        if (it != constants_.end()) return it->second;
        const uint32_t tid = type(t);
        const uint32_t v = t.n > 1 ? mb_->add_const_agg(tid, Values(t.n, constant(t.of(1), bits)))
                         : t.s == Scalar::Int ? mb_->add_const_int(tid, bits) : mb_->add_const_float_bits(tid, bits);
        if (t.s == Scalar::Int && t.bits > 64 && t.n == 1) mb_->mod.constants.back().data.assign(1, bits); // Bitcode leaves out the upper words that are zero
        return constants_[key] = v;
    }
    uint32_t call(const std::string &name, Type ret, const Values &args, const std::vector<Type> &arg_types, uint32_t flags = 0) {
        return call(name, type(ret), args, arg_types, flags);
    }
    uint32_t call(const std::string &name, uint32_t ret_type, const Values &args, const std::vector<Type> &arg_types, uint32_t flags) {
        auto it = callees_.find(name);
        if (it == callees_.end()) {
            Values t;
            for (const Type &a : arg_types) t.push_back(type(a));
            it = callees_.emplace(name, mb_->add_func(name, mb_->t_fn(ret_type, t), true)).first;
        }
        AirInst c{};
        c.kind = InstKind::Call;
        c.type_id = ret_type;
        c.aux_type_id = mb_->mod.functions[it->second].func_type_id;
        c.flags = flags;
        c.callee_val_id = mb_->mod.functions[it->second].value_id;
        c.operands = args;
        if (ret_type != void_) return emit(c);
        emit_void(c);
        return 0;
    }
    // With types that Type has no name for: pointers and structures
    uint32_t call_ids(const std::string &name, uint32_t ret_type, const Values &args, const Values &arg_types) {
        if (!callees_.count(name)) callees_.emplace(name, mb_->add_func(name, mb_->t_fn(ret_type, arg_types), true));
        return call(name, ret_type, args, {}, 0);
    }
    uint32_t structure_type(const Values &fields) {
        auto it = structs_.find(fields);
        return it != structs_.end() ? it->second : structs_[fields] = mb_->t_struct(fields);
    }
    uint32_t null(uint32_t type_id) {
        auto it = nulls_.find(type_id);
        return it != nulls_.end() ? it->second : nulls_[type_id] = mb_->add_const_null(type_id);
    }
    uint32_t void_type() const { return void_; }
    void call_void(const std::string &name, const Values &args, const std::vector<Type> &arg_types) { call(name, void_, args, arg_types, 0); }
    // A function that returns { first, second }, and one of the two.
    uint32_t call_pair(const std::string &name, Type first, Type second, const Values &args, const std::vector<Type> &arg_types) {
        const auto key = std::make_pair(first, second);
        auto it = pairs_.find(key);
        if (it == pairs_.end()) it = pairs_.emplace(key, mb_->t_struct({type(first), type(second)})).first;
        return call(name, it->second, args, arg_types, 0);
    }
    uint32_t extract(uint32_t pair, uint32_t field, Type t) { return extract_at(pair, {field}, t); }
    uint32_t extract_at(uint32_t from, const Values &fields, Type t) {
        AirInst e{};
        e.kind = InstKind::ExtractValue;
        e.type_id = type(t);
        e.operands = {from};
        e.indices = fields;
        return emit(e);
    }
    uint32_t extract_as(uint32_t from, const Values &fields, uint32_t type_id) {
        AirInst e{};
        e.kind = InstKind::ExtractValue;
        e.type_id = type_id;
        e.operands = {from};
        e.indices = fields;
        return emit(e);
    }
    uint32_t op(InstKind kind, uint32_t opcode, Type ret, const Values &args, uint32_t flags = 0) {
        AirInst i{};
        i.kind = kind;
        i.opcode = opcode;
        i.type_id = type(ret);
        i.flags = flags;
        i.operands = args;
        return emit(i);
    }
    // As the driver's gpuResourceID: the slot, and in the high word how many slots with a level each follow it.
    uint32_t heap_levels(uint32_t n) const {
        const TextureArg &t = textures[n];
        return has_level_slots(chip) && t.shader_write && (t.texture.dim == 4 || t.texture.levels.size() > 1) ? static_cast<uint32_t>(t.texture.levels.size()) : 0;
    }
    uint32_t heap_slot(uint32_t n) const { return n ? heap_slot(n - 1) + 1 + heap_levels(n - 1) : 1; }
    uint64_t heap_id(uint32_t n) const { return heap_slot(n) | uint64_t(heap_levels(n)) << 32; }
    uint32_t to_pointer(uint32_t address, uint32_t address_space) {
        AirInst i{};
        i.kind = InstKind::Cast;
        i.opcode = 10;
        i.type_id = pointer(I8, address_space);
        i.operands = {address};
        return emit(i);
    }
    uint32_t bin(uint32_t opcode, Type t, uint32_t a, uint32_t b, uint32_t flags = 0) { return op(InstKind::BinOp, opcode, t, {a, b}, flags); }
    uint32_t cast(uint32_t opcode, Type to, uint32_t a) { return op(InstKind::Cast, opcode, to, {a}); }
    uint32_t splat(uint32_t v, Type to) {
        for (uint32_t i = 0, all = constant(to, 0); ; all = op(InstKind::InsertElement, 0, to, {all, v, constant(I32, i++)}))
            if (i == to.n) return all;
    }
    uint32_t local(Type t) {
        AirInst a{};
        a.kind = InstKind::Alloca;
        a.type_id = pointer(t, 0);
        a.aux_type_id = type(t);
        return emit(a);
    }
    // Pointers as values: a choice between two, and a local array of n of them
    uint32_t choose(uint32_t cond, uint32_t yes, uint32_t no, uint32_t type_id) {
        AirInst s{};
        s.kind = InstKind::Select;
        s.type_id = type_id;
        s.operands = {cond, yes, no};
        return emit(s);
    }
    uint32_t local_pointers(uint32_t type_id, uint32_t n) {
        AirInst a{};
        a.kind = InstKind::Alloca;
        a.aux_type_id = mb_->t_arr(type_id, n);
        a.type_id = mb_->t_ptr(a.aux_type_id, 0);
        return emit(a);
    }
    uint32_t load_pointer(uint32_t type_id, uint32_t ptr) {
        AirInst l{};
        l.kind = InstKind::Load;
        l.type_id = type_id;
        l.alignment = 8;
        l.operands = {ptr};
        return emit(l);
    }
    uint32_t gep(Type pointee, uint32_t ptr, uint32_t byte_offset, uint32_t address_space) {
        AirInst g{};
        g.kind = InstKind::Gep;
        g.type_id = pointer(pointee, address_space);
        g.aux_type_id = type(I8);
        g.operands = {ptr, byte_offset};
        return emit(g);
    }
    // The address that LLVM's getelementptr with these indices gives; `source` is the type that the first one counts.
    uint32_t element(uint32_t source, uint32_t ptr, const Values &indices, uint32_t pointee, uint32_t address_space) {
        AirInst g{};
        g.kind = InstKind::Gep;
        g.type_id = pointer_to(pointee, address_space);
        g.aux_type_id = source;
        g.operands = {ptr};
        g.operands.insert(g.operands.end(), indices.begin(), indices.end());
        return emit(g);
    }
    uint32_t array_of(uint32_t type_id, uint32_t n) {
        const auto key = std::make_pair(type_id, n);
        auto it = arrays_.find(key);
        return it != arrays_.end() ? it->second : arrays_[key] = mb_->t_arr(type_id, n);
    }
    uint32_t pointer_to(uint32_t type_id, uint32_t address_space) {
        const auto key = std::make_pair(type_id, address_space);
        auto it = pointers_to_.find(key);
        return it != pointers_to_.end() ? it->second : pointers_to_[key] = mb_->t_ptr(type_id, address_space);
    }
    uint32_t local_of(uint32_t type_id) {
        AirInst a{};
        a.kind = InstKind::Alloca;
        a.type_id = pointer_to(type_id, 0);
        a.aux_type_id = type_id;
        return emit(a);
    }
    // A variable of the module; `make` is called once and gives its first value.
    uint32_t global(const std::string &name, uint32_t type_id, uint32_t address_space, const std::function<uint32_t(ModBuilder &)> &make) {
        auto it = globals_.find(name);
        if (it != globals_.end()) return it->second;
        const uint32_t first = make ? make(*mb_) + 1 : 0;
        return globals_[name] = mb_->add_global(name, type_id, address_space, first);
    }
    uint32_t load(Type t, uint32_t ptr, uint32_t align = 0) {
        AirInst l{};
        l.kind = InstKind::Load;
        l.type_id = type(t);
        l.alignment = align;
        l.operands = {ptr};
        return emit(l);
    }
    void store(uint32_t ptr, uint32_t v, uint32_t align = 0) {
        AirInst s{};
        s.kind = InstKind::Store;
        s.alignment = align;
        s.operands = {ptr, v};
        emit_void(s);
    }

    // Blocks: the body starts in block 0; what follows it goes to the block it ends in.
    uint32_t block() {
        std::vector<AirBasicBlock> &b = mb_->mod.functions[fidx_].blocks;
        b.emplace_back();
        b.back().index = static_cast<uint32_t>(b.size()) - 1;
        return b.back().index;
    }
    void at(uint32_t block) { block_ = block; }
    void branch(uint32_t to) {
        AirInst b{};
        b.kind = InstKind::Br;
        b.br_true_bb = to;
        emit_void(b);
    }
    void branch(uint32_t cond, uint32_t yes, uint32_t no) {
        AirInst b{};
        b.kind = InstKind::Br;
        b.br_is_cond = true;
        b.br_cond_val = cond;
        b.br_true_bb = yes;
        b.br_false_bb = no;
        emit_void(b);
    }
    void switch_on(uint32_t v, uint32_t otherwise, const std::vector<AirSwitchCase> &cases) { // Case values sign-extended
        AirInst b{};
        b.kind = InstKind::Switch;
        b.operands = {v};
        b.br_false_bb = otherwise;
        b.sw_cases = cases;
        emit_void(b);
    }
    uint32_t phi(Type t, const std::vector<AirPhiIncoming> &from) { return phi(type(t), from); }
    uint32_t phi(uint32_t type_id, const std::vector<AirPhiIncoming> &from) {
        AirInst p{};
        p.kind = InstKind::Phi;
        p.type_id = type_id;
        p.phi = from;
        return emit(p);
    }
    void set_phi(uint32_t phi, uint32_t n, uint32_t v) { // An incoming value that did not exist yet when the phi was made
        for (AirBasicBlock &b : mb_->mod.functions[fidx_].blocks)
            for (AirInst &i : b.insts) if (i.kind == InstKind::Phi && i.value_id == phi) i.phi[n].val_id = v;
    }
    uint32_t structure(uint32_t n) const { return params_[params_.size() - (textures_in_heap ? 0 : textures.size()) - tables.size() - structures.size() + n]; }
    uint32_t table(uint32_t n) const { return structure(static_cast<uint32_t>(structures.size()) + n); }
    uint32_t texture(uint32_t n) const { return params_[params_.size() - textures.size() + n]; }
    uint32_t thread() const { return thread_; } // Its number, in a kernel
    uint32_t buffer(uint32_t n) const { return params_[n]; } // Pointer to element 0 of input n, then of output n - inputs

    // Runs the body for count threads. Throws std::runtime_error when the front end refuses it.
    std::vector<Bytes> run(const std::vector<Type> &in, const std::vector<Bytes> &data, const std::vector<Type> &out, uint32_t count, const Body &body,
                           std::vector<Bytes> *inputs_after = nullptr) {
        start_module();
        build(in, out, body); // Constants and callees are numbered before the kernel's own values: the first pass only finds them
        build(in, out, body);
        NirExec exec;
        exec.hardware = hardware;
        exec.subgroup_size = wave;
        exec.workgroup_size = {workgroup, 1, 1};
        exec.first_workgroup = {first_workgroup, 0, 0};
        exec.num_workgroups = {(count + workgroup - 1) / workgroup, 1, 1};
        uint32_t threads = exec.num_workgroups[0] * workgroup;
        if (grid[0]) {
            exec.grid = grid;
            exec.workgroup_size = grid_group;
            for (uint32_t c = 0; c < 3; ++c) exec.num_workgroups[c] = (grid[c] + grid_group[c] - 1) / grid_group[c];
            threads = grid[0] * grid[1] * grid[2];
        }
        if (vertex || fragment) {
            exec.workgroup_size = {count, 1, 1};
            exec.num_workgroups = {1, 1, 1};
        }
        for (size_t i = 0; i < in.size(); ++i) {
            exec.buffers[i] = data[i];
            exec.buffers[i].resize(whole_words(std::max<size_t>(data[i].size(), size_t(threads) * in[i].bytes())));
        }
        for (size_t i = 0; i < out.size(); ++i) exec.buffers[in.size() + i].resize(whole_words(size_t(threads) * out[i].bytes()));
        for (const auto &[slot, bytes] : memory) exec.buffers[slot] = bytes;
        struct Free { void operator()(nir_shader *n) const { ralloc_free(n); } };
        std::unique_ptr<nir_shader, Free> nir; // Of the attempt that was kept
        LoweringOptions opts;
        opts.texture_level_slots = texture_levels && has_level_slots(chip); // As the driver
        opts.tier2_argbuf = textures_in_heap;
        opts.stage_in = stage_in_from;
        opts.global_addr_buffer_mask = global_buffers;
        opts.ray_tracing = ray_tracing;
        opts.xr10_color_mask = xr10_colors;
        opts.fs_desc_set_1 = fragment; // As the driver
        opts.intersection_functions = functions;
        exec.set_of_buffers = fragment;
        opts.capture_disasm = std::getenv("NM_AIR_TEST_ASM") != nullptr;
        opts.inspect_nir = [&](const nir_shader *n) {
            nir.reset(nir_shader_clone(nullptr, n));
            const nir_opt_uub_options narrow{.opt_imul = true}; // The step of ir3 that depends on how large numbers can be
            nir_opt_uub(nir.get(), &narrow);
            nir_index_ssa_defs(nir_shader_get_entrypoint(nir.get()));
        };
        compiled = compile_air_entry_to_ir3(test_compiler(chip), chip, mb_->mod, entry_, opts);
        if (compiled.status != NM_AIR_OK) throw std::runtime_error("refused: " + compiled.error_detail);
        if (std::getenv("NM_AIR_TEST_NIR")) std::fputs(text(nir.get()).c_str(), stderr);
        if (opts.capture_disasm) std::fputs(compiled.disasm_text.c_str(), stderr);
        static Texture empty; // Slot 0 of the heap
        exec.views[2 * NirExec::kSetStep] = {&empty, 0};
        for (uint32_t i = 0; i < textures.size(); ++i) {
            Texture &t = textures[i].texture;
            const uint32_t slot = textures_in_heap ? 2 * NirExec::kSetStep + heap_slot(i) : 32 + i;
            exec.views[slot] = {&t, 0};
            for (uint32_t l = 0; textures_in_heap && l < heap_levels(i); ++l) exec.views[slot + 1 + l] = {&t, l};
        }
        for (const NmAirBinding &b : compiled.meta.bindings) {
            if (b.kind != NM_AIR_BIND_TEXTURE && b.kind != NM_AIR_BIND_TEXTURE_LEVELS && b.kind != NM_AIR_BIND_TEX_MIP_TABLE) continue;
            Texture *t = &textures[b.metal_index].texture;
            if (b.kind == NM_AIR_BIND_TEXTURE) exec.views[b.desc_slot] = {t, 0}; // A7XX moves the textures of a kernel together
            else if (b.kind == NM_AIR_BIND_TEXTURE_LEVELS) for (uint32_t l = 1; l <= NM_AIR_TEXTURE_LEVEL_SLOTS; ++l) exec.views[b.desc_slot + l - 1] = {t, l}; // Nothing past the last
            else for (uint32_t l = 0; l < b.buffer_size; ++l) exec.views[b.desc_slot + l] = {t, l};
        }
        const bool finished = exec.run(nir.get());
        constant_buffers = exec.constant_buffers;
        rays_tested = exec.rays_tested;
        leaves_again = exec.leaves_again;
        for (const auto &[slot, bytes] : memory) memory_after[slot] = exec.buffers[slot];
        if (!finished) throw std::runtime_error("not run: " + exec.error + "\n" + text(nir.get()));
        std::vector<Bytes> r;
        if (vertex || fragment) {
            const auto place = [&](uint32_t i) { return static_cast<uint32_t>(fragment ? FRAG_RESULT_DATA0 + i : i ? VARYING_SLOT_VAR0 + i - 1 : +VARYING_SLOT_POS); };
            for (uint32_t i = 0; i < out.size(); ++i) r.push_back(to_bytes(exec.outputs[place(i)]));
            return r;
        }
        for (size_t i = 0; i < out.size(); ++i) {
            r.push_back(exec.buffers[in.size() + i]);
            r.back().resize(size_t(count) * out[i].bytes());
        }
        if (inputs_after) for (size_t i = 0; i < in.size(); ++i) inputs_after->push_back(exec.buffers[i]);
        return r;
    }

    // An [[intersection(...)]] function in a module of its own, with the metadata of Metal's compiler. The body gets the arguments.
    struct FunctionArg {
        std::string word;    // "air.origin"; "air.buffer" and "air.payload" are pointers to `type`, a "..._transform" is one to private memory with four columns
        Type type;
        uint32_t number = 0; // The buffer's, or the size of the payload
    };
    using FunctionResults = std::vector<std::pair<std::string, Type>>; // "air.accept_intersection", ...
    static LinkedFunctionTarget intersection_function(const std::string &name, const std::vector<std::string> &tags, const std::vector<FunctionArg> &args,
                                                      const FunctionResults &results, const Body &body) {
        Kernel k;
        k.start_module();
        k.build_function(name + ".first", args, results, body); // As in run(): constants come before the values of a function
        for (uint32_t i = 0; i < args.size(); ++i) k.constant(I32, i), k.constant(I32, args[i].number);
        k.constant(I32, 1), k.constant(I32, 4);
        k.build_function(name, args, results, body);
        AirModule &m = k.mb_->mod;
        const auto add = [&](AirMetadata d) {
            if (m.metadata.empty()) m.metadata.emplace_back(); // 0 is null
            m.metadata.push_back(std::move(d));
            return static_cast<uint32_t>(m.metadata.size()) - 1;
        };
        const auto text = [&](const std::string &s) { AirMetadata d; d.kind = MdKind::String; d.str = s; return add(d); };
        const auto value = [&](uint32_t id) { AirMetadata d; d.kind = MdKind::Value; d.val_id = id; return add(d); };
        const auto number = [&](uint32_t n) { return value(k.constant(I32, n)); };
        const auto node = [&](const Values &of) { AirMetadata d; d.kind = MdKind::Node; d.operands = of; return add(d); };
        Values outs, ins;
        for (const auto &r : results) outs.push_back(node({text(r.first), text("air.arg_type_name"), text("bool"), text("air.arg_name"), text("r")}));
        for (uint32_t i = 0; i < args.size(); ++i) {
            const FunctionArg &a = args[i];
            Values w{number(i), text(a.word)};
            if (a.word == "air.buffer") for (uint32_t x : {text("air.location_index"), number(a.number), number(1), text("air.read_write"), text("air.address_space"), number(1)}) w.push_back(x);
            if (a.word == "air.payload") for (uint32_t x : {text("air.arg_type_size"), number(a.number), text("air.arg_type_align_size"), number(4)}) w.push_back(x);
            for (const char *x : {"air.arg_type_name", "uint", "air.arg_name", "air.distance"}) w.push_back(text(x)); // The name that the program gives it means nothing
            ins.push_back(node(w));
        }
        Values entry{value(m.functions[k.fidx_].value_id), node(outs), node(ins)};
        for (const std::string &t : tags) entry.push_back(text(t));
        m.named_metadata["air.intersection"] = {node(entry)};
        std::string error;
        if (!parse_air_metadata(m, error)) throw std::runtime_error("metadata: " + error);
        m.precompute_type_layouts();
        LinkedFunctionTarget r;
        r.module = std::make_shared<AirModule>(std::move(m));
        r.entry_name = name;
        return r;
    }

    // out[i] = name(in0[i], in1[i], ...)
    Bytes run_call(const std::string &name, Type ret, const std::vector<Type> &in, const std::vector<Bytes> &data, uint32_t count) {
        return run(in, data, {ret}, count, [&](Kernel &k, const Values &a) { return Values{k.call(name, ret, a, in, k.fast_math ? kFast : 0u)}; })[0];
    }

private:
    std::unique_ptr<ModBuilder> mb_;
    std::map<Type, uint32_t> types_;
    std::map<std::pair<Type, uint32_t>, uint32_t> pointers_;
    std::map<std::pair<Type, uint64_t>, uint32_t> constants_;
    std::map<std::string, uint32_t> callees_;
    std::map<std::pair<Type, Type>, uint32_t> pairs_;
    std::map<Values, uint32_t> structs_;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> arrays_, pointers_to_;
    std::map<std::string, uint32_t> globals_;
    std::map<uint32_t, uint32_t> nulls_;
    Values params_;
    AirEntryPointMeta entry_;
    uint32_t fidx_ = 0, block_ = 0, void_ = 0, thread_ = 0;

    static size_t whole_words(size_t bytes) { return (bytes + 15) & ~size_t(15); } // Bytes are read as parts of a word

    static std::string text(const nir_shader *nir) {
        char *t = nir_shader_as_str(const_cast<nir_shader *>(nir), nullptr);
        std::string s = t;
        ralloc_free(t);
        return s;
    }

    uint32_t emit(const AirInst &i) { return mb_->emit(fidx_, block_, i); }
    void emit_void(AirInst i) {
        i.type_id = void_;
        mb_->emit(fidx_, block_, std::move(i), false);
    }

    void start_module() {
        mb_ = std::make_unique<ModBuilder>();
        types_.clear();
        pointers_.clear();
        constants_.clear();
        callees_.clear();
        pairs_.clear();
        structs_.clear();
        arrays_.clear();
        pointers_to_.clear();
        globals_.clear();
        nulls_.clear();
        void_ = mb_->t_void();
    }

    void build_function(const std::string &name, const std::vector<FunctionArg> &args, const FunctionResults &results, const Body &body) {
        Values params, fields;
        for (const FunctionArg &a : args) params.push_back(a.word == "air.buffer" ? pointer(a.type, 1) : a.word == "air.payload" ? pointer(a.type, 5) : a.word.find("_transform") != std::string::npos ? mb_->t_ptr(mb_->t_arr(type(F32.of(3)), 4), 0) : type(a.type));
        for (const auto &r : results) fields.push_back(type(r.second));
        const uint32_t result = fields.size() == 1 ? fields[0] : mb_->t_struct(fields); // One alone is returned as it is
        fidx_ = mb_->add_func(name, mb_->t_fn(result, params), false);
        const uint32_t undef = mb_->add_const_undef(result);
        mb_->begin_func_body(fidx_, 1);
        block_ = 0;
        params_ = mb_->mod.functions[fidx_].arg_value_ids;
        const Values r = body(*this, params_);
        AirInst ret{};
        ret.kind = InstKind::Ret;
        ret.type_id = result;
        ret.operands = {fields.size() == 1 ? r[0] : undef};
        for (uint32_t i = 0; fields.size() != 1 && i < fields.size(); ++i) {
            AirInst put{};
            put.kind = InstKind::InsertValue;
            put.type_id = result;
            put.operands = {ret.operands[0], r[i]};
            put.indices = {i};
            ret.operands = {emit(put)};
        }
        mb_->emit(fidx_, block_, ret, false);
    }

    void add_structures(uint32_t n) {
        for (uint32_t number : structures) {
            entry_.inputs.push_back(make_buf_arg(n++, number, 1, 0, 0));
            entry_.inputs.back().kind = AirArgKind::AccelerationStructure;
            entry_.inputs.back().of_instances = of_instances.count(number) != 0;
            entry_.inputs.back().access = 1;
        }
        for (uint32_t number : tables) {
            entry_.inputs.push_back(make_buf_arg(n++, number, 1, 0, 0));
            entry_.inputs.back().kind = AirArgKind::IntersectionFunctionTable;
        }
    }

    void build_stage(const std::vector<Type> &out, const Body &body) {
        Values fields;
        for (const Type &t : out) fields.push_back(type(t));
        const uint32_t result = mb_->t_struct(fields);
        Values params;
        if (vertex) params.push_back(type(I32));
        params.resize(params.size() + structures.size() + tables.size(), pointer(I8, 1));
        fidx_ = mb_->add_func("k", mb_->t_fn(result, params), false);
        mb_->mod.fast_math_enabled = fast_math;
        const uint32_t undef = mb_->add_const_undef(result);
        mb_->begin_func_body(fidx_, 1);
        block_ = 0;
        params_ = mb_->mod.functions[fidx_].arg_value_ids;
        const Values r = body(*this, vertex ? Values{params_[0]} : Values{});
        AirInst ret{};
        ret.kind = InstKind::Ret;
        ret.type_id = result;
        ret.operands = {undef};
        entry_ = AirEntryPointMeta{};
        entry_.stage = vertex ? AirStage::Vertex : AirStage::Fragment;
        entry_.func_val_id = mb_->mod.functions[fidx_].value_id;
        entry_.func_name = "k";
        if (vertex) entry_.inputs = {make_sys_arg(0, AirArgKind::VertexId)};
        add_structures(vertex);
        for (uint32_t i = 0; i < out.size(); ++i) {
            AirInst put{};
            put.kind = InstKind::InsertValue;
            put.type_id = result;
            put.operands = {ret.operands[0], r[i]};
            put.indices = {i};
            ret.operands = {emit(put)};
            AirOutputMeta o;
            o.struct_elem_index = i;
            o.kind = fragment ? AirOutputKind::RenderTarget : i ? AirOutputKind::VertexOutput : AirOutputKind::Position;
            o.invariant = !i && invariant;
            if (fragment) o.rt_index = i;
            else if (i) o.stage_io_tag = "user(locn" + std::to_string(i - 1) + ")";
            o.type_name = "float4";
            entry_.outputs.push_back(o);
        }
        mb_->emit(fidx_, block_, ret, false);
        mb_->mod.entries = {entry_};
        mb_->mod.precompute_type_layouts();
    }

    void build(const std::vector<Type> &in, const std::vector<Type> &out, const Body &body) {
        if (vertex || fragment) return build_stage(out, body);
        Values params;
        const uint32_t space0 = input_is_constant ? 2 : 1;
        for (size_t i = 0; i < in.size(); ++i) params.push_back(pointer(in[i], i ? 1 : space0));
        for (const Type &t : out) params.push_back(pointer(t, 1));
        params.push_back(type(I32.of(grid[0] ? 3 : 1)));
        for (size_t i = 0; i < builtins.size(); ++i) params.push_back(type(I32));
        for (size_t i = 0; i < builtins3.size(); ++i) params.push_back(type(I32.of(3)));
        for (const StageInArg &a : stage_in) params.push_back(type(a.type));
        for (size_t i = 0; i < structures.size() + tables.size() + (textures_in_heap ? 0 : textures.size()); ++i) params.push_back(pointer(I8, 1));
        fidx_ = mb_->add_func("k", mb_->t_fn(void_, params), false);
        mb_->mod.fast_math_enabled = fast_math;
        mb_->begin_func_body(fidx_, 1);
        block_ = 0;
        params_ = mb_->mod.functions[fidx_].arg_value_ids;
        uint32_t tid = params_[in.size() + out.size()];
        if (grid[0]) {
            const auto axis = [&](uint32_t c) { return op(InstKind::ExtractElement, 0, I32, {tid, constant(I32, c)}); };
            tid = bin(0, I32, axis(0), bin(2, I32, constant(I32, grid[0]), bin(0, I32, axis(1), bin(2, I32, constant(I32, grid[1]), axis(2)))));
        }
        thread_ = tid;
        auto at = [&](uint32_t ptr, Type t, uint32_t space = 1) {
            AirInst g{};
            g.kind = InstKind::Gep;
            g.type_id = pointer(t, space);
            g.aux_type_id = type(t);
            g.operands = {ptr, tid};
            return emit(g);
        };
        Values v;
        for (size_t i = 0; i < in.size(); ++i) v.push_back(load(in[i], at(params_[i], in[i], i ? 1 : space0)));
        for (size_t i = 0; i < builtins.size() + builtins3.size() + stage_in.size(); ++i) v.push_back(params_[in.size() + out.size() + 1 + i]);
        const Values r = body(*this, v);
        for (size_t i = 0; i < out.size(); ++i) store(at(params_[in.size() + i], out[i]), r[i]);
        AirInst ret{};
        ret.kind = InstKind::Ret;
        emit_void(ret);
        entry_ = AirEntryPointMeta{};
        entry_.stage = AirStage::Compute;
        entry_.func_val_id = mb_->mod.functions[fidx_].value_id;
        entry_.func_name = "k";
        entry_.reqd_workgroup_size[0] = workgroup;
        entry_.reqd_workgroup_size[1] = entry_.reqd_workgroup_size[2] = 1;
        if (grid[0]) for (uint32_t c = 0; c < 3; ++c) entry_.reqd_workgroup_size[c] = 0; // Known at the dispatch
        uint32_t n = 0;
        for (const Type &t : in) { entry_.inputs.push_back(make_buf_arg(n, n, 1, 0, t.bytes())); ++n; }
        for (const Type &t : out) { entry_.inputs.push_back(make_buf_arg(n, n, 1, 0, t.bytes())); ++n; }
        if (input_is_constant) entry_.inputs[0] = make_buf_arg(0, 0, 2, 65536, in[0].bytes()), entry_.inputs[0].access = 1;
        if (input_is_argbuf) entry_.inputs[0].kind = AirArgKind::ArgumentBuffer;
        entry_.inputs.push_back(make_sys_arg(n++, AirArgKind::ThreadPosInGrid));
        for (AirArgKind k : builtins) entry_.inputs.push_back(make_sys_arg(n++, k));
        for (AirArgKind k : builtins3) entry_.inputs.push_back(make_sys_arg(n++, k));
        for (const StageInArg &a : stage_in) {
            entry_.inputs.push_back(make_sys_arg(n++, a.kind));
            entry_.inputs.back().location_index = a.location;
            entry_.inputs.back().has_location_index = a.kind == AirArgKind::VertexInput;
            entry_.inputs.back().type_name = a.type_name;
        }
        add_structures(n);
        n += static_cast<uint32_t>(structures.size() + tables.size());
        for (uint32_t i = 0; i < textures.size() && !textures_in_heap; ++i) {
            AirArgMeta a = make_sys_arg(n++, AirArgKind::Texture);
            a.location_index = i;
            a.has_location_index = true;
            a.access = textures[i].access;
            a.tex_dim = textures[i].texture.dim;
            a.tex_array = textures[i].texture.array;
            entry_.inputs.push_back(a);
        }
        mb_->mod.entries = {entry_};
        mb_->mod.precompute_type_layouts();
    }
};

} // namespace nm::air::test
