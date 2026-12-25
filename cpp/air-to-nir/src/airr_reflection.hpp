// SPDX-License-Identifier: BSD-2-Clause-Patent
// The declaration of a visible (stitchable) function as its metallib describes it: names and types of the parameters and the
// type of the result, down to the members of structs behind pointers.
//
// A metallib keeps one FlatBuffers table ("AIRR") for each function in its reflection list: tag RFLT of the function's entry is
// the offset of the function's record in the list, tag RBUF of that record is the table. Field 1 of the table is a vector of
// nodes (a kind and a table that depends on it) that refer to each other by index. Node 0 is the function; field 1 of its table
// is the signature: field 0 the result, field 1 the parameters. There is no public description of the format. What is used
// here was read off the metallibs of macOS 27.3, where the names of functions and types say what a node stands for.
#pragma once

#include "air_to_nir/air_to_nir_cabi.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace nm::airr {

enum Kind : uint16_t {
    kVector = 0x1011,        // 3: element, 4: count
    kPackedVector = 0x1012,  // as kVector
    kMatrix = 0x1013,        // 3: element, 4: columns, 5: rows
    kPointer = 0x1015,       // 3: pointee
    kReference = 0x1016,     // 3: pointee
    kArray = 0x1018,         // 3: element, 4: count
    kEnum = 0x1019,          // 3: name, 4: underlying type
    kMember = 0x101b,        // 0: offset, 2: type, 3: name
    kStruct = 0x101c,        // 3: name, 4: members
    kTexture1D = 0x2002,     // 3: element, 4: access; the kinds of textures up to kDepthCubeArray follow
    kDepthCubeArray = 0x200f,
    kSampler = 0x2012,
};
// Fields 0 and 1 of every type but the scalars: size and alignment in bytes.

// Reads of a FlatBuffers table that stay inside it whatever it says.
struct Buffer {
    const uint8_t *data;
    size_t size;

    template <typename T>
    bool read(size_t at, T &v) const {
        if (at > size || sizeof(T) > size - at) return false;
        std::memcpy(&v, data + at, sizeof(T));
        return true;
    }
    // Where field `index` of the table at `table` is; false if the table does not have it.
    bool field(size_t table, size_t index, size_t &at) const {
        int32_t back = 0;
        if (!read(table, back)) return false;
        const int64_t vtable = static_cast<int64_t>(table) - back;
        uint16_t bytes = 0, offset = 0;
        if (vtable < 0 || !read(static_cast<size_t>(vtable), bytes)) return false;
        const size_t slot = 4u + 2u * index;
        if (slot + 2u > bytes || !read(static_cast<size_t>(vtable) + slot, offset) || offset == 0u) return false;
        at = table + offset;
        return at < size;
    }
    uint32_t u32(size_t table, size_t index, uint32_t absent) const {
        size_t at = 0;
        uint32_t v = 0;
        return field(table, index, at) && read(at, v) ? v : absent;
    }
    // What the reference at `at` leads to.
    bool follow(size_t at, size_t &target) const {
        uint32_t distance = 0;
        if (!read(at, distance) || distance > size - at) return false;
        target = at + distance;
        return true;
    }
    bool child(size_t table, size_t index, size_t &target) const {
        size_t at = 0;
        return field(table, index, at) && follow(at, target);
    }
    std::string string(size_t table, size_t index) const {
        size_t at = 0;
        uint32_t length = 0;
        if (!child(table, index, at) || !read(at, length) || length > size - at - 4u) return {};
        return std::string(reinterpret_cast<const char *>(data + at + 4u), length);
    }
    std::vector<uint32_t> indices(size_t table, size_t index) const {
        size_t at = 0;
        uint32_t count = 0;
        if (!child(table, index, at) || !read(at, count) || count > (size - at - 4u) / 4u) return {};
        std::vector<uint32_t> v(count);
        if (count) std::memcpy(v.data(), data + at + 4u, count * 4u);
        return v;
    }
};

// The AIRR table of a function of a metallib.
inline bool find_table(const uint8_t *file, size_t size, const char *function, Buffer &out) {
    const Buffer f{file, size};
    auto tag_is = [&](size_t at, const char *tag) {
        return at <= size && size - at >= 4u && std::memcmp(file + at, tag, 4) == 0;
    };
    uint64_t list = 0, list_size = 0;
    if (!tag_is(0, "MTLB") || !f.read(24, list) || !f.read(32, list_size) || list > size || list_size > size - list) return false;

    // The tags after the function list: where the reflection list is
    uint64_t records = 0, records_size = 0;
    size_t at = static_cast<size_t>(list + list_size);
    if (tag_is(at, "ENDT")) at += 4u;
    for (uint16_t n = 0; !tag_is(at, "ENDT"); at += 6u + n) {
        if (!f.read(at + 4u, n) || n > size - (at + 6u)) return false;
        if (n >= 16u && tag_is(at, "RLST") && f.read(at + 6u, records) && f.read(at + 14u, records_size)) break;
    }
    if (records == 0u || records > size || records_size > size - records) return false;

    // The function's entry: where its record is
    uint32_t count = 0, entry_size = 0;
    uint64_t record = records_size;
    f.read(static_cast<size_t>(list), count);
    size_t entry = static_cast<size_t>(list) + 4u;
    for (uint32_t i = 0; i < count && record == records_size; ++i, entry += entry_size) {
        if (!f.read(entry, entry_size) || entry_size < 8u || entry_size > size - entry) return false;
        bool named = false;
        uint64_t reflection = records_size;
        uint16_t n = 0;
        for (size_t t = entry + 4u; t + 6u <= entry + entry_size && !tag_is(t, "ENDT"); t += 6u + n) {
            if (!f.read(t + 4u, n) || n > entry + entry_size - (t + 6u)) break;
            const char *text = reinterpret_cast<const char *>(file + t + 6u);
            if (tag_is(t, "NAME")) named = std::string(text, strnlen(text, n)) == function;
            if (tag_is(t, "RFLT") && n >= 8u) f.read(t + 6u, reflection);
        }
        if (named) record = reflection;
    }
    uint32_t record_size = 0;
    if (record >= records_size) return false;
    at = static_cast<size_t>(records + record);
    if (!f.read(at, record_size) || record_size < 12u || record_size > size - at) return false;
    uint32_t n = 0;
    for (size_t t = at + 4u; t + 8u <= at + record_size && !tag_is(t, "ENDT"); t += 8u + n) {
        if (!f.read(t + 4u, n) || n > at + record_size - (t + 8u)) return false;
        if (!tag_is(t, "RBUF")) continue;
        // The file identifier follows the reference to the root, which is the start of the table.
        for (uint32_t id = 4u; id + 4u <= n && id <= 24u; ++id) {
            if (!tag_is(t + 8u + id, "AIRR")) continue;
            out = {file + t + 8u + id - 4u, n - (id - 4u)};
            return true;
        }
        return false;
    }
    return false;
}

class Reader {
  public:
    explicit Reader(const Buffer &table) : b_(table) {}

    std::vector<NmAirReflArgument> arguments;
    std::vector<NmAirReflTypeNode> types;
    std::vector<NmAirReflStructMember> members;
    uint32_t result = UINT32_MAX;

    bool read() {
        size_t root = 0;
        if (!b_.follow(0, root)) return false;
        size_t at = 0;
        uint32_t count = 0;
        if (!b_.child(root, 1, at) || !b_.read(at, count) || count == 0u || count > 4096u) return false;
        for (uint32_t i = 0; i < count; ++i) {
            size_t node = 0, kind_at = 0;
            Node n{};
            if (!b_.follow(at + 4u + 4u * i, node)) return false;
            if (b_.field(node, 0, kind_at)) b_.read(kind_at, n.kind);
            n.has_table = b_.child(node, 1, n.table);
            nodes_.push_back(n);
        }
        type_of_node_.assign(count, UINT32_MAX);
        size_t signature = 0;
        if (!nodes_[0].has_table || !b_.child(nodes_[0].table, 1, signature)) return false;
        result = type(b_.u32(signature, 0, UINT32_MAX));
        uint32_t index = 0;
        for (const uint32_t p : b_.indices(signature, 1)) {
            if (p < count && nodes_[p].has_table) arguments.push_back(argument(nodes_[p].table, index));
            ++index;
        }
        return true;
    }

  private:
    struct Node {
        size_t table;
        uint16_t kind;
        bool has_table;
    };
    Buffer b_;
    std::vector<Node> nodes_;
    std::vector<uint32_t> type_of_node_;

    // MTLDataType and size of a scalar
    static uint32_t scalar(uint16_t kind, uint32_t &size) {
        static constexpr struct { uint8_t type, size; } kScalar[] = {
            // 0x1002: bool, char, uchar, short, ushort, int, uint, long, ulong
            {53, 1}, {45, 1}, {49, 1}, {37, 2}, {41, 2}, {29, 4}, {33, 4}, {81, 8}, {85, 8},
        };
        if (kind == 0x100du) { size = 2u; return 16u; }  // half
        if (kind == 0x100eu) { size = 4u; return 3u; }   // float
        if (kind < 0x1002u || kind > 0x100au) return 0u;
        size = kScalar[kind - 0x1002u].size;
        return kScalar[kind - 0x1002u].type;
    }

    static NmAirReflTypeNode make(uint32_t data_type, uint32_t size) {
        NmAirReflTypeNode n{};
        n.data_type = data_type;
        n.element_type_idx = UINT32_MAX;
        n.data_size = size;
        return n;
    }

    // The entry of a node in `types`. A struct has its entry before its members are read, for the pointers back to it.
    uint32_t type(uint32_t node, uint32_t depth = 0) {
        if (node >= nodes_.size() || depth > 64u) return UINT32_MAX;
        if (type_of_node_[node] != UINT32_MAX) return type_of_node_[node];
        const Node &n = nodes_[node];
        uint32_t size = 0;
        const uint32_t s = scalar(n.kind, size);
        const uint32_t element = n.has_table ? b_.u32(n.table, 3, UINT32_MAX) : UINT32_MAX;
        const uint32_t count = n.has_table ? b_.u32(n.table, 4, 0) : 0u;
        if (s == 0u && n.has_table) size = b_.u32(n.table, 0, 0);
        NmAirReflTypeNode t = make(s, size);
        uint32_t unused = 0;
        const uint32_t base = element < nodes_.size() ? scalar(nodes_[element].kind, unused) : 0u;
        switch (n.kind) {
            case kVector:
            case kPackedVector:
                if (base && count >= 1u && count <= 4u) t.data_type = base + count - 1u;
                break;
            case kMatrix: {
                const uint32_t rows = n.has_table ? b_.u32(n.table, 5, 0) : 0u;
                if ((base == 3u || base == 16u) && count >= 2u && count <= 4u && rows >= 2u && rows <= 4u) {
                    t.data_type = base + 4u + (count - 2u) * 3u + rows - 2u;
                }
                break;
            }
            case kEnum:
                if (count < nodes_.size()) t.data_type = scalar(nodes_[count].kind, unused);
                break;
            case kStruct: {
                t.data_type = 1u;
                std::snprintf(t.type_name, sizeof(t.type_name), "%s", b_.string(n.table, 3).c_str());
                const uint32_t self = type_of_node_[node] = push(t);
                std::vector<NmAirReflStructMember> list;
                for (const uint32_t m : b_.indices(n.table, 4)) {
                    if (m >= nodes_.size() || nodes_[m].kind != kMember || !nodes_[m].has_table) continue;
                    NmAirReflStructMember sm{};
                    std::snprintf(sm.name, sizeof(sm.name), "%s", b_.string(nodes_[m].table, 3).c_str());
                    sm.offset = b_.u32(nodes_[m].table, 0, 0);
                    sm.type_idx = type(b_.u32(nodes_[m].table, 2, UINT32_MAX), depth + 1u);
                    sm.data_type = sm.type_idx < types.size() ? types[sm.type_idx].data_type : 0u;
                    sm.argument_index = UINT32_MAX;
                    list.push_back(sm);
                }
                types[self].member_start = static_cast<uint32_t>(members.size());
                types[self].member_count = static_cast<uint32_t>(list.size());
                members.insert(members.end(), list.begin(), list.end());
                return self;
            }
            case kArray:
                t.data_type = 2u;
                t.element_type_idx = type(element, depth + 1u);
                t.array_length = count;
                t.array_stride = count ? size / count : 0u;
                break;
            case kPointer:
            case kReference: {
                t.data_type = 60u;
                t.element_type_idx = type(element, depth + 1u);
                t.data_size = 0u;  // of the pointee; void has none
                if (element >= nodes_.size()) break;
                scalar(nodes_[element].kind, t.data_size);
                t.alignment = t.data_size;
                if (nodes_[element].has_table) {
                    t.data_size = b_.u32(nodes_[element].table, 0, t.data_size);
                    t.alignment = b_.u32(nodes_[element].table, 1, t.alignment);
                }
                break;
            }
            case kSampler:
                t.data_type = 59u;
                break;
            default:
                if (n.kind >= kTexture1D && n.kind <= kDepthCubeArray) {
                    // MTLTextureType of texture1d, 1d_array, 2d, 2d_array, 3d, cube, cube_array, 2d_ms, 2d_ms_array,
                    // texture_buffer, depth2d, depth2d_array, depthcube, depthcube_array
                    static constexpr uint8_t kType[] = {0, 1, 2, 3, 7, 5, 6, 4, 8, 9, 2, 3, 5, 6};
                    t.data_type = 58u;
                    t.texture_type = kType[n.kind - kTexture1D];
                    t.texture_data_type = base;
                    t.is_depth_texture = n.kind >= 0x200cu;
                    size_t at = 0;
                    uint8_t access = 0;  // 1: read, 2: write, 3: both, 4: sample
                    if (n.has_table && b_.field(n.table, 4, at)) b_.read(at, access);
                    t.access = access == 2u ? 2u : access == 3u ? 1u : 0u;
                }
                break;
        }
        return type_of_node_[node] = push(t);
    }

    uint32_t push(const NmAirReflTypeNode &t) {
        types.push_back(t);
        return static_cast<uint32_t>(types.size() - 1u);
    }

    // The kinds of binding that Metal reports for the parameters of a visible function (MTLVisibleReflectionReader)
    NmAirReflArgument argument(size_t table, uint32_t index) {
        NmAirReflArgument a{};
        std::snprintf(a.name, sizeof(a.name), "%s", b_.string(table, 1).c_str());
        a.index = index;
        a.active = 1u;
        a.array_length = 1u;
        a.buffer_type_idx = a.pointer_type_idx = UINT32_MAX;
        a.type_idx = type(b_.u32(table, 0, UINT32_MAX));
        if (a.type_idx == UINT32_MAX) a.type_idx = push(make(0u, 0u));
        const NmAirReflTypeNode &t = types[a.type_idx];
        switch (t.data_type) {
            case 1u: a.type = 29u; break;
            case 58u:
                a.type = 2u;
                a.access = t.access;
                a.texture_type = t.texture_type;
                a.texture_data_type = t.texture_data_type;
                a.is_depth_texture = t.is_depth_texture;
                a.is_multisampled = t.texture_type == 4u || t.texture_type == 8u;
                break;
            case 59u:
                a.type = 3u;
                a.type_idx = UINT32_MAX;
                break;
            case 60u: a.type = 28u; break;
            default: a.type = 18u; break;
        }
        return a;
    }
};

} // namespace nm::airr
