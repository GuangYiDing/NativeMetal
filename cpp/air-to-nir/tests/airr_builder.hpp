// SPDX-License-Identifier: BSD-2-Clause-Patent
// Writes the reflection of visible functions into a metallib of its own (see src/airr_reflection.hpp), for its tests.
#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nm_airr_fixture {

// One field of a FlatBuffers table: bytes in place, or a reference to a string, a vector of numbers, or tables.
struct Table;
struct Field {
    std::string bytes;
    std::shared_ptr<std::string> string;
    std::shared_ptr<std::vector<uint32_t>> numbers;
    std::vector<std::shared_ptr<Table>> tables;
    bool vector = false;
};
struct Table { std::vector<std::pair<uint32_t, Field>> fields; };
using TableRef = std::shared_ptr<Table>;

inline Field u8(uint8_t v) { return {std::string(1, static_cast<char>(v)), {}, {}, {}, false}; }
inline Field u16(uint16_t v) { return {std::string(reinterpret_cast<char *>(&v), 2), {}, {}, {}, false}; }
inline Field u32(uint32_t v) { return {std::string(reinterpret_cast<char *>(&v), 4), {}, {}, {}, false}; }
inline Field str(const std::string &v) { return {{}, std::make_shared<std::string>(v), {}, {}, false}; }
inline Field list(std::vector<uint32_t> v) { return {{}, {}, std::make_shared<std::vector<uint32_t>>(std::move(v)), {}, false}; }
inline Field ref(TableRef t) { return {{}, {}, {}, {std::move(t)}, false}; }
inline Field refs(std::vector<TableRef> t) { return {{}, {}, {}, std::move(t), true}; }
inline TableRef table(std::vector<std::pair<uint32_t, Field>> f) { return std::make_shared<Table>(Table{std::move(f)}); }
// A node: its kind and the table that belongs to it
inline TableRef node(uint16_t kind, std::vector<std::pair<uint32_t, Field>> f = {}) {
    if (f.empty()) return table({{0u, u16(kind)}});
    return table({{0u, u16(kind)}, {1u, ref(table(std::move(f)))}});
}

class Writer {
  public:
    std::string out;
    template <typename T> void put(T v) { out.append(reinterpret_cast<const char *>(&v), sizeof(T)); }
    template <typename T> void patch(size_t at, T v) { std::memcpy(&out[at], &v, sizeof(T)); }
    void point(size_t at) { patch(at, static_cast<uint32_t>(out.size() - at)); }

    void write(const Table &t) {
        uint32_t slots = 0;
        for (const auto &f : t.fields) slots = f.first + 1u > slots ? f.first + 1u : slots;
        const size_t vtable = out.size();
        out.append(4u + 2u * slots, '\0');
        out.append((4u - out.size() % 4u) % 4u, '\0');
        const size_t start = out.size();
        put(static_cast<int32_t>(start - vtable));
        std::vector<std::pair<size_t, const Field *>> later;
        for (const auto &[index, f] : t.fields) {
            out.append((4u - out.size() % 4u) % 4u, '\0');
            patch(vtable + 4u + 2u * index, static_cast<uint16_t>(out.size() - start));
            if (f.bytes.empty()) later.emplace_back(out.size(), &f);
            out += f.bytes.empty() ? std::string(4, '\0') : f.bytes;
        }
        patch(vtable, static_cast<uint16_t>(4u + 2u * slots));
        patch(vtable + 2u, static_cast<uint16_t>(out.size() - start));
        for (const auto &[at, f] : later) {
            out.append((4u - out.size() % 4u) % 4u, '\0');
            if (f->string) {
                point(at);
                put(static_cast<uint32_t>(f->string->size()));
                out += *f->string + '\0';
            } else if (f->numbers) {
                point(at);
                put(static_cast<uint32_t>(f->numbers->size()));
                for (const uint32_t v : *f->numbers) put(v);
            } else if (f->vector) {
                point(at);
                put(static_cast<uint32_t>(f->tables.size()));
                const size_t first = out.size();
                out.append(4u * f->tables.size(), '\0');
                for (size_t i = 0; i < f->tables.size(); ++i) write_at(first + 4u * i, *f->tables[i]);
            } else {
                write_at(at, *f->tables[0]);
            }
        }
    }

  private:
    // The table itself starts behind its vtable, so where it is comes out only after it is written.
    void write_at(size_t at, const Table &t) {
        out.append((4u - out.size() % 4u) % 4u, '\0');
        uint32_t slots = 0;
        for (const auto &f : t.fields) slots = f.first + 1u > slots ? f.first + 1u : slots;
        const size_t start = (out.size() + 4u + 2u * slots + 3u) / 4u * 4u;
        patch(at, static_cast<uint32_t>(start - at));
        write(t);
    }
    friend std::string airr(const std::vector<TableRef> &nodes);
};

inline std::string airr(const std::vector<TableRef> &nodes) {
    Writer w;
    w.out = std::string(4, '\0') + "AIRR";
    w.write_at(0, *table({{1u, refs(nodes)}}));
    return w.out;
}

// A metallib whose only contents are the names of its functions and their reflections
inline std::vector<uint8_t> metallib(const std::vector<std::pair<std::string, std::string>> &functions) {
    Writer list, records, file;
    list.put(static_cast<uint32_t>(functions.size()));
    for (const auto &[name, reflection] : functions) {
        Writer entry;
        entry.out = "NAME";
        entry.put(static_cast<uint16_t>(name.size() + 1u));
        entry.out += name + '\0' + "RFLT";
        entry.put(uint16_t{8});
        entry.put(static_cast<uint64_t>(records.out.size()));
        entry.out += "ENDT";
        list.put(static_cast<uint32_t>(entry.out.size() + 4u));
        list.out += entry.out;
        records.put(static_cast<uint32_t>(4u + 8u + 4u + reflection.size() + 4u));
        records.out += "RBUF";
        records.put(static_cast<uint32_t>(reflection.size() + 4u));
        records.put(static_cast<uint32_t>(reflection.size()));
        records.out += reflection + "ENDT";
    }
    file.out = "MTLB" + std::string(84, '\0');
    file.patch(24, uint64_t{88});
    file.patch(32, static_cast<uint64_t>(list.out.size()));
    file.out += list.out + "ENDT" + "RLST";
    file.put(uint16_t{16});
    const size_t at = file.out.size();
    file.put(static_cast<uint64_t>(at + 16u + 4u));
    file.put(static_cast<uint64_t>(records.out.size()));
    file.out += "ENDT" + records.out;
    return {file.out.begin(), file.out.end()};
}

} // namespace nm_airr_fixture
