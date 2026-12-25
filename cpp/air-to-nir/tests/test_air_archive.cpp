// SPDX-License-Identifier: BSD-2-Clause-Patent
// The programs of an MTLBinaryArchive (nm_air_archive_*): added, written, opened again, and files that nobody should trust. No
// Mesa: numbered programs from program_fixture.hpp. Build it with ASan, and twice, with two build tags = two driver versions:
//   test_air_archive DIR         everything within one version; leaves DIR/archive and DIR/key for
//   test_air_archive DIR other   the other version, which must not find anything in it
#include "program_fixture.hpp"

#include <array>
#include <cerrno>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {
constexpr uint32_t kChip = 0x44050a31u, kOtherChip = 0x43050a01u;
int failed = 0;

void check(const char *what, bool ok) {
    failed += !ok;
    std::printf("%s: archive, %s\n", ok ? "PASS" : "FAIL", what);
}

using Bytes = std::vector<uint8_t>;

struct Archive {
    NmAirArchive *p = nullptr;
    NmAirCacheStatus opened = NM_AIR_CACHE_HIT;
    Archive() : p(nm_air_archive_create()) {}
    explicit Archive(const std::string &path) : opened(nm_air_archive_open(path.c_str(), &p)) {}
    ~Archive() { nm_air_archive_destroy(p); }
    Archive(const Archive &) = delete;
    Archive &operator=(const Archive &) = delete;
};

NmAirCacheKey key_of(const Program &p, uint32_t chip = kChip) {
    NmAirCacheKey key{};
    if (nm_air_cache_compute_key(chip, &p.req, &key) != NM_AIR_OK) std::abort();
    return key;
}

bool same(const NmAirCompiledShader &s, const Program &p) {
    return s.ir3_byte_count == p.ir3.size() && std::memcmp(s.ir3_bytes, p.ir3.data(), p.ir3.size()) == 0 &&
           s.reflection.binding_count == 1u && std::strcmp(s.reflection.bindings[0].name, p.binding.name) == 0;
}

// NM_AIR_CACHE_HIT only for the program itself; NM_AIR_CACHE_STORED stands for a wrong one.
NmAirCacheStatus load(const Archive &a, const Program &p, const NmAirCacheKey &key, uint32_t chip = kChip) {
    NmAirCompiledShader s{};
    NmAirCacheStatus st = nm_air_archive_load(a.p, chip, &key, &s);
    if (st == NM_AIR_CACHE_HIT && !same(s, p)) st = NM_AIR_CACHE_STORED;
    if (nm_air_archive_load(a.p, chip, &key, nullptr) != (st == NM_AIR_CACHE_STORED ? NM_AIR_CACHE_HIT : st)) std::abort();
    nm_air_shader_free(&s);
    return st;
}

Bytes serialize(const Archive &a, uint32_t chip = kChip) {
    uint8_t *bytes = nullptr;
    size_t size = 0;
    if (nm_air_archive_serialize(a.p, chip, &bytes, &size) != NM_AIR_CACHE_HIT) std::abort();
    Bytes out(bytes, bytes + size);
    std::free(bytes);
    return out;
}

void write_file(const std::string &path, const Bytes &b) {
    std::ofstream(path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
}
Bytes read_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    return Bytes(std::istreambuf_iterator<char>(f), {});
}

void put(Bytes &b, size_t at, uint64_t v, size_t n) {
    for (size_t i = 0; i < n; ++i) b.at(at + i) = static_cast<uint8_t>(v >> (8u * i));
}
uint64_t get(const Bytes &b, size_t at, size_t n) {
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i) v |= static_cast<uint64_t>(b.at(at + i)) << (8u * i);
    return v;
}
constexpr size_t kHead = 16u, kIndex = 48u;

// Makes the checksum of the entry at `at` right again, as somebody who builds a file on purpose would.
void sign(Bytes &file, size_t at, size_t size) {
    Bytes auth(file.begin() + static_cast<ptrdiff_t>(at), file.begin() + static_cast<ptrdiff_t>(at + 96u));
    auth.insert(auth.end(), file.begin() + static_cast<ptrdiff_t>(at + 128u), file.begin() + static_cast<ptrdiff_t>(at + size));
    nm::air::sha256_bytes(auth.data(), auth.size(), file.data() + at + 96u);
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const std::string dir = argv[1], kept = dir + "/archive", scratch = dir + "/scratch";
    const Program one(kChip, 1u), two(kChip, 2u), three(kChip, 3u), four(kChip, 4u);
    const Program *const all[] = {&one, &two, &three};

    if (argc > 2) {  // the other driver version
        const Archive a(kept);
        NmAirCacheKey old{};
        const Bytes k = read_file(dir + "/key");
        std::memcpy(&old, k.data(), std::min(k.size(), sizeof(old)));
        check("a file of another driver version opens", a.opened == NM_AIR_CACHE_HIT && a.p);
        check("... but the same program is not found in it", load(a, one, key_of(one)) == NM_AIR_CACHE_MISS);
        check("... not even under its old name", k.size() == sizeof(old) && load(a, one, old) == NM_AIR_CACHE_ERR_MISMATCH);
        check("... it can be added", nm_air_archive_add(a.p, &(const NmAirCacheKey &)key_of(one), &one.shader) == NM_AIR_CACHE_STORED &&
                                     load(a, one, key_of(one)) == NM_AIR_CACHE_HIT);
        const Bytes b = serialize(a);
        check("... and then the file has only what this version can use", get(b, 8, 4) == 1u);
        return failed != 0;
    }

    {
        Archive a;
        check("an empty archive has nothing", load(a, one, key_of(one)) == NM_AIR_CACHE_MISS);
        const Bytes empty = serialize(a);
        write_file(scratch, empty);
        const Archive b(scratch);
        check("an empty archive can be written and opened", empty.size() == kHead && b.opened == NM_AIR_CACHE_HIT &&
                                                            load(b, one, key_of(one)) == NM_AIR_CACHE_MISS);
        bool ok = true;
        for (const Program *p : all) {
            const NmAirCacheKey key = key_of(*p);
            ok = ok && nm_air_archive_add(a.p, &key, &p->shader) == NM_AIR_CACHE_STORED && load(a, *p, key) == NM_AIR_CACHE_HIT;
        }
        check("added programs are found", ok && load(a, four, key_of(four)) == NM_AIR_CACHE_MISS);
        const Bytes file = serialize(a);
        const NmAirCacheKey again = key_of(two);
        check("a program can be added twice", nm_air_archive_add(a.p, &again, &two.shader) == NM_AIR_CACHE_STORED && serialize(a) == file);
        write_file(kept, file);
        const NmAirCacheKey key = key_of(one);
        write_file(dir + "/key", Bytes(reinterpret_cast<const uint8_t *>(&key), reinterpret_cast<const uint8_t *>(&key + 1)));
        check("a program without code is refused", nm_air_archive_add(a.p, &key, &(const NmAirCompiledShader &)NmAirCompiledShader{}) == NM_AIR_CACHE_ERR_INVALID);
    }

    const Bytes file = read_file(kept);
    {
        Archive a(kept);
        std::remove(scratch.c_str());
        bool ok = a.opened == NM_AIR_CACHE_HIT;
        for (const Program *p : all) ok = ok && load(a, *p, key_of(*p)) == NM_AIR_CACHE_HIT;
        check("a file opened again has them all", ok && load(a, four, key_of(four)) == NM_AIR_CACHE_MISS);
        check("... and gives the same file", serialize(a) == file);
        check("another chip finds nothing", load(a, one, key_of(one, kOtherChip), kOtherChip) == NM_AIR_CACHE_MISS &&
                                            load(a, one, key_of(one), kOtherChip) == NM_AIR_CACHE_ERR_MISMATCH && serialize(a, kOtherChip).size() == kHead);
        NmAirCompiledShader s{};
        const NmAirCacheKey key = key_of(three);
        check("the file is a pack like the driver's own", nm_air_cache_load_pack(kept.c_str(), kChip, &key, &s) == NM_AIR_CACHE_HIT && same(s, three));
        nm_air_shader_free(&s);
        const NmAirCacheKey more = key_of(four);
        check("an opened archive takes more programs", nm_air_archive_add(a.p, &more, &four.shader) == NM_AIR_CACHE_STORED && get(serialize(a), 8, 4) == 4u);
        write_file(scratch, file);
        const Archive b(scratch);
        write_file(scratch, Bytes(8u));
        check("what happens to the file after it was opened does not matter", load(b, two, key_of(two)) == NM_AIR_CACHE_HIT);
    }

    // What the path may be.
    {
        Archive missing(dir + "/no such file"), folder(dir), below(kept + "/x");
        check("no file, a folder, a file as a folder", missing.opened == NM_AIR_CACHE_MISS && !missing.p && folder.opened == NM_AIR_CACHE_ERR_IO && !folder.p &&
                                                       below.opened == NM_AIR_CACHE_ERR_IO && !below.p);
        const std::string pipe = dir + "/pipe";
        if (::mkfifo(pipe.c_str(), 0600) != 0 && errno != EEXIST) return 1;
        const Archive p(pipe), device("/dev/zero");
        check("a pipe and a device, without waiting", p.opened == NM_AIR_CACHE_ERR_IO && device.opened == NM_AIR_CACHE_ERR_IO);
        NmAirArchive *out = nullptr;
        check("no path, no place for the result", nm_air_archive_open(nullptr, &out) == NM_AIR_CACHE_ERR_INVALID && nm_air_archive_open("", &out) == NM_AIR_CACHE_ERR_INVALID &&
                                                  nm_air_archive_open(kept.c_str(), nullptr) == NM_AIR_CACHE_ERR_INVALID);
        write_file(scratch, file);
        if (::truncate(scratch.c_str(), 300ll << 20) != 0) return 1;
        check("a file of 300 MiB", Archive(scratch).opened == NM_AIR_CACHE_ERR_CORRUPT);
    }

    // A file cut off anywhere, or with something behind its end.
    {
        size_t refused = 0;
        for (size_t n = 0; n < file.size(); ++n) {
            write_file(scratch, Bytes(file.begin(), file.begin() + static_cast<ptrdiff_t>(n)));
            const Archive a(scratch);
            refused += a.opened == NM_AIR_CACHE_ERR_CORRUPT && !a.p;
        }
        Bytes longer = file;
        longer.push_back(0u);
        write_file(scratch, longer);
        check("a file cut off after any byte, and one that is too long", refused == file.size() && Archive(scratch).opened == NM_AIR_CACHE_ERR_CORRUPT);
    }

    // One wrong byte anywhere: the file or that program is refused, and nothing wrong ever comes out.
    {
        size_t bad = 0, harmless = 0, not_opened = 0;
        for (size_t at = 0; at < file.size(); ++at) {
            Bytes b = file;
            b[at] ^= 0x21u;
            write_file(scratch, b);
            const Archive a(scratch);
            if (a.opened != NM_AIR_CACHE_HIT) {
                ++not_opened;
                continue;
            }
            size_t hits = 0;
            for (const Program *p : all) {
                const NmAirCacheStatus st = load(a, *p, key_of(*p));
                hits += st == NM_AIR_CACHE_HIT;
                bad += st == NM_AIR_CACHE_STORED;
            }
            harmless += hits != 2u;
            if (get(serialize(a), 8, 4) != 2u) ++bad;  // the damaged program is left out of the next file
        }
        check("one wrong byte costs one program or the file", bad == 0 && harmless == 0 && not_opened >= kHead && not_opened < file.size());
    }

    // An index that lies.
    {
        const size_t blobs = kHead + 3u * kIndex, second = kHead + kIndex;
        const std::pair<const char *, std::function<void(Bytes &)>> lies[] = {
            {"another format", [](Bytes &b) { b[7] = '2'; }},
            {"a word that must be 0", [](Bytes &b) { b[12] = 1u; }},
            {"4294967295 programs", [](Bytes &b) { put(b, 8, 0xFFFFFFFFu, 4); }},
            {"one program too many", [](Bytes &b) { put(b, 8, 4u, 4); }},
            {"one program too few", [](Bytes &b) { put(b, 8, 2u, 4); }},
            {"no programs", [](Bytes &b) { put(b, 8, 0u, 4); }},
            {"a position outside the file", [&](Bytes &b) { put(b, second + 32u, UINT64_MAX - 64u, 8); }},
            {"a position in the index", [&](Bytes &b) { put(b, second + 32u, 0u, 8); }},
            {"two programs in the same place", [&](Bytes &b) { put(b, second + 32u, blobs, 8); }},
            {"a size of 2^64 - 1", [&](Bytes &b) { put(b, second + 40u, UINT64_MAX, 8); }},
            {"a size of 0", [&](Bytes &b) { put(b, second + 40u, 0u, 8); }},
            {"a size up to one byte behind the end", [&](Bytes &b) { put(b, second + 40u, b.size() - get(b, second + 32u, 8) + 1u, 8); }},
            {"a program twice", [&](Bytes &b) { std::copy_n(b.begin() + kHead, 32, b.begin() + static_cast<ptrdiff_t>(second)); }},
            {"programs out of order", [&](Bytes &b) { std::swap_ranges(b.begin() + kHead, b.begin() + kHead + 32, b.begin() + static_cast<ptrdiff_t>(second)); }},
        };
        std::string believed;
        for (const auto &[what, lie] : lies) {
            Bytes b = file;
            lie(b);
            write_file(scratch, b);
            const Archive a(scratch);
            if (a.opened != NM_AIR_CACHE_ERR_CORRUPT || a.p) believed += std::string(" ") + what + ";";
        }
        if (!believed.empty()) std::printf("believed:%s\n", believed.c_str());
        check("an index that lies is refused", believed.empty());
    }

    // Programs built on purpose, with the right checksum: nothing may be read or written outside of them (ASan), and what the
    // driver relies on must be true.
    {
        const size_t at = get(file, kHead + 32u, 8), size = get(file, kHead + 40u, 8);
        const Program *first = nullptr;
        for (const Program *p : all) {
            const NmAirCacheKey key = key_of(*p);
            if (std::memcmp(key.bytes, file.data() + kHead, 32) == 0) first = p;
        }
        if (!first) return 1;
        std::mt19937 rnd(20261224u);
        size_t loaded = 0, refused = 0;
        for (int round = 0; round < 20000; ++round) {
            Bytes b = file;
            for (uint32_t n = 1u + rnd() % 4u; n > 0u; --n) {
                const bool header = rnd() % 2u;
                const size_t where = at + (header ? 16u + 4u * (rnd() % 12u) : 128u + rnd() % (size - 128u));
                static constexpr uint32_t kValues[] = {0u, 1u, 2u, 255u, 256u, 1024u, 4096u, 65536u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu};
                if (header) put(b, where, get(b, where, 4) + kValues[rnd() % std::size(kValues)], 4);
                else b[where] = static_cast<uint8_t>(rnd());
            }
            sign(b, at, size);
            write_file(scratch, b);
            const Archive a(scratch);
            NmAirCompiledShader s{};
            const NmAirCacheKey key = key_of(*first);
            if (nm_air_archive_load(a.p, kChip, &key, &s) == NM_AIR_CACHE_HIT) {
                ++loaded;
                const NmAirReflection &r = s.reflection;
                if (r.constant_data_offset > s.ir3_byte_count || r.constant_data_size > s.ir3_byte_count - r.constant_data_offset) std::abort();
                nm_air_shader_free(&s);
            } else {
                ++refused;
            }
        }
        std::printf("20000 programs built on purpose: %zu loaded, %zu refused\n", loaded, refused);
        check("programs built on purpose", loaded > 0u && refused > 0u);

        // The code of another program under this one's description: the pipeline cache tells programs apart by that hash.
        Bytes b = file;
        const std::string code(reinterpret_cast<const char *>(first->ir3.data()), first->ir3.size());
        const size_t code_at = std::string(b.begin(), b.end()).find(code);
        if (code_at == std::string::npos) return 1;
        b[code_at + 5u] ^= 1u;
        sign(b, at, size);
        write_file(scratch, b);
        const Archive a(scratch);
        check("code that is not what its description says", a.opened == NM_AIR_CACHE_HIT && load(a, *first, key_of(*first)) == NM_AIR_CACHE_ERR_CORRUPT);
    }

    // One archive for all threads of a program that builds its pipelines at the same time.
    {
        Archive a;
        std::vector<std::thread> threads;
        std::array<bool, 4> ok{};
        for (uint32_t t = 0; t < ok.size(); ++t) {
            threads.emplace_back([&, t] {
                ok[t] = true;
                for (uint32_t n = 0; n < 60u; ++n) {
                    const Program p(kChip, 10u + n);  // every thread the same ones
                    const NmAirCacheKey key = key_of(p);
                    ok[t] = ok[t] && nm_air_archive_add(a.p, &key, &p.shader) == NM_AIR_CACHE_STORED && load(a, p, key) == NM_AIR_CACHE_HIT;
                    if (n % 16u == t) (void)serialize(a);
                }
            });
        }
        for (std::thread &t : threads) t.join();
        check("four threads", ok[0] && ok[1] && ok[2] && ok[3] && get(serialize(a), 8, 4) == 60u);
    }
    return failed != 0;
}
