// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// Compiles a list of programs again, for another driver version or on another machine. The store entries of the driver say
// which program they are (nm_air_request_describe); with the libraries at hand each request can be made again. The result is a
// folder of store entries for pack_air_cache.py. build_air_programs.py makes the list, builds this tool and checks the result.
//
//   nm_air_build_programs --programs LIST --libraries PATH... --out DIR [--chip 0x44050a31] [--threads N]
//
// LIST: one description per line (pack_air_cache.py --list). PATH: a library, or a folder that is searched for *.metallib.
// Each program that is not built is named on stderr with the reason; the last line on stdout is the count, as JSON.
#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/mtlb_parser.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

// --- the JSON of a description: texts, whole numbers, lists, objects -------------------------------------------------------
struct Json {
    enum Kind { kNone, kNumber, kText, kList, kObject } kind = kNone;
    uint64_t number = 0u;
    std::string text;
    std::vector<Json> items;         // of a list or an object
    std::vector<std::string> names;  // of an object's items

    const Json &operator[](const char *name) const {
        static const Json none;
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == name) return items[i];
        }
        return none;
    }
};

struct JsonReader {
    const char *p;
    const char *end;

    bool take(char c) {
        if (p == end || *p != c) return false;
        ++p;
        return true;
    }
    bool text(std::string &out) {
        if (!take('"')) return false;
        while (p != end && *p != '"') {
            if (*p != '\\') {
                out.push_back(*p++);
                continue;
            }
            if (++p == end) return false;
            const char c = *p++;
            if (c == 'u') {   // only control characters are written this way
                if (end - p < 4) return false;
                out.push_back(static_cast<char>(std::strtoul(std::string(p, p + 4).c_str(), nullptr, 16)));
                p += 4;
            } else if (c == '"' || c == '\\' || c == '/') {
                out.push_back(c);
            } else {
                return false;
            }
        }
        return take('"');
    }
    bool value(Json &out, int depth = 0) {
        if (p == end || depth > 16) return false;
        if (*p == '"') {
            out.kind = Json::kText;
            return text(out.text);
        }
        if (*p >= '0' && *p <= '9') {
            out.kind = Json::kNumber;
            while (p != end && *p >= '0' && *p <= '9') out.number = out.number * 10u + static_cast<uint64_t>(*p++ - '0');
            return true;
        }
        const bool object = (*p == '{');
        if (!object && *p != '[') return false;
        ++p;
        out.kind = object ? Json::kObject : Json::kList;
        const char close = object ? '}' : ']';
        if (take(close)) return true;
        do {
            Json item;
            std::string name;
            if (object && (!text(name) || !take(':'))) return false;
            if (!value(item, depth + 1)) return false;
            if (object) out.names.push_back(std::move(name));
            out.items.push_back(std::move(item));
        } while (take(','));
        return take(close);
    }
};

std::string hex(const uint8_t *p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s.push_back(kHex[p[i] >> 4]);
        s.push_back(kHex[p[i] & 0xFu]);
    }
    return s;
}

// --- the libraries, by nm_air_metallib_digest() ----------------------------------------------------------------------------
struct Library {
    const uint8_t *data = nullptr;
    size_t size = 0u;
};
std::map<std::string, Library> gLibraries;

void add_library(const std::filesystem::path &path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    if (fd < 0) return;
    if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        const size_t size = static_cast<size_t>(st.st_size);
        void *data = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        uint8_t digest[32]{};
        if (data != MAP_FAILED) {
            const Library lib{static_cast<const uint8_t *>(data), size};
            if (nm_air_metallib_digest(lib.data, size, digest) != NM_AIR_OK || !gLibraries.emplace(hex(digest, 32u), lib).second) {
                (void)::munmap(data, size);
            }
        }
    }
    (void)::close(fd);
}

// --- one program -----------------------------------------------------------------------------------------------------------
struct Program {
    NmAirCompileRequest req{};
    std::string missing;   // why it cannot be made again
    std::deque<std::string> texts;
    std::deque<std::vector<NmAirFuncConstValue>> constants;
    std::deque<std::vector<NmAirLinkedFunction>> linked;
    std::deque<std::vector<NmAirStitchArg>> args;
    std::deque<std::vector<NmAirStitchNode>> nodes;
    std::vector<NmAirStitchGraph> graphs;

    const char *keep(const std::string &s) { return texts.emplace_back(s).c_str(); }

    bool fail(const std::string &why) {
        if (missing.empty()) missing = why;
        return false;
    }

    // Where a function comes from and its constants. `out`: a request or a linked function, their fields have the same names.
    template <typename T>
    bool function(const Json &j, const std::string &name, T &out) {
        if (const std::string &lib = j["lib"].text; !lib.empty()) {
            const auto it = gLibraries.find(lib);
            if (it == gLibraries.end()) return fail("its library is not among those given");
            out.metallib_bytes = it->second.data;
            out.metallib_size = it->second.size;
            nm::air::MtlbArchive arc;
            std::string err;
            uint8_t digest[32]{};
            if (!nm::air::parse_mtlb(out.metallib_bytes, out.metallib_size, false, arc, err)) return fail(err);
            const nm::air::MtlbFunctionEntry *fe = arc.find_function(name);
            if (!fe && arc.functions.size() == 1u) fe = &arc.functions[0];
            if (!fe || !fe->bitcode_ptr) return fail("its library has no such function");
            nm::air::sha256_bytes(fe->bitcode_ptr, fe->bitcode_size, digest);
            if (hex(digest, 32u) != j["code"].text) return fail("the function in the library is another one");
        } else if (!j["code"].text.empty()) {
            return fail("it was made from code that is in no library");
        }
        auto &fcs = constants.emplace_back();
        for (const Json &c : j["fcs"].items) {
            NmAirFuncConstValue v{};
            if (c.items.size() != 3u || c.items[2].text.size() > 2u * sizeof(v.data)) return fail("its constants cannot be read");
            v.index = static_cast<uint32_t>(c.items[0].number);
            v.type = static_cast<uint32_t>(c.items[1].number);
            v.size = static_cast<uint32_t>(c.items[2].text.size() / 2u);
            for (uint32_t i = 0; i < v.size; ++i) {
                v.data[i] = static_cast<uint8_t>(std::strtoul(c.items[2].text.substr(2u * i, 2u).c_str(), nullptr, 16));
            }
            fcs.push_back(v);
        }
        out.func_constants = fcs.empty() ? nullptr : fcs.data();
        out.func_constant_count = static_cast<uint32_t>(fcs.size());
        return true;
    }

    bool functions(const Json &list, const NmAirLinkedFunction *&out, uint32_t &count) {
        auto &fns = linked.emplace_back();
        for (const Json &j : list.items) {
            NmAirLinkedFunction f{};
            const std::string &sym = j["sym"].text, &fn = j["fn"].text;
            f.symbol_name = keep(sym);
            f.entry_name = keep(fn);
            std::string name = fn.empty() ? sym : fn;
            static constexpr char kVisible[] = ".MTL_VISIBLE_FN_REF";
            if (const size_t n = sizeof(kVisible) - 1u; name.size() > n && name.compare(name.size() - n, n, kVisible) == 0) {
                name.resize(name.size() - n);
            }
            if (!function(j, name, f)) return false;
            fns.push_back(f);
        }
        out = fns.empty() ? nullptr : fns.data();
        count = static_cast<uint32_t>(fns.size());
        return true;
    }

    bool read(const Json &j) {
        if (j.kind != Json::kObject || j["fn"].kind != Json::kText || j["local_size"].items.size() != 3u) return fail("it cannot be read");
        req.function_name = keep(j["fn"].text);
        req.flags = static_cast<uint32_t>(j["flags"].number);
        for (size_t i = 0; i < 3u; ++i) req.local_size_override[i] = static_cast<uint32_t>(j["local_size"].items[i].number);
        if (!function(j, j["fn"].text, req) || !functions(j["linked"], req.linked_functions, req.linked_function_count)) return false;
        for (const Json &g : j["stitched"].items) {
            NmAirStitchGraph graph{};
            graph.symbol_name = keep(g["sym"].text);
            graph.output_node_index = static_cast<uint32_t>(g["output"].number);
            auto &list = nodes.emplace_back();
            for (const Json &n : g["nodes"].items) {
                if (n.items.size() != 2u) return fail("its stitched functions cannot be read");
                auto &a = args.emplace_back();
                for (const Json &x : n.items[1].items) {
                    if (x.items.size() != 2u) return fail("its stitched functions cannot be read");
                    a.push_back(NmAirStitchArg{static_cast<uint32_t>(x.items[0].number), static_cast<uint32_t>(x.items[1].number)});
                }
                NmAirStitchNode node{};
                node.callee_name = keep(n.items[0].text);
                node.args = a.empty() ? nullptr : a.data();
                node.arg_count = static_cast<uint32_t>(a.size());
                list.push_back(node);
            }
            graph.nodes = list.data();
            graph.node_count = static_cast<uint32_t>(list.size());
            if (!functions(g["functions"], graph.functions, graph.function_count)) return false;
            graphs.push_back(graph);
        }
        req.stitched_functions = graphs.empty() ? nullptr : graphs.data();
        req.stitched_function_count = static_cast<uint32_t>(graphs.size());
        return true;
    }
};

} // namespace

int main(int argc, char **argv) {
    std::string programs, out;
    std::vector<std::string> libraries;
    uint32_t chip = NM_AIR_CHIP_ADRENO_840;
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--programs" && i + 1 < argc) programs = argv[++i];
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--chip" && i + 1 < argc) chip = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1u, static_cast<unsigned>(std::atoi(argv[++i])));
        else if (a == "--libraries") while (i + 1 < argc && argv[i + 1][0] != '-') libraries.emplace_back(argv[++i]);
        else programs.clear(), i = argc;
    }
    if (programs.empty() || out.empty() || libraries.empty()) {
        std::fprintf(stderr, "usage: %s --programs LIST --libraries PATH... --out DIR [--chip 0x44050a31] [--threads N]\n", argv[0]);
        return 2;
    }
    for (const std::string &path : libraries) {
        std::error_code ec;
        if (!std::filesystem::is_directory(path, ec)) {
            add_library(path);
            continue;
        }
        using Walk = std::filesystem::recursive_directory_iterator;
        for (Walk it(path, std::filesystem::directory_options::skip_permission_denied, ec), last; it != last; it.increment(ec)) {
            if (it->path().extension() == ".metallib") add_library(it->path());
            if (ec) break;
        }
    }

    std::vector<std::string> lines;
    std::ifstream f(programs);
    std::set<std::string> known;
    for (std::string line; std::getline(f, line);) {
        if (!line.empty() && known.insert(line).second) lines.push_back(line);
    }
    std::atomic<size_t> next{0};
    std::atomic<uint32_t> built{0}, refused{0}, not_made{0}, same_key{0}, other_key{0};
    std::mutex say;
    const std::string revision = nm_air_compiler_revision();
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1u)) < lines.size();) {
            const std::string &line = lines[i];
            Json j;
            JsonReader reader{line.data(), line.data() + line.size()};
            Program p;
            NmAirCacheKey key{};
            std::string why;
            if (!reader.value(j) || reader.p != reader.end) why = "it cannot be read";
            else if (!p.read(j)) why = p.missing;
            else if (nm_air_cache_compute_key(chip, &p.req, &key) != NM_AIR_OK) why = "it has no key";
            if (!why.empty()) {
                not_made.fetch_add(1u);
            } else {
                // An entry of this very driver version has the key of the request it was made from: the proof that the request is right.
                if (j["revision"].text == revision && j["chip"].number == chip) (j["key"].text == key.hex ? same_key : other_key).fetch_add(1u);
                NmAirCompiledShader shader{};
                uint32_t how = 0u;
                const NmAirStatus st = nm_air_compile_shared(chip, &key, &p.req, out.c_str(), &shader, &how);
                if (st != NM_AIR_OK) why = shader.error_detail_utf8 ? shader.error_detail_utf8 : "refused";
                else if (how & NM_AIR_SHARED_STORE_FAILED) why = "it cannot be stored";
                (why.empty() ? built : refused).fetch_add(1u);
                nm_air_shader_free(&shader);
            }
            if (!why.empty()) {
                std::lock_guard<std::mutex> guard(say);
                std::fprintf(stderr, "not built: %s: %s\n", j["fn"].text.c_str(), why.c_str());
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < threads; ++i) pool.emplace_back(work);
    work();
    for (auto &t : pool) t.join();
    std::printf("{\"revision\":\"%s\",\"libraries\":%zu,\"programs\":%zu,\"built\":%u,\"refused\":%u,\"not_made\":%u,\"same_key\":%u,\"other_key\":%u}\n",
                revision.c_str(), gLibraries.size(), lines.size(), built.load(), refused.load(), not_made.load(), same_key.load(),
                other_key.load());
    return other_key.load() == 0u ? 0 : 1;
}
