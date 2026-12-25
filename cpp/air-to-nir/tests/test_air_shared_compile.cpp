// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// nm_air_compile_shared() nm-par: the threads of a process compile at the same time with one compiler.
//
// Built without Mesa, the reader and the back end of the compiler are stand-ins (below). What is tested is everything between
// the key and the stored entry, on any machine and under the thread and the address checker:
//   test_air_shared_compile <empty folder>
// Each case runs in a process of its own: the compiler, the running requests and the counters belong to the process.
//
// Built with Mesa (-DNM_AIR_HAS_MESA=1), every function of the given metallibs, compiled by 1, 4 and 8 threads and by three
// threads that ask for the same function at the same moment, must be what nm_air_compile() makes of it alone:
//   test_air_shared_compile <metallib>...
#if defined(NM_AIR_HAS_MESA)
#include "air_to_nir/air_cache_cabi.h"
#else
#define parse_air_bitcode standin_parse_air_bitcode
#define parse_air_metadata standin_parse_air_metadata
#define compile_air_entry_to_ir3 standin_compile
#define nm_air_cache_store_ex standin_cache_store
#include "../src/air_to_nir_cabi.cpp"
#undef nm_air_cache_store_ex
extern "C" NmAirCacheStatus nm_air_cache_store_ex(const char *, const NmAirCacheKey *, const NmAirCompiledShader *, const NmAirCompileRequest *);
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(x)                                                                  \
    do {                                                                          \
        if (!(x)) {                                                               \
            std::fprintf(stderr, "FAIL: %s, line %d: %s\n", __func__, __LINE__, #x); \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace {

NmAirSharedStats stats() {
    NmAirSharedStats s{};
    nm_air_shared_stats(&s);
    return s;
}

void in_threads(unsigned n, const std::function<void(unsigned)> &work) {
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < n; ++i) threads.emplace_back(work, i);
    for (auto &t : threads) t.join();
}

#if !defined(NM_AIR_HAS_MESA)

// --- the stand-ins ---------------------------------------------------------------------------------------------------------
// A program is its number, repeated to the wanted size: small ones, large ones (they ask for a place in the back end, as
// ir3_pipeline.cpp does), ones with large bitcode, and ones the compiler refuses.
enum : uint32_t { kSmall = 0u, kLarge = 1000u, kLargeBitcode = 2000u, kRefused = 3000u, kPrograms = 4000u };
uint32_t kind_of(uint32_t id) { return id - id % 1000u; }

std::atomic<uint32_t> gStarted[kPrograms];      // how often the back end was called for a program
std::atomic<int> gLargeNow{0}, gLargeMost{0};   // large programs that are read or compiled at this moment
std::function<void(uint32_t)> gWhileCompiling;  // what a case does inside a compile
std::function<void()> gBeforeStore;             // and before an entry is written

void large_begins() {
    const int now = gLargeNow.fetch_add(1) + 1;
    int most = gLargeMost.load();
    while (now > most && !gLargeMost.compare_exchange_weak(most, now)) {}
}

// Waits until `there` is true; false after ten seconds, which only a fault can take.
bool wait_for(const std::function<bool()> &there) {
    for (int i = 0; i < 20000; ++i) {
        if (there()) return true;
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    return false;
}

std::vector<uint8_t> machine_code(uint32_t id) {
    std::vector<uint8_t> v(64u + id % 192u);
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>(id * 31u + i * 7u);
    return v;
}

} // namespace

namespace nm::air {
bool standin_parse_air_bitcode(const uint8_t *data, size_t size, AirModule &mod, std::string &) {
    uint32_t id = 0;
    std::memcpy(&id, data, sizeof(id));
    if (size >= kLargeBitcodeBytes) large_begins();   // until the back end has done with it
    AirEntryPointMeta entry;
    entry.stage = AirStage::Fragment;
    entry.func_name = "f" + std::to_string(id);
    entry.func_val_id = id;
    mod.entries.push_back(entry);
    return true;
}
bool standin_parse_air_metadata(AirModule &, std::string &) { return true; }

LoweringResult standin_compile(void *, uint32_t chip_id, const AirModule &, const AirEntryPointMeta &entry,
                               const LoweringOptions &opts, void *) {
    const uint32_t id = entry.func_val_id;
    LoweringResult res;
    gStarted[id].fetch_add(1u);
    LargeCompilePlace place(opts.large_gate);
    if (kind_of(id) == kLarge) {
        if (!place.try_take()) {
            res.no_place = true;
            return res;
        }
        large_begins();
    }
    if (kind_of(id) == kLargeBitcode) CHECK(opts.large_gate == nullptr);   // it has its place and must not ask for another
    if (gWhileCompiling) gWhileCompiling(id);
    if (kind_of(id) == kLarge || kind_of(id) == kLargeBitcode) gLargeNow.fetch_sub(1);
    if (kind_of(id) == kRefused) {
        res.status = NM_AIR_ERR_UNSUPPORTED_INTRINSIC;
        res.error_detail = "refused " + std::to_string(id);
        return res;
    }
    res.ir3_bytes = machine_code(id);
    res.reflection.chip_id = chip_id;
    res.reflection.binary_bytes = static_cast<uint32_t>(res.ir3_bytes.size());
    res.reflection.constlen_vec4s = id;
    NmAirBinding b{};
    b.metal_index = id;
    std::snprintf(b.name, sizeof(b.name), "b%u", id);
    res.meta.bindings.assign(1u + id % 3u, b);
    res.imm_words.assign(id % 5u, id);
    return res;
}
} // namespace nm::air

extern "C" NmAirCacheStatus standin_cache_store(const char *dir, const NmAirCacheKey *key, const NmAirCompiledShader *shader,
                                                const NmAirCompileRequest *req) {
    if (gBeforeStore) gBeforeStore();
    return nm_air_cache_store_ex(dir, key, shader, req);
}

namespace {
constexpr uint32_t kChip = NM_AIR_CHIP_ADRENO_840;

struct Answer {
    NmAirStatus status = NM_AIR_OK;
    uint32_t how = 0u;
    NmAirCompiledShader shader{};
    ~Answer() { nm_air_shader_free(&shader); }
};

struct Request {
    std::vector<uint32_t> words;
    std::string name;
    NmAirCompileRequest req{};
    NmAirCacheKey key{};
    explicit Request(uint32_t id, uint32_t flags = 0u)
        : words(kind_of(id) == kLargeBitcode ? nm::air::kLargeBitcodeBytes / 4u : 8u, id), name("f" + std::to_string(id)) {
        req.bitcode_bytes = reinterpret_cast<const uint8_t *>(words.data());
        req.bitcode_size = words.size() * 4u;
        req.function_name = name.c_str();
        req.flags = flags;
        CHECK(nm_air_cache_compute_key(kChip, &req, &key) == NM_AIR_OK);
    }
    Request(const Request &) = delete;   // req points into words and name
    Request &operator=(const Request &) = delete;
    void ask(Answer &a, const char *dir = nullptr) const {
        a.status = nm_air_compile_shared(kChip, &key, &req, dir, &a.shader, &a.how);
    }
};

void check_right(const Answer &a, uint32_t id) {
    if (kind_of(id) == kRefused) {
        CHECK(a.status == NM_AIR_ERR_UNSUPPORTED_INTRINSIC && a.shader.ir3_bytes == nullptr);
        CHECK(a.shader.error_detail_utf8 && a.shader.error_detail_utf8 == "refused " + std::to_string(id));
        return;
    }
    const std::vector<uint8_t> code = machine_code(id);
    const NmAirReflection &r = a.shader.reflection;
    CHECK(a.status == NM_AIR_OK && a.shader.ir3_byte_count == code.size());
    CHECK(std::memcmp(a.shader.ir3_bytes, code.data(), code.size()) == 0);
    CHECK(r.constlen_vec4s == id && r.binding_count == 1u + id % 3u && r.imm_word_count == id % 5u);
    for (uint32_t i = 0; i < r.binding_count; ++i) CHECK(r.bindings[i].name == "b" + std::to_string(id));
    for (uint32_t i = 0; i < r.imm_word_count; ++i) CHECK(r.imm_words[i] == id);
}

// --- the cases -------------------------------------------------------------------------------------------------------------
std::string gDir;

// Eight threads want the same program: one compiles it, each gets a result of its own.
void equal_requests() {
    gWhileCompiling = [](uint32_t) { CHECK(wait_for([] { return stats().joined == 7u; })); };
    const Request r(kSmall + 9u);
    Answer a[8];
    in_threads(8, [&](unsigned i) { r.ask(a[i]); });
    unsigned joined = 0;
    for (const Answer &x : a) {
        check_right(x, kSmall + 9u);
        if (x.how & NM_AIR_SHARED_JOINED) ++joined;
    }
    CHECK(joined == 7u && gStarted[kSmall + 9u] == 1u);
    CHECK(stats().programs == 1u && stats().most == 1u);
    for (int i = 0; i < 8; ++i) {   // no two share memory: change one, the others stay
        std::memset(a[i].shader.ir3_bytes, 0xee, a[i].shader.ir3_byte_count);
        a[i].shader.reflection.bindings[0].name[0] = '?';
        for (int k = i + 1; k < 8; ++k) check_right(a[k], kSmall + 9u);
    }
}

// No thread waits for the compile of another program, and the counters say that they overlapped.
void different_programs() {
    std::atomic<int> inside{0};
    gWhileCompiling = [&](uint32_t) {
        inside.fetch_add(1);
        CHECK(wait_for([&] { return inside == 4; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    };
    in_threads(4, [&](unsigned i) {
        Answer a;
        Request(kSmall + i).ask(a);
        check_right(a, kSmall + i);
    });
    const NmAirSharedStats s = stats();
    CHECK(s.programs == 4u && s.most == 4u && s.joined == 0u && s.waited == 0u);
    CHECK(s.wall_ns >= 20000000u && s.work_ns > s.wall_ns && s.work_ns <= 4u * s.wall_ns);
}

// Six large programs at once: two are compiled, four wait, and what waits does not count as work.
void large_programs(uint32_t kind) {
    std::atomic<int> first{0};
    gWhileCompiling = [&](uint32_t) {
        if (first.fetch_add(1) >= 2) return;
        CHECK(wait_for([] { return stats().waited == 4u; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    };
    in_threads(6, [&](unsigned i) {
        Answer a;
        Request(kind + i).ask(a);
        check_right(a, kind + i);
    });
    const NmAirSharedStats s = stats();
    CHECK(gLargeMost == 2 && gLargeNow == 0);
    CHECK(s.programs == 6u && s.waited == 4u && s.most >= 2u && s.most <= 6u);
    CHECK(s.wall_ns >= 200000000u && s.work_ns < 4u * s.wall_ns);
}
void large_in_the_back_end() { large_programs(kLarge); }
void large_bitcode() { large_programs(kLargeBitcode); }

// An equal request finds the program among the running ones or on the disk, at any moment, also while the entry is written.
void stored_before_it_leaves() {
    const std::string dir = gDir + "/store";
    const Request r(kSmall + 7u);
    int inside = 0;
    gBeforeStore = [&] {
        ++inside;
        std::thread([&] {
            Answer late;
            r.ask(late, dir.c_str());
            check_right(late, kSmall + 7u);
            CHECK(late.how == NM_AIR_SHARED_JOINED);
        }).join();
    };
    Answer a;
    r.ask(a, dir.c_str());
    check_right(a, kSmall + 7u);
    CHECK((a.how & NM_AIR_SHARED_STORED) && !(a.how & NM_AIR_SHARED_STORE_FAILED));
    CHECK(inside == 1 && gStarted[kSmall + 7u] == 1u);
    Answer kept;
    CHECK(nm_air_cache_load(dir.c_str(), kChip, &r.key, &kept.shader) == NM_AIR_CACHE_HIT);
    check_right(kept, kSmall + 7u);

    gBeforeStore = nullptr;   // a folder that cannot be made: the program is there all the same
    const Request r2(kSmall + 8u);
    Answer b;
    r2.ask(b, "/dev/null/store");
    check_right(b, kSmall + 8u);
    CHECK((b.how & NM_AIR_SHARED_STORE_FAILED) && !(b.how & NM_AIR_SHARED_STORED));
}

// What is refused is refused for the threads that joined too, with its text, and is not stored.
void refused_programs() {
    const std::string dir = gDir + "/refused";
    gWhileCompiling = [](uint32_t) { CHECK(wait_for([] { return stats().joined == 3u; })); };
    const Request r(kRefused + 1u);
    in_threads(4, [&](unsigned) {
        Answer a;
        r.ask(a, dir.c_str());
        check_right(a, kRefused + 1u);
        CHECK((a.how & (NM_AIR_SHARED_STORED | NM_AIR_SHARED_STORE_FAILED)) == 0u);
    });
    CHECK(gStarted[kRefused + 1u] == 1u);
    NmAirCompiledShader none{};
    CHECK(nm_air_cache_load(dir.c_str(), kChip, &r.key, &none) == NM_AIR_CACHE_MISS);
}

// The key says nothing about a text that is asked for: such requests are not joined and not stored.
void requests_that_stay_alone() {
    const std::string dir = gDir + "/alone";
    std::atomic<int> inside{0};
    gWhileCompiling = [&](uint32_t) {
        inside.fetch_add(1);
        CHECK(wait_for([&] { return inside == 2; }));
    };
    const Request r(kSmall + 5u, NM_AIR_FLAG_CAPTURE_NIR);
    in_threads(2, [&](unsigned) {
        Answer a;
        r.ask(a, dir.c_str());
        check_right(a, kSmall + 5u);
        CHECK((a.how & ~static_cast<uint32_t>(NM_AIR_SHARED_ASK_TRIM)) == 0u);
    });
    CHECK(gStarted[kSmall + 5u] == 2u);
}

// The compiler goes when nobody has used it for a while, never under a compile, and one caller is asked to see to it.
void compiler_is_given_back() {
    uint64_t during = 0;
    gWhileCompiling = [&](uint32_t) { during = nm_air_shared_compilers_trim(0u); };
    Answer a[3];
    Request(kLarge + 1u).ask(a[0]);
    CHECK(during != 0u && (a[0].how & NM_AIR_SHARED_ASK_TRIM));
    gWhileCompiling = nullptr;
    Request(kSmall + 2u).ask(a[1]);
    CHECK(!(a[1].how & NM_AIR_SHARED_ASK_TRIM));
    const uint64_t hour = 3600ull * 1000000000ull, left = nm_air_shared_compilers_trim(hour);
    CHECK(left != 0u && left <= hour);
    CHECK(nm_air_shared_compilers_trim(0u) == 0u);
    Request(kSmall + 3u).ask(a[2]);
    CHECK(a[2].how & NM_AIR_SHARED_ASK_TRIM);
    check_right(a[0], kLarge + 1u);
    check_right(a[1], kSmall + 2u);
    check_right(a[2], kSmall + 3u);
}

// All of it at once.
void many_threads() {
    const std::string dir = gDir + "/many";
    std::deque<Request> programs;
    std::vector<uint32_t> ids;
    for (uint32_t kind : {kSmall, kLarge, kLargeBitcode, kRefused}) {
        for (uint32_t i = 0; i < (kind == kSmall ? 24u : 6u); ++i) ids.push_back(kind + i);
    }
    for (uint32_t id : ids) programs.emplace_back(id);
    gWhileCompiling = [](uint32_t id) { std::this_thread::sleep_for(std::chrono::microseconds(id % 7u * 100u)); };
    std::atomic<bool> stop{false};
    std::thread trimmer([&] {
        while (!stop) {
            (void)nm_air_shared_compilers_trim(0u);
            std::this_thread::yield();
        }
    });
    constexpr unsigned kThreads = 12u, kEach = 150u;
    in_threads(kThreads, [&](unsigned t) {
        std::mt19937 random(t);
        for (unsigned i = 0; i < kEach; ++i) {
            const size_t n = random() % ids.size();
            Answer a;
            programs[n].ask(a, (i % 2u) ? dir.c_str() : nullptr);
            check_right(a, ids[n]);
        }
    });
    stop = true;
    trimmer.join();
    const NmAirSharedStats s = stats();
    CHECK(gLargeMost <= 2 && gLargeNow == 0);
    CHECK(s.programs + s.joined == kThreads * kEach && s.most >= 1u && s.most <= kThreads);
}

bool run(const char *name, void (*test)()) {
    std::fflush(nullptr);
    const pid_t child = fork();
    if (child == 0) {
        alarm(120);   // a lock-up ends here
        test();
        std::exit(0);
    }
    int status = 0;
    (void)waitpid(child, &status, 0);
    const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (ok) std::printf("PASS: shared compile, %s\n", name);
    else if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM) std::printf("FAIL: shared compile, %s: locked up\n", name);
    else std::printf("FAIL: shared compile, %s\n", name);
    return ok;
}
#endif

} // namespace

#if !defined(NM_AIR_HAS_MESA)
int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <empty folder>\n", argv[0]);
        return 2;
    }
    gDir = argv[1];
    bool ok = run("equal requests are compiled once", equal_requests);
    ok = run("different programs overlap", different_programs) && ok;
    ok = run("two large programs at a time", large_in_the_back_end) && ok;
    ok = run("large bitcode is not read without a place", large_bitcode) && ok;
    ok = run("an entry is stored before the request leaves", stored_before_it_leaves) && ok;
    ok = run("refused programs", refused_programs) && ok;
    ok = run("requests that stay alone", requests_that_stay_alone) && ok;
    ok = run("the compiler is given back", compiler_is_given_back) && ok;
    ok = run("many threads", many_threads) && ok;
    return ok ? 0 : 1;
}
#else

namespace {
struct Job {
    const std::vector<uint8_t> *library;
    std::string name;
    uint32_t stage;
    NmAirStatus status = NM_AIR_OK;
    std::vector<uint8_t> result;
};

void add(std::vector<uint8_t> &to, const void *p, size_t n) {
    const auto *b = static_cast<const uint8_t *>(p);
    if (n != 0u) to.insert(to.end(), b, b + n);
}

// Machine code, reflection and all its tables, or the reason why there are none.
std::vector<uint8_t> all_of(const NmAirCompiledShader &s) {
    std::vector<uint8_t> v;
    add(v, s.ir3_bytes, s.ir3_byte_count);
    NmAirReflection r = s.reflection;
    add(v, r.bindings, r.binding_count * sizeof(*r.bindings));
    add(v, r.inputs, r.input_count * sizeof(*r.inputs));
    add(v, r.outputs, r.output_count * sizeof(*r.outputs));
    add(v, r.func_constants, r.func_constant_count * sizeof(*r.func_constants));
    add(v, r.ubo_ranges, r.ubo_range_count * sizeof(*r.ubo_ranges));
    add(v, r.inline_samplers, r.inline_sampler_count * sizeof(*r.inline_samplers));
    add(v, r.imm_words, r.imm_word_count * sizeof(*r.imm_words));
    r.bindings = nullptr;
    r.inputs = r.outputs = nullptr;
    r.func_constants = nullptr;
    r.ubo_ranges = nullptr;
    r.inline_samplers = nullptr;
    r.imm_words = nullptr;
    add(v, &r, sizeof(r));
    if (s.error_detail_utf8) add(v, s.error_detail_utf8, std::strlen(s.error_detail_utf8));
    return v;
}

NmAirCompileRequest request(const Job &j) {
    NmAirCompileRequest r{};
    r.metallib_bytes = j.library->data();
    r.metallib_size = j.library->size();
    r.function_name = j.name.c_str();
    r.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_SINGLE_SAMPLE;
    if (j.stage == NM_AIR_STAGE_FRAGMENT) r.flags |= NM_AIR_FLAG_FS_DESC_SET_1;
    return r;
}

void check_same(const Job &j, NmAirStatus status, NmAirCompiledShader &s) {
    const bool same = status == j.status && all_of(s) == j.result;
    nm_air_shader_free(&s);
    if (same) return;
    std::fprintf(stderr, "FAIL: %s is not what one thread makes of it\n", j.name.c_str());
    std::exit(1);
}

void ask(const Job &j) {
    const NmAirCompileRequest r = request(j);
    NmAirCacheKey key{};
    CHECK(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_840, &r, &key) == NM_AIR_OK);
    NmAirCompiledShader s{};
    const NmAirStatus status = nm_air_compile_shared(NM_AIR_CHIP_ADRENO_840, &key, &r, nullptr, &s, nullptr);
    check_same(j, status, s);
}
} // namespace

int main(int argc, char **argv) {
    std::vector<std::vector<uint8_t>> libraries;
    for (int i = 1; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        libraries.emplace_back(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    NmAirCompiler *compiler = nullptr;
    CHECK(nm_air_compiler_create(NM_AIR_CHIP_ADRENO_840, &compiler) == NM_AIR_OK);
    std::vector<Job> jobs;
    for (const auto &library : libraries) {
        NmAirFunctionDesc *functions = nullptr;
        uint32_t count = 0;
        CHECK(nm_air_metallib_list_functions(library.data(), library.size(), 0, &functions, &count) == NM_AIR_OK);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t stage = functions[i].stage;
            if (functions[i].bitcode_size == 0u ||
                (stage != NM_AIR_STAGE_VERTEX && stage != NM_AIR_STAGE_FRAGMENT && stage != NM_AIR_STAGE_COMPUTE)) continue;
            Job j{&library, functions[i].name, stage, NM_AIR_OK, {}};
            const NmAirCompileRequest r = request(j);
            NmAirCompiledShader s{};
            j.status = nm_air_compile(compiler, &r, &s);
            j.result = all_of(s);
            nm_air_shader_free(&s);
            jobs.push_back(std::move(j));
        }
        nm_air_metallib_free_functions(functions);
    }
    nm_air_compiler_destroy(compiler);
    CHECK(!jobs.empty());
    for (unsigned threads : {1u, 4u, 8u}) {
        std::shuffle(jobs.begin(), jobs.end(), std::mt19937(threads));
        std::atomic<size_t> next{0};
        in_threads(threads, [&](unsigned) {
            for (size_t i; (i = next.fetch_add(1)) < jobs.size();) ask(jobs[i]);
        });
        std::printf("PASS: %zu functions, %u threads\n", jobs.size(), threads);
    }
    in_threads(3, [&](unsigned) {
        for (const Job &j : jobs) ask(j);
    });
    const NmAirSharedStats s = stats();
    std::printf("PASS: %zu functions, three equal requests at once; compiled %u, joined %u, at most %u at the same moment\n",
                jobs.size(), s.programs, s.joined, s.most);
    return 0;
}
#endif
