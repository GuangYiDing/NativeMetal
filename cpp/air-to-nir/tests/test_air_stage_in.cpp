// SPDX-License-Identifier: BSD-2-Clause-Patent
// [[stage_in]], [[grid_origin]] and [[grid_size]] of kernels: built as AIR, compiled by the real pipeline for an Adreno 829 and run
// on the CPU just before ir3 takes over (kernel_run.hpp).
#include "air_stage_in.hpp"
#include "kernel_run.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using namespace nm::air;
using namespace nm::air::test;

namespace {

int g_failed = 0;
void check(const std::string &wrong, const std::string &name) {
    std::printf("[%s] %s%s%s\n", wrong.empty() ? "PASS" : "FAIL", name.c_str(), wrong.empty() ? "" : ": ", wrong.c_str());
    g_failed += !wrong.empty();
}
std::string differ(const std::vector<uint32_t> &got, const std::vector<uint32_t> &want) {
    for (size_t i = 0; i < want.size(); ++i)
        if (i >= got.size() || got[i] != want[i]) {
            char text[96];
            std::snprintf(text, sizeof(text), "word %zu: %08x, not %08x", i, i < got.size() ? got[i] : 0u, want[i]);
            return text;
        }
    return got.size() == want.size() ? "" : "size";
}

// The table of buffer addresses with the region at `region` of buffer 30.
Bytes table_with_region(uint32_t region) {
    std::vector<uint64_t> t(32);
    for (uint64_t i = 0; i < 31; ++i) t[i] = (i + 1) * NirExec::kVaStep;
    t[31] = 31 * NirExec::kVaStep + region;
    return to_bytes(t);
}
void set_region(Kernel &k, std::array<uint32_t, 3> origin, std::array<uint32_t, 3> size) {
    std::vector<uint32_t> words(4, 0xdeadbeefu);  // The region lies somewhere in its buffer
    words.insert(words.end(), origin.begin(), origin.end());
    words.insert(words.end(), size.begin(), size.end());
    words.resize(12);
    k.memory[30] = to_bytes(words);
    k.memory[31] = table_with_region(16);
}
bool reads(const Kernel &k, uint32_t kind, uint32_t slot) {
    return std::any_of(k.compiled.meta.bindings.begin(), k.compiled.meta.bindings.end(),
                       [&](const NmAirBinding &b) { return b.kind == kind && b.desc_slot == slot; });
}
Kernel::Body give_back(uint32_t n) {
    return [n](Kernel &, const Kernel::Values &v) { return Kernel::Values(v.end() - n, v.end()); };
}

constexpr uint32_t kCount = 64;

std::vector<uint32_t> read_format(uint32_t format, bool floats, const Bytes &data, uint32_t stride, uint32_t offset, bool constant = false) {
    NmAirStageIn from{};
    from.attributes[7] = {format, offset, constant ? 0u : 5u, stride, 5, 1};
    Kernel k;
    k.stage_in = {{AirArgKind::VertexInput, 7, floats ? F32.of(4) : I32.of(4), floats ? "float4" : "uint4"}};
    k.stage_in_from = &from;
    set_region(k, {}, {});
    if (!constant) {
        k.memory[5] = data;
        std::vector<uint32_t> r = from_bytes<uint32_t>(k.run({}, {}, {floats ? F32.of(4) : I32.of(4)}, kCount, give_back(1))[0]);
        if (!reads(k, NM_AIR_BIND_BUFFER_DEVICE, 5) || !reads(k, NM_AIR_BIND_STAGE_IN_REGION, 31)) throw std::runtime_error("bindings");
        return r;
    }
    k.input_is_constant = true;
    return from_bytes<uint32_t>(k.run({I32}, {data}, {F32.of(4), I32}, kCount, [](Kernel &, const Kernel::Values &v) { return Kernel::Values{v[1], v[0]}; })[0]);
}

// Values from the definitions of the formats: IEEE 754, the normalized rules of the Metal specification, 11/11/10 and shared
// exponent floats.
void test_values() {
    const float t = 1.0f / 3.0f;
    struct { uint32_t format; std::vector<uint8_t> bytes; std::array<float, 4> want; } cases[] = {
        {9, {0, 255, 51, 102}, {0, 1, 0.2f, 0.4f}},                                      // UChar4Normalized
        {12, {127, 0x80, 0x81, 0}, {1, -1, -1, 0}},                                      // Char4Normalized
        {42, {255, 51, 0, 102}, {0, 0.2f, 1, 0.4f}},                                     // UChar4Normalized_BGRA
        {47, {51}, {0.2f, 0, 0, 1}},                                                     // UCharNormalized
        {22, {0xff, 0x7f, 0x00, 0x80}, {1, -1, 0, 1}},                                   // Short2Normalized
        {25, {0x00, 0x3c, 0x01, 0x00}, {1, 0x1p-24f, 0, 1}},                             // Half2
        {30, {0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0, 0, 0, 0, 0x3f}, {1, -2, 0.5f, 1}},        // Float3
        {41, {0xff, 0x03, 0x00, 0x40}, {1, 0, 0, t}},                                    // UInt1010102Normalized
        {40, {0x00, 0xfe, 0x07, 0x40}, {-1, 1, 0, 1}},                                   // Int1010102Normalized
        {54, {0xc0, 0x03, 0x20, 0x70}, {1, 2, 0.5f, 1}},                                 // FloatRG11B10: 0x3c0, 0x400, 0x1c0
        {55, {0x00, 0x01, 0x01, 0x80}, {1, 0.5f, 0, 1}},                                 // FloatRGB9E5: 256, 128, 0, exponent 16
        {1, {3, 250}, {3, 250, 0, 1}},                                                   // UChar2, read as float
        {16, {0xfe, 0xff, 5, 0}, {-2, 5, 0, 1}},                                         // Short2, read as float
    };
    for (const auto &c : cases) {
        std::string wrong;
        try {
            Bytes data(kCount * 16);
            for (uint32_t i = 0; i < kCount; ++i) std::copy(c.bytes.begin(), c.bytes.end(), data.begin() + i * 16);
            const std::vector<uint32_t> got = read_format(c.format, true, data, 16, 0);
            for (uint32_t i = 0; i < 4 && wrong.empty(); ++i) {
                float v;
                std::memcpy(&v, &got[i], 4);
                if (!(std::fabs(v - c.want[i]) <= std::fabs(c.want[i]) * 1.2e-7f)) wrong = "lane " + std::to_string(i) + ": " + std::to_string(v);
            }
        } catch (const std::exception &e) { wrong = e.what(); }
        check(wrong, "values of format " + std::to_string(c.format));
    }
}

// Every format with random bits against the decoder for the CPU, at an odd multiple of its scalar as offset and stride.
void test_formats() {
    std::mt19937 random(1);
    uint32_t formats = 0;
    std::string wrong;
    for (uint32_t f = 1; f <= 55 && wrong.empty(); ++f) {
        const nm_vertex::Format format = nm_vertex::vertex_format(f);
        if (!format.bytes()) continue;
        ++formats;
        const uint32_t align = std::min(4u, format.bytes()), stride = format.bytes() + 3 * align, offset = align;
        Bytes data((offset + stride * kCount + 15) & ~15u);
        for (uint8_t &b : data) b = static_cast<uint8_t>(random());
        for (int floats = format.integers() ? 0 : 1; floats < 2 && wrong.empty(); ++floats) {
            try {
                const std::vector<uint32_t> got = read_format(f, floats, data, stride, offset);
                for (uint32_t i = 0; i < kCount && wrong.empty(); ++i) {
                    uint32_t want[4];
                    nm_vertex::fetch(format, &data[offset + i * stride], floats, want);
                    for (uint32_t c = 0; c < 4 && wrong.empty(); ++c) {
                        float a, b;
                        std::memcpy(&a, &got[i * 4 + c], 4);
                        std::memcpy(&b, &want[c], 4);
                        const bool same = got[i * 4 + c] == want[c] || (floats && ((a != a && b != b) || std::fabs(a - b) <= std::fabs(b) * 1.2e-7f));
                        if (!same) wrong = "format " + std::to_string(f) + (floats ? " as float" : " as int") + " element " + std::to_string(i) + " lane " +
                                           std::to_string(c) + ": " + std::to_string(got[i * 4 + c]) + ", not " + std::to_string(want[c]);
                    }
                }
            } catch (const std::exception &e) { wrong = "format " + std::to_string(f) + ": " + e.what(); }
        }
    }
    check(wrong, "all " + std::to_string(formats) + " formats as the CPU decodes them");
}

// short3, half2, uchar and bool-free narrow types: the attribute is converted and then narrowed.
void test_narrow() {
    std::string wrong;
    try {
        NmAirStageIn from{};
        from.attributes[0] = {16, 0, 4, 8, 5, 1};  // Short2
        from.attributes[1] = {29, 0, 5, 8, 5, 1};  // Float2
        Kernel k;
        k.stage_in = {{AirArgKind::VertexInput, 0, I16.of(2), "short2"}, {AirArgKind::VertexInput, 1, F16.of(2), "half2"}};
        k.stage_in_from = &from;
        set_region(k, {}, {});
        k.memory[4] = Bytes(kCount * 8);
        k.memory[5] = Bytes(kCount * 8);
        std::vector<uint32_t> want;
        for (uint32_t i = 0; i < kCount; ++i) {
            const int16_t s[2] = {static_cast<int16_t>(-3 * int(i)), static_cast<int16_t>(i)};
            const float f[2] = {1.0f, -2.0f};
            std::memcpy(&k.memory[4][i * 8], s, 4);
            std::memcpy(&k.memory[5][i * 8], f, 8);
            uint32_t w;
            std::memcpy(&w, s, 4);
            want.push_back(w);
        }
        const std::vector<Bytes> r = k.run({}, {}, {I16.of(2), F16.of(2)}, kCount, give_back(2));
        wrong = differ(from_bytes<uint32_t>(r[0]), want);
        if (wrong.empty()) wrong = differ(from_bytes<uint32_t>(r[1]), std::vector<uint32_t>(kCount, 0xc0003c00u));
    } catch (const std::exception &e) { wrong = e.what(); }
    check(wrong, "short2 and half2");
}

// Element numbers: attribute i of element e holds e, so the kernel returns what it read.
void test_steps() {
    constexpr std::array<uint32_t, 3> grid{5, 4, 3}, origin{3, 6, 9};
    constexpr uint32_t kElements = 128;
    const char *names[] = {"constant", "per vertex", "per instance", "", "", "x", "y", "x indexed", "y indexed"};
    for (uint32_t wide = 0; wide < 2; ++wide)
        for (uint32_t step : {0u, 1u, 2u, 5u, 6u, 7u, 8u})
            for (uint32_t rate : {1u, 2u, 0u}) {
                if (wide && step < 7u) continue;
                std::string wrong;
                NmAirStageIn from{};
                from.index_buffer = 9;
                from.index_type = wide;
                from.attributes[30] = {36, 4, 8, 12, step, rate};  // UInt
                Kernel k;
                k.grid = grid;
                k.grid_group = {4, 2, 2};
                k.stage_in = {{AirArgKind::VertexInput, 30, I32, "uint"}};
                k.stage_in_from = &from;
                set_region(k, origin, {7, 8, 9});
                std::vector<uint32_t> elements(kElements * 3 + 4, 0xffffffffu);
                for (uint32_t e = 0; e < kElements; ++e) elements[e * 3 + 1] = e;
                k.memory[8] = to_bytes(elements);
                const auto index = [](uint32_t i) { return 100u - 7u * i; };
                std::vector<uint16_t> narrow(16);
                std::vector<uint32_t> indices(16);
                for (uint32_t i = 0; i < 16; ++i) indices[i] = index(i), narrow[i] = static_cast<uint16_t>(index(i));
                k.memory[9] = wide ? to_bytes(indices) : to_bytes(narrow);
                std::vector<uint32_t> want;
                for (uint32_t z = 0; z < grid[2]; ++z)
                    for (uint32_t y = 0; y < grid[1]; ++y)
                        for (uint32_t x = 0; x < grid[0]; ++x) {
                            const bool vertical = step == 2 || step == 6 || step == 8;
                            const uint32_t n = rate ? (vertical ? y : x) / rate : 0;
                            want.push_back(step == 0 ? 0 : (step >= 7 ? index(n) : n) + (vertical ? origin[1] : origin[0]));
                        }
                try {
                    wrong = differ(from_bytes<uint32_t>(k.run({}, {}, {I32}, grid[0] * grid[1] * grid[2], give_back(1))[0]), want);
                    if (wrong.empty() && reads(k, NM_AIR_BIND_STAGE_IN_REGION, 31) != (step != 0)) wrong = "region binding";
                    if (wrong.empty() && reads(k, NM_AIR_BIND_BUFFER_DEVICE, 9) != (step >= 7)) wrong = "index binding";
                } catch (const std::exception &e) { wrong = e.what(); }
                check(wrong, std::string("step ") + names[step] + ", rate " + std::to_string(rate) + (step >= 7 ? wide ? ", 32-bit indices" : ", 16-bit indices" : ""));
            }
}

void test_region() {
    for (bool set : {false, true}) {
        std::string wrong;
        try {
            Kernel k;
            k.grid = {6, 2, 2};
            k.grid_group = {4, 2, 1};
            k.stage_in = {{AirArgKind::StageInGridOrigin, 0, I32.of(3), "uint3"}, {AirArgKind::StageInGridSize, 0, I16.of(2), "ushort2"}};
            if (set) set_region(k, {1, 2, 3}, {40, 50, 1});
            else set_region(k, {}, {});
            const std::vector<Bytes> r = k.run({}, {}, {I32.of(3), I16.of(2)}, 24, give_back(2));
            std::vector<uint32_t> want;
            for (uint32_t i = 0; i < 24; ++i) want.push_back(set ? 40u | 50u << 16 : 6u | 2u << 16);
            wrong = differ(from_bytes<uint32_t>(r[1]), want);
            const std::vector<uint32_t> origin = from_bytes<uint32_t>(r[0]);
            for (uint32_t i = 0; i < 24 * 3 && wrong.empty(); i += 4)
                if (set && (origin[i] != 1 || origin[i + 1] != 2 || origin[i + 2] != 3)) wrong = "origin";
        } catch (const std::exception &e) { wrong = e.what(); }
        check(wrong, set ? "grid origin and size of a region" : "without a region the size is the grid's");
    }
}

void test_shared_buffer() {
    std::string wrong;
    try {
        Bytes data(65536);
        for (uint32_t i = 0; i < kCount; ++i) data[i * 4 + 1] = 255;
        const std::vector<uint32_t> got = read_format(9, true, data, 4, 0, true);
        for (uint32_t i = 0; i < kCount * 4 && wrong.empty(); ++i)
            if (got[i] != (i % 4 == 1 ? 0x3f800000u : 0u)) wrong = "word " + std::to_string(i);
    } catch (const std::exception &e) { wrong = e.what(); }
    check(wrong, "a buffer that is a constant argument, too");
}

// A kernel that writes where its attributes came from: it must have read them before.
void test_in_place() {
    std::string wrong;
    try {
        NmAirStageIn from{};
        from.attributes[0] = {36, 0, 0, 4, 5, 1};
        Kernel k;
        k.stage_in = {{AirArgKind::VertexInput, 0, I32, "uint"}};
        k.stage_in_from = &from;
        k.builtins = {AirArgKind::ThreadPosInGrid};
        set_region(k, {}, {});
        std::vector<uint32_t> data(kCount);
        for (uint32_t i = 0; i < kCount; ++i) data[i] = 1000 + i;
        const std::vector<Bytes> r = k.run({I32}, {to_bytes(data)}, {I32}, kCount, [](Kernel &k, const Kernel::Values &v) {
            k.store(k.gep(I32, k.buffer(0), k.bin(2, I32, v[1], k.constant(I32, 4)), 1), k.constant(I32, 7), 4);
            return Kernel::Values{v[2]};
        });
        wrong = differ(from_bytes<uint32_t>(r[0]), data);
    } catch (const std::exception &e) { wrong = e.what(); }
    check(wrong, "a kernel that works in place");
}

void test_refusals() {
    NmAirStageIn none{}, wrong_type{}, patch{};
    none.attributes[1].format = 31;
    wrong_type.attributes[0] = {31, 0, 1, 16, 5, 1};
    patch.attributes[0] = {36, 0, 1, 16, 3, 1};
    struct { const char *name; const NmAirStageIn *from; NmAirStatus status; } cases[] = {
        {"no descriptor", nullptr, NM_AIR_ERR_MISSING_STAGE_IN},
        {"an attribute the descriptor does not have", &none, NM_AIR_ERR_UNSUPPORTED_OPCODE},
        {"a float format for a uint", &wrong_type, NM_AIR_ERR_UNSUPPORTED_OPCODE},
        {"the step function of a patch", &patch, NM_AIR_ERR_UNSUPPORTED_OPCODE},
    };
    for (const auto &c : cases) {
        Kernel k;
        k.stage_in = {{AirArgKind::VertexInput, 0, I32, "uint"}};
        k.stage_in_from = c.from;
        std::string wrong = "not refused";
        try { k.run({}, {}, {I32}, kCount, give_back(1)); }
        catch (const std::exception &) { wrong = k.compiled.status == c.status ? "" : k.compiled.error_detail; }
        check(wrong, std::string("refused: ") + c.name);
    }
}

} // namespace

int main() {
    test_values();
    test_formats();
    test_narrow();
    test_steps();
    test_region();
    test_shared_buffer();
    test_in_place();
    test_refusals();
    std::printf("test_air_stage_in: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}
