// SPDX-License-Identifier: BSD-2-Clause-Patent
// nm-gpubench: native Metal GPU benchmark with Obs5Bench-style scenarios.
//
// Reimplemented from a written description of the scenarios only; numbers are
// comparable between driver stacks running this binary, not with Obs5Bench.
//
// Rules this file keeps:
//   * all shaders are compiled once at startup from kShaderSource;
//   * every pipeline, depth state, texture and buffer is created in the setup
//     phase, before the first timed loop of any scenario;
//   * a timed iteration is: create command buffer, encode, commit, wait;
//   * correctness readback happens outside the timed region.
//
// Build: tools/nm-gpubench/build.sh (Foundation, Metal, IOSurface)    Usage: nm-gpubench --help

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <IOSurface/IOSurfaceRef.h>

#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "scanout_verdict.h"

namespace {

// ============================================================================
// Shaders
// ============================================================================

const char *kShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FsTri { float4 pos [[position]]; };

// Full-screen triangle (-1,-1) (3,-1) (-1,3); clipping trims it to the viewport.
vertex FsTri fs_tri_vs(uint vid [[vertex_id]]) {
    float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
    FsTri o;
    o.pos = float4(uv * 2.0 - 1.0, 0.5, 1.0);
    return o;
}

// Constant colour; used with fixed-function blending (src alpha 0.5) or opaque.
fragment float4 const_fs(constant float4 &c [[buffer(0)]]) { return c; }

// Programmable blending: per-channel affine map modulo 256 of the framebuffer
// value. Bijective and non-commutative across draws, so a skipped, repeated or
// reordered draw changes every pixel.
struct FetchParams { uint4 mul; uint4 add; };
fragment float4 fetch_affine_fs(float4 fb [[color(0)]], constant FetchParams &p [[buffer(0)]]) {
    uint4 v = uint4(rint(saturate(fb) * 255.0));
    v = (v * p.mul + p.add) & 255u;
    return float4(v) * (1.0 / 255.0);
}

// Separable box blur, one direction per pass, nearest + clamp-to-edge taps.
struct BlurParams { float2 step; float2 inv_size; int radius; float inv_count; };
fragment float4 blur_fs(FsTri in [[stage_in]], texture2d<float> src [[texture(0)]],
                        constant BlurParams &p [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    float4 acc = float4(0.0);
    for (int i = -p.radius; i <= p.radius; ++i)
        acc += src.sample(s, (in.pos.xy + p.step * float(i)) * p.inv_size);
    return acc * p.inv_count;
}

// Many overlapping triangles in one draw, flat colour per triangle,
// non-commutative programmable blend.
struct OrderV { float4 pos [[position]]; float4 color [[flat]]; };
vertex OrderV order_vs(uint vid [[vertex_id]],
                       const device float2 *pos [[buffer(0)]],
                       const device float4 *col [[buffer(1)]],
                       constant float2 &inv_half [[buffer(2)]]) {
    float2 p = pos[vid];
    OrderV o;
    o.pos = float4(p.x * inv_half.x - 1.0, 1.0 - p.y * inv_half.y, 0.5, 1.0);
    o.color = col[vid / 3];
    return o;
}
fragment float4 order_fs(OrderV in [[stage_in]], float4 fb [[color(0)]]) {
    return fb * 0.5 + in.color * 0.5;
}
)MSL";

// ============================================================================
// Small utilities
// ============================================================================

double g_tick_ms = 0;  // mach_absolute_time tick -> milliseconds

void initClock() {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    g_tick_ms = (double)tb.numer / (double)tb.denom / 1e6;
}

std::string nsstr(NSString *s) { return s ? std::string(s.UTF8String) : std::string("?"); }

[[noreturn]] void fail(const std::string &what, NSError *err = nil) {
    throw std::runtime_error(err ? what + ": " + nsstr(err.localizedDescription) : what);
}

uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

// Logical colour (r, g, b, a) as passed to shaders.
struct RGBA { float r, g, b, a; };

// A value strictly between two 8-bit codes: blends with weight 1/2 or 1/8 of
// such a value never land on a rounding tie, so the CPU reference is exact.
float mid8(int k) { return ((float)k + 0.5f) / 255.0f; }

// float -> unorm8 as the GPU does it (round to nearest; ties never occur here).
int q8(double x) {
    if (!(x > 0.0)) return 0;
    if (x >= 1.0) return 255;
    return (int)std::floor(x * 255.0 + 0.5);
}

// dst = 0.5 * dst + 0.5 * src (fixed-function SourceAlpha/OneMinusSourceAlpha
// with src.a = 0.5, or order_fs).
int blendHalf(int dst, double src) { return q8(0.5 * (dst / 255.0) + 0.5 * src); }

void clearToBytes(const RGBA &c, int out[4]) {
    out[0] = q8(c.r); out[1] = q8(c.g); out[2] = q8(c.b); out[3] = q8(c.a);
}

// Memory byte order <-> logical channel order.
void loadBGRA(const uint8_t *p, int out[4]) { out[0] = p[2]; out[1] = p[1]; out[2] = p[0]; out[3] = p[3]; }
void loadRGBA(const uint8_t *p, int out[4]) { for (int i = 0; i < 4; ++i) out[i] = p[i]; }
void storeBGRA(const int in[4], uint8_t *p) {
    p[0] = (uint8_t)in[2]; p[1] = (uint8_t)in[1]; p[2] = (uint8_t)in[0]; p[3] = (uint8_t)in[3];
}

struct FetchParams { uint32_t mul[4]; uint32_t add[4]; };

FetchParams fetchParams(uint32_t seed) {
    FetchParams p;
    for (uint32_t ch = 0; ch < 4; ++ch) {
        uint32_t h = hash32(seed * 4u + ch + 0x9e3779b9U);
        p.mul[ch] = (h & 0xfeU) | 1U;  // odd multiplier: bijective mod 256
        p.add[ch] = (h >> 8) & 0xffU;
    }
    return p;
}

int applyFetch(int v, const FetchParams &p, int ch) {
    return (int)(((uint32_t)v * p.mul[ch] + p.add[ch]) & 255U);
}

// Pixel comparison accumulator.
struct Cmp {
    long long checked = 0, wrong = 0, exactMismatch = 0;
    int maxErr = 0;
    void add(const int got[4], const int exp[4], int tol) {
        int e = 0;
        for (int i = 0; i < 4; ++i) e = std::max(e, std::abs(got[i] - exp[i]));
        ++checked;
        if (e > 0) ++exactMismatch;
        if (e > tol) ++wrong;
        maxErr = std::max(maxErr, e);
    }
};

// ============================================================================
// Minimal ordered JSON tree
// ============================================================================

struct JV {
    enum Kind { Null, Bool, Num, Int, Str, Arr, Obj };
    Kind k = Null;
    bool b = false;
    double d = 0;
    long long i = 0;
    std::string s;
    std::vector<JV> a;
    std::vector<std::pair<std::string, JV>> o;

    static JV null() { return JV(); }
    static JV boolean(bool v) { JV j; j.k = Bool; j.b = v; return j; }
    static JV num(double v) { JV j; if (std::isfinite(v)) { j.k = Num; j.d = v; } return j; }
    static JV integer(long long v) { JV j; j.k = Int; j.i = v; return j; }
    static JV str(const std::string &v) { JV j; j.k = Str; j.s = v; return j; }
    static JV array() { JV j; j.k = Arr; return j; }
    static JV object() { JV j; j.k = Obj; return j; }
    JV &set(const std::string &key, JV v) { o.emplace_back(key, std::move(v)); return *this; }
    JV &push(JV v) { a.push_back(std::move(v)); return *this; }
    bool scalar() const { return k != Arr && k != Obj; }

    static void escape(std::string &out, const std::string &str) {
        out += '"';
        for (unsigned char c : str) {
            if (c == '"' || c == '\\') { out += '\\'; out += (char)c; }
            else if (c == '\n') out += "\\n";
            else if (c < 0x20) { char buf[8]; snprintf(buf, sizeof buf, "\\u%04x", c); out += buf; }
            else out += (char)c;
        }
        out += '"';
    }

    void write(std::string &out, int ind) const {
        switch (k) {
        case Null: out += "null"; break;
        case Bool: out += b ? "true" : "false"; break;
        case Int: out += std::to_string(i); break;
        case Num: { char buf[40]; snprintf(buf, sizeof buf, "%.6g", d); out += buf; } break;
        case Str: escape(out, s); break;
        case Arr: {
            bool flat = std::all_of(a.begin(), a.end(), [](const JV &e) { return e.scalar(); });
            if (a.empty()) { out += "[]"; break; }
            if (flat) {
                out += '[';
                for (size_t n = 0; n < a.size(); ++n) { if (n) out += ", "; a[n].write(out, ind); }
                out += ']';
                break;
            }
            out += "[\n";
            for (size_t n = 0; n < a.size(); ++n) {
                out.append((size_t)ind + 2, ' ');
                a[n].write(out, ind + 2);
                out += n + 1 < a.size() ? ",\n" : "\n";
            }
            out.append((size_t)ind, ' ');
            out += ']';
        } break;
        case Obj: {
            if (o.empty()) { out += "{}"; break; }
            out += "{\n";
            for (size_t n = 0; n < o.size(); ++n) {
                out.append((size_t)ind + 2, ' ');
                escape(out, o[n].first);
                out += ": ";
                o[n].second.write(out, ind + 2);
                out += n + 1 < o.size() ? ",\n" : "\n";
            }
            out.append((size_t)ind, ' ');
            out += '}';
        } break;
        }
    }
};

// ============================================================================
// Statistics (nearest-rank percentiles on the full sample)
// ============================================================================

struct Stats {
    size_t n = 0;
    double p25 = NAN, p50 = NAN, p75 = NAN, p95 = NAN, p99 = NAN, mean = NAN, min = NAN, max = NAN;
};

Stats computeStats(std::vector<double> v) {
    Stats s;
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    s.n = v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    auto rank = [&](double p) {
        size_t r = (size_t)std::ceil(p / 100.0 * (double)v.size());
        return v[std::min(std::max<size_t>(r, 1), v.size()) - 1];
    };
    double sum = 0;
    for (double x : v) sum += x;
    s.p25 = rank(25); s.p50 = rank(50); s.p75 = rank(75); s.p95 = rank(95); s.p99 = rank(99);
    s.mean = sum / (double)v.size();
    s.min = v.front(); s.max = v.back();
    return s;
}

JV statsJson(const Stats &s) {
    if (s.n == 0) return JV::null();
    JV j = JV::object();
    j.set("n", JV::integer((long long)s.n)).set("p50", JV::num(s.p50)).set("p95", JV::num(s.p95))
     .set("p99", JV::num(s.p99)).set("mean", JV::num(s.mean)).set("min", JV::num(s.min))
     .set("max", JV::num(s.max));
    return j;
}

// ============================================================================
// Metal context and helpers
// ============================================================================

struct Config {
    int iters = 60;
    int warmup = 5;
    int mipFrames = 0;  // mipcheck: timed frames sampling the mipmapped texture (0 = correctness only)
    std::vector<std::string> only;
    std::string jsonPath;
};

struct Ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;
    id<MTLRenderPipelineState> pBlend;        // BGRA8, fixed-function 50% blend
    id<MTLRenderPipelineState> pBlendDepth;   // same + Depth32Float attachment
    id<MTLRenderPipelineState> pOpaque;       // BGRA8, no blending
    id<MTLRenderPipelineState> pFetch;        // BGRA8, [[color(0)]] affine blend
    id<MTLRenderPipelineState> pBlur;         // RGBA8, box blur
    id<MTLRenderPipelineState> pOrder;        // BGRA8, single-draw order test
    id<MTLDepthStencilState> dsLessEqual;
};

enum class BlendMode { None, HalfSrcAlpha };

id<MTLFunction> function(Ctx &c, const char *name) {
    id<MTLFunction> f = [c.lib newFunctionWithName:@(name)];
    if (!f) fail(std::string("missing shader function ") + name);
    return f;
}

id<MTLRenderPipelineState> makePipeline(Ctx &c, const char *vs, const char *fs, MTLPixelFormat color,
                                        BlendMode blend, MTLPixelFormat depth = MTLPixelFormatInvalid) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.label = @(fs);
    d.vertexFunction = function(c, vs);
    d.fragmentFunction = function(c, fs);
    d.colorAttachments[0].pixelFormat = color;
    if (blend == BlendMode::HalfSrcAlpha) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
        ca.blendingEnabled = YES;
        ca.rgbBlendOperation = MTLBlendOperationAdd;
        ca.alphaBlendOperation = MTLBlendOperationAdd;
        ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        ca.sourceAlphaBlendFactor = MTLBlendFactorZero;   // keep destination alpha
        ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
    }
    d.depthAttachmentPixelFormat = depth;
    NSError *err = nil;
    id<MTLRenderPipelineState> p = [c.dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) fail(std::string("pipeline ") + fs, err);
    return p;
}

void initContext(Ctx &c) {
    c.dev = MTLCreateSystemDefaultDevice();
    if (!c.dev) fail("MTLCreateSystemDefaultDevice returned nil");
    c.q = [c.dev newCommandQueue];
    if (!c.q) fail("newCommandQueue returned nil");
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;  // IEEE behaviour so CPU references stay exact
    NSError *err = nil;
    c.lib = [c.dev newLibraryWithSource:@(kShaderSource) options:opt error:&err];
    if (!c.lib) fail("shader compile", err);
    const MTLPixelFormat bgra = MTLPixelFormatBGRA8Unorm;
    c.pBlend = makePipeline(c, "fs_tri_vs", "const_fs", bgra, BlendMode::HalfSrcAlpha);
    c.pBlendDepth = makePipeline(c, "fs_tri_vs", "const_fs", bgra, BlendMode::HalfSrcAlpha,
                                 MTLPixelFormatDepth32Float);
    c.pOpaque = makePipeline(c, "fs_tri_vs", "const_fs", bgra, BlendMode::None);
    c.pFetch = makePipeline(c, "fs_tri_vs", "fetch_affine_fs", bgra, BlendMode::None);
    c.pBlur = makePipeline(c, "fs_tri_vs", "blur_fs", MTLPixelFormatRGBA8Unorm, BlendMode::None);
    c.pOrder = makePipeline(c, "order_vs", "order_fs", bgra, BlendMode::None);
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLessEqual;
    dd.depthWriteEnabled = YES;
    c.dsLessEqual = [c.dev newDepthStencilStateWithDescriptor:dd];
    if (!c.dsLessEqual) fail("depth stencil state");
}

id<MTLTexture> makeTexture(Ctx &c, MTLPixelFormat fmt, NSUInteger w, NSUInteger h, MTLTextureUsage usage) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = usage;
    id<MTLTexture> t = [c.dev newTextureWithDescriptor:td];
    if (!t) fail("newTextureWithDescriptor " + std::to_string(w) + "x" + std::to_string(h));
    return t;
}

id<MTLBuffer> makeBuffer(Ctx &c, size_t len) {
    id<MTLBuffer> b = [c.dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (!b) fail("newBufferWithLength " + std::to_string(len));
    return b;
}

// Linear (buffer-backed) BGRA8 texture usable as a render target.
id<MTLTexture> makeLinearTexture(id<MTLBuffer> buf, NSUInteger w, NSUInteger h, size_t offset, size_t bpr) {
    MTLTextureDescriptor *td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h
                                                       mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> t = [buf newTextureWithDescriptor:td offset:offset bytesPerRow:bpr];
    if (!t) fail("MTLBuffer newTextureWithDescriptor:offset:bytesPerRow: returned nil");
    return t;
}

size_t linearAlignment(Ctx &c) {
    return std::max<size_t>([c.dev minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatBGRA8Unorm], 16);
}

MTLRenderPassDescriptor *colorPass(id<MTLTexture> t, MTLLoadAction load, MTLStoreAction store,
                                   RGBA clear = RGBA{0, 0, 0, 1}) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = t;
    rp.colorAttachments[0].loadAction = load;
    rp.colorAttachments[0].storeAction = store;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(clear.r, clear.g, clear.b, clear.a);
    return rp;
}

void blitBufferToTexture(id<MTLCommandBuffer> cb, id<MTLBuffer> b, size_t bpr, id<MTLTexture> t, MTLOrigin o,
                         MTLSize s) {
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bpr * s.height sourceSize:s
             toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:o];
    [bl endEncoding];
}

void blitTextureToBuffer(id<MTLCommandBuffer> cb, id<MTLTexture> t, MTLOrigin o, MTLSize s, id<MTLBuffer> b,
                         size_t offset, size_t bpr) {
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:o sourceSize:s toBuffer:b
        destinationOffset:offset destinationBytesPerRow:bpr destinationBytesPerImage:bpr * s.height];
    [bl endEncoding];
}

void checkCompleted(id<MTLCommandBuffer> cb, const char *what) {
    if (cb.status != MTLCommandBufferStatusCompleted)
        fail(std::string("command buffer failed (") + what + ", status " + std::to_string((long)cb.status) + ")",
             cb.error);
}

void submitWait(id<MTLCommandBuffer> cb, const char *what) {
    [cb commit];
    [cb waitUntilCompleted];
    checkCompleted(cb, what);
}

// ============================================================================
// Timed loop
// ============================================================================

struct Sample {
    double encodeMs = 0, wallMs = 0;
    double gpuMs = NAN;  // NAN -> null (GPUStartTime or GPUEndTime was 0)
};

using EncodeFn = std::function<void(id<MTLCommandBuffer>)>;

std::vector<Sample> runTimed(Ctx &c, const Config &cfg, const EncodeFn &encode) {
    for (int i = 0; i < cfg.warmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            encode(cb);
            submitWait(cb, "warmup");
        }
    }
    std::vector<Sample> out;
    out.reserve((size_t)cfg.iters);
    for (int i = 0; i < cfg.iters; ++i) {
        @autoreleasepool {
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            encode(cb);
            uint64_t t1 = mach_absolute_time();
            [cb commit];
            [cb waitUntilCompleted];
            uint64_t t2 = mach_absolute_time();
            checkCompleted(cb, "timed iteration");
            Sample s;
            s.encodeMs = (double)(t1 - t0) * g_tick_ms;
            s.wallMs = (double)(t2 - t1) * g_tick_ms;
            CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            if (gs != 0 && ge != 0) s.gpuMs = (ge - gs) * 1000.0;
            out.push_back(s);
        }
    }
    return out;
}

// ============================================================================
// Scenario plumbing
// ============================================================================

struct Result {
    std::string name, desc;
    bool timed = false;
    std::vector<Sample> samples;
    bool ran = false, pass = false;
    std::string error;
    JV correctness = JV::object();
    std::string verdict;  // one-line human summary of the correctness check
};

struct Scenario {
    virtual ~Scenario() = default;
    virtual const char *name() const = 0;
    virtual bool onlyWhenNamed() const { return false; }   // true: runs only when --only names it
    virtual const char *desc() const = 0;
    virtual void setup(Ctx &c) = 0;  // create every GPU object used by run()
    virtual void run(Ctx &c, const Config &cfg, Result &r) = 0;
};

std::string fmtCount(long long bad, long long total) { return std::to_string(bad) + "/" + std::to_string(total); }

void drawFullScreen(id<MTLRenderCommandEncoder> e) {
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

// ----------------------------------------------------------------------------
// A. pass_fusion_plain_1k
// ----------------------------------------------------------------------------

struct PassFusionPlain1k : Scenario {
    static constexpr int W = 1024, H = 1024;
    id<MTLTexture> target;
    id<MTLBuffer> readback;
    MTLRenderPassDescriptor *rp[4];
    RGBA clear = {51 / 255.f, 102 / 255.f, 153 / 255.f, 1.f};
    RGBA col[4] = {{mid8(200), mid8(30), mid8(90), 0.5f},
                   {mid8(10), mid8(220), mid8(140), 0.5f},
                   {mid8(128), mid8(64), mid8(250), 0.5f},
                   {mid8(77), mid8(180), mid8(5), 0.5f}};

    const char *name() const override { return "pass_fusion_plain_1k"; }
    const char *desc() const override {
        return "1024x1024 BGRA8 private target, 4 render passes (Clear+Store, then Load+Store x3) in one "
               "command buffer, one full-screen fixed-function 50% blend draw per pass";
    }
    void setup(Ctx &c) override {
        target = makeTexture(c, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageRenderTarget);
        readback = makeBuffer(c, (size_t)W * H * 4);
        for (int k = 0; k < 4; ++k)
            rp[k] = colorPass(target, k == 0 ? MTLLoadActionClear : MTLLoadActionLoad, MTLStoreActionStore, clear);
    }
    void encode(Ctx &c, id<MTLCommandBuffer> cb) {
        for (int k = 0; k < 4; ++k) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp[k]];
            [e setRenderPipelineState:c.pBlend];
            [e setFragmentBytes:&col[k] length:sizeof(RGBA) atIndex:0];
            drawFullScreen(e);
            [e endEncoding];
        }
    }
    void run(Ctx &c, const Config &cfg, Result &r) override {
        r.timed = true;
        r.samples = runTimed(c, cfg, [&](id<MTLCommandBuffer> cb) { encode(c, cb); });
        // The target still holds the last timed iteration's result.
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        blitTextureToBuffer(cb, target, MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1), readback, 0, W * 4);
        submitWait(cb, "readback");
        int exp[4];
        clearToBytes(clear, exp);
        for (const RGBA &k : col) {
            exp[0] = blendHalf(exp[0], k.r); exp[1] = blendHalf(exp[1], k.g); exp[2] = blendHalf(exp[2], k.b);
        }
        Cmp cmp;
        const uint8_t *px = (const uint8_t *)readback.contents;
        for (int i = 0; i < W * H; ++i) { int got[4]; loadBGRA(px + i * 4, got); cmp.add(got, exp, 2); }
        r.pass = cmp.wrong == 0;
        r.correctness.set("checked_pixels", JV::integer(cmp.checked)).set("wrong_pixels", JV::integer(cmp.wrong))
            .set("max_abs_err", JV::integer(cmp.maxErr)).set("tolerance", JV::integer(2))
            .set("expected_rgba", JV::array().push(JV::integer(exp[0])).push(JV::integer(exp[1]))
                                      .push(JV::integer(exp[2])).push(JV::integer(exp[3])));
        r.verdict = "wrong " + fmtCount(cmp.wrong, cmp.checked) + " px, max_err " + std::to_string(cmp.maxErr);
    }
};

// ----------------------------------------------------------------------------
// B. fetch_blend_heavy
// ----------------------------------------------------------------------------

struct FetchBlendHeavy : Scenario {
    static constexpr int W = 1280, H = 720, DRAWS = 64;
    id<MTLTexture> target;
    id<MTLBuffer> seed, readback;
    MTLRenderPassDescriptor *rp;
    FetchParams params[DRAWS];

    const char *name() const override { return "fetch_blend_heavy"; }
    const char *desc() const override {
        return "1280x720 BGRA8 private target, one Load+Store pass with 64 full-screen draws whose fragment "
               "shader reads [[color(0)]] and writes a per-draw affine map (mod 256) of it";
    }
    static void seedPixel(int x, int y, int out[4]) {
        out[0] = (x * 5 + y * 3) & 255;
        out[1] = (((x >> 4) + (y >> 4)) & 1) ? 220 : 35;
        out[2] = (x ^ (y * 7)) & 255;
        out[3] = 128 + ((x + y) & 127);
    }
    void setup(Ctx &c) override {
        target = makeTexture(c, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageRenderTarget);
        seed = makeBuffer(c, (size_t)W * H * 4);
        readback = makeBuffer(c, (size_t)W * H * 4);
        uint8_t *p = (uint8_t *)seed.contents;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) { int v[4]; seedPixel(x, y, v); storeBGRA(v, p + ((size_t)y * W + x) * 4); }
        rp = colorPass(target, MTLLoadActionLoad, MTLStoreActionStore);
        for (int i = 0; i < DRAWS; ++i) params[i] = fetchParams((uint32_t)i + 1000);
    }
    void encodeSeed(id<MTLCommandBuffer> cb) {
        blitBufferToTexture(cb, seed, W * 4, target, MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1));
    }
    void encode(Ctx &c, id<MTLCommandBuffer> cb) {
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:c.pFetch];
        for (int i = 0; i < DRAWS; ++i) {
            [e setFragmentBytes:&params[i] length:sizeof(FetchParams) atIndex:0];
            drawFullScreen(e);
        }
        [e endEncoding];
    }
    void run(Ctx &c, const Config &cfg, Result &r) override {
        id<MTLCommandBuffer> cb0 = [c.q commandBuffer];
        encodeSeed(cb0);
        submitWait(cb0, "seed");
        r.timed = true;
        r.samples = runTimed(c, cfg, [&](id<MTLCommandBuffer> cb) { encode(c, cb); });
        // Verification: fresh seed, one iteration, readback (one untimed command buffer).
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        encodeSeed(cb);
        encode(c, cb);
        blitTextureToBuffer(cb, target, MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1), readback, 0, W * 4);
        submitWait(cb, "verification");
        // Each channel's result depends only on its seed value: precompute a LUT.
        int lut[4][256];
        for (int ch = 0; ch < 4; ++ch)
            for (int v = 0; v < 256; ++v) {
                int x = v;
                for (int i = 0; i < DRAWS; ++i) x = applyFetch(x, params[i], ch);
                lut[ch][v] = x;
            }
        Cmp cmp;
        const uint8_t *px = (const uint8_t *)readback.contents;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int s[4], exp[4], got[4];
                seedPixel(x, y, s);
                for (int ch = 0; ch < 4; ++ch) exp[ch] = lut[ch][s[ch]];
                loadBGRA(px + ((size_t)y * W + x) * 4, got);
                cmp.add(got, exp, 3);
            }
        r.pass = cmp.wrong == 0;
        r.correctness.set("checked_pixels", JV::integer(cmp.checked)).set("wrong_pixels", JV::integer(cmp.wrong))
            .set("exact_mismatch_pixels", JV::integer(cmp.exactMismatch))
            .set("max_abs_err", JV::integer(cmp.maxErr)).set("tolerance", JV::integer(3));
        r.verdict = "wrong " + fmtCount(cmp.wrong, cmp.checked) + " px (exact mismatch " +
                    std::to_string(cmp.exactMismatch) + "), max_err " + std::to_string(cmp.maxErr);
    }
};

// ----------------------------------------------------------------------------
// C. blur_chain_offscreen
// ----------------------------------------------------------------------------

struct BlurChainOffscreen : Scenario {
    static constexpr int W = 3048, H = 2032, PASSES = 7, CROP = 64;
    struct BlurParams { float step[2]; float invSize[2]; int32_t radius; float invCount; };
    id<MTLTexture> tex[2];
    id<MTLBuffer> seed, readback;
    MTLRenderPassDescriptor *rpTo[2];
    BlurParams params[PASSES];
    static int radius(int p) { return 1 + p / 2; }  // 1,1,2,2,3,3,4
    static int margin() {
        int m = 0;
        for (int p = 0; p < PASSES; ++p) m += radius(p);
        return m + 2;  // 18
    }
    // Crops checked: one in the interior (as described) and one in the
    // bottom-right corner (exercises clamp-to-edge).
    const int crops[2][2] = {{1500, 1000}, {W - CROP, H - CROP}};

    const char *name() const override { return "blur_chain_offscreen"; }
    const char *desc() const override {
        return "two 3048x2032 RGBA8 private textures ping-pong, 7 render passes per command buffer, separable "
               "box blur alternating H/V with radius 1,1,2,2,3,3,4 (nearest, clamp-to-edge)";
    }
    static void seedPixel(int x, int y, int out[4]) {
        uint32_t h = hash32((uint32_t)y * 4096u + (uint32_t)x);
        out[0] = (int)(h & 255);
        out[1] = (int)((h >> 8) & 255);
        out[2] = (x * 255) / (W - 1);
        out[3] = (((x >> 3) + (y >> 3)) & 1) ? 255 : 64;
    }
    void setup(Ctx &c) override {
        for (auto &t : tex)
            t = makeTexture(c, MTLPixelFormatRGBA8Unorm, W, H, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        seed = makeBuffer(c, (size_t)W * H * 4);
        readback = makeBuffer(c, (size_t)CROP * CROP * 4 * 2);
        uint8_t *p = (uint8_t *)seed.contents;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int v[4];
                seedPixel(x, y, v);
                for (int ch = 0; ch < 4; ++ch) p[((size_t)y * W + x) * 4 + ch] = (uint8_t)v[ch];
            }
        for (int i = 0; i < 2; ++i) rpTo[i] = colorPass(tex[i], MTLLoadActionDontCare, MTLStoreActionStore);
        for (int p = 0; p < PASSES; ++p) {
            int r = radius(p);
            params[p] = BlurParams{{p % 2 == 0 ? 1.f : 0.f, p % 2 == 0 ? 0.f : 1.f},
                                   {1.f / W, 1.f / H}, r, 1.f / (float)(2 * r + 1)};
        }
    }
    void encode(Ctx &c, id<MTLCommandBuffer> cb) {
        for (int p = 0; p < PASSES; ++p) {
            int src = p % 2, dst = 1 - src;  // pass 0 reads tex[0], the last pass writes tex[1]
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rpTo[dst]];
            [e setRenderPipelineState:c.pBlur];
            [e setFragmentTexture:tex[src] atIndex:0];
            [e setFragmentBytes:&params[p] length:sizeof(BlurParams) atIndex:0];
            drawFullScreen(e);
            [e endEncoding];
        }
    }
    void encodeSeed(id<MTLCommandBuffer> cb) {
        blitBufferToTexture(cb, seed, W * 4, tex[0], MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1));
    }
    // CPU reference for one crop: run the 7 passes over the crop plus margin.
    // Indices clamp to the region; where the region meets the image edge this
    // is exactly clamp-to-edge, elsewhere the margin absorbs the error.
    std::vector<int> reference(int cx, int cy) const {
        const int m = margin();
        const int rx0 = std::max(0, cx - m), rx1 = std::min(W, cx + CROP + m);
        const int ry0 = std::max(0, cy - m), ry1 = std::min(H, cy + CROP + m);
        const int rw = rx1 - rx0, rh = ry1 - ry0;
        std::vector<int> cur((size_t)rw * rh * 4), nxt(cur.size());
        for (int y = 0; y < rh; ++y)
            for (int x = 0; x < rw; ++x) seedPixel(rx0 + x, ry0 + y, &cur[((size_t)y * rw + x) * 4]);
        for (int p = 0; p < PASSES; ++p) {
            const int r = radius(p), n = 2 * r + 1;
            const bool horiz = p % 2 == 0;
            for (int y = 0; y < rh; ++y)
                for (int x = 0; x < rw; ++x)
                    for (int ch = 0; ch < 4; ++ch) {
                        int sum = 0;
                        for (int i = -r; i <= r; ++i) {
                            int sx = horiz ? std::clamp(x + i, 0, rw - 1) : x;
                            int sy = horiz ? y : std::clamp(y + i, 0, rh - 1);
                            sum += cur[((size_t)sy * rw + sx) * 4 + ch];
                        }
                        nxt[((size_t)y * rw + x) * 4 + ch] = (2 * sum + n) / (2 * n);  // round(sum / n), no ties (n odd)
                    }
            std::swap(cur, nxt);
        }
        std::vector<int> out((size_t)CROP * CROP * 4);
        for (int y = 0; y < CROP; ++y)
            for (int x = 0; x < CROP; ++x)
                for (int ch = 0; ch < 4; ++ch)
                    out[((size_t)y * CROP + x) * 4 + ch] =
                        cur[((size_t)(cy - ry0 + y) * rw + (cx - rx0 + x)) * 4 + ch];
        return out;
    }
    void run(Ctx &c, const Config &cfg, Result &r) override {
        id<MTLCommandBuffer> cb0 = [c.q commandBuffer];
        encodeSeed(cb0);
        submitWait(cb0, "seed");
        r.timed = true;
        r.samples = runTimed(c, cfg, [&](id<MTLCommandBuffer> cb) { encode(c, cb); });
        // Verification chain from a fresh seed.
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        encodeSeed(cb);
        encode(c, cb);
        for (int i = 0; i < 2; ++i)
            blitTextureToBuffer(cb, tex[1], MTLOriginMake((NSUInteger)crops[i][0], (NSUInteger)crops[i][1], 0),
                                MTLSizeMake(CROP, CROP, 1), readback, (size_t)i * CROP * CROP * 4, CROP * 4);
        submitWait(cb, "verification");
        const uint8_t *px = (const uint8_t *)readback.contents;
        JV list = JV::array();
        long long wrong = 0, checked = 0;
        int maxErr = 0;
        for (int i = 0; i < 2; ++i) {
            std::vector<int> ref = reference(crops[i][0], crops[i][1]);
            Cmp cmp;
            for (int p = 0; p < CROP * CROP; ++p) {
                int got[4];
                loadRGBA(px + ((size_t)i * CROP * CROP + p) * 4, got);
                cmp.add(got, &ref[(size_t)p * 4], 3);
            }
            wrong += cmp.wrong; checked += cmp.checked; maxErr = std::max(maxErr, cmp.maxErr);
            list.push(JV::object().set("x", JV::integer(crops[i][0])).set("y", JV::integer(crops[i][1]))
                          .set("w", JV::integer(CROP)).set("h", JV::integer(CROP))
                          .set("kind", JV::str(i == 0 ? "interior" : "bottom_right_corner"))
                          .set("wrong_pixels", JV::integer(cmp.wrong))
                          .set("exact_mismatch_pixels", JV::integer(cmp.exactMismatch))
                          .set("max_abs_err", JV::integer(cmp.maxErr)));
        }
        r.pass = wrong == 0;
        r.correctness.set("checked_pixels", JV::integer(checked)).set("wrong_pixels", JV::integer(wrong))
            .set("max_abs_err", JV::integer(maxErr)).set("tolerance", JV::integer(3))
            .set("reference_margin", JV::integer(margin())).set("crops", list);
        r.verdict = "wrong " + fmtCount(wrong, checked) + " px in 2 crops, max_err " + std::to_string(maxErr);
    }
};

// ----------------------------------------------------------------------------
// D. pass_fusion_matrix
// ----------------------------------------------------------------------------

struct PassFusionMatrix : Scenario {
    static constexpr int S = 64, RW = 31, RH = 29;
    // Apple GPUs apply the Clear load action and the store to every whole
    // 32x32 tile the render area touches, so the 125 pixels between 31x29 and
    // 32x32 ("halo") legitimately end up with the clear colour. Halo pixels may
    // hold the sentinel or the clear colour exactly; pixels beyond the halo
    // must keep the sentinel exactly.
    static constexpr int HALO = 32;
    id<MTLTexture> privTarget, linTarget, depth;
    id<MTLBuffer> linBuf, sentinelBuf, readback;
    size_t linBpr = 0;
    const uint8_t sentinel[4] = {0x5A, 0xA5, 0x3C, 0xC3};  // memory bytes B,G,R,A
    RGBA clear = {20 / 255.f, 200 / 255.f, 120 / 255.f, 1.f};
    RGBA col[2] = {{mid8(240), mid8(16), mid8(99), 0.5f}, {mid8(33), mid8(170), mid8(201), 0.5f}};

    const char *name() const override { return "pass_fusion_matrix"; }
    const char *desc() const override {
        return "64x64 BGRA8, 8 combos of depth x separate command buffers x linear (buffer-backed) target; "
               "pass 1 Clear+Store, pass 2 Load+Store, render area 31x29 via renderTargetWidth/Height; pixels "
               "beyond the 32x32 tile halo must keep the sentinel exactly, halo pixels sentinel or clear colour";
    }
    void setup(Ctx &c) override {
        privTarget = makeTexture(c, MTLPixelFormatBGRA8Unorm, S, S, MTLTextureUsageRenderTarget);
        linBpr = alignUp(S * 4, linearAlignment(c));
        linBuf = makeBuffer(c, linBpr * S);
        linTarget = makeLinearTexture(linBuf, S, S, 0, linBpr);
        depth = makeTexture(c, MTLPixelFormatDepth32Float, S, S, MTLTextureUsageRenderTarget);
        sentinelBuf = makeBuffer(c, (size_t)S * S * 4);
        readback = makeBuffer(c, (size_t)S * S * 4);
        uint8_t *p = (uint8_t *)sentinelBuf.contents;
        for (int i = 0; i < S * S; ++i) memcpy(p + i * 4, sentinel, 4);
    }
    void encodePass(Ctx &c, id<MTLCommandBuffer> cb, id<MTLTexture> target, bool withDepth, int pass) {
        MTLRenderPassDescriptor *rp = colorPass(target, pass == 0 ? MTLLoadActionClear : MTLLoadActionLoad,
                                                MTLStoreActionStore, clear);
        rp.renderTargetWidth = RW;
        rp.renderTargetHeight = RH;
        if (withDepth) {
            rp.depthAttachment.texture = depth;
            rp.depthAttachment.loadAction = pass == 0 ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.depthAttachment.storeAction = pass == 0 ? MTLStoreActionStore : MTLStoreActionDontCare;
            rp.depthAttachment.clearDepth = 1.0;
        }
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        const MTLViewport vp = {0, 0, RW, RH, 0, 1};
        const MTLScissorRect sc = {0, 0, RW, RH};
        [e setViewport:vp];
        [e setScissorRect:sc];
        [e setRenderPipelineState:withDepth ? c.pBlendDepth : c.pBlend];
        if (withDepth) [e setDepthStencilState:c.dsLessEqual];
        [e setFragmentBytes:&col[pass] length:sizeof(RGBA) atIndex:0];
        drawFullScreen(e);
        [e endEncoding];
    }
    void run(Ctx &c, const Config &, Result &r) override {
        int inside[4];
        clearToBytes(clear, inside);
        for (const RGBA &k : col) {
            inside[0] = blendHalf(inside[0], k.r); inside[1] = blendHalf(inside[1], k.g);
            inside[2] = blendHalf(inside[2], k.b);
        }
        int outside[4], clearPx[4];
        loadBGRA(sentinel, outside);
        clearToBytes(clear, clearPx);
        const int hx = (int)alignUp(RW, HALO), hy = (int)alignUp(RH, HALO);
        JV combos = JV::array();
        long long wrongTotal = 0, haloClearTotal = 0;
        int maxErrTotal = 0;
        for (int m = 0; m < 8; ++m) {
            const bool withDepth = m & 4, separate = m & 2, linear = m & 1;
            id<MTLTexture> target = linear ? linTarget : privTarget;
            // Sentinel fill (untimed).
            if (linear) {
                uint8_t *p = (uint8_t *)linBuf.contents;
                for (int y = 0; y < S; ++y)
                    for (int x = 0; x < S; ++x) memcpy(p + y * linBpr + x * 4, sentinel, 4);
            } else {
                id<MTLCommandBuffer> cb = [c.q commandBuffer];
                blitBufferToTexture(cb, sentinelBuf, S * 4, privTarget, MTLOriginMake(0, 0, 0), MTLSizeMake(S, S, 1));
                submitWait(cb, "sentinel fill");
            }
            if (!separate) {
                id<MTLCommandBuffer> cb = [c.q commandBuffer];
                encodePass(c, cb, target, withDepth, 0);
                encodePass(c, cb, target, withDepth, 1);
                submitWait(cb, "matrix");
            } else {
                id<MTLCommandBuffer> cb1 = [c.q commandBuffer];
                encodePass(c, cb1, target, withDepth, 0);
                [cb1 commit];
                id<MTLCommandBuffer> cb2 = [c.q commandBuffer];
                encodePass(c, cb2, target, withDepth, 1);
                [cb2 commit];
                [cb2 waitUntilCompleted];
                [cb1 waitUntilCompleted];
                checkCompleted(cb1, "matrix pass 1");
                checkCompleted(cb2, "matrix pass 2");
            }
            const uint8_t *base;
            size_t bpr;
            if (linear) {
                base = (const uint8_t *)linBuf.contents;  // the backing memory itself
                bpr = linBpr;
            } else {
                id<MTLCommandBuffer> cb = [c.q commandBuffer];
                blitTextureToBuffer(cb, privTarget, MTLOriginMake(0, 0, 0), MTLSizeMake(S, S, 1), readback, 0, S * 4);
                submitWait(cb, "readback");
                base = (const uint8_t *)readback.contents;
                bpr = S * 4;
            }
            Cmp in, far;
            long long haloSentinel = 0, haloClear = 0, haloOther = 0;
            for (int y = 0; y < S; ++y)
                for (int x = 0; x < S; ++x) {
                    int got[4];
                    loadBGRA(base + y * bpr + x * 4, got);
                    if (x < RW && y < RH) {
                        in.add(got, inside, 2);
                    } else if (x < hx && y < hy) {
                        if (std::equal(got, got + 4, outside)) ++haloSentinel;
                        else if (std::equal(got, got + 4, clearPx)) ++haloClear;
                        else ++haloOther;
                    } else {
                        far.add(got, outside, 0);
                    }
                }
            char nm[64];
            snprintf(nm, sizeof nm, "depth%d_sepcb%d_linear%d", (int)withDepth, (int)separate, (int)linear);
            combos.push(JV::object().set("name", JV::str(nm)).set("depth", JV::boolean(withDepth))
                            .set("separate_command_buffers", JV::boolean(separate)).set("linear", JV::boolean(linear))
                            .set("wrong_inside", JV::integer(in.wrong)).set("max_abs_err_inside", JV::integer(in.maxErr))
                            .set("wrong_outside_far", JV::integer(far.wrong))
                            .set("halo_sentinel", JV::integer(haloSentinel)).set("halo_clear", JV::integer(haloClear))
                            .set("halo_other", JV::integer(haloOther)));
            wrongTotal += in.wrong + far.wrong + haloOther;
            haloClearTotal += haloClear;
            maxErrTotal = std::max({maxErrTotal, in.maxErr, far.maxErr});
        }
        r.pass = wrongTotal == 0;
        r.correctness.set("render_area", JV::str("renderTargetWidth/Height 31x29 + viewport/scissor 31x29"))
            .set("halo_granularity", JV::integer(HALO))
            .set("linear_bytes_per_row", JV::integer((long long)linBpr))
            .set("wrong_pixels", JV::integer(wrongTotal)).set("max_abs_err", JV::integer(maxErrTotal))
            .set("halo_clear_pixels", JV::integer(haloClearTotal))
            .set("tolerance_inside", JV::integer(2)).set("tolerance_outside", JV::integer(0))
            .set("combos", combos);
        r.verdict = "wrong " + std::to_string(wrongTotal) + " px over 8 combos (halo clear-colour px " +
                    std::to_string(haloClearTotal) + "), max_err " + std::to_string(maxErrTotal);
    }
};

// ----------------------------------------------------------------------------
// E. optc_boundary_sentinel / optc_rt_sentinel
// ----------------------------------------------------------------------------

struct OptcSentinel : Scenario {
    static constexpr int W = 61, H = 57;
    enum class Op { None, Blend, Fetch, Opaque };
    struct Rect { int x, y, w, h; };
    struct Step {
        MTLLoadAction load;
        Rect scissor;   // w == 0: full target
        Rect viewport;  // w == 0: full target
        Op op;
        RGBA color;
        uint32_t fetchSeed;
    };
    const bool rtMode;
    id<MTLBuffer> buf, copySrcSeed;
    id<MTLTexture> target, copySrc;
    size_t align = 0, bpr = 0, offset = 0, tail = 256, total = 0;
    RGBA clear;
    std::vector<Step> steps;
    std::vector<MTLRenderPassDescriptor *> rps;
    const Rect copyRect = {50, 46, 11, 11};  // boundary mode: blit into the bottom-right corner

    explicit OptcSentinel(bool rt) : rtMode(rt) {}
    const char *name() const override { return rtMode ? "optc_rt_sentinel" : "optc_boundary_sentinel"; }
    const char *desc() const override {
        return rtMode ? "61x57 buffer-backed BGRA8 render target with padded rows and canaries: clear-only pass, "
                        "full blend, framebuffer-fetch draws and opaque edge row/column writes; checks image and "
                        "that nothing lands outside width*4 of each row"
                      : "61x57 buffer-backed BGRA8 target with padded rows and canaries: full pass then scissored "
                        "odd-size strips and a viewport touching the right/bottom edges, plus an 11x11 blit into "
                        "the bottom-right corner; checks image and canary bytes";
    }
    static uint8_t canary(size_t i) { return (uint8_t)((hash32((uint32_t)i) >> 24) ^ 0x5A); }
    bool isCanary(size_t i) const {
        if (i < offset || i >= offset + bpr * H) return true;
        return (i - offset) % bpr >= (size_t)W * 4;
    }
    static Rect full() { return Rect{0, 0, 0, 0}; }
    static void copyPixel(int x, int y, int out[4]) {
        out[0] = (x * 13 + y * 7) & 255; out[1] = (x * y) & 255; out[2] = 255 - x; out[3] = 100 + y;
    }

    void setup(Ctx &c) override {
        align = linearAlignment(c);
        bpr = alignUp((size_t)W * 4 + 40, align);  // >= 40 padding bytes per row
        offset = alignUp(256, align);
        total = offset + bpr * H + tail;
        buf = makeBuffer(c, total);
        target = makeLinearTexture(buf, W, H, offset, bpr);
        if (!rtMode) {
            clear = {20 / 255.f, 40 / 255.f, 60 / 255.f, 1.f};
            steps = {
                {MTLLoadActionClear, full(), full(), Op::Blend, {mid8(200), mid8(100), mid8(30), 0.5f}, 0},
                {MTLLoadActionLoad, {48, 0, 13, H}, full(), Op::Blend, {mid8(10), mid8(250), mid8(70), 0.5f}, 0},
                {MTLLoadActionLoad, {0, 50, W, 7}, full(), Op::Blend, {mid8(130), mid8(5), mid8(220), 0.5f}, 0},
                {MTLLoadActionLoad, {59, 55, 2, 2}, full(), Op::Blend, {mid8(255), mid8(255), mid8(0), 0.5f}, 0},
                {MTLLoadActionLoad, full(), {30, 28, W - 30, H - 28}, Op::Blend, {mid8(0), mid8(90), mid8(180), 0.5f}, 0},
            };
            copySrc = makeTexture(c, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageShaderRead);
            copySrcSeed = makeBuffer(c, 256 * H);
            uint8_t *p = (uint8_t *)copySrcSeed.contents;
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) { int v[4]; copyPixel(x, y, v); storeBGRA(v, p + y * 256 + x * 4); }
        } else {
            clear = {200 / 255.f, 100 / 255.f, 50 / 255.f, 1.f};
            steps = {
                {MTLLoadActionClear, full(), full(), Op::None, {0, 0, 0, 0}, 0},
                {MTLLoadActionLoad, full(), full(), Op::Blend, {mid8(17), mid8(201), mid8(99), 0.5f}, 0},
                {MTLLoadActionLoad, full(), full(), Op::Fetch, {0, 0, 0, 0}, 7},
                {MTLLoadActionLoad, {0, 0, W, 1}, full(), Op::Opaque, {12 / 255.f, 34 / 255.f, 56 / 255.f, 78 / 255.f}, 0},
                {MTLLoadActionLoad, {W - 1, 0, 1, H}, full(), Op::Opaque, {250 / 255.f, 1 / 255.f, 128 / 255.f, 1.f}, 0},
                {MTLLoadActionLoad, full(), full(), Op::Fetch, {0, 0, 0, 0}, 8},
            };
        }
        for (const Step &s : steps) rps.push_back(colorPass(target, s.load, MTLStoreActionStore, clear));
    }

    void encode(Ctx &c, id<MTLCommandBuffer> cb) {
        for (size_t n = 0; n < steps.size(); ++n) {
            const Step &s = steps[n];
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rps[n]];
            if (s.op != Op::None) {
                Rect vp = s.viewport.w ? s.viewport : Rect{0, 0, W, H};
                Rect sc = s.scissor.w ? s.scissor : Rect{0, 0, W, H};
                const MTLViewport mv = {(double)vp.x, (double)vp.y, (double)vp.w, (double)vp.h, 0, 1};
                const MTLScissorRect ms = {(NSUInteger)sc.x, (NSUInteger)sc.y, (NSUInteger)sc.w, (NSUInteger)sc.h};
                [e setViewport:mv];
                [e setScissorRect:ms];
                if (s.op == Op::Fetch) {
                    FetchParams fp = fetchParams(s.fetchSeed);
                    [e setRenderPipelineState:c.pFetch];
                    [e setFragmentBytes:&fp length:sizeof fp atIndex:0];
                } else {
                    [e setRenderPipelineState:s.op == Op::Blend ? c.pBlend : c.pOpaque];
                    [e setFragmentBytes:&s.color length:sizeof(RGBA) atIndex:0];
                }
                drawFullScreen(e);
            }
            [e endEncoding];
        }
        if (!rtMode) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            MTLOrigin o = MTLOriginMake((NSUInteger)copyRect.x, (NSUInteger)copyRect.y, 0);
            [bl copyFromTexture:copySrc sourceSlice:0 sourceLevel:0 sourceOrigin:o
                     sourceSize:MTLSizeMake((NSUInteger)copyRect.w, (NSUInteger)copyRect.h, 1)
                      toTexture:target destinationSlice:0 destinationLevel:0 destinationOrigin:o];
            [bl endEncoding];
        }
    }

    // CPU model of the same steps, logical RGBA per pixel.
    std::vector<int> reference() const {
        std::vector<int> img((size_t)W * H * 4, 0);
        for (const Step &s : steps) {
            if (s.load == MTLLoadActionClear) {
                int v[4];
                clearToBytes(clear, v);
                for (int i = 0; i < W * H; ++i) memcpy(&img[(size_t)i * 4], v, sizeof v);
            }
            if (s.op == Op::None) continue;
            Rect vp = s.viewport.w ? s.viewport : Rect{0, 0, W, H};
            Rect sc = s.scissor.w ? s.scissor : Rect{0, 0, W, H};
            int x0 = std::max(vp.x, sc.x), x1 = std::min(vp.x + vp.w, sc.x + sc.w);
            int y0 = std::max(vp.y, sc.y), y1 = std::min(vp.y + vp.h, sc.y + sc.h);
            FetchParams fp = fetchParams(s.fetchSeed);
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    int *p = &img[((size_t)y * W + x) * 4];
                    if (s.op == Op::Blend) {
                        p[0] = blendHalf(p[0], s.color.r); p[1] = blendHalf(p[1], s.color.g);
                        p[2] = blendHalf(p[2], s.color.b);
                    } else if (s.op == Op::Opaque) {
                        clearToBytes(s.color, p);
                    } else {
                        for (int ch = 0; ch < 4; ++ch) p[ch] = applyFetch(p[ch], fp, ch);
                    }
                }
        }
        if (!rtMode)
            for (int y = copyRect.y; y < copyRect.y + copyRect.h; ++y)
                for (int x = copyRect.x; x < copyRect.x + copyRect.w; ++x) copyPixel(x, y, &img[((size_t)y * W + x) * 4]);
        return img;
    }

    void run(Ctx &c, const Config &, Result &r) override {
        if (!rtMode) {
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            blitBufferToTexture(cb, copySrcSeed, 256, copySrc, MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1));
            submitWait(cb, "copy source seed");
        }
        // Canary + image fill (untimed; image bytes get a value no step produces by accident).
        uint8_t *p = (uint8_t *)buf.contents;
        for (size_t i = 0; i < total; ++i) p[i] = isCanary(i) ? canary(i) : 0xEE;
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        encode(c, cb);
        submitWait(cb, name());
        long long canaryTotal = 0, canaryBad = 0, firstBad = -1;
        for (size_t i = 0; i < total; ++i) {
            if (!isCanary(i)) continue;
            ++canaryTotal;
            if (p[i] != canary(i)) { ++canaryBad; if (firstBad < 0) firstBad = (long long)i; }
        }
        std::vector<int> ref = reference();
        Cmp cmp;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int got[4];
                loadBGRA(p + offset + y * bpr + x * 4, got);
                cmp.add(got, &ref[((size_t)y * W + x) * 4], 2);
            }
        r.pass = canaryBad == 0 && cmp.wrong == 0;
        r.correctness.set("width", JV::integer(W)).set("height", JV::integer(H))
            .set("bytes_per_row", JV::integer((long long)bpr)).set("texture_offset", JV::integer((long long)offset))
            .set("tail_bytes", JV::integer((long long)tail)).set("linear_alignment", JV::integer((long long)align))
            .set("canary", JV::str(fmtCount(canaryBad, canaryTotal)))
            .set("canary_corrupted", JV::integer(canaryBad)).set("canary_total", JV::integer(canaryTotal))
            .set("first_corrupted_offset", firstBad < 0 ? JV::null() : JV::integer(firstBad))
            .set("checked_pixels", JV::integer(cmp.checked)).set("wrong_pixels", JV::integer(cmp.wrong))
            .set("max_abs_err", JV::integer(cmp.maxErr)).set("tolerance", JV::integer(2))
            .set("render_passes", JV::integer((long long)steps.size()));
        r.verdict = "canary " + fmtCount(canaryBad, canaryTotal) + " corrupted, wrong " +
                    fmtCount(cmp.wrong, cmp.checked) + " px, max_err " + std::to_string(cmp.maxErr);
    }
};

// ----------------------------------------------------------------------------
// F. fetch_blend_order
// ----------------------------------------------------------------------------

struct FetchBlendOrder : Scenario {
    static constexpr int S = 512, TRIS = 256, REPS = 5;
    struct Tri { int x[3], y[3]; };
    std::vector<Tri> tris;
    id<MTLTexture> target;
    id<MTLBuffer> posBuf, colBuf, readback;
    MTLRenderPassDescriptor *rp;
    RGBA clear = {40 / 255.f, 80 / 255.f, 120 / 255.f, 1.f};
    std::vector<RGBA> cols;

    const char *name() const override { return "fetch_blend_order"; }
    const char *desc() const override {
        return "512x512 BGRA8, one pass, ONE draw of 256 large overlapping right triangles, programmable blend "
               "out = fb*0.5 + c_tri*0.5; must equal applying the triangles in submission order";
    }
    void setup(Ctx &c) override {
        // Right triangles with axis-aligned legs from a corner region; vertices on
        // integer (pixel-corner) coordinates, exactly one leg length odd. Then no
        // edge passes through a pixel centre, so coverage needs no tie rule.
        uint32_t rng = 0x1234567u;
        auto rnd = [&](int lo, int hi) {
            rng = rng * 1664525u + 1013904223u;
            return lo + (int)((rng >> 8) % (uint32_t)(hi - lo + 1));
        };
        for (int t = 0; t < TRIS; ++t) {
            int corner = t & 3;
            int ox = rnd(0, 24), oy = rnd(0, 24);
            int lx = rnd(300, S - ox), ly = rnd(300, S - oy);
            bool xOdd = ((t >> 2) & 1) != 0;
            if (((lx & 1) != 0) != xOdd) lx -= 1;
            if (((ly & 1) != 0) == xOdd) ly -= 1;
            int sx = (corner & 1) ? -1 : 1, sy = (corner & 2) ? -1 : 1;
            int cx = (corner & 1) ? S - ox : ox, cy = (corner & 2) ? S - oy : oy;
            tris.push_back(Tri{{cx, cx + sx * lx, cx}, {cy, cy, cy + sy * ly}});
            cols.push_back(RGBA{mid8(rnd(0, 254)), mid8(rnd(0, 254)), mid8(rnd(0, 254)), mid8(rnd(0, 254))});
        }
        target = makeTexture(c, MTLPixelFormatBGRA8Unorm, S, S, MTLTextureUsageRenderTarget);
        posBuf = makeBuffer(c, sizeof(float) * 2 * 3 * TRIS);
        colBuf = makeBuffer(c, sizeof(RGBA) * TRIS);
        readback = makeBuffer(c, (size_t)S * S * 4);
        float *pos = (float *)posBuf.contents;
        for (int t = 0; t < TRIS; ++t)
            for (int v = 0; v < 3; ++v) { pos[(t * 3 + v) * 2] = (float)tris[t].x[v]; pos[(t * 3 + v) * 2 + 1] = (float)tris[t].y[v]; }
        memcpy(colBuf.contents, cols.data(), sizeof(RGBA) * TRIS);
        rp = colorPass(target, MTLLoadActionClear, MTLStoreActionStore, clear);
    }
    // Returns the expected image; also fills overlap statistics.
    std::vector<int> reference(long long &covered, int &maxOverlap) const {
        std::vector<int> img((size_t)S * S * 4);
        int c0[4];
        clearToBytes(clear, c0);
        for (int i = 0; i < S * S; ++i) memcpy(&img[(size_t)i * 4], c0, sizeof c0);
        std::vector<int> count((size_t)S * S, 0);
        for (int t = 0; t < TRIS; ++t) {
            const Tri &tr = tris[(size_t)t];
            int minx = std::min({tr.x[0], tr.x[1], tr.x[2]}), maxx = std::max({tr.x[0], tr.x[1], tr.x[2]});
            int miny = std::min({tr.y[0], tr.y[1], tr.y[2]}), maxy = std::max({tr.y[0], tr.y[1], tr.y[2]});
            long long area = (long long)(tr.x[1] - tr.x[0]) * (tr.y[2] - tr.y[0]) -
                             (long long)(tr.y[1] - tr.y[0]) * (tr.x[2] - tr.x[0]);
            for (int py = std::max(miny, 0); py < std::min(maxy, S); ++py)
                for (int px = std::max(minx, 0); px < std::min(maxx, S); ++px) {
                    bool inside = true;
                    for (int e = 0; e < 3; ++e) {
                        int a = e, b = (e + 1) % 3;
                        // Edge function at the pixel centre, all coordinates doubled.
                        long long ev = (long long)(2 * tr.x[b] - 2 * tr.x[a]) * (2 * py + 1 - 2 * tr.y[a]) -
                                       (long long)(2 * tr.y[b] - 2 * tr.y[a]) * (2 * px + 1 - 2 * tr.x[a]);
                        if (ev == 0) fail("fetch_blend_order: triangle edge hits a pixel centre (test bug)");
                        if ((ev > 0) != (area > 0)) { inside = false; break; }
                    }
                    if (!inside) continue;
                    int *p = &img[((size_t)py * S + px) * 4];
                    const RGBA &k = cols[(size_t)t];
                    p[0] = blendHalf(p[0], k.r); p[1] = blendHalf(p[1], k.g);
                    p[2] = blendHalf(p[2], k.b); p[3] = blendHalf(p[3], k.a);
                    ++count[(size_t)py * S + px];
                }
        }
        covered = 0;
        maxOverlap = 0;
        for (int n : count) { if (n) ++covered; maxOverlap = std::max(maxOverlap, n); }
        return img;
    }
    void run(Ctx &c, const Config &, Result &r) override {
        long long covered = 0;
        int maxOverlap = 0;
        std::vector<int> ref = reference(covered, maxOverlap);
        const float invHalf[2] = {2.f / S, 2.f / S};
        JV perRep = JV::array();
        long long worst = 0;
        int maxErr = 0;
        for (int rep = 0; rep < REPS; ++rep) {
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
            [e setRenderPipelineState:c.pOrder];
            [e setVertexBuffer:posBuf offset:0 atIndex:0];
            [e setVertexBuffer:colBuf offset:0 atIndex:1];
            [e setVertexBytes:invHalf length:sizeof invHalf atIndex:2];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 * TRIS];
            [e endEncoding];
            blitTextureToBuffer(cb, target, MTLOriginMake(0, 0, 0), MTLSizeMake(S, S, 1), readback, 0, S * 4);
            submitWait(cb, "fetch_blend_order");
            Cmp cmp;
            const uint8_t *px = (const uint8_t *)readback.contents;
            for (int i = 0; i < S * S; ++i) { int got[4]; loadBGRA(px + i * 4, got); cmp.add(got, &ref[(size_t)i * 4], 2); }
            perRep.push(JV::integer(cmp.wrong));
            worst = std::max(worst, cmp.wrong);
            maxErr = std::max(maxErr, cmp.maxErr);
        }
        r.pass = worst == 0;
        r.correctness.set("triangles", JV::integer(TRIS)).set("width", JV::integer(S)).set("height", JV::integer(S))
            .set("checked_pixels", JV::integer((long long)S * S)).set("covered_pixels", JV::integer(covered))
            .set("max_overlap", JV::integer(maxOverlap)).set("reps", JV::integer(REPS))
            .set("wrong_pixels", JV::integer(worst)).set("wrong_pixels_per_rep", perRep)
            .set("max_abs_err", JV::integer(maxErr)).set("tolerance", JV::integer(2));
        r.verdict = "wrong " + fmtCount(worst, (long long)S * S) + " px (worst of " + std::to_string(REPS) +
                    " reps), max_err " + std::to_string(maxErr) + ", max overlap " + std::to_string(maxOverlap);
    }
};

// ----------------------------------------------------------------------------
// H. mipcheck
// ----------------------------------------------------------------------------

// A Private 256x256 RGBA8 texture with its full chain of 9 levels: every level filled by a blit from a buffer
// (one command buffer, as an app uploads), then every level read back texel by texel through a compute shader
// (texture.read(coord, level)) into a buffer. Reports the wrong texels per level and the status / error of both
// command buffers. With --mip-frames N it also times N frames that sample the texture (one 1024x1024 BGRA8 pass per
// frame, a full-screen triangle whose fragment shader samples all 9 levels, the level chosen by the x position).
// Those timings are valid only with the default (NM_A840_UBWC_MIP unset or 0): with the gate open the fill fails and
// the frames sample a texture that was never filled.
const char *kMipCheckSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MipReadParams { uint level; uint width; uint height; uint offset; };
kernel void mipcheck_read_cs(texture2d<float, access::read> t [[texture(0)]],
                             device uint *out [[buffer(0)]],
                             constant MipReadParams &p [[buffer(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint4 v = uint4(rint(saturate(t.read(gid, p.level)) * 255.0));
    out[p.offset + gid.y * p.width + gid.x] = v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
}

struct MipFsTri { float4 pos [[position]]; };
vertex MipFsTri mipcheck_vs(uint vid [[vertex_id]]) {
    float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
    MipFsTri o;
    o.pos = float4(uv * 2.0 - 1.0, 0.5, 1.0);
    return o;
}
struct MipSampleParams { float2 inv_size; float max_level; float pad; };
fragment float4 mipcheck_fs(MipFsTri in [[stage_in]], texture2d<float> t [[texture(0)]],
                            constant MipSampleParams &p [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, filter::linear, mip_filter::linear, address::repeat);
    float2 uv = in.pos.xy * p.inv_size;
    return t.sample(s, uv * 4.0, level(uv.x * p.max_level));
}
)MSL";

struct MipCheck : Scenario {
    static constexpr int S = 256, LEVELS = 9, TW = 1024, TH = 1024;
    struct ReadParams { uint32_t level, width, height, offset; };
    struct SampleParams { float invSize[2]; float maxLevel; float pad; };
    id<MTLTexture> tex, target;
    id<MTLBuffer> upload, readback;
    id<MTLComputePipelineState> readPso;
    id<MTLRenderPipelineState> samplePso;
    MTLRenderPassDescriptor *rp;
    size_t levelOffset[LEVELS + 1] = {};  // in texels, also the byte offset / 4 of each level in both buffers

    static int dim(int level) { return std::max(S >> level, 1); }
    // A value per texel that differs between levels, so a level read from another level's pixels is wrong.
    static uint32_t texel(int level, int x, int y) {
        uint32_t r = (uint32_t)(x * 7 + level * 31) & 255u, g = (uint32_t)(y * 5 + level * 17) & 255u;
        uint32_t b = (uint32_t)(level * 37 + (x ^ y)) & 255u, a = (uint32_t)(255 - level * 16) & 255u;
        return r | (g << 8) | (b << 16) | (a << 24);
    }
    const char *name() const override { return "mipcheck"; }
    const char *desc() const override {
        return "Private 256x256 RGBA8 texture with 9 levels: each level filled by a blit, each level read back "
               "through a compute shader; wrong texels per level and command buffer errors (--mip-frames N also "
               "times N frames sampling all levels into a 1024x1024 BGRA8 target; valid only with the default, "
               "NM_A840_UBWC_MIP unset or 0)";
    }
    void setup(Ctx &c) override {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:S height:S mipmapped:YES];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead;
        tex = [c.dev newTextureWithDescriptor:td];
        if (!tex) fail("newTextureWithDescriptor 256x256 RGBA8 9 levels");
        if ((int)tex.mipmapLevelCount != LEVELS)
            fail("texture has " + std::to_string((long)tex.mipmapLevelCount) + " levels, expected 9");
        for (int l = 0; l < LEVELS; ++l) levelOffset[l + 1] = levelOffset[l] + (size_t)dim(l) * dim(l);
        upload = makeBuffer(c, levelOffset[LEVELS] * 4);
        readback = makeBuffer(c, levelOffset[LEVELS] * 4);
        uint32_t *u = (uint32_t *)upload.contents;
        for (int l = 0; l < LEVELS; ++l)
            for (int y = 0; y < dim(l); ++y)
                for (int x = 0; x < dim(l); ++x) u[levelOffset[l] + (size_t)y * dim(l) + x] = texel(l, x, y);
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [c.dev newLibraryWithSource:@(kMipCheckSource) options:opt error:&err];
        if (!lib) fail("mipcheck shader compile", err);
        id<MTLFunction> cs = [lib newFunctionWithName:@"mipcheck_read_cs"];
        if (!cs) fail("missing shader function mipcheck_read_cs");
        readPso = [c.dev newComputePipelineStateWithFunction:cs error:&err];
        if (!readPso) fail("compute pipeline mipcheck_read_cs", err);
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.label = @"mipcheck_fs";
        d.vertexFunction = [lib newFunctionWithName:@"mipcheck_vs"];
        d.fragmentFunction = [lib newFunctionWithName:@"mipcheck_fs"];
        if (!d.vertexFunction || !d.fragmentFunction) fail("missing shader function mipcheck_vs / mipcheck_fs");
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        samplePso = [c.dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!samplePso) fail("pipeline mipcheck_fs", err);
        target = makeTexture(c, MTLPixelFormatBGRA8Unorm, TW, TH, MTLTextureUsageRenderTarget);
        rp = colorPass(target, MTLLoadActionDontCare, MTLStoreActionStore);
    }
    static JV cbJson(id<MTLCommandBuffer> cb, std::string &line) {
        const long status = (long)cb.status;
        std::string err = cb.error ? nsstr(cb.error.localizedDescription) : std::string();
        line = "status " + std::to_string(status) + (err.empty() ? std::string() : " error \"" + err + "\"");
        return JV::object().set("status", JV::integer(status))
            .set("completed", JV::boolean(cb.status == MTLCommandBufferStatusCompleted))
            .set("error", err.empty() ? JV::null() : JV::str(err));
    }
    void run(Ctx &c, const Config &cfg, Result &r) override {
        // Fill: one command buffer, one blit encoder, one copy per level.
        id<MTLCommandBuffer> fill = [c.q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [fill blitCommandEncoder];
        for (int l = 0; l < LEVELS; ++l) {
            const NSUInteger n = (NSUInteger)dim(l);
            [bl copyFromBuffer:upload sourceOffset:levelOffset[l] * 4 sourceBytesPerRow:n * 4
                sourceBytesPerImage:n * n * 4 sourceSize:MTLSizeMake(n, n, 1)
                         toTexture:tex destinationSlice:0 destinationLevel:(NSUInteger)l
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        [bl endEncoding];
        [fill commit];
        [fill waitUntilCompleted];
        // Read: a sentinel in every slot first, so a texel the shader never wrote counts as wrong.
        uint32_t *out = (uint32_t *)readback.contents;
        for (size_t i = 0; i < levelOffset[LEVELS]; ++i) out[i] = 0xDEADBEEFu;
        id<MTLCommandBuffer> rd = [c.q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [rd computeCommandEncoder];
        [ce setComputePipelineState:readPso];
        [ce setTexture:tex atIndex:0];
        [ce setBuffer:readback offset:0 atIndex:0];
        for (int l = 0; l < LEVELS; ++l) {
            ReadParams p{(uint32_t)l, (uint32_t)dim(l), (uint32_t)dim(l), (uint32_t)levelOffset[l]};
            [ce setBytes:&p length:sizeof p atIndex:1];
            const NSUInteger g = (NSUInteger)(dim(l) + 7) / 8;
            [ce dispatchThreadgroups:MTLSizeMake(g, g, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce endEncoding];
        [rd commit];
        [rd waitUntilCompleted];
        std::string fillLine, readLine;
        JV fillJ = cbJson(fill, fillLine), readJ = cbJson(rd, readLine);
        JV levels = JV::array();
        long long wrongAll = 0, unwritten = 0;
        std::string perLevel;
        for (int l = 0; l < LEVELS; ++l) {
            long long wrong = 0, sentinel = 0;
            for (int y = 0; y < dim(l); ++y)
                for (int x = 0; x < dim(l); ++x) {
                    const uint32_t got = out[levelOffset[l] + (size_t)y * dim(l) + x];
                    if (got == 0xDEADBEEFu) ++sentinel;
                    if (got != texel(l, x, y)) ++wrong;
                }
            wrongAll += wrong;
            unwritten += sentinel;
            levels.push(JV::object().set("level", JV::integer(l)).set("size", JV::integer(dim(l)))
                            .set("texels", JV::integer((long long)dim(l) * dim(l)))
                            .set("wrong_texels", JV::integer(wrong)).set("unwritten_texels", JV::integer(sentinel)));
            perLevel += (l ? " " : "") + std::to_string(l) + ":" + std::to_string(wrong);
            fprintf(stderr, "  mipcheck level %d (%dx%d): %lld wrong of %d texels (%lld never written by the read)\n",
                    l, dim(l), dim(l), wrong, dim(l) * dim(l), sentinel);
        }
        fprintf(stderr, "  mipcheck fill command buffer: %s\n  mipcheck read command buffer: %s\n", fillLine.c_str(),
                readLine.c_str());
        const bool cbOk = fill.status == MTLCommandBufferStatusCompleted && rd.status == MTLCommandBufferStatusCompleted;
        r.pass = cbOk && wrongAll == 0;
        r.correctness.set("width", JV::integer(S)).set("height", JV::integer(S)).set("levels", JV::integer(LEVELS))
            .set("pixel_format", JV::str("RGBA8Unorm")).set("storage", JV::str("private"))
            .set("checked_texels", JV::integer((long long)levelOffset[LEVELS]))
            .set("wrong_texels", JV::integer(wrongAll)).set("unwritten_texels", JV::integer(unwritten))
            .set("per_level", levels).set("fill_command_buffer", fillJ).set("read_command_buffer", readJ);
        r.verdict = "wrong texels per level " + perLevel + "; fill " + fillLine + ", read " + readLine;
        // Optional timing: N frames sampling the texture (the timed loop's rules: one command buffer per frame,
        // create, encode, commit, wait). Valid only with the default (NM_A840_UBWC_MIP unset or 0).
        if (cfg.mipFrames > 0) {
            Config tc = cfg;
            tc.iters = cfg.mipFrames;
            SampleParams sp{{1.f / TW, 1.f / TH}, (float)(LEVELS - 1), 0.f};
            r.timed = true;
            r.samples = runTimed(c, tc, [&](id<MTLCommandBuffer> cb) {
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                [e setRenderPipelineState:samplePso];
                [e setFragmentTexture:tex atIndex:0];
                [e setFragmentBytes:&sp length:sizeof sp atIndex:0];
                drawFullScreen(e);
                [e endEncoding];
            });
            r.correctness.set("sample_frames", JV::integer(cfg.mipFrames))
                .set("sample_target", JV::str("1024x1024 BGRA8Unorm private"));
        }
    }
};

// ----------------------------------------------------------------------------
// I. scanoutubwc
// ----------------------------------------------------------------------------
// Is a compressed (UBWC) screen buffer worth it? The same frame at the built-in panel's size (3392x2400 BGRA8), one
// Clear+Store pass of LAYERS full-screen draws, is timed into three targets:
//   compressed  a Private render target, which the driver compresses (UBWC);
//   iosurface   a linear IOSurface ('BGRA', 3392x2400, 4 bytes per element, aligned bytes per row) as WindowServer
//               allocates its screen buffers, texture from newTextureWithDescriptor:iosurface:plane:0;
//   buffer      a linear texture on a shared MTLBuffer (same rows; third column).
// Three contents with the same draws, generated in the shader from the pixel position:
//   flat     one colour per layer (best case for compression);
//   desktop  about a third each of large flat panels, a smooth photo-like gradient (wallpaper) and text (1-2 px dark
//            strokes in 8x16 cells on a light background, the same text in every layer, with margins, empty lines,
//            word gaps and ragged line ends, as a window draws its text once);
//   noise    a different value for every pixel (worst case).
// Two blend kinds: fixed-function (dst = 0.5 dst + 0.5 src) and programmable blending with framebuffer fetch
// ([[color(0)]], the mechanism fetch_blend_heavy uses; the shader returns 0.5 fb + 0.5 content, so both kinds draw the
// same picture). Time per frame: GPUStartTime to GPUEndTime as the driver reports it, i.e. submit to completion, not
// true GPU time. Per content and blend kind the targets are timed in two blocks, in the order compressed, iosurface,
// buffer, buffer, iosurface, compressed with --iters/2 each; a target's time is the mean of its two block medians, and
// two blocks of one target that differ by more than 10 % make the result "not measured", and so does a desktop content
// block whose p75 minus p25 is more than 10 % of its median (something else was drawing). Each target's empty frame
// (the same pass, clear only, no draws) is timed the same way first and subtracted before the ratios.
// Pass path: when the NativeMetal plug-in's emitter counters can be looked up in the process
// (nm_pm4_a8xx_get_pass_emit_stats, nm_pm4_a8xx_get_a840_ubwc_passes), one untimed frame per target and per content
// frame and empty frame tells whether its pass ran in tile memory (GMEM) or system memory and whether it was begun with
// a UBWC target; otherwise "path unknown".
// WindowServer draws in system memory, so run the scene with NATIVE_METAL_FORCE_SYSMEM=1 (the driver honours it in
// every process); the value is recorded. The verdict (scanout_verdict.h, the same rule for this single run and for
// --scanout-compare with a NATIVE_METAL_DISABLE_UBWC=1 run):
//   SCANOUT-UBWC provisional worth=yes|no|not measured   (this single run; --scanout-compare prints the final
//                                                        SCANOUT-UBWC worth=) from the desktop content, compressed /
//                                                        iosurface, fixed-function AND framebuffer fetch
//                                                        (WindowServer's passes read their target)
// yes only when both ratios are at most 0.5; "not measured" unless every content and empty frame the ratios use ran in
// system memory, the pass counter says 1 UBWC pass for the compressed and 0 for the IOSurface target, the pictures
// agree and the blocks agree and are quiet. The ratio covers writing the target only, not a whole WindowServer frame.
// The scene is heavy (about 1,500 submissions at panel size), so it runs only when --only names it.
// Correctness: flat against the CPU value (tolerance 2) on all targets; desktop and noise: the three targets against
// each other (exact).

const char *kScanSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FsTri { float4 pos [[position]]; };
vertex FsTri scan_tri_vs(uint vid [[vertex_id]]) {
    float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
    FsTri o;
    o.pos = float4(uv * 2.0 - 1.0, 0.5, 1.0);
    return o;
}

struct ScanParams { float4 color; uint mode; uint layer; uint width; uint height; };

static uint scan_hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
static float4 scan_rgb_half(uint h) {
    return float4(float(h & 255u), float((h >> 8) & 255u), float((h >> 16) & 255u), 127.5) * (1.0 / 255.0);
}
// mode 0 flat, 1 desktop, 2 noise; alpha is always 0.5
static float4 scan_content(float2 pos, constant ScanParams &p) {
    if (p.mode == 0u) return p.color;
    uint x = uint(pos.x), y = uint(pos.y);
    if (p.mode == 2u) return scan_rgb_half(scan_hash(x * 0x9e3779b1u ^ scan_hash(y + p.layer * 0x632be5abu)));
    uint third = p.width / 3u;
    if (x < third) {  // large flat panels, 2 columns x 300 px bands
        uint panel = (y / 300u) * 2u + (x * 2u) / third;
        return scan_rgb_half(scan_hash(panel + p.layer * 17u));
    }
    if (x < 2u * third) {  // smooth wallpaper gradient
        float2 uv = pos / float2(float(p.width), float(p.height));
        float ph = float(p.layer) * 0.7;
        return float4(0.5 + 0.5 * sin(uv.x * 3.1 + ph), 0.5 + 0.5 * sin(uv.y * 2.3 + uv.x + ph),
                      0.5 + 0.5 * cos((uv.x + uv.y) * 1.7 + ph), 0.5);
    }
    // text: the same text in every layer (a window draws its text once on an opaque background); 8x16 cells, 1 px
    // vertical / diagonal strokes and 2 px horizontal strokes, 3 px line gap; 48 px margins, every fourth line empty,
    // word gaps, ragged line ends
    uint tx = x - 2u * third, tw = p.width - 2u * third;
    uint row = y >> 4, col = tx >> 3;
    uint cols = (tw - 96u) >> 3;
    uint lineLen = cols / 2u + scan_hash(row * 0x9e3779b1u + 0x5bd1e995u) % (cols / 2u);
    uint g = scan_hash(col * 0x27d4eb2du ^ row * 0x165667b1u);
    bool inText = tx >= 48u && tx + 48u < tw && y >= 48u && y + 48u < p.height && (row & 3u) != 3u &&
                  col - 6u < lineLen && ((g >> 9) % 6u) != 0u;
    uint cx = tx & 7u, cy = y & 15u;
    uint hy = 6u + ((g >> 4) & 3u);
    bool ink = (((g & 1u) != 0u) && cx == 1u + ((g >> 1) & 3u)) ||
               (((g & 8u) != 0u) && (cy == hy || cy == hy + 1u) && cx < 6u) ||
               (((g & 64u) != 0u) && cx == cy / 2u);
    if (cy >= 13u || !inText) ink = false;
    return ink ? float4(0.08, 0.08, 0.10, 0.5) : float4(0.96, 0.96, 0.94, 0.5);
}
fragment float4 scan_ff_fs(FsTri in [[stage_in]], constant ScanParams &p [[buffer(0)]]) {
    return scan_content(in.pos.xy, p);
}
fragment float4 scan_fetch_fs(FsTri in [[stage_in]], float4 fb [[color(0)]], constant ScanParams &p [[buffer(0)]]) {
    float4 c = scan_content(in.pos.xy, p);
    return float4(fb.rgb * 0.5 + c.rgb * 0.5, fb.a);
}
)MSL";

struct ScanParams { float color[4]; uint32_t mode, layer, width, height; };

// NativeMetal's PM4 emitter counters (C ABI of the plug-in), looked up at run time; absent on other drivers.
struct NmPassEmitStats { uint64_t gmem_emitted, sysmem_emitted, a740_high_tile_demoted; };
struct PassProbe {
    void (*getPass)(NmPassEmitStats *) = nullptr;
    uint64_t (*getUbwc)(void) = nullptr;
    static void *find(const char *sym) {
        if (void *p = dlsym(RTLD_DEFAULT, sym)) return p;
        for (uint32_t i = 0, n = _dyld_image_count(); i < n; ++i) {
            const char *img = _dyld_get_image_name(i);
            if (!img) continue;
            void *h = dlopen(img, RTLD_LAZY | RTLD_NOLOAD);
            if (!h) continue;
            void *p = dlsym(h, sym);
            dlclose(h);
            if (p) return p;
        }
        return nullptr;
    }
    void init() {
        getPass = (void (*)(NmPassEmitStats *))find("nm_pm4_a8xx_get_pass_emit_stats");
        if (!getPass) getPass = (void (*)(NmPassEmitStats *))find("nm_pm4_a740_get_pass_emit_stats");
        getUbwc = (uint64_t(*)(void))find("nm_pm4_a8xx_get_a840_ubwc_passes");
    }
};

// ----------------------------------------------------------------------------
// J. depthholes
// ----------------------------------------------------------------------------

// A solid surface at depth 0.9, a second one at 0.5 that writes depth but lets the first stay visible, and a third at
// 0.7, drawn last and hidden by the second: the first must still be seen. In tile memory the early depth table is filled
// by a run through all draws before any tile is drawn, so a driver that lets the third draw write the table drops the
// first one (a hole that shows the clear colour). Three ways to stay visible (blending; a colour write mask; one of two
// attachments not written) and a solid second surface as control, one pass each: two BGRA8 attachments and Depth32Float
// at 3072x2048 (several tiles), all cleared, the three draws, then 20 draws without any effect, so that the pass counts
// as a 3D pass. Every pixel of both attachments is compared with the CPU value. With NativeMetal the verdict also says
// how many of the passes ran in tile memory and used the table; NM_A840_GMEM_LRZ=0 is the run without it.
const char *kHoleSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct HoleV { float4 pos [[position]]; };
vertex HoleV holes_vs(uint vid [[vertex_id]], constant float &z [[buffer(0)]]) {
    float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
    HoleV o;
    o.pos = float4(uv * 2.0 - 1.0, z, 1.0);
    return o;
}
struct HoleOut { float4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment HoleOut holes_fs(constant float4 &c [[buffer(0)]]) {
    HoleOut o;
    o.a = c;
    o.b = c;
    return o;
}
)MSL";

struct DepthHoles : Scenario {
    static constexpr int W = 3072, H = 2048;
    enum Kind { Solid, Blend, Mask, OneOfTwo, Nothing, KINDS };
    static constexpr int CASES = 4;   // Nothing is only the filler
    id<MTLTexture> color[2], depth;
    id<MTLBuffer> back[2];
    id<MTLRenderPipelineState> pso[KINDS];
    id<MTLDepthStencilState> dsLess, dsNone;
    const RGBA clear{mid8(12), mid8(12), mid8(12), 1.f}, first{mid8(200), mid8(40), mid8(90), 1.f},
        second{mid8(60), mid8(180), mid8(30), 0.5f}, hidden{mid8(250), mid8(240), mid8(230), 1.f};

    static const char *kindName(int k) {
        const char *n[KINDS] = {"solid", "blending", "write mask", "one of two attachments", "filler"};
        return n[k];
    }
    const char *name() const override { return "depthholes"; }
    const char *desc() const override {
        return "3072x2048, two BGRA8 attachments + Depth32Float: a surface at 0.9, one at 0.5 that writes depth and lets it "
               "show (blending, write mask, one of two attachments), one at 0.7 drawn last and hidden: the first must stay "
               "visible (the early depth table of the tile path)";
    }
    void setup(Ctx &c) override {
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [c.dev newLibraryWithSource:@(kHoleSource) options:opt error:&err];
        if (!lib) fail("depthholes shader compile", err);
        for (int k = 0; k < KINDS; ++k) {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.label = @(kindName(k));
            d.vertexFunction = [lib newFunctionWithName:@"holes_vs"];
            d.fragmentFunction = [lib newFunctionWithName:@"holes_fs"];
            d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            for (int a = 0; a < 2; ++a) {
                MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[a];
                ca.pixelFormat = MTLPixelFormatBGRA8Unorm;
                if (k == Blend) {
                    ca.blendingEnabled = YES;
                    ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                    ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                    ca.sourceAlphaBlendFactor = MTLBlendFactorZero;   // keep destination alpha
                    ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
                }
                if (k == Mask) ca.writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskGreen;
                if (k == Nothing || (k == OneOfTwo && a == 1)) ca.writeMask = MTLColorWriteMaskNone;
            }
            pso[k] = [c.dev newRenderPipelineStateWithDescriptor:d error:&err];
            if (!pso[k]) fail(std::string("depthholes pipeline ") + kindName(k), err);
        }
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionLess;
        dd.depthWriteEnabled = YES;
        dsLess = [c.dev newDepthStencilStateWithDescriptor:dd];
        dd.depthWriteEnabled = NO;
        dsNone = [c.dev newDepthStencilStateWithDescriptor:dd];
        if (!dsLess || !dsNone) fail("depthholes depth state");
        for (int a = 0; a < 2; ++a) {
            color[a] = makeTexture(c, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageRenderTarget);
            back[a] = makeBuffer(c, (size_t)W * H * 4);
        }
        depth = makeTexture(c, MTLPixelFormatDepth32Float, W, H, MTLTextureUsageRenderTarget);
    }
    // The value one attachment must hold: the first surface is there (or, for `hole`, missing) under the second.
    void expected(int kind, int attachment, bool hole, int out[4]) const {
        int under[4], over[4];
        clearToBytes(hole ? clear : first, under);
        clearToBytes(second, over);
        for (int ch = 0; ch < 4; ++ch) out[ch] = over[ch];
        if (kind == Blend) {
            const double s[3] = {second.r, second.g, second.b};
            for (int ch = 0; ch < 3; ++ch) out[ch] = blendHalf(under[ch], s[ch]);
            out[3] = under[3];
        } else if (kind == Mask) {
            out[2] = under[2];
            out[3] = under[3];
        } else if (kind == OneOfTwo && attachment == 1) {
            for (int ch = 0; ch < 4; ++ch) out[ch] = under[ch];
        }
    }
    void run(Ctx &c, const Config &, Result &r) override {
        auto getPass = (void (*)(NmPassEmitStats *))PassProbe::find("nm_pm4_a8xx_get_pass_emit_stats");
        auto getTable = (uint64_t(*)(void))PassProbe::find("nm_pm4_a8xx_get_a840_gmem_lrz_passes");
        long long wrongAll = 0, tilePasses = 0, tablePasses = 0;
        std::string line;
        JV cases = JV::array();
        for (int k = 0; k < CASES; ++k) {
            NmPassEmitStats before{}, after{};
            if (getPass) getPass(&before);
            const uint64_t table0 = getTable ? getTable() : 0;
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            MTLRenderPassDescriptor *rp = colorPass(color[0], MTLLoadActionClear, MTLStoreActionStore, clear);
            rp.colorAttachments[1].texture = color[1];
            rp.colorAttachments[1].loadAction = MTLLoadActionClear;
            rp.colorAttachments[1].storeAction = MTLStoreActionStore;
            rp.colorAttachments[1].clearColor = rp.colorAttachments[0].clearColor;
            rp.depthAttachment.texture = depth;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            rp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
            auto draw = [&](id<MTLRenderPipelineState> p, id<MTLDepthStencilState> ds, float z, const RGBA &col) {
                [e setRenderPipelineState:p];
                [e setDepthStencilState:ds];
                [e setVertexBytes:&z length:sizeof z atIndex:0];
                [e setFragmentBytes:&col length:sizeof col atIndex:0];
                drawFullScreen(e);
            };
            draw(pso[Solid], dsLess, 0.9f, first);
            draw(pso[k], dsLess, 0.5f, second);
            draw(pso[Solid], dsLess, 0.7f, hidden);
            for (int i = 0; i < 20; ++i) draw(pso[Nothing], dsNone, 0.4f, hidden);
            [e endEncoding];
            submitWait(cb, kindName(k));
            const uint64_t table1 = getTable ? getTable() : 0;
            if (getPass) getPass(&after);
            tilePasses += getPass && after.gmem_emitted == before.gmem_emitted + 1 && after.sysmem_emitted == before.sysmem_emitted;
            tablePasses += (long long)(table1 - table0);
            id<MTLCommandBuffer> rd = [c.q commandBuffer];
            for (int a = 0; a < 2; ++a)
                blitTextureToBuffer(rd, color[a], MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1), back[a], 0, (size_t)W * 4);
            submitWait(rd, "depthholes readback");
            long long wrong = 0, holes = 0;
            for (int a = 0; a < 2; ++a) {
                int want[4], hole[4];
                expected(k, a, false, want);
                expected(k, a, true, hole);
                const uint8_t *p = (const uint8_t *)back[a].contents;
                for (long long i = 0; i < (long long)W * H; ++i) {
                    int got[4];
                    loadBGRA(p + i * 4, got);
                    int offWant = 0, offHole = 0;
                    for (int ch = 0; ch < 4; ++ch) {
                        offWant = std::max(offWant, std::abs(got[ch] - want[ch]));
                        offHole = std::max(offHole, std::abs(got[ch] - hole[ch]));
                    }
                    wrong += offWant > 2;
                    holes += offWant > 2 && offHole <= 2;
                }
            }
            wrongAll += wrong;
            fprintf(stderr, "  depthholes %-24s wrong %lld of %lld pixels, %lld of them holes\n", kindName(k), wrong,
                    2LL * W * H, holes);
            line += std::string(k ? ", " : "") + kindName(k) + " " + std::to_string(wrong);
            cases.push(JV::object().set("second_surface", JV::str(kindName(k))).set("wrong_pixels", JV::integer(wrong))
                           .set("holes", JV::integer(holes)));
        }
        r.pass = wrongAll == 0;
        r.correctness.set("width", JV::integer(W)).set("height", JV::integer(H)).set("cases", cases)
            .set("wrong_pixels", JV::integer(wrongAll)).set("tolerance", JV::integer(2))
            .set("tile_memory_passes", getPass ? JV::integer(tilePasses) : JV::null())
            .set("depth_table_passes", getTable ? JV::integer(tablePasses) : JV::null());
        r.verdict = "wrong pixels: " + line + "; tile memory " +
                    (getPass ? std::to_string(tilePasses) + "/" + std::to_string(CASES) : std::string("unknown")) +
                    ", depth table " + (getTable ? std::to_string(tablePasses) + "/" + std::to_string(CASES) : std::string("unknown"));
    }
};

// ----------------------------------------------------------------------------
// K. bccopy
// ----------------------------------------------------------------------------

// Copying one level of a compressed texture may change only that level of that slice. A driver that takes the size of
// the slice for the size of level 0 also writes the smaller levels: a game that loads those first shows wrong surfaces
// at a distance. Seven cases, each with two Private BC7 2D arrays of two slices, the destination with 4 levels: level 0
// of the textures themselves, and level 0 of views that start at level 1 (two levels) and at level 2 (one level), at
// 10x10 (not whole blocks) and at 256x256; at 10x10 also from a source that has one level only. Every level of both
// textures gets blocks of its own by a blit from a buffer and is read back (this checks the uploads), one level is
// copied from slice 0 of the source to slice 1 of the destination, and everything is read back again.
struct BcCopy : Scenario {
    static constexpr int CASES = 7, SLICES = 2, LEVELS = 4, BLOCK = 16;
    struct Case { int size, sourceLevels, base, viewLevels; };   // viewLevels 0: the textures themselves, no views
    static constexpr Case kCases[CASES] = {{10, 4, 0, 0}, {10, 4, 1, 2}, {10, 4, 2, 1}, {10, 1, 0, 0},
                                           {256, 4, 0, 0}, {256, 4, 1, 2}, {256, 4, 2, 1}};
    struct Part { int tex, slice, level, blocks; size_t pitch, offset; };   // blocks x blocks at `offset` of the buffer
    std::vector<Part> parts[CASES];
    id<MTLTexture> tex[CASES][2], end[CASES][2];   // end: what the copy names, the texture or its view
    id<MTLBuffer> staging[CASES];

    const char *name() const override { return "bccopy"; }
    const char *desc() const override {
        return "Private BC7 2D arrays (2 slices, 4 levels; 10x10 and 256x256): one level is copied from slice 0 of a "
               "texture to slice 1 of another, directly and through views; only that level of that slice may change";
    }
    static std::string caseName(const Case &k) {
        std::string s = std::to_string(k.size) + "x" + std::to_string(k.size);
        if (k.sourceLevels == 1) s += " from one level";
        if (k.viewLevels) s += " view of level " + std::to_string(k.base) + (k.viewLevels > 1 ? "+" : "");
        return s;
    }
    // A block of its own for every place; byte 0 makes it a valid BC7 block (mode 6).
    static void block(int t, int slice, int level, int x, int y, uint8_t out[BLOCK]) {
        uint32_t h = hash32((uint32_t)(((t * SLICES + slice) * LEVELS + level) << 20 | y << 10 | x) + 1u);
        for (int i = 0; i < BLOCK; i += 4) {
            memcpy(out + i, &h, 4);
            h = hash32(h + 0x9e3779b9U);
        }
        out[0] = 0x40;
    }
    void setup(Ctx &c) override {
        if (![c.dev supportsBCTextureCompression]) fail("the device has no BC textures");
        for (int i = 0; i < CASES; ++i) {
            const Case &k = kCases[i];
            size_t bytes = 0;
            for (int t = 0; t < 2; ++t) {
                const int levels = t ? LEVELS : k.sourceLevels;
                MTLTextureDescriptor *td =
                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm width:(NSUInteger)k.size
                                                                      height:(NSUInteger)k.size mipmapped:YES];
                td.textureType = MTLTextureType2DArray;
                td.arrayLength = SLICES;
                td.mipmapLevelCount = (NSUInteger)levels;
                td.storageMode = MTLStorageModePrivate;
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
                tex[i][t] = end[i][t] = [c.dev newTextureWithDescriptor:td];
                if (!tex[i][t]) fail("BC7 texture array " + caseName(k));
                if (k.viewLevels)
                    end[i][t] = [tex[i][t] newTextureViewWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm textureType:MTLTextureType2D
                                                                  levels:NSMakeRange((NSUInteger)k.base, (NSUInteger)k.viewLevels)
                                                                  slices:NSMakeRange(t ? 1 : 0, 1)];
                if (!end[i][t]) fail("BC7 texture view " + caseName(k));
                for (int s = 0; s < SLICES; ++s)
                    for (int l = 0; l < levels; ++l) {
                        const int blocks = (std::max(k.size >> l, 1) + 3) / 4;
                        const size_t pitch = alignUp((size_t)blocks * BLOCK, 256);
                        parts[i].push_back(Part{t, s, l, blocks, pitch, bytes});
                        bytes += pitch * (size_t)blocks;
                    }
            }
            staging[i] = makeBuffer(c, bytes);
        }
    }
    // Moves every level of every slice of both textures between the textures and the buffer.
    void transfer(Ctx &c, int i, bool upload) {
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (const Part &p : parts[i]) {
            const NSUInteger n = (NSUInteger)std::max(kCases[i].size >> p.level, 1), image = p.pitch * (size_t)p.blocks;
            if (upload)
                [bl copyFromBuffer:staging[i] sourceOffset:p.offset sourceBytesPerRow:p.pitch sourceBytesPerImage:image
                        sourceSize:MTLSizeMake(n, n, 1) toTexture:tex[i][p.tex] destinationSlice:(NSUInteger)p.slice
                  destinationLevel:(NSUInteger)p.level destinationOrigin:MTLOriginMake(0, 0, 0)];
            else
                [bl copyFromTexture:tex[i][p.tex] sourceSlice:(NSUInteger)p.slice sourceLevel:(NSUInteger)p.level
                       sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(n, n, 1) toBuffer:staging[i]
                  destinationOffset:p.offset destinationBytesPerRow:p.pitch destinationBytesPerImage:image];
        }
        [bl endEncoding];
        submitWait(cb, upload ? "bccopy upload" : "bccopy readback");
    }
    // Reads everything back and counts the wrong blocks. With `copied`, level `base` of slice 1 of the destination holds
    // the source's slice 0: `missing` counts wrong blocks there, `damaged` counts them everywhere else.
    void check(Ctx &c, int i, bool copied, long long &missing, long long &damaged) {
        uint8_t *data = (uint8_t *)staging[i].contents;
        memset(data, 0, staging[i].length);
        transfer(c, i, false);
        missing = damaged = 0;
        for (const Part &p : parts[i]) {
            const bool target = copied && p.tex == 1 && p.slice == 1 && p.level == kCases[i].base;
            for (int y = 0; y < p.blocks; ++y)
                for (int x = 0; x < p.blocks; ++x) {
                    uint8_t want[BLOCK];
                    block(target ? 0 : p.tex, target ? 0 : p.slice, p.level, x, y, want);
                    if (memcmp(data + p.offset + (size_t)y * p.pitch + (size_t)x * BLOCK, want, BLOCK) != 0)
                        ++(target ? missing : damaged);
                }
        }
    }
    void run(Ctx &c, const Config &, Result &r) override {
        int right = 0;
        std::string wrong;
        JV cases = JV::array();
        for (int i = 0; i < CASES; ++i) {
            uint8_t *data = (uint8_t *)staging[i].contents;
            for (const Part &p : parts[i])
                for (int y = 0; y < p.blocks; ++y)
                    for (int x = 0; x < p.blocks; ++x)
                        block(p.tex, p.slice, p.level, x, y, data + p.offset + (size_t)y * p.pitch + (size_t)x * BLOCK);
            transfer(c, i, true);
            long long none = 0, upload = 0, missing = 0, damaged = 0;
            check(c, i, false, none, upload);
            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromTexture:end[i][0] sourceSlice:0 sourceLevel:0 toTexture:end[i][1]
               destinationSlice:(kCases[i].viewLevels ? 0 : 1) destinationLevel:0 sliceCount:1 levelCount:1];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const bool done = cb.status == MTLCommandBufferStatusCompleted;
            check(c, i, true, missing, damaged);
            const bool ok = done && !upload && !missing && !damaged;
            right += ok;
            const std::string what = caseName(kCases[i]);
            fprintf(stderr, "  bccopy %-22s %s: copy %s, wrong blocks after the upload %lld, in the copied level %lld, outside it %lld\n",
                    what.c_str(), ok ? "right" : "WRONG", done ? "completed" : "failed", upload, missing, damaged);
            if (!ok) wrong += (wrong.empty() ? "; wrong: " : ", ") + what;
            cases.push(JV::object().set("case", JV::str(what)).set("copy_completed", JV::boolean(done))
                           .set("wrong_after_upload", JV::integer(upload)).set("wrong_in_level", JV::integer(missing))
                           .set("wrong_outside_level", JV::integer(damaged)));
        }
        r.pass = right == CASES;
        r.correctness.set("pixel_format", JV::str("BC7_RGBAUnorm")).set("cases", cases).set("right", JV::integer(right));
        r.verdict = std::to_string(right) + " of " + std::to_string(CASES) + " cases right" + wrong;
    }
};

// ----------------------------------------------------------------------------
// L. parcompile
// ----------------------------------------------------------------------------

// Many new programs at the same moment, as an app asks for them while it starts. 24 programs (one kernel, another constant
// each) are asked for by three asynchronous requests each, all 72 at once and each with a function object of its own. Every
// completion handler must come with a pipeline, and every pipeline must compute what the CPU computes. The constants come
// from the clock, so no shader store has the programs. Whether a driver compiled several at the same time and joined the
// equal requests shows in the time, and in its own log. Each run leaves 24 new entries in the driver's shader store, so the
// scenario runs only when it is named.
const char *kParCompileSource = R"MSL(
#include <metal_stdlib>
using namespace metal;
constant uint kSeed [[function_constant(0)]];
kernel void parcompile_cs(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint x = i + kSeed;
    for (uint n = 0; n < 48; ++n) x = (x ^ (x >> 13)) * (kSeed + 2 * n) + n;
    out[i] = x;
}
)MSL";

struct ParCompile : Scenario {
    static constexpr int PROGRAMS = 24, COPIES = 3, REQUESTS = PROGRAMS * COPIES, WORDS = 64, PATIENCE_S = 120;
    struct Answers {
        id<MTLComputePipelineState> pso[REQUESTS];
        std::string error[REQUESTS];
    };
    id<MTLLibrary> lib;
    id<MTLBuffer> out;

    const char *name() const override { return "parcompile"; }
    bool onlyWhenNamed() const override { return true; }
    const char *desc() const override {
        return "24 new compute programs, each asked for by three asynchronous requests, all 72 at once: every completion "
               "handler comes with a pipeline, and every pipeline computes what the CPU computes";
    }
    static uint32_t expected(uint32_t seed, uint32_t i) {
        uint32_t x = i + seed;
        for (uint32_t n = 0; n < 48; ++n) x = (x ^ (x >> 13)) * (seed + 2 * n) + n;
        return x;
    }
    void setup(Ctx &c) override {
        NSError *err = nil;
        lib = [c.dev newLibraryWithSource:@(kParCompileSource) options:[MTLCompileOptions new] error:&err];
        if (!lib) fail("parcompile shader compile", err);
        out = makeBuffer(c, (size_t)REQUESTS * WORDS * sizeof(uint32_t));
    }
    void run(Ctx &c, const Config &, Result &r) override {
        uint32_t seed[PROGRAMS];
        for (uint32_t &s : seed) s = hash32((uint32_t)mach_absolute_time() + (uint32_t)(&s - seed)) | 1u;
        id<MTLFunction> fn[REQUESTS];
        for (int i = 0; i < REQUESTS; ++i) {
            MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
            [v setConstantValue:&seed[i / COPIES] type:MTLDataTypeUInt atIndex:0];
            NSError *err = nil;
            fn[i] = [lib newFunctionWithName:@"parcompile_cs" constantValues:v error:&err];
            if (!fn[i]) fail("parcompile_cs with a constant", err);
        }
        Answers *answers = new Answers;   // stays when a handler does not come in time: it may still come
        dispatch_group_t group = dispatch_group_create();
        const uint64_t t0 = mach_absolute_time();
        for (int i = 0; i < REQUESTS; ++i) {
            dispatch_group_enter(group);
            [c.dev newComputePipelineStateWithFunction:fn[i]
                                     completionHandler:^(id<MTLComputePipelineState> p, NSError *e) {
                                         answers->pso[i] = p;
                                         if (!p) answers->error[i] = nsstr(e.localizedDescription);
                                         dispatch_group_leave(group);
                                     }];
        }
        if (dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, (int64_t)PATIENCE_S * (int64_t)NSEC_PER_SEC)) != 0)
            fail("not every completion handler was called within " + std::to_string(PATIENCE_S) + " s");
        const double ms = (double)(mach_absolute_time() - t0) * g_tick_ms;
        const std::unique_ptr<Answers> a(answers);

        memset(out.contents, 0, out.length);
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        int without = 0, wrong = 0;
        std::string firstError;
        for (int i = 0; i < REQUESTS; ++i) {
            if (!a->pso[i]) {
                if (without++ == 0) firstError = a->error[i];
                continue;
            }
            [ce setComputePipelineState:a->pso[i]];
            [ce setBuffer:out offset:(NSUInteger)i * WORDS * sizeof(uint32_t) atIndex:0];
            [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(WORDS, 1, 1)];
        }
        [ce endEncoding];
        submitWait(cb, "parcompile");
        const uint32_t *got = (const uint32_t *)out.contents;
        for (int i = 0; i < REQUESTS; ++i) {
            bool same = true;
            for (uint32_t w = 0; w < WORDS; ++w) same = same && got[(uint32_t)i * WORDS + w] == expected(seed[i / COPIES], w);
            if (a->pso[i] && !same) ++wrong;
        }
        r.pass = without == 0 && wrong == 0;
        r.correctness.set("programs", JV::integer(PROGRAMS)).set("requests", JV::integer(REQUESTS))
            .set("without_pipeline", JV::integer(without)).set("wrong", JV::integer(wrong)).set("compile_ms", JV::num(ms))
            .set("first_error", firstError.empty() ? JV::null() : JV::str(firstError));
        r.verdict = fmtCount(without, REQUESTS) + " requests without a pipeline, " + fmtCount(wrong, REQUESTS) +
                    " pipelines compute something else; " + std::to_string((long)(ms + 0.5)) +
                    " ms from the first request to the last answer" + (firstError.empty() ? "" : "; " + firstError);
    }
};

struct ScanoutUbwc : Scenario {
    static constexpr int W = 3392, H = 2400, LAYERS = 4, NT = 3, NC = 3, NB = 2;
    static constexpr uint32_t kBGRA = 0x42475241u;  // 'BGRA'
    static constexpr const char *kTarget[NT] = {"compressed", "iosurface", "buffer"};
    static constexpr const char *kContent[NC] = {"flat", "desktop", "noise"};
    static constexpr const char *kBlend[NB] = {"ff", "fetch"};
    id<MTLLibrary> lib;
    id<MTLRenderPipelineState> pFF, pFetch;
    id<MTLTexture> tex[NT];
    MTLRenderPassDescriptor *rp[NT];
    IOSurfaceRef surf = nullptr;
    id<MTLBuffer> linBuf, readback;
    size_t linBpr = 0, iosBpr = 0;
    PassProbe probe;
    RGBA clear = {mid8(20), mid8(40), mid8(60), 1.f};
    RGBA col[LAYERS] = {{mid8(200), mid8(30), mid8(90), 0.5f},
                        {mid8(10), mid8(220), mid8(140), 0.5f},
                        {mid8(128), mid8(64), mid8(250), 0.5f},
                        {mid8(77), mid8(180), mid8(5), 0.5f}};

    ~ScanoutUbwc() override {
        if (surf) CFRelease(surf);
    }
    const char *name() const override { return "scanoutubwc"; }
    bool onlyWhenNamed() const override { return true; }
    const char *desc() const override {
        return "3392x2400 BGRA8, one Clear+Store pass of 4 full-screen draws per frame; contents flat / desktop / "
               "noise, fixed-function and framebuffer-fetch blending; timed into a Private (UBWC) target, a linear "
               "IOSurface ('BGRA', WindowServer's screen-buffer kind) and a linear buffer-backed texture, two blocks "
               "per target; pass path of every content and empty frame from the plug-in's emitter counters; an empty "
               "frame per target (the same pass, clear only, no draws) is subtracted before the ratios (submit to "
               "completion, minus empty frame); SCANOUT-UBWC provisional worth= for this run, the final worth= from "
               "--scanout-compare: yes only when the desktop ratios compressed/"
               "iosurface of fixed-function AND framebuffer fetch are both <= 0.5 in system memory "
               "(NATIVE_METAL_FORCE_SYSMEM=1), otherwise no or not measured; runs only with --only scanoutubwc";
    }
    id<MTLRenderPipelineState> pipeline(Ctx &c, const char *fs, bool fixedBlend) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.label = @(fs);
        d.vertexFunction = [lib newFunctionWithName:@"scan_tri_vs"];
        d.fragmentFunction = [lib newFunctionWithName:@(fs)];
        if (!d.vertexFunction || !d.fragmentFunction) fail(std::string("missing scanoutubwc shader ") + fs);
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        if (fixedBlend) {
            MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[0];
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            ca.sourceAlphaBlendFactor = MTLBlendFactorZero;  // keep destination alpha
            ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
        }
        NSError *err = nil;
        id<MTLRenderPipelineState> p = [c.dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) fail(std::string("scanoutubwc pipeline ") + fs, err);
        return p;
    }
    void setup(Ctx &c) override {
        NSError *err = nil;
        lib = [c.dev newLibraryWithSource:@(kScanSource) options:[MTLCompileOptions new] error:&err];
        if (!lib) fail("scanoutubwc shader compile", err);
        pFF = pipeline(c, "scan_ff_fs", true);
        pFetch = pipeline(c, "scan_fetch_fs", false);
        tex[0] = makeTexture(c, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageRenderTarget);
        iosBpr = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, (size_t)W * 4);
        NSDictionary *props = @{
            (__bridge NSString *)kIOSurfaceWidth : @(W),
            (__bridge NSString *)kIOSurfaceHeight : @(H),
            (__bridge NSString *)kIOSurfaceBytesPerElement : @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow : @(iosBpr),
            (__bridge NSString *)kIOSurfaceAllocSize : @(iosBpr * (size_t)H),
            (__bridge NSString *)kIOSurfacePixelFormat : @(kBGRA),
        };
        surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!surf) fail("IOSurfaceCreate 3392x2400 BGRA");
        iosBpr = IOSurfaceGetBytesPerRow(surf);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:W height:H mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        tex[1] = [c.dev newTextureWithDescriptor:td iosurface:surf plane:0];
        if (!tex[1]) fail("newTextureWithDescriptor:iosurface:plane:0 returned nil");
        linBpr = alignUp((size_t)W * 4, linearAlignment(c));
        linBuf = makeBuffer(c, linBpr * H);
        tex[2] = makeLinearTexture(linBuf, W, H, 0, linBpr);
        readback = makeBuffer(c, (size_t)W * H * 4);
        for (int t = 0; t < NT; ++t) rp[t] = colorPass(tex[t], MTLLoadActionClear, MTLStoreActionStore, clear);
        probe.init();
    }
    ScanParams params(int content, int layer) const {
        ScanParams p;
        p.color[0] = col[layer].r; p.color[1] = col[layer].g; p.color[2] = col[layer].b; p.color[3] = col[layer].a;
        p.mode = (uint32_t)content; p.layer = (uint32_t)layer; p.width = W; p.height = H;
        return p;
    }
    void encode(id<MTLCommandBuffer> cb, int t, int content, int blend) {
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp[t]];
        [e setRenderPipelineState:blend == 0 ? pFF : pFetch];
        for (int k = 0; k < LAYERS; ++k) {
            ScanParams p = params(content, k);
            [e setFragmentBytes:&p length:sizeof p atIndex:0];
            drawFullScreen(e);
        }
        [e endEncoding];
    }
    // The empty frame: the same pass (Clear + Store into target t), no draws.
    void encodeEmpty(id<MTLCommandBuffer> cb, int t) {
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp[t]];
        [e endEncoding];
    }
    static std::string ms3(double v) {
        if (!std::isfinite(v)) return "-";
        char b[32];
        snprintf(b, sizeof b, "%.3f", v);
        return b;
    }
    static std::vector<double> gpuMs(const std::vector<Sample> &v) {
        std::vector<double> g;
        for (const Sample &s : v) g.push_back(s.gpuMs);
        return g;
    }
    // One untimed frame: which memory the pass ran in, and whether it was begun with a UBWC target.
    std::string probePath(Ctx &c, const EncodeFn &enc, long long &ubwcPasses) {
        ubwcPasses = -1;
        NmPassEmitStats a{}, b{};
        uint64_t ua = 0, ub = 0;
        if (probe.getPass) probe.getPass(&a);
        if (probe.getUbwc) ua = probe.getUbwc();
        id<MTLCommandBuffer> cb = [c.q commandBuffer];
        enc(cb);
        submitWait(cb, "scanoutubwc path probe");
        if (probe.getUbwc) { ub = probe.getUbwc(); ubwcPasses = (long long)(ub - ua); }
        if (!probe.getPass) return "path unknown";
        probe.getPass(&b);
        const uint64_t dg = b.gmem_emitted - a.gmem_emitted, ds = b.sysmem_emitted - a.sysmem_emitted;
        if (dg && !ds) return "tile (GMEM)";
        if (ds && !dg) return "system memory";
        if (ds && dg) return "mixed";
        return "path unknown";
    }
    // Pixel at (x, y) of target t after its last frame; compressed comes from `readback` (tight rows).
    const uint8_t *pixelRow(int t, int y) const {
        if (t == 0) return (const uint8_t *)readback.contents + (size_t)y * W * 4;
        if (t == 1) return (const uint8_t *)IOSurfaceGetBaseAddress(surf) + (size_t)y * iosBpr;
        return (const uint8_t *)linBuf.contents + (size_t)y * linBpr;
    }
    // Two blocks per target in the order compressed, iosurface, buffer, buffer, iosurface, compressed.
    struct Timed {
        std::vector<Sample> s[NT];
        double block[NT][2];
        double time[NT];     // mean of the two block medians
        bool stable[NT];     // the two blocks agree within 10 %
        bool quiet[NT] = {true, true, true};   // p75 - p25 of each block within 10 % of its median
    };
    Timed timeBlocks(Ctx &c, const Config &half, const std::function<void(id<MTLCommandBuffer>, int)> &enc) {
        Timed tm;
        static constexpr int kOrder[2 * NT] = {0, 1, 2, 2, 1, 0};
        int k[NT] = {0, 0, 0};
        for (int t : kOrder) {
            std::vector<Sample> part = runTimed(c, half, [&](id<MTLCommandBuffer> cb) { enc(cb, t); });
            const Stats bs = computeStats(gpuMs(part));
            tm.block[t][k[t]++] = bs.p50;
            tm.quiet[t] = tm.quiet[t] && scanBlockQuiet(bs.p25, bs.p50, bs.p75);
            tm.s[t].insert(tm.s[t].end(), part.begin(), part.end());
        }
        for (int t = 0; t < NT; ++t) {
            tm.time[t] = scanBlockTime(tm.block[t][0], tm.block[t][1]);
            tm.stable[t] = scanBlocksAgree(tm.block[t][0], tm.block[t][1]);
        }
        return tm;
    }
    static JV blocksJson(const Timed &tm, int t) {
        return JV::array().push(JV::num(tm.block[t][0])).push(JV::num(tm.block[t][1]));
    }
    void run(Ctx &c, const Config &cfg, Result &r) override {
        r.timed = true;
        Config half = cfg;
        half.iters = std::max(1, (cfg.iters + 1) / 2);
        const char *envUbwc = getenv("NATIVE_METAL_DISABLE_UBWC");
        const char *envSys = getenv("NATIVE_METAL_FORCE_SYSMEM");
        fprintf(stderr, "scanoutubwc: NATIVE_METAL_DISABLE_UBWC=%s, NATIVE_METAL_FORCE_SYSMEM=%s, emitter counters %s, "
                        "iosurface bpr %zu, buffer bpr %zu\n",
                envUbwc ? envUbwc : "<unset>", envSys ? envSys : "<unset>",
                probe.getPass ? "found" : "not found (path unknown)", iosBpr, linBpr);
        if (!envSys || strcmp(envSys, "1") != 0)
            fprintf(stderr, "scanoutubwc: NATIVE_METAL_FORCE_SYSMEM is not 1: frames may run in tile memory, which "
                            "WindowServer does not use; the verdict will be 'not measured'\n");
        int flatExp[4];
        clearToBytes(clear, flatExp);
        for (const RGBA &k : col) {
            flatExp[0] = blendHalf(flatExp[0], k.r); flatExp[1] = blendHalf(flatExp[1], k.g);
            flatExp[2] = blendHalf(flatExp[2], k.b);
        }
        // gpu_ms is submit to completion, not true GPU time: it carries the fixed cost of a frame (submission, the
        // pass's clear and store, completion). Each target's empty frame (same pass, clear only, no draws) is timed
        // first, in two blocks like the contents, and its time is subtracted from each content's time before the
        // ratios. Labelled "submit to completion, minus empty frame".
        static constexpr const char *kNetLabel = "submit to completion, minus empty frame";
        const Timed empty = timeBlocks(c, half, [&](id<MTLCommandBuffer> cb, int t) { encodeEmpty(cb, t); });
        std::string emptyPath[NT];
        long long emptyUbwc[NT];
        for (int t = 0; t < NT; ++t) {
            emptyPath[t] = probePath(c, [&](id<MTLCommandBuffer> cb) { encodeEmpty(cb, t); }, emptyUbwc[t]);
            const Stats es = computeStats(gpuMs(empty.s[t]));
            fprintf(stderr,
                    "scanoutubwc empty frame    %-10s submit to completion %s ms (blocks %s / %s%s), p95 %s n=%zu  "
                    "%s%s\n",
                    kTarget[t], ms3(empty.time[t]).c_str(), ms3(empty.block[t][0]).c_str(),
                    ms3(empty.block[t][1]).c_str(), empty.stable[t] ? "" : ", differ by more than 10 %",
                    ms3(es.p95).c_str(), es.n, emptyPath[t].c_str(),
                    emptyUbwc[t] < 0 ? "" : (std::string(", ubwc passes ") + std::to_string(emptyUbwc[t])).c_str());
        }
        bool allOk = true;
        ScanRunFacts facts;
        facts.present = true;
        facts.envDisableUbwc = envUbwc ? envUbwc : "";
        facts.envForceSysmem = envSys ? envSys : "";
        for (int t = 0; t < 2; ++t) facts.emptyPath[t] = emptyPath[t];
        bool stableUsed = empty.stable[0] && empty.stable[1];
        bool quietUsed = true;   // desktop content blocks only
        JV combos = JV::array();
        JV flatKeys = JV::object();
        for (int content = 0; content < NC; ++content) {
            for (int blend = 0; blend < NB; ++blend) {
                const Timed tm =
                    timeBlocks(c, half, [&](id<MTLCommandBuffer> cb, int t) { encode(cb, t, content, blend); });
                std::string path[NT];
                long long ubwcPasses[NT];
                for (int t = 0; t < NT; ++t)
                    path[t] = probePath(c, [&](id<MTLCommandBuffer> cb) { encode(cb, t, content, blend); },
                                        ubwcPasses[t]);
                // All targets hold this combination's probe frame now.
                id<MTLCommandBuffer> cb = [c.q commandBuffer];
                blitTextureToBuffer(cb, tex[0], MTLOriginMake(0, 0, 0), MTLSizeMake(W, H, 1), readback, 0,
                                    (size_t)W * 4);
                submitWait(cb, "scanoutubwc readback");
                IOSurfaceLock(surf, kIOSurfaceLockReadOnly, nullptr);
                Cmp flatCmp[NT];
                long long differ[NT] = {0, 0, 0};
                int maxDiff[NT] = {0, 0, 0};
                for (int y = 0; y < H; ++y) {
                    const uint8_t *row[NT] = {pixelRow(0, y), pixelRow(1, y), pixelRow(2, y)};
                    for (int x = 0; x < W; ++x) {
                        int g[NT][4];
                        for (int t = 0; t < NT; ++t) loadBGRA(row[t] + x * 4, g[t]);
                        if (content == 0)
                            for (int t = 0; t < NT; ++t) flatCmp[t].add(g[t], flatExp, 2);
                        for (int t = 1; t < NT; ++t) {
                            int e = 0;
                            for (int ch = 0; ch < 4; ++ch) e = std::max(e, std::abs(g[t][ch] - g[0][ch]));
                            if (e) ++differ[t];
                            maxDiff[t] = std::max(maxDiff[t], e);
                        }
                    }
                }
                IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, nullptr);
                bool ok = differ[1] == 0 && differ[2] == 0;
                if (content == 0) ok = ok && flatCmp[0].wrong == 0 && flatCmp[1].wrong == 0 && flatCmp[2].wrong == 0;
                allOk = allOk && ok;

                Stats st[NT];
                for (int t = 0; t < NT; ++t) st[t] = computeStats(gpuMs(tm.s[t]));
                // content time minus the target's empty-frame time; NaN when either is missing or the rest is <= 0
                double net[NT];
                for (int t = 0; t < NT; ++t) {
                    const double d = tm.time[t] - empty.time[t];
                    net[t] = (std::isfinite(d) && d > 0) ? d : NAN;
                }
                auto ratio = [&](int t) {
                    return (std::isfinite(net[0]) && std::isfinite(net[t])) ? net[0] / net[t] : NAN;
                };
                const double rIos = ratio(1), rBuf = ratio(2);
                const bool known = path[0] != "path unknown" && path[1] != "path unknown";
                const std::string comparable = !known ? "unknown" : (path[0] == path[1] ? "yes" : "no");
                const std::string tag = std::string(kContent[content]) + "/" + kBlend[blend];
                for (int t = 0; t < NT; ++t)
                    fprintf(stderr,
                            "scanoutubwc %-14s %-10s %s: %s (blocks %s / %s ms%s%s, p95 %s n=%zu, empty frame %s)  "
                            "%s%s\n",
                            tag.c_str(), kTarget[t], kNetLabel, ms3(net[t]).c_str(), ms3(tm.block[t][0]).c_str(),
                            ms3(tm.block[t][1]).c_str(), tm.stable[t] ? "" : ", differ by more than 10 %",
                            tm.quiet[t] ? "" : ", a block spreads more than 10 %",
                            ms3(st[t].p95).c_str(), st[t].n, ms3(empty.time[t]).c_str(), path[t].c_str(),
                            ubwcPasses[t] < 0 ? ""
                                              : (std::string(", ubwc passes ") + std::to_string(ubwcPasses[t])).c_str());
                fprintf(stderr, "scanoutubwc %-14s ratio (%s) compressed/iosurface %s, compressed/buffer %s, same "
                                "path: %s\n",
                        tag.c_str(), kNetLabel, ms3(rIos).c_str(), ms3(rBuf).c_str(), comparable.c_str());
                if (content == 1) {
                    facts.ratio[blend] = rIos;
                    for (int t = 0; t < 2; ++t) {
                        facts.path[blend][t] = path[t];
                        facts.ubwcPasses[blend][t] = ubwcPasses[t];
                    }
                    stableUsed = stableUsed && tm.stable[0] && tm.stable[1];
                    quietUsed = quietUsed && tm.quiet[0] && tm.quiet[1];
                }

                JV j = JV::object();
                j.set("content", JV::str(kContent[content])).set("blend", JV::str(kBlend[blend]));
                for (int t = 0; t < NT; ++t) {
                    JV tj = JV::object();
                    JV samples = JV::array();
                    for (const Sample &x : tm.s[t]) samples.push(JV::num(x.gpuMs));
                    tj.set("gpu_ms", statsJson(st[t])).set("block_medians_ms", blocksJson(tm, t))
                        .set("blocks_agree", JV::boolean(tm.stable[t])).set("blocks_quiet", JV::boolean(tm.quiet[t]))
                        .set("time_ms", JV::num(tm.time[t]))
                        .set("empty_frame_time_ms", JV::num(empty.time[t]))
                        .set("time_minus_empty_frame_ms", JV::num(net[t])).set("path", JV::str(path[t]))
                        .set("ubwc_passes_in_probe", ubwcPasses[t] < 0 ? JV::null() : JV::integer(ubwcPasses[t]))
                        .set("samples_gpu_ms", samples);
                    if (t > 0)
                        tj.set("pixels_differing_from_compressed", JV::integer(differ[t]))
                            .set("max_abs_diff_from_compressed", JV::integer(maxDiff[t]));
                    if (content == 0) tj.set("flat_wrong_pixels", JV::integer(flatCmp[t].wrong));
                    j.set(kTarget[t], tj);
                }
                j.set("ratio_basis", JV::str(kNetLabel)).set("ratio_compressed_over_iosurface", JV::num(rIos))
                    .set("ratio_compressed_over_buffer", JV::num(rBuf)).set("same_path", JV::str(comparable))
                    .set("ok", JV::boolean(ok));
                combos.push(j);
                const std::string fk = std::string("scanout_") + kContent[content] + "_" + kBlend[blend] + "_";
                flatKeys.set(fk + "compressed_time_ms", JV::num(tm.time[0]))
                    .set(fk + "iosurface_time_ms", JV::num(tm.time[1]))
                    .set(fk + "compressed_minus_empty_ms", JV::num(net[0]))
                    .set(fk + "iosurface_minus_empty_ms", JV::num(net[1])).set(fk + "ratio", JV::num(rIos))
                    .set(fk + "compressed_path", JV::str(path[0])).set(fk + "iosurface_path", JV::str(path[1]))
                    .set(fk + "compressed_ubwc_passes", ubwcPasses[0] < 0 ? JV::null() : JV::integer(ubwcPasses[0]))
                    .set(fk + "iosurface_ubwc_passes", ubwcPasses[1] < 0 ? JV::null() : JV::integer(ubwcPasses[1]))
                    .set(fk + "blocks_agree", JV::boolean(tm.stable[0] && tm.stable[1]));
                if (content == 1) r.samples.insert(r.samples.end(), tm.s[0].begin(), tm.s[0].end());
            }
        }
        facts.imagesAgree = allOk;
        facts.blocksStable = stableUsed;
        facts.blocksQuiet = quietUsed;
        std::string why;
        const ScanVerdict v = scanVerdict(facts, nullptr, why);
        std::string line = std::string("SCANOUT-UBWC provisional worth=") + scanVerdictText(v) + " ratios ff " +
                           ms3(facts.ratio[0]) + " fetch " + ms3(facts.ratio[1]) +
                           " (single run; desktop, compressed/iosurface, " + kNetLabel +
                           ", block medians; writing the target only, not a whole frame)" +
                           (v == SCAN_VERDICT_NOT_MEASURED ? ": " + why : std::string()) +
                           "; with a NATIVE_METAL_DISABLE_UBWC=1 run: --scanout-compare";
        fprintf(stderr, "%s\n", line.c_str());
        r.pass = allOk;
        for (int t = 0; t < NT; ++t) {
            flatKeys.set(std::string("scanout_empty_frame_") + kTarget[t] + "_time_ms", JV::num(empty.time[t]))
                .set(std::string("scanout_empty_frame_") + kTarget[t] + "_path", JV::str(emptyPath[t]))
                .set(std::string("scanout_empty_frame_") + kTarget[t] + "_ubwc_passes",
                     emptyUbwc[t] < 0 ? JV::null() : JV::integer(emptyUbwc[t]))
                .set(std::string("scanout_empty_frame_") + kTarget[t] + "_blocks_agree", JV::boolean(empty.stable[t]));
        }
        flatKeys.set("scanout_ratio_basis", JV::str(kNetLabel));
        flatKeys.set("scanout_env_NATIVE_METAL_DISABLE_UBWC", envUbwc ? JV::str(envUbwc) : JV::null())
            .set("scanout_env_NATIVE_METAL_FORCE_SYSMEM", envSys ? JV::str(envSys) : JV::null())
            .set("scanout_images_agree", JV::boolean(allOk)).set("scanout_blocks_stable", JV::boolean(stableUsed))
            .set("scanout_blocks_quiet", JV::boolean(quietUsed))
            .set("scanout_verdict", JV::str(scanVerdictText(v))).set("scanout_verdict_why", JV::str(why));
        r.correctness.set("width", JV::integer(W)).set("height", JV::integer(H)).set("layers", JV::integer(LAYERS))
            .set("iosurface_bytes_per_row", JV::integer((long long)iosBpr))
            .set("buffer_bytes_per_row", JV::integer((long long)linBpr))
            .set("emitter_counters", JV::boolean(probe.getPass != nullptr))
            .set("order", JV::str("per content and blend, and for the empty frames: compressed, iosurface, buffer, "
                                  "buffer, iosurface, compressed (iters/2 each, two blocks per target)"))
            .set("timing_table_shows", JV::str("compressed target, desktop content, both blends"))
            .set("timing", JV::str("gpu_ms is submit to completion, not true GPU time; a target's time is the mean "
                                   "of its two block medians; ratios use each content's time minus the target's "
                                   "empty-frame time (submit to completion, minus empty frame)"))
            .set("compare", flatKeys).set("combinations", combos);
        r.verdict = line + (allOk ? ", images agree" : ", IMAGE MISMATCH (see correctness.combinations)");
    }
};

// --scanout-compare PLAIN.json NOUBWC.json: the scene run twice, plain and with NATIVE_METAL_DISABLE_UBWC=1 (both
// with NATIVE_METAL_FORCE_SYSMEM=1). The verdict comes from scanout_verdict.h with the facts of both runs: the plain
// run's ratios decide, the second run must show no compression and its own ratios within 0.9 to 1.1.
bool scanReadFile(const char *path, std::string &out) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    fclose(f);
    return true;
}
// The compare keys are unique in the document ("scanout_..."), so a plain search finds them.
bool scanJsonValue(const std::string &doc, const std::string &key, std::string &raw) {
    const std::string k = "\"" + key + "\": ";
    size_t p = doc.find(k);
    if (p == std::string::npos) return false;
    p += k.size();
    size_t e = doc.find_first_of(",\n}", p);
    raw = doc.substr(p, e == std::string::npos ? std::string::npos : e - p);
    return true;
}
bool scanJsonNumber(const std::string &doc, const std::string &key, double &v) {
    std::string raw;
    if (!scanJsonValue(doc, key, raw) || raw == "null") return false;
    char *end = nullptr;
    v = strtod(raw.c_str(), &end);
    return end != raw.c_str();
}
std::string scanJsonText(const std::string &doc, const std::string &key) {
    std::string raw;
    if (!scanJsonValue(doc, key, raw)) return "?";
    if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') return raw.substr(1, raw.size() - 2);
    return raw;
}
// The facts of one run from its JSON ("scanout_..." keys); present only when both desktop ratio keys are there.
ScanRunFacts scanFactsFromJson(const std::string &doc) {
    ScanRunFacts f;
    std::string raw;
    f.present = scanJsonValue(doc, "scanout_desktop_ff_ratio", raw) && scanJsonValue(doc, "scanout_desktop_fetch_ratio", raw);
    auto text = [&](const std::string &k) {
        const std::string v = scanJsonText(doc, k);
        return (v == "null" || v == "?") ? std::string() : v;
    };
    f.envDisableUbwc = text("scanout_env_NATIVE_METAL_DISABLE_UBWC");
    f.envForceSysmem = text("scanout_env_NATIVE_METAL_FORCE_SYSMEM");
    static const char *const kB[2] = {"ff", "fetch"};
    static const char *const kT[2] = {"compressed", "iosurface"};
    for (int b = 0; b < 2; ++b) {
        const std::string pre = std::string("scanout_desktop_") + kB[b] + "_";
        double v = NAN;
        if (scanJsonNumber(doc, pre + "ratio", v)) f.ratio[b] = v;
        for (int t = 0; t < 2; ++t) {
            f.path[b][t] = text(pre + kT[t] + "_path");
            double n = NAN;
            if (scanJsonNumber(doc, pre + kT[t] + "_ubwc_passes", n)) f.ubwcPasses[b][t] = (long long)n;
        }
    }
    for (int t = 0; t < 2; ++t) f.emptyPath[t] = text(std::string("scanout_empty_frame_") + kT[t] + "_path");
    f.imagesAgree = text("scanout_images_agree") == "true";
    f.blocksStable = text("scanout_blocks_stable") == "true";
    f.blocksQuiet = text("scanout_blocks_quiet") == "true";
    return f;
}
void scanPrintFacts(const char *label, const char *path, const ScanRunFacts &f) {
    fprintf(stderr,
            "%s %s: NATIVE_METAL_DISABLE_UBWC=%s NATIVE_METAL_FORCE_SYSMEM=%s; desktop ratios ff %s fetch %s; ubwc "
            "passes compressed/iosurface ff %lld/%lld fetch %lld/%lld; paths ff %s / %s, fetch %s / %s, empty %s / %s; "
            "pictures %s; blocks %s, %s\n",
            label, path, f.envDisableUbwc.empty() ? "<unset>" : f.envDisableUbwc.c_str(),
            f.envForceSysmem.empty() ? "<unset>" : f.envForceSysmem.c_str(), ScanoutUbwc::ms3(f.ratio[0]).c_str(),
            ScanoutUbwc::ms3(f.ratio[1]).c_str(), f.ubwcPasses[0][0], f.ubwcPasses[0][1], f.ubwcPasses[1][0],
            f.ubwcPasses[1][1], f.path[0][0].c_str(), f.path[0][1].c_str(), f.path[1][0].c_str(),
            f.path[1][1].c_str(), f.emptyPath[0].c_str(), f.emptyPath[1].c_str(),
            f.imagesAgree ? "agree" : "differ", f.blocksStable ? "agree" : "differ",
            f.blocksQuiet ? "quiet" : "a content block spreads more than 10 %");
}
int scanoutCompare(const char *plainPath, const char *noUbwcPath) {
    std::string a, b;
    if (!scanReadFile(plainPath, a)) { fprintf(stderr, "scanout-compare: cannot read %s\n", plainPath); return 1; }
    if (!scanReadFile(noUbwcPath, b)) { fprintf(stderr, "scanout-compare: cannot read %s\n", noUbwcPath); return 1; }
    const ScanRunFacts fa = scanFactsFromJson(a), fb = scanFactsFromJson(b);
    scanPrintFacts("plain  ", plainPath, fa);
    scanPrintFacts("no-UBWC", noUbwcPath, fb);
    std::string why;
    const ScanVerdict v = scanVerdict(fa, &fb, why);
    printf("SCANOUT-UBWC worth=%s ratios ff %s fetch %s (plain run against a NATIVE_METAL_DISABLE_UBWC=1 run; desktop, "
           "compressed/iosurface, submit to completion minus empty frame, block medians; writing the target only, not "
           "a whole frame)%s%s\n",
           scanVerdictText(v), ScanoutUbwc::ms3(fa.ratio[0]).c_str(), ScanoutUbwc::ms3(fa.ratio[1]).c_str(),
           v == SCAN_VERDICT_NOT_MEASURED ? ": " : "", v == SCAN_VERDICT_NOT_MEASURED ? why.c_str() : "");
    return 0;
}

// ============================================================================
// Output
// ============================================================================

JV resultJson(const Result &r) {
    JV j = JV::object();
    j.set("name", JV::str(r.name)).set("description", JV::str(r.desc)).set("timed", JV::boolean(r.timed));
    if (r.timed) {
        std::vector<double> g, w, e;
        size_t positive = 0, nulls = 0;
        JV sg = JV::array(), sw = JV::array(), se = JV::array();
        for (const Sample &s : r.samples) {
            g.push_back(s.gpuMs); w.push_back(s.wallMs); e.push_back(s.encodeMs);
            if (std::isnan(s.gpuMs)) ++nulls;
            else if (s.gpuMs > 0) ++positive;
            sg.push(JV::num(s.gpuMs)); sw.push(JV::num(s.wallMs)); se.push(JV::num(s.encodeMs));
        }
        size_t n = r.samples.size();
        j.set("n", JV::integer((long long)n)).set("gpu_ms", statsJson(computeStats(g)))
         .set("wall_ms", statsJson(computeStats(w))).set("encode_ms", statsJson(computeStats(e)))
         .set("gpu_ms_positive_fraction", n ? JV::num((double)positive / (double)n) : JV::null())
         .set("gpu_ms_null_samples", JV::integer((long long)nulls))
         .set("samples", JV::object().set("gpu_ms", sg).set("wall_ms", sw).set("encode_ms", se));
    }
    j.set("pass", JV::boolean(r.pass)).set("error", r.error.empty() ? JV::null() : JV::str(r.error))
     .set("correctness", r.correctness);
    return j;
}

std::string fmtMs(double v) {
    char b[32];
    if (!std::isfinite(v)) return "-";
    snprintf(b, sizeof b, "%.3f", v);
    return b;
}

void printSummary(const std::vector<Result> &results) {
    fprintf(stderr, "\n%-24s %-26s %-26s %-9s %s\n", "timed scenario", "gpu_ms p50/p95/p99", "wall_ms p50/p95/p99",
            "enc p50", "gpu>0");
    for (const Result &r : results) {
        if (!r.timed) continue;
        std::vector<double> g, w, e;
        size_t positive = 0;
        for (const Sample &s : r.samples) {
            g.push_back(s.gpuMs); w.push_back(s.wallMs); e.push_back(s.encodeMs);
            if (s.gpuMs > 0) ++positive;
        }
        Stats sg = computeStats(g), sw = computeStats(w), se = computeStats(e);
        std::string gs = fmtMs(sg.p50) + "/" + fmtMs(sg.p95) + "/" + fmtMs(sg.p99);
        std::string ws = fmtMs(sw.p50) + "/" + fmtMs(sw.p95) + "/" + fmtMs(sw.p99);
        fprintf(stderr, "%-24s %-26s %-26s %-9s %zu/%zu\n", r.name.c_str(), gs.c_str(), ws.c_str(),
                fmtMs(se.p50).c_str(), positive, r.samples.size());
    }
    fprintf(stderr, "\n%-24s %-6s %s\n", "correctness", "result", "detail");
    for (const Result &r : results) {
        const char *res = !r.error.empty() ? "ERROR" : (r.pass ? "PASS" : "FAIL");
        fprintf(stderr, "%-24s %-6s %s\n", r.name.c_str(), res, r.error.empty() ? r.verdict.c_str() : r.error.c_str());
    }
}

void usage(FILE *f) {
    fprintf(f,
            "usage: nm-gpubench [--iters N] [--warmup N] [--only name[,name...]] [--json out.json]\n"
            "       nm-gpubench --scanout-compare PLAIN.json NOUBWC.json\n"
            "  --iters N    timed iterations per timed scenario (default 60)\n"
            "  --warmup N   untimed warmup iterations (default 5)\n"
            "  --only LIST  comma-separated scenario names\n"
            "  --json PATH  write the JSON document to PATH instead of stdout\n"
            "  --mip-frames N  mipcheck also times N frames sampling its texture (default 0: correctness only);\n"
            "               the timings are valid only with the default (NM_A840_UBWC_MIP unset or 0)\n"
            "  --scanout-compare PLAIN.json NOUBWC.json  scanoutubwc verdict from two runs, the second with\n"
            "               NATIVE_METAL_DISABLE_UBWC=1, both with NATIVE_METAL_FORCE_SYSMEM=1 (no Metal device needed)\n"
            "scenarios: pass_fusion_plain_1k fetch_blend_heavy blur_chain_offscreen pass_fusion_matrix\n"
            "           optc_boundary_sentinel optc_rt_sentinel fetch_blend_order mipcheck depthholes\n"
            "           bccopy\n"
            "           parcompile (only when --only names it)\n"
            "           scanoutubwc (only when --only names it)\n"
            "Human summary goes to stderr. Exit status: 0 all pass, 1 a check failed/errored, 2 usage, 3 no device.\n");
}

bool parseInt(const char *s, int &out) {
    char *end = nullptr;
    long v = strtol(s, &end, 10);
    if (!s[0] || *end || v < 0 || v > 1000000) return false;
    out = (int)v;
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        initClock();
        Config cfg;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> const char * {
                if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); usage(stderr); exit(2); }
                return argv[++i];
            };
            if (a == "--iters") { if (!parseInt(next(), cfg.iters) || cfg.iters < 1) { usage(stderr); return 2; } }
            else if (a == "--warmup") { if (!parseInt(next(), cfg.warmup)) { usage(stderr); return 2; } }
            else if (a == "--mip-frames") { if (!parseInt(next(), cfg.mipFrames)) { usage(stderr); return 2; } }
            else if (a == "--only") {
                std::string list = next();
                size_t pos = 0;
                while (pos <= list.size()) {
                    size_t comma = list.find(',', pos);
                    if (comma == std::string::npos) comma = list.size();
                    if (comma > pos) cfg.only.push_back(list.substr(pos, comma - pos));
                    pos = comma + 1;
                }
            } else if (a == "--json") cfg.jsonPath = next();
            else if (a == "--scanout-compare") {
                const char *plain = next();
                const char *noUbwc = next();
                return scanoutCompare(plain, noUbwc);
            }
            else if (a == "-h" || a == "--help") { usage(stdout); return 0; }
            else { fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(stderr); return 2; }
        }

        std::vector<std::unique_ptr<Scenario>> all;
        all.emplace_back(new PassFusionPlain1k);
        all.emplace_back(new FetchBlendHeavy);
        all.emplace_back(new BlurChainOffscreen);
        all.emplace_back(new PassFusionMatrix);
        all.emplace_back(new OptcSentinel(false));
        all.emplace_back(new OptcSentinel(true));
        all.emplace_back(new FetchBlendOrder);
        all.emplace_back(new MipCheck);
        all.emplace_back(new DepthHoles);
        all.emplace_back(new BcCopy);
        all.emplace_back(new ParCompile);
        all.emplace_back(new ScanoutUbwc);
        for (const std::string &n : cfg.only) {
            bool known = std::any_of(all.begin(), all.end(), [&](const auto &s) { return n == s->name(); });
            if (!known) { fprintf(stderr, "unknown scenario %s\n", n.c_str()); usage(stderr); return 2; }
        }
        std::vector<Scenario *> selected;
        for (auto &s : all)
            if (cfg.only.empty() ? !s->onlyWhenNamed()
                                 : std::find(cfg.only.begin(), cfg.only.end(), s->name()) != cfg.only.end())
                selected.push_back(s.get());

        Ctx ctx;
        try {
            initContext(ctx);
        } catch (const std::exception &e) {
            fprintf(stderr, "nm-gpubench: %s\n", e.what());
            return 3;
        }
        const char *ts = getenv("NM_GPU_TIMESTAMPS");
        std::string os = nsstr([[NSProcessInfo processInfo] operatingSystemVersionString]);
        std::string devName = nsstr(ctx.dev.name);
        fprintf(stderr, "nm-gpubench\n  device            : %s\n  os                : %s\n"
                        "  NM_GPU_TIMESTAMPS : %s\n  iters=%d warmup=%d\n",
                devName.c_str(), os.c_str(), ts ? ts : "<unset>", cfg.iters, cfg.warmup);

        // Setup phase: every GPU object of every selected scenario, before any timed loop.
        std::vector<Result> results(selected.size());
        for (size_t i = 0; i < selected.size(); ++i) {
            results[i].name = selected[i]->name();
            results[i].desc = selected[i]->desc();
            try {
                selected[i]->setup(ctx);
            } catch (const std::exception &e) {
                results[i].error = std::string("setup: ") + e.what();
            }
        }
        // Run phase.
        for (size_t i = 0; i < selected.size(); ++i) {
            Result &r = results[i];
            if (!r.error.empty()) continue;
            fprintf(stderr, "running %s ...\n", r.name.c_str());
            @autoreleasepool {
                try {
                    selected[i]->run(ctx, cfg, r);
                    r.ran = true;
                } catch (const std::exception &e) {
                    r.error = e.what();
                    r.pass = false;
                }
            }
        }
        printSummary(results);

        bool allPass = std::all_of(results.begin(), results.end(),
                                   [](const Result &r) { return r.error.empty() && r.pass; });
        JV doc = JV::object();
        JV only = JV::array();
        for (const std::string &n : cfg.only) only.push(JV::str(n));
        doc.set("tool", JV::str("nm-gpubench")).set("schema_version", JV::integer(1))
           .set("device", JV::object().set("name", JV::str(devName))
                              .set("has_unified_memory", JV::boolean(ctx.dev.hasUnifiedMemory))
                              .set("min_linear_texture_alignment_bgra8",
                                   JV::integer((long long)[ctx.dev minimumLinearTextureAlignmentForPixelFormat:
                                                                           MTLPixelFormatBGRA8Unorm])))
           .set("os", JV::str(os))
           .set("env", JV::object().set("NM_GPU_TIMESTAMPS", ts ? JV::str(ts) : JV::null()))
           .set("config", JV::object().set("iters", JV::integer(cfg.iters)).set("warmup", JV::integer(cfg.warmup))
                              .set("mip_frames", JV::integer(cfg.mipFrames))
                              .set("only", only).set("percentiles", JV::str("nearest-rank over all samples")))
           .set("all_pass", JV::boolean(allPass));
        JV list = JV::array();
        for (const Result &r : results) list.push(resultJson(r));
        doc.set("scenarios", list);
        std::string text;
        doc.write(text, 0);
        text += '\n';
        if (cfg.jsonPath.empty()) {
            fwrite(text.data(), 1, text.size(), stdout);
        } else {
            FILE *f = fopen(cfg.jsonPath.c_str(), "w");
            if (!f || fwrite(text.data(), 1, text.size(), f) != text.size() || fclose(f) != 0) {
                fprintf(stderr, "nm-gpubench: cannot write %s\n", cfg.jsonPath.c_str());
                return 1;
            }
            fprintf(stderr, "\nJSON written to %s\n", cfg.jsonPath.c_str());
        }
        fprintf(stderr, "\noverall: %s\n", allPass ? "PASS" : "FAIL");
        return allPass ? 0 : 1;
    }
}
