// SPDX-License-Identifier: BSD-2-Clause-Patent
// nm-glcheck: the OpenCL cases. Expected values are computed beside the calls, by hand or by the C library of the processor.
#include "glcheck.h"

#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))

static cl_device_id gDevice;
static cl_context gContext;
static cl_command_queue gQueue;
static cl_program gBuilt;

static void good(cl_int e, const char *what) { if (e != CL_SUCCESS) fail("%s: OpenCL error %d", what, e); }

static void device(void) {
    cl_platform_id platform = NULL;
    cl_uint platforms = 0, devices = 0;
    cl_int e = clGetPlatformIDs(1, &platform, &platforms);
    if (e != CL_SUCCESS || platforms == 0) skip("no OpenCL platform (error %d)", e);
    e = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &gDevice, &devices);
    if (e != CL_SUCCESS || devices == 0) skip("no OpenCL device (error %d, %u devices)", e, devices);
    gContext = clCreateContext(NULL, 1, &gDevice, NULL, NULL, &e);
    good(e, "clCreateContext");
    gQueue = clCreateCommandQueue(gContext, gDevice, CL_QUEUE_PROFILING_ENABLE, &e);
    good(e, "clCreateCommandQueue");
}
static cl_kernel kernel(const char *text, const char *name) {
    cl_int e;
    gBuilt = clCreateProgramWithSource(gContext, 1, &text, NULL, &e);
    good(e, "clCreateProgramWithSource");
    e = clBuildProgram(gBuilt, 1, &gDevice, "", NULL, NULL);
    if (e != CL_SUCCESS) {
        char log[700] = "";
        clGetProgramBuildInfo(gBuilt, gDevice, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fail("clBuildProgram: error %d: %s", e, log);
    }
    const cl_kernel k = clCreateKernel(gBuilt, name, &e);
    good(e, "clCreateKernel");
    return k;
}
static cl_mem memory(cl_mem_flags flags, size_t bytes, void *data) {
    cl_int e;
    const cl_mem m = clCreateBuffer(gContext, flags | (data ? CL_MEM_COPY_HOST_PTR : 0), bytes, data, &e);
    good(e, "clCreateBuffer");
    return m;
}
static void arg(cl_kernel k, cl_uint i, size_t bytes, const void *v) { good(clSetKernelArg(k, i, bytes, v), "clSetKernelArg"); }
static void run(cl_kernel k, size_t global, size_t local) {
    good(clEnqueueNDRangeKernel(gQueue, k, 1, NULL, &global, local ? &local : NULL, 0, NULL, NULL), "clEnqueueNDRangeKernel");
}
static void get(cl_mem m, size_t bytes, void *to) { good(clEnqueueReadBuffer(gQueue, m, CL_TRUE, 0, bytes, to, 0, NULL, NULL), "clEnqueueReadBuffer"); }

static void devices(void) {
    device();
    char name[128] = "", version[128] = "", c[128] = "";
    cl_uint units = 0;
    cl_ulong bytes = 0;
    size_t group = 0;
    cl_device_type type = 0;
    good(clGetDeviceInfo(gDevice, CL_DEVICE_NAME, sizeof(name), name, NULL), "CL_DEVICE_NAME");
    clGetDeviceInfo(gDevice, CL_DEVICE_VERSION, sizeof(version), version, NULL);
    clGetDeviceInfo(gDevice, CL_DEVICE_OPENCL_C_VERSION, sizeof(c), c, NULL);
    clGetDeviceInfo(gDevice, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(units), &units, NULL);
    clGetDeviceInfo(gDevice, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(bytes), &bytes, NULL);
    clGetDeviceInfo(gDevice, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(group), &group, NULL);
    clGetDeviceInfo(gDevice, CL_DEVICE_TYPE, sizeof(type), &type, NULL);
    say("%s | %s | %s | %s | %u units, %llu MB, groups to %zu", name, type & CL_DEVICE_TYPE_GPU ? "GPU" : type & CL_DEVICE_TYPE_CPU ? "CPU" : "other", version, c, units,
        (unsigned long long)bytes >> 20, group);
}

static void copies(void) {
    enum { N = 4096 };
    static uint32_t in[N], out[N];
    device();
    for (uint32_t i = 0; i < N; ++i) in[i] = i * 2654435761u;
    const cl_mem a = memory(CL_MEM_READ_ONLY, sizeof(in), in), b = memory(CL_MEM_READ_WRITE, sizeof(in), NULL);
    good(clEnqueueCopyBuffer(gQueue, a, b, 0, 0, sizeof(in), 0, NULL, NULL), "clEnqueueCopyBuffer");
    get(b, sizeof(out), out);
    if (memcmp(in, out, sizeof(in)) != 0) fail("the copy differs");
    good(clEnqueueCopyBuffer(gQueue, a, b, 64, 128, 256, 0, NULL, NULL), "clEnqueueCopyBuffer with offsets");
    const uint32_t word = 0xCAFE1234u;
    good(clEnqueueFillBuffer(gQueue, b, &word, 4, 1024, 512, 0, NULL, NULL), "clEnqueueFillBuffer");
    good(clEnqueueWriteBuffer(gQueue, b, CL_FALSE, 4, 8, in, 0, NULL, NULL), "clEnqueueWriteBuffer");
    cl_int e;
    uint32_t *m = clEnqueueMapBuffer(gQueue, b, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, sizeof(out), 0, NULL, NULL, &e);
    good(e, "clEnqueueMapBuffer");
    if (m[32] != in[16] || m[95] != in[79] || m[96] != in[96]) fail("copy with offsets");
    if (m[256] != word || m[383] != word) fail("clEnqueueFillBuffer: %08x and %08x at the ends, not %08x (there before: %08x)", m[256], m[383], word, in[256]);
    if (m[384] != in[384] || m[255] != in[255]) fail("clEnqueueFillBuffer wrote outside: %08x before, %08x behind", m[255], m[384]);
    if (m[1] != in[0] || m[2] != in[1] || m[3] != in[3]) fail("clEnqueueWriteBuffer");
    m[4000] = 5;
    good(clEnqueueUnmapMemObject(gQueue, b, m, 0, NULL, NULL), "clEnqueueUnmapMemObject");
    get(b, sizeof(out), out);
    if (out[4000] != 5) fail("a write through a mapping is lost");
}

static void arithmetic(void) {
    enum { N = 1000 };
    static float x[N], y[N], got[N];
    static int32_t n[N], m[N];
    device();
    for (int i = 0; i < N; ++i) { x[i] = (float)i * 0.25f; y[i] = 1000.f - (float)i; }
    const cl_kernel k = kernel("__kernel void saxpy(__global const float *x, __global float *y, const float a, __global int *n) {\n"
        "  size_t i = get_global_id(0); y[i] = a * x[i] + y[i]; n[i] = (int)i / 7 * 3 - (int)i % 7 + (i & 1 ? -1000 : 1000); }\n", "saxpy");
    const cl_mem a = memory(CL_MEM_READ_ONLY, sizeof(x), x), b = memory(CL_MEM_READ_WRITE, sizeof(y), y), c = memory(CL_MEM_WRITE_ONLY, sizeof(n), NULL);
    const float two = 2;
    arg(k, 0, sizeof(a), &a);
    arg(k, 1, sizeof(b), &b);
    arg(k, 2, sizeof(two), &two);
    arg(k, 3, sizeof(c), &c);
    run(k, N, 0);
    get(b, sizeof(got), got);
    get(c, sizeof(m), m);
    for (int i = 0; i < N; ++i) {
        const float want = 2 * (float)i * 0.25f + 1000.f - (float)i;      // exact: all of them are multiples of a half below 2^24
        const int32_t whole = i / 7 * 3 - i % 7 + (i & 1 ? -1000 : 1000);
        if (got[i] != want) fail("saxpy: element %d is %g, not %g", i, got[i], want);
        if (m[i] != whole) fail("integers: element %d is %d, not %d", i, m[i], whole);
    }
}

static void groups(void) {
    enum { N = 4096, L = 64 };
    static uint32_t in[N], sums[N / L], odd;
    device();
    for (uint32_t i = 0; i < N; ++i) in[i] = i;
    const cl_kernel k = kernel("#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable\n"
        "__kernel void sum(__global const uint *in, __local uint *part, __global uint *out, volatile __global uint *odd) {\n"
        "  size_t l = get_local_id(0), n = get_local_size(0); part[l] = in[get_global_id(0)]; barrier(CLK_LOCAL_MEM_FENCE);\n"
        "  for (size_t step = 1; step < n; step *= 2) { if (l % (2 * step) == 0) part[l] += part[l + step]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
        "  if (l == 0) out[get_group_id(0)] = part[0]; if (in[get_global_id(0)] & 1) atomic_inc(odd); }\n", "sum");
    const cl_mem a = memory(CL_MEM_READ_ONLY, sizeof(in), in), b = memory(CL_MEM_WRITE_ONLY, sizeof(sums), NULL), c = memory(CL_MEM_READ_WRITE, 4, &odd);
    arg(k, 0, sizeof(a), &a);
    arg(k, 1, L * 4, NULL);
    arg(k, 2, sizeof(b), &b);
    arg(k, 3, sizeof(c), &c);
    run(k, N, L);
    get(b, sizeof(sums), sums);
    get(c, 4, &odd);
    for (uint32_t g = 0; g < N / L; ++g) {       // 64 numbers from 64 g on
        const uint32_t want = 64u * (64u * g) + 2016u;
        if (sums[g] != want) fail("group %u: %u, not %u", g, sums[g], want);
    }
    if (odd != N / 2) fail("atomic_inc counted %u, not %d", odd, N / 2);
}

static void functions(void) {
    enum { N = 256 };
    static float x[N], got[N * 8];
    static uint32_t bits[N * 6];
    device();
    for (int i = 0; i < N; ++i) x[i] = (float)i / 32.f + 0.01f;
    const cl_kernel k = kernel("__kernel void f(__global const float *x, __global float *o, __global uint *b) { size_t i = get_global_id(0); float v = x[i];\n"
        "  o[i*8] = sin(v); o[i*8+1] = exp(v * 0.5f); o[i*8+2] = log(v); o[i*8+3] = pow(v, 1.7f); o[i*8+4] = sqrt(v); o[i*8+5] = atan2(v, 2.0f); o[i*8+6] = fmod(v, 0.75f); o[i*8+7] = length((float3)(v, 2, 3));\n"
        "  uint u = (uint)i * 2654435761u; b[i*6] = mul_hi(u, 12345678u); b[i*6+1] = rotate(u, 5u); b[i*6+2] = popcount(u); b[i*6+3] = clz(u | 1u); b[i*6+4] = add_sat(u, 0x80000000u);\n"
        "  b[i*6+5] = as_uint(convert_uchar4_sat((float4)(v * 40.0f, -v, v, 300.0f))); }\n", "f");
    const cl_mem a = memory(CL_MEM_READ_ONLY, sizeof(x), x), b = memory(CL_MEM_WRITE_ONLY, sizeof(got), NULL), c = memory(CL_MEM_WRITE_ONLY, sizeof(bits), NULL);
    arg(k, 0, sizeof(a), &a);
    arg(k, 1, sizeof(b), &b);
    arg(k, 2, sizeof(c), &c);
    run(k, N, 0);
    get(b, sizeof(got), got);
    get(c, sizeof(bits), bits);
    const char *const name[] = {"sin", "exp", "log", "pow", "sqrt", "atan2", "fmod", "length"};
    for (int i = 0; i < N; ++i) {
        const double v = x[i], want[8] = {sin(v), exp(v * 0.5), log(v), pow(v, 1.7f), sqrt(v), atan2(v, 2), fmod(v, 0.75), sqrt(v * v + 13)};
        for (int f = 0; f < 8; ++f)       // far wider than OpenCL allows (16 ulp for pow): this looks for wrong functions, not for accuracy
            if (fabs(got[i * 8 + f] - want[f]) > 1e-4 * (1 + fabs(want[f])) && !(f == 6 && fabs(fabs(got[i * 8 + f] - want[f]) - 0.75) < 1e-4))
                fail("%s(%g) is %g, not %g", name[f], v, got[i * 8 + f], want[f]);
        const uint32_t u = (uint32_t)i * 2654435761u;
        const uint64_t sum = (uint64_t)u + 0x80000000u;
        const uint32_t w[5] = {(uint32_t)((uint64_t)u * 12345678u >> 32), u << 5 | u >> 27, (uint32_t)__builtin_popcount(u), (uint32_t)__builtin_clz(u | 1u),
                               sum > UINT32_MAX ? UINT32_MAX : (uint32_t)sum};
        const char *const whole[] = {"mul_hi", "rotate", "popcount", "clz", "add_sat"};
        for (int f = 0; f < 5; ++f) if (bits[i * 6 + f] != w[f]) fail("%s(%u) is %u, not %u", whole[f], u, bits[i * 6 + f], w[f]);
        const uint32_t v40 = x[i] * 40.f > 255.f ? 255u : (uint32_t)(x[i] * 40.f), bytes = v40 | (uint32_t)x[i] << 16 | 255u << 24;
        if (bits[i * 6 + 5] != bytes) fail("convert_uchar4_sat: 0x%08x, not 0x%08x", bits[i * 6 + 5], bytes);
    }
}

static void images(void) {
    enum { W = 32, H = 16 };
    static uint8_t in[W * H * 4], out[W * H * 4];
    device();
    cl_bool have = CL_FALSE;
    clGetDeviceInfo(gDevice, CL_DEVICE_IMAGE_SUPPORT, sizeof(have), &have, NULL);
    if (!have) skip("the device has no images");
    for (int i = 0; i < W * H; ++i) { in[i * 4] = (uint8_t)(i % W * 4); in[i * 4 + 1] = (uint8_t)(i / W * 8); in[i * 4 + 2] = 7; in[i * 4 + 3] = 255; }
    const cl_image_format format = {CL_RGBA, CL_UNORM_INT8};
    cl_image_desc desc = {.image_type = CL_MEM_OBJECT_IMAGE2D, .image_width = W, .image_height = H};
    cl_int e;
    const cl_mem a = clCreateImage(gContext, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &format, &desc, in, &e);
    good(e, "clCreateImage");
    const cl_mem b = clCreateImage(gContext, CL_MEM_WRITE_ONLY, &format, &desc, NULL, &e);
    good(e, "clCreateImage to write");
    const cl_sampler s = clCreateSampler(gContext, CL_TRUE, CL_ADDRESS_CLAMP_TO_EDGE, CL_FILTER_LINEAR, &e);
    good(e, "clCreateSampler");
    const cl_kernel k = kernel("__constant sampler_t plain = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;\n"
        "__kernel void turn(__read_only image2d_t a, __write_only image2d_t b, sampler_t s) { int2 at = (int2)(get_global_id(0), get_global_id(1)); int2 n = get_image_dim(a);\n"
        "  float4 c = read_imagef(a, plain, n - 1 - at); float4 m = read_imagef(a, s, (float2)(0.5f, 0.5f));\n"
        "  write_imagef(b, at, at.x == 0 ? m : at.x == 1 ? read_imagef(a, plain, (int2)(-1, 0)) : c); }\n", "turn");
    arg(k, 0, sizeof(a), &a);
    arg(k, 1, sizeof(b), &b);
    arg(k, 2, sizeof(s), &s);
    const size_t global[2] = {W, H}, zero[3] = {0, 0, 0}, all[3] = {W, H, 1};
    good(clEnqueueNDRangeKernel(gQueue, k, 2, NULL, global, NULL, 0, NULL, NULL), "clEnqueueNDRangeKernel");
    good(clEnqueueReadImage(gQueue, b, CL_TRUE, zero, all, 0, 0, out, 0, NULL, NULL), "clEnqueueReadImage");
    int written = 0;
    for (int i = 0; i < W * H * 4; ++i) written += out[i] != 0;
    if (!written) fail("nothing was written");
    for (int y = 0; y < H; ++y) for (int x = 2; x < W; ++x) {
        const uint8_t *p = out + (y * W + x) * 4;
        if (p[0] != (W - 1 - x) * 4 || p[1] != (H - 1 - y) * 8 || p[2] != 7 || p[3] != 255) fail("(%d,%d) is %d %d %d %d", x, y, p[0], p[1], p[2], p[3]);
    }
    if (abs(out[0] - 62) > 1 || abs(out[1] - 60) > 1) fail("the linear middle is %d %d, not 62 60", out[0], out[1]);       // between texels 15 and 16, rows 7 and 8
    if (out[4] != 0 || out[7] != 0) fail("outside the image: %d %d %d %d", out[4], out[5], out[6], out[7]);
}

static void constants(void) {
    static int32_t got[16];
    device();
    const cl_kernel k = kernel("__constant int table[8] = {3, 1, 4, 1, 5, 9, 2, 6};\ntypedef struct { char a; int b; short c[3]; } T;\n"
        "__kernel void c(__global int *o, __constant int *more, T t, uint4 v) { size_t i = get_global_id(0) - get_global_offset(0);\n"
        "  o[i] = table[i & 7] + more[i & 3] * 100 + (i == 0 ? t.b + t.c[2] : 0) + (int)v.w * 10000 + (int)get_global_offset(0) * 1000000; }\n", "c");
    int32_t more[4] = {1, 2, 3, 4};
    const struct { cl_char a; cl_int b; cl_short c[3]; } t = {1, 20, {0, 0, 30}};
    const cl_uint4 v = {{0, 0, 0, 5}};
    const cl_mem a = memory(CL_MEM_WRITE_ONLY, sizeof(got), NULL), b = memory(CL_MEM_READ_ONLY, sizeof(more), more);
    arg(k, 0, sizeof(a), &a);
    arg(k, 1, sizeof(b), &b);
    arg(k, 2, sizeof(t), &t);
    arg(k, 3, sizeof(v), &v);
    const size_t n = 16, offset = 3;
    good(clEnqueueNDRangeKernel(gQueue, k, 1, &offset, &n, NULL, 0, NULL, NULL), "a global offset");
    get(a, sizeof(got), got);
    const int32_t pi[8] = {3, 1, 4, 1, 5, 9, 2, 6};
    for (int i = 0; i < 16; ++i) {
        const int32_t want = pi[i & 7] + (i % 4 + 1) * 100 + (i == 0 ? 50 : 0) + 50000 + 3000000;
        if (got[i] != want) fail("element %d is %d, not %d", i, got[i], want);
    }
}

void benchCompute(void) {
    enum { N = 1 << 18 };
    device();
    const cl_kernel k = kernel("__kernel void work(__global float *o) { float a = (float)get_global_id(0) * 1e-6f, b = a + 0.5f; for (int i = 0; i < 1024; ++i) { a = mad(a, b, 0.1f); b = mad(b, a, -0.3f);\n"
                               "  a = clamp(a, -1.0f, 1.0f); } o[get_global_id(0)] = a + b; }\n", "work");
    const cl_mem m = memory(CL_MEM_WRITE_ONLY, N * 4, NULL);
    arg(k, 0, sizeof(m), &m);
    run(k, N, 0);
    good(clFinish(gQueue), "clFinish");
    int n = 0;
    double took = 0;
    for (const double start = seconds(); took < 1.0; took = seconds() - start, ++n) {
        run(k, N, 0);
        good(clFinish(gQueue), "clFinish");
    }
    say("%.4g GFLOPS (mad counts as 2)", 4.0 * 1024 * N * n / took / 1e9);
}

const GlcheckCase kClCases[] = {
    {"cl-devices", devices, "the list of devices"},
    {"cl-copies", copies, "buffers: copy, fill, write, map"},
    {"cl-arithmetic", arithmetic, "a kernel with floats and integers"},
    {"cl-groups", groups, "local memory, barriers, atomics"},
    {"cl-functions", functions, "built-in functions"},
    {"cl-images", images, "images and samplers"},
    {"cl-constants", constants, "constant memory, structs, a global offset"},
    {NULL, NULL, NULL},
};
