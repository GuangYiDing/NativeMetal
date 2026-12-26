// SPDX-License-Identifier: BSD-2-Clause-Patent
// nm-glcheck: the OpenGL cases. Every expected value is computed by hand from the OpenGL specification; the numbers stand beside the calls.
// All pictures are 64 x 64 unless said otherwise, and row 0 is the lowest one, as glReadPixels gives them.
#include "glcheck.h"
#include <pthread.h>

enum { S = 64 };
#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define V330 "#version 330 core\n"
#define V410 "#version 410 core\n"

static void ok(const char *what) {
    const GLenum e = glGetError();
    if (e != GL_NO_ERROR) fail("%s: glGetError 0x%04x", what, e);
}

// ---- targets ----

typedef struct { GLuint fbo, colour, depth; int w, h; } Target;

static bool integerFormat(GLenum f, GLenum *format, GLenum *type) {
    switch (f) {
    case GL_RGBA32UI: *format = GL_RGBA_INTEGER; *type = GL_UNSIGNED_INT; return true;
    case GL_RGBA8UI: *format = GL_RGBA_INTEGER; *type = GL_UNSIGNED_BYTE; return true;
    case GL_R32I: *format = GL_RED_INTEGER; *type = GL_INT; return true;
    default: *format = GL_RGBA; *type = f == GL_RGBA8 || f == GL_SRGB8_ALPHA8 ? GL_UNSIGNED_BYTE : GL_FLOAT; return false;
    }
}
static GLuint texture2d(GLenum internal, int w, int h) {
    GLuint t;
    GLenum format, type;
    integerFormat(internal, &format, &type);
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, (GLint)internal, w, h, 0, format, type, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return t;
}
static void complete(void) {
    const GLenum s = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (s != GL_FRAMEBUFFER_COMPLETE) fail("framebuffer status 0x%04x", s);
}
static Target target(GLenum internal, int w, int h, GLenum depth) {
    Target t = {0, 0, 0, w, h};
    glGenFramebuffers(1, &t.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    t.colour = texture2d(internal, w, h);
    glBindTexture(GL_TEXTURE_2D, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.colour, 0);
    if (depth != 0) {
        glGenRenderbuffers(1, &t.depth);
        glBindRenderbuffer(GL_RENDERBUFFER, t.depth);
        glRenderbufferStorage(GL_RENDERBUFFER, depth, w, h);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, t.depth);
        if (depth == GL_DEPTH24_STENCIL8) glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, t.depth);
    }
    complete();
    glViewport(0, 0, w, h);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    ok("target");
    return t;
}
static void black(void) {
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
}

// ---- looking ----

static void expect(int x, int y, int r, int g, int b, int a, int tolerance, const char *what) {
    unsigned char p[4] = {77, 77, 77, 77};
    const int want[4] = {r, g, b, a};
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p);
    ok(what);
    for (int i = 0; i < 4; ++i)
        if (abs((int)p[i] - want[i]) > tolerance)
            fail("%s: (%d,%d) is %d %d %d %d, not %d %d %d %d", what, x, y, p[0], p[1], p[2], p[3], r, g, b, a);
}
static void expectF(int x, int y, float r, float g, float b, float a, float tolerance, const char *what) {
    float p[4] = {77, 77, 77, 77};
    const float want[4] = {r, g, b, a};
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_FLOAT, p);
    ok(what);
    for (int i = 0; i < 4; ++i)
        if (!(fabsf(p[i] - want[i]) <= tolerance))
            fail("%s: (%d,%d) is %g %g %g %g, not %g %g %g %g", what, x, y, p[0], p[1], p[2], p[3], r, g, b, a);
}
// how many pixels of a rectangle have a red of at least 128
static int lit(int x, int y, int w, int h) {
    unsigned char *p = malloc((size_t)(w * h) * 4u);
    int n = 0;
    glReadPixels(x, y, w, h, GL_RGBA, GL_UNSIGNED_BYTE, p);
    ok("glReadPixels");
    for (int i = 0; i < w * h; ++i) n += p[i * 4] >= 128;
    free(p);
    return n;
}
static void expectLit(int x, int y, int w, int h, int want, const char *what) {
    const int n = lit(x, y, w, h);
    if (n != want) fail("%s: %d of %d pixels at (%d,%d), not %d", what, n, w * h, x, y, want);
}

// ---- programs ----

static GLuint shader(GLenum kind, const char *text) {
    const GLuint s = glCreateShader(kind);
    GLint good = 0;
    char log[600] = "";
    glShaderSource(s, 1, &text, NULL);
    glCompileShader(s);
    glGetShaderiv(s, GL_COMPILE_STATUS, &good);
    if (!good) {
        glGetShaderInfoLog(s, sizeof(log), NULL, log);
        fail("a shader does not compile: %s", log);
    }
    return s;
}
typedef struct { const char *vs, *tcs, *tes, *gs, *fs; const char *captured[4]; int captures; } Stages;
static GLuint program(Stages s) {
    const GLuint p = glCreateProgram();
    GLint good = 0;
    char log[600] = "";
    if (s.vs) glAttachShader(p, shader(GL_VERTEX_SHADER, s.vs));
    if (s.tcs) glAttachShader(p, shader(GL_TESS_CONTROL_SHADER, s.tcs));
    if (s.tes) glAttachShader(p, shader(GL_TESS_EVALUATION_SHADER, s.tes));
    if (s.gs) glAttachShader(p, shader(GL_GEOMETRY_SHADER, s.gs));
    if (s.fs) glAttachShader(p, shader(GL_FRAGMENT_SHADER, s.fs));
    if (s.captures) glTransformFeedbackVaryings(p, s.captures, s.captured, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &good);
    if (!good) {
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        fail("a program does not link: %s", log);
    }
    glUseProgram(p);
    ok("program");
    return p;
}
static GLint at(GLuint program, const char *name) {
    const GLint l = glGetUniformLocation(program, name);
    if (l < 0) fail("no uniform %s", name);
    return l;
}

// A rectangle without vertex data: `rect` in clip coordinates (the whole picture by default), uv 0..1 over it.
static const char kRectVs[] = V330
    "uniform vec4 rect = vec4(-1, -1, 1, 1); uniform float z = 0.0; out vec2 uv;\n"
    "void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1); gl_Position = vec4(mix(rect.xy, rect.zw, uv), z, 1); }\n";
static const char kColourFs[] = V330 "uniform vec4 colour; out vec4 o; void main() { o = colour; }\n";

static GLuint rectProgram(const char *fs) {
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    return program((Stages){.vs = kRectVs, .fs = fs});
}
static void rect(void) { glDrawArrays(GL_TRIANGLE_STRIP, 0, 4); }
static void colour(GLuint p, float r, float g, float b, float a) { glUniform4f(at(p, "colour"), r, g, b, a); }
static GLuint buffer(GLenum where, const void *data, size_t bytes) {
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(where, b);
    glBufferData(where, (GLsizeiptr)bytes, data, GL_STATIC_DRAW);
    return b;
}

// ---------------------------------------------------------------- core 4.1

static void strings(int profile, int major, int minor) {
    context(profile);
    const char *v = (const char *)glGetString(GL_VERSION), *r = (const char *)glGetString(GL_RENDERER), *n = (const char *)glGetString(GL_VENDOR),
               *g = (const char *)glGetString(GL_SHADING_LANGUAGE_VERSION);
    int have[2] = {0, 0};
    GLint size = 0, samples = 0;
    ok("glGetString");
    if (!v || !r || !n || !g || sscanf(v, "%d.%d", &have[0], &have[1]) != 2) fail("no version");
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &size);
    glGetIntegerv(GL_MAX_SAMPLES, &samples);
    say("%s | %s | OpenGL %s | GLSL %s | textures to %d, %d samples", n, r, v, g, size, samples);
    if (have[0] * 10 + have[1] < major * 10 + minor) fail("version %s, not %d.%d", v, major, minor);
}
static void coreStrings(void) { strings(kCore, 4, 1); }

static void coreTriangle(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    const float v[] = {-1, -1, 1, 0, 0, 1, -1, 0, 1, 0, -1, 1, 0, 0, 1};
    const uint32_t i32[] = {0, 1, 2};
    const uint16_t i16[] = {9, 0, 1, 2};
    const uint8_t i8[] = {0, 1, 2};
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    buffer(GL_ARRAY_BUFFER, v, sizeof(v));
    program((Stages){.vs = V410 "layout(location = 0) in vec2 p; layout(location = 1) in vec3 c; out vec3 k; void main() { k = c; gl_Position = vec4(p, 0, 1); }",
                  .fs = V410 "in vec3 k; layout(location = 0) out vec4 o; void main() { o = vec4(k, 1); }"});
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 20, (void *)0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 20, (void *)8);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    for (int kind = 0; kind < 4; ++kind) {
        black();
        if (kind == 0) glDrawArrays(GL_TRIANGLES, 0, 3);
        if (kind == 1) { buffer(GL_ELEMENT_ARRAY_BUFFER, i32, sizeof(i32)); glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_INT, 0); }
        if (kind == 2) { buffer(GL_ELEMENT_ARRAY_BUFFER, i16, sizeof(i16)); glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, (void *)2); }
        if (kind == 3) { buffer(GL_ELEMENT_ARRAY_BUFFER, i8, sizeof(i8)); glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_BYTE, 0); }
        // the middle of pixel 16 is 16.5/64 = 0.258 of the way to green and to blue, 0.484 red is left
        expect(16, 16, 124, 66, 66, 255, 1, kind == 0 ? "arrays" : kind == 1 ? "32 bit indices" : kind == 2 ? "16 bit indices" : "8 bit indices");
        expect(63, 63, 0, 0, 0, 255, 0, "outside");
        expect(2, 60, 4, 10, 241, 255, 1, "row 60 is near the top, where blue is");
    }
}

static void coreVersions(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    const char *const version[] = {"#version 150\n", "#version 330 core\n", "#version 400 core\n", "#version 410 core\n"};
    for (int i = 0; i < COUNT(version); ++i) {
        char vs[400], fs[400];
        snprintf(vs, sizeof(vs), "%svoid main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0, 0.0, 1.0); }\n", version[i]);
        snprintf(fs, sizeof(fs), "%suniform float k; out vec4 o; void main() { o = vec4(k, 1.0 - k, 0.0, 1.0); }\n", version[i]);
        const GLuint p = program((Stages){.vs = vs, .fs = fs});
        glUniform1f(at(p, "k"), 0.2f * (float)(i + 1));
        rect();
        expect(40, 9, 51 * (i + 1), 255 - 51 * (i + 1), 0, 255, 1, version[i]);
    }
}

// loops, arrays, functions, integer arithmetic: 25 primes below 100
static void coreLogic(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    rectProgram(V330 "out vec4 o; in vec2 uv;\n"
        "bool prime(int n) { if (n < 2) return false; for (int d = 2; d * d <= n; ++d) if (n % d == 0) return false; return true; }\n"
        "void main() { int seen[10]; for (int i = 0; i < 10; ++i) seen[i] = 0; for (int n = 0; n < 100; ++n) if (prime(n)) ++seen[n / 10];\n"
        "  int all = 0; for (int i = 0; i < 10; ++i) all += seen[i]; int pick = seen[int(uv.x * 10.0)];\n"
        "  uint bits = uint(0xF0F0) >> 4 & 0xFFu; o = vec4(float(all) / 255.0, float(pick) / 255.0, float(bits) / 255.0, 1.0); }\n");
    rect();
    expect(1, 5, 25, 4, 15, 255, 0, "0 to 9 has 4 primes");
    expect(62, 5, 25, 1, 15, 255, 0, "90 to 99 has 1");
}

static void coreFragCoord(void) {
    context(kCore);
    target(GL_RGBA32F, S, S, 0);
    rectProgram(V330 "out vec4 o; void main() { o = vec4(gl_FragCoord.xyz, gl_FrontFacing ? 1.0 : 2.0); }\n");
    rect();
    expectF(10, 20, 10.5f, 20.5f, 0.5f, 1, 0.001f, "gl_FragCoord");
    glFrontFace(GL_CW);
    rect();
    expectF(10, 20, 10.5f, 20.5f, 0.5f, 2, 0.001f, "gl_FrontFacing with GL_CW");
    glEnable(GL_CULL_FACE);
    glClearColor(9, 9, 9, 9);
    glClear(GL_COLOR_BUFFER_BIT);
    rect();
    expectF(10, 20, 9, 9, 9, 9, 0, "back faces are culled");
    glCullFace(GL_FRONT);
    rect();
    expectF(10, 20, 10.5f, 20.5f, 0.5f, 2, 0.001f, "front faces are culled");
}

static void coreDepth(void) {
    context(kCore);
    target(GL_RGBA8, S, S, GL_DEPTH_COMPONENT24);
    const GLuint p = rectProgram(kColourFs);
    const GLint z = at(p, "z");
    float d = 0;
    black();
    glClearDepth(1);
    glClear(GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    colour(p, 1, 0, 0, 1);
    glUniform1f(z, -0.9f);        // in front of Metal's near plane, behind OpenGL's
    rect();
    expect(5, 5, 255, 0, 0, 255, 0, "z = -0.9 is not clipped");
    glUniform1f(z, 0.5f);
    colour(p, 0, 1, 0, 1);
    rect();
    expect(5, 5, 255, 0, 0, 255, 0, "GL_LESS keeps the near one");
    glDepthFunc(GL_GREATER);
    rect();
    expect(5, 5, 0, 255, 0, 255, 0, "GL_GREATER");
    glReadPixels(5, 5, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    ok("depth");
    if (fabsf(d - 0.75f) > 1e-4f) fail("depth is %g, not 0.75", d);
    glDepthFunc(GL_ALWAYS);
    colour(p, 0, 0, 1, 1);
    glUniform1f(z, -1.5f);
    rect();
    expect(5, 5, 0, 255, 0, 255, 0, "z = -1.5 is clipped");
    glEnable(GL_DEPTH_CLAMP);
    rect();
    expect(5, 5, 0, 0, 255, 255, 0, "GL_DEPTH_CLAMP");
    glDisable(GL_DEPTH_CLAMP);
    glDepthRange(0, 0.5);
    glUniform1f(z, 0);
    rect();
    glReadPixels(5, 5, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    if (fabsf(d - 0.25f) > 1e-4f) fail("depth is %g with glDepthRange(0, 0.5), not 0.25", d);
    glDepthMask(GL_FALSE);
    glDepthRange(0, 1);
    rect();
    glReadPixels(5, 5, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    if (fabsf(d - 0.25f) > 1e-4f) fail("depth is %g after a draw with glDepthMask(GL_FALSE)", d);
    // Two at the same depth: only the offset one passes GL_LESS.
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_ALWAYS);
    rect();
    glDepthFunc(GL_LESS);
    colour(p, 1, 1, 0, 1);
    rect();
    expect(5, 5, 0, 0, 255, 255, 0, "the same depth");
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(0, -16);
    rect();
    expect(5, 5, 255, 255, 0, 255, 0, "glPolygonOffset");
}

static void coreStencil(void) {
    context(kCore);
    target(GL_RGBA8, S, S, GL_DEPTH24_STENCIL8);
    const GLuint p = rectProgram(kColourFs);
    black();
    glClearStencil(0);
    glClear(GL_STENCIL_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_ALWAYS, 5, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    glColorMask(0, 0, 0, 0);
    glUniform4f(at(p, "rect"), -1, -1, 0, 1);
    colour(p, 1, 1, 1, 1);
    rect();
    glStencilOp(GL_KEEP, GL_KEEP, GL_INCR);
    glUniform4f(at(p, "rect"), -1, -1, 1, 0);
    rect();
    glColorMask(1, 1, 1, 1);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glUniform4f(at(p, "rect"), -1, -1, 1, 1);
    const int want[4] = {6, 1, 5, 0};     // lower left, lower right, upper left, upper right
    for (int i = 0; i < 4; ++i) {
        glStencilFunc(GL_EQUAL, want[i], 0xFF);
        colour(p, (float)(i + 1) * 0.2f, 0, 0, 1);
        rect();
    }
    for (int i = 0; i < 4; ++i) {
        const int x = i & 1 ? 50 : 10, y = i & 2 ? 50 : 10;
        unsigned char s = 99;
        expect(x, y, 51 * (i + 1), 0, 0, 255, 1, "stencil");
        glReadPixels(x, y, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s);
        ok("GL_STENCIL_INDEX");
        if (s != want[i]) fail("the stencil at (%d,%d) is %d, not %d", x, y, s, want[i]);
    }
}

static void coreBlend(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    GLuint p = rectProgram(kColourFs);
    glClearColor(0.2f, 0.4f, 0.6f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    colour(p, 1, 0.5f, 0, 0.25f);
    rect();     // 0.25 + 0.15, 0.125 + 0.3, 0.45, 0.0625 + 0.75
    expect(7, 7, 102, 108, 115, 207, 1, "alpha blending");
    glDisable(GL_BLEND);
    glEnable(GL_COLOR_LOGIC_OP);
    glLogicOp(GL_COPY);
    colour(p, 240 / 255.f, 1, 0, 1);
    rect();
    glLogicOp(GL_XOR);
    colour(p, 60 / 255.f, 15 / 255.f, 1, 0);
    rect();
    expect(7, 7, 204, 240, 255, 255, 0, "GL_XOR of 240 and 60, 255 and 15");
    glDisable(GL_COLOR_LOGIC_OP);
    glColorMask(0, 1, 0, 0);
    colour(p, 0, 0, 0, 0);
    rect();
    expect(7, 7, 204, 0, 255, 255, 0, "glColorMask");
    glColorMask(1, 1, 1, 1);
    // Two colours from one shader: first * second + target * (1 - second)
    glClearColor(1, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC1_COLOR, GL_ONE_MINUS_SRC1_COLOR);
    rectProgram(V330 "layout(location = 0, index = 0) out vec4 a; layout(location = 0, index = 1) out vec4 b;\n"
                     "void main() { a = vec4(0, 1, 0.4, 1); b = vec4(0.2, 0.6, 1, 1); }\n");
    rect();
    expect(7, 7, 204, 153, 102, 255, 1, "two sources");
}

static void coreFloat(void) {
    context(kCore);
    target(GL_RGBA32F, S, S, 0);
    GLuint p = rectProgram(kColourFs);
    colour(p, 1e10f, -3.25f, 0.1f, 65537);
    rect();
    expectF(3, 60, 1e10f, -3.25f, 0.1f, 65537, 0, "GL_RGBA32F");
    target(GL_RGBA16F, S, S, 0);
    const struct { GLenum how; float want; const char *what; } eq[] = {
        {GL_FUNC_ADD, 2.5f, "GL_FUNC_ADD"}, {GL_FUNC_SUBTRACT, -1.5f, "GL_FUNC_SUBTRACT"}, {GL_FUNC_REVERSE_SUBTRACT, 1.5f, "GL_FUNC_REVERSE_SUBTRACT"},
        {GL_MIN, 0.5f, "GL_MIN"}, {GL_MAX, 2, "GL_MAX"}};
    glBlendFunc(GL_ONE, GL_ONE);
    for (int i = 0; i < COUNT(eq); ++i) {
        glDisable(GL_BLEND);
        colour(p, 2, 2, 2, 2);
        rect();
        glEnable(GL_BLEND);
        glBlendEquation(eq[i].how);
        colour(p, 0.5f, 0.5f, 0.5f, 0.5f);
        rect();
        expectF(3, 60, eq[i].want, eq[i].want, eq[i].want, eq[i].want, 0, eq[i].what);
    }
    glDisable(GL_BLEND);
    const struct { GLenum f; const char *name; float want[4], off; } small[] = {
        {GL_R32F, "GL_R32F", {-7.5f, 0, 0, 1}, 0}, {GL_RG16F, "GL_RG16F", {-7.5f, 3, 0, 1}, 0}, {GL_R11F_G11F_B10F, "GL_R11F_G11F_B10F", {0, 3, 0.25f, 1}, 0},
        {GL_RGB10_A2, "GL_RGB10_A2", {0, 1, 0.25f, 1}, 0.001f}, {GL_RGBA16, "GL_RGBA16", {0, 1, 0.25f, 1}, 0.0001f}};
    for (int i = 0; i < COUNT(small); ++i) {
        target(small[i].f, S, S, 0);
        colour(p, -7.5f, 3, 0.25f, 1);
        rect();
        expectF(3, 60, small[i].want[0], small[i].want[1], small[i].want[2], small[i].want[3], small[i].off, small[i].name);
    }
}

static void coreInteger(void) {
    context(kCore);
    GLuint t = texture2d(GL_RGBA32UI, 4, 4);
    uint32_t data[64], got[4] = {0};
    for (uint32_t i = 0; i < 64; ++i) data[i] = 0xFFFFFFF0u + i;      // wraps: no float holds these
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32UI, 4, 4, 0, GL_RGBA_INTEGER, GL_UNSIGNED_INT, data);
    target(GL_RGBA32UI, S, S, 0);
    glBindTexture(GL_TEXTURE_2D, t);
    rectProgram(V330 "uniform usampler2D t; out uvec4 o; void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy) & 3, 0); }\n");
    rect();
    glReadPixels(1, 2, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, got);
    ok("GL_RGBA_INTEGER");
    for (int i = 0; i < 4; ++i) if (got[i] != data[(2 * 4 + 1) * 4 + i]) fail("channel %d is 0x%x, not 0x%x", i, got[i], data[36 + i]);
    target(GL_R32I, S, S, 0);
    const GLint minus[4] = {-5, 0, 0, 0};
    GLint one = 0;
    glClearBufferiv(GL_COLOR, 0, minus);
    glReadPixels(9, 9, 1, 1, GL_RED_INTEGER, GL_INT, &one);
    ok("GL_R32I");
    if (one != -5) fail("glClearBufferiv(-5) gives %d", one);
}

static void coreTargets(void) {
    context(kCore);
    Target t = target(GL_RGBA8, S, S, 0);
    const GLenum formats[4] = {GL_RGBA8, GL_RGBA16F, GL_R32F, GL_RGBA8UI};
    GLuint tex[4] = {t.colour};
    GLenum draw[4];
    for (int i = 0; i < 4; ++i) {
        if (i) tex[i] = texture2d(formats[i], S, S);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + (GLenum)i, GL_TEXTURE_2D, tex[i], 0);
        draw[i] = GL_COLOR_ATTACHMENT0 + (GLenum)i;
    }
    glDrawBuffers(4, draw);
    complete();
    glBindTexture(GL_TEXTURE_2D, 0);
    rectProgram(V330 "layout(location = 0) out vec4 a; layout(location = 1) out vec4 b; layout(location = 2) out float c; layout(location = 3) out uvec4 d;\n"
                     "void main() { a = vec4(0.2, 0.4, 0.6, 0.8); b = vec4(-1, 2, 100, 0.5); c = gl_FragCoord.x; d = uvec4(1, 2, 3, 250); }\n");
    rect();
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    expect(30, 3, 51, 102, 153, 204, 1, "target 0");
    glReadBuffer(GL_COLOR_ATTACHMENT1);
    expectF(30, 3, -1, 2, 100, 0.5f, 0, "target 1");
    glReadBuffer(GL_COLOR_ATTACHMENT2);
    expectF(30, 3, 30.5f, 0, 0, 1, 0, "target 2");
    glReadBuffer(GL_COLOR_ATTACHMENT3);
    unsigned char u[4] = {0};
    glReadPixels(30, 3, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, u);
    ok("target 3");
    if (u[0] != 1 || u[1] != 2 || u[2] != 3 || u[3] != 250) fail("target 3 is %d %d %d %d", u[0], u[1], u[2], u[3]);
}

static void coreSrgb(void) {
    context(kCore);
    target(GL_SRGB8_ALPHA8, S, S, 0);
    const GLuint p = rectProgram(kColourFs);
    colour(p, 0.5f, 0.0f, 1.0f, 0.5f);
    rect();
    expect(1, 1, 128, 0, 255, 128, 1, "GL_FRAMEBUFFER_SRGB off");
    glEnable(GL_FRAMEBUFFER_SRGB);
    rect();
    expect(1, 1, 188, 0, 255, 128, 1, "0.5 is 188 in sRGB");
    glDisable(GL_FRAMEBUFFER_SRGB);
    const unsigned char grey[4] = {188, 188, 0, 188};
    const GLuint t = texture2d(GL_SRGB8_ALPHA8, 1, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, grey);
    target(GL_RGBA32F, S, S, 0);
    glBindTexture(GL_TEXTURE_2D, t);
    rectProgram(V330 "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = texture(t, uv); }\n");
    rect();
    expectF(1, 1, 0.503f, 0.503f, 0, 0.737f, 0.002f, "188 is 0.503 in linear light");
}

// ---- samples ----

static Target samples4(void) {
    Target t = {0, 0, 0, S, S};
    glGenFramebuffers(1, &t.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glGenRenderbuffers(1, &t.colour);
    glBindRenderbuffer(GL_RENDERBUFFER, t.colour);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, S, S);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, t.colour);
    complete();
    GLint n = 0;
    glGetIntegerv(GL_SAMPLES, &n);
    if (n != 4) fail("GL_SAMPLES is %d, not 4", n);
    glEnable(GL_MULTISAMPLE);
    return t;
}
static void resolve(Target from, Target to) {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, from.fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, to.fbo);
    glBlitFramebuffer(0, 0, S, S, 0, 0, S, S, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    ok("resolve");
    glBindFramebuffer(GL_FRAMEBUFFER, to.fbo);
}
static void coreSamples(void) {
    context(kCore);
    const Target flat = target(GL_RGBA8, S, S, 0), ms = samples4();
    const GLuint p = rectProgram(kColourFs);
    colour(p, 1, 1, 1, 1);
    glUniform4f(at(p, "rect"), -1, -1, 1.f / 64, 1);      // to the middle of column 32: two of the four samples lie left of it
    black();
    rect();
    resolve(ms, flat);
    expect(31, 9, 255, 255, 255, 255, 0, "inside");
    expect(32, 9, 128, 128, 128, 255, 1, "an edge through the middle of a pixel");
    expect(33, 9, 0, 0, 0, 255, 0, "outside");
    glBindFramebuffer(GL_FRAMEBUFFER, ms.fbo);
    glUniform4f(at(p, "rect"), -1, -1, 1, 1);
    black();
    glEnable(GL_SAMPLE_MASK);
    glSampleMaski(0, 1);
    rect();
    glDisable(GL_SAMPLE_MASK);
    resolve(ms, flat);
    expect(9, 9, 64, 64, 64, 255, 1, "glSampleMaski: one sample of four");
}
static void coreCoverage(void) {
    context(kCore);
    const Target flat = target(GL_RGBA8, S, S, 0), ms = samples4();
    const GLuint p = rectProgram(kColourFs);
    colour(p, 1, 1, 1, 1);
    const struct { float value; int invert, want; } c[] = {{0.5f, 0, 128}, {0.25f, 1, 191}, {1, 0, 255}, {0, 0, 0}};
    for (int i = 0; i < COUNT(c); ++i) {
        char what[80];
        glBindFramebuffer(GL_FRAMEBUFFER, ms.fbo);
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_SAMPLE_COVERAGE);
        glSampleCoverage(c[i].value, (GLboolean)c[i].invert);
        rect();
        glDisable(GL_SAMPLE_COVERAGE);
        resolve(ms, flat);
        snprintf(what, sizeof(what), "glSampleCoverage(%g, %d)", c[i].value, c[i].invert);
        expect(9, 9, c[i].want, c[i].want, c[i].want, c[i].want, 1, what);
    }
}
static void coreSampleTexture(void) {
    context(kCore);
    GLuint t, f;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, t);
    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, S, S, GL_TRUE);
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, t, 0);
    complete();
    glViewport(0, 0, S, S);
    const GLuint p = rectProgram(kColourFs);
    glEnable(GL_MULTISAMPLE);
    glEnable(GL_SAMPLE_MASK);
    for (int i = 0; i < 4; ++i) {
        glSampleMaski(0, 1u << i);
        colour(p, 0.2f * (float)(i + 1), 0, 0, 1);
        rect();
    }
    glDisable(GL_SAMPLE_MASK);
    target(GL_RGBA8, S, S, 0);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, t);
    rectProgram(V330 "uniform sampler2DMS t; out vec4 o; void main() { ivec2 at = ivec2(gl_FragCoord.xy); o = texelFetch(t, at, at.x / 16); }\n");
    rect();
    for (int i = 0; i < 4; ++i) expect(16 * i + 5, 30, 51 * (i + 1), 0, 0, 255, 1, "texelFetch of one sample");
}

// ---- textures ----

static void coreFormats(void) {
    context(kCore);
    const uint16_t h[4] = {0x3C00, 0xC000, 0x3800, 0x7BFF}, s4444 = 0x1234, s1555 = 0x8443, s565 = 0x0841, u16[4] = {0x8000, 0xFFFF, 0, 0x4000};
    const float f[4] = {1.5f, -2, 1e6f, 0.1f}, quarter = 0.25f;
    const uint8_t b[4] = {10, 20, 30, 40}, bgra[4] = {30, 20, 10, 40}, sn[2] = {0x81, 0x40};
    const uint32_t rgb10a2 = 1023u | 512u << 10 | 1u << 30, r11 = 0x3C0u | 0x400u << 11 | 0x1C0u << 22, e5 = 256u | 128u << 9 | 16u << 27;
    const struct { const char *name; GLenum internal, format, type; const void *pixel; size_t bytes; float want[4]; } t[] = {
        {"GL_RGBA8", GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, b, 4, {10 / 255.f, 20 / 255.f, 30 / 255.f, 40 / 255.f}},
        {"GL_RGBA8 from GL_BGRA", GL_RGBA8, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, bgra, 4, {10 / 255.f, 20 / 255.f, 30 / 255.f, 40 / 255.f}},
        {"GL_RGB8", GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE, b, 3, {10 / 255.f, 20 / 255.f, 30 / 255.f, 1}},
        {"GL_R8", GL_R8, GL_RED, GL_UNSIGNED_BYTE, b, 1, {10 / 255.f, 0, 0, 1}},
        {"GL_RG8", GL_RG8, GL_RG, GL_UNSIGNED_BYTE, b, 2, {10 / 255.f, 20 / 255.f, 0, 1}},
        {"GL_RG8_SNORM", GL_RG8_SNORM, GL_RG, GL_BYTE, sn, 2, {-1, 64 / 127.f, 0, 1}},
        {"GL_RGBA4", GL_RGBA4, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, &s4444, 2, {1 / 15.f, 2 / 15.f, 3 / 15.f, 4 / 15.f}},
        {"GL_RGB5_A1", GL_RGB5_A1, GL_BGRA, GL_UNSIGNED_SHORT_1_5_5_5_REV, &s1555, 2, {1 / 31.f, 2 / 31.f, 3 / 31.f, 1}},
        {"GL_RGB565", GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, &s565, 2, {1 / 31.f, 2 / 63.f, 1 / 31.f, 1}},
        {"GL_R16", GL_R16, GL_RED, GL_UNSIGNED_SHORT, u16, 2, {32768 / 65535.f, 0, 0, 1}},
        {"GL_RGBA16", GL_RGBA16, GL_RGBA, GL_UNSIGNED_SHORT, u16, 8, {32768 / 65535.f, 1, 0, 16384 / 65535.f}},
        {"GL_RGB10_A2", GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, &rgb10a2, 4, {1, 512 / 1023.f, 0, 1 / 3.f}},
        {"GL_R11F_G11F_B10F", GL_R11F_G11F_B10F, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, &r11, 4, {1, 2, 0.5f, 1}},
        {"GL_RGB9_E5", GL_RGB9_E5, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, &e5, 4, {1, 0.5f, 0, 1}},
        {"GL_RGBA16F", GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, h, 8, {1, -2, 0.5f, 65504}},
        {"GL_RGB16F", GL_RGB16F, GL_RGB, GL_HALF_FLOAT, h, 6, {1, -2, 0.5f, 1}},
        {"GL_R16F", GL_R16F, GL_RED, GL_HALF_FLOAT, h, 2, {1, 0, 0, 1}},
        {"GL_RGBA32F", GL_RGBA32F, GL_RGBA, GL_FLOAT, f, 16, {1.5f, -2, 1e6f, 0.1f}},
        {"GL_RGB32F", GL_RGB32F, GL_RGB, GL_FLOAT, f, 12, {1.5f, -2, 1e6f, 1}},
        {"GL_RG32F", GL_RG32F, GL_RG, GL_FLOAT, f, 8, {1.5f, -2, 0, 1}},
        {"GL_DEPTH_COMPONENT32F", GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT, &quarter, 4, {0.25f, -1, -1, -1}},
    };
    target(GL_RGBA32F, S, S, 0);
    rectProgram(V330 "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = texture(t, uv); }\n");
    for (int i = 0; i < COUNT(t); ++i) {
        uint8_t data[5 * 3 * 16];
        for (size_t k = 0; k < 15; ++k) memcpy(data + k * t[i].bytes, t[i].pixel, t[i].bytes);
        texture2d(GL_RGBA8, 1, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, (GLint)t[i].internal, 5, 3, 0, t[i].format, t[i].type, data);
        ok(t[i].name);
        rect();
        const float *w = t[i].want;
        if (w[1] < -0.5f && w[2] < -0.5f && w[3] < 0) {       // a depth texture: how the other channels are filled depends on the profile
            float r[4];
            glReadPixels(60, 60, 1, 1, GL_RGBA, GL_FLOAT, r);
            if (r[0] != w[0]) fail("%s: %g, not %g", t[i].name, r[0], w[0]);
        } else {
            expectF(60, 60, w[0], w[1], w[2], w[3], 0.003f, t[i].name);      // the small ones may be kept with 8 bits
        }
    }
    say("%d formats", COUNT(t));
}

static bool hasExtension(const char *name) {
    GLint n = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &n);
    for (GLint i = 0; i < n; ++i) {
        const char *e = (const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        if (e && strcmp(e, name) == 0) return true;
    }
    return false;
}
static void coreCompressed(void) {
    context(kCore);
    const uint8_t dxt1[8] = {0x00, 0xF8, 0x1F, 0x00, 0, 0, 0, 0x55};        // red and blue; three rows red, the last blue
    const uint8_t dxt5[16] = {200, 100, 0, 0, 0, 0, 0, 0, 0x00, 0xF8, 0x1F, 0x00, 0, 0, 0, 0x55};
    const uint8_t rgtc1[8] = {200, 100, 0, 0, 0, 0, 0, 0};
    target(GL_RGBA8, S, S, 0);
    rectProgram(V330 "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = texture(t, uv); }\n");
    const bool s3tc = hasExtension("GL_EXT_texture_compression_s3tc");
    if (s3tc) {
        texture2d(GL_RGBA8, 1, 1);
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, 4, 0, 8, dxt1);
        rect();
        expect(20, 5, 255, 0, 0, 255, 0, "DXT1, first row");
        expect(20, 60, 0, 0, 255, 255, 0, "DXT1, last row");
        texture2d(GL_RGBA8, 1, 1);
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 0, 16, dxt5);
        rect();
        expect(20, 5, 255, 0, 0, 200, 0, "DXT5");
    }
    texture2d(GL_RGBA8, 1, 1);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, 4, 4, 0, 8, rgtc1);
    rect();
    expect(20, 5, 200, 0, 0, 255, 0, "RGTC1");
    if (!s3tc) say("no S3TC");
}

static void fill(unsigned char *p, int n, int r, int g, int b) {
    for (int i = 0; i < n; ++i) { p[i * 4] = (unsigned char)r; p[i * 4 + 1] = (unsigned char)g; p[i * 4 + 2] = (unsigned char)b; p[i * 4 + 3] = 255; }
}
static void plainSampling(GLenum where) {
    glTexParameteri(where, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(where, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
}
static void coreKinds(void) {
    context(kCore);
    unsigned char p[4 * 4 * 8 * 4];
    GLuint t[7];
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glGenTextures(7, t);
    for (int i = 0; i < 8; ++i) fill(p + i * 64, 16, 30 * i, 5, 255 - 30 * i);
    glBindTexture(GL_TEXTURE_2D_ARRAY, t[0]);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 4, 4, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, p);
    plainSampling(GL_TEXTURE_2D_ARRAY);
    glBindTexture(GL_TEXTURE_3D, t[1]);
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 4, 4, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, p);
    plainSampling(GL_TEXTURE_3D);
    glBindTexture(GL_TEXTURE_CUBE_MAP, t[2]);
    for (int i = 0; i < 6; ++i) glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)i, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, p + i * 64);
    plainSampling(GL_TEXTURE_CUBE_MAP);
    glBindTexture(GL_TEXTURE_RECTANGLE, t[3]);
    glTexImage2D(GL_TEXTURE_RECTANGLE, 0, GL_RGBA8, 4, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, p);
    plainSampling(GL_TEXTURE_RECTANGLE);
    glBindTexture(GL_TEXTURE_1D, t[4]);
    glTexImage1D(GL_TEXTURE_1D, 0, GL_RGBA8, 128, 0, GL_RGBA, GL_UNSIGNED_BYTE, p);
    plainSampling(GL_TEXTURE_1D);
    float numbers[64];
    for (int i = 0; i < 64; ++i) numbers[i] = (float)i / 255.f;
    const GLuint b = buffer(GL_TEXTURE_BUFFER, numbers, sizeof(numbers));
    glBindTexture(GL_TEXTURE_BUFFER, t[5]);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, b);
    unsigned char *cubes = calloc(12, 64);
    for (int i = 0; i < 12; ++i) fill(cubes + i * 64, 16, 20 * i, 7, 9);
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, t[6]);
    glTexImage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 0, GL_RGBA8, 4, 4, 12, 0, GL_RGBA, GL_UNSIGNED_BYTE, cubes);
    plainSampling(GL_TEXTURE_CUBE_MAP_ARRAY);
    ok("uploads");
    target(GL_RGBA8, S, S, 0);
    const struct { const char *name, *declare, *use; GLenum where; int tex, want[4]; } k[] = {
        {"2D array, layer 5", "sampler2DArray", "texture(t, vec3(uv, 5))", GL_TEXTURE_2D_ARRAY, 0, {150, 5, 105, 255}},
        {"3D, slice 6 of 8", "sampler3D", "texture(t, vec3(uv, 6.5 / 8.0))", GL_TEXTURE_3D, 1, {180, 5, 75, 255}},
        {"cube, -z", "samplerCube", "texture(t, vec3(0.1, 0.2, -1))", GL_TEXTURE_CUBE_MAP, 2, {150, 5, 105, 255}},
        {"cube, +y", "samplerCube", "texture(t, vec3(0.1, 1, 0.3))", GL_TEXTURE_CUBE_MAP, 2, {60, 5, 195, 255}},
        {"rectangle, row 9", "sampler2DRect", "texture(t, vec2(1.5, 9.5))", GL_TEXTURE_RECTANGLE, 3, {60, 5, 195, 255}},
        {"1D, texel 65", "sampler1D", "texelFetch(t, 65, 0)", GL_TEXTURE_1D, 4, {120, 5, 135, 255}},
        {"buffer, texel 9", "samplerBuffer", "texelFetch(t, 9)", GL_TEXTURE_BUFFER, 5, {36, 37, 38, 39}},
        {"cube array, cube 1, -y", "samplerCubeArray", "texture(t, vec4(0.1, -1, 0.2, 1))", GL_TEXTURE_CUBE_MAP_ARRAY, 6, {180, 7, 9, 255}},
        {"textureSize", "sampler2DArray", "vec4(textureSize(t, 0), 255) / 255.0", GL_TEXTURE_2D_ARRAY, 0, {4, 4, 8, 255}},
        {"texelFetchOffset", "sampler2DArray", "texelFetchOffset(t, ivec3(0, 0, 3), 0, ivec2(1, 2))", GL_TEXTURE_2D_ARRAY, 0, {90, 5, 165, 255}},
    };
    for (int i = 0; i < COUNT(k); ++i) {
        char fs[400];
        snprintf(fs, sizeof(fs), "%suniform %s t; in vec2 uv; out vec4 o; void main() { o = %s; }\n", V410, k[i].declare, k[i].use);
        glBindTexture(k[i].where, t[k[i].tex]);
        rectProgram(fs);
        rect();
        expect(12, 34, k[i].want[0], k[i].want[1], k[i].want[2], k[i].want[3], 1, k[i].name);
    }
}

static void coreSampling(void) {
    context(kCore);
    const unsigned char two[8] = {0, 100, 0, 255, 200, 0, 40, 255};
    texture2d(GL_RGBA8, 1, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, two);
    GLint now;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &now);
    const GLuint t = (GLuint)now;
    target(GL_RGBA8, S, S, 0);
    glBindTexture(GL_TEXTURE_2D, t);
    const GLuint p = rectProgram(V330 "uniform sampler2D t; uniform float u; out vec4 o; void main() { o = textureLod(t, vec2(u, 0.5), 0.0); }\n");
    const struct { const char *name; GLenum filter, wrap; float u; int want[4]; } c[] = {
        {"nearest", GL_NEAREST, GL_REPEAT, 0.4f, {0, 100, 0, 255}},
        {"linear in the middle", GL_LINEAR, GL_CLAMP_TO_EDGE, 0.5f, {100, 50, 20, 255}},
        {"linear at 3/8", GL_LINEAR, GL_CLAMP_TO_EDGE, 0.375f, {50, 75, 10, 255}},
        {"GL_REPEAT", GL_NEAREST, GL_REPEAT, 3.75f, {200, 0, 40, 255}},
        {"GL_MIRRORED_REPEAT", GL_NEAREST, GL_MIRRORED_REPEAT, 1.25f, {200, 0, 40, 255}},
        {"GL_CLAMP_TO_EDGE", GL_NEAREST, GL_CLAMP_TO_EDGE, -3, {0, 100, 0, 255}},
        {"GL_CLAMP_TO_BORDER, transparent black", GL_NEAREST, GL_CLAMP_TO_BORDER, 1.5f, {0, 0, 0, 0}},
    };
    for (int i = 0; i < COUNT(c); ++i) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, (GLint)c[i].filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, (GLint)c[i].filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, (GLint)c[i].wrap);
        glUniform1f(at(p, "u"), c[i].u);
        rect();
        expect(12, 34, c[i].want[0], c[i].want[1], c[i].want[2], c[i].want[3], 1, c[i].name);
    }
    const GLint swizzle[4] = {GL_GREEN, GL_ONE, GL_ZERO, GL_RED};
    glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swizzle);
    glUniform1f(at(p, "u"), 0.75f);
    rect();
    expect(12, 34, 0, 255, 0, 200, 0, "GL_TEXTURE_SWIZZLE_RGBA");
    // A sampler object goes before the texture's own state.
    GLuint s;
    glGenSamplers(1, &s);
    glBindSampler(0, s);
    glSamplerParameteri(s, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glSamplerParameteri(s, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glSamplerParameteri(s, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glUniform1f(at(p, "u"), 0.5f);
    rect();
    expect(12, 34, 50, 255, 0, 100, 1, "sampler object");
}
static void coreBorder(void) {
    context(kCore);
    const float border[4] = {0.2f, 0.4f, 0.6f, 0.8f};
    const GLuint t = texture2d(GL_RGBA8, 2, 2);
    target(GL_RGBA8, S, S, 0);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
    rectProgram(V330 "uniform sampler2D t; out vec4 o; void main() { o = texture(t, vec2(2.0, 0.5)); }\n");
    rect();
    expect(12, 34, 51, 102, 153, 204, 1, "any border colour");
}
static void coreShadow(void) {
    context(kCore);
    const float d[4] = {0.25f, 0.5f, 0.75f, 1};
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 4, 1, 0, GL_DEPTH_COMPONENT, GL_FLOAT, d);
    plainSampling(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    target(GL_RGBA8, S, S, 0);
    glBindTexture(GL_TEXTURE_2D, t);
    rectProgram(V330 "uniform sampler2DShadow t; in vec2 uv; out vec4 o; void main() { o = vec4(texture(t, vec3(uv, 0.6)), 0, 0, 1); }\n");
    rect();
    const int want[4] = {0, 0, 255, 255};        // 0.6 <= 0.75 and 0.6 <= 1
    for (int i = 0; i < 4; ++i) expect(16 * i + 8, 8, want[i], 0, 0, 255, 0, "sampler2DShadow");
}

static unsigned char level(int l, int x, int y, int w, GLenum where) {
    unsigned char *p = calloc(1024 * 1024, 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTexImage(where, l, GL_RGBA, GL_UNSIGNED_BYTE, p);
    ok("glGetTexImage");
    const unsigned char v = p[(y * w + x) * 4];
    free(p);
    return v;
}
static void mipmaps(int w, int h, GLenum format) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    unsigned char *p = malloc((size_t)(w * h) * 4u);
    // The left half is dark, the right half is light; fine stripes of +-20 on it, gone from level 1 on
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) fill(p + (y * w + x) * 4, 1, (x < w / 2 ? 40 : 200) + ((x & 1) ? 20 : -20), 0, 0);
    texture2d(GL_RGBA8, 1, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, (GLint)format, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, p);
    glGenerateMipmap(GL_TEXTURE_2D);
    ok("glGenerateMipmap");
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    int levels = 1;
    while ((w >> levels) > 0 || (h >> levels) > 0) ++levels;
    for (int l = 1; l < levels; ++l) {
        const int lw = w >> l > 0 ? w >> l : 1;
        if (lw >= 4) {
            const int dark = level(l, 0, 0, lw, GL_TEXTURE_2D), light = level(l, lw - 1, 0, lw, GL_TEXTURE_2D);
            if (abs(dark - 40) > 2 || abs(light - 200) > 2) fail("level %d: %d and %d, not 40 and 200", l, dark, light);
        } else if (lw == 1 && l == levels - 1) {
            const int all = level(l, 0, 0, 1, GL_TEXTURE_2D);
            if (abs(all - 120) > 3) fail("the last level is %d, not 120", all);
        }
    }
    const GLuint q = rectProgram(V330 "uniform sampler2D t; uniform float lod; in vec2 uv; out vec4 o; void main() { o = textureLod(t, uv, lod); }\n");
    glUniform1f(at(q, "lod"), 2);
    rect();
    expect(4, 4, 40, 0, 0, 255, 2, "level 2 in a shader, left");
    expect(60, 60, 200, 0, 0, 255, 2, "level 2 in a shader, right");
    // One pixel of the picture is 4 x 4 of a texture of 256: the level comes from the derivatives
    say("%d levels", levels);
    free(p);
}
static void coreMipmapSmall(void) { mipmaps(64, 64, GL_RGBA8); }
static void coreMipmapLarge(void) { mipmaps(1024, 1024, GL_RGBA8); }
static void coreMipmapOdd(void) { mipmaps(96, 48, GL_RGBA8); }
static void coreMipmapFloat(void) { mipmaps(128, 128, GL_RGBA16F); }
static void coreMipmapLayers(void) {
    context(kCore);
    GLuint t;
    unsigned char *p = malloc(16 * 16 * 3 * 4), got[8 * 8 * 3 * 4];
    for (int i = 0; i < 3; ++i) for (int k = 0; k < 256; ++k) fill(p + (i * 256 + k) * 4, 1, 60 * i + (k & 1 ? 10 : 30), 0, 0);
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_ARRAY, t);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 16, 16, 3, 0, GL_RGBA, GL_UNSIGNED_BYTE, p);
    glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
    glGetTexImage(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
    ok("array");
    for (int i = 0; i < 3; ++i) if (abs(got[i * 256 + 40] - (60 * i + 20)) > 1) fail("layer %d is %d, not %d", i, got[i * 256 + 40], 60 * i + 20);
    free(p);
}

static void coreGather(void) {
    context(kCore);
    const unsigned char p[16] = {10, 0, 0, 0, 20, 0, 0, 0, 30, 0, 0, 0, 40, 0, 0, 0};
    texture2d(GL_RGBA8, 1, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, p);
    GLint t;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &t);
    target(GL_RGBA8, S, S, 0);
    glBindTexture(GL_TEXTURE_2D, (GLuint)t);
    rectProgram(V410 "uniform sampler2D t; out vec4 o; void main() { o = textureGather(t, vec2(0.5)); }\n");
    rect();
    expect(3, 3, 30, 40, 20, 10, 0, "textureGather: upper left, upper right, lower right, lower left");
    // The level that the hardware would take: 64 pixels over a texture of 256 is level 2.
    const GLuint big = texture2d(GL_RGBA8, 256, 256);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glGenerateMipmap(GL_TEXTURE_2D);
    target(GL_RGBA32F, S, S, 0);
    glBindTexture(GL_TEXTURE_2D, big);
    rectProgram(V410 "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = vec4(textureQueryLod(t, uv), textureQueryLod(t, uv * 16.0).y, 1); }\n");
    rect();
    expectF(30, 30, 2, 2, 6, 1, 0.1f, "textureQueryLod");
}

// ---- geometry ----

static void coreUniforms(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    const GLuint p = rectProgram(V330 "layout(std140) uniform A { float a; vec3 b; mat2 m; float list[3]; }; layout(std140) uniform B { vec4 c; };\n"
        "uniform mat3 k; uniform ivec2 i[2]; uniform bool yes; out vec4 o;\n"
        "void main() { o = vec4(a + b.z + m[1].y + list[2], c.y, k[2].x + float(i[1].y) / 255.0, yes ? 1.0 : 0.0); }\n");
    GLint align = 0;
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &align);
    float data[256 + 4] = {0};
    data[0] = 0.1f;                 // a at 0; b at 16; m: columns at 32 and 48; list: 64, 80, 96
    data[4 + 2] = 0.1f;
    data[12 + 1] = 0.1f;
    data[24] = 0.1f;
    data[256 + 1] = 0.6f;           // c.y, 1024 bytes on
    glUniformBlockBinding(p, glGetUniformBlockIndex(p, "A"), 2);
    glUniformBlockBinding(p, glGetUniformBlockIndex(p, "B"), 5);
    const GLuint b = buffer(GL_UNIFORM_BUFFER, data, sizeof(data));
    glBindBufferRange(GL_UNIFORM_BUFFER, 2, b, 0, 112);
    glBindBufferRange(GL_UNIFORM_BUFFER, 5, b, 1024, 16);
    const float k[9] = {0, 0, 0, 0, 0, 0, 0.2f, 0, 0};
    const GLint i[4] = {0, 0, 0, 51};
    glUniformMatrix3fv(at(p, "k"), 1, GL_FALSE, k);
    glUniform2iv(at(p, "i[0]"), 2, i);
    glUniform1i(at(p, "yes"), 1);
    rect();
    expect(8, 8, 102, 153, 102, 255, 1, "uniform blocks and arrays");
    data[0] = 0.5f;
    glBufferSubData(GL_UNIFORM_BUFFER, 0, 4, data);
    rect();
    expect(8, 8, 204, 153, 102, 255, 1, "glBufferSubData between two draws");
    if (align > 1024) fail("the offset 1024 is not allowed: %d", align);
}

static void coreInstances(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    const float corner[8] = {-1, -1, 0, -1, -1, 0, 0, 0}, offset[8] = {0, 0, 1, 0, 0, 1, 1, 1};
    const unsigned char tint[8] = {51, 0, 0, 255, 102, 0, 0, 255};
    const uint16_t index[4] = {100, 101, 102, 103};
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    program((Stages){.vs = V330 "layout(location = 0) in vec2 p; layout(location = 1) in vec2 move; layout(location = 2) in vec4 tint; flat out vec4 k;\n"
                             "void main() { k = tint + vec4(0, float(gl_InstanceID) * 0.2, 0, 0); gl_Position = vec4(p + move, 0, 1); }\n",
                  .fs = V330 "flat in vec4 k; out vec4 o; void main() { o = k; }\n"});
    buffer(GL_ARRAY_BUFFER, corner, sizeof(corner));
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    buffer(GL_ARRAY_BUFFER, offset, sizeof(offset));
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glVertexAttribDivisor(1, 1);
    buffer(GL_ARRAY_BUFFER, tint, sizeof(tint));
    glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, 0);
    glVertexAttribDivisor(2, 2);
    for (GLuint i = 0; i < 3; ++i) glEnableVertexAttribArray(i);
    buffer(GL_ELEMENT_ARRAY_BUFFER, index, sizeof(index));
    const struct { uint32_t count, instances, first, base; } arrays = {4, 4, 0, 0};
    const struct { uint32_t count, instances, first; int32_t base; uint32_t zero; } elements = {4, 4, 0, -100, 0};
    for (int way = 0; way < 4; ++way) {
        const char *const what[] = {"glDrawArraysInstanced", "glDrawElementsInstancedBaseVertex", "glDrawArraysIndirect", "glDrawElementsIndirect"};
        black();
        if (way == 0) glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 4);
        if (way == 1) glDrawElementsInstancedBaseVertex(GL_TRIANGLE_STRIP, 4, GL_UNSIGNED_SHORT, 0, 4, -100);
        if (way == 2) { buffer(GL_DRAW_INDIRECT_BUFFER, &arrays, sizeof(arrays)); glDrawArraysIndirect(GL_TRIANGLE_STRIP, 0); }
        if (way == 3) { buffer(GL_DRAW_INDIRECT_BUFFER, &elements, sizeof(elements)); glDrawElementsIndirect(GL_TRIANGLE_STRIP, GL_UNSIGNED_SHORT, 0); }
        ok(what[way]);
        for (int i = 0; i < 4; ++i) expect(i & 1 ? 50 : 10, i & 2 ? 50 : 10, i < 2 ? 51 : 102, 51 * i, 0, 255, 1, what[way]);
    }
}

static void coreAttributes(void) {
    context(kCore);
    target(GL_RGBA32F, S, S, 0);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    const GLuint p = program((Stages){.vs = V330 "layout(location = 0) in vec4 a; flat out vec4 k;\n"
        "void main() { k = a; gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0, 0, 1); }\n",
        .fs = V330 "flat in vec4 k; out vec4 o; void main() { o = k; }\n"});
    const uint8_t u8[4] = {255, 51, 0, 102};
    const int8_t s8[3] = {-127, 127, 0};
    const uint16_t u16[2] = {65535, 13107}, h[4] = {0x3C00, 0xC000, 0x3800, 0x4200};
    const int16_t s16[2] = {-300, 300};
    const double d[2] = {0.1, -5e9};
    const float f[3] = {7, 8, 9};
    const uint32_t packed = 1023u | 0u << 10 | 512u << 20 | 3u << 30;
    const struct { const char *name; GLint n; GLenum type; GLboolean norm; const void *v; int bytes, stride; float want[4], off; } a[] = {
        {"unsigned bytes, normalized", 4, GL_UNSIGNED_BYTE, 1, u8, 4, 4, {1, 0.2f, 0, 0.4f}, 1e-5f},
        {"GL_BGRA", GL_BGRA, GL_UNSIGNED_BYTE, 1, u8, 4, 4, {0, 0.2f, 1, 0.4f}, 1e-5f},
        {"3 signed bytes, 3 bytes apart", 3, GL_BYTE, 1, s8, 3, 3, {-1, 1, 0, 1}, 1e-5f},
        {"unsigned bytes as numbers", 2, GL_UNSIGNED_BYTE, 0, u8, 2, 7, {255, 51, 0, 1}, 0},
        {"unsigned shorts, normalized", 2, GL_UNSIGNED_SHORT, 1, u16, 4, 4, {1, 0.2f, 0, 1}, 1e-5f},
        {"shorts as numbers, 6 bytes apart", 2, GL_SHORT, 0, s16, 4, 6, {-300, 300, 0, 1}, 0},
        {"half floats", 4, GL_HALF_FLOAT, 0, h, 8, 8, {1, -2, 0.5f, 3}, 0},
        {"floats, 13 bytes apart", 3, GL_FLOAT, 0, f, 12, 13, {7, 8, 9, 1}, 0},
        {"doubles", 2, GL_DOUBLE, 0, d, 16, 16, {0.1f, -5e9f, 0, 1}, 0},
        {"2_10_10_10, normalized", 4, GL_UNSIGNED_INT_2_10_10_10_REV, 1, &packed, 4, 4, {1, 0, 512 / 1023.f, 1}, 1e-5f},
    };
    glEnableVertexAttribArray(0);
    for (int i = 0; i < COUNT(a); ++i) {
        uint8_t data[4 * 16 + 1] = {0};
        for (int k = 0; k < 4; ++k) memcpy(data + 1 * 0 + k * a[i].stride, a[i].v, (size_t)a[i].bytes);
        buffer(GL_ARRAY_BUFFER, data, sizeof(data));
        glVertexAttribPointer(0, a[i].n, a[i].type, a[i].norm, a[i].stride, 0);
        rect();
        expectF(20, 20, a[i].want[0], a[i].want[1], a[i].want[2], a[i].want[3], a[i].off, a[i].name);
    }
    glDisableVertexAttribArray(0);
    glVertexAttrib4f(0, 4, 3, 2, 1);
    rect();
    expectF(20, 20, 4, 3, 2, 1, 0, "glVertexAttrib4f");
    (void)p;
}

static void coreProvoking(void) {
    context(kCore);
    target(GL_RGBA32F, S, S, 0);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    const uint16_t same[4] = {0, 1, 2, 3};
    buffer(GL_ELEMENT_ARRAY_BUFFER, same, sizeof(same));
    program((Stages){.vs = V330 "flat out float k; uniform int fan = 0; void main() { k = float(gl_VertexID); int i = gl_VertexID; if (fan != 0) i = i == 2 ? 3 : i == 3 ? 2 : i;\n"
                             "gl_Position = vec4(vec2(i & 1, i >> 1) * 2.0 - 1.0, 0, 1); }\n",
                  .fs = V330 "flat in float k; out vec4 o; void main() { o = vec4(k); }\n"});
    GLint p;
    glGetIntegerv(GL_CURRENT_PROGRAM, &p);
    // Table 2.13 of OpenGL 4.1, counted from 0. Strip 0 1 2 3: the lower left triangle is 0, the upper right one is 1. Fan: lower right 0, upper left 1.
    const struct { const char *name; GLenum mode, shape; int fan, elements; float first, second; } c[] = {
        {"last, strip", GL_LAST_VERTEX_CONVENTION, GL_TRIANGLE_STRIP, 0, 0, 2, 3}, {"last, strip with indices", GL_LAST_VERTEX_CONVENTION, GL_TRIANGLE_STRIP, 0, 1, 2, 3},
        {"last, fan", GL_LAST_VERTEX_CONVENTION, GL_TRIANGLE_FAN, 1, 0, 2, 3}, {"first, strip", GL_FIRST_VERTEX_CONVENTION, GL_TRIANGLE_STRIP, 0, 0, 0, 1},
        {"first, strip with indices", GL_FIRST_VERTEX_CONVENTION, GL_TRIANGLE_STRIP, 0, 1, 0, 1}, {"first, fan", GL_FIRST_VERTEX_CONVENTION, GL_TRIANGLE_FAN, 1, 0, 1, 2},
        {"last, triangle", GL_LAST_VERTEX_CONVENTION, GL_TRIANGLES, 0, 0, 2, -1}, {"first, triangle", GL_FIRST_VERTEX_CONVENTION, GL_TRIANGLES, 0, 0, 0, -1}};
    for (int i = 0; i < COUNT(c); ++i) {
        glClearColor(-1, -1, -1, -1);
        glClear(GL_COLOR_BUFFER_BIT);
        glProvokingVertex(c[i].mode);
        glUniform1i(at((GLuint)p, "fan"), c[i].fan);
        const int n = c[i].shape == GL_TRIANGLES ? 3 : 4;
        if (c[i].elements) glDrawElements(c[i].shape, n, GL_UNSIGNED_SHORT, 0);
        else glDrawArrays(c[i].shape, 0, n);
        const float a = c[i].first, b = c[i].second;
        expectF(c[i].fan ? 50 : 10, 10, a, a, a, a, 0, c[i].name);
        expectF(c[i].fan ? 10 : 50, 50, b, b, b, b, 0, c[i].name);
    }
}

static void corePoints(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    const char fs[] = V330 "out vec4 o; void main() { o = vec4(1, gl_PointCoord, 1); }\n";
    program((Stages){.vs = V330 "void main() { gl_Position = vec4(0, 0, 0, 1); }\n", .fs = fs});
    const int size[] = {1, 8, 20};
    for (int i = 0; i < 3; ++i) {
        char what[40];
        snprintf(what, sizeof(what), "glPointSize(%d)", size[i]);
        black();
        glPointSize((float)size[i]);
        glDrawArrays(GL_POINTS, 0, 1);
        expectLit(0, 0, S, S, size[i] * size[i], what);
        if (size[i] == 8) {
            expect(28, 35, 255, 16, 16, 255, 1, "gl_PointCoord is (1/16, 1/16) in the upper left pixel");
            expect(35, 28, 255, 239, 239, 255, 1, "gl_PointCoord in the lower right pixel");
        }
    }
    glPointParameteri(GL_POINT_SPRITE_COORD_ORIGIN, GL_LOWER_LEFT);
    glPointSize(8);
    black();
    glDrawArrays(GL_POINTS, 0, 1);
    expect(28, 28, 255, 16, 16, 255, 1, "GL_LOWER_LEFT");
    glPointSize(1);
    glEnable(GL_PROGRAM_POINT_SIZE);
    program((Stages){.vs = V330 "void main() { gl_Position = vec4(0, 0, 0, 1); gl_PointSize = 12.0; }\n", .fs = fs});
    black();
    glDrawArrays(GL_POINTS, 0, 1);
    expectLit(0, 0, S, S, 144, "gl_PointSize = 12");
}

static void coreOutlines(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    const GLuint p = rectProgram(kColourFs);
    colour(p, 1, 1, 1, 1);
    glUniform4f(at(p, "rect"), -0.5f, -0.5f, 0.5f, 0.5f);
    black();
    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    rect();
    const int n = lit(0, 0, S, S);
    if (n < 4 * 30 || n > 6 * 34) fail("GL_LINE: %d pixels for an outline of 4 x 32 and a diagonal", n);
    if (lit(26, 20, 4, 4) + lit(36, 40, 4, 4) != 0) fail("GL_LINE: the inside is filled");
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    black();
    rect();
    expectLit(0, 0, S, S, 32 * 32, "GL_FILL");
    // clip distances: x < 0 goes
    program((Stages){.vs = V330 "out float gl_ClipDistance[1]; void main() { vec2 v = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0; gl_ClipDistance[0] = v.x; gl_Position = vec4(v, 0, 1); }\n",
                  .fs = V330 "out vec4 o; void main() { o = vec4(1); }\n"});
    glEnable(GL_CLIP_DISTANCE0);
    black();
    rect();
    expectLit(0, 0, 32, S, 0, "the clipped half");
    expectLit(32, 0, 32, S, 32 * S, "the half that stays");
    glDisable(GL_CLIP_DISTANCE0);
    glUseProgram(p);
    glUniform4f(at(p, "rect"), -1, -1, 1, 1);
    glEnable(GL_SCISSOR_TEST);
    glScissor(35, 5, 7, 11);
    black();                      // 77 pixels of the white half
    glScissor(3, 5, 7, 1);
    rect();                       // 7 in the black half
    glDisable(GL_SCISSOR_TEST);
    expectLit(32, 0, 32, S, 32 * S - 77, "a clear with a scissor");
    expectLit(0, 0, 32, S, 7, "a draw with a scissor");
}

static void coreRestart(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    const float v[] = {-1, -1, -0.5f, -1, -1, 1, -0.5f, 1, 0.5f, -1, 1, -1, 0.5f, 1, 1, 1};
    const uint16_t i[] = {0, 1, 2, 3, 77, 4, 5, 6, 7};
    program((Stages){.vs = V330 "layout(location = 0) in vec2 p; void main() { gl_Position = vec4(p, 0, 1); }\n", .fs = V330 "out vec4 o; void main() { o = vec4(1); }\n"});
    buffer(GL_ARRAY_BUFFER, v, sizeof(v));
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    buffer(GL_ELEMENT_ARRAY_BUFFER, i, sizeof(i));
    glEnable(GL_PRIMITIVE_RESTART);
    glPrimitiveRestartIndex(77);
    black();
    glDrawElements(GL_TRIANGLE_STRIP, 9, GL_UNSIGNED_SHORT, 0);
    ok("restart");
    expectLit(0, 0, 16, S, 16 * S, "left strip");
    expectLit(16, 0, 32, S, 0, "the gap");
    expectLit(48, 0, 16, S, 16 * S, "right strip");
}

static void coreFeedback(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    GLuint vao, q, written = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    const GLuint p = program((Stages){.vs = V330 "out float a; out vec2 b; flat out int c; uniform float add;\n"
        "void main() { a = float(gl_VertexID) * 1.5 + add; b = vec2(gl_VertexID, -gl_VertexID); c = gl_VertexID * 1000003; gl_Position = vec4(0, 0, 0, 1); }\n",
        .fs = V330 "out vec4 o; void main() { o = vec4(1); }\n", .captured = {"a", "b", "c"}, .captures = 3});
    float got[6 * 4 + 1];
    for (int i = 0; i < COUNT(got); ++i) got[i] = -77;
    glUniform1f(at(p, "add"), 0.25f);
    const GLuint b = buffer(GL_TRANSFORM_FEEDBACK_BUFFER, got, sizeof(got));
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b);
    glGenQueries(1, &q);
    glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, q);
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_POINTS, 0, 5);
    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
    glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    glGetQueryObjectuiv(q, GL_QUERY_RESULT, &written);
    ok("transform feedback");
    if (written != 5) fail("%u primitives written, not 5", written);
    glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof(got), got);
    for (int i = 0; i < 5; ++i) {
        int32_t c;
        memcpy(&c, &got[i * 4 + 3], 4);
        if (got[i * 4] != (float)i * 1.5f + 0.25f || got[i * 4 + 1] != (float)i || got[i * 4 + 2] != (float)-i || c != i * 1000003)
            fail("vertex %d: %g %g %g %d", i, got[i * 4], got[i * 4 + 1], got[i * 4 + 2], c);
    }
    if (got[20] != -77 || got[24] != -77) fail("written behind the fifth vertex");
    expectLit(0, 0, S, S, 0, "GL_RASTERIZER_DISCARD");
    // the captured vertices as input: a point for each, 6 pixels apart
    program((Stages){.vs = V330 "layout(location = 0) in float a; void main() { gl_Position = vec4((a * 4.0 + 0.5) / 32.0 - 1.0, 0.015625, 0, 1); }\n",
                  .fs = V330 "out vec4 o; void main() { o = vec4(1); }\n"});
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glVertexAttribPointer(0, 1, GL_FLOAT, GL_FALSE, 16, 0);
    glEnableVertexAttribArray(0);
    black();
    glDrawArrays(GL_POINTS, 0, 5);
    expectLit(0, 32, S, 1, 5, "five points from the captured buffer");
    for (int i = 0; i < 5; ++i) expectLit(6 * i + 1, 32, 1, 1, 1, "a captured point");
}

static void coreGeometry(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    GLuint vao, q, n = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    program((Stages){.vs = V330 "out float x; void main() { x = float(gl_VertexID); gl_Position = vec4(0, 0, 0, 1); }\n",
                  .gs = V330 "layout(points) in; layout(triangle_strip, max_vertices = 4) out; in float x[]; out vec2 c;\n"
                             "void main() { for (int i = 0; i < 4; ++i) { c = vec2(i & 1, i >> 1); gl_Position = vec4((c + vec2(x[0] * 2.0, 1)) / 2.0 - 1.0 + vec2(0, 0.5), 0, 1); EmitVertex(); } EndPrimitive(); }\n",
                  .fs = V330 "in vec2 c; out vec4 o; void main() { o = vec4(1, c, 1); }\n"});
    black();
    glGenQueries(1, &q);
    glBeginQuery(GL_PRIMITIVES_GENERATED, q);
    glDrawArrays(GL_POINTS, 0, 2);
    glEndQuery(GL_PRIMITIVES_GENERATED);
    glGetQueryObjectuiv(q, GL_QUERY_RESULT, &n);
    ok("geometry shader");
    expectLit(0, 32, 16, 16, 256, "the first square");
    expectLit(16, 0, 16, S, 0, "between them");
    expectLit(32, 32, 16, 16, 256, "the second square");
    expect(4, 36, 255, 72, 72, 255, 1, "4.5 / 16 across and up");
    if (n != 4) fail("%u primitives generated, not 4", n);
    // each instance into its own layer
    GLuint t, f;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_ARRAY, t);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, S, S, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    plainSampling(GL_TEXTURE_2D_ARRAY);
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0);
    complete();
    black();
    program((Stages){.vs = V410 "void main() { gl_Position = vec4(0); }\n",
                  .gs = V410 "layout(points, invocations = 4) in; layout(triangle_strip, max_vertices = 4) out; out float own;\n"
                             "void main() { for (int i = 0; i < 4; ++i) { own = float(gl_InvocationID + 1) * 0.2; gl_Layer = gl_InvocationID; gl_PrimitiveID = gl_InvocationID; gl_Position = vec4(vec2(i & 1, i >> 1) * 2.0 - 1.0, 0, 1); EmitVertex(); } }\n",
                  .fs = V410 "in float own; out vec4 o; void main() { o = vec4(float(gl_PrimitiveID + 1) * 0.2, own, 0, 1); }\n"});
    glDrawArrays(GL_POINTS, 0, 1);
    unsigned char p[4][4];
    for (int i = 0; i < 4; ++i) {
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, i);
        glReadPixels(33, 9, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p[i]);
    }
    for (int i = 0; i < 4; ++i) if (abs(p[i][1] - 51 * (i + 1)) > 1) fail("gl_Layer: layer %d has the picture of %.1f", i, p[i][1] / 51.0 - 1);
    for (int i = 0; i < 4; ++i) if (abs(p[i][0] - 51 * (i + 1)) > 1) fail("gl_PrimitiveID: %.1f in layer %d", p[i][0] / 51.0 - 1, i);
}
static void coreViewports(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    program((Stages){.vs = V410 "void main() { gl_Position = vec4(0); }\n",
                  .gs = V410 "layout(points, invocations = 3) in; layout(triangle_strip, max_vertices = 4) out;\n"
                             "void main() { for (int i = 0; i < 4; ++i) { gl_ViewportIndex = gl_InvocationID; gl_Position = vec4(vec2(i & 1, i >> 1) * 2.0 - 1.0, 0, 1); EmitVertex(); } }\n",
                  .fs = V410 "out vec4 o; void main() { o = vec4(1); }\n"});
    black();
    for (GLuint i = 0; i < 3; ++i) glViewportIndexedf(i, 20.f * (float)i, 0, 10, 10.f * (float)(i + 1));
    glDrawArrays(GL_POINTS, 0, 1);
    ok("glViewportIndexedf");
    for (int i = 0; i < 3; ++i) expectLit(20 * i, 0, 20, S, 100 * (i + 1), "viewport");
}

static void coreTessellation(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    const char vs[] = V410 "out vec2 p; void main() { p = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0; }\n";
    const char tcs[] = V410 "layout(vertices = 4) out; in vec2 p[]; out vec2 q[]; patch out float shade; uniform float level;\n"
        "void main() { q[gl_InvocationID] = p[gl_InvocationID]; if (gl_InvocationID == 0) { shade = 0.4; gl_TessLevelInner[0] = gl_TessLevelInner[1] = level;\n"
        "  for (int i = 0; i < 4; ++i) gl_TessLevelOuter[i] = level; } }\n";
    const char tes[] = V410 "layout(quads, equal_spacing, ccw) in; in vec2 q[]; patch in float shade; out vec3 k;\n"
        "void main() { k = vec3(gl_TessCoord.xy, shade); gl_Position = vec4(mix(mix(q[0], q[1], gl_TessCoord.x), mix(q[2], q[3], gl_TessCoord.x), gl_TessCoord.y), 0, 1); }\n";
    const GLuint p = program((Stages){.vs = vs, .tcs = tcs, .tes = tes, .fs = V410 "in vec3 k; out vec4 o; void main() { o = vec4(k, 1); }\n"});
    glPatchParameteri(GL_PATCH_VERTICES, 4);
    for (int l = 1; l <= 16; l *= 4) {
        black();
        glUniform1f(at(p, "level"), (float)l);
        glDrawArrays(GL_PATCHES, 0, 4);
        ok("GL_PATCHES");
        expect(16, 40, 66, 161, 102, 255, 1, "gl_TessCoord 16.5 / 64, 40.5 / 64");
        expect(63, 0, 253, 2, 102, 255, 1, "the corner");
    }
}

static void coreQueries(void) {
    context(kCore);
    target(GL_RGBA8, S, S, 0);
    const GLuint p = rectProgram(kColourFs);
    GLuint q[4], n = 99;
    colour(p, 1, 1, 1, 1);
    glGenQueries(4, q);
    glUniform4f(at(p, "rect"), -1, -1, -1 + 10 / 32.f, -1 + 7 / 32.f);
    black();
    glBeginQuery(GL_SAMPLES_PASSED, q[0]);
    rect();
    rect();
    glEndQuery(GL_SAMPLES_PASSED);
    glUniform4f(at(p, "rect"), 5, 5, 6, 6);
    glBeginQuery(GL_ANY_SAMPLES_PASSED, q[1]);
    rect();
    glEndQuery(GL_ANY_SAMPLES_PASSED);
    glGetQueryObjectuiv(q[0], GL_QUERY_RESULT, &n);
    if (n != 140) fail("GL_SAMPLES_PASSED is %u, not 2 x 70", n);
    glGetQueryObjectuiv(q[1], GL_QUERY_RESULT, &n);
    if (n != 0) fail("GL_ANY_SAMPLES_PASSED is %u for a draw outside", n);
    glUniform4f(at(p, "rect"), 0, 0, 1, 1);
    glBeginConditionalRender(q[1], GL_QUERY_WAIT);
    rect();
    glEndConditionalRender();
    expectLit(32, 32, 32, 32, 0, "a conditional draw that must not happen");
    glBeginConditionalRender(q[0], GL_QUERY_WAIT);
    rect();
    glEndConditionalRender();
    expectLit(32, 32, 32, 32, 1024, "a conditional draw that must happen");
    GLuint64 ns = 0;
    glBeginQuery(GL_TIME_ELAPSED, q[2]);
    for (int i = 0; i < 50; ++i) rect();
    glEndQuery(GL_TIME_ELAPSED);
    glGetQueryObjectui64v(q[2], GL_QUERY_RESULT, &ns);
    ok("GL_TIME_ELAPSED");
    if (ns > 5000000000ull) fail("50 draws took %llu ns", (unsigned long long)ns);
    say("50 draws: %llu us", (unsigned long long)ns / 1000);
}

// ---- moving data ----

static void coreTransfers(void) {
    context(kCore);
    const Target t = target(GL_RGBA8, S, S, 0);
    rectProgram(V330 "out vec4 o; void main() { o = vec4(gl_FragCoord.xy / 255.0, 0.4, 1); }\n");
    rect();
    unsigned char bgra[4], rgb[3 * 3 * 2], part[8 * 4 * 6];
    glReadPixels(20, 30, 1, 1, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, bgra);
    ok("GL_BGRA");
    if (bgra[0] != 102 || abs(bgra[1] - 30) > 1 || abs(bgra[2] - 20) > 1 || bgra[3] != 255) fail("GL_BGRA: %d %d %d %d", bgra[0], bgra[1], bgra[2], bgra[3]);
    glReadPixels(20, 30, 3, 2, GL_RGB, GL_UNSIGNED_BYTE, rgb);
    if (abs(rgb[15] - 22) > 1 || abs(rgb[16] - 31) > 1 || rgb[17] != 102) fail("GL_RGB: %d %d %d", rgb[15], rgb[16], rgb[17]);
    // a buffer as target, with a wider row and an offset
    memset(part, 7, sizeof(part));
    const GLuint b = buffer(GL_PIXEL_PACK_BUFFER, part, sizeof(part));
    glPixelStorei(GL_PACK_ROW_LENGTH, 8);
    glPixelStorei(GL_PACK_SKIP_ROWS, 1);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 2);
    glReadPixels(40, 50, 3, 4, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    const unsigned char *m = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, sizeof(part), GL_MAP_READ_BIT);
    ok("glMapBufferRange");
    const unsigned char *px = m + ((1 + 3) * 8 + 2 + 2) * 4;
    if (abs(px[0] - 42) > 1 || abs(px[1] - 53) > 1 || px[4] != 7 || m[0] != 7) fail("GL_PIXEL_PACK_BUFFER: %d %d, behind it %d", px[0], px[1], px[4]);
    glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    glPixelStorei(GL_PACK_SKIP_ROWS, 0);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
    // and as source: the same bytes back into the texture, somewhere else
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 8);
    glBindTexture(GL_TEXTURE_2D, t.colour);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 5, 6, 3, 4, GL_RGBA, GL_UNSIGNED_BYTE, (void *)(uintptr_t)((8 + 2) * 4));
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    expect(7, 9, 42, 53, 102, 255, 1, "GL_PIXEL_UNPACK_BUFFER");
    expect(8, 9, 8, 9, 102, 255, 1, "beside it");
    const GLuint copy = texture2d(GL_RGBA8, 16, 16);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 4, 4, 30, 40, 8, 8);
    ok("glCopyTexSubImage2D");
    const int v = level(0, 6, 7, 16, GL_TEXTURE_2D);
    if (abs(v - 32) > 1) fail("glCopyTexSubImage2D: %d, not 32", v);
    (void)copy;
    // buffers
    uint32_t data[64], got[64];
    for (uint32_t i = 0; i < 64; ++i) data[i] = i * 0x01010101u;
    const GLuint from = buffer(GL_COPY_READ_BUFFER, data, sizeof(data)), to = buffer(GL_COPY_WRITE_BUFFER, NULL, sizeof(data));
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 16, 32, 64);
    uint32_t *w = glMapBufferRange(GL_COPY_WRITE_BUFFER, 128, 64, GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_FLUSH_EXPLICIT_BIT);
    if (!w) fail("no mapping to write");
    for (uint32_t i = 0; i < 16; ++i) w[i] = 1000 + i;
    glFlushMappedBufferRange(GL_COPY_WRITE_BUFFER, 0, 64);
    glUnmapBuffer(GL_COPY_WRITE_BUFFER);
    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof(got), got);
    ok("buffers");
    for (uint32_t i = 0; i < 16; ++i) {
        if (got[8 + i] != data[4 + i]) fail("glCopyBufferSubData: word %u is 0x%x", i, got[8 + i]);
        if (got[32 + i] != 1000 + i) fail("glFlushMappedBufferRange: word %u is %u", i, got[32 + i]);
    }
    (void)from;
    (void)to;
    const GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    const GLenum r = glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 2000000000ull);
    if (r != GL_ALREADY_SIGNALED && r != GL_CONDITION_SATISFIED) fail("glClientWaitSync: 0x%04x", r);
}

static void coreBlit(void) {
    context(kCore);
    const Target a = target(GL_RGBA8, S, S, GL_DEPTH_COMPONENT24);
    GLuint p = rectProgram(V330 "out vec4 o; void main() { o = vec4(gl_FragCoord.xy / 255.0 * 2.0, 0, 1); gl_FragDepth = gl_FragCoord.x / 128.0; }\n");
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    rect();
    const Target b = target(GL_RGBA8, S, S, GL_DEPTH_COMPONENT24);
    black();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, a.fbo);
    glBlitFramebuffer(8, 8, 24, 24, 0, 0, 32, 32, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBlitFramebuffer(0, 0, 32, 32, 64, 64, 32, 32, GL_COLOR_BUFFER_BIT, GL_NEAREST);          // turned over in both directions
    glBlitFramebuffer(0, 0, 32, 32, 32, 0, 64, 32, GL_COLOR_BUFFER_BIT, GL_LINEAR);
    glBlitFramebuffer(0, 0, S, S, 0, 0, S, S, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    ok("glBlitFramebuffer");
    glBindFramebuffer(GL_FRAMEBUFFER, b.fbo);
    expect(10, 20, 27, 37, 0, 255, 1, "twice as large: from (13,18)");
    expect(60, 40, 7, 47, 0, 255, 1, "turned over: from (3,23)");
    expect(40, 5, 17, 11, 0, 255, 1, "linear, same size: from (8,5)");
    float d = 0;
    glReadPixels(40, 5, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    if (fabsf(d - 40.5f / 128) > 1e-4f) fail("depth after the blit is %g, not %g", d, 40.5f / 128);
    (void)p;
}

static void *shareThread(void *context) {
    contextUse(context);
    GLint t = 0;
    (void)t;
    target(GL_RGBA8, S, S, 0);
    rectProgram(V330 "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = texture(t, uv).gbra; }\n");
    glBindTexture(GL_TEXTURE_2D, 1);
    rect();
    expect(9, 9, 80, 120, 40, 255, 0, "a texture of the other context");
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, "\x01\x02\x03\x04");
    glFinish();
    contextUse(NULL);
    return NULL;
}
static void coreShared(void) {
    context(kCore);
    const unsigned char c[4] = {40, 80, 120, 255};
    const GLuint t = texture2d(GL_RGBA8, 1, 1);
    if (t != 1) skip("the first texture has the number %u", t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, c);
    glFinish();
    pthread_t thread;
    if (pthread_create(&thread, NULL, shareThread, contextShared()) != 0) fail("pthread_create");
    pthread_join(thread, NULL);
    glBindTexture(GL_TEXTURE_2D, t);
    const int v = level(0, 0, 0, 1, GL_TEXTURE_2D);
    if (v != 1) fail("the other context wrote 1, this one reads %d", v);
}

#ifdef __APPLE__
#include <IOSurface/IOSurface.h>
#include <OpenGL/CGLIOSurface.h>
static void coreIosurface(void) {
    context(kCore);
    const int32_t w = S, h = S, bytes = 4, format = 'BGRA';
    const void *keys[] = {kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement, kIOSurfacePixelFormat};
    const void *values[] = {CFNumberCreate(NULL, kCFNumberSInt32Type, &w), CFNumberCreate(NULL, kCFNumberSInt32Type, &h),
                            CFNumberCreate(NULL, kCFNumberSInt32Type, &bytes), CFNumberCreate(NULL, kCFNumberSInt32Type, &format)};
    const IOSurfaceRef s = IOSurfaceCreate(CFDictionaryCreate(NULL, keys, values, 4, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks));
    if (!s) fail("IOSurfaceCreate");
    GLuint t, f;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_RECTANGLE, t);
    const CGLError e = CGLTexImageIOSurface2D(CGLGetCurrentContext(), GL_TEXTURE_RECTANGLE, GL_RGBA8, S, S, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, s, 0);
    if (e != kCGLNoError) fail("CGLTexImageIOSurface2D: %s", CGLErrorString(e));
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_RECTANGLE, t, 0);
    complete();
    glViewport(0, 0, S, S);
    const GLuint p = rectProgram(kColourFs);
    colour(p, 0.2f, 0.4f, 0.6f, 1);
    rect();
    glFinish();
    IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
    const uint8_t *px = (const uint8_t *)IOSurfaceGetBaseAddress(s) + 9 * IOSurfaceGetBytesPerRow(s) + 9 * 4;
    if (abs(px[0] - 153) > 1 || abs(px[1] - 102) > 1 || abs(px[2] - 51) > 1) fail("the surface holds %d %d %d, not 153 102 51", px[0], px[1], px[2]);
    IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
}
#else
static void coreIosurface(void) { skip("only on macOS"); }
#endif

// ---------------------------------------------------------------- 2.1

static void legacy(void) {        // one unit is one pixel
    context(kLegacy);
    target(GL_RGBA8, S, S, 0);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, S, 0, S, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    black();
}
static void quad(float x, float y, float w, float h) {
    glBegin(GL_QUADS);
    glTexCoord2f(0, 0); glVertex2f(x, y);
    glTexCoord2f(1, 0); glVertex2f(x + w, y);
    glTexCoord2f(1, 1); glVertex2f(x + w, y + h);
    glTexCoord2f(0, 1); glVertex2f(x, y + h);
    glEnd();
}

static void oldStrings(void) { strings(kLegacy, 2, 1); }
static void oldTriangle(void) {
    legacy();
    glBegin(GL_TRIANGLES);
    glColor3f(1, 0, 0); glVertex2f(0, 0);
    glColor3f(0, 1, 0); glVertex2f(S, 0);
    glColor3f(0, 0, 1); glVertex2f(0, S);
    glEnd();
    expect(16, 16, 124, 66, 66, 255, 1, "smooth");
    expect(63, 63, 0, 0, 0, 255, 0, "outside");
    glShadeModel(GL_FLAT);
    glBegin(GL_TRIANGLES);
    glColor3f(1, 0, 0); glVertex2f(0, 0);
    glColor3f(0, 1, 0); glVertex2f(S, 0);
    glColor3f(0, 0, 1); glVertex2f(0, S);
    glEnd();
    expect(16, 16, 0, 0, 255, 255, 0, "GL_FLAT takes the last corner");
    glBegin(GL_QUADS);
    glColor3f(1, 0, 0); glVertex2f(0, 0); glVertex2f(S, 0); glVertex2f(S, S);
    glColor3f(0, 1, 0); glVertex2f(0, S);
    glEnd();
    expect(5, 40, 0, 255, 0, 255, 0, "a flat quad, upper left");
    expect(40, 5, 0, 255, 0, 255, 0, "a flat quad, lower right");
}
static void oldMatrix(void) {
    legacy();
    const GLuint list = glGenLists(1);
    glNewList(list, GL_COMPILE);
    quad(0, 0, 10, 4);
    glEndList();
    glColor3f(1, 1, 1);
    glPushMatrix();
    glTranslatef(30, 20, 0);
    glRotatef(90, 0, 0, 1);       // 10 across and 4 up becomes 4 to the left and 10 up
    glCallList(list);
    glPopMatrix();
    expectLit(0, 0, S, S, 40, "all of it");
    expectLit(26, 20, 4, 10, 40, "where it is");
    glScalef(2, 2, 1);
    const float v[] = {0, 0, 3, 0, 3, 3, 0, 3};
    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(2, GL_FLOAT, 0, v);
    glDrawArrays(GL_POLYGON, 0, 4);
    expectLit(0, 0, 8, 8, 36, "client arrays, a polygon, scaled by 2");
}
static void oldTexture(void) {
    legacy();
    const unsigned char p[16] = {200, 100, 50, 255, 0, 0, 0, 255, 0, 0, 0, 255, 100, 200, 50, 128};
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, p);
    plainSampling(GL_TEXTURE_2D);
    glEnable(GL_TEXTURE_2D);
    glColor4f(0.5f, 0.5f, 1, 1);
    quad(0, 0, S, S);
    expect(5, 5, 100, 50, 50, 255, 1, "GL_MODULATE");
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    quad(0, 0, S, S);
    expect(5, 5, 200, 100, 50, 255, 0, "GL_REPLACE");
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_ADD);
    quad(0, 0, S, S);
    expect(5, 5, 255, 228, 255, 255, 1, "GL_ADD");
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_ALPHA_TEST);
    glAlphaFunc(GL_GREATER, 0.6f);
    quad(0, 0, S, S);
    expect(5, 5, 200, 100, 50, 255, 0, "the alpha test lets 1 through");
    expect(50, 50, 0, 0, 0, 255, 0, "and stops 0.5");
    glDisable(GL_ALPHA_TEST);
    // two units: the second multiplies
    const unsigned char half[4] = {128, 128, 128, 255};
    GLuint t2;
    glGenTextures(1, &t2);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, t2);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, half);
    plainSampling(GL_TEXTURE_2D);
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    quad(0, 0, S, S);
    expect(5, 5, 100, 50, 25, 255, 1, "two texture units");
    // formats that only the old profile has
    glDisable(GL_TEXTURE_2D);
    glActiveTexture(GL_TEXTURE0);
    const unsigned char la[2] = {90, 210};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE8_ALPHA8, 1, 1, 0, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, la);
    quad(0, 0, S, S);
    expect(5, 5, 90, 90, 90, 210, 0, "GL_LUMINANCE_ALPHA");
    glColor4f(1, 0, 0, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_ALPHA8, 1, 1, 0, GL_ALPHA, GL_UNSIGNED_BYTE, la);
    quad(0, 0, S, S);
    expect(5, 5, 255, 0, 0, 90, 0, "GL_ALPHA with GL_REPLACE keeps the colour");
}
static void oldLight(void) {
    legacy();
    const float white[4] = {1, 1, 1, 1}, none[4] = {0, 0, 0, 1}, dir[4] = {0, 0, 1, 0}, front[4] = {0.4f, 0.2f, 1, 1}, back[4] = {0, 1, 0, 1};
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, none);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, white);
    glLightfv(GL_LIGHT0, GL_AMBIENT, none);
    glLightfv(GL_LIGHT0, GL_SPECULAR, none);
    glLightfv(GL_LIGHT0, GL_POSITION, dir);
    glMaterialfv(GL_FRONT, GL_DIFFUSE, front);
    glMaterialfv(GL_BACK, GL_DIFFUSE, back);
    glNormal3f(0, 0, 1);
    quad(0, 0, S, S);
    expect(9, 9, 102, 51, 255, 255, 1, "light from the front");
    glNormal3f(0.8f, 0, 0.6f);
    quad(0, 0, S, S);
    expect(9, 9, 61, 31, 153, 255, 1, "light from the side: 0.6");
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, 1);
    glNormal3f(0, 0, -1);
    glBegin(GL_TRIANGLES);        // clockwise: its back
    glVertex2f(0, 0); glVertex2f(0, S); glVertex2f(S, 0);
    glEnd();
    expect(9, 9, 0, 255, 0, 255, 1, "GL_LIGHT_MODEL_TWO_SIDE");
    glDisable(GL_LIGHTING);
    // fog: a quarter of the way
    const float blue[4] = {0, 0, 1, 1};
    glEnable(GL_FOG);
    glFogi(GL_FOG_MODE, GL_LINEAR);
    glFogf(GL_FOG_START, 0);
    glFogf(GL_FOG_END, 1);
    glFogfv(GL_FOG_COLOR, blue);
    glColor3f(1, 0, 0);
    glTranslatef(0, 0, -0.25f);
    quad(0, 0, S, S);
    expect(9, 9, 191, 0, 64, 255, 1, "linear fog");
}
static void oldLines(void) {
    legacy();
    glColor3f(1, 1, 1);
    const int width[] = {1, 2, 5, 10};
    for (int i = 0; i < COUNT(width); ++i) {
        char what[40];
        const float y = width[i] & 1 ? 32.5f : 32;
        snprintf(what, sizeof(what), "glLineWidth(%d)", width[i]);
        glClear(GL_COLOR_BUFFER_BIT);
        glLineWidth((float)width[i]);
        glBegin(GL_LINES);
        glVertex2f(8, y); glVertex2f(56, y);
        glEnd();
        expectLit(32, 0, 1, S, width[i], what);
        glClear(GL_COLOR_BUFFER_BIT);
        glBegin(GL_LINES);
        glVertex2f(y, 8); glVertex2f(y, 56);
        glEnd();
        expectLit(0, 32, S, 1, width[i], what);
    }
}
static void oldStipple(void) {
    legacy();
    glColor3f(1, 1, 1);
    glEnable(GL_LINE_STIPPLE);
    glLineStipple(1, 0x00FF);
    glBegin(GL_LINES);
    glVertex2f(0, 9.5f); glVertex2f(S, 9.5f);
    glEnd();
    unsigned long long line = 0;                                          // bit 0 is the leftmost pixel
    for (int x = 0; x < S; ++x) line |= (unsigned long long)(lit(x, 9, 1, 1) != 0) << x;
    glDisable(GL_LINE_STIPPLE);
    unsigned char mask[128];
    for (int i = 0; i < 128; ++i) mask[i] = i / 4 % 2 ? 0x00 : 0xFF;       // every other row
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_POLYGON_STIPPLE);
    glPolygonStipple(mask);
    quad(0, 0, S, S);
    expectLit(0, 0, S, S, S * S / 2, "a polygon with half of its rows");
    expectLit(0, 2, S, 1, S, "row 2");
    expectLit(0, 3, S, 1, 0, "row 3");
    if (line != 0x00FF00FF00FF00FFull) fail("line pattern 00ff: the pixels of the line are %016llx, not 00ff00ff00ff00ff", line);
}
static void oldPoints(void) {
    legacy();
    glColor3f(1, 1, 1);
    const int size[] = {1, 4, 9};
    for (int i = 0; i < 3; ++i) {
        char what[40];
        const float at = size[i] & 1 ? 32.5f : 32;
        snprintf(what, sizeof(what), "glPointSize(%d)", size[i]);
        glClear(GL_COLOR_BUFFER_BIT);
        glPointSize((float)size[i]);
        glBegin(GL_POINTS);
        glVertex2f(at, at);
        glEnd();
        expectLit(0, 0, S, S, size[i] * size[i], what);
    }
}
static void oldPixels(void) {
    legacy();
    unsigned char p[8 * 8 * 4];
    fill(p, 64, 10, 200, 30);
    glRasterPos2i(20, 30);
    glDrawPixels(8, 8, GL_RGBA, GL_UNSIGNED_BYTE, p);
    expect(20, 30, 10, 200, 30, 255, 0, "glDrawPixels, its first pixel");
    expect(27, 37, 10, 200, 30, 255, 0, "its last");
    expect(28, 38, 0, 0, 0, 255, 0, "beside it");
    const unsigned char bits[8] = {0xFF, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0xFF};
    glColor3f(1, 1, 1);
    glRasterPos2i(40, 40);
    glBitmap(8, 8, 0, 0, 0, 0, bits);
    expectLit(40, 40, 8, 8, 28, "glBitmap");
    glRasterPos2i(0, 50);
    glCopyPixels(40, 40, 8, 8, GL_COLOR);
    expectLit(0, 50, 8, 8, 28, "glCopyPixels");
}
static void oldShader(void) {
    legacy();
    const unsigned char texel[4] = {100, 200, 50, 255};
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    plainSampling(GL_TEXTURE_2D);
    const GLuint p = program((Stages){.vs = "#version 120\nattribute float more; varying vec4 k; uniform float add;\n"
        "void main() { gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex; gl_TexCoord[0] = gl_MultiTexCoord0; k = gl_Color + vec4(add + more, 0.0, 0.0, 0.0); }\n",
        .fs = "#version 120\nuniform sampler2D t; varying vec4 k; void main() { gl_FragColor = vec4(k.r, texture2D(t, gl_TexCoord[0].st).g, k.b, 1.0); }\n"});
    glUniform1f(at(p, "add"), 0.2f);
    const GLint more = glGetAttribLocation(p, "more");
    if (more < 0) fail("no attribute");
    glVertexAttrib1f((GLuint)more, 0.2f);
    glColor3f(0.2f, 0, 0.8f);
    quad(8, 8, 32, 32);
    expect(20, 20, 153, 200, 204, 255, 1, "GLSL 1.20");
    expect(44, 20, 0, 0, 0, 255, 0, "outside");
}
static void oldAssembly(void) {
    legacy();
    if (!strstr((const char *)glGetString(GL_EXTENSIONS), "GL_ARB_fragment_program")) skip("no GL_ARB_fragment_program");
    static const char text[] = "!!ARBfp1.0\nPARAM half = { 0.5, 0.25, 1.0, 1.0 };\nMUL result.color, fragment.color, half;\nEND\n";
    GLuint p;
    glGenProgramsARB(1, &p);
    glBindProgramARB(GL_FRAGMENT_PROGRAM_ARB, p);
    glProgramStringARB(GL_FRAGMENT_PROGRAM_ARB, GL_PROGRAM_FORMAT_ASCII_ARB, (GLsizei)strlen(text), text);
    ok("glProgramStringARB");
    glEnable(GL_FRAGMENT_PROGRAM_ARB);
    glColor3f(0.8f, 0.8f, 0.2f);
    quad(0, 0, S, S);
    expect(20, 20, 102, 51, 51, 255, 1, "GL_ARB_fragment_program");
}

const GlcheckCase kGlCases[] = {
    {"gl21-strings", oldStrings, "no OpenGL 2.1 context"},
    {"gl21-triangle", oldTriangle, "fixed function, smooth and flat"},
    {"gl21-matrix", oldMatrix, "matrices, display lists, client arrays"},
    {"gl21-texture", oldTexture, "texture units and environments, alpha test"},
    {"gl21-light", oldLight, "lighting, two sides, fog"},
    {"gl21-lines", oldLines, "wide lines: setLineWidth: of the driver"},
    {"gl21-points", oldPoints, "point size: setPointSize: of the driver"},
    {"gl21-stipple", oldStipple, "line and polygon patterns"},
    {"gl21-pixels", oldPixels, "glDrawPixels, glBitmap"},
    {"gl21-glsl120", oldShader, "GLSL 1.20"},
    {"gl21-arbfp", oldAssembly, "assembly programs"},
    {"gl41-strings", coreStrings, "no OpenGL 4.1 context"},
    {"gl41-triangle", coreTriangle, "vertex and index buffers"},
    {"gl41-versions", coreVersions, "GLSL 1.50, 3.30, 4.00, 4.10"},
    {"gl41-logic", coreLogic, "loops and integers in shaders"},
    {"gl41-fragcoord", coreFragCoord, "which way is up, faces, culling"},
    {"gl41-depth", coreDepth, "clip range, depth test, offset"},
    {"gl41-stencil", coreStencil, "stencil"},
    {"gl41-blend", coreBlend, "blending, logic operations, masks, two sources"},
    {"gl41-float", coreFloat, "float targets"},
    {"gl41-integer", coreInteger, "integer targets and textures"},
    {"gl41-targets", coreTargets, "four targets at once"},
    {"gl41-srgb", coreSrgb, "sRGB"},
    {"gl41-samples", coreSamples, "4 samples, resolve, sample mask"},
    {"gl41-coverage", coreCoverage, "glSampleCoverage: sampleCoverage of the driver"},
    {"gl41-sampletex", coreSampleTexture, "multisample textures"},
    {"gl41-formats", coreFormats, "texture formats"},
    {"gl41-compressed", coreCompressed, "compressed textures"},
    {"gl41-kinds", coreKinds, "arrays, 3D, cubes, rectangles, buffers"},
    {"gl41-sampling", coreSampling, "filters, wrap modes, swizzle, sampler objects"},
    {"gl41-border", coreBorder, "border colours other than black and white"},
    {"gl41-shadow", coreShadow, "depth comparison"},
    {"gl41-mip-small", coreMipmapSmall, "glGenerateMipmap: canGenerateMipmapLevels of the driver"},
    {"gl41-mip-large", coreMipmapLarge, "glGenerateMipmap, 1024 x 1024"},
    {"gl41-mip-odd", coreMipmapOdd, "glGenerateMipmap, 96 x 48"},
    {"gl41-mip-float", coreMipmapFloat, "glGenerateMipmap, half floats"},
    {"gl41-mip-layers", coreMipmapLayers, "glGenerateMipmap, an array"},
    {"gl41-gather", coreGather, "textureGather, textureQueryLod"},
    {"gl41-uniforms", coreUniforms, "uniform blocks"},
    {"gl41-instances", coreInstances, "instances, indirect draws, base vertex"},
    {"gl41-attributes", coreAttributes, "vertex formats, unaligned ones too"},
    {"gl41-provoking", coreProvoking, "flat values: the first or the last vertex"},
    {"gl41-points", corePoints, "point size and gl_PointCoord"},
    {"gl41-outlines", coreOutlines, "polygon mode, clip distance, scissor"},
    {"gl41-restart", coreRestart, "primitive restart with any index"},
    {"gl41-feedback", coreFeedback, "transform feedback"},
    {"gl41-geometry", coreGeometry, "geometry shaders, layers"},
    {"gl41-viewports", coreViewports, "gl_ViewportIndex"},
    {"gl41-tessellation", coreTessellation, "tessellation"},
    {"gl41-queries", coreQueries, "occlusion and time queries"},
    {"gl41-transfers", coreTransfers, "pixel buffers, mapping, copies, fences"},
    {"gl41-blit", coreBlit, "glBlitFramebuffer"},
    {"gl41-shared", coreShared, "two contexts, two threads"},
    {"gl41-iosurface", coreIosurface, "an IOSurface as target"},
    {NULL, NULL, NULL},
};

// ---------------------------------------------------------------- how fast

static void bench(const char *unit, double each, void (*frame)(void)) {
    frame();
    glFinish();
    int n = 0;
    const double start = seconds();
    double took = 0;
    while (took < 1.0) {
        frame();
        glFinish();
        ++n;
        took = seconds() - start;
    }
    ok("benchmark");
    say("%.4g %s", each * n / took, unit);
}
static GLint gColour;
static void frameFill(void) { for (int i = 0; i < 32; ++i) rect(); }
static void benchFill(void) {
    context(kCore);
    const GLuint t = texture2d(GL_RGBA8, 256, 256);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    target(GL_RGBA8, 1024, 1024, 0);
    glBindTexture(GL_TEXTURE_2D, t);
    rectProgram(V330 "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = texture(t, uv) + vec4(0.01); }\n");
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    bench("Gpixel/s, textured and blended", 32 * 1024. * 1024. / 1e9, frameFill);
}
static void benchShader(void) {
    context(kCore);
    target(GL_RGBA8, 512, 512, 0);
    rectProgram(V330 "in vec2 uv; out vec4 o; void main() { vec2 c = uv * 2.0 - vec2(1.5, 1.0), z = vec2(0); int i = 0;\n"
                     "for (; i < 256; ++i) { z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c; if (dot(z, z) > 1e6) z = c; } o = vec4(z, float(i), 1); }\n");
    bench("G iterations/s in a fragment shader", 512. * 512. * 256. / 1e9, rect);
}
static void frameDraws(void) {
    static float f;
    for (int i = 0; i < 2000; ++i) {
        glUniform4f(gColour, f, f, f, 1);
        glDrawArrays(GL_TRIANGLES, i % 60, 3);
        f = f > 0.9f ? 0 : f + 0.001f;
    }
}
static void draws(bool flat) {
    context(kCore);
    target(GL_RGBA8, 256, 256, 0);
    GLuint vao;
    float v[63 * 2];
    for (int i = 0; i < 126; ++i) v[i] = (float)((i * 37) % 64) / 256.f - 0.1f;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    buffer(GL_ARRAY_BUFFER, v, sizeof(v));
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    const GLuint q = flat ? program((Stages){.vs = V330 "layout(location = 0) in vec2 p; flat out float k; void main() { k = p.x; gl_Position = vec4(p, 0, 1); }\n",
                                    .fs = V330 "uniform vec4 colour; flat in float k; out vec4 o; void main() { o = colour + k; }\n"})
                    : program((Stages){.vs = V330 "layout(location = 0) in vec2 p; out float k; void main() { k = p.x; gl_Position = vec4(p, 0, 1); }\n",
                                    .fs = V330 "uniform vec4 colour; in float k; out vec4 o; void main() { o = colour + k; }\n"});
    gColour = at(q, "colour");
    bench("thousand draws/s", 2, frameDraws);
}
static void benchDraws(void) { draws(false); }
static void benchFlat(void) { draws(true); }
static void frameUpload(void) {
    static unsigned char *p;
    if (!p) p = calloc(1024 * 1024, 4);
    p[5]++;
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1024, 1024, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, p);
    rect();
}
static void benchUpload(void) {
    context(kCore);
    const GLuint t = texture2d(GL_RGBA8, 1024, 1024);
    target(GL_RGBA8, S, S, 0);
    glBindTexture(GL_TEXTURE_2D, t);
    rectProgram(V330 "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = texture(t, uv); }\n");
    bench("GB/s with glTexSubImage2D", 4 * 1024. * 1024. / 1e9, frameUpload);
}
static void frameVertices(void) { glDrawElements(GL_TRIANGLES, 6 * 255 * 255, GL_UNSIGNED_SHORT, 0); }
static void benchVertices(void) {
    context(kCore);
    target(GL_RGBA8, 512, 512, 0);
    GLuint vao;
    uint16_t *i = malloc(6 * 255 * 255 * 2), *w = i;
    for (int y = 0; y < 255; ++y) for (int x = 0; x < 255; ++x) {
        const uint16_t a = (uint16_t)(y * 256 + x);
        *w++ = a; *w++ = (uint16_t)(a + 1); *w++ = (uint16_t)(a + 256); *w++ = (uint16_t)(a + 1); *w++ = (uint16_t)(a + 257); *w++ = (uint16_t)(a + 256);
    }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    buffer(GL_ELEMENT_ARRAY_BUFFER, i, 6 * 255 * 255 * 2);
    program((Stages){.vs = V330 "void main() { gl_Position = vec4(vec2(gl_VertexID & 255, gl_VertexID >> 8) / 128.0 - 1.0, 0, 1); }\n", .fs = V330 "out vec4 o; void main() { o = vec4(1); }\n"});
    bench("million triangles/s", 2 * 255 * 255 / 1e6, frameVertices);
}
extern void benchCompute(void);
const GlcheckCase kBenchCases[] = {
    {"bench-fill", benchFill, "1024 x 1024, 32 layers"},
    {"bench-shader", benchShader, "arithmetic"},
    {"bench-draws", benchDraws, "small draws"},
    {"bench-flat", benchFlat, "small draws with flat values: the renderer's extra pass"},
    {"bench-upload", benchUpload, "texture upload"},
    {"bench-vertices", benchVertices, "triangles"},
    {"bench-opencl", benchCompute, "OpenCL"},
    {NULL, NULL, NULL},
};
