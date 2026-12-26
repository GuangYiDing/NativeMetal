// SPDX-License-Identifier: BSD-2-Clause-Patent
// nm-glcheck: does OpenGL and OpenCL work, and does the GPU do it? See README.md.
//
//   glcheck               all cases, one line each, and one line with the verdict at the end
//   glcheck <name>...     only the cases whose names begin like that (gl41-mip, cl-, win-)
//   --software            Apple's software renderer, whatever is there
//   --bench               only the benchmarks, on both renderers if there are two
//   --list                the names
//
// Each case runs in a process of its own, so a crash or a hang costs one line. That and the login session it needs (CGL asks the window
// server which GPU belongs to the screen) are as in juniorWee's baldur-gl-test (y700-gen5-macos); the code is new.
// Exit status: 0 all right and on the GPU, 1 something failed, 2 all right but in software, 3 no OpenGL.
#include "glcheck.h"
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

extern char **environ;
bool gSoftware;
static char gSaid[800];

double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

// ---- in the case's process ----

static void finish(const char *how, const char *text) __attribute__((noreturn));
static void finish(const char *how, const char *text) {
    char line[1500];
    int n = snprintf(line, sizeof(line), "\n@%s ", how);
    for (; *text != '\0' && n < (int)sizeof(line) - 2; ++text) line[n++] = *text == '\n' ? ' ' : *text;
    line[n++] = '\n';
    fflush(stdout);
    if (write(1, line, (size_t)n) < 0) _exit(9);
    _exit(0);
}
void fail(const char *format, ...) {
    char text[1200];
    va_list a;
    va_start(a, format);
    vsnprintf(text, sizeof(text), format, a);
    va_end(a);
    finish("FAIL", text);
}
void skip(const char *format, ...) {
    char text[1200];
    va_list a;
    va_start(a, format);
    vsnprintf(text, sizeof(text), format, a);
    va_end(a);
    finish("SKIP", text);
}
void say(const char *format, ...) {
    const size_t n = strlen(gSaid);
    va_list a;
    va_start(a, format);
    vsnprintf(gSaid + n, sizeof(gSaid) - n, format, a);
    va_end(a);
}

#ifdef __APPLE__
static CGLPixelFormatObj gFormat;
void context(int profile) {
    CGLPixelFormatAttribute want[16];
    GLint n = 0;
    int i = 0;
    CGLContextObj c = NULL;
    want[i++] = kCGLPFAColorSize;
    want[i++] = (CGLPixelFormatAttribute)24;
    want[i++] = kCGLPFAAlphaSize;
    want[i++] = (CGLPixelFormatAttribute)8;
    want[i++] = kCGLPFAAllowOfflineRenderers;
    want[i++] = kCGLPFAOpenGLProfile;
    want[i++] = (CGLPixelFormatAttribute)(profile == kCore ? kCGLOGLPVersion_GL4_Core : kCGLOGLPVersion_Legacy);
    if (gSoftware) {
        want[i++] = kCGLPFARendererID;
        want[i++] = (CGLPixelFormatAttribute)kCGLRendererGenericFloatID;
    }
    want[i] = (CGLPixelFormatAttribute)0;
    CGLError e = CGLChoosePixelFormat(want, &gFormat, &n);
    if (e != kCGLNoError || !gFormat) fail("CGLChoosePixelFormat: %s", e != kCGLNoError ? CGLErrorString(e) : "nothing fits");
    e = CGLCreateContext(gFormat, NULL, &c);
    if (e != kCGLNoError) fail("CGLCreateContext: %s", CGLErrorString(e));
    contextUse(c);
}
void *contextShared(void) {
    CGLContextObj c = NULL;
    const CGLError e = CGLCreateContext(gFormat, CGLGetCurrentContext(), &c);
    if (e != kCGLNoError) fail("CGLCreateContext with a partner: %s", CGLErrorString(e));
    return c;
}
void contextUse(void *c) {
    const CGLError e = CGLSetCurrentContext(c);
    if (e != kCGLNoError) fail("CGLSetCurrentContext: %s", CGLErrorString(e));
}
void *contextNow(void) { return CGLGetCurrentContext(); }
#else
#include <EGL/eglext.h>
static EGLDisplay gDisplay;
static EGLConfig gConfig;
static EGLContext make(int profile, EGLContext partner) {
    const EGLint old[] = {EGL_CONTEXT_MAJOR_VERSION, 2, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
    const EGLint core[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 1, EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
    const EGLContext c = eglCreateContext(gDisplay, gConfig, partner, profile == kCore ? core : old);
    if (c == EGL_NO_CONTEXT) fail("eglCreateContext: 0x%x", eglGetError());
    return c;
}
void context(int profile) {
    const EGLint want[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
    EGLint n = 0;
    gDisplay = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    if (!eglInitialize(gDisplay, NULL, NULL) || !eglBindAPI(EGL_OPENGL_API) || !eglChooseConfig(gDisplay, want, &gConfig, 1, &n) || n == 0) fail("EGL: 0x%x", eglGetError());
    contextUse(make(profile, EGL_NO_CONTEXT));
}
void *contextShared(void) { return make(kCore, eglGetCurrentContext()); }
void contextUse(void *c) {
    eglBindAPI(EGL_OPENGL_API);
    if (!eglMakeCurrent(gDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, c)) fail("eglMakeCurrent: 0x%x", eglGetError());
}
void *contextNow(void) { return eglGetCurrentContext(); }
const GlcheckCase kWindowCases[] = {{NULL, NULL, NULL}};
#endif

// ---- the parent ----

enum { kPass, kFail, kCrash, kHang, kSkip, kResults };
static int gCount[kResults];

static int child(const char *self, const char *name, bool software, int limit, char *text, size_t size) {
    int p[2], status = 0;
    pid_t pid = 0;
    char out[8192];
    size_t n = 0;
    posix_spawn_file_actions_t f;
    char *const argv[] = {(char *)self, "--case", (char *)name, software ? "--software" : NULL, NULL};
    text[0] = '\0';
    if (pipe(p) != 0) return kFail;
    fcntl(p[0], F_SETFD, FD_CLOEXEC);
    posix_spawn_file_actions_init(&f);
    posix_spawn_file_actions_adddup2(&f, p[1], 1);
    posix_spawn_file_actions_adddup2(&f, p[1], 2);
    posix_spawn_file_actions_addclose(&f, p[1]);
    const int e = posix_spawn(&pid, self, &f, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&f);
    close(p[1]);
    if (e != 0) {
        snprintf(text, size, "cannot start: %s", strerror(e));
        close(p[0]);
        return kFail;
    }
    const double end = seconds() + limit;
    bool hung = false;
    for (;;) {
        struct pollfd w = {p[0], POLLIN, 0};
        const double left = end - seconds();
        if (left <= 0) { hung = true; break; }
        if (poll(&w, 1, (int)(left * 1000) + 1) <= 0) continue;
        if (n > sizeof(out) - 1024) { memmove(out, out + n - 2048, 2048); n = 2048; }       // only the end matters
        const ssize_t got = read(p[0], out + n, sizeof(out) - 1 - n);
        if (got <= 0) break;
        n += (size_t)got;
    }
    close(p[0]);
    if (hung) kill(pid, SIGKILL);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    out[n] = '\0';
    char *said = NULL;
    for (char *s = strstr(out, "\n@"); s; s = strstr(s + 1, "\n@")) said = s + 2;
    if (said && !hung) {
        char *stop = strchr(said, '\n');
        if (stop) *stop = '\0';
        snprintf(text, size, "%s", said + 5);
        return strncmp(said, "PASS", 4) == 0 ? kPass : strncmp(said, "SKIP", 4) == 0 ? kSkip : kFail;
    }
    char *last = out + (n > 300 ? n - 300 : 0);
    for (char *c = last; *c; ++c) if (*c == '\n') *c = ' ';
    if (hung) snprintf(text, size, "no answer within %d s. %s", limit, last);
    else if (WIFSIGNALED(status)) snprintf(text, size, "signal %d (%s). %s", WTERMSIG(status), strsignal(WTERMSIG(status)), last);
    else snprintf(text, size, "ended with %d. %s", WEXITSTATUS(status), last);
    return hung ? kHang : kCrash;
}

static const GlcheckCase *const kLists[] = {kGlCases, kClCases, kWindowCases, kBenchCases};
enum { kLastList = 3 };

static bool wanted(const char *name, char **only, int n) {
    for (int i = 0; i < n; ++i) if (strncmp(name, only[i], strlen(only[i])) == 0) return true;
    return n == 0;
}

int main(int argc, char **argv) {
    char self[1024] = "/proc/self/exe", text[1600], renderer[400] = "";
    const char *one = NULL;
    bool list = false, benches = false;
    int only = 0;
#ifdef __APPLE__
    uint32_t size = sizeof(self);
    if (_NSGetExecutablePath(self, &size) != 0) return 3;
#endif
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) one = argv[++i];
        else if (strcmp(argv[i], "--software") == 0) gSoftware = true;
        else if (strcmp(argv[i], "--list") == 0) list = true;
        else if (strcmp(argv[i], "--bench") == 0) benches = true;
        else argv[1 + only++] = argv[i];
    }
    if (one) {
        for (int l = 0; l <= kLastList; ++l) for (const GlcheckCase *c = kLists[l]; c->name; ++c) {
            if (strcmp(c->name, one) != 0) continue;
            c->run();
            finish("PASS", gSaid);
        }
        fail("no such case");
    }
    if (list) {
        for (int l = 0; l <= kLastList; ++l) for (const GlcheckCase *c = kLists[l]; c->name; ++c) printf("%-20s %s\n", c->name, c->what);
        return 0;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    const bool strings = child(self, "gl41-strings", gSoftware, 30, renderer, sizeof(renderer)) == kPass || child(self, "gl21-strings", gSoftware, 30, renderer, sizeof(renderer)) == kPass;
    const bool gpu = strings && !strstr(renderer, "Software") && !strstr(renderer, "llvmpipe");
    printf("renderer: %s\n%s\n", strings ? renderer : "none", !strings ? "NO OPENGL" : gpu ? "OpenGL runs on the GPU" : "OpenGL runs in SOFTWARE");
    if (benches) {
        printf("\n%-16s %-16s %-16s %-8s %s\n", "benchmark", gpu ? "GPU" : "software", gpu ? "software" : "", gpu ? "ratio" : "", "unit");
        for (const GlcheckCase *c = kBenchCases; c->name; ++c) {
            char other[1600] = "", *unit = text;
            const int r = child(self, c->name, gSoftware, 60, text, sizeof(text));
            if (r != kPass) { printf("%-16s %s: %s\n", c->name, r == kSkip ? "SKIP" : "FAILED", text); gCount[r]++; continue; }
            const bool two = gpu && strncmp(c->name, "bench-opencl", 12) != 0 && child(self, c->name, true, 60, other, sizeof(other)) == kPass;
            const double v = strtod(text, &unit), w = two ? strtod(other, NULL) : 0;
            if (two) printf("%-16s %-16.4g %-16.4g %-8.1f%s\n", c->name, v, w, w > 0 ? v / w : 0, unit);
            else printf("%-16s %-16.4g %-16s %-8s%s\n", c->name, v, "", "", unit);
            gCount[kPass]++;
        }
        return gCount[kFail] + gCount[kCrash] + gCount[kHang] ? 1 : 0;
    }
    const char *const word[kResults] = {"PASS", "FAIL", "CRASH", "HANG", "SKIP"};
    for (int l = 0; l < kLastList; ++l) for (const GlcheckCase *c = kLists[l]; c->name; ++c) {
        if (!wanted(c->name, argv + 1, only)) continue;
        const int r = child(self, c->name, gSoftware, 40, text, sizeof(text));
        ++gCount[r];
        if (r == kPass) printf("PASS  %-18s %s\n", c->name, text);
        else printf("%-5s %-18s [%s] %s\n", word[r], c->name, c->what, text);
    }
    printf("GLCHECK: %s | %d PASS, %d FAIL, %d CRASH, %d HANG, %d SKIP\n", !strings ? "no OpenGL" : gpu ? "GPU" : "software", gCount[kPass], gCount[kFail], gCount[kCrash],
           gCount[kHang], gCount[kSkip]);
    return !strings ? 3 : gCount[kFail] + gCount[kCrash] + gCount[kHang] ? 1 : gpu ? 0 : 2;
}
