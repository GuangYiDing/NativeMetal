// SPDX-License-Identifier: BSD-2-Clause-Patent
// nm-glcheck: what the cases share. See README.md.
#ifndef NM_GLCHECK_H
#define NM_GLCHECK_H

#ifdef __APPLE__
#define GL_SILENCE_DEPRECATION 1
#define CL_SILENCE_DEPRECATION 1
#define GL_DO_NOT_WARN_IF_MULTI_GL_VERSION_HEADERS_INCLUDED 1
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl.h>
#include <OpenGL/gl3.h>
#include <OpenGL/glext.h>
#include <OpenCL/opencl.h>
#else // the host test: Mesa's software renderer and pocl
#define GL_GLEXT_PROTOTYPES 1
#define CL_TARGET_OPENCL_VERSION 120
#include <EGL/egl.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <CL/cl.h>
#define glGenProgramsARB ((PFNGLGENPROGRAMSARBPROC)eglGetProcAddress("glGenProgramsARB"))
#define glBindProgramARB ((PFNGLBINDPROGRAMARBPROC)eglGetProcAddress("glBindProgramARB"))
#define glProgramStringARB ((PFNGLPROGRAMSTRINGARBPROC)eglGetProcAddress("glProgramStringARB"))
#endif
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { kLegacy = 0, kCore = 1 };      // OpenGL 2.1; OpenGL 4.1 core

typedef struct {
    const char *name;
    void (*run)(void);
    const char *what;       // what a failure means
} GlcheckCase;

extern const GlcheckCase kGlCases[], kClCases[], kWindowCases[], kBenchCases[];

extern bool gSoftware;      // --software: Apple's software renderer

// A case ends with one of these, or by returning.
void fail(const char *format, ...) __attribute__((noreturn, format(printf, 1, 2)));
void skip(const char *format, ...) __attribute__((noreturn, format(printf, 1, 2)));
void say(const char *format, ...) __attribute__((format(printf, 1, 2)));

void context(int profile);              // makes one and makes it current
void *contextShared(void);              // a second one that shares with the current one, not current
void contextUse(void *context);
void *contextNow(void);
double seconds(void);

#ifdef __cplusplus
}
#endif
#endif
