// SPDX-License-Identifier: BSD-2-Clause-Patent
// nm-glcheck: OpenGL in a window. This is the way with the most parts: Apple's renderer, CoreGraphics' surface, the kernel's surface client
// and the drawable of the Metal driver. Each case shows a window of 320 x 240 for about two seconds:
//   lower left red, lower right green, upper left blue, upper right white, and a grey bar that moves
// The case looks at the back buffer, and at the screen if screencapture is allowed to; otherwise somebody has to look.
#define GL_SILENCE_DEPRECATION 1
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#include "glcheck.h"

enum { W = 320, H = 240 };

static void corners(int w, int h, int frame) {
    static const float c[4][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}};
    glViewport(0, 0, w, h);
    glEnable(GL_SCISSOR_TEST);
    for (int i = 0; i < 4; ++i) {
        glScissor(i & 1 ? w / 2 : 0, i & 2 ? h / 2 : 0, w / 2, h / 2);
        glClearColor(c[i][0], c[i][1], c[i][2], 1);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glScissor(frame * 3 % w, h / 2 - 6, 12, 12);
    glClearColor(0.5f, 0.5f, 0.5f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    // and a triangle in the lower left corner, so that a pipeline runs too: yellow
    glBegin(GL_TRIANGLES);
    glColor3f(1, 1, 0);
    glVertex2f(-1, -1); glVertex2f(-0.8f, -1); glVertex2f(-1, -0.8f);
    glEnd();
}
static void look(int w, int h, const char *when) {
    const struct { float x, y; unsigned char c[3]; const char *name; } at[] = {
        {0.25f, 0.25f, {255, 0, 0}, "lower left"}, {0.75f, 0.25f, {0, 255, 0}, "lower right"}, {0.25f, 0.75f, {0, 0, 255}, "upper left"},
        {0.75f, 0.75f, {255, 255, 255}, "upper right"}, {0.01f, 0.01f, {255, 255, 0}, "the triangle"}};
    for (int i = 0; i < 5; ++i) {
        unsigned char p[4] = {77, 77, 77, 77};
        glReadPixels((int)(at[i].x * (float)w), (int)(at[i].y * (float)h), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p);
        for (int k = 0; k < 3; ++k)
            if (abs(p[k] - at[i].c[k]) > 1) fail("%s, back buffer, %s: %d %d %d", when, at[i].name, p[0], p[1], p[2]);
    }
    const GLenum e = glGetError();
    if (e != GL_NO_ERROR) fail("%s: glGetError 0x%04x", when, e);
}

static NSWindow *window(void) {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    [NSApp finishLaunching];
    NSWindow *w = [[NSWindow alloc] initWithContentRect:NSMakeRect(200, 300, W, H) styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
    w.releasedWhenClosed = NO;
    w.level = NSFloatingWindowLevel;
    w.title = @"nm-glcheck";
    return w;
}
static void pump(double howLong) {
    NSDate *end = [NSDate dateWithTimeIntervalSinceNow:howLong];
    for (NSEvent *e; (e = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:end inMode:NSDefaultRunLoopMode dequeue:YES]);) [NSApp sendEvent:e];
}

// What the screen shows. The colours pass through the display's profile, so only the strong and the weak channels are told apart.
static void lookAtScreen(NSWindow *w, NSView *v) {
    char file[] = "/tmp/nm-glcheck.XXXXXX";
    const int fd = mkstemp(file);
    if (fd < 0) return;
    close(fd);
    NSTask *t = [[NSTask alloc] init];
    t.launchPath = @"/usr/sbin/screencapture";
    t.arguments = @[@"-x", @"-o", @"-t", @"png", [NSString stringWithFormat:@"-l%ld", (long)w.windowNumber], @(file)];
    t.standardError = NSFileHandle.fileHandleWithNullDevice;
    NSData *data = nil;
    if ([t launchAndReturnError:NULL]) {
        const double end = seconds() + 8;
        while (t.running && seconds() < end) pump(0.05);
        if (t.running) [t terminate];
        else data = [NSData dataWithContentsOfFile:@(file)];
    }
    unlink(file);
    NSBitmapImageRep *r = data.length ? [NSBitmapImageRep imageRepWithData:data] : nil;
    if (!r) { say(" | the screen was not looked at (screencapture is not allowed)"); return; }
    const double scale = (double)r.pixelsWide / w.frame.size.width;
    const NSRect c = [v convertRect:v.bounds toView:nil];
    const struct { double x, y; int strong; const char *name; } at[] = {{0.25, 0.25, 1, "lower left"}, {0.75, 0.25, 2, "lower right"}, {0.25, 0.75, 4, "upper left"}, {0.75, 0.75, 7, "upper right"}};
    for (int i = 0; i < 4; ++i) {
        const double x = (c.origin.x + at[i].x * c.size.width) * scale, y = r.pixelsHigh - (c.origin.y + at[i].y * c.size.height) * scale;
        NSUInteger p[5] = {0};
        [r getPixel:p atX:(NSInteger)x y:(NSInteger)y];
        for (int k = 0; k < 3; ++k)
            if ((at[i].strong >> k & 1) ? p[k] < 170 : p[k] > 130) fail("the screen, %s: %lu %lu %lu (the back buffer was right)", at[i].name, p[0], p[1], p[2]);
    }
    say(" | right on the screen");
}

static NSOpenGLPixelFormat *format(void) {
    const NSOpenGLPixelFormatAttribute gpu[] = {NSOpenGLPFADoubleBuffer, NSOpenGLPFAColorSize, 24, NSOpenGLPFADepthSize, 24, 0};
    const NSOpenGLPixelFormatAttribute cpu[] = {NSOpenGLPFADoubleBuffer, NSOpenGLPFAColorSize, 24, NSOpenGLPFADepthSize, 24, NSOpenGLPFARendererID, kCGLRendererGenericFloatID, 0};
    NSOpenGLPixelFormat *f = [[NSOpenGLPixelFormat alloc] initWithAttributes:gSoftware ? cpu : gpu];
    if (!f) fail("NSOpenGLPixelFormat: nothing fits");
    return f;
}

static void frames(NSOpenGLContext *c, int w, int h, int n, const char *when) {
    CGLContextObj cgl = c.CGLContextObj;
    for (int i = 0; i < n; ++i) {
        [c makeCurrentContext];
        corners(w, h, i);
        if (i == 0 || i == n - 1) look(w, h, when);
        const CGLError e = CGLFlushDrawable(cgl);
        if (e != kCGLNoError) fail("%s: CGLFlushDrawable in frame %d: %s", when, i, CGLErrorString(e));
        pump(0);
    }
}

static void windowView(void) {
    @autoreleasepool {
        NSWindow *w = window();
        NSOpenGLView *v = [[NSOpenGLView alloc] initWithFrame:NSMakeRect(0, 0, W, H) pixelFormat:format()];
        v.wantsBestResolutionOpenGLSurface = NO;
        w.contentView = v;
        [w orderFrontRegardless];
        pump(0.3);
        NSOpenGLContext *c = v.openGLContext;
        [c makeCurrentContext];
        const char *renderer = (const char *)glGetString(GL_RENDERER);
        const GLint every = 1;
        [c setValues:&every forParameter:NSOpenGLContextParameterSwapInterval];
        [c update];
        frames(c, W, H, 5, "the first frames");
        const double start = seconds();
        frames(c, W, H, 120, "120 frames");
        const double took = seconds() - start;
        say("%s, %.0f frames/s with the display", renderer ? renderer : "?", 120 / took);
        lookAtScreen(w, v);
        const GLint free = 0;
        [c setValues:&free forParameter:NSOpenGLContextParameterSwapInterval];
        const double again = seconds();
        frames(c, W, H, 300, "300 frames");
        say(" | %.0f frames/s without it", 300 / (seconds() - again));
        [w orderOut:nil];
    }
}

// The surface gets new buffers; the old ones must not be used any more.
static void windowResize(void) {
    @autoreleasepool {
        NSWindow *w = window();
        NSOpenGLView *v = [[NSOpenGLView alloc] initWithFrame:NSMakeRect(0, 0, W, H) pixelFormat:format()];
        v.wantsBestResolutionOpenGLSurface = NO;
        w.contentView = v;
        [w orderFrontRegardless];
        pump(0.3);
        for (int i = 0; i < 24; ++i) {
            const int ww = W + (i * 37) % 200, hh = H + (i * 53) % 160;
            [w setContentSize:NSMakeSize(ww, hh)];
            pump(0.02);
            [v.openGLContext makeCurrentContext];
            [v.openGLContext update];
            frames(v.openGLContext, ww, hh, 3, "after a new size");
        }
        [w setContentSize:NSMakeSize(W, H)];
        [v.openGLContext update];
        frames(v.openGLContext, W, H, 10, "the last size");
        say("24 sizes");
        lookAtScreen(w, v);
        [w orderOut:nil];
        pump(0.2);
        [w orderFrontRegardless];
        pump(0.2);
        [v.openGLContext update];
        frames(v.openGLContext, W, H, 10, "hidden and shown again");
    }
}

static void windowSecond(void) {
    @autoreleasepool {
        NSWindow *w[3];
        NSOpenGLView *v[3];
        for (int i = 0; i < 3; ++i) {
            w[i] = window();
            [w[i] setFrameOrigin:NSMakePoint(150 + 60 * i, 260 + 50 * i)];
            v[i] = [[NSOpenGLView alloc] initWithFrame:NSMakeRect(0, 0, W, H) pixelFormat:format()];
            v[i].wantsBestResolutionOpenGLSurface = NO;
            w[i].contentView = v[i];
            [w[i] orderFrontRegardless];
        }
        pump(0.3);
        for (int k = 0; k < 20; ++k) for (int i = 0; i < 3; ++i) {
            if (k == 0) [v[i].openGLContext update];
            frames(v[i].openGLContext, W, H, 1, "one of three windows");
        }
        w[0].contentView = nil;
        [v[0] clearGLContext];
        [w[0] orderOut:nil];
        v[0] = nil;
        for (int k = 0; k < 20; ++k) for (int i = 1; i < 3; ++i) frames(v[i].openGLContext, W, H, 1, "after the first one closed");
        say("3 windows, then 2");
        lookAtScreen(w[2], v[2]);
    }
}

@interface CornersLayer : CAOpenGLLayer
@property int drawn;
@end
@implementation CornersLayer
- (CGLPixelFormatObj)copyCGLPixelFormatForDisplayMask:(uint32_t)mask {
    (void)mask;
    return CGLRetainPixelFormat(format().CGLPixelFormatObj);
}
- (void)drawInCGLContext:(CGLContextObj)c pixelFormat:(CGLPixelFormatObj)f forLayerTime:(CFTimeInterval)t displayTime:(const CVTimeStamp *)ts {
    CGLSetCurrentContext(c);
    corners(W, H, self.drawn);
    look(W, H, "the layer");
    self.drawn++;
    [super drawInCGLContext:c pixelFormat:f forLayerTime:t displayTime:ts];
}
@end
static void windowLayer(void) {
    @autoreleasepool {
        NSWindow *w = window();
        NSView *v = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, W, H)];
        CornersLayer *l = [CornersLayer layer];
        l.asynchronous = YES;
        l.contentsScale = 1;
        v.layer = l;
        v.wantsLayer = YES;
        w.contentView = v;
        [w orderFrontRegardless];
        pump(2);
        if (l.drawn < 5) fail("a CAOpenGLLayer drew %d times in two seconds", l.drawn);
        say("%d frames in 2 s", l.drawn);
        lookAtScreen(w, v);
    }
}

const GlcheckCase kWindowCases[] = {
    {"win-layer", windowLayer, "CAOpenGLLayer: CoreAnimation's own target, no surface client"},
    {"win-view", windowView, "NSOpenGLView: the kernel's surface client and the swap"},
    {"win-resize", windowResize, "new buffers when the size changes"},
    {"win-three", windowSecond, "several windows of one program"},
    {NULL, NULL, NULL},
};
