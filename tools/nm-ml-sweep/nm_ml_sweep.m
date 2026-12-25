// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// MPS / CoreML / Vision sweep for the NativeMetal route. TEST ONLY: this file contains no driver code and
// changes nothing in NativeMetal; it only calls public frameworks and prints one line per case:
//   PASS|FAIL|REFUSED <case> <detail>
// REFUSED = the framework says "no GPU path here / API unavailable" (a gap to read from the os_log, not a crash).
// Exit status = number of FAIL cases. Build and run with run.sh next to this file (macOS 27.3 on the tablet, or any Mac).
// Cases: mps_matmul (MPSMatrixMultiplication vs a CPU reference), mps_blur (MPSImageGaussianBlur on a constant image
// must stay constant), vision_featureprint and vision_classify (Vision requests, CoreML under the hood), vision_text (text
// recognition, as Live Text does it, on a line of text drawn here), coreml_devices (lists MLAllComputeDevices and notes
// whether a GPU device is offered).
#import <CoreGraphics/CoreGraphics.h>
#import <CoreML/CoreML.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Vision/Vision.h>
#include <math.h>
#include <stdlib.h>

static int gFails = 0;
static void report(const char *verdict, const char *name, NSString *detail) {
    printf("%s %s %s\n", verdict, name, detail ? detail.UTF8String : "");
    fflush(stdout);
    if (strcmp(verdict, "FAIL") == 0) ++gFails;
}

static void test_mps_matmul(id<MTLDevice> dev) {
    const NSUInteger n = 128;
    const size_t bytes = n * n * sizeof(float);
    float *a = (float *)malloc(bytes), *b = (float *)malloc(bytes), *ref = (float *)calloc(n * n, sizeof(float));
    for (NSUInteger i = 0; i < n * n; ++i) {
        a[i] = (float)((i * 7u) % 13u) / 13.0f;
        b[i] = (float)((i * 5u) % 11u) / 11.0f;
    }
    for (NSUInteger i = 0; i < n; ++i)
        for (NSUInteger k = 0; k < n; ++k)
            for (NSUInteger j = 0; j < n; ++j) ref[i * n + j] += a[i * n + k] * b[k * n + j];
    id<MTLBuffer> ba = [dev newBufferWithBytes:a length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithBytes:b length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bc = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!ba || !bb || !bc) {
        report("FAIL", "mps_matmul", @"buffer allocation failed");
        goto done;
    }
    {
        MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:n rowBytes:n * sizeof(float)
                                                                      dataType:MPSDataTypeFloat32];
        MPSMatrix *A = [[MPSMatrix alloc] initWithBuffer:ba descriptor:d];
        MPSMatrix *B = [[MPSMatrix alloc] initWithBuffer:bb descriptor:d];
        MPSMatrix *C = [[MPSMatrix alloc] initWithBuffer:bc descriptor:d];
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev resultRows:n resultColumns:n
                                                                      interiorColumns:n];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        [mm encodeToCommandBuffer:cb leftMatrix:A rightMatrix:B resultMatrix:C];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            report("FAIL", "mps_matmul", [NSString stringWithFormat:@"command buffer status %ld error %@", (long)cb.status, cb.error]);
            goto done;
        }
        const float *c = (const float *)bc.contents;
        float maxd = 0.0f;
        for (NSUInteger i = 0; i < n * n; ++i) maxd = fmaxf(maxd, fabsf(c[i] - ref[i]));
        report(maxd < 1e-3f ? "PASS" : "FAIL", "mps_matmul", [NSString stringWithFormat:@"%lux%lu max_abs_diff=%g", (unsigned long)n, (unsigned long)n, maxd]);
    }
done:
    free(a);
    free(b);
    free(ref);
}

static void test_mps_blur(id<MTLDevice> dev) {
    const NSUInteger w = 256, h = 256;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> src = [dev newTextureWithDescriptor:td];
    id<MTLTexture> dst = [dev newTextureWithDescriptor:td];
    if (!src || !dst) {
        report("FAIL", "mps_blur", @"texture allocation failed");
        return;
    }
    uint8_t *px = (uint8_t *)malloc(w * h * 4);
    memset(px, 128, w * h * 4);
    [src replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:px bytesPerRow:w * 4];
    MPSImageGaussianBlur *blur = [[MPSImageGaussianBlur alloc] initWithDevice:dev sigma:2.0f];
    blur.edgeMode = MPSImageEdgeModeClamp;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    [blur encodeToCommandBuffer:cb sourceTexture:src destinationTexture:dst];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        report("FAIL", "mps_blur", [NSString stringWithFormat:@"command buffer status %ld error %@", (long)cb.status, cb.error]);
        free(px);
        return;
    }
    memset(px, 0, w * h * 4);
    [dst getBytes:px bytesPerRow:w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    int bad = 0;
    for (NSUInteger i = 0; i < w * h * 4; ++i)
        if (abs((int)px[i] - 128) > 1) ++bad;
    report(bad == 0 ? "PASS" : "FAIL", "mps_blur", [NSString stringWithFormat:@"%lux%lu constant 128 image, %d bytes off by more than 1", (unsigned long)w, (unsigned long)h, bad]);
    free(px);
}

static CGImageRef makeGradientImage(size_t w, size_t h) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(NULL, w, h, 8, w * 4, cs, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    uint8_t *p = (uint8_t *)CGBitmapContextGetData(ctx);
    for (size_t y = 0; y < h; ++y)
        for (size_t x = 0; x < w; ++x) {
            uint8_t *q = p + y * w * 4 + x * 4;
            q[0] = (uint8_t)(x * 255 / w);
            q[1] = (uint8_t)(y * 255 / h);
            q[2] = (uint8_t)(((x / 32) + (y / 32)) % 2 ? 220 : 40);
            q[3] = 255;
        }
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    return img;
}

static void test_vision(const char *name, VNImageBasedRequest *req) {
    CGImageRef img = makeGradientImage(512, 512);
    if (!img) {
        report("FAIL", name, @"could not build the test image");
        return;
    }
    VNImageRequestHandler *h = [[VNImageRequestHandler alloc] initWithCGImage:img options:@{}];
    NSError *err = nil;
    const BOOL ok = [h performRequests:@[ req ] error:&err];
    CGImageRelease(img);
    if (!ok) {
        // a framework that reports "unsupported" is a gap, a crash or hang is the real failure (the exit status shows those)
        report("REFUSED", name, [NSString stringWithFormat:@"%@", err]);
        return;
    }
    report(req.results.count > 0 ? "PASS" : "FAIL", name, [NSString stringWithFormat:@"%lu results", (unsigned long)req.results.count]);
}

static void test_vision_text(void) {
    const size_t w = 900, h = 220;
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(NULL, w, h, 8, w * 4, cs, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
    CGContextFillRect(ctx, CGRectMake(0, 0, w, h));
    CTFontRef font = CTFontCreateWithName(CFSTR("Helvetica"), 100, NULL);
    NSAttributedString *text = [[NSAttributedString alloc] initWithString:@"HELLO 2468"
                                                               attributes:@{(id)kCTFontAttributeName: (__bridge id)font}];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)text);
    CGContextSetTextPosition(ctx, 60, 75);
    CTLineDraw(line, ctx);
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CFRelease(line);
    CFRelease(font);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);

    VNRecognizeTextRequest *req = [[VNRecognizeTextRequest alloc] init];
    req.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:img options:@{}];
    NSError *err = nil;
    const BOOL ok = [handler performRequests:@[ req ] error:&err];
    CGImageRelease(img);
    if (!ok) {
        report("REFUSED", "vision_text", [NSString stringWithFormat:@"%@", err]);
        return;
    }
    NSMutableString *got = [NSMutableString string];
    for (VNRecognizedTextObservation *o in req.results) [got appendFormat:@"%@ ", [o topCandidates:1].firstObject.string];
    report([got containsString:@"HELLO"] && [got containsString:@"2468"] ? "PASS" : "FAIL", "vision_text",
           [NSString stringWithFormat:@"read \"%@\"", got]);
}

static void test_coreml_devices(void) {
    if (@available(macOS 14.0, *)) {
        NSArray<id<MLComputeDeviceProtocol>> *devs = MLAllComputeDevices();
        BOOL gpu = NO;
        NSMutableString *names = [NSMutableString string];
        for (id<MLComputeDeviceProtocol> d in devs) {
            [names appendFormat:@"%@ ", NSStringFromClass([d class])];
            if ([d isKindOfClass:[MLGPUComputeDevice class]]) gpu = YES;
        }
        report(gpu ? "PASS" : "REFUSED", "coreml_devices", [NSString stringWithFormat:@"%lu devices: %@", (unsigned long)devs.count, names]);
    } else {
        report("REFUSED", "coreml_devices", @"MLAllComputeDevices needs macOS 14");
    }
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            report("FAIL", "metal_device", @"no default Metal device");
            return 1;
        }
        printf("DEVICE %s\n", dev.name.UTF8String);
        test_mps_matmul(dev);
        test_mps_blur(dev);
        test_vision("vision_featureprint", [[VNGenerateImageFeaturePrintRequest alloc] init]);
        test_vision("vision_classify", [[VNClassifyImageRequest alloc] init]);
        test_vision_text();
        test_coreml_devices();
    }
    printf("SUMMARY fails=%d\n", gFails);
    return gFails;
}
