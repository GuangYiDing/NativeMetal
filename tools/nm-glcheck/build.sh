#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Builds glcheck on a Mac (Command Line Tools with the macOS SDK). usage: build.sh [output file]
cd "$(dirname "$0")" || exit 1
out=${1:-./glcheck}; sdk=$(xcrun --sdk macosx --show-sdk-path) || exit 1
flags="-target arm64e-apple-macos27.0 -isysroot $sdk -O2 -Wall -Wextra -Wno-missing-field-initializers"
xcrun clang $flags -std=gnu11 -fobjc-arc glcheck_main.c glcheck_gl.c glcheck_cl.c glcheck_window.m -o "$out" \
  -framework OpenGL -framework OpenCL -framework IOSurface -framework CoreFoundation -framework AppKit -framework QuartzCore || exit 1
codesign --force --sign - --pagesize 4096 "$out" && echo "built: $out"
