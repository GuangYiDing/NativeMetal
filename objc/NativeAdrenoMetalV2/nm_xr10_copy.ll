; SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
; The conversion of nm_xr10.h for copies on the GPU: a buffer with the codes of BGR10_XR or BGRA10_XR into one with half-float
; pixels, and back. One thread for each pixel. The steps are those of nm_xr10_decode and nm_xr10_encode and give the same bits
; (cpp/air-to-nir/tests/test_xr10_copy.cpp), so nothing here may be "fast".
; Written by hand as AIR, so no Metal compiler is needed: tools/build_ycbcr_library.py makes nm_xr10_copy_metallib.h of it.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.0"

%params = type { i32, i32, i32, i32, i32 }  ; NmXr10CopyParams: words, row, image, half_row, half_image

; A pixel of BGR10_XR is one word, and `last` is that word again: the lanes are then taken from where they are in one word.
define void @nm_xr10_to_half(ptr addrspace(1) %codes, ptr addrspace(1) %stored, ptr addrspace(2) align 4 dereferenceable(20) %p, <3 x i32> %at) {
  %words = load i32, ptr addrspace(2) %p, align 4
  %prow = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 1
  %pimage = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 2
  %phrow = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 3
  %phimage = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 4
  %row = load i32, ptr addrspace(2) %prow, align 4
  %image = load i32, ptr addrspace(2) %pimage, align 4
  %hrow = load i32, ptr addrspace(2) %phrow, align 4
  %himage = load i32, ptr addrspace(2) %phimage, align 4
  %x = extractelement <3 x i32> %at, i32 0
  %y = extractelement <3 x i32> %at, i32 1
  %z = extractelement <3 x i32> %at, i32 2
  %c0 = mul i32 %x, %words
  %c1 = mul i32 %y, %row
  %c2 = mul i32 %z, %image
  %c3 = add i32 %c0, %c1
  %first = add i32 %c3, %c2
  %step = add i32 %words, -1
  %last = add i32 %first, %step
  %h1 = mul i32 %y, %hrow
  %h2 = mul i32 %z, %himage
  %h3 = add i32 %x, %h1
  %pixel = add i32 %h3, %h2
  %first64 = zext i32 %first to i64
  %last64 = zext i32 %last to i64
  %pixel64 = zext i32 %pixel to i64
  %pfirst = getelementptr inbounds i32, ptr addrspace(1) %codes, i64 %first64
  %plast = getelementptr inbounds i32, ptr addrspace(1) %codes, i64 %last64
  %low = load i32, ptr addrspace(1) %pfirst, align 4
  %high = load i32, ptr addrspace(1) %plast, align 4

  %wide = icmp eq i32 %words, 2
  %bplace = select i1 %wide, i32 6, i32 0
  %gplace = select i1 %wide, i32 22, i32 10
  %rplace = select i1 %wide, i32 6, i32 20
  %b0 = lshr i32 %low, %bplace
  %g0 = lshr i32 %low, %gplace
  %r0 = lshr i32 %high, %rplace
  %a0 = lshr i32 %high, 22
  %bcode = and i32 %b0, 1023
  %gcode = and i32 %g0, 1023
  %rcode = and i32 %r0, 1023
  %v0 = insertelement <4 x i32> undef, i32 %rcode, i32 0
  %v1 = insertelement <4 x i32> %v0, i32 %gcode, i32 1
  %v2 = insertelement <4 x i32> %v1, i32 %bcode, i32 2
  %v3 = insertelement <4 x i32> %v2, i32 %a0, i32 3
  %v4 = add <4 x i32> %v3, <i32 -384, i32 -384, i32 -384, i32 -384>
  %v5 = sitofp <4 x i32> %v4 to <4 x float>
  %v6 = fmul <4 x float> %v5, <float 0x3F60101020000000, float 0x3F60101020000000, float 0x3F60101020000000, float 0x3F60101020000000>  ; 1.0f / 510.0f
  %a1 = extractelement <4 x float> %v6, i32 3
  %anegative = fcmp olt float %a1, 0.0
  %a2 = select i1 %anegative, float 0.0, float %a1
  %aabove = fcmp ogt float %a2, 1.0
  %a3 = select i1 %aabove, float 1.0, float %a2
  %a4 = select i1 %wide, float %a3, float 1.0
  %v7 = insertelement <4 x float> %v6, float %a4, i32 3
  %v8 = fptrunc <4 x float> %v7 to <4 x half>
  %pout = getelementptr inbounds <4 x half>, ptr addrspace(1) %stored, i64 %pixel64
  store <4 x half> %v8, ptr addrspace(1) %pout, align 8
  ret void
}

define void @nm_xr10_from_half(ptr addrspace(1) %codes, ptr addrspace(1) %stored, ptr addrspace(2) align 4 dereferenceable(20) %p, <3 x i32> %at) {
  %words = load i32, ptr addrspace(2) %p, align 4
  %prow = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 1
  %pimage = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 2
  %phrow = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 3
  %phimage = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 4
  %row = load i32, ptr addrspace(2) %prow, align 4
  %image = load i32, ptr addrspace(2) %pimage, align 4
  %hrow = load i32, ptr addrspace(2) %phrow, align 4
  %himage = load i32, ptr addrspace(2) %phimage, align 4
  %x = extractelement <3 x i32> %at, i32 0
  %y = extractelement <3 x i32> %at, i32 1
  %z = extractelement <3 x i32> %at, i32 2
  %c0 = mul i32 %x, %words
  %c1 = mul i32 %y, %row
  %c2 = mul i32 %z, %image
  %c3 = add i32 %c0, %c1
  %first = add i32 %c3, %c2
  %step = add i32 %words, -1
  %last = add i32 %first, %step
  %h1 = mul i32 %y, %hrow
  %h2 = mul i32 %z, %himage
  %h3 = add i32 %x, %h1
  %pixel = add i32 %h3, %h2
  %first64 = zext i32 %first to i64
  %last64 = zext i32 %last to i64
  %pixel64 = zext i32 %pixel to i64
  %pin = getelementptr inbounds <4 x half>, ptr addrspace(1) %stored, i64 %pixel64
  %half = load <4 x half>, ptr addrspace(1) %pin, align 8
  %v0 = fpext <4 x half> %half to <4 x float>
  ; Not a number becomes the lowest value of its lane, which is what the encoder on the processor makes of it.
  %number = fcmp ord <4 x float> %v0, zeroinitializer
  %v1 = select <4 x i1> %number, <4 x float> %v0, <4 x float> <float 0xBFE8181820000000, float 0xBFE8181820000000, float 0xBFE8181820000000, float 0.0>
  %below = fcmp olt <4 x float> %v1, <float 0xBFE8181820000000, float 0xBFE8181820000000, float 0xBFE8181820000000, float 0.0>  ; -384.0f / 510.0f
  %v2 = select <4 x i1> %below, <4 x float> <float 0xBFE8181820000000, float 0xBFE8181820000000, float 0xBFE8181820000000, float 0.0>, <4 x float> %v1
  %above = fcmp ogt <4 x float> %v2, <float 0x3FF40C0C00000000, float 0x3FF40C0C00000000, float 0x3FF40C0C00000000, float 1.0>  ; 639.0f / 510.0f
  %v3 = select <4 x i1> %above, <4 x float> <float 0x3FF40C0C00000000, float 0x3FF40C0C00000000, float 0x3FF40C0C00000000, float 1.0>, <4 x float> %v2
  %v4 = fadd <4 x float> %v3, <float 0x3FE8181820000000, float 0x3FE8181820000000, float 0x3FE8181820000000, float 0x3FE8181820000000>  ; 384.0f / 510.0f
  %v5 = fmul <4 x float> %v4, <float 510.0, float 510.0, float 510.0, float 510.0>
  %v6 = fadd <4 x float> %v5, <float 0.5, float 0.5, float 0.5, float 0.5>
  %v7 = fptoui <4 x float> %v6 to <4 x i32>
  %r = extractelement <4 x i32> %v7, i32 0
  %g = extractelement <4 x i32> %v7, i32 1
  %b = extractelement <4 x i32> %v7, i32 2
  %a = extractelement <4 x i32> %v7, i32 3

  %g10 = shl i32 %g, 10
  %r20 = shl i32 %r, 20
  %n0 = or i32 %b, %g10
  %narrow = or i32 %n0, %r20
  %b6 = shl i32 %b, 6
  %g22 = shl i32 %g, 22
  %r6 = shl i32 %r, 6
  %a22 = shl i32 %a, 22
  %wlow = or i32 %b6, %g22
  %whigh = or i32 %r6, %a22
  %wide = icmp eq i32 %words, 2
  %low = select i1 %wide, i32 %wlow, i32 %narrow
  %high = select i1 %wide, i32 %whigh, i32 %narrow
  %pfirst = getelementptr inbounds i32, ptr addrspace(1) %codes, i64 %first64
  %plast = getelementptr inbounds i32, ptr addrspace(1) %codes, i64 %last64
  store i32 %low, ptr addrspace(1) %pfirst, align 4
  store i32 %high, ptr addrspace(1) %plast, align 4
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.compile_options = !{!2, !3}
!air.kernel = !{!4, !5}

!0 = !{i32 2, i32 9, i32 0}
!1 = !{!"Metal", i32 4, i32 1, i32 0}
!2 = !{!"air.compile.denorms_disable"}
!3 = !{!"air.compile.fast_math_disable"}
!4 = !{ptr @nm_xr10_to_half, !6, !7}
!5 = !{ptr @nm_xr10_from_half, !6, !8}
!6 = !{}
!7 = !{!9, !10, !13, !14}
!8 = !{!11, !12, !13, !14}
!9 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"codes"}
!10 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"half4", !"air.arg_name", !"stored"}
!11 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"codes"}
!12 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"half4", !"air.arg_name", !"stored"}
!13 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 20, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !15, !"air.arg_type_size", i32 20, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"NmXr10CopyParams", !"air.arg_name", !"p"}
!14 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"at"}
!15 = !{i32 0, i32 4, i32 0, !"uint", !"words", i32 4, i32 4, i32 0, !"uint", !"row", i32 8, i32 4, i32 0, !"uint", !"image", i32 12, i32 4, i32 0, !"uint", !"half_row", i32 16, i32 4, i32 0, !"uint", !"half_image"}
