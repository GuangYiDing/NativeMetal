; SPDX-License-Identifier: BSD-2-Clause-Patent
; The render pass of nm_ycbcr.h: one triangle over the whole picture, which reads both planes of a video surface and gives RGB.
; Written by hand as AIR, so no Metal compiler is needed: tools/build_ycbcr_library.py makes nm_ycbcr_2p_metallib.h of it.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.0"

%params = type { <4 x float>, <4 x float>, <4 x float> }  ; NmYCbCrParams: scale, mat, extra

; Corners (-1, 1), (3, 1), (-1, -3): the picture is the upper left half of a square twice as large.
define <{ <4 x float>, <2 x float> }> @nm_ycbcr_vs(i32 %vertex) {
  %right = icmp eq i32 %vertex, 1
  %below = icmp eq i32 %vertex, 2
  %x = select i1 %right, float 3.0, float -1.0
  %y = select i1 %below, float -3.0, float 1.0
  %u = select i1 %right, float 2.0, float 0.0
  %v = select i1 %below, float 2.0, float 0.0
  %px = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  %pxy = insertelement <4 x float> %px, float %y, i32 1
  %tu = insertelement <2 x float> zeroinitializer, float %u, i32 0
  %tuv = insertelement <2 x float> %tu, float %v, i32 1
  %a = insertvalue <{ <4 x float>, <2 x float> }> undef, <4 x float> %pxy, 0
  %b = insertvalue <{ <4 x float>, <2 x float> }> %a, <2 x float> %tuv, 1
  ret <{ <4 x float>, <2 x float> }> %b
}

define <4 x float> @nm_ycbcr_fs(<4 x float> %position, <2 x float> %at, ptr addrspace(1) %luma, ptr addrspace(1) %chroma, ptr addrspace(2) %linear, ptr addrspace(2) align 16 dereferenceable(48) %p) {
  %pextra = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 2
  %extra = load <4 x float>, ptr addrspace(2) %pextra, align 16
  %unit = extractelement <4 x float> %extra, i32 0
  %raw = extractelement <4 x float> %extra, i32 1
  %codes = fcmp fast ogt float %raw, 5.0e-01

  %s0 = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %luma, ptr addrspace(2) %linear, <2 x float> %at, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %s1 = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %chroma, ptr addrspace(2) %linear, <2 x float> %at, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %t0 = extractvalue { <4 x float>, i8 } %s0, 0
  %t1 = extractvalue { <4 x float>, i8 } %s1, 0
  %t0x = extractelement <4 x float> %t0, i32 0
  %t1x = extractelement <4 x float> %t1, i32 0
  %t1y = extractelement <4 x float> %t1, i32 1
  %y = fmul fast float %t0x, %unit
  %cb = fmul fast float %t1x, %unit
  %cr = fmul fast float %t1y, %unit
  br i1 %codes, label %keep, label %convert

keep:  ; Cr, Y', Cb as they are stored
  %k0 = insertelement <3 x float> undef, float %cr, i32 0
  %k1 = insertelement <3 x float> %k0, float %y, i32 1
  %k2 = insertelement <3 x float> %k1, float %cb, i32 2
  br label %end

convert:  ; Y' from black, Cb and Cr from grey, each over its range; then the matrix
  %pscale = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 0
  %pmat = getelementptr inbounds %params, ptr addrspace(2) %p, i64 0, i32 1
  %scale = load <4 x float>, ptr addrspace(2) %pscale, align 16
  %mat = load <4 x float>, ptr addrspace(2) %pmat, align 16
  %black = extractelement <4 x float> %scale, i32 0
  %yrange = extractelement <4 x float> %scale, i32 1
  %grey = extractelement <4 x float> %scale, i32 2
  %crange = extractelement <4 x float> %scale, i32 3
  %crr = extractelement <4 x float> %mat, i32 0
  %cbg = extractelement <4 x float> %mat, i32 1
  %crg = extractelement <4 x float> %mat, i32 2
  %cbb = extractelement <4 x float> %mat, i32 3
  %y0 = fsub fast float %y, %black
  %y1 = fmul fast float %y0, %yrange
  %cb0 = fsub fast float %cb, %grey
  %cb1 = fmul fast float %cb0, %crange
  %cr0 = fsub fast float %cr, %grey
  %cr1 = fmul fast float %cr0, %crange
  %r0 = fmul fast float %cr1, %crr
  %r = fadd fast float %r0, %y1
  %g0 = fmul fast float %cb1, %cbg
  %g1 = fmul fast float %cr1, %crg
  %g2 = fadd fast float %g0, %y1
  %g = fadd fast float %g2, %g1
  %b0 = fmul fast float %cb1, %cbb
  %b = fadd fast float %b0, %y1
  %c0 = insertelement <3 x float> undef, float %r, i32 0
  %c1 = insertelement <3 x float> %c0, float %g, i32 1
  %c2 = insertelement <3 x float> %c1, float %b, i32 2
  br label %end

end:
  %rgb = phi <3 x float> [ %k2, %keep ], [ %c2, %convert ]
  %shown = call fast <3 x float> @air.fast_saturate.v3f32(<3 x float> %rgb)
  %rgba = shufflevector <3 x float> %shown, <3 x float> <float 1.0, float undef, float undef>, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  ret <4 x float> %rgba
}

declare <3 x float> @air.fast_saturate.v3f32(<3 x float>)
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

!air.version = !{!0}
!air.language_version = !{!1}
!air.compile_options = !{!2, !3}
!air.vertex = !{!4}
!air.fragment = !{!9}

!0 = !{i32 2, i32 9, i32 0}
!1 = !{!"Metal", i32 4, i32 1, i32 0}
!2 = !{!"air.compile.denorms_disable"}
!3 = !{!"air.compile.fast_math_enable"}
!4 = !{ptr @nm_ycbcr_vs, !5, !8}
!5 = !{!6, !7}
!6 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!7 = !{!"air.vertex_output", !"user(at)", !"air.arg_type_name", !"float2", !"air.arg_name", !"at"}
!8 = !{!20}
!20 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vertex"}
!9 = !{ptr @nm_ycbcr_fs, !10, !12}
!10 = !{!11}
!11 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!12 = !{!13, !14, !15, !16, !17, !18}
!13 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!14 = !{i32 1, !"air.fragment_input", !"user(at)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"at"}
!15 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"luma"}
!16 = !{i32 3, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"chroma"}
!17 = !{i32 4, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"linear"}
!18 = !{i32 5, !"air.buffer", !"air.buffer_size", i32 48, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !19, !"air.arg_type_size", i32 48, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"NmYCbCrParams", !"air.arg_name", !"p"}
!19 = !{i32 0, i32 16, i32 0, !"float4", !"scale", i32 16, i32 16, i32 0, !"float4", !"mat", i32 32, i32 16, i32 0, !"float4", !"extra"}
