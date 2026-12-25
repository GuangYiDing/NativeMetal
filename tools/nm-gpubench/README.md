# nm-gpubench

Native ObjC++ Metal benchmark with Obs5Bench-style scenarios, for comparing GPU stacks (NativeMetal vs m2v) on the tablet with the same binary. It is rebuilt from a written description of the scenarios, not from the Obs5Bench source, so the numbers are comparable with each other but not with published Obs5Bench results.

Shaders are compiled once at startup (`newLibraryWithSource:`, safe math mode). Every pipeline, depth state, texture and buffer is created before the first timed loop. A timed iteration is one command buffer: create, encode, commit, `waitUntilCompleted`. Correctness readback happens outside the timed region.

## Build and run

```sh
tools/nm-gpubench/build.sh                  # arm64e (tablet), ad-hoc signed, 4 KiB pages
ARCH=arm64 tools/nm-gpubench/build.sh       # plain arm64
tools/nm-gpubench/out/nm-gpubench [--iters N] [--warmup N] [--only a,b] [--json out.json] [--mip-frames N]
tools/nm-gpubench/out/nm-gpubench --only mipcheck --mip-frames 300 --warmup 10   # mipmapped texture check + sampling frames (default gate only)
tools/nm-gpubench/out/nm-gpubench --json nm.json   # every scenario except scanoutubwc
NATIVE_METAL_FORCE_SYSMEM=1 tools/nm-gpubench/out/nm-gpubench --only scanoutubwc --iters 120 --warmup 20 --json plain.json
NATIVE_METAL_FORCE_SYSMEM=1 NATIVE_METAL_DISABLE_UBWC=1 tools/nm-gpubench/out/nm-gpubench --only scanoutubwc --iters 120 --warmup 20 --json noubwc.json
tools/nm-gpubench/out/nm-gpubench --scanout-compare plain.json noubwc.json   # scanoutubwc verdict from both runs
```

Defaults: `--iters 60`, `--warmup 5`. Run it where the process can open a Metal device: inside some sandboxes `MTLCreateSystemDefaultDevice` returns nil. Exit status: 0 all checks pass, 1 a check failed or errored, 2 usage error, 3 no Metal device.

## Scenarios

| name | timed | what it does | correctness |
|---|---|---|---|
| `pass_fusion_plain_1k` | yes | 1024×1024 BGRA8 private target; 4 render passes in one command buffer (Clear+Store, then Load+Store ×3); each pass draws one full-screen triangle with fixed-function blend `dst = 0.5·dst + 0.5·c_k` | every pixel against the CPU value, tolerance 2/255 |
| `fetch_blend_heavy` | yes | 1280×720 BGRA8 private target pre-filled with a gradient/checker pattern; one Load+Store pass, 64 full-screen draws; the fragment shader reads `[[color(0)]]` and writes a per-draw, per-channel affine map mod 256 of it (`v·mul_i + add_i`, odd `mul_i`) | re-seed, one extra iteration, all pixels against the CPU result, tolerance 3/255 (also reports exact mismatches) |
| `blur_chain_offscreen` | yes | two 3048×2032 RGBA8 private textures ping-pong; 7 passes per command buffer of a separable box blur, alternating H/V, radius 1,1,2,2,3,3,4, nearest + clamp-to-edge | re-seed, one chain; a 64×64 interior crop and the 64×64 bottom-right corner crop against a CPU chain on crop + 18 px margin, tolerance 3/255 |
| `pass_fusion_matrix` | no | 64×64 BGRA8; 8 combos of depth (Depth32Float, cleared to 1.0, LessEqual) × separate command buffers × linear (buffer-backed, shared) target; pass 1 Clear+Store, pass 2 Load+Store, with the render area limited to 31×29 at the origin by `renderTargetWidth/Height` and a 31×29 viewport and scissor | inside: blended colour (tolerance 2). Pixels beyond the 32×32 tile halo: the sentinel exactly. Halo pixels: the sentinel or the clear colour exactly |
| `optc_boundary_sentinel` | no | 61×57 linear BGRA8 target in a buffer with padded rows (≥40 B per row), 256 B (aligned) before and 256 B after, all filled with canary bytes; a full pass, then scissored odd strips at the right and bottom edges, a 2×2 corner, a viewport touching the right and bottom edges, and an 11×11 blit into the bottom-right corner | canary bytes untouched (`corrupted/total`); image pixels against the CPU value, tolerance 2 |
| `optc_rt_sentinel` | no | same layout; clear-only pass, full blend, framebuffer-fetch passes, and opaque writes to the top row and the last column | same |
| `mipcheck` | with `--mip-frames N` | Private 256×256 RGBA8 texture with its 9 levels; one command buffer fills every level by a blit from a buffer, a second reads every level texel by texel through a compute shader (`texture.read(coord, level)`); with `--mip-frames N`, N timed frames of one 1024×1024 BGRA8 pass whose full-screen triangle samples all 9 levels (trilinear, level chosen by the x position) | every texel of every level against the value written (exact; a texel the read never wrote counts as wrong); wrong texels per level, and the status and error of both command buffers. The timed frames are valid only with the default (`NM_A840_UBWC_MIP` unset or 0): with the gate open the upload fails and the frames sample a texture that was never filled |
| `depthholes` | no | 3072×2048, two BGRA8 attachments and Depth32Float, one pass per case: a solid surface at depth 0.9, a second at 0.5 that writes depth and lets the first show (fixed-function blending; write mask red+green; the second attachment not written; a solid one as control), a solid third at 0.7 drawn last and hidden, then 20 draws without effect so that the pass counts as a 3D pass. It fails when the early depth table of the tile path lets the hidden surface drop the first one | every pixel of both attachments against the CPU value, tolerance 2; pixels that show the clear colour in place of the first surface are counted as holes. With NativeMetal the verdict says how many passes ran in tile memory and used the table (`depth table 4/4`; `NM_A840_GMEM_LRZ=0` is the run without it) |
| `bccopy` | no | Private BC7 2D arrays with 2 slices; the destination has 4 levels. Every level of every slice of both textures is filled with its own blocks by blits from a buffer, then one level is copied from slice 0 of the source to slice 1 of the destination. Seven cases: level 0 of the textures, of views that start at level 1 (two levels) and at level 2 (one level), at 10×10 and 256×256, and at 10×10 from a source with one level | every block of both textures after the uploads and again after the copy: only the copied level of slice 1 may change, and it must hold the source's blocks. `7 of 7 cases right` |
| `parcompile` | no (only with `--only parcompile`) | 24 new compute programs (one kernel, a function constant from the clock), each asked for by three asynchronous requests with function objects of their own, all 72 at once. Each run leaves 24 entries in the driver's shader store. The driver of this repository says in its log how many it compiled at the same time (`nmv2-air-par`, with `NATIVE_METAL_PAR_COMPILE=1`) | every completion handler is called with a pipeline, every pipeline computes what the CPU computes (64 words each); reports the time from the first request to the last answer |
| `scanoutubwc` | yes (only with `--only scanoutubwc`) | 3392×2400 BGRA8 (the built-in panel); one Clear+Store pass of 4 full-screen draws per frame. Contents generated in the shader from the pixel position: `flat` (one colour per layer, best case), `desktop` (about a third each of large flat panels, a smooth wallpaper gradient and text: 1-2 px strokes in 8×16 cells, the same text in every layer, with margins, empty lines, word gaps and ragged line ends), `noise` (a different value per pixel, worst case). Blending: fixed-function 50% (`ff`) and framebuffer fetch (`fetch`, `[[color(0)]]`, same picture). Targets: `compressed` (Private, UBWC by the driver), `iosurface` (linear IOSurface 'BGRA' as WindowServer allocates, `newTextureWithDescriptor:iosurface:plane:0`), `buffer` (linear, buffer-backed). Each target is timed in two blocks per content and blend (order compressed, iosurface, buffer, buffer, iosurface, compressed, `--iters`/2 each); its time is the mean of the two block medians. Before the contents, each target's empty frame (the same pass, clear only, no draws) is timed the same way; its time is subtracted before the ratios, labelled "submit to completion, minus empty frame" (gpu_ms is submit to completion, not true GPU time). stderr: per target the time minus the empty frame, both block medians, p95, the pass path of the content and of the empty frame (tile memory or system memory, and UBWC passes, from the NativeMetal emitter counters when the plug-in exports them, else `path unknown`), the ratios compressed/iosurface and compressed/buffer, then `SCANOUT-UBWC provisional worth=yes|no|not measured` with both desktop ratios (see below; only `--scanout-compare` prints the final `SCANOUT-UBWC worth=`). The timing table shows the compressed target, desktop content | flat: all targets against the CPU value, tolerance 2; desktop and noise: the three targets against each other, exact |
| `fetch_blend_order` | no | 512×512 BGRA8; one pass, ONE draw of 256 large overlapping right triangles, programmable blend `out = fb·0.5 + c_tri·0.5` with a flat per-triangle colour | all pixels against the triangles applied in submission order, tolerance 2; 5 repetitions, worst one reported |

Verdict (`scanout_verdict.h`, the same rule for the single run and for `--scanout-compare PLAIN.json NOUBWC.json`): WindowServer draws in system memory and its passes read their target, so run both runs with `NATIVE_METAL_FORCE_SYSMEM=1` (its value is stored in the JSON). `worth=yes` only when the desktop ratio compressed/iosurface is at most 0.5 for fixed-function AND for framebuffer-fetch blending; `no` above 0.5; `not measured`, with every reason, unless: `NATIVE_METAL_DISABLE_UBWC` is unset in the plain run (and 1 in the second run); the desktop content frames and the empty frames of the compressed and the IOSurface target all report system memory; the UBWC pass counter is known and says 1 for the compressed and 0 for the IOSurface target (0 and 0 in the second run); the pictures agree; the two blocks of each target agree within 10 %; in every desktop content block of the compressed and the IOSurface target, p75 minus p25 is at most 10 % of the block's median (a wider spread means something else was drawing: run the bench with nothing else on the screen); both ratios are finite, and the second run's own ratios lie within 0.9 to 1.1. The ratio covers writing the target only, not a whole WindowServer frame. For true GPU time per pass, a separate run with `NATIVE_METAL_PROFILE_PASSES=1` prints the driver's `[NM-PROF` lines; in that run the scene's own times and ratios are void.

Notes on the references:

- Blend constants sit half-way between 8-bit codes (`(k+0.5)/255`). That keeps every rounding away from a tie, so the CPU reference is exact; Apple GPUs give `max_abs_err 0` everywhere.
- In `fetch_blend_order`, vertices are on integer (pixel-corner) coordinates and exactly one leg of each right triangle has odd length, so no edge passes through a pixel centre. Coverage therefore does not depend on a tie-breaking rule. The CPU reference aborts if it ever meets a pixel centre on an edge.
- In `pass_fusion_matrix`, Apple GPUs apply Clear and Store to the whole 32×32 tile the render area touches, so the 125 pixels between 31×29 and 32×32 end up with the clear colour. Metal does not promise pixel-exact load and store for `renderTargetWidth/Height`. The halo therefore allows the sentinel or the clear colour (the count is reported as `halo_clear`), and any other value is wrong.
- For linear targets (`pass_fusion_matrix` linear combos, `optc_*`), the program reads the backing `MTLBuffer` directly instead of blitting.

## Output

stderr carries a header (device, OS, the `NM_GPU_TIMESTAMPS` value echoed as is; the NativeMetal driver does not read that variable), a timing table (gpu and wall p50/p95/p99, encode p50, how many samples have `gpu_ms > 0`), and a PASS/FAIL line per scenario.

stdout, or the `--json` path, carries one JSON document:

```
{ tool, schema_version, device{name, has_unified_memory, min_linear_texture_alignment_bgra8},
  os, env{NM_GPU_TIMESTAMPS}, config{iters, warmup, only, percentiles}, all_pass,
  scenarios: [ { name, description, timed,
                 n, gpu_ms{n,p50,p95,p99,mean,min,max}, wall_ms{...}, encode_ms{...},   # timed only
                 gpu_ms_positive_fraction, gpu_ms_null_samples,
                 samples{gpu_ms[], wall_ms[], encode_ms[]},
                 pass, error, correctness{...scenario specific...} } ] }
```

Timing per iteration:

- `encode_ms`: from command buffer creation to just before `commit`.
- `wall_ms`: from `commit` until `waitUntilCompleted` returns, measured with `mach_absolute_time`.
- `gpu_ms`: `(GPUEndTime - GPUStartTime) * 1000`. It is `null` when either timestamp is 0.

Percentiles are nearest-rank over all samples. With fewer than 100 samples, p99 is the maximum.
