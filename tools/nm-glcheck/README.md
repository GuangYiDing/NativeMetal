# nm-glcheck

Does OpenGL and OpenCL work on this system, and does the GPU do it? macOS has one OpenGL renderer for GPUs,
`AppleMetalOpenGLRenderer`, and it draws with the Metal driver. So this is also a test of the driver with a program that nobody
here wrote.

```bash
bash build.sh            # Command Line Tools with the macOS SDK
./glcheck                # all cases; the renderer's name first, one line each, the verdict last
./glcheck gl41-mip win-  # only the cases that begin like that
./glcheck --software     # Apple's software renderer
./glcheck --bench        # benchmarks, on both renderers if there are two
./glcheck --list
sudo bash run.sh         # the whole test on the OPPO Pad Mini, with one table at the end
```

It needs a login session. Each case runs in a process of its own: a crash or a hang costs one line. `win-` opens small windows for a
few seconds.

| Cases | What |
|---|---|
| `gl21-` | OpenGL 2.1: fixed function, lines and points, patterns, GLSL 1.20, assembly programs |
| `gl41-` | OpenGL 4.1 core: targets, textures, samples, mipmaps, instances, transform feedback, geometry and tessellation shaders, queries, copies |
| `cl-` | OpenCL: devices, buffers, kernels, local memory, functions, images |
| `win-` | `CAOpenGLLayer`, `NSOpenGLView`, new sizes, several windows |

The expected values are computed by hand from the specifications and stand beside the calls. The OpenGL and OpenCL cases also pass on
Linux with Mesa's llvmpipe 25.2 and pocl 5.0, which have nothing to do with this driver:

```bash
gcc -std=gnu11 glcheck_main.c glcheck_gl.c glcheck_cl.c -o glcheck -lEGL -lOpenGL -lOpenCL -lm -lpthread
```
