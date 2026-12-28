# NativeMetal

Mainline native **Metal -> Adreno 740/750** GPU driver for UniXNU on macOS 27 and iOS/iPadOS 27, with zero `metal2vulkan`, Vulkan/Turnip, or `libLLVM` dependency.

- **Pipeline**: `objc/NativeAdrenoMetalV2` -> `cpp/air-to-nir` (direct AIR 2.9 -> NIR -> IR3 + atomic v3 disk cache) -> `rust/metal-plan` -> `cpp/pm4-a740` -> `rust/backend-xnu-adreno` -> `UniXNU/Adreno740`.
- **Capabilities**: Hybrid 16 KiB/4 KiB CPU + 4 KiB GPU IOVA (2 MiB / 64 KiB aligned), Method 21 `SubmitManifestFlex`, UBWC 4.0 direct/companion DPU scanout, 120 Hz async WindowServer/backboardd pacing, and `tools/rust_arm64e_pac.cpp` for arm64e builds.
- **Adreno 829/830/840 (A8XX)**: the same pipeline with its own command emitter, texture descriptors and UBWC layouts in `cpp/pm4-a8xx`; every place that differs asks for the chip.

Build and interface details: [documentation](https://unixnu.com/drivers/native-metal). Component sources and dependencies: [catalog](https://unixnu.com/reference/components).

## Build for the Adreno 829 (branch `opd2515`)

On a Mac with Apple silicon, the Command Line Tools and a macOS 27 SDK; nothing else has to be installed, and nothing is:

```sh
tools/build-bundle build/out              # build/out/NMAdrenoMetal.bundle, and build/out/build.txt says what it was made from
tools/compare-bundles build/out/NMAdrenoMetal.bundle <another one>
```

Every input is pinned: Mesa by commit and tree (`manifests/mesa_pin_a8xx.json`), the tools and Rust by SHA-256 (`manifests/bundle_downloads.txt`).
`tools/build-bundle --help` lists the steps. The bundle is signed ad hoc; the system that loads it has to trust its CDHash. This branch is kept for the
[OPPO Pad Mini port](https://github.com/GuangYiDing/OPPO-Pad-Mini-macOS-Release), which pins a commit of it. Origins and licences: [NOTICE](NOTICE).

## Optional Hexagon offload on OPD2515

The bundle includes the [MPSGraph and matrix client](objc/NativeAdrenoMetalV2/npu/README.md).
It runs on the GPU by default. With the matching [OPDNativeNPU daemon](https://github.com/Weverses/OPPO-Pad-Mini-macOS-Release/tree/b60f838ace0090860593c77cb9f2f8e5a799279f/tools/tablet/OPDNativeNPU)
and DSP module (ABI 0x0001001d), set `NM_NPU_OFFLOAD=1` for one application. FP32 stays on the GPU
unless you also opt into reduced precision with `NM_NPU_FP32=1`. Unsupported calls, failed comparisons
and slower candidates stay on Metal. The other Adreno devices do not install the offload hooks.

`tools/build-bundle-a829 build/out` is the same builder under the name expected by the Pad Mini integration.
To check the queue path locally, run `NMV2_OBJC_TEST_FILTER=test_npu_submission python3 tools/run_objc_tests.py --npu`.
