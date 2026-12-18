# Debevec-RNL-RTX

Native **Windows 11 ARM64 + NVIDIA Blackwell** Vulkan 1.4 ray-tracing port of **Paul E. Debevec**'s landmark 1998 animation ***Rendering with Natural Light*** (**RNL**), combining faithful Radiance reference parity with modern NVIDIA RTX capabilities (SER, Hardware Spheres & Linear Swept Spheres, Cluster Acceleration Structures, Partitioned TLAS, Cooperative Vector Online Neural Radiance Caching, DLSS Ray Reconstruction / Super Resolution, NVIDIA Reflex, Hardware AV1 HDR10 encoding, and live toggleable Windows 11 scRGB / HDR10 display output).

---

## Credits & Upstream Attribution

**All original artistic, mathematical, and scene authoring credit belongs to Paul E. Debevec:**

- **Project Site:** [Rendering with Natural Light](https://www.pauldebevec.com/RNL/) (`https://www.pauldebevec.com/RNL/`)
- **Original Scene & Code:** [Rendering with Natural Light Source Files](https://www.pauldebevec.com/RNL/Source/) (`https://www.pauldebevec.com/RNL/Source/`)
- **Light Probe Gallery:** [Light Probe Image Gallery](https://www.pauldebevec.com/Probes/) (`https://www.pauldebevec.com/Probes/`)

*Rendering with Natural Light* (**RNL**) was created by **Paul E. Debevec** (with RNL contributors **Kevin Deus**, **Tim Hawkins**, **Gregory Chew**, **David Metzger**, **Hal Wasserman**, and **Chris Wright**) and presented at the **SIGGRAPH 1998 Electronic Theater** in Orlando, Florida. Rendered originally using Greg Ward's **Radiance** simulation package, RNL demonstrated illuminating synthetic objects entirely with **Image-Based Lighting (IBL)** captured via **High Dynamic Range (HDR) Photography** (the UC Berkeley Eucalyptus Grove light probe, `rnl_probe.hdr`):

> Paul Debevec. *"Rendering Synthetic Objects into Real Scenes: Bridging Traditional and Image-Based Graphics with Global Illumination and High Dynamic Range Photography,"* Proceedings of SIGGRAPH 98, pp. 189–198 (July 1998, Orlando, Florida).

This repository contains **only** the new Vulkan 1.4 / Slang / NVIDIA RTX port code (`src/`, `shaders/`, `tests/`, `tools/`, `scripts/`). The original RNL scene files (`rnl_scene.rad`, `anim.vf`, `optrad`, `angmap.cal`, `texmap0.cal`, `gensup1.sh`, `gensup1a.sh`, `rnl_probe.hdr`, `marble.hdr`, `credits.tif`, `pflare.c`) are **not** re-hosted or redistributed here; [`scripts/setup_deps.ps1`](scripts/setup_deps.ps1) downloads them directly from Paul E. Debevec's official RNL Source page for local educational/research rendering.

---

## Architecture & Rendering Tiers

You can switch seamlessly between three real-time GPU rendering tiers at runtime (`1`, `2`, `3` hotkeys or the UI):

### Tier 1 — 1998 Reference Parity (`RenderTier::ReferenceParity`)
- Parses `rnl_scene.rad`, `optrad`, `anim.vf` (all 2,622 camera views, including frame 0 aspect normalization), `gensup1.sh`, and `gensup1a.sh` purely from disk ([`src/scene/`](src/scene/)).
- Separates geometry into hardware **Triangles** (`boxenv`, `coltop`, `colmid`, `colbot`), **Analytic Spheres** (18 spheres including the central glass sphere & outer sphere ring), and **NVIDIA Hardware Linear Swept Spheres** (`VK_NV_ray_tracing_linear_swept_spheres`, 489 LSS segments across 43 stand chains) ([`as_builder.cpp`](src/renderer/as_builder.cpp)).
- Preserves exact Radiance angular-map sampling (`angmap.cal`), diffuse/specular/dielectric BSDFs, and a full GPU port of Paul E. Debevec's `pflare` optical glare cascade (`-ha` multi-pass blur, `-vi 150 400` vignette, `-sh 0.75` soft shoulder, gamma `2.2` for SDR parity) ([`pflare_ref.slang`](shaders/post/pflare_ref.slang)).

### Tier 2 — Blackwell Showcase (`RenderTier::Showcase`)
- **Shader Execution Reordering (SER)** (`VK_NV_ray_tracing_invocation_reorder`).
- **2D Walker-Vose Alias Table** (`probeAliasBuffer`) constructed directly from `angmap.cal`'s solid-angle Jacobian + corner-inpainted mipmapped light probe (`probeShowcase`) for **ReSTIR Env-DI** importance sampling ([`probe_preprocessor.cpp`](src/renderer/probe_preprocessor.cpp)).
- **NVIDIA Streamline ARM64 (`2.14.16`)**: DLSS Ray Reconstruction (`sl.dlss_d`), DLSS Super Resolution (`sl.dlss`), guarded virtual motion vectors, and NVIDIA Reflex low-latency telemetry (`sl.reflex`).
- Interactive split-wipe comparison and fast showcase `pflare` bloom.

### Tier 3 — Neural & Spectral Rendering (`RenderTier::Tier3Neural`)
- **Spectral Dispersion & Caustics**: `64^3` Jakob-Hanika spectral LUT with Hartmann refractive dispersion for dielectric spheres and crystal caustics ([`spectral_lut.cpp`](src/renderer/spectral_lut.cpp), [`rnl_caustics.slang`](shaders/pt/rnl_caustics.slang), [`rnl_caustics_resolve.slang`](shaders/pt/rnl_caustics_resolve.slang)).
- **Blackwell Mega-Geometry**: Cluster Acceleration Structures (**CLAS**, `VK_NV_cluster_acceleration_structure`) subdividing the marble pedestal combined with Partitioned TLAS (**PTLAS**, `VK_NV_partitioned_acceleration_structure`).
- **Online Cooperative Vector Neural Radiance Cache (NRC)**: A `32 -> 64 -> 64 -> 4` MLP (`VK_NV_cooperative_vector`) trained continuously online per frame (`nrc_train.slang` + `nrc_adam.slang` + `vkCmdConvertCooperativeVectorMatrixNV`) using NVIDIA RTXNS Slang shaders ([`nrc_cache.cpp`](src/renderer/nrc_cache.cpp)).

---

## Windows 11 + NVIDIA GB10 HDR & AV1 Export

- **Live Toggleable HDR Display (`F10`)**:
  - Supports **scRGB 16-bit floating point** (`VK_FORMAT_R16G16B16A16_SFLOAT` / `VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT`) and **HDR10 ST.2084 PQ 10-bit** (`VK_FORMAT_A2B10G10R10_UNORM_PACK32` / `VK_COLOR_SPACE_HDR10_ST2084_EXT`) alongside standard **SDR** (`VK_FORMAT_B8G8R8A8_UNORM`).
  - Queries display capabilities and panel luminance bounds via Windows DisplayConfig (`GET_ADVANCED_COLOR_INFO_2`, `GET_SDR_WHITE_LEVEL`) + DXGI `IDXGIOutput6::GetDesc1`, and drives `VK_EXT_hdr_metadata` ([`vk_context.cpp`](src/platform/vk_context.cpp), [`hdr_display.slang`](shaders/post/hdr_display.slang)).
  - Opt-in **Sync Win11 OS HDR** (`--sync-os-hdr` or UI checkbox) switches Windows 11 display HDR cleanly when toggled and restores the initial OS HDR setting on exit.
  - Linear-space Dear ImGui fragment shaders (`imgui_scrgb.slang`) keep the overlay crisp at 220 nits when HDR is active.
- **Hardware Queue 4 AV1 HDR10 Export**:
  - Encodes 10-bit P010 BT.2020 SMPTE 2084 video directly on Vulkan's hardware video encode queue (`VK_KHR_video_encode_av1`) and muxes via FFmpeg (`libavformat`/`libavcodec`) with credits fade (`credits.tif`) ([`av1_exporter.cpp`](src/video/av1_exporter.cpp), [`p010_pack.slang`](shaders/post/p010_pack.slang)).

---

## Controls & CLI Options

### Interactive Controls
| Input | Action |
| :--- | :--- |
| `1` / `2` / `3` | Switch Tier 1 (Reference Parity), Tier 2 (Showcase), or Tier 3 (Neural/Spectral) |
| `F10` | Toggle HDR display output (`SDR-8U` <-> `scRGB-16F` / `HDR10-PQ`) |
| `F11` / `Alt+Enter` | Toggle borderless/exclusive fullscreen |
| `H` | Show / hide the ImGui controls panel |
| `Esc` | Exit cleanly |

### CLI Flags (`debevec_rtx.exe`)
- `--headless` — Render without creating an interactive window (paired with `--dump-raw <path>` / `--dump-final <path>`)
- `--tier <1|2|3>` — Starting rendering tier (defaults to Tier 1 Reference Parity)
- `--frame <0..2621>` — Camera frame index in `anim.vf` (default `2621`)
- `--spp <N>` — Samples per pixel for headless parity rendering (default `64`)
- `--res <WxH>` — Showcase / Tier 3 output resolution (default `1920x1080`)
- `--dlss <off|perf|balanced|quality|ultra|dlaa>` — DLSS mode (default `quality`)
- `--hdr` / `--hdr10` / `--sdr` (`--no-hdr`) — Override initial interactive HDR mode (defaults to matching Windows 11 OS HDR)
- `--sync-os-hdr` — Opt in to toggling Windows 11 OS HDR alongside `--hdr` / `F10` (restored on exit)
- `--fullscreen` — Launch directly in fullscreen
- `--export-av1 <file.mkv|mp4>` — Export HDR10 AV1 video (`--export-range <start:count>`, `--hdr-nits <nits>`)
- `--smoke-frames <N>` — Render N interactive frames and print validation/HDR telemetry before exiting cleanly

---

## Prerequisites & Setup (Windows 11 ARM64)

1. **Hardware / OS**: Windows 11 ARM64 with an NVIDIA RTX Blackwell GPU (tested on RTX Spark / GB10) and current NVIDIA Vulkan driver.
2. **Tools**:
   - Visual Studio 2022/2026 Build Tools with ARM64 C++ toolchain (`vcvarsarm64.bat`)
   - CMake >= 3.25 + Ninja
   - [vcpkg](https://github.com/microsoft/vcpkg) at `C:\vcpkg` (manifest dependencies in [`vcpkg.json`](vcpkg.json): `glfw3`, `imgui`, `vulkan-memory-allocator`, `glm`, `volk`, `tiff`, `stb`, `tinyexr`, `nlohmann-json`, `gtest`)
   - LunarG Vulkan SDK `1.4.370.0+` (`C:\VulkanSDK\1.4.370.0`)
   - FFmpeg ARM64 dev libraries (`C:\tools\ffmpeg`)
   - [Shader Slang](https://github.com/shader-slang/slang/releases) (`v2026.24.1` Windows `aarch64`) in `third_party/slang/`
   - [NVIDIA Streamline SDK](https://github.com/NVIDIA-RTX/Streamline) (`v2.14.16` Windows ARM64) in `third_party/streamline/`
3. **Fetch RNL Scene Assets & NVIDIA RTXNS**:
   ```powershell
   .\scripts\setup_deps.ps1 -IncludeReferenceImages
   ```

### Build & Run Tests
From a Visual Studio **ARM64** developer command prompt (or after invoking `vcvarsarm64.bat`):
```powershell
cmake --preset arm64-release
cmake --build build/arm64-release --parallel
ctest --test-dir build/arm64-release --output-on-failure
```

---

## Running the App

CMake automatically compiles all `.spv` shaders to `build\arm64-release\shaders\` and stages Streamline ARM64, FFmpeg, and vcpkg runtime DLLs next to `debevec_rtx.exe`.

- **Interactive launch (starts in Tier 1 Reference Parity; matches current Windows 11 HDR state):**
  ```powershell
  .\build\arm64-release\debevec_rtx.exe
  ```
- **Interactive Tier 3 Fullscreen HDR Showcase (auto-enables Windows 11 OS HDR and restores it on exit):**
  ```powershell
  .\build\arm64-release\debevec_rtx.exe --tier 3 --hdr --sync-os-hdr --fullscreen
  ```
  Use `1`/`2`/`3` to switch tiers live, `F10` to toggle HDR (`scRGB-16F` or `--hdr10` PQ <-> `SDR-8U`), `F11` / `Alt+Enter` for fullscreen, `H` to toggle the UI, and the **Fill** button in Tier 2/3 to match your display resolution.
- **Headless 1998 Reference Parity render + optional verification against original RNL reference screenshot:**
  ```powershell
  .\build\arm64-release\debevec_rtx.exe --headless --tier 1 --frame 2621 --spp 64 --dump-final rnl_ref_2621.png --dump-raw rnl_raw_2621.hdr
  python .\tools\verify_render.py --render rnl_ref_2621.png --reference .\rnl_reference\step8e.jpg
  ```
- **Hardware Queue 4 AV1 HDR10 Export (`BT.2020` / `ST.2084` `.mkv`):**
  ```powershell
  .\build\arm64-release\debevec_rtx.exe --tier 3 --res 1920x1080 --export-av1 rnl_tier3_hdr10.mkv --export-range 2500:120 --hdr-nits 1000
  python .\tools\verify_video.py --video rnl_tier3_hdr10.mkv --min-frames 120
  ```

---

## License & Third-Party Notices

- **This Port (`src/`, `shaders/`, `tests/`, `tools/`, `scripts/`, CMake build scripts):** Licensed under the [MIT License](LICENSE).
- **Original *Rendering with Natural Light* (RNL) Assets (not included in this repository):**
  - RNL scene files, textures, animation viewfiles, and light probe (`rnl_probe.hdr`) are hosted separately at [Rendering with Natural Light Source Files](https://www.pauldebevec.com/RNL/Source/) without a formal open-source license grant; all upstream rights remain with **Paul E. Debevec**.
  - On the [Light Probe Image Gallery](https://www.pauldebevec.com/Probes/), Paul Debevec notes: *"Images Copyright © 1998, 1999 Paul Debevec. If you'd like to use them, let us know!"* (`paul@debevec.org`). Please respect non-commercial, academic, and research norms and contact Paul Debevec directly for any other use or permission.
  - `rnl_source/pflare.c` is `Copyright (c) 1998 Regents of the University of California` (Paul Debevec's modified Radiance `psum.c`). The shader [`shaders/post/pflare_ref.slang`](shaders/post/pflare_ref.slang) is an independent GPU implementation referencing the published optical algorithm.
- **Dear ImGui** Vulkan backend adaptation ([`imgui_impl_vulkan.cpp`](third_party/imgui_backends/imgui_impl_vulkan.cpp)) — Omar Cornut & contributors (MIT License), built with `IMGUI_IMPL_VULKAN_USE_VOLK`.
- **External SDKs & Libraries:** **NVIDIA RTXNS** (`third_party/rtxns`, pinned commit `cf17371cd6bf5bfa90f825f95549489ad4e3d141`, NVIDIA RTX SDKs License), **NVIDIA Streamline SDK** (`2.14.16`), **Shader Slang** (`2026.24.1`), **Vulkan SDK**, **FFmpeg**, **Volk**, **VMA**, **GLFW**, **GLM**, **libtiff**, **tinyexr**, **nlohmann/json**, **stb**, and **GoogleTest** remain governed by their respective upstream licenses.
