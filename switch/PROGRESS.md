# Ratchet & Clank: Tools of Destruction (`BCES00052`) — Nintendo Switch Port Progress

This document tracks all milestones and technical changes for the Nintendo Switch port based on `Re-TeRo17/ratchet-tod-recomp` and `ps3recomp`.

## Milestone 0 — Working Windows Reference Build (Done)
- Decrypted `BCES00052` (v1.00) `EBOOT.BIN` to `EBOOT.ELF` (SHA-256 `CD2C37351E840FB3...`).
- Lifted PPU (12 chunks, 32,170 functions) and SPU (`spurs_pm_wwsjob`, `igCollBroadSpu`, `igcollspu`, 21 job modules).
- Built native Windows reference (`ref/build/tod.exe`) with Visual Studio 2022 + `clang-cl` + Ninja + `vcpkg` (`SDL2`, `zlib`) and verified in-game (Metropolis).

## Milestone 1A — Cross-Compiling `ps3recomp_runtime` for Switch (Done)
- Set up Switch CMake project in `switch/` with `devkitPro/cmake/Switch.cmake` (`devkitA64` GCC 16.1.0 + `libnx` + `SDL2` + `zlib` + `pthread`).
- Added clean Switch POSIX/ARM64 compatibility headers in `switch/compat/`:
  - `sys/mman.h` (wired to `switch_vm.c`)
  - `x86intrin.h` / `intrin.h` / `immintrin.h` (ARM64 `cntvct_el0`, `yield`, `__builtin_prefetch`)
  - `switch_preinclude.h` (`win32_compat.h`, `win32_backtrace.h`, `pthread_mutex_timedlock`, SEH stubs)
  - `dlfcn.h`, `ifaddrs.h`, `sys/syscall.h`, `ucontext.h`
- Minimal `#ifdef __SWITCH__` guards in `ref/ps3recomp/` (Windows build stays untouched):
  - `CMakeLists.txt`: excluded x86/Windows-only fast paths on Switch (`anim_*`, `capture_patch`, `rsx_rt`, `rsx_d3d12_*`, `rsx_vulkan_*`, `rsx_draw_engine`, `rsx_dispatch`, `cellNet*`).
  - `libs/filesystem/cellFs.h`, `libs/system/cellSaveData.h`/`.c`: fixed `st_atime`/`st_mtime`/`st_ctime` macro collisions with newlib.
  - `libs/spurs/cellSpurs.c`, `runtime/platform/win32_compat.c`, `runtime/syscalls/sys_timer.c`, `runtime/spu/spu_coherency.c`: Win32/POSIX signal/profiler guards.
- Compiled `libps3recomp_runtime.a` and `tod_switch_probe.nro` and verified in Ryujinx at 60 FPS.

## Milestone 1B — Sparse PS3 Virtual Memory on Horizon OS (Done)
- `switch/switch_vm.c`: reserves a sparse PS3 virtual address space in Horizon OS `StackRegion` (`virtmemFindStack` + `virtmemAddReservation`, 0 bytes physical RAM) and maps 64 KB chunks on demand from the Switch heap via `aligned_alloc` + `svcMapMemory`.
- Verified `vm_init()`, `MainMem`, and `HighMem` allocations cleanly.

## Milestone 1C — Headless Ratchet & Clank `tod_switch.nro` (Done)
- Cross-compiled all **12 lifted PPU chunks** (32,170 functions) + **24 lifted SPU modules** + PPU boot scaffold + HLE NID table to **Nintendo Switch ARM64**.
- `switch/tod_main.cpp`: Switch runner handling `vm_init()`, `ppu_load_elf()`, `ppu_recomp_register()`, `ps3_load_prx_modules()`, `ppu_hle_init()`, `cellGame_init_from_paramsfo()`, and the 60 Hz GCM vblank loop (`cellGcm_rsx_process_fifo()`, `cellGcmTickVBlank()`, `cellGcmTickFlip()`, `ppu_gcm_pump()`) from `sdmc:/switch/ratchet_tod/`.
- `switch/switch_stubs.c`: clean link stubs for excluded x86/D3D12/PSN modules + big-endian ARM64 release `rsx_draw_engine_b2_ordered_write32`.
- **Horizon OS fixes (`#ifdef __SWITCH__`):**
  - `switch/tod_main.cpp`: `ppu_run` runs on a dedicated `pthread` (4 MB stack); `SDL_Init(SDL_INIT_AUDIO | SDL_INIT_GAMECONTROLLER)` runs on the Switch main thread; `stdout` & `stderr` are redirected to `sdmc:/switch/ratchet_tod/`.
  - `switch/CMakeLists.txt` & `switch/tod_main.cpp`: linked `edgezlib_native.cpp` + `missing_hle.cpp` for native ARM64 `zlib` decompression of `game.psarc`.
- **Verified boot chain:** `EBOOT.ELF` → `TIER::LoadThread()` → `cellSpurs` `Wws_Job` SPU DMAs → `cellGcmSys` → `cellPad` → `geomcullclip0/1` → `cellGame` (`BCES00052`) → `FIOS 1.2.4` → `game.psarc` native zlib decompression → `cellSaveData` → `cellAudio` + Switch `AudioRenderer REV4` → `NextSynth PS3 v1.2.0` → live RSX 3D draw calls.

## Milestone 3A — Switch Hardware OpenGL 4.3+ / EGL RSX Backend (Done)
- `switch/switch_egl.c`: native Nintendo Switch EGL 1.4 context on `nwindowGetDefault()`.
- `switch/CMakeLists.txt` & `switch/tod_main.cpp`: linked `ref/src/stubs/lua_eh.cpp` for native C++ `try`/`catch` Lua 5.1 exception handling (required by the Anark main menu) and pre-committed guest memory regions.
- `switch/rsx_gl_backend.c`: hardware **DXT1/DXT3/DXT5** (`glCompressedTexImage2D`) + `R8` alpha-mask font atlases + GPU texture cache.

## Milestone 3B — Real NV40 Vertex Programs → GLSL 430 + Immediate-Mode RSX + Bink YUV Video (Done)
- `switch/rsx_vp_glsl.c`: translates `rsx_vp_decompile()` NV40 Vertex Program HLSL to **OpenGL 4.3 Core GLSL** at runtime.
- `ref/ps3recomp/libs/video/rsx_commands.c` & `switch/rsx_gl_backend.c`:
  - Full **RSX immediate-mode vertex support** (`SET_VERTEX_DATA2F_M`, `SET_VERTEX_DATA2S_M`, `SET_VERTEX_DATA4UB_M`, `SET_VERTEX_DATA4F_M`) + `INLINE_ARRAY`.
  - Zero-copy `GL_R8` GPU texture uploads + hardware **YUV → RGB** shader for the 1280×720 Bink title screen video (`l00_s00_attr_fmv.gb.bik`).
- `ref/ps3recomp/libs/audio/cellAudio.c`: Switch-specific `AUDIO_S16SYS` queue sizing and monotonic-clock pacing.

## Milestone 3C — Real NV40 Fragment Programs → GLSL 430 + FBO Render Targets + 3D Pipeline State (Done)
- `switch/rsx_fp_glsl.c`: translates `rsx_fp_decompile_ex()` NV40 Fragment Program HLSL to **OpenGL 4.3 Core GLSL** (16 texture units, `RSX_TEX_FMT_UNNORM` scaling, `OP_KIL`, `OP_DIVSQ`, MRT up to 4 targets, predicated writes).
- `switch/rsx_gl_backend.c`:
  - Separate VS/FS/linked program caches, offscreen FBO render targets (`GL_RGBA8`, `GL_RGBA16F`, `GL_DEPTH24_STENCIL8`), zero-copy RTT texture binding, and full RSX 3D pipeline state.
- `ref/ps3recomp/runtime/syscalls/sys_ppu_thread.c`, `vm.h`, `cellGcmSys.c`, `switch_vm.c`: Switch VM arena tuned to **1.44 GB** (`0x5C000000`, RSX Local VRAM at `0x30000000`) + `PPU_HOST_STACK_BYTES = 512 KB`, leaving ample `StackRegion` headroom for Mesa/nouveau and 30+ PPU/SPU threads.

## Milestone 4 — Clean 3D Metropolis & OpenGL Performance Fixes (Done)
- `switch/rsx_vp_glsl.c`: fixed `ARL` `(int4)floor(...)` precision (`* 1.000001`), eliminating all olive/dark geometry ribbons in Metropolis.
- `switch/rsx_gl_backend.c`:
  - Added `OOB-VA` guard for `0x50600000..0x57FFFFFF` (eliminates ~4s/frame software-MMU traps in Eden and prevents Data Abort crashes on real Switch hardware), cutting `fetch` from `~4,190 ms` to `~90 ms`.
  - Added `dyn_vbo_track`, `vc_attr_sig`, and persistent mapped coherent VBO/UBO rings (`glBufferStorage` + `glMapBufferRange`), lifting Metropolis from `0.2 FPS` to `~1.5 FPS` (`1280x720`).
- `switch/CMakeLists.txt` & `ref/ps3recomp/libs/audio/cellAudio.c`: Title Menu runs at `~30–45 FPS`, Pause Menu at `60 FPS`, and Switch `AUDIO_S16SYS` buffer sizing is fixed.

## Milestone 5 — `deko3d` Native Switch Backend (Done)
- Implemented `switch/rsx_deko_backend.c` + `switch/build_deko.sh` (`USE_DEKO3D=1`), replacing OpenGL 4.3 / Mesa driver overhead with Switch's low-level **`deko3d`** command buffer API (`DkCmdBuf`, `DkQueue`, `DkSwapchain`).
- **Maxwell `.dksh` shader pipeline & caching:** Added `deko_shaders_bin.h`, `dk_resolve_shaders`, FNV shader cache (`DK_SH_CACHE_SIZE`) with `fp_head`/`vp_head`/`sh_gen` invalidation, and `s_dk.vp_in_mask` input pruning so only live vertex attributes are packed.
- **ARM64 NEON vertex packing & GPU caching:** Implemented `dk_emit_verts_packed` NEON fast paths (`F32`, `F16`x2/x3/x4, `S16_NORM`, `S16`, `U8_NORM`), zero-stride attribute broadcast, static `quad_ib_gpu`/`qstrip_ib_gpu` index buffers, `vb_mem`/`ib_mem`/raw-IB hash caches, and `DkMemBlockFlags_CpuCached` with aligned `dkMemBlockFlushCpuCache` flushes.
- **RSX FIFO & SPU runtime speedups:** Added `rsx_sw_vdata_one` and restored `NV4097_SET_ZSTENCIL_CLEAR_VALUE` / `NV4097_SET_COLOR_CLEAR_VALUE` / `NV4097_CLEAR_SURFACE` in `rsx_sw_fast_one`, `shader_dirty` tracking for `SET_TRANSFORM_PROGRAM` / `SET_TRANSFORM_BRANCH_BITS`, and `g_spu_fast_fp` in `spu__nv_rz_fin`.
- **Verified in Eden v0.2.1:** 3D Metropolis renders cleanly at **~6 FPS outdoors / ~13–15 FPS indoors** (up ~4x from ~1.5 FPS on OpenGL), Game Options runs smoothly, and the Pause Menu hits a locked **60 FPS (16.68 ms)**.

## Milestone 6 — Phase 2 CPU, GPU Vertex & Audio Timing Optimization (In Progress)
- `switch/rsx_deko_backend.c`:
  - Removed redundant `s_last_vp_c` `memcmp` + double `memcpy` on VP constant uploads (~32% faster `vp_c` upload, cutting `total_fifo_ms` indoors from `280 ms` to `250 ms`).
  - Removed per-vertex `__builtin_prefetch` (`PRFM`) overhead in `dk_emit_verts_packed` and added ARM64 NEON `vrev32q_u8` fast path for `float3` attributes (`Position`/`Normal`/`Tangent`).
- `ref/ps3recomp/runtime/syscalls/sys_fs.c`: Disabled `fmv_skip_active()` by default on `#ifdef __SWITCH__` (prevents 512 MB guest RAM scans on Start button presses; opt-in via `TOD_FMV_SKIP=1`).
- **Next up:**
  - Offload dynamic Edge Geometry vertex decoding (`~450k verts/frame`, `~38–40 ms/frame`) from CPU `float4` expansion to native compact GPU vertex formats.
  - Profile & optimize hot SPURS SPU workloads (`1067A000` audio synth + `10678F80` graphics) and benchmark on real Nintendo Switch hardware without Eden's Dynarmic JIT overhead.
  - Stabilize 3D gameplay audio timing and reduce the ~1.3s Main Menu Bink/PSARC init hitch.

## Milestone 7 — Quality-of-Life & Visual Enhancements (Planned)
- **Internal Resolution Scaling (1080p Docked OC option):** Add a menu/config toggle to scale RSX render targets, viewports, and scissors (e.g., `1.0x` 720p Handheld / `1.5x` 1080p Docked with Switch OC) while keeping UI/HUD and shadow maps aligned — leverages unused Tegra X1 GPU headroom without adding CPU/SPURS load.
- **Difficulty Selector:** Port upstream `ratchet-tod-recomp`'s difficulty changer so players aren't locked to the hardest default difficulty.
- **Native Switch Save Support & PS3/PC Save Converter Tool:** Move saves to native Switch Horizon SaveData (so save files can be managed and deleted from Switch System Settings) and build a lightweight GUI save converter (Python/C) to convert PS3 / PC (`ratchet-tod-recomp`) saves to Switch format.
