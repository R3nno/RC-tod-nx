# Ratchet & Clank: Tools of Destruction (`BCES00052`) — Nintendo Switch Port Progress

Dit document houdt alle stappen en technische wijzigingen bij voor de Nintendo Switch-port op basis van `Re-TeRo17/ratchet-tod-recomp` + `ps3recomp`.

## Milestone 0 — Werkende Windows-referentiebuild (Klaar)
- `BCES00052` (v1.00) `EBOOT.BIN` gedecrypt naar `EBOOT.ELF` (SHA-256 `CD2C37351E840FB3...`).
- PPU (12 chunks, 32.170 functies) en SPU (`spurs_pm_wwsjob`, `igCollBroadSpu`, `igcollspu`, 21 job modules) gelift.
- Native Windows-build (`ref/build/tod.exe`) met Visual Studio 2022 + `clang-cl` + Ninja + `vcpkg` (`SDL2`, `zlib`) gebouwd en geverifieerd in-game (Metropolis).

## Milestone 1A — `ps3recomp_runtime` cross-compilen voor Switch (Klaar)
- Switch CMake-project opgezet in `switch/` met `devkitPro/cmake/Switch.cmake` (`devkitA64` GCC 16.1.0 + `libnx` + `SDL2` + `zlib` + `pthread`).
- Schone Switch POSIX/ARM64 compat-laag toegevoegd in `switch/compat/`:
  - `sys/mman.h` (koppeling naar `switch_vm.c`)
  - `x86intrin.h` / `intrin.h` / `immintrin.h` (ARM64 `cntvct_el0`, `yield`, `__builtin_prefetch`)
  - `switch_preinclude.h` (`win32_compat.h` + `win32_backtrace.h` + `pthread_mutex_timedlock` + SEH-stubs)
  - `dlfcn.h`, `ifaddrs.h`, `sys/syscall.h`, `ucontext.h`
- Minimale `#ifdef __SWITCH__`-guards in `ref/ps3recomp/` (Windows-build blijft onaangetast):
  - `CMakeLists.txt`: x86/Windows-only fast paths uitgesloten op Switch (`anim_*`, `capture_patch`, `rsx_rt`, `rsx_d3d12_*`, `rsx_vulkan_*`, `rsx_draw_engine`, `rsx_dispatch`, `cellNet*`).
  - `libs/filesystem/cellFs.h`, `libs/system/cellSaveData.h`/`.c`: `st_atime`/`st_mtime`/`st_ctime` macro-botsing met newlib opgelost.
  - `libs/spurs/cellSpurs.c`, `runtime/platform/win32_compat.c`, `runtime/syscalls/sys_timer.c`, `runtime/spu/spu_coherency.c`: Win32/POSIX signal/profiler guards.
- `libps3recomp_runtime.a` en `tod_switch_probe.nro` 100% gecompileerd en geverifieerd in Ryujinx (60 FPS).

## Milestone 1B — Sparse PS3 Virtual Memory op Horizon OS (Klaar!)
- `switch/switch_vm.c`: reserveert een **1,75 GB sparse PS3-adresruimte** in Horizon OS's `StackRegion` (`virtmemFindStack` + `virtmemAddReservation`, 0 bytes fysiek RAM) en mapt 64 KB-chunks on-demand uit de Switch-heap via `aligned_alloc` + `svcMapMemory`.
- `ref/ps3recomp/runtime/memory/vm.h`: op `__SWITCH__` is `VM_TOTAL_SIZE = 0x70000000` (1,75 GB) en `VM_STACK_BASE = 0x60000000` (binnen de 1,75 GB arena).
- **Geverifieerd in Ryujinx:** `vm_init() -> rc=0`, `MainMem @0x00010000 = 0xCAFEBABE`, `HighMem @0x40000000 = 0x12345678` — volledig werkend!

## Milestone 1C — Headless Ratchet & Clank `tod_switch.nro` (100% COMPLEET!)
- Alle **12 gelifte PPU-chunks** (32.170 functies) + **24 gelifte SPU-modules** (`spurs_pm_wwsjob`, `igCollBroadSpu`, `igcollspu`, 21 job modules) + PPU boot-scaffold + HLE NID-tabel ge-crosscompiled naar **Nintendo Switch ARM64** met `-Os -g0`.
- `switch/tod_main.cpp`: headless Switch-runner die `vm_init()`, `ppu_load_elf()`, `ppu_recomp_register()`, `ps3_load_prx_modules()`, `ppu_hle_init()`, `cellGame_init_from_paramsfo()`, `rsx_null_backend` en een 60 Hz GCM vblank-klok (`cellGcm_rsx_process_fifo()` + `cellGcmTickVBlank()` + `cellGcmTickFlip()` + `ppu_gcm_pump()`) start vanaf `sdmc:/switch/ratchet_tod/`.
- `switch/switch_stubs.c`: schone link-stubs voor uitgesloten x86/D3D12/PSN-modules + big-endian ARM64 release `rsx_draw_engine_b2_ordered_write32`.
- **Horizon OS fixes (`#ifdef __SWITCH__`):**
  - `switch/tod_main.cpp`: `ppu_run` draait op een aparte `pthread` (4 MB stack); `SDL_Init(SDL_INIT_AUDIO | SDL_INIT_GAMECONTROLLER)` draait één keer op de Switch main thread; `stdout` & `stderr` gaan unbuffered naar `sdmc:/switch/ratchet_tod/` zodat `libnx`'s niet-thread-safe console niet crasht.
  - `ref/ps3recomp/libs/video/cellGcmSys.c` & `vm.h`: 256 MB RSX Local VRAM verplaatst van `0xC0000000` naar `0x60000000` (binnen de 1,75 GB Switch-arena), en `VM_STACK_BASE` naar `0x5A000000` (32 MB).
  - `ref/ps3recomp/libs/spurs/cellSpurs.c`, `spu_channels.c` & `spu_dma.h`: `si->nspus = 1` + coöperatieve `sched_yield()` / `usleep(200)` op Horizon OS.
  - `ref/ps3recomp/runtime/ppu/ppu_loader.cpp`: Switch callback-stack verplaatst van `0xCFFE0000` naar `0x5BFE0000` (eigen 128 KB slot per thread).
  - `switch/CMakeLists.txt` & `switch/tod_main.cpp`: `edgezlib_native.cpp` + `missing_hle.cpp` gelinkt voor native ARM64 `zlib`-decompressie van `game.psarc`.
- **Volledig geverifieerd in Ryujinx (47–54 FPS, 0 crashes!):**
  - `EBOOT.ELF` → `TIER::LoadThread()` → `cellSpurs` `Wws_Job` SPU-DMA's → `cellGcmSys` (`1280x720`, `SetDisplayBuffer`, `SetTile`, `SetZcull`, live `cellGcmSetFlip`s) → `cellPad` (4× Switch Controller) → `geomcullclip0/1` → `cellGame` (`BCES00052`) → **`FIOS 1.2.4`** → **`game.psarc` native zlib-decompressie** → `cellSaveData` → **`cellAudio` + Switch AudioRenderer REV4** → **`NextSynth PS3 v1.2.0`** → **live `[RSX] DRAW_ARRAYS` 3D draw calls!**

## Milestone 3A — Switch Hardware OpenGL 4.3+ / EGL RSX Backend (LIVE IN RYUJINX!)
- `switch/switch_egl.c`: native Nintendo Switch EGL 1.4-context op `nwindowGetDefault()` — geverifieerd: **`nouveau | NV120 | OpenGL 4.3 (Core Profile) Mesa 20.1.0-rc3`**!
- `switch/CMakeLists.txt` & `switch/tod_main.cpp`: `ref/src/stubs/lua_eh.cpp` gelinkt voor native C++ `try`/`catch` Lua 5.1 exception handling (`func_00671A28` / `func_008268B4` — nodig voor het Anark-hoofdmenu!), plus guest page 0 + 256 MB Metropolis-heap gepre-commit.
- `switch/rsx_gl_backend.c`: hardware **DXT1/DXT3/DXT5** (`glCompressedTexImage2D`) + `R8` alpha-mask font-atlassen + texture-cache toegevoegd. **Eerste live Ratchet & Clank-geometrie op Switch GPU geverifieerd op 39–52 FPS!**
- **Geverifieerd:** `l00_s00_inso_fmv.bik` + `l00_s00_logo_fmv.gb.bik` volledig afgespeeld, `audio-rate` op **187,5 blocks/s (100% real-time, 0 underruns)**, `metropolis/level_uncached.psarc` (30,6 MB) uitgepakt met 0 fouten, en `AnarkMovieManagerThread` (hoofdmenu) gestart!
- `switch/tod_main.cpp`: `setenv("PS3_VFS_ROOT", ...)` + 8 MB pre-commit voor alle 4 audio-poorten (`0x58000000..0x587FFFFF`) → beide Bink-introfilms (`l00_s00_inso_fmv.bik`, `l00_s00_logo_fmv.gb.bik`) openen en starten `Bink Audio/IO Thread`.
- `ref/ps3recomp/libs/audio/cellAudio.c`: op `#ifdef __SWITCH__` native `AUDIO_S16SYS` (480 samples = 2× Switch audren) + monotonic-clock pacing (187,5 blocks/s) zodat `port->read_index` NextSynth en Bink nooit meer laat hangen.

## Milestone 3B — Real NV40 Vertex Programs → GLSL 430 + Immediate-Mode RSX + Bink YUV Video (LIVE!)
- **`Press the START button` & `NEW GAME | LOAD | DELETE | OPTIONS` haarscherp leesbaar geverifieerd op Switch GPU!**
- **Live Insomniac-intro audio geverifieerd op Nintendo Switch AudioRenderer (187,5 blocks/s, 0 underruns)!**
- `switch/rsx_vp_glsl.c`: vertaalt `rsx_vp_decompile()` NV40 Vertex Program HLSL live naar **OpenGL 4.3 Core GLSL** (alle 3 NV40 VPs van het titelscherm compileren met 0 fouten op Switch GPU!).
- `ref/ps3recomp/libs/video/rsx_commands.c` & `switch/rsx_gl_backend.c`:
  - Volledige **RSX immediate-mode vertex support** (`SET_VERTEX_DATA2F_M` `0x1880`, `SET_VERTEX_DATA2S_M` `0x1900`, `SET_VERTEX_DATA4UB_M` `0x1940`, `SET_VERTEX_DATA4F_M` `0x1C00`) + `INLINE_ARRAY` (`0x1818`).
  - Zero-copy `GL_R8` GPU texture uploads + hardware **YUV → RGB** shader voor de 1280×720 Bink-achtergrondvideo (`l00_s00_attr_fmv.gb.bik`) én het 1280×373 *Tools of Destruction*-logo!
- `ref/ps3recomp/runtime/syscalls/sys_fs.c` & `switch/tod_main.cpp`: **Fast Boot** (~10s tot titelscherm via `TOD_SKIP_INTRO_FMV` + 16 KB gebufferde SD-logs).
- **LIVE GEVERIFIEERD IN RYUJINX:** Volledig *Ratchet & Clank: Tools of Destruction*-titelscherm inclusief **Metropolis-achtergrondvideo**, **Tools of Destruction-logo** én **`Press the START button`** / **`NEW GAME | LOAD | DELETE | OPTIONS`**!

## Milestone 3C — Real NV40 Fragment Programs → GLSL 430 + FBO Render Targets + 3D Pipeline State (LIVE!)
- `switch/rsx_fp_glsl.c`: vertaalt `rsx_fp_decompile_ex()` NV40 Fragment Program HLSL live naar **OpenGL 4.3 Core GLSL** (inclusief alle 16 texture units, `RSX_TEX_FMT_UNNORM` texel-scaling, `OP_KIL` alpha-cutout, `OP_DIVSQ`, MRT tot 4 targets, en predicated vector writes `mix(...)`).
- `switch/rsx_gl_backend.c`:
  - Aparte 128-entry VS-cache, 128-entry FS-cache en 256-entry gelinkte `(vp_hash, fp_hash)` OpenGL program-cache (met `kFrag3DSrc` als veilige fallback).
  - **Offscreen FBO Render Targets (16 slots):** non-display `surface_color_offset[0]` rendert naar echte OpenGL FBO's (`GL_RGBA8` + `GL_DEPTH24_STENCIL8`) met zero-copy GPU texture binding zodra een latere draw call die render target als texture leest!
  - **Volledige 3D RSX Pipeline State:** `glBlendFuncSeparate`, `glDepthFunc`, `glDepthMask`, `glCullFace`/`glFrontFace`, `glColorMask`, `glViewport`, alle 16 texture units met RSX wrap modes (`REPEAT`/`MIRRORED_REPEAT`/`CLAMP_TO_EDGE`), en `GL_R8` swizzle `{R,R,R,R}` (exact PS3 `B8` default remap) + gecachete VP-UBO uploads.
- `switch/tod_main.cpp`: `cellAudio_switch_preopen()` na `vm_init()` voor 100% betrouwbare Switch `AudioRenderer REV4`; strikte 60 Hz VBlank-pacing en `eglSwapBuffers` alleen bij echte game-flips (`cellGcm_take_flip_pending()`).
- `switch/rsx_gl_backend.c`: **256-entry GPU Texture Cache** op `(ea, w, h, fmt)` + **64-entry Fast FP Lookup** + snelle `memcpy` vertex-fetch.
- `switch/CMakeLists.txt`: alle 12 PPU-chunks + 24 SPU-modules gecompileerd met **`-O2 -mcpu=cortex-a57`** (ARM64 NEON optimalisatie).
- `ref/ps3recomp/runtime/syscalls/sys_ppu_thread.c`, `vm.h`, `cellGcmSys.c`, `switch_vm.c`: Switch VM-arena verkleind naar **1,44 GB** (`0x5C000000`, RSX Local VRAM verplaatst naar `0x30000000`) + `PPU_HOST_STACK_BYTES = 512 KB` → **576 MB vrij in `StackRegion`** voor Mesa/nouveau en alle 30+ PPU/SPU-threads (elimineert `ENOMEM` / `MapMemory() = InvalidMemoryRegion`)!
- **LIVE GEVERIFIEERD IN RYUJINX:** Volledig **full-color** Title Screen (`Press the START button` + `NEW GAME | LOAD | DELETE | OPTIONS`) + **live audio** + **openingscutscene** (Ratchet & Clank bij hun spaceship)!

## Milestone 4 — Clean 3D Metropolis & OpenGL Performance Fixes (KLAAR!)
- `switch/rsx_vp_glsl.c`: `ARL` `(int4)floor(...)` precisie-fix (`* 1.000001`) loste alle groene/olijfkleurige geometry-ribbons op in Metropolis.
- `switch/rsx_gl_backend.c`:
  - `OOB-VA` guard voor `0x50600000..0x57FFFFFF` (voorkomt ~4s/frame software-MMU faults in Eden én Data Abort crashes op echte Switch-hardware) → `fetch` van `~4,190 ms` naar `~90 ms`.
  - `dyn_vbo_track` + `vc_attr_sig` + persistent mapped coherent VBO/UBO rings (`glBufferStorage` + `glMapBufferRange`) → Metropolis van `0.2 FPS` naar `~1.5 FPS` (`1280x720`).
- `switch/CMakeLists.txt` & `ref/ps3recomp/libs/audio/cellAudio.c`: Title Screen naar `~40–45 FPS`, Pause Menu stabiel `60 FPS`, en Switch `AUDIO_S16SYS` queue-sizing gefixt.

## Volgende mijlpaal (Milestone 5) — `deko3d` Native Switch Backend (IN PROGRESS)
- **Implementatie van `deko3d` (`rsx_deko_backend.c`):** overstappen van OpenGL 4.3 (Mesa/EGL) naar Nintendo Switch's low-level **`deko3d`** API om de duizenden losse GL draw/UBO-calls per frame weg te snijden.
- **Compacte vertex-formats + `.dksh` Maxwell shaders:** directe hardware-formats (`f16`/`u8`/`10_10_10_2`) i.p.v. `256`-byte `GlFullVert`, zodat de port richting vloeiende **30–60 FPS** kan groeien.
