# RC-tod-nx — *Ratchet & Clank: Tools of Destruction* (Nintendo Switch Port)

> **Status: Active Work In Progress (WIP)** — We are actively developing and testing this port. It is **not** a finished release yet; 3D in-game gameplay (Metropolis) is currently being verified on non-Ryujinx/real Switch hardware before any public release.

A native **Nintendo Switch** (`devkitA64` / `libnx` ARM64) static recompilation port of *Ratchet & Clank: Tools of Destruction* (EU `BCES00052` v1.00), built on top of [`Re-TeRo17/ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) and [`sp00nznet/ps3recomp`](https://github.com/sp00nznet/ps3recomp).

> **Legal Notice:** This repository contains **zero** copyrighted game assets, binaries, keys, `EBOOT.BIN`/`EBOOT.ELF`, `.psarc` archives, or lifted game code. You must supply your own legally dumped copy of *Ratchet & Clank: Tools of Destruction* (`BCES00052`).

---

## Current Progress

### Working & Verified
- **ARM64 Cross-Compilation (`devkitA64` GCC 16.1 + `libnx`):** Full `ps3recomp_runtime` + 12 lifted PPU chunks (32,170 functions) + 24 lifted SPU modules compiled to a 60.2 MB Nintendo Switch `.nro` (`-O2 -mcpu=cortex-a57` for runtime/GPU/SPU, `-Os` for lifted PPU chunks).
- **1.44 GB Sparse PS3 Virtual Memory (`switch/switch_vm.c`):** Reserves a sparse PS3 address space in Horizon OS `StackRegion` (`0` `InvalidMemoryRegion` errors), relocates RSX Local VRAM to `0x30000000`, and transparently remaps PS3 Raw SPU MMIO (`0xE0000000` -> `0x50000000`).
- **Native Switch OpenGL 4.3 Core / EGL RSX Backend (`switch/rsx_gl_backend.c`, `switch/switch_egl.c`):**
  - Real **NV40 Vertex Programs -> GLSL 430** (`switch/rsx_vp_glsl.c`) with 512-slot VP constant UBO.
  - Real **NV40 Fragment Programs -> GLSL 430** (`switch/rsx_fp_glsl.c`) with 16 texture units, `UNNORM` scaling, `OP_KIL`, MRT, and predicated writes.
  - Offscreen **FBO Render Targets** with zero-copy GPU texture binding, **256-entry GPU Texture Cache**, hardware **DXT1/3/5**, and full RSX immediate-mode vertex support (`0x1880`, `0x1900`, `0x1940`, `0x1C00`).
- **Switch Audio & Controller:**
  - Native Switch `AudioRenderer REV4` via SDL2 (`AUDIO_S16SYS`, 480-sample buffer, monotonic pacing at 187.5 blocks/s, 0 underruns).
  - Switch Pro Controller / Joy-Con input via `cellPad`.
- **Game Boot & Frontend:**
  - Full-color **Title Screen** (animated Metropolis background video + logo + crisp readable `Press the START button` & `NEW GAME | LOAD | DELETE | OPTIONS`).
  - Savegame loading (`cellSaveData` / `GAME.SAV`), native ARM64 `zlib` decompression of **248.9 MB** Metropolis `.psarc` archives (0 errors), and live Switch `pthread` Raw SPUs (`igcollspu` #111 + `igCollBroadSpu` #110).

### In Progress / Known Limitations
- **3D Metropolis Gameplay Verification:** Level loading, collision SPUs (`igcollspu`/`igCollBroadSpu`), and Lua scripts all start cleanly; testing in Ryujinx 1.4.0 currently hits Ryujinx's own `.NET ARMeilleure` JIT cache expansion crash (`512 MB -> 768 MB`, `0x80131506`) due to the 60 MB static-recomp binary size. Next step is verifying 3D Metropolis directly on **real Nintendo Switch hardware** / Dynarmic-based emulators.
- **Bink FMV Performance:** 1280x720 Bink videos decode in software on lifted PPU code (heavy under emulator JIT).
- **Planet Load Caching:** Planned SD-card PSARC read-buffering & larger texture cache utilizing remaining Switch RAM.

---

## Repository Structure

```text
RC-tod-nx/
├── switch/                     # Nintendo Switch port source code
│   ├── CMakeLists.txt          # devkitA64 / libnx Switch CMake build
│   ├── build_switch.sh         # One-command MSYS2/devkitPro build script
│   ├── tod_main.cpp            # Switch runner, VM pre-commit, 60 Hz GCM clock, audio pre-open
│   ├── switch_vm.c             # 1.44 GB sparse PS3 VM in Horizon OS StackRegion
│   ├── switch_egl.c            # Native Switch EGL 1.4 / OpenGL 4.3 Core context
│   ├── rsx_gl_backend.c        # Hardware OpenGL 4.3 RSX backend + FBOs + 256-entry tex cache
│   ├── rsx_vp_glsl.c           # NV40 Vertex Program HLSL -> GLSL 430 translator
│   ├── rsx_fp_glsl.c           # NV40 Fragment Program HLSL -> GLSL 430 translator
│   ├── switch_stubs.c          # Switch platform stubs + atomic BE GCM label writes
│   ├── compat/                 # POSIX / ARM64 NEON compatibility shims for newlib/devkitA64
│   └── PROGRESS.md             # Detailed milestone-by-milestone engineering log
└── patches/
    └── ps3recomp-switch.patch  # Clean #ifdef __SWITCH__ patches for ps3recomp runtime
```

---

## Credits
- [`Re-TeRo17/ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) — Reference Ratchet & Clank: ToD static recompilation project
- [`sp00nznet/ps3recomp`](https://github.com/sp00nznet/ps3recomp) — PS3 static recompiler, PPU/SPU lifters, NV40 decompilers, and HLE runtime
- `devkitPro` / `libnx` / Mesa `nouveau` — Nintendo Switch homebrew toolchain & OpenGL stack
