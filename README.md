<div align="center">
  <h1>RC-tod-nx</h1>
  <p><strong>An experimental native Nintendo Switch port of <em>Ratchet &amp; Clank: Tools of Destruction</em> (PS3), built via static recompilation.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/status-Work%20in%20Progress-f59e0b?style=flat-square" alt="Status" />
    <img src="https://img.shields.io/badge/platform-Nintendo%20Switch%20(ARM64)-e60012?style=flat-square" alt="Nintendo Switch" />
    <img src="https://img.shields.io/badge/renderer-OpenGL%204.3%20Core-3b82f6?style=flat-square" alt="OpenGL 4.3" />
    <img src="https://img.shields.io/badge/title-BCES00052%20(EU%20v1.00)-6366f1?style=flat-square" alt="BCES00052" />
    <a href="https://github.com/R3nno/RC-tod-nx/stargazers"><img src="https://img.shields.io/github/stars/R3nno/RC-tod-nx?style=flat-square" alt="Stars" /></a>
  </p>

  <p>
    <a href="#what-works-right-now-wip">What works</a> ·
    <a href="#the-stack">The stack</a> ·
    <a href="#legal--bring-your-own-files">Your game files</a> ·
    <a href="#planned">Planned</a> ·
    <a href="switch/PROGRESS.md">Dev Log</a>
  </p>
</div>

<p align="center">
  <img src="assets/preview.png" alt="RC-tod-nx Title Screen running on Nintendo Switch OpenGL 4.3" width="32%" />
  <img src="assets/metropolis_3d.png" alt="Ratchet & Clank rendering in 3D Metropolis on Switch OpenGL 4.3" width="32%" />
  <img src="assets/metropolis_plaza.jpg" alt="Ratchet walking across sunlit Metropolis plaza on Switch OpenGL 4.3" width="32%" />
</p>

---

*Ratchet & Clank: Tools of Destruction* was literally my very first game and holds a ton of great memories for me. After seeing what's now possible with PS3 static recompilation ([`ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) and [`ps3recomp`](https://github.com/sp00nznet/ps3recomp)), I wanted to see how far we could push a native **Nintendo Switch** port (`devkitA64` / `libnx`).

Right now this repo is **very much a Work in Progress** — I'm sharing it early so people can follow along, check the code, or help test, **not** as a finished release. I don't want to put out a half-baked port before 3D gameplay is properly tested and playable.

## What works right now (WIP)

- **Boots into the full game on Switch ARM64:** All 12 lifted PPU chunks (32,170 functions) and 24 lifted SPU modules cross-compile cleanly with `devkitA64` + `libnx` into a ~60 MB `.nro` binary.
- **Full-color Title Screen & Main Menu:** The animated Metropolis background video, *Tools of Destruction* logo, `Press the START button`, and `NEW GAME | LOAD | DELETE | OPTIONS` all render in full color on the Switch GPU.
- **Native OpenGL 4.3 Core / EGL Backend (`switch/rsx_gl_backend.c`):**
  - Translates real PS3 **NV40 Vertex Programs** (`rsx_vp_glsl.c`) and **NV40 Fragment Programs** (`rsx_fp_glsl.c`) to GLSL 430 on the fly (including MRT, shared GPU depth textures, and `VERTEX_DATA_BASE_OFFSET` / `BASE_INDEX`).
  - Offscreen `GL_RGBA16F` HDR FBO render targets, a 1024-entry GPU texture cache, hardware DXT1/3/5 compression, batched `BEGIN/END` indexed drawing, and 128 MB ring-buffer VBOs.
- **3D Metropolis Rendering (Early WIP!):**
  - Savegames (`GAME.SAV`) load cleanly, 248.9 MB of Metropolis `.psarc` data decompresses natively on ARM64 `zlib` with 0 errors, and all 3 SPURS SPU threads run across Horizon OS cores (`0..2`).
  - **First 3D frames in Metropolis now render!** Ratchet & Clank, Clank's pack/eyes, weapon, and the Metropolis platform all render in full 1280x720 3D via OpenGL 4.3 Core (tested in **Eden v0.2.1**).
- **Switch Audio & Controls:** Live sound through Horizon OS `AudioRenderer REV4` (SDL2, 187.5 blocks/s, 0 underruns) and Switch Pro Controller / Joy-Con support via `cellPad`.
- **1.44 GB Sparse PS3 Memory Map (`switch/switch_vm.c`):** Cleanly maps PS3 Main RAM, RSX IO, RSX VRAM (`0x30000000`), and Raw SPU MMIO (`0xE0000000` -> `0x50000000`) inside Horizon OS with zero `InvalidMemoryRegion` errors.

### What's holding us up right now
- **Metropolis lighting & speed tuning:** Ratchet & Clank and the platform render cleanly in 3D, while distant Metropolis buildings/skybox lighting and per-frame vertex-fetch/GL-submit speed are still being tuned for smooth playable framerates on Switch hardware.
- **Bink FMV speed in emulators:** The 1280x720 Bink videos decode in software on lifted PPU code, which runs slow under emulator JITs (~3–6 FPS on menus/cutscenes).

## The stack

- **Toolchain:** `devkitPro` / `devkitA64` (GCC 16.1, ARM64 Cortex-A57) + `libnx`
- **Graphics:** Native Switch EGL 1.4 + OpenGL 4.3 Core (Mesa `nouveau`)
- **Audio & Input:** `switch-sdl2` (`AudioRenderer REV4` + `GameController`)
- **Recomp Base:** [`Re-TeRo17/ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) & [`sp00nznet/ps3recomp`](https://github.com/sp00nznet/ps3recomp)

## What's in this repository

```text
RC-tod-nx/
├── switch/                     # Nintendo Switch port code (EGL/GL4.3, NV40 VP/FP -> GLSL, sparse VM, compat shims)
│   └── PROGRESS.md             # Full milestone-by-milestone dev log
└── patches/
    └── ps3recomp-switch.patch  # Clean #ifdef __SWITCH__ patches for the ps3recomp runtime
```

## Legal / bring your own files

This repository contains **zero** copyrighted game files — no `EBOOT.BIN`/`EBOOT.ELF`, no `.psarc` archives, no `.bik` movies, no PS3 keys, and no lifted game binaries. To build or run this, you need your own legally dumped copy of *Ratchet & Clank: Tools of Destruction* (`BCES00052`).

## Planned

- Verify and tune full **3D Metropolis gameplay** on real Nintendo Switch hardware (and/or Dynarmic emulators)
- Use remaining Switch RAM for faster SD-card `.psarc` read caching & a larger GPU texture cache to cut down planet loading times
- Performance & shader tuning to get gameplay running as smoothly as possible
- Step-by-step build instructions once in-game playability is solid

## Project

This project is built by me with the guidance of AI (Google Antigravity), building on the awesome work of [`Re-TeRo17/ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) and [`sp00nznet/ps3recomp`](https://github.com/sp00nznet/ps3recomp).
