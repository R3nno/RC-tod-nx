> [!IMPORTANT]
> **Project temporarily paused:** Development is on hold until my Nintendo Switch comes back from repair so I can test and optimize directly on real hardware. The port is not abandoned — work will resume once the console is back.

<div align="center">
  <img src="assets/logo.png" alt="RC-tod-nx Logo" width="128" />
  <h1>RC-tod-nx</h1>

  <p><strong>A native Nintendo Switch port of <em>Ratchet &amp; Clank: Tools of Destruction</em> (PS3), built with static recompilation.</strong><br />No emulator &middot; Native <code>deko3d</code> (Maxwell / NVN) + OpenGL 4.3 Core fallback &middot; Native ARM64</p>

  <p>
    <img src="https://img.shields.io/badge/platform-Nintendo%20Switch%20(ARM64)-e60012?style=flat-square" alt="Nintendo Switch" />
    <img src="https://img.shields.io/badge/renderer-deko3d%20(Maxwell)-22c55e?style=flat-square" alt="deko3d Renderer" />
    <img src="https://img.shields.io/badge/title-BCES00052%20(EU%20v1.00)-6366f1?style=flat-square" alt="BCES00052" />
    <img src="https://img.shields.io/badge/title%20menu-~48--60%20FPS-22c55e?style=flat-square" alt="Title Menu ~48-60 FPS" />
    <img src="https://img.shields.io/badge/pause%20menu-60%20FPS-22c55e?style=flat-square" alt="Pause Menu 60 FPS" />
    <img src="https://img.shields.io/badge/3D%20gameplay-6--15%20FPS%20(WIP)-f59e0b?style=flat-square" alt="3D Gameplay 6-15 FPS" />
    <a href="https://github.com/R3nno/RC-tod-nx/stargazers"><img src="https://img.shields.io/github/stars/R3nno/RC-tod-nx?style=flat-square" alt="Stars" /></a>
    <a href="https://starkillervv.github.io/switch-ports-daily/catalogue.html"><img src="https://img.shields.io/badge/Listed%20in-switch--ports--daily-blue?style=flat-square" alt="Listed in switch-ports-daily" /></a>
  </p>

  <p>
    <a href="#what-actually-works-right-now">What works</a> &middot;
    <a href="#whats-still-slow-or-broken">Current issues</a> &middot;
    <a href="#the-stack">The stack</a> &middot;
    <a href="#legal--bring-your-own-files">Your game files</a> &middot;
    <a href="switch/PROGRESS.md">Dev Log</a>
  </p>

  <p>
    <img src="assets/metropolis_clean.jpg" alt="Ratchet & Clank in 3D Metropolis on Nintendo Switch deko3d" width="92%" />
  </p>

  <p>
    <img src="assets/preview.jpg" alt="Title Screen" width="23%" />
    <img src="assets/metropolis_indoor.jpg" alt="Metropolis waterfall room on deko3d at 13 FPS" width="23%" />
    <img src="assets/pause_menu.jpg" alt="Pause Menu running at 60 FPS on deko3d" width="23%" />
    <img src="assets/metropolis_gadgetron.jpg" alt="Ratchet & Clank in 3D Metropolis with Gadgetron Help Desk HUD" width="23%" />
  </p>
</div>

---

*Ratchet & Clank: Tools of Destruction* was literally the first game I ever played. Once I saw PS3 static recompilation actually becoming a thing ([`ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) and [`ps3recomp`](https://github.com/sp00nznet/ps3recomp)), I wanted to see if we could get the game running natively on **Nintendo Switch** (`devkitA64` / `libnx`).

Just to set expectations right away: **this game is not running at 30 or 60 FPS in heavy 3D gameplay yet**. We just switched over to a native **`deko3d`** renderer (Milestone 5 done!), pushing Metropolis outdoors from ~1.5 FPS on OpenGL up to **~6 FPS outdoors / ~13–15 FPS indoors**, with menus running smoothly:

- **Title Menu / Game Options (with Bink video):** ~48–60 FPS (short loading hitch when starting a New Game)
- **Pause Menu:** 60 FPS (16.68 ms)
- **3D Gameplay (Metropolis):** ~6 FPS outdoors (~8,500 draws/frame), ~13–15 FPS indoors

## What actually works right now

- **Boots into the game on Switch ARM64:** All 12 lifted PPU chunks (32,170 functions) and 24 lifted SPU modules compile with `devkitA64` + `libnx` into a native `.nro` using inline VM fast paths (`PPU_INLINE_VM`).
- **Save loading & `.psarc` decompression:** `GAME.SAV` loads, Metropolis `.psarc` data (248.9 MB) unpacks on-device using ARM64 `zlib` without errors, and SPURS SPU workloads run across Horizon OS cores.
- **Native `deko3d` Maxwell renderer (`switch/rsx_deko_backend.c`):** Replaces the OpenGL 4.3 driver bottleneck with direct command lists (`DkCmdBuf`), precompiled `.dksh` shaders, ARM64 NEON packed vertex decoding, `CpuCached` memblocks with explicit cache flushes, static VB/IB/raw-IB caches, MRT/`RGBA16F` offscreen targets, shared depth textures, DXT1/3/5 textures, and hardware YUV→RGB Bink playback (OpenGL 4.3 backend `rsx_gl_backend.c` remains available via `build_switch.sh`).
- **Clean 3D Metropolis & Pause Menu (`assets/metropolis_clean.jpg`, `assets/metropolis_indoor.jpg`, `assets/pause_menu.jpg`):** Tested in **Eden v0.2.1**, Metropolis renders cleanly in 1280×720 3D with Ratchet & Clank, explosions, dropships, foliage, water shaders, shadows, HUD overlays, and a locked **60 FPS** Pause Menu.
- **Audio, input & Switch memory map (`switch/switch_vm.c`):** Sound outputs over Horizon OS `AudioRenderer REV4` (SDL2), controllers work through `cellPad`, and the sparse PS3 guest memory layout maps Main RAM, RSX IO/VRAM, and Raw SPU MMIO.

## What's still slow or broken

- **3D gameplay framerate (~5–6 FPS outdoors, ~13–15 FPS indoors in Eden):** Even with `deko3d` cutting GPU driver overhead (`~250 ms / 2s` indoors, 87% RSX idle), Metropolis outdoors still pushes ~8,700 draw calls / ~450k dynamic Edge vertices per frame, while 6 SPURS SPU threads + PPU saturate Eden's 3 emulated Switch cores. Real Switch hardware testing is next to measure true Tegra X1 throughput without Dynarmic JIT overhead.
- **Main Menu Start spike & audio stuttering:** Entering the Main Menu has a ~1.3s one-time hitch during Bink (`l00_s00_attr_fmv.gb.bik`) + `level_uncached.psarc` initialization, and 3D gameplay feeds audio slower than real-time at 6–15 FPS, causing audio stuttering until gameplay hits target framerate.

## Current milestone: deko3d implemented

`deko3d` (`rsx_deko_backend.c` + `build_deko.sh`) is now live and verified in-game on Metropolis! Next phase shifts to pushing CPU/PPU (`-O2`) and GPU-side vertex format bottlenecks toward playable 30+ FPS.

## The stack

- **Toolchain:** `devkitPro` / `devkitA64` (GCC 16.1, ARM64 Cortex-A57) + `libnx`
- **Graphics:** Native Switch **`deko3d`** (`build_deko.sh`) + OpenGL 4.3 Core fallback (`build_switch.sh`)
- **Audio & Input:** `switch-sdl2` (`AudioRenderer REV4` + `GameController`)
- **Recomp Base:** [`Re-TeRo17/ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) & [`sp00nznet/ps3recomp`](https://github.com/sp00nznet/ps3recomp)

## What's in this repository

```text
RC-tod-nx/
├── assets/                     # Repo banner, logo, and showcase screenshots
├── switch/                     # Nintendo Switch port code (EGL/GL4.3, NV40 VP/FP -> GLSL, sparse VM, compat shims)
│   └── PROGRESS.md             # Milestone-by-milestone dev log
└── patches/
    └── ps3recomp-switch.patch  # #ifdef __SWITCH__ patches for the ps3recomp runtime
```

## Legal / bring your own files

There are **zero** copyrighted game files in this repo — no `EBOOT.BIN`/`EBOOT.ELF`, no `.psarc` archives, no `.bik` movies, no PS3 keys, and no lifted game binaries. If you want to build or run this, you need your own legal dump of *Ratchet & Clank: Tools of Destruction* (`BCES00052`).

## Next up

- Compile hot lifted PPU chunks (`ppu_recomp_000..003.cpp`) at `-O2` instead of `-O1` to cut the ~60–90 ms/frame main-thread bottleneck
- Move remaining CPU vertex attribute unpacking (`dk_emit_verts_packed`) to hardware vertex formats / GPU-side decoding (`~40 ms/frame` savings)
- Eliminate the ~1.3s New Game loading hitch and bring 3D gameplay audio in sync without underruns
- Test and tune real Nintendo Switch hardware performance and write full build instructions once playable

<div align="center">
  <br />
  <p><sub>Built alongside Google Antigravity, standing on the shoulders of <a href="https://github.com/Re-TeRo17/ratchet-tod-recomp">ratchet-tod-recomp</a> and <a href="https://github.com/sp00nznet/ps3recomp">ps3recomp</a>.</sub></p>
</div>
