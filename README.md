<div align="center">
  <h1>RC-tod-nx</h1>
  <p><strong>A native Nintendo Switch port of <em>Ratchet &amp; Clank: Tools of Destruction</em> (PS3), built with static recompilation.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/status-Work%20in%20Progress-f59e0b?style=flat-square" alt="Status" />
    <img src="https://img.shields.io/badge/platform-Nintendo%20Switch%20(ARM64)-e60012?style=flat-square" alt="Nintendo Switch" />
    <img src="https://img.shields.io/badge/renderer-OpenGL%204.3%20Core-3b82f6?style=flat-square" alt="OpenGL 4.3" />
    <img src="https://img.shields.io/badge/title-BCES00052%20(EU%20v1.00)-6366f1?style=flat-square" alt="BCES00052" />
    <a href="https://github.com/R3nno/RC-tod-nx/stargazers"><img src="https://img.shields.io/github/stars/R3nno/RC-tod-nx?style=flat-square" alt="Stars" /></a>
  </p>

  <p>
    <a href="#what-actually-works-right-now">What works</a> ·
    <a href="#the-stack">The stack</a> ·
    <a href="#legal--bring-your-own-files">Your game files</a> ·
    <a href="#next-up">Next up</a> ·
    <a href="switch/PROGRESS.md">Dev Log</a>
  </p>
</div>

<p align="center">
  <img src="assets/preview.png" alt="RC-tod-nx Title Screen running on Nintendo Switch OpenGL 4.3" width="32%" />
  <img src="assets/metropolis_3d.png" alt="Ratchet & Clank in sunlit 3D Metropolis room with waterfall on Switch OpenGL 4.3" width="32%" />
  <img src="assets/metropolis_plaza.jpg" alt="Ratchet & Clank in Metropolis outdoor plaza showing WIP polygon blob artifact on Switch OpenGL 4.3" width="32%" />
</p>

---

*Ratchet & Clank: Tools of Destruction* was literally the first game I ever played. Once I saw PS3 static recompilation actually becoming a thing ([`ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) and [`ps3recomp`](https://github.com/sp00nznet/ps3recomp)), I wanted to see if we could get the game running natively on **Nintendo Switch** (`devkitA64` / `libnx`).

Just to set expectations right away: this is **still very rough and very much WIP**. I'm sharing the code so people can follow the progress or poke around, not as a playable release yet. You can boot into the game and actually walk around Metropolis in 3D now, though there are still nasty geometry glitches and heavy framerate drops I'm hunting down.

## What actually works right now

- **Boots into the game on Switch ARM64:** All 12 lifted PPU chunks (32,170 functions) and 24 lifted SPU modules compile with `devkitA64` + `libnx` into a native `.nro`.
- **Save loading & `.psarc` decompression:** `GAME.SAV` loads, Metropolis `.psarc` data (248.9 MB) unpacks on-device using ARM64 `zlib` without errors, and 3 SPURS SPU threads run across Horizon OS cores (`0..2`).
- **Title Screen & Main Menu (`assets/preview.png`):** The animated Metropolis title background, *Tools of Destruction* logo, `Press the START button`, and menu (`NEW GAME | LOAD | DELETE | OPTIONS`) all render properly and respond to controller input.
- **Native OpenGL 4.3 Core / EGL renderer (`switch/rsx_gl_backend.c`):** Translates PS3 NV40 vertex and fragment programs (`rsx_vp_glsl.c` / `rsx_fp_glsl.c`) to GLSL 430 on the fly, including MRT, `GL_RGBA16F` offscreen targets, shared depth textures, DXT1/3/5 textures, and batched indexed draws.
- **3D Metropolis is visible (`assets/metropolis_3d.png`, `assets/metropolis_plaza.jpg`):** Tested in **Eden v0.2.1**, you can walk around the opening Metropolis areas in 1280x720 3D with Ratchet & Clank, weapons, crates, Gadgetron kiosks, waterfalls, foliage, shadows, and distant buildings rendering.
- **Audio, input & Switch memory map (`switch/switch_vm.c`):** Sound outputs over Horizon OS `AudioRenderer REV4` (SDL2), controllers work through `cellPad`, and the sparse 1.75 GB PS3 guest memory layout maps Main RAM, RSX IO/VRAM, and Raw SPU MMIO.

### What is still broken or slow
- **Big polygon blobs & stretched lines in 3D:** Heavy outdoor areas in Metropolis still spawn giant dark polygon blobs and stretched strips across the screen (visible in the 3rd screenshot). Currently debugging the exact RSX vertex/VBO state causing it.
- **Unplayable framerate in 3D scenes:** Heavy Metropolis views currently drop to around ~0.5–1 FPS (around ~6–9 FPS in smaller indoor rooms) while I profile RSX vertex fetching, GL submit overhead, and buffer stalls.
- **Slow menu video (~5 FPS):** Logos and loading screens hit ~60 FPS, while `l00_s00_attr_fmv.gb.bik` on the Title Screen drops to ~5 FPS right now.

## The stack

- **Toolchain:** `devkitPro` / `devkitA64` (GCC 16.1, ARM64 Cortex-A57) + `libnx`
- **Graphics:** Native Switch EGL 1.4 + OpenGL 4.3 Core (Mesa `nouveau`)
- **Audio & Input:** `switch-sdl2` (`AudioRenderer REV4` + `GameController`)
- **Recomp Base:** [`Re-TeRo17/ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) & [`sp00nznet/ps3recomp`](https://github.com/sp00nznet/ps3recomp)

## What's in this repository

```text
RC-tod-nx/
├── switch/                     # Nintendo Switch port code (EGL/GL4.3, NV40 VP/FP -> GLSL, sparse VM, compat shims)
│   └── PROGRESS.md             # Milestone-by-milestone dev log
└── patches/
    └── ps3recomp-switch.patch  # #ifdef __SWITCH__ patches for the ps3recomp runtime
```

## Legal / bring your own files

There are **zero** copyrighted game files in this repo — no `EBOOT.BIN`/`EBOOT.ELF`, no `.psarc` archives, no `.bik` movies, no PS3 keys, and no lifted game binaries. If you want to build or run this, you need your own legal dump of *Ratchet & Clank: Tools of Destruction* (`BCES00052`).

## Next up

- Track down and fix the dark polygon blob & stretched vertex bug in Metropolis
- Cut down vertex-fetch / GL-submit bottlenecks and figure out the Title Screen ~5 FPS stall
- Test and tune real Nintendo Switch hardware performance once emulators stop holding debugging back
- Write proper build instructions once the game is actually playable

## Project

Built by me alongside Google Antigravity, standing on the shoulders of [`Re-TeRo17/ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) and [`sp00nznet/ps3recomp`](https://github.com/sp00nznet/ps3recomp).
