<div align="center">
  <img src="assets/logo.png" alt="RC-tod-nx Logo" width="128" />
  <h1>RC-tod-nx</h1>

  <p><strong>A native Nintendo Switch port of <em>Ratchet &amp; Clank: Tools of Destruction</em> (PS3), built with static recompilation.</strong><br />No emulator &middot; OpenGL 4.3 Core (Mesa <code>nouveau</code>) &middot; Native ARM64</p>

  <p>
    <img src="https://img.shields.io/badge/platform-Nintendo%20Switch%20(ARM64)-e60012?style=flat-square" alt="Nintendo Switch" />
    <img src="https://img.shields.io/badge/renderer-OpenGL%204.3%20Core-3b82f6?style=flat-square" alt="OpenGL 4.3" />
    <img src="https://img.shields.io/badge/title-BCES00052%20(EU%20v1.00)-6366f1?style=flat-square" alt="BCES00052" />
    <img src="https://img.shields.io/badge/title%20menu-~30--40%20FPS-eab308?style=flat-square" alt="Title Menu ~30-40 FPS" />
    <img src="https://img.shields.io/badge/pause%20menu-60%20FPS-22c55e?style=flat-square" alt="Pause Menu 60 FPS" />
    <img src="https://img.shields.io/badge/3D%20gameplay-~1%20FPS%20(WIP)-f59e0b?style=flat-square" alt="3D Gameplay ~1 FPS" />
    <a href="https://github.com/R3nno/RC-tod-nx/stargazers"><img src="https://img.shields.io/github/stars/R3nno/RC-tod-nx?style=flat-square" alt="Stars" /></a>
  </p>

  <p>
    <a href="#what-actually-works-right-now">What works</a> &middot;
    <a href="#whats-still-slow-or-broken">Current issues</a> &middot;
    <a href="#the-stack">The stack</a> &middot;
    <a href="#legal--bring-your-own-files">Your game files</a> &middot;
    <a href="switch/PROGRESS.md">Dev Log</a>
  </p>

  <p>
    <img src="assets/metropolis_clean.jpg" alt="Ratchet & Clank in 3D Metropolis on Nintendo Switch OpenGL 4.3" width="92%" />
  </p>

  <p>
    <img src="assets/preview.jpg" alt="Title Screen running around ~30-40 FPS" width="30%" />
    <img src="assets/pause_menu.jpg" alt="Pause Menu running at 60 FPS" width="30%" />
    <img src="assets/metropolis_gadgetron.jpg" alt="Ratchet & Clank in 3D Metropolis with Gadgetron Help Desk HUD" width="30%" />
  </p>
</div>

---

*Ratchet & Clank: Tools of Destruction* was literally the first game I ever played. Once I saw PS3 static recompilation actually becoming a thing ([`ratchet-tod-recomp`](https://github.com/Re-TeRo17/ratchet-tod-recomp) and [`ps3recomp`](https://github.com/sp00nznet/ps3recomp)), I wanted to see if we could get the game running natively on **Nintendo Switch** (`devkitA64` / `libnx`).

Just to set expectations right away: **this game is not running at 30 or 60 FPS in gameplay yet**. We just made a major breakthrough getting 3D Metropolis rendering cleanly without geometry blobs and bringing menus up to speed, and I'm actively working on improving the overall experience:

- **Title Menu (with Bink video):** ~30–45 FPS
- **Pause Menu:** ~60 FPS
- **3D Gameplay (Metropolis):** ~1.5 FPS (early bring-up, audio still stutters)

## What actually works right now

- **Boots into the game on Switch ARM64:** All 12 lifted PPU chunks (32,170 functions) and 24 lifted SPU modules compile with `devkitA64` + `libnx` into a native `.nro` using inline VM fast paths (`PPU_INLINE_VM`).
- **Save loading & `.psarc` decompression:** `GAME.SAV` loads, Metropolis `.psarc` data (248.9 MB) unpacks on-device using ARM64 `zlib` without errors, and 3 SPURS SPU threads run across Horizon OS cores (`0..2`).
- **Menu progress (`assets/preview.jpg`, `assets/pause_menu.jpg`):** The Pause Menu runs smoothly at **~60 FPS**, and the animated Title Screen (`l00_s00_attr_fmv.gb.bik`) improved from ~5 FPS to **~30–40 FPS** and responds cleanly to controller input.
- **Native OpenGL 4.3 Core / EGL renderer (`switch/rsx_gl_backend.c`):** Translates PS3 NV40 vertex and fragment programs (`rsx_vp_glsl.c` / `rsx_fp_glsl.c`) to GLSL 430 on the fly, including MRT, `GL_RGBA16F` offscreen targets, shared depth textures, DXT1/3/5 textures, and static VBO/EBO caching.
- **Clean 3D Metropolis (`assets/metropolis_clean.jpg`, `assets/metropolis_gadgetron.jpg`):** Tested in **Eden v0.2.1**, Metropolis renders cleanly in 1280x720 3D with Ratchet & Clank, weapons, crates, Gadgetron kiosks, dropships, foliage, shadows, HUD overlays, and distant skyline.
- **Audio, input & Switch memory map (`switch/switch_vm.c`):** Sound outputs over Horizon OS `AudioRenderer REV4` (SDL2), controllers work through `cellPad`, and the sparse PS3 guest memory layout maps Main RAM, RSX IO/VRAM, and Raw SPU MMIO.

## What's still slow or broken

- **Low 3D gameplay framerate (~1.5 FPS outdoors):** Heavy outdoor Metropolis views draw ~8,600 calls (~2M verts) per frame and currently run around **~1.5 FPS** (~6–9 FPS indoors) due to OpenGL driver/UBO/VBO submit overhead.
- **Audio stuttering:** Because the Bink Title Screen runs around ~40/60 FPS and 3D Metropolis is still ~1.5 FPS, the game feeds audio blocks slower than real-time, causing buffer underruns until framerate reaches target speed.

## Next milestone: deko3d

To push past OpenGL's per-draw overhead toward playable 30–60 FPS, the next major milestone is implementing a native **`deko3d` backend** (`rsx_deko_backend.c`) alongside compact vertex formats (`half`/`u8`/`10_10_10_2` instead of `256`-byte `GlFullVert`) and precompiled/runtime `.dksh` Maxwell shaders.

## The stack

- **Toolchain:** `devkitPro` / `devkitA64` (GCC 16.1, ARM64 Cortex-A57) + `libnx`
- **Graphics:** Native Switch EGL 1.4 + OpenGL 4.3 Core (Mesa `nouveau`)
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

- Push 3D Metropolis gameplay from ~1 FPS toward playable speed (cut GL submit/draw overhead & branching VP stalls)
- Bring Title Screen Bink decoding from ~40 FPS to 60 FPS so menu audio stops underrunning
- Test and tune real Nintendo Switch hardware performance
- Write proper build instructions once the game is playable

<div align="center">
  <br />
  <p><sub>Built alongside Google Antigravity, standing on the shoulders of <a href="https://github.com/Re-TeRo17/ratchet-tod-recomp">ratchet-tod-recomp</a> and <a href="https://github.com/sp00nznet/ps3recomp">ps3recomp</a>.</sub></p>
</div>
