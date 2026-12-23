#include "ppu_recomp.h"
#include "runtime/memory/vm.h"

#include <SDL2/SDL.h>
#include <atomic>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern "C" {
void switch_console_init(void);
void switch_console_update(void);
int  switch_poll_should_exit(void);
void switch_console_exit(void);
int  switch_fb_init(uint32_t w, uint32_t h);
void switch_fb_present(const uint32_t* xrgb, uint32_t w, uint32_t h);
void switch_fb_exit(void);
const uint32_t* rsx_null_backend_get_fb(uint32_t* out_w, uint32_t* out_h);

uint32_t ppu_load_elf(const char* path);
void     ppu_recomp_register(void);
void     ps3_load_prx_modules(void);
void     ppu_hle_init(void);
void     cellGame_init_from_paramsfo(const char* sfo_path);
void     ppu_sysprx_register(void);
void     ppu_fs_register(void);
void     lv2_init_syscalls(void);
int      ppu_run(uint32_t entry_opd, uint32_t stack_top);

extern const char* ppu_vfs_root;
extern uint32_t    ppu_hle_inject_base;
uint32_t           g_ppu_main_stack_addr = 0;
uint32_t           g_ppu_main_stack_size = 0;
extern int         g_sys_process_exit_called;
extern int32_t     g_sys_process_exit_code;

uint8_t* vm_base = nullptr;
extern uint32_t ppu_vm_size;

typedef void (*ps3_guest_caller_fn)(uint32_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                    uint64_t, uint64_t, uint64_t, uint64_t);
extern ps3_guest_caller_fn g_ps3_guest_caller;
uint64_t ppu_guest_call(uint32_t, uint64_t, uint64_t, uint64_t, uint64_t,
                        uint64_t, uint64_t, uint64_t, uint64_t);

void     cellGcmTickVBlank(void);
void     cellGcmTickFlip(void);
void     ppu_gcm_pump(void);
int      cellGcm_take_flip_pending(void);
void     cellGcm_rsx_process_fifo(void);
unsigned cellGcm_flip_request_count(void);
int      rsx_gl_backend_init(uint32_t w, uint32_t h);
int      cellAudio_switch_preopen(void);
void     switch_boost_main_thread_priority(void);
void     rsx_gl_backend_present(void);
void     rsx_gl_backend_shutdown(void);
int      fmv_skip_active(void);
void     fmv_skip_request(void);

extern void (*g_gcm_fifo_kick_hook)(void);
extern int  (*g_lv2_usleep_hook)(uint32_t lr, uint64_t usec);

void ps3_host_quit(const char* why)
{
    printf("[switch] ps3_host_quit: %s\n", why ? why : "");
    exit(0);
}
}

static void switch_guest_caller(uint32_t opd,
                                uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                                uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7)
{
    (void)ppu_guest_call(opd, a0, a1, a2, a3, a4, a5, a6, a7);
}

/* func_00671A28 and func_008268B4 are supplied by ref/src/stubs/lua_eh.cpp */

static std::atomic<bool> g_ppu_done{false};
static uint32_t          g_entry_opd = 0;

static pthread_mutex_t   s_kick_mtx  = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t    s_kick_cond = PTHREAD_COND_INITIALIZER;
static std::atomic<int>  s_kick_flag{0};

static void switch_fifo_kick(void)
{
    if (s_kick_flag.exchange(1, std::memory_order_acq_rel) == 0) {
        pthread_mutex_lock(&s_kick_mtx);
        pthread_cond_signal(&s_kick_cond);
        pthread_mutex_unlock(&s_kick_mtx);
    }
}

static int switch_usleep_hook(uint32_t lr, uint64_t usec)
{
    (void)lr; (void)usec;
    if (vm_base && vm_read32(ppu_hle_inject_base + 0x2000u) != vm_read32(ppu_hle_inject_base + 0x2004u)) {
        switch_fifo_kick();
    }
    return 0;
}

static void* switch_ppu_main_thread(void* arg)
{
    (void)arg;
    int rc = ppu_run(g_entry_opd, 0x0FF00000u);
    printf("[boot] ppu_run returned rc=%d (exit_called=%d code=%d)\n",
           rc, g_sys_process_exit_called, g_sys_process_exit_code);
    g_ppu_done.store(true, std::memory_order_release);
    return nullptr;
}

static int file_exists(const char* p)
{
    FILE* f = fopen(p, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    switch_console_init();

    /* Initialize SDL2 Audio + GameController ONCE on the Switch main thread
     * before any PPU background thread starts, so libnx HID/Audio services are
     * never initialized from a worker thread (which crashes Horizon OS). */
    SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
    if (SDL_Init(SDL_INIT_AUDIO | SDL_INIT_GAMECONTROLLER) != 0) {
        printf("[boot] SDL_Init warning: %s\n", SDL_GetError());
    }
    SDL_JoystickEventState(SDL_IGNORE);
    SDL_GameControllerEventState(SDL_IGNORE);

    printf("=== Ratchet & Clank: Tools of Destruction (Switch Port - Milestone 1C) ===\n");
    printf("[boot] Initializing 1.75 GB sparse PS3 guest VM...\n");
    switch_console_update();

    if (vm_init() != 0 || !vm_base) {
        printf("[boot] FATAL: vm_init() failed!\n");
        while (!switch_poll_should_exit()) switch_console_update();
        switch_console_exit();
        return 1;
    }
    /* Pre-open SDL2 Switch audio right after vm_init() (so StackRegion still has
     * ~256 MB free for the audio thread stack before 25+ PPU/SPU threads spawn!). */
    cellAudio_switch_preopen();
    ppu_vm_size = (uint32_t)VM_TOTAL_SIZE;

    /* Move HLE GCM inject window away from 0x20000000 so it doesn't collide
     * with Ratchet & Clank's 188 MB RSX IO mapping at 0x20000000. */
    ppu_hle_inject_base = 0x59000000u;

    printf("[boot] Pre-committing PS3 memory regions (EBOOT/RSX-IO/Heap/Audio/Stacks)...\n");
    switch_console_update();
    vm_commit(0x00000000u, 0x00010000u); /* 64 KB:  guest page 0 (safe null reads) */
    vm_commit(0x10000000u, 0x10000000u); /* 256 MB: Full PS3 Main RAM (EBOOT data/BSS, TLS, Metropolis buffers up to 0x1FFFFFFF) */
    vm_commit(0x20000000u, 0x10000000u); /* 256 MB: Full RSX IO + Main RAM */
    vm_commit(0x30000000u, 0x10000000u); /* 256 MB: RSX local VRAM (relocated from 0x60000000) */
    vm_commit(0x40000000u, 0x10000000u); /* 256 MB: sys_memory_allocate pool (Metropolis + frontend) */
    vm_commit(0x50000000u, 0x00600000u); /* 6 MB:   Raw SPU windows 0..5 (remapped from 0xE0000000) */
    vm_commit(0x58000000u, 0x00800000u); /* 8 MB:   Audio ring buffers (ports 0..3: 0x58000000..0x587FFFFF) */
    vm_commit(0x59000000u, 0x00100000u); /* 1 MB:   HLE GCM inject labels/control */
    vm_commit(VM_STACK_BASE, 0x02000000u); /* 32 MB: PPU thread stacks */

    static const char* kCandidates[] = {
        "sdmc:/switch/ratchet_tod/PS3_GAME/USRDIR/EBOOT.ELF",
        "sdmc:/switch/ratchet_tod/PS3_GAME/USRDIR/EBOOT.elf",
        "sdmc:/switch/ratchet_tod/EBOOT.ELF",
        "sdmc:/switch/ratchet_tod/EBOOT.elf",
    };
    const char* elf_path = nullptr;
    for (const char* c : kCandidates) {
        if (file_exists(c)) { elf_path = c; break; }
    }

    if (!elf_path) {
        printf("\n[boot] EBOOT.ELF not found at sdmc:/switch/ratchet_tod/PS3_GAME/USRDIR/EBOOT.ELF\n");
        printf("Press + to exit.\n");
        while (!switch_poll_should_exit()) switch_console_update();
        switch_console_exit();
        vm_shutdown();
        return 0;
    }

    ppu_vfs_root = "sdmc:/switch/ratchet_tod";
    setenv("PS3_VFS_ROOT", ppu_vfs_root, 1);
    setenv("TOD_SKIP_INTRO_FMV", "1", 1);
    printf("[boot] VFS root: %s\n", ppu_vfs_root);
    printf("[boot] Loading ELF: %s\n", elf_path);
    printf("[boot] Redirecting stdout -> sdmc:/switch/ratchet_tod/stdout.log\n");
    printf("[boot] Redirecting stderr -> sdmc:/switch/ratchet_tod/boot.log\n");
    printf("[boot] (libnx console is not thread-safe; live logs are on SD card!)\n");
    switch_console_update();

    if (freopen("sdmc:/switch/ratchet_tod/stdout.log", "w", stdout)) {
        setvbuf(stdout, NULL, _IOFBF, 16384);
        printf("=== Ratchet & Clank ToD Switch Stdout Log ===\n");
    }
    if (freopen("sdmc:/switch/ratchet_tod/boot.log", "w", stderr)) {
        setvbuf(stderr, NULL, _IOFBF, 16384);
        fprintf(stderr, "=== Ratchet & Clank ToD Switch Boot Log ===\n");
    }

    g_ps3_guest_caller = switch_guest_caller;
    g_gcm_fifo_kick_hook = switch_fifo_kick;
    g_lv2_usleep_hook    = switch_usleep_hook;
    ppu_recomp_register();
    ps3_load_prx_modules();
    ppu_hle_init();
    cellGame_init_from_paramsfo("sdmc:/switch/ratchet_tod/PS3_GAME/PARAM.SFO");
    ppu_sysprx_register();
    ppu_fs_register();
    lv2_init_syscalls();

    /* Switch from libnx text console to real Switch OpenGL 4.3+ / EGL GPU backend! */
    switch_console_exit();
    int gl_ok = (rsx_gl_backend_init(1280, 720) == 0);
    fprintf(stderr, "[boot] rsx_gl_backend_init(1280x720) -> %s\n", gl_ok ? "OK" : "FAILED");

    g_entry_opd = ppu_load_elf(elf_path);
    if (!g_entry_opd) {
        printf("[boot] FATAL: ppu_load_elf failed!\n");
        while (!switch_poll_should_exit()) switch_console_update();
        switch_console_exit();
        vm_shutdown();
        return 1;
    }

    g_ppu_main_stack_addr = 0x0FE00000u;
    g_ppu_main_stack_size = 0x00100000u;

    /* Run PPU game main on a dedicated pthread (with 4 MB host stack) so the
     * Switch main thread can cleanly pump appletMainLoop(), 60 Hz GCM vblank,
     * and consoleUpdate(NULL) for live on-screen stdout! */
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 4 * 1024 * 1024);
    pthread_t ppu_tid;
    pthread_create(&ppu_tid, &attr, switch_ppu_main_thread, nullptr);
    pthread_attr_destroy(&attr);

    printf("[boot] Game thread launched (OPD 0x%08X)! Hardware OpenGL 4.3+ active.\n", g_entry_opd);

    uint32_t flips = 0, vblanks = 0;
    uint32_t acc_fifo = 0, acc_swap = 0;
    uint32_t last_rep = SDL_GetTicks();
    uint32_t last_vbl = last_rep;
    while (!switch_poll_should_exit() && !g_ppu_done.load(std::memory_order_acquire)) {
        uint32_t t0 = SDL_GetTicks();
        cellGcm_rsx_process_fifo();
        uint32_t t1 = SDL_GetTicks();
        acc_fifo += (t1 - t0);

        /* Pace PS3 VBlank and present strictly to 60 Hz (every 16 ms) */
        if (t1 - last_vbl >= 16u) {
            last_vbl = t1;
            cellGcmTickVBlank();
            cellGcmTickFlip();
            ppu_gcm_pump();
            vblanks++;
            if (cellGcm_take_flip_pending()) {
                uint32_t ts = SDL_GetTicks();
                rsx_gl_backend_present();
                acc_swap += (SDL_GetTicks() - ts);
                flips++;
            }
        }

        uint32_t now = SDL_GetTicks();
        if (now - last_rep >= 2000u) {
            double dt = (double)(now - last_rep) / 1000.0;
            fprintf(stderr, "[PROF] game_fps=%.1f flips=%u vbl=%u | total_fifo_ms=%u total_swap_ms=%u\n",
                    (double)flips / dt, flips, vblanks, acc_fifo, acc_swap);
            fflush(stderr);
            fflush(stdout);
            flips = 0; vblanks = 0; acc_fifo = 0; acc_swap = 0;
            last_rep = now;
        }
        /* Sleep up to 4 ms, or wake IMMEDIATELY when the game kicks the RSX FIFO */
        if (s_kick_flag.exchange(0, std::memory_order_acq_rel) == 0) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 4000000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            pthread_mutex_lock(&s_kick_mtx);
            if (s_kick_flag.load(std::memory_order_acquire) == 0) {
                pthread_cond_timedwait(&s_kick_cond, &s_kick_mtx, &ts);
            }
            s_kick_flag.store(0, std::memory_order_release);
            pthread_mutex_unlock(&s_kick_mtx);
        }
    }

    rsx_gl_backend_shutdown();
    return 0;
}
