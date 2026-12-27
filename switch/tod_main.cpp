#include "ppu_recomp.h"
#include "runtime/memory/vm.h"

#include <SDL2/SDL.h>
#include <atomic>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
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
int      cellGcm_fifo_pending(void);
unsigned cellGcm_flip_request_count(void);
int      rsx_gl_backend_init(uint32_t w, uint32_t h);
int      cellAudio_switch_preopen(void);
void     switch_boost_main_thread_priority(void);
void     switch_spread_thread_core(void);
void     switch_log_mem(const char* tag);
void     spurs_policy_dump_stall(void);
void     rsx_gl_backend_present(void);
void     rsx_gl_backend_shutdown(void);
int      fmv_skip_active(void);
void     fmv_skip_request(void);
void     rsx_gl_take_menu_prof(uint32_t* draws, uint32_t* verts, uint32_t* fetch_ms,
                               uint32_t* submit_ms, uint32_t* prg_ms, uint32_t* tex_ms);
extern volatile uint64_t g_sw_fs_calls, g_sw_fs_bytes, g_sw_fs_us;
extern volatile int      g_sw_fs_last_fd;

extern void (*g_gcm_fifo_kick_hook)(void);
extern int  (*g_lv2_usleep_hook)(uint32_t lr, uint64_t usec);
extern void (*g_lv2_usleep_pre)(ppu_context* ctx, uint64_t* usec);
extern volatile uint64_t g_sw_usl_act_us;
uint64_t g_sw_prof_gcm_rec_spins = 0;
uint64_t g_sw_prof_gcm_rec_slp   = 0;
uint64_t g_sw_prof_guard_us      = 0;
extern uint64_t g_sw_prof_pm_calls, g_sw_prof_pm_ns;
extern uint64_t g_sw_prof_job_calls, g_sw_prof_job_ns;
extern uint64_t g_sw_prof_smc_calls, g_sw_prof_smc_ns;
extern uint64_t g_sw_prof_pm_yield, g_sw_prof_pm_usleep, g_sw_prof_pm_yld_ns;
extern uint64_t g_sw_prof_evw_calls, g_sw_prof_evw_ns;
struct SwPmBucket {
    uint32_t spurs_ea;
    uint16_t wid;
    int16_t  img;
    uint64_t calls;
    uint64_t ns;
};
extern struct SwPmBucket g_sw_pm_buckets[12];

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

static pthread_mutex_t   s_usl_mtx   = PTHREAD_MUTEX_INITIALIZER;
static uint64_t          s_usl_calls = 0, s_usl_us = 0;
struct SwUslSlot { uint32_t lr; uint32_t cia; uint32_t tid; uint32_t calls; uint64_t us; };
static SwUslSlot         s_usl_top[32];

static __thread uint32_t t_usl_c = 0;
static __thread uint64_t t_usl_u = 0;

static void switch_usleep_pre(ppu_context* ctx, uint64_t* usec)
{
    uint64_t u = usec ? *usec : 0ull;
    if (ctx && ((uint32_t)ctx->cia == 0x87C228u || (uint32_t)ctx->lr == 0x87C228u) && usec && u > 0ull && u < 400ull) {
        *usec = 400ull;
        u = 400ull;
    }
    t_usl_c++;
    t_usl_u += u;
    if (u < 500ull && (t_usl_c & 31u) != 0u) return;
    uint32_t c_acc = t_usl_c;
    uint64_t u_acc = t_usl_u;
    t_usl_c = 0;
    t_usl_u = 0;
    uint32_t lr  = ctx ? (uint32_t)ctx->lr : 0u;
    uint32_t cia = ctx ? (uint32_t)ctx->cia : 0u;
    uint32_t tid = ctx ? (uint32_t)ctx->thread_id : 0u;
    pthread_mutex_lock(&s_usl_mtx);
    s_usl_calls += c_acc;
    s_usl_us += u_acc;
    int slot = -1;
    for (int i = 0; i < 32; i++) {
        if ((s_usl_top[i].calls && s_usl_top[i].lr == lr && s_usl_top[i].tid == tid) ||
            !s_usl_top[i].calls) { slot = i; break; }
    }
    if (slot >= 0) {
        s_usl_top[slot].lr  = lr;
        s_usl_top[slot].cia = cia;
        s_usl_top[slot].tid = tid;
        s_usl_top[slot].calls += c_acc;
        s_usl_top[slot].us += u_acc;
    }
    pthread_mutex_unlock(&s_usl_mtx);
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
    switch_spread_thread_core();
    fprintf(stderr, "[boot] switch_ppu_main_thread entering ppu_run(0x%08X)...\n", g_entry_opd);
    fflush(stderr);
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
    /* Real PS3 SPURS readyCount semantics (ref/src/main.cpp): without this,
     * WWS geomcullclip jobs start before the PPU kicks them, spin on their
     * "go" word, and deadlock the SPU lane that DrawSort needs (black screen
     * when 3D gameplay starts). */
    setenv("SPURS_READY_LEVEL", "1", 1);
    setenv("SPURS_PM_STARVE_MS", "40", 1);
    setenv("ANIM_HLE_WD_FAST", "250", 1);
    printf("[boot] VFS root: %s\n", ppu_vfs_root);
    printf("[boot] Loading ELF: %s\n", elf_path);
    printf("[boot] Redirecting stdout -> sdmc:/switch/ratchet_tod/stdout.log\n");
    printf("[boot] Redirecting stderr -> sdmc:/switch/ratchet_tod/boot.log\n");
    printf("[boot] (libnx console is not thread-safe; live logs are on SD card!)\n");
    switch_console_update();

    if (freopen("sdmc:/switch/ratchet_tod/stdout.log", "w", stdout)) {
        setvbuf(stdout, NULL, _IONBF, 0);
        printf("=== Ratchet & Clank ToD Switch Stdout Log ===\n");
    }
    if (freopen("sdmc:/switch/ratchet_tod/boot.log", "w", stderr)) {
        setvbuf(stderr, NULL, _IOFBF, 65536);
        fprintf(stderr, "=== Ratchet & Clank ToD Switch Boot Log ===\n");
    }
    /* Re-probe memory right after freopen AND also probe before commit? We already know before_rsx! */

    g_ps3_guest_caller = switch_guest_caller;
    g_gcm_fifo_kick_hook = switch_fifo_kick;
    g_lv2_usleep_pre     = switch_usleep_pre;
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
    switch_log_mem("before_rsx");
    int gl_ok = (rsx_gl_backend_init(1280, 720) == 0);
    fprintf(stderr, "[boot] rsx_gl_backend_init(1280x720) -> %s\n", gl_ok ? "OK" : "FAILED");
    switch_log_mem("after_rsx");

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
    pthread_attr_setstacksize(&attr, 512 * 1024);
    pthread_t ppu_tid;
    int prc = pthread_create(&ppu_tid, &attr, switch_ppu_main_thread, nullptr);
    if (prc != 0) {
        pthread_attr_setstacksize(&attr, 256 * 1024);
        prc = pthread_create(&ppu_tid, &attr, switch_ppu_main_thread, nullptr);
    }
    fprintf(stderr, "[boot] pthread_create(ppu_main) -> rc=%d\n", prc);
    fflush(stderr);
    pthread_attr_destroy(&attr);

    printf("[boot] Game thread launched (OPD 0x%08X)! Hardware OpenGL 4.3+ active.\n", g_entry_opd);

    uint32_t flips = 0, vblanks = 0;
    uint32_t acc_fifo = 0, acc_swap = 0, acc_idle = 0;
    uint32_t flip_gap_min = 999999u, flip_gap_max = 0u;
    uint32_t last_flip_ts = SDL_GetTicks();
    uint32_t zero_flip_streaks = 0;
    uint32_t last_rep = SDL_GetTicks();
    uint32_t last_vbl = last_rep;
    FILE* menu_log = fopen("sdmc:/switch/ratchet_tod/menu_prof.txt", "w");
    if (menu_log) {
        fprintf(menu_log, "=== Ratchet & Clank ToD Menu & Frame Profiler ===\n");
        fflush(menu_log);
    }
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
                uint32_t gap = ts - last_flip_ts;
                if (gap < flip_gap_min) flip_gap_min = gap;
                if (gap > flip_gap_max) flip_gap_max = gap;
                last_flip_ts = ts;
                rsx_gl_backend_present();
                acc_swap += (SDL_GetTicks() - ts);
                flips++;
            }
        }

        uint32_t now = SDL_GetTicks();
        if (now - last_rep >= 2000u) {
            double dt = (double)(now - last_rep) / 1000.0;
            double fps = (double)flips / dt;

            uint32_t gl_drw = 0, gl_vtx = 0, gl_f = 0, gl_sub = 0, gl_prg = 0, gl_tex = 0;
            rsx_gl_take_menu_prof(&gl_drw, &gl_vtx, &gl_f, &gl_sub, &gl_prg, &gl_tex);
            uint64_t fs_c = __atomic_exchange_n(&g_sw_fs_calls, 0ull, __ATOMIC_RELAXED);
            uint64_t fs_b = __atomic_exchange_n(&g_sw_fs_bytes, 0ull, __ATOMIC_RELAXED);
            uint64_t fs_u = __atomic_exchange_n(&g_sw_fs_us,    0ull, __ATOMIC_RELAXED);
            int fs_fd = __atomic_load_n(&g_sw_fs_last_fd, __ATOMIC_RELAXED);

            uint64_t usl_act = __atomic_exchange_n(&g_sw_usl_act_us, 0ull, __ATOMIC_RELAXED);
            pthread_mutex_lock(&s_usl_mtx);
            uint64_t usl_c = s_usl_calls, usl_u = s_usl_us;
            SwUslSlot top[3] = {{0,0,0,0,0}, {0,0,0,0,0}, {0,0,0,0,0}};
            for (int k = 0; k < 3; k++) {
                int best_i = -1;
                for (int i = 0; i < 32; i++) {
                    if (s_usl_top[i].us > 0 && (best_i < 0 || s_usl_top[i].us > s_usl_top[best_i].us))
                        best_i = i;
                }
                if (best_i < 0) break;
                top[k] = s_usl_top[best_i];
                s_usl_top[best_i].us = 0;
            }
            s_usl_calls = 0; s_usl_us = 0;
            memset(s_usl_top, 0, sizeof(s_usl_top));
            pthread_mutex_unlock(&s_usl_mtx);

            fprintf(stderr, "[PROF] game_fps=%.1f flips=%u vbl=%u | total_fifo_ms=%u idle_ms=%u total_swap_ms=%u\n",
                    fps, flips, vblanks, acc_fifo, acc_idle, acc_swap);
            {
                uint64_t pm_c  = __atomic_exchange_n(&g_sw_prof_pm_calls, 0ull, __ATOMIC_RELAXED);
                uint64_t pm_n  = __atomic_exchange_n(&g_sw_prof_pm_ns,    0ull, __ATOMIC_RELAXED);
                uint64_t jb_c  = __atomic_exchange_n(&g_sw_prof_job_calls,0ull, __ATOMIC_RELAXED);
                uint64_t jb_n  = __atomic_exchange_n(&g_sw_prof_job_ns,   0ull, __ATOMIC_RELAXED);
                uint64_t sm_c  = __atomic_exchange_n(&g_sw_prof_smc_calls,0ull, __ATOMIC_RELAXED);
                uint64_t sm_n  = __atomic_exchange_n(&g_sw_prof_smc_ns,   0ull, __ATOMIC_RELAXED);
                uint64_t pm_y  = __atomic_exchange_n(&g_sw_prof_pm_yield, 0ull, __ATOMIC_RELAXED);
                uint64_t pm_u  = __atomic_exchange_n(&g_sw_prof_pm_usleep,0ull, __ATOMIC_RELAXED);
                uint64_t pm_yn = __atomic_exchange_n(&g_sw_prof_pm_yld_ns,0ull, __ATOMIC_RELAXED);
                uint64_t evw_c = __atomic_exchange_n(&g_sw_prof_evw_calls, 0ull, __ATOMIC_RELAXED);
                uint64_t evw_n = __atomic_exchange_n(&g_sw_prof_evw_ns,    0ull, __ATOMIC_RELAXED);
                uint64_t grd_u = __atomic_exchange_n(&g_sw_prof_guard_us, 0ull, __ATOMIC_RELAXED);
                uint64_t gcm_r = __atomic_exchange_n(&g_sw_prof_gcm_rec_spins, 0ull, __ATOMIC_RELAXED);
                uint64_t gcm_s = __atomic_exchange_n(&g_sw_prof_gcm_rec_slp,   0ull, __ATOMIC_RELAXED);
                fprintf(stderr, "[SPU-PROF] pm(c=%llu,ms=%.1f) job(c=%llu,ms=%.1f) smc(c=%llu,ms=%.1f) pm_w(y=%llu,u=%llu,ms=%.1f) evw(c=%llu,ms=%.1f) grd_ms=%.1f gcm_rec=(%llu/%llu)\n",
                        (unsigned long long)pm_c, (double)pm_n / 1e6,
                        (unsigned long long)jb_c, (double)jb_n / 1e6,
                        (unsigned long long)sm_c, (double)sm_n / 1e6,
                        (unsigned long long)pm_y, (unsigned long long)pm_u, (double)pm_yn / 1e6,
                        (unsigned long long)evw_c, (double)evw_n / 1e6,
                        (double)grd_u / 1000.0,
                        (unsigned long long)gcm_r, (unsigned long long)gcm_s);
                {
                    char bk_buf[512];
                    int bp = 0;
                    for (int bi = 0; bi < 12; bi++) {
                        uint32_t bea = __atomic_load_n(&g_sw_pm_buckets[bi].spurs_ea, __ATOMIC_ACQUIRE);
                        if (!bea) continue;
                        uint64_t bc = __atomic_exchange_n(&g_sw_pm_buckets[bi].calls, 0ull, __ATOMIC_RELAXED);
                        uint64_t bn = __atomic_exchange_n(&g_sw_pm_buckets[bi].ns, 0ull, __ATOMIC_RELAXED);
                        if (bc || bn) {
                            bp += snprintf(bk_buf + bp, sizeof(bk_buf) - (size_t)bp, "%s%08X/w%u/i%d:%llu/%.1fms",
                                           bp ? " " : "", bea, (unsigned)g_sw_pm_buckets[bi].wid,
                                           (int)g_sw_pm_buckets[bi].img, (unsigned long long)bc, (double)bn / 1e6);
                            if (bp >= (int)sizeof(bk_buf) - 48) break;
                        }
                    }
                    if (bp > 0) fprintf(stderr, "[SPU-PM-BK] %s\n", bk_buf);
                }
            }
            fprintf(stderr, "[SUBSYS-PROF] dt=%.0fms gap=(%u..%u)ms gl(drw=%u,vtx=%u,f=%ums,sub=%ums,prg=%ums,tex=%ums) fs(c=%llu,KB=%llu,ms=%.1f,fd=%d) sleep(c=%llu,req=%.1fms,act=%.1fms,top=[t%u:0x%X@0x%X:%.0fms/%u, t%u:0x%X@0x%X:%.0fms/%u, t%u:0x%X@0x%X:%.0fms/%u])\n",
                    dt * 1000.0, flips ? flip_gap_min : 0u, flips ? flip_gap_max : 0u,
                    gl_drw, gl_vtx, gl_f, gl_sub, gl_prg, gl_tex,
                    (unsigned long long)fs_c, (unsigned long long)(fs_b >> 10), (double)fs_u / 1000.0, fs_fd,
                    (unsigned long long)usl_c, (double)usl_u / 1000.0, (double)usl_act / 1000.0,
                    top[0].tid, top[0].lr, top[0].cia, (double)top[0].us / 1000.0, top[0].calls,
                    top[1].tid, top[1].lr, top[1].cia, (double)top[1].us / 1000.0, top[1].calls,
                    top[2].tid, top[2].lr, top[2].cia, (double)top[2].us / 1000.0, top[2].calls);
            if (menu_log) {
                fprintf(menu_log,
                        "fps=%.1f flips=%u dt=%.0fms fifo=%ums swap=%ums gap=(%u..%u)ms "
                        "gl(drw=%u,vtx=%u,f=%ums,sub=%ums,prg=%ums,tex=%ums) "
                        "fs(c=%llu,KB=%llu,ms=%.1f,fd=%d) "
                        "sleep(c=%llu,req=%.1fms,act=%.1fms,top=[t%u:0x%X@0x%X:%.0fms/%u, t%u:0x%X@0x%X:%.0fms/%u, t%u:0x%X@0x%X:%.0fms/%u])\n",
                        fps, flips, dt * 1000.0,
                        acc_fifo, acc_swap, flips ? flip_gap_min : 0u, flips ? flip_gap_max : 0u,
                        gl_drw, gl_vtx, gl_f, gl_sub, gl_prg, gl_tex,
                        (unsigned long long)fs_c, (unsigned long long)(fs_b >> 10), (double)fs_u / 1000.0, fs_fd,
                        (unsigned long long)usl_c, (double)usl_u / 1000.0, (double)usl_act / 1000.0,
                        top[0].tid, top[0].lr, top[0].cia, (double)top[0].us / 1000.0, top[0].calls,
                        top[1].tid, top[1].lr, top[1].cia, (double)top[1].us / 1000.0, top[1].calls,
                        top[2].tid, top[2].lr, top[2].cia, (double)top[2].us / 1000.0, top[2].calls);
                fflush(menu_log);
            }
            if (flips == 0) {
                zero_flip_streaks++;
                if (zero_flip_streaks == 4) {
                    fprintf(stderr, "[STALL] 8s with 0 flips | gcm put=%08X get=%08X ref=%08X -- dumping SPURS lanes:\n",
                            vm_read32(ppu_hle_inject_base + 0x2000u),
                            vm_read32(ppu_hle_inject_base + 0x2004u),
                            vm_read32(ppu_hle_inject_base + 0x2008u));
                    spurs_policy_dump_stall();
                }
            } else {
                zero_flip_streaks = 0;
            }
            fflush(stderr);
            fflush(stdout);
            flips = 0; vblanks = 0; acc_fifo = 0; acc_swap = 0; acc_idle = 0;
            flip_gap_min = 999999u; flip_gap_max = 0u;
            last_rep = now;
        }
        /* Sleep up to 2 ms ONLY when FIFO has no pending commands */
        if (!cellGcm_fifo_pending() && s_kick_flag.exchange(0, std::memory_order_acq_rel) == 0) {
            uint32_t w0 = SDL_GetTicks();
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 2000000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            pthread_mutex_lock(&s_kick_mtx);
            if (!cellGcm_fifo_pending() && s_kick_flag.load(std::memory_order_acquire) == 0) {
                pthread_cond_timedwait(&s_kick_cond, &s_kick_mtx, &ts);
            }
            s_kick_flag.store(0, std::memory_order_release);
            pthread_mutex_unlock(&s_kick_mtx);
            acc_idle += (SDL_GetTicks() - w0);
        }
    }

    if (menu_log) fclose(menu_log);
    rsx_gl_backend_shutdown();
    return 0;
}
