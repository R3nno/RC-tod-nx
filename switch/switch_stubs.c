#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <errno.h>

/* Switch Milestone 1C link stubs for excluded x86/Win32-only diagnostics,
 * D3D12 draw-engine hooks, and unused PSN/network modules. */

char __ImageBase = 0;

/* POSIX helpers not in newlib */
int pipe(int fd[2]) { (void)fd; return -1; }
int posix_memalign(void** memptr, size_t alignment, size_t size)
{
    if (!memptr) return EINVAL;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    size_t sz = (size + alignment - 1) & ~(alignment - 1);
    void* p = aligned_alloc(alignment, sz ? sz : alignment);
    if (!p) return ENOMEM;
    *memptr = p;
    return 0;
}

/* c37 & anim_stress debug probes */
int      g_c37_on = 0;
int      g_anim_stress_us = 0;
uint32_t g_anim_stress_line = 0;
void     anim_stress_pause(void) {}
void     c37_atomic(void) {}
void     c37_atomic_post(void) {}
void     c37_atomic_pre(void) {}
void     c37_dma(void) {}
void     c37_notify(void) {}
void     c37_ppu_atomic_impl(void) {}
void     c37_ppu_w(void) {}
void     c37_stale(void) {}
void     c37_stale_done(void) {}
void     c37_wait(void) {}

/* Excluded D3D12 draw-engine / RSX dispatch hooks (headless null backend) */
unsigned int        g_rsx_engine_frame = 0;
int                 g_wkp_on = 0;
unsigned long long  g_wp_c[64] = {0};
unsigned long long  g_wp_cmds = 0;
unsigned long long  g_wp_fifo_calls = 0;
unsigned long long  g_wp_fifo_cyc = 0;
unsigned long long  g_wp_fl = 0;
unsigned long long  g_wp_meths = 0;
unsigned long long  g_wp_runs = 0;
unsigned long long  g_wp_runw = 0;

extern uint8_t* vm_base;

int      rsx_dispatch_direct_ok(void) { return 0; }
void     rsx_dispatch_direct_run(void) {}
void     rsx_draw_engine_b2_drain_at(void) {}
void     rsx_draw_engine_b2_ordered_write32(uint32_t ea, uint32_t val)
{
    if (!vm_base || !ea) return;
    uint32_t be = __builtin_bswap32(val);
    __atomic_store_n((uint32_t*)(vm_base + ea), be, __ATOMIC_RELEASE);
}
uint64_t rsx_draw_engine_b2_seq(void) { return 0; }
void     rsx_draw_engine_b2_wait(void) {}
void     rsx_draw_engine_blit(void) {}
int      rsx_draw_engine_enabled(void) { return 0; }
void     rsx_draw_engine_fifo_flip(void) {}
void     rsx_draw_engine_method(void) {}
void     rsx_draw_engine_method_run(void) {}
void     rsx_draw_engine_set_display_buffer(void) {}
void     rsx_draw_engine_sync_queries(void) {}
void     rsx_draw_engine_upload_run(void) {}
void     rsx_draw_engine_upload_window(void) {}
void     rsx_dsp_wc_pass_end(void) {}
void     rsx_lanes_boundary(void) {}
void     rsx_wkp_enter(void) {}
void     rsx_wkp_leave(void) {}
void     rsx_wkp_pass_begin(void) {}
void     rsx_wkp_pass_end(void) {}

/* Excluded PSN / network modules (unused by single-player Ratchet & Clank) */
int32_t cellNetCtlAddHandler(void) { return 0; }
int32_t cellNetCtlDelHandler(void) { return 0; }
int32_t cellNetCtlGetInfo(void) { return -1; }
int32_t cellNetCtlGetNatInfo(void) { return -1; }
int32_t cellNetCtlGetState(void) { return 0; }
int32_t cellNetCtlInit(void) { return 0; }
int32_t cellNetCtlNetStartDialogAbortAsync(void) { return 0; }
int32_t cellNetCtlNetStartDialogLoadAsync(void) { return 0; }
int32_t cellNetCtlNetStartDialogUnloadAsync(void) { return 0; }
int32_t cellNetCtlTerm(void) { return 0; }
int32_t cellNetFinalize(void) { return 0; }
int32_t cellNetInitialize(void) { return 0; }
int32_t cellNetResolverCreate(void) { return -1; }
int32_t cellNetResolverDestroy(void) { return 0; }
int32_t cellNetResolverPollDNS(void) { return -1; }
int32_t cellNetResolverStartAsynDNS(void) { return -1; }

void    psnr_close(void) {}
int     psnr_connect(void) { return -1; }
int     psnr_connect_error(void) { return 0; }
int     psnr_is_control(void) { return 0; }
void    psnr_msg_free(void) {}
int     psnr_poll(void) { return 0; }
int     psnr_probe_packet(void) { return 0; }
int     psnr_probe_reply(void) { return 0; }
int     psnr_punch_packet(void) { return 0; }
int     psnr_relay_available(void) { return 0; }
int     psnr_relay_unwrap(void) { return 0; }
int     psnr_relay_wrap(void) { return 0; }
int     psnr_send(void) { return -1; }
void*   psnr_server_addr(void) { return NULL; }
int     psnr_stream_accept(void) { return -1; }
int     psnr_stream_connect(void) { return -1; }
