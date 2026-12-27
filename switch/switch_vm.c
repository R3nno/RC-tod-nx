#include <switch.h>
#include <stdalign.h>
#include <signal.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>

/* 1.75 GB sparse PS3 virtual address space on Nintendo Switch (Horizon OS).
 *
 * - Reserves a 1.75 GB virtual window inside Horizon OS's StackRegion (virtmemFindStack)
 *   using 0 bytes of physical RAM.
 * - Commits 64 KB chunks on demand when mprotect(..., PROT_READ | PROT_WRITE) is called,
 *   backing each contiguous uncommitted run with aligned_alloc (from the ~3 GB heap)
 *   mapped into the StackRegion via svcMapMemory.
 */

#define SW_VM_TOTAL_SIZE  0x5C000000ULL        /* 1.44 GB */
#define SW_VM_CHUNK_SHIFT 16u                  /* 64 KB chunks */
#define SW_VM_CHUNK_SIZE  (1u << SW_VM_CHUNK_SHIFT)
#define SW_VM_NUM_CHUNKS  ((uint32_t)(SW_VM_TOTAL_SIZE >> SW_VM_CHUNK_SHIFT))

static pthread_mutex_t     s_vm_lock = PTHREAD_MUTEX_INITIALIZER;
static uintptr_t           s_arena_base = 0;
static size_t              s_arena_size = 0;
static VirtmemReservation* s_arena_rv   = NULL;
static uint8_t             s_committed[SW_VM_NUM_CHUNKS / 8];

static inline int chunk_is_committed(uint32_t idx)
{
    return (s_committed[idx >> 3] >> (idx & 7)) & 1;
}

static inline void chunk_mark_committed(uint32_t idx)
{
    s_committed[idx >> 3] |= (uint8_t)(1u << (idx & 7));
}

void* switch_mmap(void* addr, size_t length, int prot, int flags, int fd, long offset)
{
    (void)addr; (void)flags; (void)fd; (void)offset;
    if (length == 0) return (void*)-1;

    if (prot == 0 && length >= 0x40000000ULL) {
        pthread_mutex_lock(&s_vm_lock);
        if (s_arena_base == 0) {
            virtmemLock();
            void* raw = virtmemFindStack(length, 0x1000);
            if (!raw) {
                virtmemUnlock();
                printf("[switch_vm] virtmemFindStack(0x%zX) failed!\n", length);
                pthread_mutex_unlock(&s_vm_lock);
                return (void*)-1;
            }
            VirtmemReservation* rv = virtmemAddReservation(raw, length);
            virtmemUnlock();
            if (!rv) {
                printf("[switch_vm] virtmemAddReservation failed!\n");
                pthread_mutex_unlock(&s_vm_lock);
                return (void*)-1;
            }
            s_arena_base = (uintptr_t)raw;
            s_arena_size = length;
            s_arena_rv   = rv;
            memset(s_committed, 0, sizeof(s_committed));
            printf("[switch_vm] reserved %.2f GB StackRegion arena @ 0x%016llX\n",
                   (double)length / (1024.0 * 1024.0 * 1024.0),
                   (unsigned long long)s_arena_base);
        }
        void* ret = (void*)s_arena_base;
        pthread_mutex_unlock(&s_vm_lock);
        return ret;
    }

    size_t aligned_len = (length + 0xFFFu) & ~(size_t)0xFFFu;
    void* p = aligned_alloc(0x1000, aligned_len);
    if (!p) return (void*)-1;
    memset(p, 0, aligned_len);
    return p;
}

int switch_munmap(void* addr, size_t length)
{
    uintptr_t a = (uintptr_t)addr;
    pthread_mutex_lock(&s_vm_lock);
    if (s_arena_base && a >= s_arena_base && a < s_arena_base + s_arena_size) {
        if (a == s_arena_base && length == s_arena_size) {
            virtmemLock();
            if (s_arena_rv) {
                virtmemRemoveReservation(s_arena_rv);
                s_arena_rv = NULL;
            }
            virtmemUnlock();
            s_arena_base = 0;
            s_arena_size = 0;
        }
        pthread_mutex_unlock(&s_vm_lock);
        return 0;
    }
    pthread_mutex_unlock(&s_vm_lock);
    free(addr);
    return 0;
}

int switch_mprotect(void* addr, size_t len, int prot)
{
    if (len == 0) return 0;
    uintptr_t a = (uintptr_t)addr;

    pthread_mutex_lock(&s_vm_lock);
    if (!s_arena_base || a < s_arena_base || a >= s_arena_base + s_arena_size) {
        pthread_mutex_unlock(&s_vm_lock);
        return 0;
    }

    if ((prot & 3) == 0) {
        pthread_mutex_unlock(&s_vm_lock);
        return 0;
    }

    uint64_t off_start = (uint64_t)(a - s_arena_base);
    uint64_t off_end   = off_start + (uint64_t)len;
    if (off_end > s_arena_size) off_end = s_arena_size;

    uint32_t c0 = (uint32_t)(off_start >> SW_VM_CHUNK_SHIFT);
    uint32_t c1 = (uint32_t)((off_end + SW_VM_CHUNK_SIZE - 1u) >> SW_VM_CHUNK_SHIFT);
    if (c1 > SW_VM_NUM_CHUNKS) c1 = SW_VM_NUM_CHUNKS;

    uint32_t c = c0;
    while (c < c1) {
        if (chunk_is_committed(c)) {
            c++;
            continue;
        }
        uint32_t run_start = c;
        while (c < c1 && !chunk_is_committed(c)) c++;
        uint32_t run_chunks = c - run_start;
        size_t   run_bytes  = (size_t)run_chunks << SW_VM_CHUNK_SHIFT;

        void* raw_b = aligned_alloc(0x1000, run_bytes + 0x2000u);
        if (!raw_b) {
            printf("[switch_vm] aligned_alloc(0x%zX) failed for off=0x%08X\n",
                   run_bytes, run_start << SW_VM_CHUNK_SHIFT);
            pthread_mutex_unlock(&s_vm_lock);
            return -1;
        }
        void* backing = (void*)((uintptr_t)raw_b + 0x1000u);
        memset(backing, 0, run_bytes);

        void* dst = (void*)(s_arena_base + ((uint64_t)run_start << SW_VM_CHUNK_SHIFT));
        Result rc = svcMapMemory(dst, backing, run_bytes);
        if (R_FAILED(rc)) {
            printf("[switch_vm] svcMapMemory(dst=0x%016llX, src=0x%016llX, sz=0x%zX) failed: 0x%X\n",
                   (unsigned long long)(uintptr_t)dst, (unsigned long long)(uintptr_t)backing,
                   run_bytes, (unsigned)rc);
            free(raw_b);
            pthread_mutex_unlock(&s_vm_lock);
            return -1;
        }
        for (uint32_t k = run_start; k < c; k++) {
            chunk_mark_committed(k);
        }
    }

    pthread_mutex_unlock(&s_vm_lock);
    return 0;
}

void switch_console_init(void)   { consoleInit(NULL); }
void switch_console_update(void) { consoleUpdate(NULL); }
void switch_console_exit(void)   { consoleExit(NULL); }

void switch_boost_main_thread_priority(void)
{
    /* Horizon OS uses lower numbers for higher priority (default is 0x2C).
     * Boosting the RSX/OpenGL main thread to 0x20 prevents busy PPU/SPU worker
     * threads from starving eglSwapBuffers (0 FPS freeze) on 3-core Switch. */
    svcSetThreadPriority(CUR_THREAD_HANDLE, 0x20);
}

static Framebuffer s_sw_fb;
static int         s_sw_fb_init = 0;

int switch_fb_init(uint32_t w, uint32_t h)
{
    if (s_sw_fb_init) return 0;
    NWindow* win = nwindowGetDefault();
    Result rc = framebufferCreate(&s_sw_fb, win, w, h, PIXEL_FORMAT_RGBA_8888, 2);
    if (R_FAILED(rc)) return -1;
    rc = framebufferMakeLinear(&s_sw_fb);
    if (R_FAILED(rc)) {
        framebufferClose(&s_sw_fb);
        return -1;
    }
    s_sw_fb_init = 1;
    return 0;
}

void switch_fb_present(const uint32_t* xrgb, uint32_t w, uint32_t h)
{
    if (!s_sw_fb_init || !xrgb) return;
    u32 stride = 0;
    u32* dst = (u32*)framebufferBegin(&s_sw_fb, &stride);
    if (!dst) return;
    u32 stride_px = stride / 4u;
    for (uint32_t y = 0; y < h; y++) {
        const uint32_t* srow = xrgb + (size_t)y * w;
        u32*            drow = dst  + (size_t)y * stride_px;
        for (uint32_t x = 0; x < w; x++) {
            uint32_t c = srow[x]; /* 0x00RRGGBB */
            uint32_t r = (c >> 16) & 0xFFu;
            uint32_t g = (c >> 8)  & 0xFFu;
            uint32_t b =  c        & 0xFFu;
            drow[x] = 0xFF000000u | (b << 16) | (g << 8) | r;
        }
    }
    framebufferEnd(&s_sw_fb);
}

void switch_fb_exit(void)
{
    if (s_sw_fb_init) {
        framebufferClose(&s_sw_fb);
        s_sw_fb_init = 0;
    }
}

int switch_poll_should_exit(void)
{
    /* Let SDL2 own libnx HID/padConfigureInput so cellPad can use the
     * Pro Controller / Joy-Cons without colliding on the HID service. */
    return !appletMainLoop();
}

void switch_wait_for_plus_and_exit(void)
{
    PadState pad;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&pad);
    while (appletMainLoop()) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) break;
        consoleUpdate(NULL);
    }
    consoleExit(NULL);
}

long sysconf(int name)
{
    (void)name;
    return 4096;
}

/* Spread Switch threads across all 3 Horizon OS application cores (0, 1, 2).
 * By default libnx/newlib pins every pthread to Core 0, which starves SPURS
 * SPU workers and PPU threads on a single core. */
void switch_spread_thread_core(void)
{
    static uint32_t s_rr = 0;
    s32 core = (s32)(__atomic_fetch_add(&s_rr, 1u, __ATOMIC_RELAXED) % 3u);
    svcSetThreadCoreMask(CUR_THREAD_HANDLE, core, 0x7u);
}

static int ptr_has_clean_heap(const void* p, size_t sz)
{
    u64 addr = (u64)(uintptr_t)p;
    u64 end  = addr + (u64)sz;
    while (addr < end) {
        MemoryInfo mi = {0}; u32 pi = 0;
        if (R_FAILED(svcQueryMemory(&mi, &pi, addr))) return 0;
        if (mi.type != MemType_Heap || mi.attr != 0 || (mi.perm & Perm_Rw) != Perm_Rw) return 0;
        u64 next = mi.addr + mi.size;
        if (next <= addr) return 0;
        addr = next;
    }
    return 1;
}

static void switch_quarantine_device_heap(const char* tag)
{
    static const size_t sizes[] = {
        1024u * 1024u, 512u * 1024u, 256u * 1024u, 128u * 1024u,
        64u * 1024u, 32u * 1024u, 16u * 1024u, 4u * 1024u
    };
    size_t held_bytes = 0;
    int held_cnt = 0;
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        size_t sz = sizes[si];
        void* clean[32];
        int n_clean = 0;
        for (int it = 0; it < 1024 && n_clean < 16 && held_bytes < 16u * 1024u * 1024u; it++) {
            void* p = aligned_alloc(0x1000, sz);
            if (!p) break;
            if (ptr_has_clean_heap(p, sz)) {
                clean[n_clean++] = p;
            } else {
                /* Intentionally keep poisoned attr!=0 chunk claimed forever */
                held_cnt++;
                held_bytes += sz;
                n_clean = 0;
            }
        }
        for (int k = 0; k < n_clean; k++) free(clean[k]);
    }
    if (held_cnt > 0) {
        fprintf(stderr, "[mem:%s] quarantined %d non-clean heap chunks (%zu KB)\n",
                tag, held_cnt, held_bytes >> 10);
    }
}

static void switch_sigabrt_handler(int sig)
{
    fprintf(stderr, "\n[CRASH-SIGNAL] signal=%d received!\n", sig);
    fflush(stderr);
    _Exit(128 + sig);
}

static void switch_atexit_handler(void)
{
    fprintf(stderr, "\n[EXIT] atexit handler reached\n");
    fflush(stderr);
}

void switch_log_mem(const char* tag)
{
    static int s_handlers_reg = 0;
    if (!s_handlers_reg) {
        s_handlers_reg = 1;
        signal(SIGABRT, switch_sigabrt_handler);
        signal(SIGSEGV, switch_sigabrt_handler);
        atexit(switch_atexit_handler);
    }
    static int s_vma_dumped = 0;
    switch_quarantine_device_heap(tag);
    u64 tot = 0, used = 0;
    svcGetInfo(&tot, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0);
    svcGetInfo(&used, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0);
    void* tm = malloc(1024 * 1024);
    void* sv = NULL;
    virtmemLock();
    sv = virtmemFindStack(512 * 1024, 0x1000);
    virtmemUnlock();
    fprintf(stderr, "[mem:%s] used=%llu/%llu MB | malloc(1M)=%p | findStack(512K)=%p\n",
            tag, (unsigned long long)(used >> 20), (unsigned long long)(tot >> 20), tm, sv);
    free(tm);
    {
        void* st = aligned_alloc(0x1000, 256 * 1024);
        MemoryInfo mi = {0}; u32 pi = 0;
        if (st) svcQueryMemory(&mi, &pi, (u64)(uintptr_t)st);
        virtmemLock();
        void* mir = virtmemFindStack(256 * 1024, 0x1000);
        Result mrc = (st && mir) ? svcMapMemory(mir, st, 256 * 1024) : (Result)-1;
        virtmemUnlock();
        MemoryInfo mi2 = {0};
        if (mir) svcQueryMemory(&mi2, &pi, (u64)(uintptr_t)mir);
        fprintf(stderr, "[mem:%s] st=%p(type=0x%X,perm=0x%X,attr=0x%X,base=0x%llX,sz=0x%llX) mir=%p(type=0x%X,base=0x%llX,sz=0x%llX) map=0x%X\n",
                tag, st, mi.type, mi.perm, mi.attr, (unsigned long long)mi.addr, (unsigned long long)mi.size,
                mir, mi2.type, (unsigned long long)mi2.addr, (unsigned long long)mi2.size, (unsigned)mrc);
        if (R_SUCCEEDED(mrc)) {
            Handle th = INVALID_HANDLE;
            Result crc = svcCreateThread(&th, (ThreadFunc)switch_spread_thread_core, NULL,
                                         (void*)((uintptr_t)mir + 256 * 1024), 0x2C, -2);
            fprintf(stderr, "[mem:%s] svcCreateThread=0x%X\n", tag, (unsigned)crc);
            if (R_SUCCEEDED(crc)) svcCloseHandle(th);
            svcUnmapMemory(mir, st, 256 * 1024);
        }
        free(st);
    }
    if (s_vma_dumped < 2) {
        s_vma_dumped++;
        u64 addr = 0;
        int n = 0;
        while (n < 64) {
            MemoryInfo vmi = {0}; u32 vpi = 0;
            if (R_FAILED(svcQueryMemory(&vmi, &vpi, addr))) break;
            if (vmi.type != MemType_Unmapped) {
                fprintf(stderr, "  [vma] 0x%010llX..0x%010llX sz=0x%08llX type=0x%02X perm=0x%X attr=0x%X\n",
                        (unsigned long long)vmi.addr, (unsigned long long)(vmi.addr + vmi.size),
                        (unsigned long long)vmi.size, vmi.type, vmi.perm, vmi.attr);
                n++;
            }
            u64 next = vmi.addr + vmi.size;
            if (next <= addr) break;
            addr = next;
        }
    }
    fflush(stderr);
}

alignas(16) u8 __nx_exception_stack[0x4000];
u64 __nx_exception_stack_size = sizeof(__nx_exception_stack);
u32 __nx_exception_ignoredebug = 1;

void __libnx_exception_handler(ThreadExceptionDump* ctx)
{
    MemoryInfo mi = {0}; u32 pi = 0;
    svcQueryMemory(&mi, &pi, (u64)(uintptr_t)&switch_log_mem);
    u64 base = mi.addr;
    fprintf(stderr, "\n[CRASH] desc=0x%X pc=0x%llX (+0x%llX) lr=0x%llX (+0x%llX) sp=0x%llX fp=0x%llX far=0x%llX esr=0x%X\n",
            ctx->error_desc,
            (unsigned long long)ctx->pc.x, (unsigned long long)(ctx->pc.x - base),
            (unsigned long long)ctx->lr.x, (unsigned long long)(ctx->lr.x - base),
            (unsigned long long)ctx->sp.x, (unsigned long long)ctx->fp.x,
            (unsigned long long)ctx->far.x, ctx->esr);
    u64 fp = ctx->fp.x;
    for (int i = 0; i < 10 && fp > 0x10000 && (fp & 7) == 0; i++) {
        MemoryInfo fmi = {0}; u32 fpi = 0;
        if (R_FAILED(svcQueryMemory(&fmi, &fpi, fp)) || fmi.type == 0 || (fmi.perm & Perm_R) == 0) break;
        if (fp + 16 > fmi.addr + fmi.size) break;
        u64 next_fp = ((const u64*)(uintptr_t)fp)[0];
        u64 ret_lr  = ((const u64*)(uintptr_t)fp)[1];
        fprintf(stderr, "[CRASH] bt#%d lr=0x%llX (+0x%llX)\n",
                i, (unsigned long long)ret_lr, (unsigned long long)(ret_lr - base));
        if (next_fp <= fp) break;
        fp = next_fp;
    }
    fflush(stderr);
}
