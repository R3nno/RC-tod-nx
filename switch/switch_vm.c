#include <switch.h>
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

        void* backing = aligned_alloc(0x1000, run_bytes);
        if (!backing) {
            printf("[switch_vm] aligned_alloc(0x%zX) failed for off=0x%08X\n",
                   run_bytes, run_start << SW_VM_CHUNK_SHIFT);
            pthread_mutex_unlock(&s_vm_lock);
            return -1;
        }
        memset(backing, 0, run_bytes);

        void* dst = (void*)(s_arena_base + ((uint64_t)run_start << SW_VM_CHUNK_SHIFT));
        Result rc = svcMapMemory(dst, backing, run_bytes);
        if (R_FAILED(rc)) {
            printf("[switch_vm] svcMapMemory(dst=0x%016llX, src=0x%016llX, sz=0x%zX) failed: 0x%X\n",
                   (unsigned long long)(uintptr_t)dst, (unsigned long long)(uintptr_t)backing,
                   run_bytes, (unsigned)rc);
            free(backing);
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
