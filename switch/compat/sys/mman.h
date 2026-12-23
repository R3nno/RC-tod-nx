#ifndef SWITCH_COMPAT_SYS_MMAN_H
#define SWITCH_COMPAT_SYS_MMAN_H

#include <stddef.h>
#include <stdint.h>

#define PROT_NONE   0x0
#define PROT_READ   0x1
#define PROT_WRITE  0x2
#define PROT_EXEC   0x4

#define MAP_SHARED    0x01
#define MAP_PRIVATE   0x02
#define MAP_FIXED     0x10
#define MAP_ANONYMOUS 0x20
#define MAP_ANON      MAP_ANONYMOUS
#define MAP_NORESERVE 0x4000
#define MAP_FAILED    ((void*)-1)

#ifndef MADV_DONTNEED
#define MADV_DONTNEED 4
#endif

#ifdef __cplusplus
extern "C" {
#endif

void* switch_mmap(void* addr, size_t length, int prot, int flags, int fd, long offset);
int   switch_munmap(void* addr, size_t length);
int   switch_mprotect(void* addr, size_t len, int prot);

#ifdef __cplusplus
}
#endif

static inline void* mmap(void* addr, size_t length, int prot, int flags, int fd, long offset)
{
    return switch_mmap(addr, length, prot, flags, fd, offset);
}

static inline int munmap(void* addr, size_t length)
{
    return switch_munmap(addr, length);
}

static inline int mprotect(void* addr, size_t len, int prot)
{
    return switch_mprotect(addr, len, prot);
}

static inline int madvise(void* addr, size_t len, int advice)
{
    (void)addr; (void)len; (void)advice;
    return 0;
}

#endif
