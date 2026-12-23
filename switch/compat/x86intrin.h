#ifndef SWITCH_COMPAT_X86INTRIN_H
#define SWITCH_COMPAT_X86INTRIN_H

#include <stdint.h>

static inline uint64_t __rdtsc(void)
{
    uint64_t val;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(val));
    return val;
}

static inline void _mm_pause(void)
{
    __asm__ volatile("yield" ::: "memory");
}

#ifndef _MM_HINT_T0
#define _MM_HINT_T0 3
#endif
static inline void _mm_prefetch(const void* p, int h)
{
    (void)h;
    __builtin_prefetch(p);
}

static inline uint32_t __readgsdword(unsigned long offset)
{
    (void)offset;
    return 0u;
}

#endif
