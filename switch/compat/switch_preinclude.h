#ifndef SWITCH_PREINCLUDE_H
#define SWITCH_PREINCLUDE_H

#include "win32_compat.h"
#include "win32_backtrace.h"
#include <x86intrin.h>
#include <strings.h>
#include <time.h>
#include <setjmp.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <errno.h>

/* Keep newlib's st_atime/st_mtime/st_ctime macros intact for struct stat;
 * cellFs.h and cellSaveData.h push/undef/pop them locally. */

#ifndef PTHREAD_STACK_MIN
#define PTHREAD_STACK_MIN 16384
#endif

#ifndef __stdcall
#define __stdcall
#endif

#ifndef _strnicmp
#define _strnicmp strncasecmp
#endif

#ifndef SUCCEEDED
#define SUCCEEDED(hr) ((long)(hr) >= 0)
#endif

#ifndef _longjmp
#define _longjmp longjmp
#endif

#ifndef _setjmp
#define _setjmp setjmp
#endif

#ifndef GetCurrentProcessorNumber
#define GetCurrentProcessorNumber() (0u)
#endif

static inline long GetThreadDescription(HANDLE h, wchar_t** desc) { (void)h; if (desc) *desc = NULL; return -1; }
static inline BOOL QueryThreadCycleTime(HANDLE h, ULONGLONG* cyc) { (void)h; if (cyc) *cyc = __rdtsc(); return TRUE; }
static inline void* LoadLibraryA(const char* name) { (void)name; return NULL; }
static inline void* GetProcAddress(void* mod, const char* sym) { (void)mod; (void)sym; return NULL; }
static inline int pthread_getattr_np(pthread_t thread, pthread_attr_t* attr)
{
    (void)thread; (void)attr;
    return -1;
}

static inline int64_t lv2_usec_deadline(uint64_t timeout_us)
{
    return (int64_t)(ps3__mono_ns() / 1000ull + timeout_us);
}
static inline int lv2_deadline_passed(int64_t deadline_us)
{
    return (int64_t)(ps3__mono_ns() / 1000ull) >= deadline_us;
}

/* Stub Windows SEH blocks on Switch */
#ifndef __try
#define __try if (1)
#endif
#ifndef __except
#define __except(x) if (0)
#endif

static inline time_t switch_compat_timegm(struct tm* tm)
{
    return mktime(tm);
}
#ifndef timegm
#define timegm switch_compat_timegm
#endif

static inline int switch_compat_pthread_mutex_timedlock(pthread_mutex_t* m, const struct timespec* abs_timeout)
{
    for (;;) {
        int rc = pthread_mutex_trylock(m);
        if (rc == 0) return 0;
        if (rc != EBUSY) return rc;
        struct timespec now;
        clock_gettime(CLOCK_REALTIME, &now);
        if (now.tv_sec > abs_timeout->tv_sec ||
            (now.tv_sec == abs_timeout->tv_sec && now.tv_nsec >= abs_timeout->tv_nsec))
            return ETIMEDOUT;
        usleep(100);
    }
}
#ifndef pthread_mutex_timedlock
#define pthread_mutex_timedlock switch_compat_pthread_mutex_timedlock
#endif

#endif
