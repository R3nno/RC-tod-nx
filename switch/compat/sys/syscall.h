#ifndef SWITCH_COMPAT_SYS_SYSCALL_H
#define SWITCH_COMPAT_SYS_SYSCALL_H

#include <stdint.h>
#define SYS_gettid 186

static inline long syscall(long number, ...) { (void)number; return 1; }

#endif
