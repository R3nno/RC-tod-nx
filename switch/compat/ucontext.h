#ifndef SWITCH_COMPAT_UCONTEXT_H
#define SWITCH_COMPAT_UCONTEXT_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    void*  ss_sp;
    size_t ss_size;
    int    ss_flags;
} stack_t_sw;

typedef struct {
    uint64_t regs[32];
    uint64_t sp;
    uint64_t pc;
} mcontext_t;

typedef struct ucontext {
    struct ucontext* uc_link;
    stack_t_sw       uc_stack;
    mcontext_t       uc_mcontext;
} ucontext_t;

static inline int  getcontext(ucontext_t* ucp) { (void)ucp; return -1; }
static inline int  setcontext(const ucontext_t* ucp) { (void)ucp; return -1; }
static inline void makecontext(ucontext_t* ucp, void (*func)(void), int argc, ...) { (void)ucp; (void)func; (void)argc; }
static inline int  swapcontext(ucontext_t* oucp, const ucontext_t* ucp) { (void)oucp; (void)ucp; return -1; }

#endif
