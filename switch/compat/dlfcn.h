#ifndef SWITCH_COMPAT_DLFCN_H
#define SWITCH_COMPAT_DLFCN_H

#include <stddef.h>

#define RTLD_LAZY   1
#define RTLD_NOW    2
#define RTLD_LOCAL  0
#define RTLD_GLOBAL 4

typedef struct {
    const char* dli_fname;
    void*       dli_fbase;
    const char* dli_sname;
    void*       dli_saddr;
} Dl_info;

static inline void* dlopen(const char* filename, int flag) { (void)filename; (void)flag; return NULL; }
static inline void* dlsym(void* handle, const char* symbol) { (void)handle; (void)symbol; return NULL; }
static inline int   dlclose(void* handle) { (void)handle; return 0; }
static inline char* dlerror(void) { return (char*)"dlopen not supported on Switch"; }
static inline int   dladdr(const void* addr, Dl_info* info) { (void)addr; (void)info; return 0; }

#endif
