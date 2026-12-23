#ifndef SWITCH_COMPAT_IFADDRS_H
#define SWITCH_COMPAT_IFADDRS_H

#include <stddef.h>
#include <sys/socket.h>

struct ifaddrs {
    struct ifaddrs*  ifa_next;
    char*            ifa_name;
    unsigned int     ifa_flags;
    struct sockaddr* ifa_addr;
    struct sockaddr* ifa_netmask;
    struct sockaddr* ifa_dstaddr;
    void*            ifa_data;
};

static inline int  getifaddrs(struct ifaddrs** ifap) { if (ifap) *ifap = NULL; return -1; }
static inline void freeifaddrs(struct ifaddrs* ifa) { (void)ifa; }

#endif
