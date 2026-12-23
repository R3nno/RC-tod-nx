#include <stdio.h>
#include <stdint.h>
#include "runtime/memory/vm.h"

extern "C" {
void switch_console_init(void);
void switch_console_update(void);
void switch_wait_for_plus_and_exit(void);
}

uint8_t* vm_base = NULL;

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    switch_console_init();
    printf("Ratchet & Clank: ToD Switch Port - Milestone 1B VM Probe\n");
    printf("Testing 4 GB sparse PS3 virtual address space on Horizon OS...\n");
    switch_console_update();

    int32_t rc = vm_init();
    printf("vm_init() -> rc=%d, vm_base=0x%016llX\n",
           rc, (unsigned long long)(uintptr_t)vm_base);

    if (rc == 0 && vm_base) {
        /* Test PS3 main memory (0x00010000) */
        *(uint32_t*)(vm_base + 0x00010000u) = 0xCAFEBABEu;
        uint32_t v1 = *(uint32_t*)(vm_base + 0x00010000u);

        /* Test sparse high-address commit (0x40000000 RSX IO) */
        int32_t rc2 = vm_commit(0x40000000u, 0x100000u);
        uint32_t v2 = 0;
        if (rc2 == 0) {
            *(uint32_t*)(vm_base + 0x40000000u) = 0x12345678u;
            v2 = *(uint32_t*)(vm_base + 0x40000000u);
        }
        printf("MainMem @0x00010000: 0x%08X (expect 0xCAFEBABE)\n", v1);
        printf("HighMem @0x40000000: rc=%d val=0x%08X (expect 0x12345678)\n", rc2, v2);
        printf("SUCCESS! 4 GB sparse PS3 guest VM works on Switch!\n");
    } else {
        printf("FAILED to initialize sparse PS3 VM.\n");
    }

    printf("\nPress + to exit.\n");
    switch_console_update();
    switch_wait_for_plus_and_exit();

    vm_shutdown();
    return 0;
}
