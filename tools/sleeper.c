/* Fault injection for the endpoint's timeout branch: a real PE that outlives the request timeout.
 * Nothing here touches Vulkan or the engine - it exists so that "the server returns 504 instead of
 * hanging" can be demonstrated rather than assumed. */
#include <windows.h>
#include <stdio.h>
int main(int argc, char **argv) {
    (void)argc; (void)argv;
    Sleep(75000);
    fprintf(stderr, "sleeper: done (this should never be reached when the timeout works)\n");
    return 0;
}
