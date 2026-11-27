/* vk_test.c — Minimal Vulkan test to verify the SDK works */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>

int main() {
    printf("Vulkan test starting...\n");

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "WuBuMM Test";
    app.apiVersion = VK_API_VERSION_1_0;

    VkInstanceCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;

    VkInstance inst;
    VkResult r = vkCreateInstance(&ci, NULL, &inst);
    if (r != VK_SUCCESS) { printf("Instance creation failed: %d\n", r); return 1; }
    printf("Instance created OK\n");

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, NULL);
    printf("Physical devices: %u\n", count);

    if (count == 0) { printf("No devices!\n"); return 1; }

    VkPhysicalDevice phys;
    vkEnumeratePhysicalDevices(inst, &count, &phys);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("Device: %s\n", props.deviceName);

    vkDestroyInstance(inst, NULL);
    printf("SUCCESS\n");
    return 0;
}
