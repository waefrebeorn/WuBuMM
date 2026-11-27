#include <stdio.h>
#include <vulkan/vulkan.h>
int main() {
    VkInstance inst;
    VkInstanceCreateInfo ii = {0};
    ii.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    vkCreateInstance(&ii, NULL, &inst);
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice dev;
    vkEnumeratePhysicalDevices(inst, &n, &dev);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(dev, &mp);
    printf("Memory heaps: %u\n", mp.memoryHeapCount);
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++) {
        printf("  Heap %u: size=%lu MB, flags=%u\n",
            i, (unsigned long)(mp.memoryHeaps[i].size / 1024 / 1024),
            mp.memoryHeaps[i].flags);
    }
    printf("Memory types: %u\n", mp.memoryTypeCount);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        printf("  Type %u: heap=%u, flags=%u (dev_local=%d, host_vis=%d, host_coh=%d)\n",
            i, mp.memoryTypes[i].heapIndex, mp.memoryTypes[i].propertyFlags,
            !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
            !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
            !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
    }
    vkDestroyInstance(inst, NULL);
    return 0;
}
