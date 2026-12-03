
#include <stdio.h>
#include <vulkan/vulkan.h>
int main() {
    VkInstance inst; VkPhysicalDevice phys;
    VkApplicationInfo ai = {0}; ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO; ai.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ci = {0}; ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ci.pApplicationInfo = &ai;
    vkCreateInstance(&ci, NULL, &inst);
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, NULL);
    vkEnumeratePhysicalDevices(inst, &n, &phys);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    printf("Memory heaps: %d\n", mp.memoryHeapCount);
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++)
        printf("  Heap %d: size=%llu MB flags=%u\n", i,
            (unsigned long long)mp.memoryHeaps[i].size/(1024*1024),
            mp.memoryHeaps[i].flags);
    printf("Memory types: %d\n", mp.memoryTypeCount);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        printf("  Type %d: heap=%u flags=%u (DEVICE_LOCAL=%u HOST_VISIBLE=%u HOST_COHERENT=%u)\n", i,
            mp.memoryTypes[i].heapIndex,
            mp.memoryTypes[i].propertyFlags,
            !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
            !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
            !!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
    return 0;
}
