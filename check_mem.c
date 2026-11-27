#include <stdio.h>
#include <vulkan/vulkan.h>
#include <stdlib.h>

int main() {
    VkApplicationInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ii = {0};
    ii.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ii.pApplicationInfo = &ai;
    VkInstance inst;
    if (vkCreateInstance(&ii, NULL, &inst) != VK_SUCCESS) { printf("No instance\n"); return 1; }
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, NULL);
    VkPhysicalDevice phys;
    vkEnumeratePhysicalDevices(inst, &count, &phys);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(phys, &mem);
    printf("Heaps: %u\n", mem.memoryHeapCount);
    for (uint32_t i = 0; i < mem.memoryHeapCount; i++)
        printf("  Heap %u: %llu MB flags=%u\n", i, (unsigned long long)mem.memoryHeaps[i].size/(1024*1024), mem.memoryHeaps[i].flags);
    printf("Types: %u\n", mem.memoryTypeCount);
    for (uint32_t i = 0; i < mem.memoryTypeCount; i++) {
        printf("  Type %u: heap=%u flags=0x%x", i, mem.memoryTypes[i].heapIndex, mem.memoryTypes[i].propertyFlags);
        if (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) printf(" DEV");
        if (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) printf(" VIS");
        if (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) printf(" COH");
        if (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) printf(" CACHED");
        printf("\n");
    }
    VkDevice dev;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi = {0};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qi.queueCount = 1; qi.pQueuePriorities = &prio;
    VkDeviceCreateInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi;
    vkCreateDevice(phys, &di, NULL, &dev);
    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = 790*5376*4;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf;
    vkCreateBuffer(dev, &bi, NULL, &buf);
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    printf("Buffer: size=%llu align=%llu bits=0x%x\n", (unsigned long long)mr.size, (unsigned long long)mr.alignment, mr.memoryTypeBits);
    for (uint32_t i = 0; i < mem.memoryTypeCount; i++) {
        if (mr.memoryTypeBits & (1u<<i)) {
            printf("  Compatible type %u: heap=%u flags=0x%x\n", i, mem.memoryTypes[i].heapIndex, mem.memoryTypes[i].propertyFlags);
        }
    }
    vkDestroyBuffer(dev, buf, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
