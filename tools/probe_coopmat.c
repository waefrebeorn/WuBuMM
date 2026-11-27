// probe_coopmat.c — enumerate VK_KHR_cooperative_matrix configurations on this device.
// Tells us exactly which (M,N,K, types) we can use for a tensor-core GEMM inside Vulkan,
// so the shader targets hardware that exists instead of hardware we assumed.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

static const char* tname(VkComponentTypeKHR t) {
    switch (t) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
    case VK_COMPONENT_TYPE_SINT8_KHR:   return "s8";
    case VK_COMPONENT_TYPE_SINT16_KHR:  return "s16";
    case VK_COMPONENT_TYPE_SINT32_KHR:  return "s32";
    case VK_COMPONENT_TYPE_UINT8_KHR:   return "u8";
    case VK_COMPONENT_TYPE_UINT16_KHR:  return "u16";
    case VK_COMPONENT_TYPE_UINT32_KHR:  return "u32";
#ifdef VK_COMPONENT_TYPE_BFLOAT16_KHR
    case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "bf16";
#endif
    default: { static char ub[32]; snprintf(ub, sizeof ub, "?%d", (int)t); return ub; }
    }
}

int main(void) {
    VkApplicationInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "probe_coopmat";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("instance failed\n"); return 1; }

    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(inst, &nd, NULL);
    VkPhysicalDevice* devs = calloc(nd, sizeof(*devs));
    vkEnumeratePhysicalDevices(inst, &nd, devs);
    printf("devices: %u\n", nd);

    for (uint32_t d = 0; d < nd; d++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[d], &p);
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(devs[d], NULL, &ne, NULL);
        VkExtensionProperties* ex = calloc(ne, sizeof(*ex));
        vkEnumerateDeviceExtensionProperties(devs[d], NULL, &ne, ex);
        int has_khr = 0, has_nv = 0;
        for (uint32_t i = 0; i < ne; i++) {
            if (!strcmp(ex[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) has_khr = 1;
            if (!strcmp(ex[i].extensionName, "VK_NV_cooperative_matrix")) has_nv = 1;
        }
        printf("\n[%u] %s | api %u.%u.%u | KHR_coopmat=%d NV_coopmat=%d\n", d, p.deviceName,
               VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion),
               VK_VERSION_PATCH(p.apiVersion), has_khr, has_nv);
        free(ex);
        if (!has_khr) { printf("    no VK_KHR_cooperative_matrix\n"); continue; }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {0};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* en[1] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME };
        VkDeviceCreateInfo dci = {0};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = en;
        VkDevice dev;
        if (vkCreateDevice(devs[d], &dci, NULL, &dev) != VK_SUCCESS) {
            printf("    device create with coopmat failed\n");
            continue;
        }
        uint32_t nc = 0;
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR getp =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (!getp) { printf("    proc not found\n"); vkDestroyDevice(dev, NULL); continue; }
        VkResult r = getp(devs[d], &nc, NULL);
        if (r != VK_SUCCESS || nc == 0) { printf("    no configurations (rc=%d count=%u)\n", r, nc); vkDestroyDevice(dev, NULL); continue; }
        VkCooperativeMatrixPropertiesKHR* mp = calloc(nc, sizeof(*mp));
        for (uint32_t i = 0; i < nc; i++) mp[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        getp(devs[d], &nc, mp);
        printf("    %u configurations\n", nc);
        printf("    %-5s %-5s %-5s  %-4s %-4s %-4s %-4s  %s\n", "M", "N", "K", "A", "B", "C", "R", "scope");
        for (uint32_t i = 0; i < nc; i++) {
            printf("    %-5u %-5u %-5u  %-4s %-4s %-4s %-4s  %s\n", mp[i].MSize, mp[i].NSize, mp[i].KSize,
                   tname(mp[i].AType), tname(mp[i].BType), tname(mp[i].CType), tname(mp[i].ResultType),
                   mp[i].scope == VK_SCOPE_SUBGROUP_KHR ? "subgroup" :
                   mp[i].scope == VK_SCOPE_WORKGROUP_KHR ? "workgroup" : "?");
        }
        free(mp);
        vkDestroyDevice(dev, NULL);
    }
    free(devs);
    vkDestroyInstance(inst, NULL);
    return 0;
}
