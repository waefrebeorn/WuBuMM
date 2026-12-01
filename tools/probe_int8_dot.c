/* tools/probe_int8_dot.c - does this GPU accelerate packed 4x int8 dot products, and does it expose int8 cooperative
 * matrices?
 *
 * The fused INT8 GEMM measured 400 GFLOP/s against 3424 GFLOP/s for the f16 cooperative-matrix path, so the scalar int8
 * kernel loses 8.5x on compute. Int8 can only pay off with a hardware dot instruction (DP4A / IMMA) or int8 cooperative
 * matrices. This asks the driver; it does not guess.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan.h>

static void report(VkInstance inst, VkPhysicalDevice dev, uint32_t idx) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(dev, &p);
    printf("\n[%u] %s\n", idx, p.deviceName);

    uint32_t ec = 0;
    vkEnumerateDeviceExtensionProperties(dev, NULL, &ec, NULL);
    VkExtensionProperties *ex = malloc(sizeof(VkExtensionProperties) * (ec ? ec : 1));
    vkEnumerateDeviceExtensionProperties(dev, NULL, &ec, ex);
    int has_idp = 0, has_cm = 0;
    for (uint32_t i = 0; i < ec; i++) {
        if (!strcmp(ex[i].extensionName, "VK_KHR_shader_integer_dot_product")) has_idp = 1;
        if (!strcmp(ex[i].extensionName, "VK_KHR_cooperative_matrix")) has_cm = 1;
    }
    printf("  VK_KHR_shader_integer_dot_product : %s\n", has_idp ? "YES" : "no");
    printf("  VK_KHR_cooperative_matrix         : %s\n", has_cm ? "YES" : "no");

    if (has_idp) {
        VkPhysicalDeviceShaderIntegerDotProductProperties idp;
        memset(&idp, 0, sizeof idp);
        idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
        VkPhysicalDeviceProperties2 p2;
        memset(&p2, 0, sizeof p2);
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &idp;
        vkGetPhysicalDeviceProperties2(dev, &p2);
        printf("  4x8bit packed signed -> 32-bit acc: %s\n",
               idp.integerDotProduct4x8BitPackedSignedAccelerated ? "ACCELERATED" : "emulated");
        printf("  8bit packed unsigned              : %s\n",
               idp.integerDotProduct4x8BitPackedUnsignedAccelerated ? "ACCELERATED" : "emulated");
    }

    if (has_cm) {
        typedef VkResult (*PFN_getcm)(VkPhysicalDevice, uint32_t *, VkCooperativeMatrixPropertiesKHR *);
        PFN_getcm getcm = (PFN_getcm)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (!getcm) {
            printf("  coopmat int8 shapes               : entry point not loadable\n");
        } else {
            uint32_t cnt = 0;
            if (getcm(dev, &cnt, NULL) != VK_SUCCESS || cnt == 0) {
                printf("  coopmat int8 shapes               : none reported\n");
            } else {
                if (cnt > 128) cnt = 128;
                VkCooperativeMatrixPropertiesKHR props[128];
                for (uint32_t i = 0; i < cnt; i++) {
                    memset(&props[i], 0, sizeof props[i]);
                    props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                }
                VkResult r = getcm(dev, &cnt, props);
                int shapes = 0;
                if (r == VK_SUCCESS) {
                    for (uint32_t i = 0; i < cnt; i++) {
                        if (props[i].AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                            props[i].BType == VK_COMPONENT_TYPE_SINT8_KHR) {
                            if (!shapes) printf("  coopmat int8 shapes               :\n");
                            printf("      M=%u N=%u K=%u  C=%-7s sat=%u\n", props[i].MSize, props[i].NSize,
                                   props[i].KSize,
                                   props[i].CType == VK_COMPONENT_TYPE_SINT32_KHR ? "sint32" : "other",
                                   props[i].saturatingAccumulation);
                            shapes++;
                        }
                    }
                }
                if (!shapes) printf("  coopmat int8 shapes               : none\n");
            }
        }
    }
    free(ex);
}

int main(void) {
    VkApplicationInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "probe_int8_dot";
    ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof ici);
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) {
        fprintf(stderr, "cannot create instance\n");
        return 2;
    }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice *devs = malloc(sizeof(VkPhysicalDevice) * (n ? n : 1));
    vkEnumeratePhysicalDevices(inst, &n, devs);
    for (uint32_t d = 0; d < n; d++) report(inst, devs[d], d);

    free(devs);
    vkDestroyInstance(inst, NULL);
    return 0;
}
