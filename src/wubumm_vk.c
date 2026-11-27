/*
 * wubumm_vk.c — WuBuMM engine: Vulkan compute context.
 *
 * Full Vulkan compute pipeline: instance, device, queues, buffers, pipelines,
 * command buffers, and tiled GEMM/gemv dispatch.
 *
 * Shaders are written in Slang and compiled to SPIR-V offline (slangc).
 * For now we embed a minimal SPIR-V shader as a byte array (generated from Slang).
 *
 * Pure C Vulkan API. Self-contained.
 */
#include "wubumm_vk.h"
#include "vulkan/gemm_shader.h"
#include "vulkan/gemv_shader.h"
#include "vulkan/h3_dequant_shader.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _WIN32
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#endif

#include <vulkan/vulkan.h>

/* Work group tile size for GEMM */
#define TILE_M 16
#define TILE_N 16
#define TILE_K 16

/* Structs are defined in wubumm_vk.h */

/* ---- Helpers ---- */

static VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT *data, void *user)
{
    (void)severity; (void)type; (void)user;
    fprintf(stderr, "VK: %s\n", data->pMessage);
    return VK_FALSE;
}

static VkShaderModule create_shader(wubumm_vk_ctx_t *ctx, const void *data, size_t size){
    VkShaderModuleCreateInfo info = {0};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = size;
    /* SPIR-V data must be 4-byte aligned */
    info.pCode = (const uint32_t*)data;
    VkShaderModule mod;
    if (vkCreateShaderModule(ctx->device, &info, NULL, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
    return mod;
}

/* ---- Create / Destroy ---- */

wubumm_vk_ctx_t *wubumm_vk_create(void){
    wubumm_vk_ctx_t *ctx = (wubumm_vk_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    /* Instance */
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "WuBuMM";
    app.apiVersion = VK_API_VERSION_1_2;

    const char *layers[] = {"VK_LAYER_KHRONOS_validation"};
    VkInstanceCreateInfo inst_info = {0};
    inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_info.pApplicationInfo = &app;
    /* Uncomment for validation: inst_info.enabledLayerCount = 1; inst_info.ppEnabledLayerNames = layers; */
    if (vkCreateInstance(&inst_info, NULL, &ctx->instance) != VK_SUCCESS){
        fprintf(stderr, "VK: failed to create instance\n"); free(ctx); return NULL;
    }

    /* Physical device: pick the first discrete GPU */
    uint32_t nphys = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &nphys, NULL);
    if (nphys == 0){ fprintf(stderr, "VK: no devices\n"); vkDestroyInstance(ctx->instance, NULL); free(ctx); return NULL; }
    VkPhysicalDevice phys[8];
    vkEnumeratePhysicalDevices(ctx->instance, &nphys, phys);
    ctx->physical = phys[0];  /* TODO: pick discrete GPU */
    vkGetPhysicalDeviceProperties(ctx->physical, &(VkPhysicalDeviceProperties){0});
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx->physical, &props);
    strncpy(ctx->device_name, props.deviceName, sizeof(ctx->device_name)-1);
    fprintf(stderr, "VK: device = %s\n", ctx->device_name);

    /* Find compute queue family */
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &nqf, NULL);
    VkQueueFamilyProperties qf[32];
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &nqf, qf);
    ctx->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++){
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT){ ctx->queue_family = i; break; }
    }
    if (ctx->queue_family == UINT32_MAX){
        fprintf(stderr, "VK: no compute queue\n"); vkDestroyInstance(ctx->instance, NULL); free(ctx); return NULL;
    }

    /* Device */
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qinfo = {0};
    qinfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qinfo.queueFamilyIndex = ctx->queue_family;
    qinfo.queueCount = 1;
    qinfo.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dev_info = {0};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &qinfo;
    if (vkCreateDevice(ctx->physical, &dev_info, NULL, &ctx->device) != VK_SUCCESS){
        fprintf(stderr, "VK: failed to create device\n"); vkDestroyInstance(ctx->instance, NULL); free(ctx); return NULL;
    }
    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);

    /* Command pool */
    VkCommandPoolCreateInfo cp_info = {0};
    cp_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_info.queueFamilyIndex = ctx->queue_family;
    cp_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(ctx->device, &cp_info, NULL, &ctx->cmd_pool) != VK_SUCCESS){
        fprintf(stderr, "VK: failed to create command pool\n"); goto fail;
    }

    /* Descriptor set layout: 3 storage buffers */
    VkDescriptorSetLayoutBinding bindings[3] = {0};
    for (int i = 0; i < 3; i++){
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sl_info = {0};
    sl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sl_info.bindingCount = 3;
    sl_info.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &sl_info, NULL, &ctx->set_layout) != VK_SUCCESS){
        fprintf(stderr, "VK: failed to create descriptor set layout\n"); goto fail;
    }

    /* Descriptor pool */
    VkDescriptorPoolSize ps = {0};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 16;
    VkDescriptorPoolCreateInfo dp_info = {0};
    dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_info.poolSizeCount = 1;
    dp_info.pPoolSizes = &ps;
    dp_info.maxSets = 16;
    if (vkCreateDescriptorPool(ctx->device, &dp_info, NULL, &ctx->desc_pool) != VK_SUCCESS){
        fprintf(stderr, "VK: failed to create descriptor pool\n"); goto fail;
    }

    /* Pipeline layout */
    VkPipelineLayoutCreateInfo pl_info = {0};
    pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_info.setLayoutCount = 1;
    pl_info.pSetLayouts = &ctx->set_layout;
    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(uint32_t) * 6;  /* M, N, K, padding */
    pl_info.pushConstantRangeCount = 1;
    pl_info.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(ctx->device, &pl_info, NULL, &ctx->gemm_layout) != VK_SUCCESS){
        fprintf(stderr, "VK: failed to create pipeline layout\n"); goto fail;
    }

    /* Create shader modules and compute pipelines */
    {
        VkShaderModule gemm_mod = create_shader(ctx, gemm_shader, gemm_shader_size);
        VkShaderModule gemv_mod = create_shader(ctx, gemv_shader, gemv_shader_size);
        if (!gemm_mod || !gemv_mod){
            fprintf(stderr, "VK: failed to create shader modules\n"); goto fail;
        }

        VkComputePipelineCreateInfo cp_info = {0};
        cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_info.layout = ctx->gemm_layout;
        cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_info.stage.module = gemm_mod;
        cp_info.stage.pName = "main";
        if (vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cp_info, NULL, &ctx->gemm_pipeline) != VK_SUCCESS){
            fprintf(stderr, "VK: failed to create GEMM pipeline\n"); goto fail;
        }

        /* Gemv uses the same layout (3 storage buffers + push constants) */
        cp_info.stage.module = gemv_mod;
        cp_info.stage.pName = "main";
        if (vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cp_info, NULL, &ctx->gemv_pipeline) != VK_SUCCESS){
            fprintf(stderr, "VK: failed to create GEMV pipeline\n"); goto fail;
        }
        
        /* Dequantize pipeline (INT8 + scale -> FP32) */
        VkShaderModule dequant_mod = create_shader(ctx, h3_dequant_shader, h3_dequant_shader_size);
        if (!dequant_mod) { fprintf(stderr, "VK: failed to create dequant shader\n"); goto fail; }
        cp_info.stage.module = dequant_mod;
        cp_info.stage.pName = "main";
        if (vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cp_info, NULL, &ctx->dequant_pipeline) != VK_SUCCESS){
            fprintf(stderr, "VK: failed to create dequant pipeline\n"); goto fail;
        }
        vkDestroyShaderModule(ctx->device, dequant_mod, NULL);

        /* Shader modules can be destroyed after pipeline creation */
        vkDestroyShaderModule(ctx->device, gemm_mod, NULL);
        vkDestroyShaderModule(ctx->device, gemv_mod, NULL);
    }
    fprintf(stderr, "VK: context created OK\n");
    return ctx;
fail:
    wubumm_vk_destroy(ctx);
    return NULL;
}

void wubumm_vk_destroy(wubumm_vk_ctx_t *ctx){
    if (!ctx) return;
    if (ctx->device){
        vkDeviceWaitIdle(ctx->device);
        if (ctx->gemm_pipeline) vkDestroyPipeline(ctx->device, ctx->gemm_pipeline, NULL);
        if (ctx->gemv_pipeline) vkDestroyPipeline(ctx->device, ctx->gemv_pipeline, NULL);
        if (ctx->dequant_pipeline) vkDestroyPipeline(ctx->device, ctx->dequant_pipeline, NULL);
        if (ctx->gemm_layout) vkDestroyPipelineLayout(ctx->device, ctx->gemm_layout, NULL);
        if (ctx->set_layout) vkDestroyDescriptorSetLayout(ctx->device, ctx->set_layout, NULL);
        if (ctx->desc_pool) vkDestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        if (ctx->cmd_pool) vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}

/* ---- Buffers ---- */

static uint32_t find_memory_type(wubumm_vk_ctx_t *ctx, uint32_t bits, VkMemoryPropertyFlags props){
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; i++){
        if ((bits & (1u<<i)) && (mem.memoryTypes[i].propertyFlags & props) == props)
            return i;
    }
    return 0;
}

wubumm_vk_buf_t *wubumm_vk_buf_create(wubumm_vk_ctx_t *ctx, size_t size, int host_visible){
    if (!ctx) return NULL;
    wubumm_vk_buf_t *buf = (wubumm_vk_buf_t*)calloc(1, sizeof(*buf));
    if (!buf) return NULL;
    buf->size = size;

    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bi, NULL, &buf->buffer) != VK_SUCCESS){ free(buf); return NULL; }

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, buf->buffer, &mr);

    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    VkMemoryPropertyFlags props = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (host_visible) props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    ai.memoryTypeIndex = find_memory_type(ctx, mr.memoryTypeBits, props);
    if (vkAllocateMemory(ctx->device, &ai, NULL, &buf->memory) != VK_SUCCESS){
        vkDestroyBuffer(ctx->device, buf->buffer, NULL); free(buf); return NULL;
    }
    vkBindBufferMemory(ctx->device, buf->buffer, buf->memory, 0);

    if (host_visible){
        vkMapMemory(ctx->device, buf->memory, 0, size, 0, &buf->mapped);
    }
    return buf;
}

void wubumm_vk_buf_upload(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size){
    if (!ctx || !buf || !data) return;
    if (buf->mapped){ memcpy(buf->mapped, data, size); return; }
    /* Staging buffer path */
    wubumm_vk_buf_t *stg = wubumm_vk_buf_create(ctx, size, 1);
    if (!stg) return;
    memcpy(stg->mapped, data, size);

    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx->cmd_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &ai, &cmd);

    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy copy = {0}; copy.size = size;
    vkCmdCopyBuffer(cmd, stg->buffer, buf->buffer, 1, &copy);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    wubumm_vk_buf_destroy(ctx, stg);
}

void wubumm_vk_buf_download(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, void *data, size_t size){
    if (!ctx || !buf || !data) return;
    if (buf->mapped){ memcpy(data, buf->mapped, size); return; }
    /* Staging buffer path */
    wubumm_vk_buf_t *stg = wubumm_vk_buf_create(ctx, size, 1);
    if (!stg) return;

    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx->cmd_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy copy = {0}; copy.size = size;
    vkCmdCopyBuffer(cmd, buf->buffer, stg->buffer, 1, &copy);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    memcpy(data, stg->mapped, size);
    wubumm_vk_buf_destroy(ctx, stg);
}

void wubumm_vk_buf_destroy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf){
    if (!ctx || !buf) return;
    if (buf->buffer) vkDestroyBuffer(ctx->device, buf->buffer, NULL);
    if (buf->memory) vkFreeMemory(ctx->device, buf->memory, NULL);
    free(buf);
}

void wubumm_vk_wait(wubumm_vk_ctx_t *ctx){
    if (ctx && ctx->device) vkDeviceWaitIdle(ctx->device);
}

const char *wubumm_vk_device_name(wubumm_vk_ctx_t *ctx){
    return ctx ? ctx->device_name : "none";
}

/* ---- GEMM dispatch ---- */

int wubumm_vk_gemm(wubumm_vk_ctx_t *ctx,
                   wubumm_vk_buf_t *a_buf, wubumm_vk_buf_t *b_buf, wubumm_vk_buf_t *c_buf,
                   int M, int N, int K){
    if (!ctx || !a_buf || !b_buf || !c_buf) return -1;
    if (!ctx->gemm_pipeline){
        fprintf(stderr, "VK: no GEMM pipeline (shaders not compiled)\n");
        return -1;
    }

    /* Allocate descriptor set */
    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = ctx->desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &ctx->set_layout;
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(ctx->device, &ai, &ds) != VK_SUCCESS) return -1;

    /* Write buffers */
    VkDescriptorBufferInfo bi[3];
    VkWriteDescriptorSet wr[3];
    memset(bi, 0, sizeof(bi));
    memset(wr, 0, sizeof(wr));
    bi[0].buffer = a_buf->buffer; bi[0].range = VK_WHOLE_SIZE;
    bi[1].buffer = b_buf->buffer; bi[1].range = VK_WHOLE_SIZE;
    bi[2].buffer = c_buf->buffer; bi[2].range = VK_WHOLE_SIZE;
    for (int i = 0; i < 3; i++){
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx->device, 3, wr, 0, NULL);

    /* Dispatch */
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->cmd_pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);

    VkCommandBufferBeginInfo cbi = {0};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbi);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_layout, 0, 1, &ds, 0, NULL);
    uint32_t push[6] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0, 0, 0};
    vkCmdPushConstants(cmd, ctx->gemm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
    /* Dispatch — must tile the M and N (output) dims; the shader contracts
       over K internally. Matches production wubumm_gpu_gemm_dev tiling. */
    uint32_t gx = (M + 7) / 8;
    uint32_t gy = (N + 7) / 8;
    vkCmdDispatch(cmd, gx, gy, 1);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    return 0;
}

int wubumm_vk_gemv(wubumm_vk_ctx_t *ctx,
                   wubumm_vk_buf_t *w_buf, wubumm_vk_buf_t *x_buf, wubumm_vk_buf_t *y_buf,
                   int M, int K){
    if (!ctx || !w_buf || !x_buf || !y_buf) return -1;
    if (!ctx->gemv_pipeline){ fprintf(stderr, "VK: no GEMV pipeline\n"); return -1; }

    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = ctx->desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &ctx->set_layout;
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(ctx->device, &ai, &ds) != VK_SUCCESS) return -1;

    VkDescriptorBufferInfo bi[3];
    VkWriteDescriptorSet wr[3];
    memset(bi, 0, sizeof(bi)); memset(wr, 0, sizeof(wr));
    bi[0].buffer = w_buf->buffer; bi[0].range = VK_WHOLE_SIZE;
    bi[1].buffer = x_buf->buffer; bi[1].range = VK_WHOLE_SIZE;
    bi[2].buffer = y_buf->buffer; bi[2].range = VK_WHOLE_SIZE;
    for (int i = 0; i < 3; i++){
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds; wr[i].dstBinding = i;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx->device, 3, wr, 0, NULL);

    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->cmd_pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);
    VkCommandBufferBeginInfo cbi = {0};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbi);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemv_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_layout, 0, 1, &ds, 0, NULL);
    uint32_t push[4] = {(uint32_t)M, (uint32_t)K, 0, 0};
    vkCmdPushConstants(cmd, ctx->gemm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
    uint32_t gx = (M + 255) / 256;
    vkCmdDispatch(cmd, gx, 1, 1);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    return 0;
}

/* Batched GEMM: record N GEMMs into one command buffer, submit once, wait once. */
int wubumm_vk_gemm_batch(wubumm_vk_ctx_t *ctx, const wubumm_vk_gemm_op_t *ops, int n_ops) {
    if (!ctx || !ops || n_ops <= 0) return -1;
    if (!ctx->gemm_pipeline) return -1;
    
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->cmd_pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    if (vkAllocateCommandBuffers(ctx->device, &cai, &cmd) != VK_SUCCESS) return -1;
    
    VkCommandBufferBeginInfo cbi = {0};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbi);
    
    VkDescriptorSet ds_list[64];
    if (n_ops > 64) n_ops = 64;
    
    for (int i = 0; i < n_ops; i++) {
        VkDescriptorSetAllocateInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = ctx->desc_pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &ctx->set_layout;
        if (vkAllocateDescriptorSets(ctx->device, &ai, &ds_list[i]) != VK_SUCCESS) {
            vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd); return -1;
        }
        VkDescriptorBufferInfo bi[3]; VkWriteDescriptorSet wr[3];
        memset(bi, 0, sizeof(bi)); memset(wr, 0, sizeof(wr));
        bi[0].buffer = ops[i].a->buffer; bi[0].range = VK_WHOLE_SIZE;
        bi[1].buffer = ops[i].b->buffer; bi[1].range = VK_WHOLE_SIZE;
        bi[2].buffer = ops[i].c->buffer; bi[2].range = VK_WHOLE_SIZE;
        for (int j = 0; j < 3; j++) {
            wr[j].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[j].dstSet = ds_list[i]; wr[j].dstBinding = j; wr[j].descriptorCount = 1;
            wr[j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[j].pBufferInfo = &bi[j];
        }
        vkUpdateDescriptorSets(ctx->device, 3, wr, 0, NULL);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_layout, 0, 1, &ds_list[i], 0, NULL);
        uint32_t push[8] = {(uint32_t)ops[i].M, (uint32_t)ops[i].N, (uint32_t)ops[i].K, 0, 0, 0, 0, 0};
        vkCmdPushConstants(cmd, ctx->gemm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
        uint32_t gx = (ops[i].K + 7) / 8, gy = (ops[i].M + 7) / 8;
        vkCmdDispatch(cmd, gx, gy, 1);
        VkMemoryBarrier mb = {0};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    for (int i = 0; i < n_ops; i++) vkFreeDescriptorSets(ctx->device, ctx->desc_pool, 1, &ds_list[i]);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    return 0;
}

/* Dequantize INT8 -> FP32 on GPU */
int wubumm_vk_dequant(wubumm_vk_ctx_t *ctx,
                       wubumm_vk_buf_t *data_i8, wubumm_vk_buf_t *scales,
                       wubumm_vk_buf_t *data_fp32,
                       int rows, int cols) {
    if (!ctx || !data_i8 || !scales || !data_fp32) return -1;
    if (!ctx->dequant_pipeline) return -1;
    size_t n = (size_t)rows * cols;
    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = ctx->desc_pool; ai.descriptorSetCount = 1;
    ai.pSetLayouts = &ctx->set_layout;
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(ctx->device, &ai, &ds) != VK_SUCCESS) return -1;
    VkDescriptorBufferInfo bi[3]; VkWriteDescriptorSet wr[3];
    memset(bi, 0, sizeof(bi)); memset(wr, 0, sizeof(wr));
    bi[0].buffer = data_i8->buffer; bi[0].range = VK_WHOLE_SIZE;
    bi[1].buffer = scales->buffer; bi[1].range = VK_WHOLE_SIZE;
    bi[2].buffer = data_fp32->buffer; bi[2].range = VK_WHOLE_SIZE;
    for (int i = 0; i < 3; i++) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds; wr[i].dstBinding = i; wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx->device, 3, wr, 0, NULL);
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->cmd_pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);
    VkCommandBufferBeginInfo cbi = {0};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbi);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->dequant_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_layout, 0, 1, &ds, 0, NULL);
    uint32_t push[4] = {(uint32_t)n, (uint32_t)cols, 0, 0};
    vkCmdPushConstants(cmd, ctx->gemm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
    uint32_t gx = ((uint32_t)n + 255) / 256;
    vkCmdDispatch(cmd, gx, 1, 1);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    vkFreeDescriptorSets(ctx->device, ctx->desc_pool, 1, &ds);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    return 0;
}

void wubumm_vk_buf_upload_fast(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *stg,
                                wubumm_vk_buf_t *dst, const void *data, size_t size) {
    if (!ctx || !stg || !dst || !data || size == 0 || size > stg->size) return;
    memcpy(stg->mapped, data, size);
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx->cmd_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy copy = {0}; copy.size = size;
    vkCmdCopyBuffer(cmd, stg->buffer, dst->buffer, 1, &copy);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
}

void wubumm_vk_wait_fence(wubumm_vk_ctx_t *ctx, VkFence fence) {
    if (!ctx || fence == VK_NULL_HANDLE) return;
    vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, UINT64_MAX);
    vkDestroyFence(ctx->device, fence, NULL);
}

/* Batch upload: copy multiple CPU buffers to GPU in a single command buffer */
void wubumm_vk_batch_upload(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *stg,
                             const void **srcs, wubumm_vk_buf_t **dsts, size_t *sizes, int n) {
    if (!ctx || n == 0) return;
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx->cmd_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    size_t stg_offset = 0;
    for (int i = 0; i < n; i++) {
        if (sizes[i] == 0) continue;
        memcpy((char*)stg->mapped + stg_offset, srcs[i], sizes[i]);
        VkBufferCopy copy = {0};
        copy.srcOffset = stg_offset;
        copy.size = sizes[i];
        vkCmdCopyBuffer(cmd, stg->buffer, dsts[i]->buffer, 1, &copy);
        stg_offset += sizes[i];
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
}

/* Batch dequantize: N INT8→FP32 dequantizes in a single command buffer */
void wubumm_vk_batch_dequant(wubumm_vk_ctx_t *ctx,
                              wubumm_vk_buf_t **i8_bufs, wubumm_vk_buf_t **scale_bufs,
                              wubumm_vk_buf_t **fp32_bufs, int *rows, int *cols, int n) {
    if (!ctx || n == 0) return;
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx->cmd_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkDescriptorSet ds_list[64];
    for (int d = 0; d < n; d++) {
        size_t num = (size_t)rows[d] * cols[d];
        VkDescriptorSetAllocateInfo dai = {0};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = ctx->desc_pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &ctx->set_layout;
        if (vkAllocateDescriptorSets(ctx->device, &dai, &ds_list[d]) != VK_SUCCESS) continue;
        VkDescriptorBufferInfo bi2[3]; VkWriteDescriptorSet wr[3];
        memset(bi2, 0, sizeof(bi2)); memset(wr, 0, sizeof(wr));
        bi2[0].buffer = i8_bufs[d]->buffer; bi2[0].range = VK_WHOLE_SIZE;
        bi2[1].buffer = scale_bufs[d]->buffer; bi2[1].range = VK_WHOLE_SIZE;
        bi2[2].buffer = fp32_bufs[d]->buffer; bi2[2].range = VK_WHOLE_SIZE;
        for (int j = 0; j < 3; j++) {
            wr[j].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[j].dstSet = ds_list[d]; wr[j].dstBinding = j; wr[j].descriptorCount = 1;
            wr[j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[j].pBufferInfo = &bi2[j];
        }
        vkUpdateDescriptorSets(ctx->device, 3, wr, 0, NULL);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->dequant_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_layout, 0, 1, &ds_list[d], 0, NULL);
        uint32_t push[4] = {(uint32_t)num, (uint32_t)cols[d], 0, 0};
        vkCmdPushConstants(cmd, ctx->gemm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
        uint32_t gx = ((uint32_t)num + 255) / 256;
        vkCmdDispatch(cmd, gx, 1, 1);
        VkMemoryBarrier mb = {0};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    for (int d = 0; d < n; d++) vkFreeDescriptorSets(ctx->device, ctx->desc_pool, 1, &ds_list[d]);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
}


/* === ASYNC VARIANTS (submit without wait, return fence) === */

VkFence wubumm_vk_batch_upload_async(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *stg,
                                      const void **srcs, wubumm_vk_buf_t **dsts,
                                      size_t *sizes, int n) {
    if (!ctx || n == 0) return VK_NULL_HANDLE;
    VkFence fence;
    VkFenceCreateInfo fi = {0}; fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(ctx->device, &fi, NULL, &fence);
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->cmd_pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    size_t stg_offset = 0;
    for (int i = 0; i < n; i++) {
        if (sizes[i] == 0) continue;
        memcpy((char*)stg->mapped + stg_offset, srcs[i], sizes[i]);
        VkBufferCopy copy = {0};
        copy.srcOffset = stg_offset;
        copy.size = sizes[i];
        vkCmdCopyBuffer(cmd, stg->buffer, dsts[i]->buffer, 1, &copy);
        stg_offset += sizes[i];
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, fence);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    return fence;
}

VkFence wubumm_vk_batch_dequant_async(wubumm_vk_ctx_t *ctx,
        wubumm_vk_buf_t **i8_bufs, wubumm_vk_buf_t **scale_bufs,
        wubumm_vk_buf_t **fp32_bufs, int *rows, int *cols, int n) {
    if (!ctx || n == 0) return VK_NULL_HANDLE;
    VkFence fence;
    VkFenceCreateInfo fi = {0}; fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(ctx->device, &fi, NULL, &fence);
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->cmd_pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    for (int d = 0; d < n; d++) {
        size_t num = (size_t)rows[d] * cols[d];
        VkDescriptorSetAllocateInfo dai = {0};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = ctx->desc_pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &ctx->set_layout;
        VkDescriptorSet ds;
        if (vkAllocateDescriptorSets(ctx->device, &dai, &ds) != VK_SUCCESS) continue;
        VkDescriptorBufferInfo b2[3]; VkWriteDescriptorSet wr[3];
        memset(b2, 0, sizeof(b2)); memset(wr, 0, sizeof(wr));
        b2[0].buffer = i8_bufs[d]->buffer; b2[0].range = VK_WHOLE_SIZE;
        b2[1].buffer = scale_bufs[d]->buffer; b2[1].range = VK_WHOLE_SIZE;
        b2[2].buffer = fp32_bufs[d]->buffer; b2[2].range = VK_WHOLE_SIZE;
        for (int j = 0; j < 3; j++) {
            wr[j].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[j].dstSet = ds; wr[j].dstBinding = j; wr[j].descriptorCount = 1;
            wr[j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[j].pBufferInfo = &b2[j];
        }
        vkUpdateDescriptorSets(ctx->device, 3, wr, 0, NULL);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->dequant_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_layout, 0, 1, &ds, 0, NULL);
        uint32_t push[4] = {(uint32_t)num, (uint32_t)cols[d], 0, 0};
        vkCmdPushConstants(cmd, ctx->gemm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
        uint32_t gx = ((uint32_t)num + 255) / 256;
        vkCmdDispatch(cmd, gx, 1, 1);
        VkMemoryBarrier mb = {0};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, fence);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    return fence;
}

VkFence wubumm_vk_gemm_batch_async(wubumm_vk_ctx_t *ctx, const wubumm_vk_gemm_op_t *ops, int n_ops) {
    if (!ctx || n_ops <= 0) return VK_NULL_HANDLE;
    VkFence fence;
    VkFenceCreateInfo fi = {0}; fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(ctx->device, &fi, NULL, &fence);
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->cmd_pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);
    VkCommandBufferBeginInfo cbi = {0};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbi);
    VkDescriptorSet ds_list[64];
    if (n_ops > 64) n_ops = 64;
    for (int i = 0; i < n_ops; i++) {
        VkDescriptorSetAllocateInfo dai = {0};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = ctx->desc_pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &ctx->set_layout;
        if (vkAllocateDescriptorSets(ctx->device, &dai, &ds_list[i]) != VK_SUCCESS) continue;
        VkDescriptorBufferInfo bi[3]; VkWriteDescriptorSet wr[3];
        memset(bi, 0, sizeof(bi)); memset(wr, 0, sizeof(wr));
        bi[0].buffer = ops[i].a->buffer; bi[0].range = VK_WHOLE_SIZE;
        bi[1].buffer = ops[i].b->buffer; bi[1].range = VK_WHOLE_SIZE;
        bi[2].buffer = ops[i].c->buffer; bi[2].range = VK_WHOLE_SIZE;
        for (int j = 0; j < 3; j++) {
            wr[j].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[j].dstSet = ds_list[i]; wr[j].dstBinding = j; wr[j].descriptorCount = 1;
            wr[j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[j].pBufferInfo = &bi[j];
        }
        vkUpdateDescriptorSets(ctx->device, 3, wr, 0, NULL);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemm_layout, 0, 1, &ds_list[i], 0, NULL);
        uint32_t push[8] = {(uint32_t)ops[i].M, (uint32_t)ops[i].N, (uint32_t)ops[i].K, 0, 0, 0, 0, 0};
        vkCmdPushConstants(cmd, ctx->gemm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
        uint32_t gx = (ops[i].K + 7) / 8, gy = (ops[i].M + 7) / 8;
        vkCmdDispatch(cmd, gx, gy, 1);
        VkMemoryBarrier mb = {0};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, fence);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    return fence;
}
