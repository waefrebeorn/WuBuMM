/*
 * wubumm_vk2.c — WuBuMM engine: Vulkan multi-pipeline compute engine.
 *
 * Extends wubumm_vk.c with support for all compute shaders needed by the
 * Music3 pipeline: GEMM, GEMV, Conv1D, ConvTranspose1D, RMSNorm, Softmax,
 * Snake, SiLU, ElementwiseMul, AddBias.
 *
 * Uses a generic pipeline registry: each shader gets a pipeline + layout,
 * and dispatch is done via wubumm_vk_dispatch(shader_id, buffers, push_constants).
 */
#include "wubumm_vk2.h"
#include "vulkan/gemm_shader.h"
#include "vulkan/gemv_shader.h"
#include "vulkan/conv1d_shader.h"
#include "vulkan/conv_transpose1d_shader.h"
#include "vulkan/rmsnorm_shader.h"
#include "vulkan/softmax_shader.h"
#include "vulkan/snake_shader.h"
#include "vulkan/silu_shader.h"
#include "vulkan/elementwise_mul_shader.h"
#include "vulkan/elementwise_add_shader.h"
#include "vulkan/layernorm_shader.h"
#include "vulkan/bf16_read_shader.h"
#include "vulkan/rotary_shader.h"
#include "vulkan/add_bias_shader.h"
#include "vulkan/attention_shader.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <vulkan/vulkan.h>

#define MAX_SHADERS 16
#define MAX_BUFFERS 4
#define PUSH_CONST_SIZE 16  /* 16 uint32s = 64 bytes */

struct wubumm_vk_ctx {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    VkDescriptorPool desc_pool;
    VkDescriptorPool batch_pool;  /* large pool for the batched recorder */
    
    /* Shader pipelines */
    struct {
        VkPipeline pipeline;
        VkPipelineLayout layout;
        VkDescriptorSetLayout set_layout;
        uint32_t num_buffers;
        uint32_t push_size;
    } shaders[MAX_SHADERS];
    int num_shaders;
    
    char device_name[256];
    wubumm_vk_buf_t *staging;  /* reusable host-visible staging buffer for uploads/downloads */
};

static VKAPI_ATTR VkBool32 VKAPI_CALL debug_cb(VkDebugUtilsMessageSeverityFlagBitsEXT sev,
    VkDebugUtilsMessageTypeFlagsEXT type, const VkDebugUtilsMessengerCallbackDataEXT *data, void *user) {
    (void)sev; (void)type; (void)user;
    fprintf(stderr, "VK: %s\n", data->pMessage);
    return VK_FALSE;
}

static VkShaderModule create_shader_mod(VkDevice dev, const void *data, size_t size) {
    VkShaderModuleCreateInfo info = {0};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = size;
    info.pCode = (const uint32_t*)data;
    VkShaderModule mod;
    if (vkCreateShaderModule(dev, &info, NULL, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
    return mod;
}

static uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(phys, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; i++)
        if ((bits & (1u<<i)) && (mem.memoryTypes[i].propertyFlags & props) == props)
            return i;
    return 0;
}

/* ---- Buffer management ---- */

wubumm_vk_buf_t *wubumm_vk_buf_create(wubumm_vk_ctx_t *ctx, size_t size, int host_visible) {
    if (!ctx) return NULL;
    wubumm_vk_buf_t *buf = (wubumm_vk_buf_t*)calloc(1, sizeof(*buf));
    if (!buf) return NULL;
    buf->size = size;
    buf->offset = 0;
    buf->arena_cursor = 0;
    buf->is_arena = 0;
    
    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bi, NULL, &buf->buffer) != VK_SUCCESS) { free(buf); return NULL; }
    
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, buf->buffer, &mr);
    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    VkMemoryPropertyFlags props = host_visible
        ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits, props);
    /* If device-local alloc fails (small DEVICE_LOCAL heap on this GPU), retry as
     * host-visible. Allocate exactly once. */
    if (vkAllocateMemory(ctx->device, &ai, NULL, &buf->memory) != VK_SUCCESS) {
        if (!host_visible) {
            props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits, props);
            if (vkAllocateMemory(ctx->device, &ai, NULL, &buf->memory) != VK_SUCCESS) {
                vkDestroyBuffer(ctx->device, buf->buffer, NULL); free(buf); return NULL;
            }
            host_visible = 1;
        } else {
            vkDestroyBuffer(ctx->device, buf->buffer, NULL); free(buf); return NULL;
        }
    }
    vkBindBufferMemory(ctx->device, buf->buffer, buf->memory, 0);
    if (host_visible) {
        VkResult mr = vkMapMemory(ctx->device, buf->memory, 0, size, 0, &buf->mapped);
        if (mr != VK_SUCCESS || !buf->mapped) {
            fprintf(stderr, "VK-MAP-FAIL size=%zu type=%u mr=%d\n", size, ai.memoryTypeIndex, (int)mr);
            vkDestroyBuffer(ctx->device, buf->buffer, NULL);
            vkFreeMemory(ctx->device, buf->memory, NULL);
            free(buf);
            return NULL;
        }
    }
    return buf;
}

void wubumm_vk_buf_upload(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size) {
    if (!ctx || !buf || !data) return;
    if (buf->mapped) { memcpy((char*)buf->mapped + buf->offset, data, size); return; }

    /* Reusable host-visible staging buffer, grown on demand, copied in <=16MB
     * chunks so we never request a giant contiguous host-visible allocation
     * (which can fail/undersize on some GPUs' coherent heaps). */
    const size_t CHUNK = 16 * 1024 * 1024;
    if (!ctx->staging || ctx->staging->size < CHUNK) {
        if (ctx->staging) wubumm_vk_buf_destroy(ctx, ctx->staging);
        ctx->staging = wubumm_vk_buf_create(ctx, CHUNK, 1);
        if (!ctx->staging) { fprintf(stderr, "VK-UPLOAD-NOSTG\n"); return; }
    }
    wubumm_vk_buf_t *stg = ctx->staging;
    size_t done = 0;
    while (done < size) {
        size_t n = size - done; if (n > CHUNK) n = CHUNK;
        memcpy(stg->mapped, (const char*)data + done, n);
        VkCommandBufferAllocateInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = ctx->cmd_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cmd;
        vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
        VkCommandBufferBeginInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy copy = {0};
        copy.srcOffset = 0; copy.dstOffset = buf->offset + done; copy.size = n;
        vkCmdCopyBuffer(cmd, stg->buffer, buf->buffer, 1, &copy);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx->queue);
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        done += n;
    }
}

void wubumm_vk_buf_download(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, void *data, size_t size) {
    if (!ctx || !buf || !data) return;
    if (buf->mapped) { memcpy(data, (char*)buf->mapped + buf->offset, size); return; }
    const size_t CHUNK = 16 * 1024 * 1024;
    if (!ctx->staging || ctx->staging->size < CHUNK) {
        if (ctx->staging) wubumm_vk_buf_destroy(ctx, ctx->staging);
        ctx->staging = wubumm_vk_buf_create(ctx, CHUNK, 1);
        if (!ctx->staging) { fprintf(stderr, "VK-DOWNLOAD-NOSTG\n"); return; }
    }
    wubumm_vk_buf_t *stg = ctx->staging;
    size_t done = 0;
    while (done < size) {
        size_t n = size - done; if (n > CHUNK) n = CHUNK;
        VkCommandBufferAllocateInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = ctx->cmd_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cmd;
        vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
        VkCommandBufferBeginInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy copy = {0};
        copy.srcOffset = buf->offset + done; copy.dstOffset = 0; copy.size = n;
        vkCmdCopyBuffer(cmd, buf->buffer, stg->buffer, 1, &copy);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx->queue);
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        memcpy((char*)data + done, stg->mapped, n);
        done += n;
    }
}

void wubumm_vk_buf_destroy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf) {
    if (!ctx || !buf) return;
    if (buf->buffer) vkDestroyBuffer(ctx->device, buf->buffer, NULL);
    if (buf->memory) vkFreeMemory(ctx->device, buf->memory, NULL);
    free(buf);
}

/* ---- Context ---- */

static int register_shader(wubumm_vk_ctx_t *ctx, const void *spirv, size_t spirv_size,
                           uint32_t num_buffers, uint32_t push_size) {
    int id = ctx->num_shaders;
    if (id >= MAX_SHADERS) return -1;
    
    fprintf(stderr, "VK: registering shader %d (size %zu, buffers %u)...\n", id, spirv_size, num_buffers);
    VkShaderModule mod = create_shader_mod(ctx->device, spirv, spirv_size);
    if (!mod) { fprintf(stderr, "VK: shader %d FAILED to create module\n", id); return -1; }
    fprintf(stderr, "VK: shader %d module OK\n", id);
    
    /* Descriptor set layout with num_buffers bindings */
    VkDescriptorSetLayoutBinding bindings[MAX_BUFFERS] = {0};
    for (uint32_t i = 0; i < num_buffers; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sl_info = {0};
    sl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sl_info.bindingCount = num_buffers;
    sl_info.pBindings = bindings;
    VkDescriptorSetLayout dsl;
    if (vkCreateDescriptorSetLayout(ctx->device, &sl_info, NULL, &dsl) != VK_SUCCESS) {
        fprintf(stderr, "VK: shader %d FAILED descriptor set layout\n", id);
        vkDestroyShaderModule(ctx->device, mod, NULL);
        return -1;
    }
    fprintf(stderr, "VK: shader %d desc set layout OK\n", id);
    
    /* Pipeline layout */
    VkPipelineLayoutCreateInfo pl_info = {0};
    pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_info.setLayoutCount = 1;
    pl_info.pSetLayouts = &dsl;
    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_size * sizeof(uint32_t);
    pl_info.pushConstantRangeCount = 1;
    pl_info.pPushConstantRanges = &pcr;
    VkPipelineLayout layout;
    if (vkCreatePipelineLayout(ctx->device, &pl_info, NULL, &layout) != VK_SUCCESS) {
        fprintf(stderr, "VK: shader %d FAILED pipeline layout\n", id);
        vkDestroyDescriptorSetLayout(ctx->device, dsl, NULL);
        vkDestroyShaderModule(ctx->device, mod, NULL);
        return -1;
    }
    fprintf(stderr, "VK: shader %d pipeline layout OK\n", id);
    
    /* Compute pipeline */
    VkComputePipelineCreateInfo cp_info = {0};
    cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_info.layout = layout;
    cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_info.stage.module = mod;
    cp_info.stage.pName = "main";
    VkPipeline pipeline;
    if (vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cp_info, NULL, &pipeline) != VK_SUCCESS) {
        fprintf(stderr, "VK: shader %d FAILED pipeline creation\n", id);
        vkDestroyPipelineLayout(ctx->device, layout, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, dsl, NULL);
        vkDestroyShaderModule(ctx->device, mod, NULL);
        return -1;
    }
    fprintf(stderr, "VK: shader %d pipeline OK\n", id);
    
    vkDestroyShaderModule(ctx->device, mod, NULL);
    
    ctx->shaders[id].pipeline = pipeline;
    ctx->shaders[id].layout = layout;
    ctx->shaders[id].set_layout = dsl;
    ctx->shaders[id].num_buffers = num_buffers;
    ctx->shaders[id].push_size = push_size;
    ctx->num_shaders++;
    return id;
}

wubumm_vk_ctx_t *wubumm_vk2_create(void) {
    wubumm_vk_ctx_t *ctx = (wubumm_vk_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    
    /* Instance */
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "WuBuMM";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo inst_info = {0};
    inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_info.pApplicationInfo = &app;
    if (vkCreateInstance(&inst_info, NULL, &ctx->instance) != VK_SUCCESS) {
        fprintf(stderr, "VK: failed to create instance\n"); free(ctx); return NULL;
    }
    
    /* Physical device */
    uint32_t nphys = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &nphys, NULL);
    if (nphys == 0) { fprintf(stderr, "VK: no devices\n"); goto fail; }
    VkPhysicalDevice phys[8];
    vkEnumeratePhysicalDevices(ctx->instance, &nphys, phys);
    ctx->physical = phys[0];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx->physical, &props);
    strncpy(ctx->device_name, props.deviceName, sizeof(ctx->device_name)-1);
    fprintf(stderr, "VK: device = %s\n", ctx->device_name);
    
    /* Compute queue */
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &nqf, NULL);
    VkQueueFamilyProperties qf[32];
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &nqf, qf);
    ctx->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx->queue_family = i; break; }
    }
    if (ctx->queue_family == UINT32_MAX) { fprintf(stderr, "VK: no compute queue\n"); goto fail; }
    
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
    if (vkCreateDevice(ctx->physical, &dev_info, NULL, &ctx->device) != VK_SUCCESS) {
        fprintf(stderr, "VK: failed to create device\n"); goto fail;
    }
    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);
    
    /* Command pool */
    VkCommandPoolCreateInfo cp_info = {0};
    cp_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_info.queueFamilyIndex = ctx->queue_family;
    cp_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(ctx->device, &cp_info, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        fprintf(stderr, "VK: failed to create command pool\n"); goto fail;
    }
    
    /* Descriptor pool */
    VkDescriptorPoolSize ps = {0};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 64;
    VkDescriptorPoolCreateInfo dp_info = {0};
    dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_info.poolSizeCount = 1;
    dp_info.pPoolSizes = &ps;
    dp_info.maxSets = 64;
    dp_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    if (vkCreateDescriptorPool(ctx->device, &dp_info, NULL, &ctx->desc_pool) != VK_SUCCESS) {
        fprintf(stderr, "VK: failed to create descriptor pool\n"); goto fail;
    }

    /* Batch descriptor pool: large, frees sets explicitly after each submit */
    {
        VkDescriptorPoolSize bps = {0};
        bps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bps.descriptorCount = 8192 * 4;
        VkDescriptorPoolCreateInfo bdp = {0};
        bdp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        bdp.poolSizeCount = 1; bdp.pPoolSizes = &bps;
        bdp.maxSets = 8192;
        bdp.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        if (vkCreateDescriptorPool(ctx->device, &bdp, NULL, &ctx->batch_pool) != VK_SUCCESS) {
            fprintf(stderr, "VK: failed to create batch descriptor pool\n"); goto fail;
        }
    }
    
    /* Register all shaders */
    /* GEMM: C[M,K] = A[M,N] * B[N,K], push = {M,N,K,0,0,0} (6 uint32s) */
    register_shader(ctx, gemm_shader, gemm_shader_size, 3, 6);
    /* GEMV: y[M] = W[M,K] * x[K], push = {M,K,0,0} (4 uint32s) */
    register_shader(ctx, gemv_shader, gemv_shader_size, 3, 4);
    /* Conv1D: Y[out_ch,T] = conv1d(X[in_ch,T], W[out_ch,in_ch,k], Bias[out_ch]), push = {out_ch,in_ch,T,k_size,pad,stride} */
    register_shader(ctx, conv1d_shader, conv1d_shader_size, 4, 6);
    /* ConvTranspose1D */
    register_shader(ctx, conv_transpose1d_shader, conv_transpose1d_shader_size, 4, 6);
    /* RMSNorm: Y = X * Weight / RMS(X), push = {D, eps, num_rows} */
    register_shader(ctx, rmsnorm_shader, rmsnorm_shader_size, 3, 3);
    /* Softmax: push = {L, num_rows} */
    register_shader(ctx, softmax_shader, softmax_shader_size, 2, 2);
    /* Snake: push = {num_elements, 0, 0, 0} */
    register_shader(ctx, snake_shader, snake_shader_size, 3, 4);
    /* SiLU: push = {num_elements, 0, 0, 0} */
    register_shader(ctx, silu_shader, silu_shader_size, 2, 4);
    /* ElementwiseMul: push = {num_elements, 0, 0, 0} */
    register_shader(ctx, elementwise_mul_shader, elementwise_mul_shader_size, 3, 4);
    /* ElementwiseAdd: push = {num_elements, 0, 0, 0} */
    register_shader(ctx, elementwise_add_shader, elementwise_add_shader_size, 3, 4);
    /* LayerNorm: push = {D, eps, num_rows} (3 buffers: X, Weight, Bias, Y) */
    register_shader(ctx, layernorm_shader, layernorm_shader_size, 4, 3);
    /* BF16 read test: push = {n} */
    register_shader(ctx, bf16_read_shader, bf16_read_shader_size, 2, 4);
    /* Rotary: push = {len, heads, head_dim, rotary_dim} */
    register_shader(ctx, rotary_shader, rotary_shader_size, 1, 5);
    /* AddBias: push = {num_elements, channels, 0, 0} */
    register_shader(ctx, add_bias_shader, add_bias_shader_size, 3, 4);
    /* Attention: Q,K,V -> O, push = {len, heads, head_dim, *(uint32*)&scale} */
    register_shader(ctx, attention_shader, attention_shader_size, 4, 4);
    /* BF16 GEMM: C[M,K] = A[F32] * B[BF16], push = {M, N, K, pad} */
    #include "vulkan/gemm_bf16_shader.h"
    register_shader(ctx, gemm_bf16_shader, (size_t)gemm_bf16_shader_size, 3, 6);

    fprintf(stderr, "VK: %d shaders registered\n", ctx->num_shaders);
    return ctx;
    
fail:
    wubumm_vk2_destroy(ctx);
    return NULL;
}

void wubumm_vk2_destroy(wubumm_vk_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->device) {
        vkDeviceWaitIdle(ctx->device);
        for (int i = 0; i < ctx->num_shaders; i++) {
            if (ctx->shaders[i].pipeline) vkDestroyPipeline(ctx->device, ctx->shaders[i].pipeline, NULL);
            if (ctx->shaders[i].layout) vkDestroyPipelineLayout(ctx->device, ctx->shaders[i].layout, NULL);
            if (ctx->shaders[i].set_layout) vkDestroyDescriptorSetLayout(ctx->device, ctx->shaders[i].set_layout, NULL);
        }
        if (ctx->desc_pool) vkDestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        if (ctx->batch_pool) vkDestroyDescriptorPool(ctx->device, ctx->batch_pool, NULL);
        if (ctx->staging) wubumm_vk_buf_destroy(ctx, ctx->staging);
        if (ctx->cmd_pool) vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}

/* ---- Generic dispatch ---- */

int wubumm_vk_dispatch(wubumm_vk_ctx_t *ctx, int shader_id,
                       wubumm_vk_buf_t **buffers, int n_buffers,
                       const uint32_t *push_constants, uint32_t push_count,
                       uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!ctx || shader_id < 0 || shader_id >= ctx->num_shaders) return -1;
    
    VkPipeline pipeline = ctx->shaders[shader_id].pipeline;
    VkPipelineLayout layout = ctx->shaders[shader_id].layout;
    uint32_t num_bufs = ctx->shaders[shader_id].num_buffers;
    
    if (n_buffers < (int)num_bufs) return -1;
    
    /* Allocate descriptor set */
    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = ctx->desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &ctx->shaders[shader_id].set_layout;
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(ctx->device, &ai, &ds) != VK_SUCCESS) return -1;
    
    /* Write buffers */
    VkDescriptorBufferInfo bi[MAX_BUFFERS];
    VkWriteDescriptorSet wr[MAX_BUFFERS];
    memset(bi, 0, sizeof(bi));
    memset(wr, 0, sizeof(wr));
    for (uint32_t i = 0; i < num_bufs; i++) {
        bi[i].buffer = buffers[i]->buffer;
        bi[i].offset = buffers[i]->offset;
        bi[i].range = buffers[i]->size;
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx->device, num_bufs, wr, 0, NULL);
    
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
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, NULL);
    if (push_constants && push_count > 0) {
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_count * sizeof(uint32_t), push_constants);
    }
    vkCmdDispatch(cmd, gx, gy, gz);
    vkEndCommandBuffer(cmd);
    
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    vkFreeDescriptorSets(ctx->device, ctx->desc_pool, 1, &ds);
    
    return 0;
}

const char *wubumm_vk_device_name(wubumm_vk_ctx_t *ctx) {
    return ctx ? ctx->device_name : "none";
}

void wubumm_vk_wait(wubumm_vk_ctx_t *ctx) {
    if (ctx && ctx->device) vkDeviceWaitIdle(ctx->device);
}

/* ---- Shader IDs (must match register order) ---- */
#define VK_SHADER_GEMM 0
#define VK_SHADER_GEMV 1
#define VK_SHADER_CONV1D 2
#define VK_SHADER_CONV_TRANSPOSE1D 3
#define VK_SHADER_RMSNORM 4
#define VK_SHADER_SOFTMAX 5
#define VK_SHADER_SNAKE 6
#define VK_SHADER_SILU 7
#define VK_SHADER_ELEMENTWISE_MUL 8
#define VK_SHADER_ELEMENTWISE_ADD 9
#define VK_SHADER_LAYERNORM 10
#define VK_SHADER_BF16_READ 11
#define VK_SHADER_ROTARY 12
#define VK_SHADER_ADD_BIAS 13
#define VK_SHADER_ATTENTION 14
#define VK_SHADER_GEMM_BF16 15

/* ============================================================ */
/* Persistent arena pool — one real Vulkan allocation, sub-offset slices. */
/* ============================================================ */

wubumm_vk_buf_t *wubumm_vk_arena_create(wubumm_vk_ctx_t *ctx, size_t size, int host_visible) {
    wubumm_vk_buf_t *arena = wubumm_vk_buf_create(ctx, size, host_visible);
    if (!arena) return NULL;
    arena->is_arena = 1;
    arena->arena_cursor = 0;
    return arena;
}

/* Hand out [off, off+size) within the arena (offset-aligned). Returns a slice
 * that shares arena->buffer/->memory. Free slices via wubumm_vk_arena_slice_free();
 * free the arena via wubumm_vk_arena_destroy(). */
wubumm_vk_buf_t *wubumm_vk_arena_suballoc(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *arena,
                                          size_t size, size_t align) {
    (void)ctx;
    if (!arena || !arena->is_arena) return NULL;
    if (align < 1) align = 1;
    size_t off = (arena->arena_cursor + align - 1) & ~(align - 1);
    if (off + size > arena->size) return NULL;  /* arena full */
    arena->arena_cursor = off + size;
    wubumm_vk_buf_t *sub = (wubumm_vk_buf_t*)calloc(1, sizeof(*sub));
    if (!sub) return NULL;
    sub->buffer = arena->buffer;
    sub->memory = arena->memory;
    sub->mapped = arena->mapped ? (char*)arena->mapped + off : NULL;
    sub->size = size;
    sub->offset = off;
    sub->is_arena = 0;
    return sub;
}

void wubumm_vk_arena_slice_free(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *slice) {
    (void)ctx;
    if (!slice || slice->is_arena) return;
    free(slice);
}

void wubumm_vk_arena_reset(wubumm_vk_buf_t *arena) {
    if (arena && arena->is_arena) arena->arena_cursor = 0;
}

void wubumm_vk_arena_destroy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *arena) {
    wubumm_vk_buf_destroy(ctx, arena);  /* frees the single real allocation */
}

/* ============================================================ */
/* Batched dispatch recorder — one command buffer, one submit. */
/* ============================================================ */

struct wubumm_vk_batch {
    wubumm_vk_ctx_t *ctx;
    VkCommandBuffer cmd;
    int n, cap;
    int *shader_id;
    int *n_buffers;
    uint32_t (*push)[16];
    uint32_t *gx, *gy, *gz;
    VkDescriptorSet *ds_list;
};

wubumm_vk_batch_t *wubumm_vk_batch_begin(wubumm_vk_ctx_t *ctx) {
    wubumm_vk_batch_t *b = (wubumm_vk_batch_t*)calloc(1, sizeof(*b));
    if (!b) return NULL;
    b->ctx = ctx;
    b->cap = 512;
    b->shader_id = (int*)malloc(sizeof(int) * b->cap);
    b->n_buffers  = (int*)malloc(sizeof(int) * b->cap);
    b->push = (uint32_t(*)[16])malloc(sizeof(uint32_t[16]) * b->cap);
    b->gx = (uint32_t*)malloc(sizeof(uint32_t) * b->cap);
    b->gy = (uint32_t*)malloc(sizeof(uint32_t) * b->cap);
    b->gz = (uint32_t*)malloc(sizeof(uint32_t) * b->cap);
    b->ds_list = (VkDescriptorSet*)malloc(sizeof(VkDescriptorSet) * b->cap);
    if (!b->shader_id || !b->n_buffers || !b->push || !b->gx || !b->gy || !b->gz || !b->ds_list) {
        wubumm_vk_batch_abort(b); return NULL;
    }
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->cmd_pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(ctx->device, &cai, &b->cmd) != VK_SUCCESS) { wubumm_vk_batch_abort(b); return NULL; }
    VkCommandBufferBeginInfo cbi = {0};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(b->cmd, &cbi);
    return b;
}

void wubumm_vk_batch_add(wubumm_vk_batch_t *b, int shader_id,
                         wubumm_vk_buf_t **buffers, int n_buffers,
                         const uint32_t *push_constants, uint32_t push_count,
                         uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!b || b->n >= b->cap) return;
    wubumm_vk_ctx_t *ctx = b->ctx;
    int id = b->n;
    uint32_t num_bufs = ctx->shaders[shader_id].num_buffers;
    (void)n_buffers;

    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = ctx->desc_pool;   /* EXPERIMENT: use the known-good per-dispatch pool */
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &ctx->shaders[shader_id].set_layout;
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(ctx->device, &ai, &ds) != VK_SUCCESS) {
        fprintf(stderr, "BATCH: desc alloc FAIL (shader %d, n=%d)\n", shader_id, b->n);
        return;
    }
    b->ds_list[id] = ds;

    VkDescriptorBufferInfo bi[MAX_BUFFERS];
    VkWriteDescriptorSet wr[MAX_BUFFERS];
    memset(bi, 0, sizeof(bi)); memset(wr, 0, sizeof(wr));
    for (uint32_t i = 0; i < num_bufs; i++) {
        bi[i].buffer = buffers[i]->buffer;
        bi[i].offset = buffers[i]->offset;
        bi[i].range  = buffers[i]->size;
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds; wr[i].dstBinding = i; wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx->device, num_bufs, wr, 0, NULL);

    vkCmdBindPipeline(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->shaders[shader_id].pipeline);
    vkCmdBindDescriptorSets(b->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->shaders[shader_id].layout,
                            0, 1, &ds, 0, NULL);
    if (push_constants && push_count > 0)
        vkCmdPushConstants(b->cmd, ctx->shaders[shader_id].layout, VK_SHADER_STAGE_COMPUTE_BIT,
                            0, push_count * sizeof(uint32_t), push_constants);
    /* Dispatch, THEN a barrier so the NEXT add sees these writes. Canonical
     * Vulkan compute->compute recipe (docs.vulkan.org): srcStage=COMPUTE,
     * srcAccess=SHADER_WRITE, dstStage=COMPUTE, dstAccess=SHADER_READ.
     * NOTE: applied for the batched recorder, but the batched single-submit
     * path still races in THIS pipeline (stable maxdiff 57 vs 6e-5 per-dispatch).
     * Per-dispatch wubumm_vk_dispatch (submit+WaitIdle per call) is the only
     * bit-exact path shipped for gpu_block. Leave this barrier for a future
     * proper per-buffer barrier pass. */
    vkCmdDispatch(b->cmd, gx, gy, gz);
    VkMemoryBarrier mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(b->cmd,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, NULL, 0, NULL);

    b->shader_id[id] = shader_id;
    b->n_buffers[id]  = (int)num_bufs;
    b->gx[id] = gx; b->gy[id] = gy; b->gz[id] = gz;
    if (push_constants) memcpy(b->push[id], push_constants, push_count * sizeof(uint32_t));
    b->n++;
}

int wubumm_vk_batch_submit(wubumm_vk_batch_t *b) {
    if (!b) return -1;
    wubumm_vk_ctx_t *ctx = b->ctx;
    vkEndCommandBuffer(b->cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &b->cmd;
    vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx->queue);
    for (int i = 0; i < b->n; i++)
        vkFreeDescriptorSets(ctx->device, ctx->batch_pool, 1, &b->ds_list[i]);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &b->cmd);
    free(b->shader_id); free(b->n_buffers); free(b->push);
    free(b->gx); free(b->gy); free(b->gz); free(b->ds_list);
    free(b);
    return 0;
}

void wubumm_vk_batch_abort(wubumm_vk_batch_t *b) {
    if (!b) return;
    wubumm_vk_ctx_t *ctx = b->ctx;
    if (b->cmd && ctx && ctx->device)
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &b->cmd);
    free(b->shader_id); free(b->n_buffers); free(b->push);
    free(b->gx); free(b->gy); free(b->gz); free(b->ds_list);
    free(b);
}
