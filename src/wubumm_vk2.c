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

/* While creating a READBACK staging buffer, prefer CACHED host memory: reading uncached
 * write-combined memory is an order of magnitude slower (Vulkan memory-type guidance). */
static int g_prefer_cached = 0;
#include <windows.h>
#include <emmintrin.h>
/* Upload split instrumentation (H3_UPLOAD_SPLIT=1): how much of an upload is
 * the CPU staging memcpy vs the actual GPU transfer+wait. */
static double up_cpu_ms = 0.0, up_gpu_ms = 0.0;
/* Tensor-core availability, resolved once at device creation (VK_KHR_cooperative_matrix). */
static int s_has_coopmat = 0;
static int s_has_coopmat_nv = 0;

/* TAE 2D conv shader id, captured from register_shader at init. Not hardcoded: several
 * registrations sit inside #ifdefs, so a positional index would silently dispatch the wrong
 * shader (wrong output, no error) if the registry ever shifted. */
static int g_conv2d_tae_id = -1;
static int vk_dispatch_strict = 0;

/* Forward declaration: up_pipe_on() is used by wubumm_vk_upload_reserve() around line 503 but was
 * defined at line 1209. Compilers older than C23 only warned about the implicit declaration, so this
 * was latent breakage; GCC 16 defaults to C23 where it is a hard error, which is what stopped
 * h3vk2_i8.c from linking against this file standalone. */
static int up_pipe_on(void);
void wubumm_vk_set_strict(int on) { vk_dispatch_strict = on; }
static int g_conv2d_tae_tiled_id = -1;
static int g_conv2d_tae_tiled8_id = -1;
static int g_conv2d_tae_tiled8w_id = -1;
static int g_conv2d_tae_tiled8x4_id = -1;
static int g_tae_ops_id = -1;
static double up_now_ms(void) {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)f.QuadPart;
}
#include "vulkan/gemm_shader.h"
#include "vulkan/gemv_shader.h"
#include "vulkan/conv1d_shader.h"
#include "vulkan/conv_transpose1d_shader.h"
#include "vulkan/conv2d_tae_shader.h"
#include "vulkan/conv2d_tae_tiled_shader.h"
#include "vulkan/conv2d_tae_tiled8_shader.h"
#include "vulkan/conv2d_tae_tiled8w_shader.h"
#include "vulkan/conv2d_tae_tiled8x4_shader.h"
#include "vulkan/tae_ops_shader.h"
#include "vulkan/rmsnorm_shader.h"
#include "vulkan/softmax_shader.h"
#include "vulkan/snake_shader.h"
#include "vulkan/silu_shader.h"
#include "vulkan/elementwise_mul_shader.h"
#include "vulkan/elementwise_add_shader.h"
#include "vulkan/elementwise_mul_rows_shader.h"
#include "vulkan/elementwise_add_rows_shader.h"

/* Ids of the row-mode elementwise shaders. Assigned at registration because register_shader()
 * numbers shaders positionally (ctx->num_shaders++). They are appended at the END of the list so no
 * existing #define SHADER_* ordinal moves; hardcoding the numbers here would rot on the next insert. */
int wubumm_vk_mul_rows_id = -1;
int wubumm_vk_add_rows_id = -1;
int wubumm_vk_mul_rows_seg_id = -1;
int wubumm_vk_add_rows_seg_id = -1;
#include "vulkan/layernorm_shader.h"
#include "vulkan/bf16_read_shader.h"
#include "vulkan/f16_to_f32_shader.h"
#include "vulkan/rotary_shader.h"
#include "vulkan/add_bias_shader.h"
#include "vulkan/attention_shader.h"
#include "vulkan/adaln_shader.h"
#include "vulkan/adaln_prep_shader.h"
#include "vulkan/adaln_modulate_shader.h"
#include "vulkan/rmsnorm_v2_shader.h"
#include "vulkan/gemm_simple_shader.h"
#include "vulkan/dequant_i8_shader.h"
#include "vulkan/swiglu_shader.h"
#include "vulkan/f32_to_f16_shader.h"
#include "vulkan/h3_bcast_shader.h"
#include "vulkan/h3_rot_x_shader.h"
#include "vulkan/dequant_i8_f16_shader.h"
#include "vulkan/gemm_coopmat_f16_shader.h"
#include "vulkan/gemm_coopmat_smem_shader.h"
#include "vulkan/gemm_coopmat_warp4_shader.h"
#include "vulkan/gemm_coopmat_v5_shader.h"
#include "vulkan/gemm_coopmat_v6_shader.h"
#include "vulkan/gemm_coopmat_v9_shader.h"
#include "vulkan/gemm_coopmat_v10_shader.h"
#include "vulkan/gemm_coopmat_v10s_shader.h"
#include "vulkan/gemm_coopmat_v16_shader.h"
#include "vulkan/gemm_coopmat_v17_shader.h"
#include "vulkan/gemm_coopmat_v18_shader.h"
#include "vulkan/gemm_coopmat_v19_shader.h"
#include "vulkan/gemm_coopmat_v20_shader.h"
#include "vulkan/gemm_coopmat_i8raw_shader.h"
#include "vulkan/gemm_coopmat_i4raw_shader.h"   /* int4 sibling: same tiling, nibbles expanded in shared */
#include "vulkan/gemm_coopmat_i4g_shader.h"     /* int4 + group-wise scales (4.5 bits/weight) */
#include "vulkan/gemm_coopmat_v11_shader.h"
#include "vulkan/gemm_coopmat_v12_shader.h"
#include "vulkan/gemm_coopmat_v13_shader.h"
#include "vulkan/gemm_coopmat_v15_shader.h"
#include "vulkan/quant_act_i8_shader.h"
#include "vulkan/flash_attn_cm1_shader.h"
#include "vulkan/qknorm_rope_v1_shader.h"
#include "vulkan/flash_attn_cm2_shader.h"
#include "vulkan/flash_attn_cm4_shader.h"
#include "vulkan/flash_attn_cm5_shader.h"
#include "vulkan/flash_attn_cm6_shader.h"
#include "vulkan/flash_attn_cm2b32_shader.h"
#include "vulkan/flash_attn_cm2h_shader.h"
#include "vulkan/h3_pack_f16_shader.h"
#include "vulkan/flash_attn_cm3_shader.h"
#include "vulkan/flash_attn_cm3h_shader.h"
#include "vulkan/gemm_scale_rowcol_shader.h"
#include "vulkan/i8ssbo_probe_shader.h"
#include "vulkan/gemm_coopmat_v14_shader.h"
/* v14: v13 with a 64-wide K chunk (stride 72 halves, gcd 4). Halves the barrier count; the 54 KB of
 * shared is free because 1024 threads already pin residency to one workgroup/SM. */
static int s_gemm_v14_id = -1;
/* v13: v11 with a PADDED shared stride (40 halves = 80 B = 20 dwords). A row of 32 halves is 16
 * dwords, so column-major B loads hit banks (16*i)%32 = only {0,16} -> a 16-way bank conflict.
 * 40 halves gives gcd(20,32)=4. Values are untouched, only placement, so it must stay bit-identical. */
static int s_gemm_v13_id = -1;
static int s_gemm_v15_id = -1;
static int s_quant_i8_id = -1;
static int s_scale_rowcol_id = -1;
static int s_i8ssbo_probe_id = -1;   /* diagnostic: int8 SSBO read at large grid */   /* per-row x per-col scale epilogue for the int8 GEMM */   /* per-row int8 activation quantiser */   /* v13 with PADW 56: same gcd 4, different bank rotation */
/* Vulkan cooperative-matrix flash attention: the portable replacement for the CUDA attention kernel.
 * Registered last (ids are positional); resolve it by name, never by number. */
static int s_flash_attn_cm1_id = -1;
static int s_qknorm_rope_v1_id = -1;
static int s_flash_attn_cm2_id = -1;
static int s_flash_attn_cm2h_id = -1;
static int s_h3_pack_f16_id = -1;
static int s_flash_attn_cm3_id = -1;
static int s_flash_attn_cm3h_id = -1;
/* v12: 256x256, 32 warps. Halves BOTH operand streams vs v11 (weight re-reads by the taller M tile,
 * activation re-reads by the wider N tile). 32 KB shared is free here because 1024 threads already
 * caps residency at one workgroup/SM. Opt-in until measured. */
static int s_gemm_v12_id = -1;
/* v11: 256x128 tile, 32 warps - same 32 warps/SM as v10 but half the weight re-reads (M/256 vs
 * M/128). Opt-in via H3_CMAT_V11 until a measured run beats v10 by more than the 25 ms noise floor. */
static int s_gemm_v11_id = -1;
/* v10 tiling, but the int8 weight operand is dequantised during staging, so the 616 MB f16
 * expansion never has to exist. Declared here rather than next to the other gemm ids because the
 * registration and the dispatch below are the only two places that touch it. */
static int s_gemm_i8raw_id = -1;
static int s_gemm_i4raw_id = -1;
static int s_gemm_i4g_id = -1;
#include "vulkan/gemm_i8cm_shader.h"
#include "vulkan/gemm_i8cm_probe_shader.h"
#include "vulkan/gemm_f16cm_shader.h"   /* int8 cooperative-matrix GEMM, source: src/vulkan/gemm_coopmat_i8.comp */
#include "vulkan/gemm_coopmat_v7_shader.h"
#include "vulkan/gemm_coopmat_v8_shader.h"
#include "vulkan/gemm_coopmat_nv_shader.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <malloc.h>
#include <vulkan/vulkan.h>
#include <windows.h>

/* Shader table. It was 64 and the registry was already at exactly 64, so the next shader added by anyone was dropped
 * on the floor: register_shader() returned -1, every caller ignored it, and the only symptom was a dispatch helper
 * reporting "shader not registered" long after the edit. Keep headroom and make the overflow loud. */
/* 96 was exactly full once the per-row int8 quantiser was added, and a full table fails
 * SILENTLY: register_shader returns -1, every caller just checks id<0, and the shader simply
 * never runs. Headroom is cheap (a few pointers per slot); being at the ceiling is not. */
#define MAX_SHADERS 128
#define MAX_BUFFERS 8
#define PUSH_CONST_SIZE 16  /* 16 uint32s = 64 bytes */

struct wubumm_vk_ctx {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    VkQueue copy_queue;      /* transfer queue; from a DEDICATED family when one exists */
    uint32_t copy_family;    /* queue family of copy_queue (== queue_family when not split) */
    uint32_t queue_count;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    /* Copy CBs are submitted to copy_queue. A command buffer may ONLY be submitted to a queue of the
     * family its pool was created for, so with a dedicated transfer family those CBs need their own
     * pool. Submitting a compute-family CB to the transfer queue was the VK_ERROR_DEVICE_LOST (-4). */
    VkCommandPool copy_pool;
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
    /* Name of each registered shader, captured by the registering macro from the SPIR-V variable
     * name. Numeric ids are a positional index into wubumm_vk2_create(), and that order has
     * already drifted under three callers (the DiT's int8 GEMM, this file's SLA attention, the VAE
     * decoder's rmsnorm/attention), each time producing a rejected dispatch that nobody checked.
     * Ask for a shader by name instead. */
    const char *shader_names[MAX_SHADERS];
    int num_shaders;
    /* Vulkan timestamp queries (H3_VK_TIME=1). ncu cannot profile Vulkan compute here, so this is
     * the only device-side attribution available for the coopmat GEMMs. Dispatches are serialised
     * by a fence each, so one 2-query pool can be reset and reused safely. */
    VkQueryPool ts_pool;
    float ts_period_ns;      /* device timestampPeriod, ns per tick */

    /* Persistent pipeline cache: Turing recompiles every compute pipeline
     * from SPIR-V on each process start, and the first dispatch of each shader
     * absorbs that compile (~43 s in block 1 of the H3 DiT). */
    VkPipelineCache pipe_cache;
    
    char device_name[256];
    wubumm_vk_buf_t *staging;  /* reusable host-visible staging buffer for uploads/downloads */
    
    /* Async upload tracking */
    VkFence upload_fences[2048];
    VkCommandBuffer upload_cmds[2048];
    uint32_t upload_fence_count;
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


/* Staging buffers are the SOURCE of every upload copy, and those copies run on ctx->copy_queue.
 * With a dedicated transfer family they must be CONCURRENT across both families or the transfer is
 * undefined behaviour (the buffer is owned by the compute family). */
static uint32_t fams_stg[2];
static void set_staging_sharing(wubumm_vk_ctx_t *ctx, VkBufferCreateInfo *bi, uint32_t fams[2]) {
    fams[0] = ctx->queue_family; fams[1] = ctx->copy_family;
    if (fams[0] != fams[1]) {
        bi->sharingMode = VK_SHARING_MODE_CONCURRENT;
        bi->queueFamilyIndexCount = 2;
        bi->pQueueFamilyIndices = fams;
    }
}

wubumm_vk_buf_t *wubumm_vk_buf_create(wubumm_vk_ctx_t *ctx, size_t size, int host_visible) {
    if (!ctx) return NULL;
    wubumm_vk_buf_t *buf = (wubumm_vk_buf_t*)calloc(1, sizeof(*buf));
    if (!buf) return NULL;
    buf->size = size;
    buf->alloc = size;
    buf->offset = 0;
    buf->arena_cursor = 0;
    buf->is_arena = 0;
    
    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    /* When the copy queue lives in a different family, the buffer must be CONCURRENT across both or
     * every transfer would need a queue-family ownership release/acquire pair. CONCURRENT is the
     * correct trade here: the buffers are streamed, not render targets. */
    uint32_t fams[2] = { ctx->queue_family, ctx->copy_family };
    if (fams[0] != fams[1]) {
        bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bi.queueFamilyIndexCount = 2;
        bi.pQueueFamilyIndices = fams;
    } else bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bi, NULL, &buf->buffer) != VK_SUCCESS) { free(buf); return NULL; }
    
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, buf->buffer, &mr);
    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    VkMemoryPropertyFlags props;
    double _a0 = up_now_ms();   /* how long the alloc itself takes; a 1.5 GB commit is not free */
    if (host_visible == 2) {
        /* HOST-ONLY preference (2026-12-08 VRAM audit): capacity pressure at 720p pushed
         * the hot FFN staging into host fallbacks when cold buffers grabbed device-local
         * first. Mode 2 never tries DEVICE_LOCAL (not even BAR). */
        props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits, props);
        if (vkAllocateMemory(ctx->device, &ai, NULL, &buf->memory) != VK_SUCCESS) {
            vkDestroyBuffer(ctx->device, buf->buffer, NULL); free(buf); return NULL;
        }
        host_visible = 1;
    } else if (host_visible) {
        /* Try DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT first (BAR memory).
         * This gives CPU direct access to GPU VRAM without staging copies.
         * Falls back to plain HOST_VISIBLE if BAR is full/unavailable. */
        props = g_prefer_cached
            ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
               VK_MEMORY_PROPERTY_HOST_CACHED_BIT)     /* readback: cached + coherent, fastest CPU reads */
            : (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);  /* BAR memory */
        ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits, props);
        if (vkAllocateMemory(ctx->device, &ai, NULL, &buf->memory) != VK_SUCCESS) {
            props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits, props);
            if (vkAllocateMemory(ctx->device, &ai, NULL, &buf->memory) != VK_SUCCESS) {
                vkDestroyBuffer(ctx->device, buf->buffer, NULL); free(buf); return NULL;
            }
        }
    } else {
        props = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits, props);
        if (vkAllocateMemory(ctx->device, &ai, NULL, &buf->memory) != VK_SUCCESS) {
            /* Silent fallback to system RAM is a performance cliff, not a detail: every shader that
             * touches this buffer then runs at PCIe line rate. Say so out loud. */
            fprintf(stderr, "VK-BUF: DEVICE_LOCAL alloc FAILED size=%zu (type=%u) - falling back to host\n",
                    size, ai.memoryTypeIndex);
            props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits, props);
            if (vkAllocateMemory(ctx->device, &ai, NULL, &buf->memory) != VK_SUCCESS) {
                vkDestroyBuffer(ctx->device, buf->buffer, NULL); free(buf); return NULL;
            }
            host_visible = 1;
        }
    }
    vkBindBufferMemory(ctx->device, buf->buffer, buf->memory, 0);
    if (size >= 16u * 1024u * 1024u) {
        /* Census: where does 8 GB of VRAM actually go? Only host-visible buffers printed before, so
         * every device-local allocation was invisible and "VRAM is full" was unanswerable. */
        fprintf(stderr, "VK-ALLOC: size=%zu type=%u %s took=%.2fms\n", size, ai.memoryTypeIndex,
                host_visible ? "HOST/VISIBLE" : "DEVICE_LOCAL", up_now_ms() - _a0);
    }
    if (host_visible) {
        fprintf(stderr, "VK-BUF: size=%zu type=%u mapped=", size, ai.memoryTypeIndex);
        VkResult mr = vkMapMemory(ctx->device, buf->memory, 0, size, 0, &buf->mapped);
        if (mr != VK_SUCCESS || !buf->mapped) {
            fprintf(stderr, "FAIL mr=%d\n", (int)mr);
            vkDestroyBuffer(ctx->device, buf->buffer, NULL);
            vkFreeMemory(ctx->device, buf->memory, NULL);
            free(buf);
            return NULL;
        }
        fprintf(stderr, "OK\n");
    }
    return buf;
}

wubumm_vk_buf_t *wubumm_vk_buf_create_exported(wubumm_vk_ctx_t *ctx, size_t size) {
    if (!ctx || size == 0) return NULL;
    wubumm_vk_buf_t *buf = (wubumm_vk_buf_t *)calloc(1, sizeof(*buf));
    if (!buf) return NULL;
    buf->size = size;
    buf->alloc = size;
    VkExternalMemoryHandleTypeFlagBits type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;

    VkExternalMemoryBufferCreateInfo ebi = {0};
    ebi.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ebi.handleTypes = type;
    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = buf->size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    /* When the copy queue lives in a different family, the buffer must be CONCURRENT across both or
     * every transfer would need a queue-family ownership release/acquire pair. CONCURRENT is the
     * correct trade here: the buffers are streamed, not render targets. */
    uint32_t fams[2] = { ctx->queue_family, ctx->copy_family };
    if (fams[0] != fams[1]) {
        bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bi.queueFamilyIndexCount = 2;
        bi.pQueueFamilyIndices = fams;
    } else bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bi.pNext = &ebi;
    VkResult vr = vkCreateBuffer(ctx->device, &bi, NULL, &buf->buffer);
    if (vr != VK_SUCCESS) { fprintf(stderr, "EXPORT: createBuffer %d\n", (int)vr); free(buf); return NULL; }

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, buf->buffer, &mr);
    VkExportMemoryWin32HandleInfoKHR win = {0};
    win.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR;
    win.pAttributes = NULL;
    win.dwAccess = 0;
    win.name = NULL;
    VkExportMemoryAllocateInfoKHR emi = {0};
    emi.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO_KHR;
    emi.pNext = &win;
    emi.handleTypes = type;
    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &emi;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vr = vkAllocateMemory(ctx->device, &ai, NULL, &buf->memory);
    if (vr != VK_SUCCESS) {
        fprintf(stderr, "EXPORT: allocMemory %d type=%u\n", (int)vr, ai.memoryTypeIndex);
        vkDestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }
    vkBindBufferMemory(ctx->device, buf->buffer, buf->memory, 0);
    return buf;
}

void *wubumm_vk_buf_export_win32(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf) {
    if (!ctx || !buf || !buf->memory) return NULL;
    VkResult vr;
    VkExternalMemoryHandleTypeFlagBits type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
    VkMemoryGetWin32HandleInfoKHR ghi = {0};
    ghi.sType = VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR;
    ghi.memory = buf->memory;
    ghi.handleType = type;
    PFN_vkGetMemoryWin32HandleKHR get_handle =
        (PFN_vkGetMemoryWin32HandleKHR)vkGetDeviceProcAddr(ctx->device,
                                                           "vkGetMemoryWin32HandleKHR");
    if (!get_handle) {
        fprintf(stderr, "EXPORT: vkGetMemoryWin32HandleKHR not available\n");
        return NULL;
    }
    HANDLE h = NULL;
    vr = get_handle(ctx->device, &ghi, &h);
    if (vr != VK_SUCCESS || !h) {
        fprintf(stderr, "EXPORT: vkGetMemoryWin32HandleKHR failed vr=%d\n", (int)vr);
        return NULL;
    }
    return (void *)h;
}

/* Fast upload path: use a single pre-allocated command buffer, record all copies,
 * submit once per block. Call wubumm_vk_upload_begin() before a block's uploads,
 * then wubmitt_vk_upload_add() for each weight, then wubumm_vk_upload_end(). */
/* THREAD-LOCAL upload state. vkQueueSubmit and VkCommandPool both require external synchronisation,
 * and a shared staging buffer would be written by two threads at once. Making the whole ring
 * thread-local gives each recording thread its own staging buffer, command pool, command buffers and
 * fences; the lazy-allocation paths below then do the right thing per thread. Measured consequence of
 * sharing any of this: VK_ERROR_DEVICE_LOST at block 4 while overlapping the prefetch upload. */
static __declspec(thread) VkCommandBuffer upload_cmd = NULL;
static __declspec(thread) VkBuffer upload_stg_buf = VK_NULL_HANDLE;
static VkDeviceMemory upload_stg_mem = VK_NULL_HANDLE;
static __declspec(thread) void *upload_stg_ptr = NULL;
static size_t upload_stg_size = 0;
static __declspec(thread) size_t upload_stg_used = 0;
static VkDevice upload_dev = VK_NULL_HANDLE;
/* vkQueueSubmit requires EXTERNAL synchronisation, and upload_queue == ctx->queue, so the prefetch
 * thread submitting an upload can collide with the main thread submitting compute on the same queue.
 * Guard every submit with this lock. Hold time is microseconds; the copies still run concurrently
 * with compute after submission, which is the whole point of moving them off the main thread. */
/* vkQueueSubmit requires external synchronisation when two threads share a queue.
 * The lazy init MUST be one-time, not double-checked: with a bare
 * `if (CAS(state,1,0)==0) InitializeCriticalSection();` a second thread can win the CAS and call
 * EnterCriticalSection BEFORE the first has finished initialising - undefined behaviour that showed up
 * as the prefetch worker hanging inside block 21 with the main thread blocked in
 * WaitForSingleObject(hPrefetch). InitOnceExecuteOnce blocks every caller until the callback returns,
 * which is exactly the guarantee needed here. */
static INIT_ONCE g_submit_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_submit_cs;
static BOOL CALLBACK submit_cs_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&g_submit_cs);
    return TRUE;
}
static void submit_lock(void) {
    InitOnceExecuteOnce(&g_submit_once, submit_cs_init, NULL, NULL);
    EnterCriticalSection(&g_submit_cs);
}
static void submit_unlock(void) { LeaveCriticalSection(&g_submit_cs); }
static VkQueue upload_queue = VK_NULL_HANDLE;
static __declspec(thread) VkCommandPool upload_pool = VK_NULL_HANDLE;  /* created per thread */
static __declspec(thread) int upload_count = 0;

/* PER-THREAD RECORDING POOLS. Validation proved both threads reach vkCmdDispatch:
 *   "object of type VkCommandPool is simultaneously used in current thread A (vkCmdDispatch)
 *    and thread B (vkCmdDispatch)"
 * The prefetch worker records a GPU dequant dispatch, so it needs its own pool per queue family.
 * One pool per (thread, family): a command buffer's pool family must match the queue it submits to. */
static __declspec(thread) VkCommandPool g_work_pool = VK_NULL_HANDLE;
static __declspec(thread) VkCommandPool g_copy_pool_tls = VK_NULL_HANDLE;

static VkCommandPool work_pool_get(wubumm_vk_ctx_t *ctx) {
    if (g_work_pool == VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo ci = {0};
        ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        ci.queueFamilyIndex = ctx->queue_family;
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(ctx->device, &ci, NULL, &g_work_pool) != VK_SUCCESS) {
            fprintf(stderr, "VK: per-thread work pool create failed; using ctx->cmd_pool\n");
            g_work_pool = ctx->cmd_pool;
        }
    }
    return g_work_pool;
}

static VkCommandPool copy_pool_get(wubumm_vk_ctx_t *ctx) {
    if (g_copy_pool_tls == VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo ci = {0};
        ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        ci.queueFamilyIndex = ctx->copy_family ? ctx->copy_family : ctx->queue_family;
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(ctx->device, &ci, NULL, &g_copy_pool_tls) != VK_SUCCESS) {
            fprintf(stderr, "VK: per-thread copy pool create failed; using ctx->copy_pool\n");
            g_copy_pool_tls = ctx->copy_pool;
        }
    }
    return g_copy_pool_tls;
}

/* PER-THREAD DESCRIPTOR POOL. Validation: "object of type VkDescriptorPool is simultaneously used in
 * current thread A (vkFreeDescriptorSets) and thread B (vkAllocateDescriptorSets)". The Vulkan threading
 * guide is explicit that descriptor pools are not shareable either - one pool per host thread, same
 * shape as the batch pool (large, FREE_DESCRIPTOR_SET_BIT). */
static __declspec(thread) VkDescriptorPool g_batch_pool_tls = VK_NULL_HANDLE;

static VkDescriptorPool desc_batch_get(wubumm_vk_ctx_t *ctx) {
    if (g_batch_pool_tls == VK_NULL_HANDLE) {
        VkDescriptorPoolSize bps = {0};
        bps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bps.descriptorCount = 65536 * 4;
        VkDescriptorPoolCreateInfo bdp = {0};
        bdp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        bdp.poolSizeCount = 1; bdp.pPoolSizes = &bps;
        bdp.maxSets = 65536;
        bdp.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        if (vkCreateDescriptorPool(ctx->device, &bdp, NULL, &g_batch_pool_tls) != VK_SUCCESS) {
            fprintf(stderr, "VK: per-thread batch descriptor pool failed; sharing ctx->batch_pool\n");
            g_batch_pool_tls = ctx->batch_pool;
        }
    }
    return g_batch_pool_tls;
}

/* Record a DEVICE-SIDE copy from an imported (mapped-file) buffer into a normal buffer, as part of
 * the caller's open upload batch. The copy engine may read imported host memory even though shader
 * storage reads of it DEVICE-LOST on this part - that asymmetry is measured, see
 * wubumm-engine/references/zero-copy-weights.md. */
static VkCommandBuffer batch_cmd_get(void);   /* defined with the batch statics further down */

int wubumm_vk_upload_batch_add_buf(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *dst, size_t dst_off,
                                   VkBuffer src, size_t src_off, size_t size) {
    if (!ctx || !dst || !src || !size) return -1;
    VkCommandBuffer cbuf = batch_cmd_get();
    if (!cbuf) return -1;   /* caller falls back to the CPU copy path */
    VkBufferCopy c = {0};
    c.srcOffset = (VkDeviceSize)src_off;
    c.dstOffset = (VkDeviceSize)(dst->offset + dst_off);
    c.size = (VkDeviceSize)size;
    vkCmdCopyBuffer(cbuf, src, dst->buffer, 1, &c);
    return 0;
}

/* ZERO-COPY BIND: point this buffer at a slice of a MAPPED FILE instead of copying bytes in.
 * Proven by build/spike_zerocopy.c: 86,704,128 bytes round-trip byte-identical, 11.02 GB/s read.
 * Traps that cost real time and are encoded here:
 *   - VK_EXT_external_memory_host is a DEVICE extension (instance-level => -7);
 *   - the allocation type must be in the INTERSECTION of the buffer's requirement and the host
 *     pointer's compatible mask, else vkAllocateMemory returns -2;
 *   - a PAGE_READONLY view is NOT importable (-2): open read+write and map PAGE_READWRITE;
 *   - the host pointer must meet minImportedHostPointerAlignment (4096 here).
 * The mapping is intentionally never unmapped: it is process-lifetime, file-backed and clean. */
int wubumm_vk_buf_import_file(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const char *path,
                              size_t offset, size_t size) {
    if (!ctx || !buf || !path || !size) return -1;
    /* PAGE_READWRITE mapping needs write access, but another handle in-process may hold the cache file;
     granting every share bit avoids ERROR_SHARING_VIOLATION (32) for the open. */
    HANDLE f = CreateFileA(path, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, 0, NULL);
    if (f == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "VK-ZC: open rw failed (err=%lu) path=%s\n", GetLastError(), path);
        return -1;
    }
    HANDLE m = CreateFileMappingA(f, NULL, PAGE_READWRITE, 0, 0, NULL);
    if (!m) { fprintf(stderr, "VK-ZC: mapping failed (err=%lu)\n", GetLastError()); CloseHandle(f); return -1; }
    void *view = MapViewOfFile(m, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (!view) { fprintf(stderr, "VK-ZC: view failed (err=%lu)\n", GetLastError()); CloseHandle(m); CloseHandle(f); return -1; }
    unsigned char *ptr = (unsigned char *)view + offset;
    if (((uintptr_t)ptr & 0xFFFu) != 0) {
        fprintf(stderr, "VK-ZC: %s offset %zu is not page aligned; refusing\n", path, offset);
        return -1;
    }
    PFN_vkGetMemoryHostPointerPropertiesEXT pGet =
        (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(ctx->device,
                                                                    "vkGetMemoryHostPointerPropertiesEXT");
    if (!pGet) { fprintf(stderr, "VK-ZC: no vkGetMemoryHostPointerPropertiesEXT\n"); return -1; }
    VkMemoryHostPointerPropertiesEXT mhp = {0};
    mhp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    { VkResult _hr = pGet(ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &mhp);
      if (_hr != VK_SUCCESS) { fprintf(stderr, "VK-ZC: host props failed %d\n", (int)_hr); return -1; } }

    VkExternalMemoryBufferCreateInfo emb = {0};
    emb.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    emb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &emb;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer nb = VK_NULL_HANDLE;
    if (vkCreateBuffer(ctx->device, &bci, NULL, &nb) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, nb, &req);
    uint32_t bits = req.memoryTypeBits & mhp.memoryTypeBits;
    uint32_t mt = find_mem_type(ctx->physical, bits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) { fprintf(stderr, "VK-ZC: no importable host type\n"); vkDestroyBuffer(ctx->device, nb, NULL); return -1; }
    VkImportMemoryHostPointerInfoEXT imp = {0};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = ptr;
    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    VkDeviceMemory nmem = VK_NULL_HANDLE;
    if (vkAllocateMemory(ctx->device, &mai, NULL, &nmem) != VK_SUCCESS) {
        fprintf(stderr, "VK-ZC: import alloc failed for %s (%zu bytes)\n", path, size);
        vkDestroyBuffer(ctx->device, nb, NULL);
        return -1;
    }
    if (vkBindBufferMemory(ctx->device, nb, nmem, 0) != VK_SUCCESS) {
        vkFreeMemory(ctx->device, nmem, NULL);
        vkDestroyBuffer(ctx->device, nb, NULL);
        return -1;
    }
    /* Fill a CALLER-OWNED temp only. Swapping here would leave the engine half-converted when the
     * second region fails to import (scales imported, codes not => garbage weights, no blocks). */
    buf->buffer = nb; buf->memory = nmem; buf->size = size; buf->offset = 0; buf->mapped = NULL;
    return 0;
}

/* Commit an imported temp over a live buffer: descriptors key off this struct, so nothing else moves. */
void wubumm_vk_buf_adopt(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *dst, const wubumm_vk_buf_t *src) {
    if (!ctx || !dst || !src) return;
    if (dst->mapped) { vkUnmapMemory(ctx->device, dst->memory); dst->mapped = NULL; }
    if (dst->buffer) vkDestroyBuffer(ctx->device, dst->buffer, NULL);
    if (dst->memory) vkFreeMemory(ctx->device, dst->memory, NULL);
    *dst = *src;
}

/* Every submit goes through here: vkQueueSubmit requires external synchronisation on the queue. */
static VkResult submit_locked(VkQueue q, uint32_t n, const VkSubmitInfo *si, VkFence f) {
    VkResult r;
    submit_lock();
    r = vkQueueSubmit(q, n, si, f);
    submit_unlock();
    return r;
}

/* Instrumentation: how many compute dispatches (each currently one submit + one
 * fence wait) does a block cost? Sizes the batching prize. */
static int vk_dispatch_count = 0;
/* HOSTGAP probe state (see wubumm_vk_dispatch). */
static double hg_last_end = 0.0, hg_worst = 0.0;
int wubumm_vk_dispatch_count(void) { return vk_dispatch_count; }

/* Phase breakdown of one dispatch, in ms: descriptor alloc+write, record, submit
 * (incl. fence create), fence wait (GPU), and teardown (fence destroy + free command
 * buffer + free descriptor set). Teardown is the "allocate-and-free" pattern that the
 * Vulkan command-buffer guidance calls the worst-performing recycling strategy. */
static double dp_desc_ms, dp_rec_ms, dp_sub_ms, dp_wait_ms, dp_clean_ms;

/* ── VKPROF: device-side per-shader ledger (H3_VK_TIME=1) ──────────────────────────────────────
 * Device timestamps answer the one question a host wall clock cannot: is the GPU BUSY or is it
 * IDLE waiting for the next submit? For every dispatch we record (a) the GPU time it took, from
 * two timestamps around the dispatch, and (b) the GAP between the previous dispatch's end and this
 * dispatch's start on the device clock. With one vkQueueSubmit + vkWaitForFences per dispatch, a
 * large gap means the GPU finished and sat idle while the CPU allocated a descriptor set, created
 * a fence and submitted again - i.e. the queue is starving, and the fix is batching, not a faster
 * kernel. Timestamps come from the same queue in submission order, so a difference across two
 * submissions is a valid duration on one clock domain. */
#define VKPROF_MAX 512
/* Windows timer resolution. The inter-dispatch gap measures 10.9 ms for the GEMMs and 21.6 ms for the
 * dequant against a 15.6 ms default scheduler quantum, which is the signature of WDDM submission
 * batching rather than anything the GPU is doing. Declared here instead of including <windows.h>:
 * a mid-file windows.h drags in min/max macros after the Vulkan headers are already in, and this is
 * the entire API surface we need. timeBeginPeriod(1) raises the process quantum to 1 ms. */
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
__declspec(dllimport) unsigned int __stdcall timeBeginPeriod(unsigned int);
__declspec(dllimport) unsigned int __stdcall timeEndPeriod(unsigned int);
#pragma comment(lib, "winmm.lib")
#endif

static double   vkprof_gpu_ms[VKPROF_MAX];
static long     vkprof_n[VKPROF_MAX];
static double   vkprof_gap_ms[VKPROF_MAX];
static double   vkprof_setup_ms[VKPROF_MAX];   /* barrier + binds, per dispatch */
static long     vkprof_gap_n[VKPROF_MAX];
static double   vkprof_wall_ms;          /* host-side total across dispatches, for the busy ratio */
static uint64_t vkprof_prev_end;
static int      vkprof_prev_valid;
static int      vkprof_on(void) { static int v = -1; if (v < 0) v = getenv("H3_VK_TIME") ? 1 : 0; return v; }

/* ── COPY timestamps ───────────────────────────────────────────────────────────────────────────
 * The dispatch ledger alone cannot separate "GPU idle" from "GPU busy running the 385 MB upload
 * copy", because both appear in the gap between two dispatches on a single queue. Stamping the
 * copy commands into their own pool makes the three terms add up: kernel + copy + true idle. */
static VkDevice    vkdev_for_report = VK_NULL_HANDLE;   /* the exit-time report has no ctx */
static double      vkprof_ts_period_ns = 1.0;
static VkQueryPool vkprof_copy_pool = VK_NULL_HANDLE;
static uint32_t    vkprof_copy_idx = 0;
static uint32_t    vkprof_copy_cap = 0;
static uint32_t    vkprof_copy_consumed = 0;
static double      vkprof_copy_ms = 0.0;
static long        vkprof_copy_n = 0;

/* The exit-time report cannot call vkGetQueryPoolResults: by then the VkDevice is destroyed and the
 * loader rejects it ("vkGetQueryPoolResults: Invalid device"). So copy results are drained here,
 * while a live device handle is in hand, and the report only prints the accumulator. */
static void vkprof_copy_drain(wubumm_vk_ctx_t *ctx) {
    if (!ctx || vkprof_copy_pool == VK_NULL_HANDLE) return;
    uint32_t ready = (vkprof_copy_idx / 2u) * 2u;   /* only whole begin/end pairs */
    if (ready <= vkprof_copy_consumed) return;
    uint32_t n = ready - vkprof_copy_consumed;
    static uint64_t raw[8192];
    if (n > 8192u) n = 8192u;
    if (vkGetQueryPoolResults(ctx->device, vkprof_copy_pool, vkprof_copy_consumed, n,
                              sizeof(uint64_t) * n, raw, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return;
    for (uint32_t i = 0; i + 1 < n; i += 2) {
        vkprof_copy_ms += (double)(raw[i + 1] - raw[i]) * (double)ctx->ts_period_ns / 1e6;
        vkprof_copy_n++;
    }
    vkprof_copy_consumed += n;
}
static void vkprof_copy_stamp(wubumm_vk_ctx_t *ctx, VkCommandBuffer cb) {
    if (!getenv("H3_VK_TIME") || !ctx) return;
    if (vkprof_copy_pool == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo qi = {0};
        qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = vkprof_copy_cap = 8192;
        if (vkCreateQueryPool(ctx->device, &qi, NULL, &vkprof_copy_pool) != VK_SUCCESS) {
            vkprof_copy_pool = VK_NULL_HANDLE; vkprof_copy_cap = 0; return;
        }
    }
    if (vkprof_copy_idx >= vkprof_copy_cap) return;
    /* A freshly created query pool is NOT in the reset state, and neither is a slot that has already
     * been written once. Without this per-slot reset vkGetQueryPoolResults returns VK_NOT_READY and
     * the copy column silently reads zero - which is exactly what happened on the first attempt. */
    vkCmdResetQueryPool(cb, vkprof_copy_pool, vkprof_copy_idx, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, vkprof_copy_pool, vkprof_copy_idx++);
}

/* Sorted device-side ledger. Printed at exit so every run that sets H3_VK_TIME leaves a profile
 * behind without the caller having to remember to ask for it. */
/* Shader id -> name, so the ledger says WHICH kernel costs the time instead of a bare integer.
 * Populated by register_shader_named; unnamed shaders stay NULL and print as '-'. */
const char *wubumm_vk_shader_name(int id);
static const char *g_shader_names[VKPROF_MAX];
int wubumm_vk_shader_id_by_name(wubumm_vk_ctx_t *ctx, const char *name)
{
    if (!ctx || !name) return -1;
    for (int i = 0; i < MAX_SHADERS; i++) {
        const char *n = ctx->shader_names[i];
        if (n && strcmp(n, name) == 0) return i;
    }
    return -1;
}
const char *wubumm_vk_shader_name(int id) {
    if (id < 0 || id >= VKPROF_MAX || !g_shader_names[id]) return "-";
    return g_shader_names[id];
}

void wubumm_vk_prof_report(void) {
    double tot_gpu = 0.0, tot_gap = 0.0; long tot_n = 0;
    for (int i = 0; i < VKPROF_MAX; i++) { tot_gpu += vkprof_gpu_ms[i]; tot_gap += vkprof_gap_ms[i]; tot_n += vkprof_n[i]; }
    if (tot_n == 0) return;
    fprintf(stderr, "=== VKPROF (device-side, %ld dispatches) ===\n", tot_n);
    fprintf(stderr, "  %-4s %-28s %7s %11s %9s %11s %9s %7s\n", "id", "shader", "count", "gpu_ms", "avg_ms", "gap_ms", "gap_avg", "%gpu");
    char done[VKPROF_MAX] = {0};
    for (long k = 0; k < 24; k++) {
        int best = -1; double bestv = -1.0;
        for (int i = 0; i < VKPROF_MAX; i++)
            if (!done[i] && vkprof_n[i] > 0 && vkprof_gpu_ms[i] > bestv) { bestv = vkprof_gpu_ms[i]; best = i; }
        if (best < 0) break;
        done[best] = 1;
        fprintf(stderr, "  %-4d %-28s %7ld %11.1f %9.2f %8.1f %9.2f %11.1f %9.2f %6.1f%%\n", best,
                wubumm_vk_shader_name(best), vkprof_n[best],
                vkprof_gpu_ms[best], vkprof_gpu_ms[best] / (double)vkprof_n[best],
                vkprof_setup_ms[best],
                vkprof_n[best] ? vkprof_setup_ms[best] / (double)vkprof_n[best] : 0.0,
                vkprof_gap_ms[best], vkprof_gap_n[best] ? vkprof_gap_ms[best] / (double)vkprof_gap_n[best] : 0.0,
                100.0 * vkprof_gpu_ms[best] / (tot_gpu > 0 ? tot_gpu : 1.0));
    }
    double copy_ms = vkprof_copy_ms; long copy_n = vkprof_copy_n;
    if (copy_n)
        fprintf(stderr, "  copies: %ld x vkCmdCopyBuffer, %.1f ms total, %.2f ms avg, %.1f%% of wall\n",
                copy_n, copy_ms, copy_ms / (double)copy_n,
                vkprof_wall_ms > 0 ? 100.0 * copy_ms / vkprof_wall_ms : 0.0);
    fprintf(stderr, "  TOTAL gpu %.1f ms | device-idle gap %.1f ms (%.1f%% of gpu) | host span %.1f ms (busy %.1f%%)\n",
            tot_gpu, tot_gap, 100.0 * tot_gap / (tot_gpu > 0 ? tot_gpu : 1.0), vkprof_wall_ms,
            vkprof_wall_ms > 0 ? 100.0 * tot_gpu / vkprof_wall_ms : 0.0);
}
double wubumm_vk_dp_desc(void)  { return dp_desc_ms; }
double wubumm_vk_dp_rec(void)   { return dp_rec_ms; }
double wubumm_vk_dp_sub(void)   { return dp_sub_ms; }
double wubumm_vk_dp_wait(void)  { return dp_wait_ms; }
double wubumm_vk_dp_clean(void) { return dp_clean_ms; }
void wubumm_vk_dp_reset(void)   { dp_desc_ms = dp_rec_ms = dp_sub_ms = dp_wait_ms = dp_clean_ms = 0.0; }
void wubumm_vk_dispatch_count_reset(void) { vk_dispatch_count = 0; }

/* ── pipelined upload (H3_UPLOAD_PIPE=1) ──────────────────────────────────────────
 * A block's batch currently does every host memcpy (77 ms) and only THEN submits one
 * copy and waits (64 ms): 141 ms serialized per block. With two staging regions we
 * submit each region as it fills and refill the other while the first is on the bus, so
 * only the last transfer is exposed. Staging offsets change; destination offsets and the
 * bytes copied do not, so the latent hash must stay identical. */
static int up_pipe = -1;              /* -1 = not probed yet, 0 = off, 1 = on */
/* Ring depth. MEASURED NEUTRAL at 4 vs 2 (load+upload 47.2 vs 47.1 ms/block, inside noise), so it
 * stays at 2 and the extra 232 MB of staging is not carried. Reason it cannot help: the copies must
 * COMPLETE before the block's compute can read the weights, so the 19.6 ms submit+wait is DMA time,
 * not a ring stall. Overlap only comes from copying block n+1 during block n's compute. The code
 * below is written for depth N anyway (modulo walk, looped bases) so raising it is a one-line test. */
#define UP_RING 2
static __declspec(thread) VkCommandBuffer up_cmd[UP_RING] = {VK_NULL_HANDLE};
static __declspec(thread) VkFence up_fence[UP_RING] = {VK_NULL_HANDLE};
static __declspec(thread) int up_slot = 0;               /* region currently being filled */
static __declspec(thread) int up_flight[UP_RING] = {0};  /* region has an outstanding submit */
static __declspec(thread) size_t up_cap = 0;             /* bytes per region (0 disables pipelining) */
static size_t up_base[UP_RING] = {0}; /* byte offset of each region within staging */
static int up_pending = 0;            /* copies recorded into the current region */
static __declspec(thread) int up_recording = 0;  /* current slot's cmd buffer is in recording state (survives block boundaries; fences waited lazily on reuse) */

/* Drain only THIS thread's in-flight copies. vkDeviceWaitIdle / vkQueueWaitIdle require external
 * synchronisation of every queue created from the device, so calling either from the prefetch thread
 * while the compute thread submits is a host-side data race (seen as a segfault during staging
 * growth). Waiting on our own fences is thread-safe and sufficient: only our own copies reference the
 * staging buffer we are about to destroy. */
static void up_drain_own(wubumm_vk_ctx_t *ctx) {
    if (!ctx || !ctx->device) return;
    for (int i = 0; i < UP_RING; i++) {
        if (up_flight[i] && up_fence[i] != VK_NULL_HANDLE) {
            vkWaitForFences(ctx->device, 1, &up_fence[i], VK_TRUE, UINT64_MAX);
            vkResetFences(ctx->device, 1, &up_fence[i]);
            up_flight[i] = 0;
        }
    }
}

/* Allocate (or grow) the upload staging buffer. MUST NOT be called while a
 * command buffer is recording against upload_stg_buf: growing destroys the
 * old VkBuffer and leaves recorded vkCmdCopyBuffer calls pointing at a freed
 * handle, which silently corrupts uploaded weights. Callers reserve up-front
 * (wubumm_vk_upload_reserve) before recording. */
static int upload_stg_alloc(wubumm_vk_ctx_t *ctx, size_t need) {
    if (upload_stg_buf && upload_stg_size >= need) return 0;
    if (upload_stg_buf) {
        /* Destroying a buffer that a pending/submitted copy still references is undefined behaviour
         * and manifests as a segfault inside the driver, right after this function reports the new
         * allocation -- which is exactly how the block-1 crash presented. up_flush() submits but does
         * not necessarily complete, so drain the device first. Growth is rare (twice per run), so the
         * stall is irrelevant next to correctness. */
        up_drain_own(ctx);   /* NOT vkDeviceWaitIdle: see up_drain_own's comment */
        vkUnmapMemory(upload_dev, upload_stg_mem);
        vkDestroyBuffer(upload_dev, upload_stg_buf, NULL);
        vkFreeMemory(upload_dev, upload_stg_mem, NULL);
        upload_stg_buf = VK_NULL_HANDLE; upload_stg_mem = VK_NULL_HANDLE;
        upload_stg_ptr = NULL; upload_stg_size = 0;
    }
    upload_stg_size = need;
    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = upload_stg_size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    set_staging_sharing(ctx, &bi, fams_stg);
    VkResult _stg_cr = vkCreateBuffer(ctx->device, &bi, NULL, &upload_stg_buf);
    if (_stg_cr != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, upload_stg_buf, &mr);
    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mp);
    ai.memoryTypeIndex = (uint32_t)-1;
    if (getenv("H3_STG_LIST")) {
        for (uint32_t mi = 0; mi < mp.memoryTypeCount; mi++) {
            VkFlags mf = mp.memoryTypes[mi].propertyFlags;
            fprintf(stderr, "VK-MEMTYPE %u flags=0x%x heap=%u%s%s%s%s\r\n", mi, mf,
                    mp.memoryTypes[mi].heapIndex,
                    (mf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? " DEVICE_LOCAL" : "",
                    (mf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? " HOST_VISIBLE" : "",
                    (mf & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? " COHERENT" : "",
                    (mf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? " CACHED" : "");
        }
    }
    /* CPU staging memory-type selection. MEASURED 2026-11-26 on this rig:
     *   type 3 (flags 0x6 = HOST_VISIBLE|HOST_COHERENT, not cached, system RAM)
     *      -> 3.03 GB/s CPU staging
     *   type 4 (flags 0xe = ...|HOST_CACHED)
     *      -> 2.69 GB/s, i.e. WORSE. For a pure streaming memcpy the write-combined
     *      path avoids read-for-ownership traffic, so "cached" is not automatically
     *      faster. The staging cost is the SOURCE read (5.97 GB/s raw file), not the
     *      destination.
     * So: prefer non-device-local host memory (avoids the BAR/write-combined-to-VRAM
     * trap wubuwizard measured at 193x), and do NOT demand HOST_CACHED.
     * Pass 1: HOST_VISIBLE|HOST_COHERENT, not DEVICE_LOCAL. Pass 2: any host-visible. */
/* H3_STG_CACHED=1 adds a pass demanding HOST_CACHED. The default prefers non-cached host
     * memory (write-combined), but ordinary cached RAM memcpys 735 MB at 13.2 GB/s on this box
     * while the staging copy measures 4.3 GB/s - a 3x destination penalty worth testing. */
    /* Parse the value: H3_STG_CACHED=0 must mean OFF, per this engine's convention. (Presence
     * testing has already caused two misleading A/Bs in this project.) */
    /* Default ON: host-cached staging measured 403.87 -> 380.70 ms/block load+upload and cut the
     * cumulative CPU memcpy by 88 ms per 2 blocks, with a BIT-IDENTICAL latent (0 of 75264
     * elements differ) - the memory type cannot affect the maths. H3_STG_CACHED=0 restores the
     * uncached selection. */
    const char *stg_env = getenv("H3_STG_CACHED");
    int want_cached = (stg_env && stg_env[0] == '0' && stg_env[1] == '\0') ? 0 : 1;
    static VkFlags want[4][2];
    int nwant = 0;
    if (want_cached) {
        /* Cached + device-local first (Bar memory), but on a discrete GPU that combination
         * usually does not exist, so the NEXT pass must be cached WITHOUT device-local. Without
         * it the search fell through to plain visible|coherent system RAM that is NOT host-cached,
         * which is the memory this project already measured at a 193x penalty for CPU writes -
         * and the upload path pays it on every block: memcpy into staging measured 266.9 ms for
         * ~770 MB (2.9 GB/s) while the DMA after it ran at 3.7 GB/s. */
        want[nwant][0] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        want[nwant][1] = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        nwant++;
        want[nwant][0] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        want[nwant][1] = 0;
        nwant++;
    }
    want[nwant][0] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    want[nwant][1] = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    nwant++;
    want[nwant][0] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    want[nwant][1] = 0;
    nwant++;
    for (int pass = 0; pass < nwant && ai.memoryTypeIndex == (uint32_t)-1; pass++) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            VkFlags f = mp.memoryTypes[i].propertyFlags;
            if (!(mr.memoryTypeBits & (1u << i))) continue;
            if ((f & want[pass][0]) != want[pass][0]) continue;
            if (want[pass][1] && (f & want[pass][1])) continue;
            ai.memoryTypeIndex = i; break;
        }
    }
    if (ai.memoryTypeIndex == (uint32_t)-1) return -1;
    {   const VkMemoryType *mt = &mp.memoryTypes[ai.memoryTypeIndex];
        int dev_local = (mt->propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        int wc = (mt->propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) == 0;
        fprintf(stderr, "VK-UPLOAD-STG: memtype %u flags=0x%x %s %s size=%zu MB\n",
                ai.memoryTypeIndex, (unsigned)mt->propertyFlags,
                dev_local ? "DEVICE_LOCAL(BAR/write-combined -> SLOW for CPU)" : "system-RAM",
                wc ? "not-host-cached" : "host-cached", upload_stg_size >> 20);
    }
    /* Instrumented: the block-1 upload segfaults right after this function's own report line, so each
     * Vulkan call states its result. Without this the fault was indistinguishable between
     * vkAllocateMemory, vkBindBufferMemory and vkMapMemory. */
    VkResult _stg_am = vkAllocateMemory(ctx->device, &ai, NULL, &upload_stg_mem);
    if (_stg_am != VK_SUCCESS) {
        fprintf(stderr, "STG: vkAllocateMemory FAILED rc=%d want=%zu mbuf_req=%zu\n",
                (int)_stg_am, upload_stg_size, (size_t)mr.size);
        return -1;
    }
    fprintf(stderr, "STG: alloc ok size=%zu req=%zu mt=%u\n",
            upload_stg_size, (size_t)mr.size, ai.memoryTypeIndex);
    VkResult _stg_bd = vkBindBufferMemory(ctx->device, upload_stg_buf, upload_stg_mem, 0);
    if (_stg_bd != VK_SUCCESS) { fprintf(stderr, "STG: vkBindBufferMemory FAILED rc=%d\n", (int)_stg_bd); return -1; }
    VkResult _stg_mp = vkMapMemory(ctx->device, upload_stg_mem, 0, upload_stg_size, 0, &upload_stg_ptr);
    if (_stg_mp != VK_SUCCESS) { fprintf(stderr, "STG: vkMapMemory FAILED rc=%d\n", (int)_stg_mp); return -1; }
    fprintf(stderr, "STG: map ok ptr=%p\n", (void *)upload_stg_ptr);
    /* The region is brand new and empty: any byte offset recorded against the previous mapping is
     * meaningless now, so the used counter must restart at 0 with the buffer. */
    upload_stg_used = 0;
    upload_dev = ctx->device; upload_queue = ctx->queue; upload_pool = ctx->cmd_pool;
    return 0;
}

void wubumm_vk_upload_reserve(wubumm_vk_ctx_t *ctx, size_t need) {
    if (!ctx || need == 0) return;
    if (up_pipe_on()) {
        if (upload_stg_alloc(ctx, need * UP_RING) != 0) {
            fprintf(stderr, "VK-UPLOAD: reserve of %zu MB FAILED\n", (need * UP_RING) >> 20);
            return;
        }
        up_cap = need;
        for (int _r = 0; _r < UP_RING; _r++) up_base[_r] = need * (size_t)_r;
        return;
    }
    if (upload_stg_alloc(ctx, need) != 0)
        fprintf(stderr, "VK-UPLOAD: reserve of %zu MB FAILED\n", need >> 20);
}

size_t wubumm_vk_upload_used(void) { return upload_stg_used; }
void  *wubumm_vk_upload_base(void) { return upload_stg_ptr; }

size_t wubumm_vk_upload_capacity(void) {
    /* up_cap is the reserved budget the batching logic must respect; upload_stg_size is what actually got
     * allocated. Either is a real number, unlike the magic constant callers used to carry. */
    if (up_cap) return up_cap;
    return upload_stg_size;
}

/* Identity handle for the readback/copy shader. Numeric ids are assigned in registration order, so any inserted
 * shader silently re-points every literal id after it. */
static int g_shader_readback = -1;
int wubumm_vk_shader_readback(void) { return g_shader_readback; }


/* ===========================================================================
 * R2X — stage a block's weights into host memory on the prefetch thread, then
 * replay them as pure DMA at block start.
 *
 * Why: load_block_weights already hands us F16 weights as pointers into the
 * mmap, so the page cache IS the source. The 75 ms/block measured in
 * docs/H3_TIME_PATH_PLAN.md section 8 is the mmap->staging memcpy, and the only
 * way off the critical path is to run it under the previous block's compute.
 *
 * modes: 0 immediate (today's path), 1 stage (prefetch thread, no Vulkan),
 *        2 replay (main thread: record the copies, submit on the copy queue).
 * =========================================================================== */
static void stg_copy_run(void *dst, const void *src, size_t bytes);  /* defined below */
#define R2X_MAX_ITEMS 96
typedef struct { wubumm_vk_buf_t *dst; size_t dst_off, size, src_off; } r2x_item_t;
static r2x_item_t r2x_plan[2][R2X_MAX_ITEMS];
static int   r2x_n[2]     = {0, 0};
static int   r2x_ready[2] = {0, 0};
static VkBuffer r2x_buf = VK_NULL_HANDLE;
static VkDeviceMemory r2x_mem = VK_NULL_HANDLE;
static void *r2x_map = NULL;
static size_t r2x_cap = 0;
/* One cursor PER PARITY. A single shared cursor was moved by both threads (the prefetch staging
 * block n+1 and the main thread staging its first block), so the two halves of the staging buffer
 * could be advanced interchangeably. Indexed by parity, each region is independent and the state is
 * deterministic no matter which thread is staging. */
static size_t r2x_used[2] = {0, 0};
/* THREAD-LOCAL. The prefetch thread stages block n+1 into parity (n+1)&1 while the main thread
 * replays block n from parity n&1. With one shared variable, whichever thread wrote it last decided
 * which parity's PLAN the other thread appended to or replayed from - the plan items could land in
 * the wrong parity and be replayed against the wrong block. Each thread owns its parity; only the
 * ready flags and the host staging buffer are genuinely shared, and they are indexed by argument. */
#if defined(_MSC_VER)
static __declspec(thread) int r2x_parity = 0;
#else
static _Thread_local int r2x_parity = 0;
#endif
int wubumm_vk_r2x_mode = 0;

/* CHUNKED STAGE+COPY. The prefetch thread used to fill the whole 735 MB staging region and only
 * then submit the DMA: 101.2 ms memcpy + 66.4 ms copy = 168 ms of serial work per block, which WAS
 * the block time (L192). Filling and copying in chunks makes the cost max(fill,copy)+tail instead
 * of their sum, because chunk i+1 is memcpy'd from the host while chunk i's copy is in flight. */
static VkDevice r2x_dev = VK_NULL_HANDLE;
static VkFence r2x_f[2][64];
static int     r2x_nf[2];
static int     r2x_sent[2];
static size_t  r2x_sentb[2];
static wubumm_vk_ctx_t *r2x_ctx = NULL;
static int r2x_chunked[2];
static VkSemaphore r2x_sem[2];   /* copy-queue -> compute-queue handoff (L197) */   /* was this parity staged in chunks? */

int wubumm_vk_r2x_reserve(wubumm_vk_ctx_t *ctx, size_t bytes) {
    r2x_ctx = ctx;
    if (r2x_buf && r2x_cap >= bytes) return 0;
    if (r2x_buf) {
        vkUnmapMemory(ctx->device, r2x_mem);
        vkDestroyBuffer(ctx->device, r2x_buf, NULL);
        vkFreeMemory(ctx->device, r2x_mem, NULL);
        r2x_buf = VK_NULL_HANDLE; r2x_mem = VK_NULL_HANDLE; r2x_map = NULL; r2x_cap = 0;
    }
    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    set_staging_sharing(ctx, &bi, fams_stg);
    /* The staging buffer is the SOURCE of every replay copy, and the replay runs on the copy queue.
     * Leaving sharingMode unset means EXCLUSIVE (0), i.e. owned by the compute family, so reading it
     * from a queue in another family is undefined behaviour - which is exactly what turned
     * H3_DMA_QUEUE=1 into 00efeb5b instead of 4a18d01e. */
    {   uint32_t fams2[2] = { ctx->queue_family, ctx->copy_family };
        if (fams2[0] != fams2[1]) {
            bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
            bi.queueFamilyIndexCount = 2;
            bi.pQueueFamilyIndices = fams2;
        }
    }
    if (vkCreateBuffer(ctx->device, &bi, NULL, &r2x_buf) != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, r2x_buf, &mr);
    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                       | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX)
        ai.memoryTypeIndex = find_mem_type(ctx->physical, mr.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) {
        fprintf(stderr, "R2X: FAIL no HOST_VISIBLE memtype for %.0f MB (BAR is the only host-visible "
                        "heap here) - falling back to direct mapped writes\n", bytes / 1048576.0);
        return -1;
    }
    {   VkResult ar = vkAllocateMemory(ctx->device, &ai, NULL, &r2x_mem);
        if (ar != VK_SUCCESS) {
            fprintf(stderr, "R2X: FAIL vkAllocateMemory(%.0f MB memtype %u) = %d - falling back to "
                            "direct mapped writes\n", bytes / 1048576.0, ai.memoryTypeIndex, (int)ar);
            return -1;
        }
    }
    if (vkBindBufferMemory(ctx->device, r2x_buf, r2x_mem, 0) != VK_SUCCESS) return -1;
    if (vkMapMemory(ctx->device, r2x_mem, 0, VK_WHOLE_SIZE, 0, &r2x_map) != VK_SUCCESS) return -1;
    r2x_cap = bytes; r2x_used[0] = r2x_used[1] = 0;
    {   VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mp);
        VkMemoryPropertyFlags f = mp.memoryTypes[ai.memoryTypeIndex].propertyFlags;
        fprintf(stderr, "R2X: staging %.0f MB memtype %u%s%s%s (VRAM untouched: no DEVICE_LOCAL)\n",
                bytes / 1048576.0, ai.memoryTypeIndex,
                (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? " HOST_VISIBLE" : "",
                (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? " COHERENT" : "",
                (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? " DEVICE_LOCAL(!)" : "");
        fprintf(stderr, "R2X:   HOST_CACHED=%d  (0 means the copy writes through uncached memory)\n",
                (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 1 : 0);
        for (uint32_t ti = 0; ti < mp.memoryTypeCount; ti++) {
            VkMemoryPropertyFlags ff = mp.memoryTypes[ti].propertyFlags;
            if (!(ff & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            fprintf(stderr, "R2X:   type %u heap %u: %s%s%s%s\n", ti, mp.memoryTypes[ti].heapIndex,
                    (ff & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? "COHERENT " : "",
                    (ff & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? "CACHED " : "",
                    (ff & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "DEVICE_LOCAL " : "",
                    (ff & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) ? "LAZY " : "");
        } }
    return 0;
}

void wubumm_vk_r2x_set_parity(int parity) { r2x_parity = parity & 1; }
static volatile LONG r2x_lock = 0;
static void r2x_lock_acq(void) { while (InterlockedCompareExchange(&r2x_lock, 1, 0)) Sleep(0); }
static void r2x_unlock_acq(void) { InterlockedExchange(&r2x_lock, 0); }

void wubumm_vk_r2x_stage_begin(int parity) {
    r2x_parity = parity & 1;
    r2x_n[r2x_parity] = 0;
    /* Each parity stages into ITS OWN half of the double-sized buffer. Resetting to 0 meant both
     * parities wrote the same region starting at r2x_map+0, so the two in-flight blocks aliased in
     * staging and the plan for a parity pointed at bytes another block had already overwritten.
     * Invisible while only one block was ever in flight, fatal as soon as slot rotation let the
     * prefetch run ahead - exactly the slots>=2 divergence. */
    r2x_used[r2x_parity] = (size_t)r2x_parity * (r2x_cap / 2);
    r2x_ready[r2x_parity] = 0;
    /* Never clear a parity whose copies are still outstanding: wait for them first. */
    wubumm_vk_r2x_wait(r2x_parity);
    r2x_sent[r2x_parity] = 0;
    r2x_sentb[r2x_parity] = 0;
}
/* Submit items [from,to) of parity p to the copy queue, asynchronously, and remember the fence.
 * Identical clamping rules to wubumm_vk_r2x_replay, which must stay in step with this. */
static int r2x_submit_chunk_sig(wubumm_vk_ctx_t *ctx, int p, int from, int to, VkSemaphore sig) {
    if (to <= from || !r2x_buf) return 0;
    if (r2x_nf[p] >= 64) return -1;
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = copy_pool_get(ctx);
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(ctx->device, &cai, &cmd) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    for (int i = from; i < to; i++) {
        VkBufferCopy c;
        c.srcOffset = r2x_plan[p][i].src_off;
        c.dstOffset = (VkDeviceSize)r2x_plan[p][i].dst->offset + r2x_plan[p][i].dst_off;
        c.size      = r2x_plan[p][i].size;
        {   const VkDeviceSize room = r2x_plan[p][i].dst->alloc
                                     ? (VkDeviceSize)r2x_plan[p][i].dst->alloc
                                     : (VkDeviceSize)r2x_plan[p][i].dst->offset +
                                       (VkDeviceSize)r2x_plan[p][i].dst->size;
            if (room && c.dstOffset + c.size > room) {
                const VkDeviceSize keep = (room > c.dstOffset) ? room - c.dstOffset : 0;
                if (c.size != keep) {   /* a shortened copy is a silent correctness loss: say so */
                    static int clamp_warned = 0;
                    if (clamp_warned < 6) {
                        fprintf(stderr, "R2X-CLAMP: item %d size %llu -> %llu (room %llu, dstOff %llu, alloc %d)\n",
                                i, (unsigned long long)c.size, (unsigned long long)keep,
                                (unsigned long long)room, (unsigned long long)c.dstOffset,
                                r2x_plan[p][i].dst->alloc);
                        clamp_warned++;
                    }
                }
                c.size = keep;
            }
            if (!c.size) continue; }
        vkCmdCopyBuffer(cmd, r2x_buf, r2x_plan[p][i].dst->buffer, 1, &c);
    }
    /* NO BARRIER PER CHUNK (L196 test). A barrier here declares a compute-stage dependency for
     * buffers whose remaining chunks have not been copied yet, while the compute queue may already
     * have work queued ahead of them. The dependency is published once, in r2x_submit_barrier, after
     * the final chunk. */
    vkEndCommandBuffer(cmd);
    VkFenceCreateInfo fi = {0};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(ctx->device, &fi, NULL, &fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (sig != VK_NULL_HANDLE) { si.signalSemaphoreCount = 1; si.pSignalSemaphores = &sig; }
    submit_locked(ctx->copy_queue, 1, &si, fence);
    r2x_dev = ctx->device;
    r2x_lock_acq();
    /* The fence array is bounded at 64. Dropping the excess (the old behaviour) meant copies whose
     * fence was never recorded were never waited on and could still be in flight when compute ran -
     * a silent, deterministic corruption of exactly the staged weights. Drain instead of dropping. */
    if (r2x_nf[p] >= 64) {
        vkWaitForFences(ctx->device, (uint32_t)r2x_nf[p], r2x_f[p], VK_TRUE, UINT64_MAX);
        for (int k = 0; k < r2x_nf[p]; k++) vkDestroyFence(ctx->device, r2x_f[p][k], NULL);
        r2x_nf[p] = 0;
    }
    r2x_f[p][r2x_nf[p]++] = fence;
    r2x_unlock_acq();
    return 0;
}

static int r2x_submit_chunk(wubumm_vk_ctx_t *ctx, int p, int from, int to) {
    return r2x_submit_chunk_sig(ctx, p, from, to, VK_NULL_HANDLE);
}

/* The single dependency for the whole chunked block: an empty submit that publishes every chunk's
 * writes to the compute stage at once, exactly like the one-shot replay's trailing barrier. */
static int r2x_submit_barrier(wubumm_vk_ctx_t *ctx, int p) {
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = copy_pool_get(ctx);
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(ctx->device, &cai, &cmd) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkMemoryBarrier mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    vkEndCommandBuffer(cmd);
    VkFenceCreateInfo fi = {0};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(ctx->device, &fi, NULL, &fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    submit_locked(ctx->copy_queue, 1, &si, fence);
    r2x_dev = ctx->device;
    r2x_lock_acq();
    /* The fence array is bounded at 64. Dropping the excess (the old behaviour) meant copies whose
     * fence was never recorded were never waited on and could still be in flight when compute ran -
     * a silent, deterministic corruption of exactly the staged weights. Drain instead of dropping. */
    if (r2x_nf[p] >= 64) {
        vkWaitForFences(ctx->device, (uint32_t)r2x_nf[p], r2x_f[p], VK_TRUE, UINT64_MAX);
        for (int k = 0; k < r2x_nf[p]; k++) vkDestroyFence(ctx->device, r2x_f[p][k], NULL);
        r2x_nf[p] = 0;
    }
    r2x_f[p][r2x_nf[p]++] = fence;
    r2x_unlock_acq();
    return 0;
}

/* A parity is chunked only when the chunk path is enabled for it. This exists to bisect the
 * 0.9836 error by whole parities: if chunking parity 0 only moves half the trajectory, the defect
 * is in the chunk path itself; if it changes nothing, the defect is in how the two parities meet. */
static int r2x_chunk_ok(int p) {
    const char *m = getenv("H3_R2X_CHUNK");
    if (!m || !m[0] || (m[0] == '0' && m[1] == '\0')) return 0;
    if (getenv("H3_R2X_CHUNK_P0")) return p == 0;
    if (getenv("H3_R2X_CHUNK_P1")) return p == 1;
    return 1;
}
int wubumm_vk_r2x_chunked(int parity) { return r2x_chunked[parity & 1]; }

int wubumm_vk_r2x_stage_add(wubumm_vk_buf_t *dst, size_t dst_off, const void *data, size_t size) {
    int p = r2x_parity;
    if (!dst) { fprintf(stderr, "STAGEADD-NULLDST parity=%d size=%llu dst_off=%llu mode=%d\n", p, (unsigned long long)size, (unsigned long long)dst_off, wubumm_vk_r2x_mode); }
    if (r2x_n[p] >= R2X_MAX_ITEMS) { fprintf(stderr, "R2X: plan overflow\n"); return -1; }
    if (r2x_used[p] + size > (size_t)(p + 1) * (r2x_cap / 2)) { fprintf(stderr, "R2X: staging overflow (+%.0f MB)\n", (r2x_used[p] + size) / 1048576.0); return -1; }
    /* 8-worker copy: single-threaded memcpy into host-visible memory measured 288-314 ms
     * per block (R2X-SPLIT) against 75 ms for the threaded path. */
    stg_copy_run((char *)r2x_map + r2x_used[p], data, size);
    r2x_plan[p][r2x_n[p]].dst = dst;
    r2x_plan[p][r2x_n[p]].dst_off = dst_off;
    r2x_plan[p][r2x_n[p]].size = size;
    r2x_plan[p][r2x_n[p]].src_off = r2x_used[p];
    r2x_n[p]++;
    r2x_used[p] += size;
    /* Fill chunk, copy chunk: while this thread memcpys the next slice the copy engine drains the
     * previous one. Without this the two jobs were strictly serial (L192: 101+66=168 ms/block, the
     * block time). Chunk size defaults to 96 MB; H3_R2X_CHUNK=<MB> overrides, H3_R2X_CHUNK=0 off. */
    if (r2x_chunk_ok(p)) {
        static size_t chunk_bytes = 0;
        if (!chunk_bytes) {
            const int mb = atoi(getenv("H3_R2X_CHUNK"));
            chunk_bytes = (size_t)(mb > 0 ? mb : 96) << 20;
        }
        if (chunk_bytes && r2x_used[p] - r2x_sentb[p] >= chunk_bytes) {
            r2x_submit_chunk(r2x_ctx, p, r2x_sent[p], r2x_n[p]);
            r2x_sent[p] = r2x_n[p];
            r2x_sentb[p] = r2x_used[p];
        }
    }
    return 0;
}
/* The slot that the WRITE side filled for this parity. The read side must use this exact value
 * rather than recomputing it from its own block index: the prefetch thread stages block n+1 (and
 * decides a slot from that block) while the main thread computes block n, so two independent
 * derivations of "the slot for this parity" disagree as soon as there is more than one slot. At one
 * slot both derivations are 0, which is why slots=1 was bit-identical and slots>=2 were not. */
static int r2x_slot[2] = {0, 0};
static VkFence r2x_fence[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};


/* Slot-range audit. The caller sets the byte range the CURRENT block is allowed to read from the
 * hive; every binding large enough to be a weight tensor must fall inside it. Mechanical test for
 * L180's conclusion - that some consumer reads slot 0 whatever slot the block owns - and it names
 * the binding instead of leaving me to guess. */
/* THREAD-LOCAL for the same reason as r2x_parity: the prefetch thread prepares block n+1 and would
 * otherwise overwrite the range the main thread is auditing block n against. My first version used
 * plain globals and produced 1,272 "violations" that were all false - the gemm print showed
 * FG_BY(1)=770,703,360 and the correct 1,078,984,704 destination at the same moment the audit
 * claimed a slot-0 read. Sixth time my instrument lied; the engine has been right every time. */
#if defined(_MSC_VER)
__declspec(thread) size_t wubumm_audit_lo = 0, wubumm_audit_hi = 0;
__declspec(thread) int    wubumm_audit_on = 0;
#else
_Thread_local size_t wubumm_audit_lo = 0, wubumm_audit_hi = 0;
_Thread_local int    wubumm_audit_on = 0;
#endif
void wubumm_vk_r2x_set_slot(int slot) { r2x_slot[r2x_parity & 1] = slot; }
int  wubumm_vk_r2x_get_slot(int parity) { return r2x_slot[parity & 1]; }
int  wubumm_vk_r2x_wait(int parity) {
    /* Drains EVERY fence recorded for this parity and is idempotent, so it is safe for both the
     * consumer (about to use the data) and for stage_begin (about to reuse the staging region).
     * L193: the list used to be reset by stage_begin without waiting, which either discarded
     * fences that had never been waited (unsynchronised copy -> a8880b40) or destroyed them twice
     * (segfault). Ownership now lives in the list itself, and every access is under the lock
     * because the prefetch thread stages block n+1 while the main thread computes block n. */
    const int q = parity & 1;
    r2x_lock_acq();
    VkFence f[64];
    int n = r2x_nf[q];
    for (int i = 0; i < n; i++) { f[i] = r2x_f[q][i]; r2x_f[q][i] = VK_NULL_HANDLE; }
    r2x_nf[q] = 0;
    VkFence legacy = r2x_fence[q];
    r2x_fence[q] = VK_NULL_HANDLE;
    r2x_unlock_acq();
    if (r2x_dev == VK_NULL_HANDLE) return 0;
    for (int i = 0; i < n; i++) {
        if (f[i] == VK_NULL_HANDLE) continue;
        vkWaitForFences(r2x_dev, 1, &f[i], VK_TRUE, 300000000000ULL);
        vkDestroyFence(r2x_dev, f[i], NULL);
    }
    if (legacy != VK_NULL_HANDLE) {
        vkWaitForFences(r2x_dev, 1, &legacy, VK_TRUE, 300000000000ULL);
        vkDestroyFence(r2x_dev, legacy, NULL);
    }
    return 0;
}
void wubumm_vk_r2x_stage_end(int parity) {
    const int p = parity & 1;
    r2x_chunked[p] = r2x_chunk_ok(p);
    if (r2x_chunked[p]) {
        if (r2x_sem[p] == VK_NULL_HANDLE && r2x_ctx) {
            VkSemaphoreCreateInfo sci = {0};
            sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            vkCreateSemaphore(r2x_ctx->device, &sci, NULL, &r2x_sem[p]);
        }
        if (r2x_sent[p] < r2x_n[p]) {
            /* the LAST chunk signals; same-queue ordering means its completion implies the rest */
            r2x_submit_chunk_sig(r2x_ctx, p, r2x_sent[p], r2x_n[p], r2x_sem[p]);
            r2x_sent[p] = r2x_n[p];
        }
        r2x_submit_barrier(r2x_ctx, p);
    }
    r2x_ready[p] = 1;
}
int  wubumm_vk_r2x_stage_ready(int parity) { return r2x_ready[parity & 1]; }

int wubumm_vk_r2x_replay(wubumm_vk_ctx_t *ctx, int parity) {
    int p = parity & 1;
    if (!r2x_buf || r2x_n[p] == 0) return 0;
    if (!r2x_ready[p]) { fprintf(stderr, "R2X: replay before stage (parity %d)\n", p); return -1; }
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = copy_pool_get(ctx);
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(ctx->device, &cai, &cmd) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    size_t bytes = 0;
    for (int i = 0; i < r2x_n[p]; i++) {
        if (!r2x_plan[p][i].dst) {
            /* NULL dst in plan = a stage-mode upload whose destination buffer pointer was
             * NULL on the staging (worker) thread. Name the item instead of segfaulting
             * on dst->offset (the 0x40 read that killed R2X0293 runs). */
            fprintf(stderr, "R2X-NULLDST: parity %d item %d/%d size=%llu src_off=%llu dst_off=%llu -- SKIPPED (weights missing!)\n",
                    p, i, r2x_n[p], (unsigned long long)r2x_plan[p][i].size,
                    (unsigned long long)r2x_plan[p][i].src_off, (unsigned long long)r2x_plan[p][i].dst_off);
            continue;
        }
        VkBufferCopy c;
        c.srcOffset = r2x_plan[p][i].src_off;
        /* The destination's OWN offset plus the intra-buffer offset. Without the first term a
         * view into a shared buffer received every tensor at its base, so with the hive all four
         * per-block tensors overwrote the qkv region and the latent came out f00c00ad instead of
         * 4a18d01e - while the separate-buffer version was correct only because offset was 0. */
        c.dstOffset = (VkDeviceSize)r2x_plan[p][i].dst->offset + r2x_plan[p][i].dst_off;
        c.size      = r2x_plan[p][i].size;
        /* A view must not describe more than the buffer holds from its offset. `size` is a LENGTH
         * that begins at `offset`, so the extent available is offset + size - NOT size alone.
         * Comparing an absolute dstOffset against the bare length silently zeroed every hive view
         * copy (offset 308 MB vs length 154 MB -> size 0 -> continue), so the FFN weights were
         * refreshed for block 0 only and every later block ran on stale data. */
        {   const VkDeviceSize room = r2x_plan[p][i].dst->alloc
                                     ? (VkDeviceSize)r2x_plan[p][i].dst->alloc
                                     : (VkDeviceSize)r2x_plan[p][i].dst->offset +
                                       (VkDeviceSize)r2x_plan[p][i].dst->size;
            if (room && c.dstOffset + c.size > room) {
                const VkDeviceSize keep = (room > c.dstOffset) ? room - c.dstOffset : 0;
                if (c.size != keep) {   /* a shortened copy is a silent correctness loss: say so */
                    static int clamp_warned = 0;
                    if (clamp_warned < 6) {
                        fprintf(stderr, "R2X-CLAMP: item %d size %llu -> %llu (room %llu, dstOff %llu, alloc %d)\n",
                                i, (unsigned long long)c.size, (unsigned long long)keep,
                                (unsigned long long)room, (unsigned long long)c.dstOffset,
                                r2x_plan[p][i].dst->alloc);
                        clamp_warned++;
                    }
                }
                c.size = keep;
            }
            if (!c.size) continue; }
        vkCmdCopyBuffer(cmd, r2x_buf, r2x_plan[p][i].dst->buffer, 1, &c);
        bytes += c.size;
    }
    VkMemoryBarrier mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    vkEndCommandBuffer(cmd);
    VkFenceCreateInfo fi = {0};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(ctx->device, &fi, NULL, &fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    double t0 = up_now_ms();
    submit_locked(ctx->copy_queue, 1, &si, fence);
    /* DEFERRED WAIT (H3_ASYNC_R2X): submit and return. The prefetch thread lands block n+1 in its
     * own slot while the main thread computes block n; the wait happens only when that block is
     * about to be used (wubumm_vk_r2x_wait). This is the overlap the ring exists for, and its
     * proven slot-independence is what makes a wrong hash here a scheduling bug by definition. */
    if (getenv("H3_ASYNC_R2X")) { r2x_dev = ctx->device; r2x_fence[p] = fence; return 0; }
    vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, 300000000000ULL);
    double dt = up_now_ms() - t0;
    vkDestroyFence(ctx->device, fence, NULL);
    vkFreeCommandBuffers(ctx->device, ctx->copy_pool, 1, &cmd);
    if (getenv("H3_R2X_VERBOSE"))
        fprintf(stderr, "R2X: replayed %d copies, %.0f MB in %.1f ms\n", r2x_n[p], bytes / 1048576.0, dt);
    if (getenv("H3_DUMP_PLAN")) {
        /* What this replay actually moved, and WHERE it landed in device memory. L175 showed the
         * FFN regions never change after block 0; this distinguishes "the item was never recorded"
         * from "it was recorded but resolves to the wrong destination". */
        size_t lo = (size_t)-1, hi = 0;
        for (int i = 0; i < r2x_n[p]; i++) {
            const size_t a = (size_t)r2x_plan[p][i].dst->offset + r2x_plan[p][i].dst_off;
            if (a < lo) lo = a;
            if (a + r2x_plan[p][i].size > hi) hi = a + r2x_plan[p][i].size;
        }
        fprintf(stderr, "PLAN p=%d n=%d bytes=%.1fMB dst=[%llu..%llu] ready=%d\n",
                p, r2x_n[p], bytes / 1048576.0,
                (unsigned long long)(lo == (size_t)-1 ? 0 : lo), (unsigned long long)hi, r2x_ready[p]);
        if (getenv("H3_DUMP_PLAN_ITEMS")) {
            for (int i = 0; i < r2x_n[p]; i++)
                fprintf(stderr, "  ITEM %d: buf=%llx base=%llu dst_off=%llu size=%llu\n", i,
                        (unsigned long long)(uintptr_t)r2x_plan[p][i].dst->buffer,
                        (unsigned long long)r2x_plan[p][i].dst->offset,
                        (unsigned long long)r2x_plan[p][i].dst_off,
                        (unsigned long long)r2x_plan[p][i].size);
        }
    }
    r2x_ready[p] = 0;
    return 0;
}


/* ===========================================================================
 * Host-memory import — let the GPU accelerate the *copy itself*.
 *
 * The safetensors file is mmap'd, so its bytes are already in the page cache.
 * VK_EXT_external_memory_host lets us wrap that mapping in a VkBuffer and DMA
 * straight out of it: no CPU memcpy, no staging region, and one DRAM crossing
 * instead of two. This is the difference between "the CPU feeds the GPU" and
 * "the GPU is the accelerator".
 *
 * Cache keyed on the 4096-aligned base pointer, so each tensor is imported once
 * and reused for all 50 blocks.
 * =========================================================================== */
typedef struct {
    const void *base; size_t size;
    VkBuffer buf; VkDeviceMemory mem;
    wubumm_vk_buf_t view;
} hostimp_t;
#define HOSTIMP_MAX 96
static hostimp_t hostimp[HOSTIMP_MAX];
static int n_hostimp = 0;
int wubumm_vk_hostimp_on = 0;
static uint64_t hostimp_align = 4096;
uint64_t wubumm_vk_hostimp_alignment(void) { return hostimp_align; }
void wubumm_vk_hostimp_set_alignment(uint64_t a) { if (a) hostimp_align = a; }
int wubumm_vk_hostimp_count(void) { return n_hostimp; }

/* Returns a buffer view whose ->buffer is the imported region and reports the byte offset
 * from the start of that buffer to `ptr`. NULL if the import is unavailable. */
const wubumm_vk_buf_t *wubumm_vk_hostimp_get(wubumm_vk_ctx_t *ctx, const void *ptr,
                                             size_t size, size_t *head_out) {
    uintptr_t a = (uintptr_t)hostimp_align;
    const char *base = (const char *)((uintptr_t)ptr & ~(a - 1));
    size_t head = (size_t)((const char *)ptr - base);
    size_t need = head + size;
    for (int i = 0; i < n_hostimp; i++)
        if (hostimp[i].base == (const void *)base && hostimp[i].size >= need) {
            if (head_out) *head_out = head;
            return &hostimp[i].view;
        }
    if (n_hostimp >= HOSTIMP_MAX) return NULL;

    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = need;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    set_staging_sharing(ctx, &bi, fams_stg);
    /* When the copy queue lives in a different family, the buffer must be CONCURRENT across both or
     * every transfer would need a queue-family ownership release/acquire pair. CONCURRENT is the
     * correct trade here: the buffers are streamed, not render targets. */
    uint32_t fams[2] = { ctx->queue_family, ctx->copy_family };
    if (fams[0] != fams[1]) {
        bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bi.queueFamilyIndexCount = 2;
        bi.pQueueFamilyIndices = fams;
    } else bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(ctx->device, &bi, NULL, &buf) != VK_SUCCESS) {
        fprintf(stderr, "HOSTIMP: vkCreateBuffer FAILED (%.0f MB)\n", need / 1048576.0); return NULL; }

    PFN_vkGetMemoryHostPointerPropertiesEXT pget =
        (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(ctx->device,
                                                                     "vkGetMemoryHostPointerPropertiesEXT");
    if (!pget) return NULL;
    VkMemoryHostPointerPropertiesEXT hpp = {0};
    hpp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    if (pget(ctx->device,
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, base, &hpp) != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        return NULL;
    }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, buf, &mr);
    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mem_type(ctx->physical, hpp.memoryTypeBits & mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) {
        fprintf(stderr, "HOSTIMP: no memory type for import (hpp.bits=0x%x mr.bits=0x%x, %.0f MB)\n",
                hpp.memoryTypeBits, mr.memoryTypeBits, need / 1048576.0);
        vkDestroyBuffer(ctx->device, buf, NULL); return NULL; }
    VkImportMemoryHostPointerInfoEXT imp = {0};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = (void *)base;
    ai.pNext = &imp;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    { VkResult ar = vkAllocateMemory(ctx->device, &ai, NULL, &mem);
      if (ar != VK_SUCCESS) {
        fprintf(stderr, "HOSTIMP: vkAllocateMemory FAILED %d (%.0f MB, memtype %u)\n",
                (int)ar, need / 1048576.0, ai.memoryTypeIndex);
        vkDestroyBuffer(ctx->device, buf, NULL);
        return NULL;
      } }
    if (vkBindBufferMemory(ctx->device, buf, mem, 0) != VK_SUCCESS) {
        vkFreeMemory(ctx->device, mem, NULL); vkDestroyBuffer(ctx->device, buf, NULL);
        return NULL;
    }
    hostimp[n_hostimp].base = (const void *)base;
    hostimp[n_hostimp].size = need;
    hostimp[n_hostimp].buf = buf;
    hostimp[n_hostimp].mem = mem;
    hostimp[n_hostimp].view.buffer = buf;
    hostimp[n_hostimp].view.offset = 0;
    hostimp[n_hostimp].view.size = need;
    n_hostimp++;
    if (getenv("H3_HOSTIMP_VERBOSE"))
        fprintf(stderr, "HOSTIMP: imported %.1f MB at %p (memtype %u)\n", need / 1048576.0, base, ai.memoryTypeIndex);
    if (head_out) *head_out = head;
    return &hostimp[n_hostimp - 1].view;
}


/* Isolated host-import test: can the copy engine read plain host RAM at link speed,
 * and does it return the right bytes? Reported as GB/s plus an exact byte comparison. */
int wubumm_vk_probe_hostimp(wubumm_vk_ctx_t *ctx, size_t bytes) {
    unsigned char *src = (unsigned char *)malloc(bytes);
    if (!src) { fprintf(stderr, "HOSTIMP-PROBE: malloc failed\n"); return -1; }
    for (size_t i = 0; i < bytes; i++) src[i] = (unsigned char)(i * 31 + (i >> 8));
    size_t head = 0;
    const wubumm_vk_buf_t *imp = wubumm_vk_hostimp_get(ctx, src, bytes, &head);
    if (!imp) { fprintf(stderr, "HOSTIMP-PROBE: import failed (%.0f MB)\n", bytes / 1048576.0); free(src); return -1; }
    wubumm_vk_buf_t *dst = wubumm_vk_buf_create(ctx, bytes, 0);
    if (!dst) { fprintf(stderr, "HOSTIMP-PROBE: dst create failed\n"); free(src); return -1; }
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = copy_pool_get(ctx); cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy cp; cp.srcOffset = head; cp.dstOffset = 0; cp.size = bytes;
    vkCmdCopyBuffer(cmd, imp->buffer, dst->buffer, 1, &cp);
    vkEndCommandBuffer(cmd);
    VkFenceCreateInfo fi = {0}; fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(ctx->device, &fi, NULL, &fence);
    VkSubmitInfo si = {0}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    double t0 = up_now_ms();
    submit_locked(ctx->copy_queue, 1, &si, fence);
    vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, 60000000000ULL);
    double dt = up_now_ms() - t0;
    unsigned char *back = (unsigned char *)malloc(bytes);
    wubumm_vk_buf_download(ctx, dst, back, bytes);
    size_t bad = 0, firstbad = (size_t)-1;
    for (size_t i = 0; i < bytes; i++) if (back[i] != src[i]) { if (!bad) firstbad = i; bad++; }
    fprintf(stderr, "HOSTIMP-PROBE: %.0f MB in %.1f ms = %.2f GB/s, mismatched bytes %zu%s%zu\n",
            bytes / 1048576.0, dt, (bytes / 1e9) / (dt / 1000.0), bad,
            bad ? " first at " : "", bad ? firstbad : 0);
    free(back); free(src);
    vkDestroyFence(ctx->device, fence, NULL);
    vkFreeCommandBuffers(ctx->device, ctx->copy_pool, 1, &cmd);
    wubumm_vk_buf_destroy(ctx, dst);
    return 0;
}

/* Per-thread upload command pool. VkCommandPool is NOT thread-safe: recording from the same pool on
 * two threads (prefetch upload vs main compute) corrupts the pool and surfaces as
 * VK_ERROR_DEVICE_LOST. Every thread that records must get its own, so this is lazily created per
 * thread and the TLS handle makes each thread allocate exactly once. */
static VkCommandPool up_pool_get(wubumm_vk_ctx_t *ctx) {
    if (upload_pool == VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo upi = {0};
        upi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        upi.queueFamilyIndex = ctx->queue_family;
        upi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(ctx->device, &upi, NULL, &upload_pool) != VK_SUCCESS) {
            fprintf(stderr, "VK-UPLOAD: per-thread pool create failed; sharing ctx->cmd_pool (main thread only)\n");
            upload_pool = ctx->cmd_pool;
        }
    }
    return upload_pool;
}

static void up_wait_slot(int sl);  /* defined below with the ring machinery */

void wubumm_vk_upload_begin(wubumm_vk_ctx_t *ctx) {
    if (wubumm_vk_r2x_mode != 0) return;   /* stage: no Vulkan; replay: nothing to record */
    (void)up_pool_get(ctx);   /* this thread's own pool, created once */
    upload_stg_used = 0;
    upload_count = 0;
    if (up_pipe_on() && up_cap > 0) {
        if (!up_cmd[0]) {
            VkCommandBufferAllocateInfo pcai = {0};
            pcai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            pcai.commandPool = upload_pool;
            pcai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            pcai.commandBufferCount = UP_RING;
            vkAllocateCommandBuffers(ctx->device, &pcai, up_cmd);
            up_slot = 0;
        }
        upload_stg_used = 0;
        upload_count = 0;
        if (!up_recording) {
            /* Entering a slot that was submitted on an earlier flush: wait only THIS
             * slot's fence (submitted two flushes ago; long complete in steady state),
             * then Reset+Begin is legal (see the note in up_flush). The ring walks
             * continuously across blocks — upload_end no longer drains it. */
            up_wait_slot(up_slot);
            vkResetCommandBuffer(up_cmd[up_slot], 0);
            VkCommandBufferBeginInfo pbbi = {0};
            pbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            pbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(up_cmd[up_slot], &pbbi);
            up_recording = 1;
            up_pending = 0;
        }
        upload_cmd = up_cmd[up_slot];
        return;
    }
    if (!upload_cmd) {
        /* persistent staging + one reusable command buffer */
        if (upload_stg_alloc(ctx, (size_t)80 << 20) != 0)
            fprintf(stderr, "VK-UPLOAD: staging alloc failed\n");
        VkCommandBufferAllocateInfo cai = {0};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = work_pool_get(ctx);
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        vkAllocateCommandBuffers(ctx->device, &cai, &upload_cmd);
    }
    VkCommandBufferBeginInfo bbi = {0};
    bbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(upload_cmd, &bbi);
}

/* Parallel staging copy. The host->staging memcpy costs ~167 ms per block (770 MB at
 * ~4.6 GB/s) because it writes into HOST_VISIBLE Vulkan memory, ~3x slower than ordinary RAM
 * (13.2 GB/s measured). Separate write-combine buffers per core can drive that destination in
 * parallel, so H3_STG_THREADS=N splits a large copy across N workers. Default 1 (unchanged). */
typedef struct { const uint8_t *src; uint8_t *dst; size_t bytes; } stg_copy_job_t;

static DWORD WINAPI stg_copy_worker(LPVOID p) {
    stg_copy_job_t *j = (stg_copy_job_t *)p;
    memcpy(j->dst, j->src, j->bytes);
    return 0;
}

static int stg_copy_mt_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("H3_UPLOAD_MT"); v = e && atoi(e) != 0; } return v; }

static int stg_copy_threads(void) {
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("H3_STG_THREADS");
        /* Measured on this box (Ryzen 5 3600, 6c/12t): 1 thread 16830 ms, 4 -> 9434,
         * 8 -> 7666 (plateau: 12 gives 7655, 16 regresses to 7828). 8 is the default. */
        n = e ? atoi(e) : 8;
        if (n < 1) n = 1;
        if (n > 16) n = 16;
    }
    return n;
}

/* Copy src->dst using up to H3_STG_THREADS workers; inline for small copies. */
/* Fixed-size worker arrays below; the requested parallelism must be clamped to their length or the
 * loop writes past the stack. This was the block-1 segfault: stg_copy_threads() reports the machine's
 * core count (more than 16 here), so the first transfer >= 32 MB -- the 115 MB qkv tensor -- corrupted
 * the stack inside this function. It presented as a silent 9-second crash with every size in bounds
 * and no Vulkan error, which is why it survived so many investigations. */
#define STG_MAX_WORKERS 16

static void stg_copy_run(void *dst, const void *src, size_t bytes) {
    int n = stg_copy_threads();
    if (n > STG_MAX_WORKERS) n = STG_MAX_WORKERS;
    if (n <= 1 || bytes < (32u << 20)) { memcpy(dst, src, bytes); return; }
    HANDLE th[STG_MAX_WORKERS];
    stg_copy_job_t job[STG_MAX_WORKERS];
    for (int i = 0; i < STG_MAX_WORKERS; i++) th[i] = NULL;
    size_t chunk = bytes / (size_t)n;
    for (int i = 0; i < n; i++) {
        job[i].src = (const uint8_t *)src + (size_t)i * chunk;
        job[i].dst = (uint8_t *)dst + (size_t)i * chunk;
        job[i].bytes = (i == n - 1) ? bytes - (size_t)i * chunk : chunk;
        th[i] = CreateThread(NULL, 0, stg_copy_worker, &job[i], 0, NULL);
        if (!th[i]) memcpy(job[i].dst, job[i].src, job[i].bytes);  /* run inline */
    }
    for (int i = 0; i < n; i++) if (th[i]) { WaitForSingleObject(th[i], INFINITE); CloseHandle(th[i]); }
}

static int up_pipe_on(void) {
    if (up_pipe < 0) {
        /* Default ON. Measured on the 2-step run: submit+wait 6467 -> 3799 ms and wall
         * 70.2 -> 67.9 s, latent byte-identical. Staging cost rises 7806 -> 8422 ms because
         * the host copy now shares DRAM with the in-flight DMA read, and 770 MB written +
         * 770 MB read at 13.2 GB/s = 117 ms/block is the floor for this scheme (we measure
         * 122 ms). H3_UPLOAD_PIPE=0 restores the serialised path. */
        const char *e = getenv("H3_UPLOAD_PIPE");
        up_pipe = (e && atoi(e) == 0) ? 0 : 1;
    }
    return up_pipe;
}

static void up_wait_slot(int sl) {
    if (up_flight[sl] && up_fence[sl]) {
        double g0 = up_now_ms();
        vkWaitForFences(upload_dev, 1, &up_fence[sl], VK_TRUE, 60000000000ULL);
        up_gpu_ms += up_now_ms() - g0;
        vkResetFences(upload_dev, 1, &up_fence[sl]);
        up_flight[sl] = 0;
    }
}

/* Submit the region being filled, then flip to the other and make sure it is free. */
static void up_flush(wubumm_vk_ctx_t *ctx) {
    (void)ctx;
    /* An empty flush must NOT return with the command buffer still recording: the ring would later
     * call vkBeginCommandBuffer on it, which is undefined behaviour (and the Reset above only papers
     * over it). Nothing to submit means nothing to close either - the Reset at the next Begin handles
     * the state - so just drop the pending marker. */
    if (!up_pending) return;
    VkCommandBuffer cb = up_cmd[up_slot];
    vkEndCommandBuffer(cb);
    if (!up_fence[up_slot]) {
        VkFenceCreateInfo fi = {0};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vkCreateFence(upload_dev, &fi, NULL, &up_fence[up_slot]);
    }
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    submit_lock();
    submit_locked(upload_queue, 1, &si, up_fence[up_slot]);
    submit_unlock();
    up_flight[up_slot] = 1;
    up_pending = 0;
    up_slot = (up_slot + 1) % UP_RING;   /* walk the whole ring, not just the low bit */
    up_wait_slot(up_slot);          /* cannot overwrite a region still being read */
    VkCommandBufferBeginInfo bbi = {0};
    bbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(up_cmd[up_slot], 0);   /* see the note at the first Begin: up_flush() can
                                                 * return with the buffer still recording */
    vkBeginCommandBuffer(up_cmd[up_slot], &bbi);
    up_recording = 1;
    upload_cmd = up_cmd[up_slot];
    upload_stg_used = 0;
}

/* STREAMING-STORE UPLOAD INTO WRITE-COMBINED BAR MEMORY.
 *
 * The weight buffers are created HOST_VISIBLE|DEVICE_LOCAL and mapped, so this path is a plain
 * memcpy into write-combined PCIe memory. A normal memcpy there performs a read-for-ownership of
 * every destination line before writing it - a DRAM round trip the device never asked for - which is
 * why it measured 183.8 MB in ~94 ms = 1.95 GB/s on a link with several times that headroom.
 * _mm_stream_si128 bypasses the cache and fills whole lines, the standard pattern for host->device
 * uploads. Gated by H3_UPLOAD_NT=1 so the default path stays byte-for-byte what it was until the
 * A/B says otherwise; a latent change would mean the copy semantics broke, not that it got faster. */
static void up_copy_streaming(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t head = (16u - ((uintptr_t)d & 15u)) & 15u;
    if (head > n) head = n;
    if (head) { memcpy(d, s, head); d += head; s += head; n -= head; }
    size_t v = n & ~(size_t)63;
    for (size_t i = 0; i < v; i += 64) {
        __m128i a = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i b = _mm_loadu_si128((const __m128i *)(s + i + 16));
        __m128i c = _mm_loadu_si128((const __m128i *)(s + i + 32));
        __m128i e = _mm_loadu_si128((const __m128i *)(s + i + 48));
        _mm_stream_si128((__m128i *)(d + i), a);
        _mm_stream_si128((__m128i *)(d + i + 16), b);
        _mm_stream_si128((__m128i *)(d + i + 32), c);
        _mm_stream_si128((__m128i *)(d + i + 48), e);
    }
    if (n > v) memcpy(d + v, s + v, n - v);
    _mm_sfence();
}

static int up_nt_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("H3_UPLOAD_NT"); v = e && atoi(e) != 0; }
    return v;
}

void wubumm_vk_upload_add_off(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf,
                              size_t dst_off, const void *data, size_t size) {
    if (wubumm_vk_r2x_mode == 1) { wubumm_vk_r2x_stage_add(buf, dst_off, data, size); return; }
    if (wubumm_vk_r2x_mode == 2) return;
    if (!ctx || !buf || !data || !upload_cmd) return;
    if (buf->mapped) {
        /* H3_UP_BYTES=1: total bytes pushed over the mapped (BAR) path, so the load cost can be
         * stated as a link rate instead of guessed at. */
        char *dstp = (char *)buf->mapped + buf->offset + dst_off;
        if (up_nt_on() && size >= ((size_t)1 << 20)) up_copy_streaming(dstp, data, size);
        /* stg_copy_run already existed (8 workers, measured 16830 -> 7666 ms on this box) but this
         * path never called it, so every weight upload ran single-threaded at ~6 GB/s -- the whole
         * CPU surplus. Gate kept while it is being verified against the latent hash. */
        else if (stg_copy_mt_on() && size >= (32u << 20)) stg_copy_run(dstp, data, size);
        else                                        memcpy(dstp, data, size);
        return;
    }
    if (up_pipe_on() && up_cap > 0 && upload_cmd && upload_stg_ptr) {
        /* Region full? Ship it and continue into the other region.
         * FALSIFIED: chunking this (H3_UP_CHUNK=8 MB) changes nothing (47.5 vs 47.0 ms) because the
         * per-block weights do not come through here at all - they are BAR-mapped DEVICE_LOCAL and
         * take the direct host-write path above. Do not re-try chunking the staging ring. */
        if (upload_stg_used + size > up_cap) up_flush(ctx);
        /* A SINGLE tensor can be larger than the reserved region: the widest MLP matrix
         * (fd x hidden int8) exceeds the region size that reserve() picks for a typical batch.
         * Without this the copy ran off the end of the region and segfaulted (exit 139) with the
         * last log line being the staging allocation -- which is exactly how it presented for
         * hours. No dimensions are written here on purpose: they come from `size` and `up_cap`.
         * Grow AFTER the flush (upload_cmd is fresh) and BEFORE recording, because reallocating
         * while the command buffer holds copies would leave them pointing at a destroyed VkBuffer. */
        if (size > up_cap) {
            /* DRAIN BEFORE GROWING. upload_stg_alloc() destroys and recreates the staging VkBuffer;
             * any copy already RECORDED into the live command buffer still points at the old handle,
             * and vkCmdCopyBuffer against a destroyed buffer is silently dropped - the destination
             * keeps whatever it held. Measured here: the INT8 out_proj matrix arrived in VRAM as
             * 0/4096 nonzero bytes while i8_qkv (115 MB, flushed earlier) was correct, so the
             * dequant faithfully turned zeros into zeros and every block's attention output
             * projected to exactly 0.0000. Submit and wait for both slots first, then grow. */
            if (upload_count) { up_flush(ctx); up_wait_slot(0); up_wait_slot(1); }
            wubumm_vk_upload_reserve(ctx, size);
            if (!upload_stg_ptr || up_cap < size) {
                fprintf(stderr, "UPLOAD: staging region %zu B cannot hold a %zu B tensor\n",
                        up_cap, size);
                return;
            }
        }
        /* GPU-accelerated copy: DMA straight out of the page-cached mapping when the
         * caller's pointer can be imported. No CPU memcpy, no staging, one DRAM crossing. */
        /* Only import LARGE transfers. Small ones (qkw, norms, scales) can be stack or
         * temporary buffers, and the copy is asynchronous: if the frame is gone by the time
         * the DMA engine reads it, we upload garbage. Measured cost of the bug: wrong latent
         * plus 620-816 ms/block. The big weight tensors are mmap-backed and stable, and they
         * are >99% of the bytes, so nothing is lost by staging the small ones. */
        if (wubumm_vk_hostimp_on && size >= ((size_t)4 << 20)) {
            size_t head = 0;
            const wubumm_vk_buf_t *imp = wubumm_vk_hostimp_get(ctx, data, size, &head);
            if (imp) {
                VkBufferCopy hc;
                hc.srcOffset = head;
                hc.dstOffset = (VkDeviceSize)buf->offset + dst_off;   /* view base + intra */
                hc.size = size;
                vkprof_copy_stamp(ctx, upload_cmd);
                vkCmdCopyBuffer(upload_cmd, imp->buffer, buf->buffer, 1, &hc);
                vkprof_copy_stamp(ctx, upload_cmd);
                upload_stg_used += size;   /* keep the region accounting identical */
                upload_count++;
                up_pending++;
                up_flush(ctx);
                return;
            }
        }
        /* up_base[] has exactly two regions. An out-of-range up_slot reads past the array, which is a
         * silent OOB read that segfaults in the middle of the upload path with no other symptom --
         * consistent with the crash landing between the staging map and the copy. */
        if (up_slot < 0 || up_slot >= UP_RING) {
            fprintf(stderr, "UPLOAD: up_slot=%d out of range (expected 0..%d) -- resetting to 0\n", up_slot, UP_RING - 1);
            up_slot = 0;
        }
        int slot_used = up_slot;
        size_t soff = up_base[up_slot] + upload_stg_used;
        /* Bounds check before the host write. A realloc invalidates every offset recorded against the
         * previous mapping, and an out-of-range soff here is a plain heap overflow that presents as a
         * segfault right after the staging log line -- indistinguishable from an allocation failure
         * without this check naming both numbers. */
        if (soff + size > upload_stg_size) {
            fprintf(stderr, "UPLOAD: staged write %zu B at off %zu exceeds region %zu B "
                            "(slot=%d used=%zu base=%zu) -- refusing\n",
                    size, soff, upload_stg_size, up_slot, upload_stg_used, up_base[up_slot]);
            return;
        }
        /* H3_SKIP_STG=1 is a TIMING PROBE ONLY: it records the copy but never fills the
         * staging region, so the latent output is garbage. It prices what removing route R2
         * (page-cache -> staging, ~770 MB/block of DRAM writes) would be worth, before
         * anybody refactors load_block_weights to read straight into the mapping. */
        if (!getenv("H3_SKIP_STG")) {
            double pt0 = up_now_ms();
            /* Trace only on request. These two fprintf calls used to run on every copy - 1100
             * lines and 1100 stderr writes per run, inside the upload hot path. */
            static int stgtrace = -1;
            if (stgtrace < 0) stgtrace = getenv("H3_STGCPY_TRACE") ? 1 : 0;
            if (stgtrace)
                fprintf(stderr, "STGCPY: src=%p dst=%p size=%zu (soff=%zu stg=%zu)\n",
                        data, (void *)((uint8_t *)upload_stg_ptr + soff), size, soff, upload_stg_size);
            /* STAGING HANDOFF HOOK. If the caller already wrote the bytes to this exact staging
             * address, copying them onto themselves is pure waste. This is the hook the
             * "remove the staged copy" work needs: the producer (weight loader / codes reader)
             * fills staging during the previous block's compute and passes the staging pointer as
             * `data` here, and no memcpy happens. Inert today - no caller passes a staging
             * pointer yet - so behaviour is bit-identical until it is wired up. */
            if ((const void *)data != (const void *)((uint8_t *)upload_stg_ptr + soff))
                stg_copy_run((uint8_t*)upload_stg_ptr + soff, data, size);
            if (stgtrace) fprintf(stderr, "STGCPY: done size=%zu\n", size);
            up_cpu_ms += up_now_ms() - pt0;
        }
        VkBufferCopy pcopy = {0};
        pcopy.srcOffset = soff;
        pcopy.dstOffset = (VkDeviceSize)buf->offset + dst_off;   /* view base + intra */
        pcopy.size = size;
        vkprof_copy_stamp(ctx, upload_cmd);
        vkCmdCopyBuffer(upload_cmd, upload_stg_buf, buf->buffer, 1, &pcopy);
        vkprof_copy_stamp(ctx, upload_cmd);
        upload_stg_used += size;
        upload_count++;
        up_pending++;
        /* Ship this tensor immediately so its transfer overlaps the next tensor's host
         * copy. With two regions and one submit per tensor the copy and the bus run
         * concurrently; flushing only on overflow put the single split at the end of the
         * batch, where there was nothing left to overlap (measured: no gain). */
        up_flush(ctx);
        if (getenv("H3_UPLOAD_TRACE"))
            fprintf(stderr, "UPADD buf=%p dstoff=%zu size=%zu soff=%zu slot=%d used=%zu "
                            "base=[%zu,%zu] cap=%zu stg=%p queue=%d\n",
                    (void *)buf->buffer, (size_t)buf->offset + dst_off, size, soff, slot_used,
                    upload_stg_used, up_base[0], up_base[1], up_cap, (void *)upload_stg_buf,
                    (int)(upload_queue != VK_NULL_HANDLE));
        return;
    }
    /* Capacity is reserved up-front (wubumm_vk_upload_reserve). Never grow
     * mid-batch: destroying upload_stg_buf while upload_cmd holds recorded
     * vkCmdCopyBuffer calls leaves them pointing at a freed handle, which
     * silently corrupts every weight uploaded earlier in the batch. */
    if (upload_stg_used + size > upload_stg_size) {
        if (upload_count > 0) {
            fprintf(stderr,
                    "VK-UPLOAD: BATCH OVERFLOW (%zu + %zu > %zu) with %d copies "
                    "already recorded - refusing to grow mid-batch\n",
                    upload_stg_used, size, upload_stg_size, upload_count);
            return;
        }
        if (upload_stg_alloc(ctx, upload_stg_used + size + (32u << 20)) != 0) {
            fprintf(stderr, "VK-UPLOAD: staging grow FAILED\n");
            return;
        }
    }
    /* Copy data into staging buffer */
    double up_t0 = up_now_ms();
    fprintf(stderr, "FBCOPY: src=%p size=%zu dst=%p used=%zu stgsz=%zu\n",
            data, size, (void *)((uint8_t *)upload_stg_ptr + upload_stg_used),
            upload_stg_used, upload_stg_size);
    if (upload_stg_used + size > upload_stg_size) {
        fprintf(stderr, "FBCOPY: out of range (used=%zu size=%zu stgsz=%zu) -- refusing\n",
                upload_stg_used, size, upload_stg_size);
        return;
    }
    stg_copy_run((uint8_t*)upload_stg_ptr + upload_stg_used, data, size);
    fprintf(stderr, "FBCOPY: done size=%zu\n", size);
    up_cpu_ms += up_now_ms() - up_t0;
    /* Record copy command */
    VkBufferCopy copy = {0};
    copy.srcOffset = upload_stg_used;
    /* dst_off (not buf->offset): several uploads may target DIFFERENT regions of
     * ONE buffer (e.g. the F16 weight scratch). Writing them all at buf->offset
     * made each upload overwrite the previous one at offset 0. */
    copy.dstOffset = dst_off;
    copy.size = size;
    /* The pipe branch above guards `&& upload_cmd`; this path never did. vkCmdCopyBuffer with a
     * VK_NULL_HANDLE command buffer is not a recoverable Vulkan error -- it faults inside the
     * driver, which is exactly the silent 9-second segfault seen at block 1. Check before recording,
     * and check the destination fits while we are here. */
    if (!upload_cmd) {
        fprintf(stderr, "UPLOAD: upload_cmd is NULL (stg_used=%zu size=%zu dst_off=%zu) -- refusing\n",
                upload_stg_used, size, dst_off);
        return;
    }
    fprintf(stderr, "FB: pre-cmd dstbuf=%p dst_off=%zu size=%zu used=%zu cmd=%p\n",
            (void *)buf->buffer, dst_off, size, upload_stg_used, (void *)upload_cmd);
    vkCmdCopyBuffer(upload_cmd, upload_stg_buf, buf->buffer, 1, &copy);
    fprintf(stderr, "FB: post-cmd\n");
    upload_stg_used += size;
    upload_count++;
}

void wubumm_vk_upload_add(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size) {
    if (wubumm_vk_r2x_mode == 1) { wubumm_vk_r2x_stage_add(buf, 0, data, size); return; }
    if (wubumm_vk_r2x_mode == 2) return;
    wubumm_vk_upload_add_off(ctx, buf, buf ? buf->offset : 0, data, size);
}

static int s_f16_to_f32_id = -1;
static int s_f32_to_f16_id = -1;   /* tensor-core operand cast */
static int s_gemm_cm_id = -1;      /* cooperative-matrix GEMM */
static int s_bcast_id = -1;        /* GPU AdaLN row replication (replaces h3_fill_bcast) */
static int s_rot_x_id = -1;        /* ConvRot Hadamard-256 on an activation -> f16 */
static int s_deq_f16_id = -1;      /* int8 -> f16 weight dequant, no rotation */
static int s_gemm_smem_id = -1;    /* cooperative-matrix GEMM, shared-memory tiled */
static int s_gemm_warp4_id = -1;   /* cooperative-matrix GEMM, 4 warps / 64x64 tile */
static int s_gemm_v5_id = -1;      /* cooperative-matrix GEMM, 4 warps, vectorised staging */
static int s_gemm_v6_id = -1;      /* as v5, accumulator initialised in-register */
static int s_gemm_v9_id = -1;      /* 8 warps, 128x64 tile: more work in flight */
static int s_gemm_v10_id = -1;
static int s_gemm_v10s_id = -1;    /* v10 math, L2 band-swizzled tile assignment */
static int s_gemm_v16_id = -1;     /* v10s + double-buffered mainloop (latency hiding), env H3_CMAT_V16 */
static int s_gemm_v17_id = -1;     /* v16 at 128x256 tile, env H3_CMAT_V17 */
static int s_gemm_v18_id = -1;     /* v16 with FP16 accumulate (89T ceiling, draft numerics), env H3_CMAT_V18 */
static int s_gemm_v19_id = -1;     /* spike_gemm6 port: 64x64 tile, uvec4 staging + skew + reg-prefetch (19.4T measured), env H3_CMAT_V19 */
static int s_gemm_v20_id = -1;     /* v16 + PAD=8 shared skew (WuBuTiling recipe), env H3_CMAT_V20 */
static int s_gemm_i8cm_id = -1;     /* 16 warps, 128x128 tile: re-reads halved on both operands */
static int s_gemm_i8cm_probe_id = -1;
static int s_gemm_f16cm_id = -1;   /* source-built f16 coopmat kernel */
/* Bench support: 0 = choose from the environment as usual, 1 = force v6, 2 = force v9.
 * Without this the v9 selection is cached on first call, so a single process can only ever
 * exercise one implementation and a numeric A/B is impossible. */
static int g_gemm_force = 0;
void wubumm_vk_gemm_force(int v) { g_gemm_force = v; }
static int s_gemm_cm_nv_id = -1;   /* cooperative-matrix GEMM, NV flavour */

int wubumm_vk_has_coopmat(void) { return s_has_coopmat; }

/* Enumerate the cooperative-matrix tuples this device actually publishes. Needed because a kernel using an
 * unsupported (M,N,K) does not fail cleanly here: it loses the device. Anything that wants int8 must check first. */
void wubumm_vk_dump_coopmat_props(wubumm_vk_ctx_t *ctx) {
    if (!ctx) { printf("coopmat: no context\n"); return; }
    if (!s_has_coopmat) { printf("coopmat: KHR extension not available\n"); return; }
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR getprops =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
            ctx->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!getprops) { printf("coopmat: properties query unresolved\n"); return; }
    uint32_t n = 0;
    getprops(ctx->physical, &n, NULL);
    if (n == 0) { printf("coopmat: 0 properties\n"); return; }
    VkCooperativeMatrixPropertiesKHR *p = calloc(n, sizeof(*p));
    if (!p) return;
    for (uint32_t i = 0; i < n; i++) p[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    getprops(ctx->physical, &n, p);
    printf("coopmat: %u tuples (component: 0=f16 1=f32 2=f64 3=s8 4=s16 5=s32 6=s64 7=u8\n", n);
    for (uint32_t i = 0; i < n; i++)
        printf("  M%-3u N%-3u K%-3u  A=%-2d B=%-2d C=%-2d R=%-2d  sat=%u scope=%u\n",
               p[i].MSize, p[i].NSize, p[i].KSize, (int)p[i].AType, (int)p[i].BType, (int)p[i].CType,
               (int)p[i].ResultType, p[i].saturatingAccumulation,
               (unsigned)p[i].scope);
    free(p);
}


/* TAE-H3 2D conv dispatch. Weights must already be packed [tap][co]; the shader walks NCHW
 * planes with zero padding via bounds tests and one invocation per output element. */
int wubumm_vk_conv2d_tae(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                         wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                         uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                         uint32_t has_bias) {
    if (!ctx || !out || !in || !wgt || !bias) return -1;
    if (g_conv2d_tae_id < 0) {
        fprintf(stderr, "VK: conv2d_tae shader was never registered\n");
        return -1;
    }
    if (ci == 0 || co == 0 || k == 0 || h == 0 || w == 0) return -1;

    /* push constant order is fixed by conv2d_tae.comp's PC block */
    uint32_t p[6];
    p[0] = ci; p[1] = co; p[2] = k; p[3] = h; p[4] = w; p[5] = has_bias ? 1u : 0u;

    wubumm_vk_buf_t *bufs[4];
    bufs[0] = in;    /* binding 0 */
    bufs[1] = wgt;   /* binding 1, packed [tap][co] */
    bufs[2] = bias;  /* binding 2, 1 element minimum even when has_bias == 0 */
    bufs[3] = out;   /* binding 3 */

    const uint64_t total = (uint64_t)co * (uint64_t)h * (uint64_t)w;
    const uint32_t gx = (uint32_t)((total + 255ull) / 256ull);
    return wubumm_vk_dispatch(ctx, g_conv2d_tae_id, bufs, 4, p, 6, gx, 1, 1);
}

/* Shared-memory tiled variant: stages an 18x18 halo tile per input channel and computes FOUR
 * output channels per workgroup (vec4 accumulator), so input traffic falls ~28x. Requires
 * co % 4 == 0 - use the plain conv for the decoder's final 64->3 layer. */
int wubumm_vk_conv2d_tae_tiled(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                               wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                               uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                               uint32_t has_bias) {
    if (!ctx || !out || !in || !wgt || !bias) return -1;
    if (g_conv2d_tae_tiled_id < 0) {
        fprintf(stderr, "VK: conv2d_tae_tiled shader was never registered\n");
        return -1;
    }
    if (ci == 0 || co == 0 || k != 3 || h == 0 || w == 0) return -1;
    if ((co % 4u) != 0u) return -2;   /* caller must fall back to the untiled kernel */

    uint32_t p[6];
    p[0] = ci; p[1] = co; p[2] = k; p[3] = h; p[4] = w; p[5] = has_bias ? 1u : 0u;

    wubumm_vk_buf_t *bufs[4];
    bufs[0] = in; bufs[1] = wgt; bufs[2] = bias; bufs[3] = out;

    const uint32_t gx = (w + 15u) / 16u;
    const uint32_t gy = (h + 15u) / 16u;
    const uint32_t gz = co / 4u;
    return wubumm_vk_dispatch(ctx, g_conv2d_tae_tiled_id, bufs, 4, p, 6, gx, gy, gz);
}

/* 8-channel variant: stages 8 input channels per tile and computes 8 output channels per
 * workgroup, so barriers fall from 2*ci to 2*ci/8 and each shared load feeds 8 FMAs.
 * Requires ci % 8 == 0 and co % 8 == 0; returns -2 when the caller must use another kernel. */
int wubumm_vk_conv2d_tae_tiled8(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                                wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                                uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                                uint32_t has_bias) {
    if (!ctx || !out || !in || !wgt || !bias) return -1;
    if (g_conv2d_tae_tiled8_id < 0) {
        fprintf(stderr, "VK: conv2d_tae_tiled8 shader was never registered\n");
        return -1;
    }
    if (ci == 0 || co == 0 || k != 3 || h == 0 || w == 0) return -1;
    if ((ci % 8u) != 0u || (co % 8u) != 0u) return -2;

    uint32_t p[6];
    p[0] = ci; p[1] = co; p[2] = k; p[3] = h; p[4] = w; p[5] = has_bias ? 1u : 0u;

    wubumm_vk_buf_t *bufs[4];
    bufs[0] = in; bufs[1] = wgt; bufs[2] = bias; bufs[3] = out;

    const uint32_t gx = (w + 15u) / 16u;
    const uint32_t gy = (h + 15u) / 16u;
    const uint32_t gz = co / 8u;
    return wubumm_vk_dispatch(ctx, g_conv2d_tae_tiled8_id, bufs, 4, p, 6, gx, gy, gz);
}

/* TAE elementwise/resample op. Modes: 0 relu, 1 clamp(tanh x/3 *3), 2 upsample2 nearest,
 * 3 add, 4 add+relu. b may be a 4-byte dummy for modes 0-2 (never read). n is the element
 * count for modes 0/1/3/4; modes 2 sizes the grid from c, h, w instead. */
int wubumm_vk_tae_op(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out, wubumm_vk_buf_t *a,
                     wubumm_vk_buf_t *b, uint32_t mode, uint32_t n,
                     uint32_t c, uint32_t h, uint32_t w) {
    if (!ctx || !out || !a || !b) return -1;
    if (g_tae_ops_id < 0) {
        fprintf(stderr, "VK: tae_ops shader was never registered\n");
        return -1;
    }
    uint64_t total;
    if (mode == 2u) {
        if (c == 0 || h == 0 || w == 0) return -1;
        total = (uint64_t)c * (uint64_t)(h * 2u) * (uint64_t)(w * 2u);
    } else {
        if (n == 0) return -1;
        total = n;
    }

    uint32_t p[5];
    p[0] = mode; p[1] = n; p[2] = c; p[3] = h; p[4] = w;

    wubumm_vk_buf_t *bufs[3];
    bufs[0] = a; bufs[1] = b; bufs[2] = out;

    const uint32_t gx = (uint32_t)((total + 255ull) / 256ull);
    return wubumm_vk_dispatch(ctx, g_tae_ops_id, bufs, 3, p, 5, gx, 1, 1);
}

/* tiled8 with the weights staged in shared memory. Same numerics as tiled8; replaces the two
 * vec4 global weight loads per inner iteration (1 load per 4 FMAs) with shared reads. */
int wubumm_vk_conv2d_tae_tiled8w(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                                 wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                                 uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                                 uint32_t has_bias) {
    if (!ctx || !out || !in || !wgt || !bias) return -1;
    if (g_conv2d_tae_tiled8w_id < 0) {
        fprintf(stderr, "VK: conv2d_tae_tiled8w shader was never registered\n");
        return -1;
    }
    if (ci == 0 || co == 0 || k != 3 || h == 0 || w == 0) return -1;
    if ((ci % 8u) != 0u || (co % 8u) != 0u) return -2;

    uint32_t p[7];
    p[0] = ci; p[1] = co; p[2] = k; p[3] = h; p[4] = w; p[5] = has_bias ? 1u : 0u;
    p[6] = 0u;   /* no activation: this is the A/B baseline */

    wubumm_vk_buf_t *bufs[4];
    bufs[0] = in; bufs[1] = wgt; bufs[2] = bias; bufs[3] = out;

    const uint32_t gx = (w + 15u) / 16u;
    const uint32_t gy = (h + 15u) / 16u;
    const uint32_t gz = co / 8u;
    return wubumm_vk_dispatch(ctx, g_conv2d_tae_tiled8w_id, bufs, 4, p, 7, gx, gy, gz);
}

/* tiled8w with x-coarsening by 4: each thread computes four adjacent output pixels, so one
 * weight vector serves 32 FMAs instead of 8. 64 threads per workgroup instead of 256. */
int wubumm_vk_conv2d_tae_tiled8x4(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                                  wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                                  uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                                  uint32_t has_bias) {
    if (!ctx || !out || !in || !wgt || !bias) return -1;
    if (g_conv2d_tae_tiled8x4_id < 0) {
        fprintf(stderr, "VK: conv2d_tae_tiled8x4 shader was never registered\n");
        return -1;
    }
    if (ci == 0 || co == 0 || k != 3 || h == 0 || w == 0) return -1;
    if ((ci % 8u) != 0u || (co % 8u) != 0u) return -2;

    uint32_t p[6];
    p[0] = ci; p[1] = co; p[2] = k; p[3] = h; p[4] = w; p[5] = has_bias ? 1u : 0u;

    wubumm_vk_buf_t *bufs[4];
    bufs[0] = in; bufs[1] = wgt; bufs[2] = bias; bufs[3] = out;

    const uint32_t gx = (w + 15u) / 16u;
    const uint32_t gy = (h + 15u) / 16u;
    const uint32_t gz = co / 8u;
    return wubumm_vk_dispatch(ctx, g_conv2d_tae_tiled8x4_id, bufs, 4, p, 6, gx, gy, gz);
}

/* Zero a device buffer via vkCmdFillBuffer. Required before the cooperative-matrix
 * GEMM: glslang 16.4 has no coopMatFill, so the shader initialises its accumulator
 * by loading C from memory (L21). */

/* TAE conv with batch support. Selection rules are identical to the standalone wrappers:
 * tiled8 when k==3 and both channel counts are multiples of 8, tiled when k==3 and co%4==0,
 * plain otherwise (the final 64->3 layer, and every 1x1 skip). */
int wubumm_vk_tae_conv(wubumm_vk_batch_t *b, wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                       wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                       uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                       uint32_t has_bias, uint32_t act, int *act_done) {
    if (!ctx || !out || !in || !wgt || !bias) return -1;
    if (ci == 0 || co == 0 || k == 0 || h == 0 || w == 0) return -1;
    if (act_done) *act_done = 0;   /* the caller must know whether the ReLU actually happened */

    uint32_t p[7];
    p[0] = ci; p[1] = co; p[2] = k; p[3] = h; p[4] = w; p[5] = has_bias ? 1u : 0u;
    /* act only exists in the tiled8w shader; the other kernels always get 0 and the caller
     * keeps its separate ReLU dispatch for them. */
    p[6] = (g_conv2d_tae_tiled8w_id >= 0) ? act : 0u;

    wubumm_vk_buf_t *bufs[4];
    bufs[0] = in; bufs[1] = wgt; bufs[2] = bias; bufs[3] = out;

    int id;
    uint32_t gx, gy, gz = 1;
    /* tiled8w stages 576 weights per workgroup into shared, which pays off only when a tile
     * carries enough pixels to amortise it. Measured: 1.43x faster on a 64->64 conv at 128x128
     * (1.242 vs 1.776 ms, same process and buffers), but SLOWER end-to-end on the decoder chain
     * where most blocks run at 8x8/16x16 - there the coverage is a fraction of one 16x16 tile.
     * Hence the size gate rather than a blanket switch. */
    /* Kernel choice can be forced for A/B work: H3_TAE_KERNEL=tiled8|tiled8w|plain. Comparing
     * two kernels across separate runs on this machine is unsound - the same binary has read
     * 42.6 to 71.0 ms for a 128x128 frame within one session - so an in-process switch is the
     * only honest way to measure a kernel change. */
    static int forced = -1;   /* 0 auto, 1 force tiled8w, 2 force tiled8, 3 force plain */
    if (forced < 0) {
        const char *e = getenv("H3_TAE_KERNEL");
        forced = 0;
        if (e) {
            if (!strcmp(e, "tiled8w")) forced = 1;
            else if (!strcmp(e, "tiled8")) forced = 2;
            else if (!strcmp(e, "plain")) forced = 3;
            else if (!strcmp(e, "tiled8x4")) forced = 4;
        }
    }
    const int oktile = (k == 3u) && (ci % 8u) == 0u && (co % 8u) == 0u;
    if (forced == 4 && oktile && g_conv2d_tae_tiled8x4_id >= 0 && act == 0u) {
        wubumm_vk_buf_t *bufs4[4];
        bufs4[0] = in; bufs4[1] = wgt; bufs4[2] = bias; bufs4[3] = out;
        uint32_t pp[6];
        pp[0] = ci; pp[1] = co; pp[2] = k; pp[3] = h; pp[4] = w; pp[5] = has_bias ? 1u : 0u;
        const uint32_t fx = (w + 15u) / 16u, fy = (h + 15u) / 16u, fz = co / 8u;
        if (b) { wubumm_vk_batch_add(b, g_conv2d_tae_tiled8x4_id, bufs4, 4, pp, 6, fx, fy, fz); return 0; }
        return wubumm_vk_dispatch(ctx, g_conv2d_tae_tiled8x4_id, bufs4, 4, pp, 6, fx, fy, fz);
    }
    const int wide_enough = (forced == 1) || (forced == 0 && (h >= 32u) && (w >= 32u));
    if (k == 3u && (ci % 8u) == 0u && (co % 8u) == 0u && wide_enough &&
        g_conv2d_tae_tiled8w_id >= 0) {
        id = g_conv2d_tae_tiled8w_id;
        gx = (w + 15u) / 16u; gy = (h + 15u) / 16u; gz = co / 8u;
    } else if (k == 3u && (ci % 8u) == 0u && (co % 8u) == 0u && forced != 3 &&
               g_conv2d_tae_tiled8_id >= 0) {
        id = g_conv2d_tae_tiled8_id;
        gx = (w + 15u) / 16u; gy = (h + 15u) / 16u; gz = co / 8u;
    } else if (k == 3u && (co % 4u) == 0u && forced != 3 && g_conv2d_tae_tiled_id >= 0) {
        id = g_conv2d_tae_tiled_id;
        gx = (w + 15u) / 16u; gy = (h + 15u) / 16u; gz = co / 4u;
    } else {
        id = g_conv2d_tae_id;
        const uint64_t total = (uint64_t)co * (uint64_t)h * (uint64_t)w;
        gx = (uint32_t)((total + 255ull) / 256ull); gy = 1u;
    }
    if (id < 0) {
        fprintf(stderr, "VK: TAE conv shader was never registered\n");
        return -1;
    }
    /* tiled8w takes 7 push words (it has the activation flag); tiled8/tiled4/plain take 6. */
    const uint32_t npush = (id == g_conv2d_tae_tiled8w_id) ? 7u : 6u;
    if (act_done && id == g_conv2d_tae_tiled8w_id && act != 0u) *act_done = 1;
    if (b) { wubumm_vk_batch_add(b, id, bufs, 4, p, npush, gx, gy, gz); return 0; }
    return wubumm_vk_dispatch(ctx, id, bufs, 4, p, npush, gx, gy, gz);
}

int wubumm_vk_tae_ops(wubumm_vk_batch_t *b, wubumm_vk_ctx_t *ctx,
                      wubumm_vk_buf_t *out, wubumm_vk_buf_t *a, wubumm_vk_buf_t *bb,
                      uint32_t mode, uint32_t n, uint32_t c, uint32_t h, uint32_t w) {
    if (!ctx || !out || !a || !bb) return -1;
    if (g_tae_ops_id < 0) {
        fprintf(stderr, "VK: tae_ops shader was never registered\n");
        return -1;
    }
    uint64_t total;
    if (mode == 2u) {
        if (c == 0 || h == 0 || w == 0) return -1;
        total = (uint64_t)c * (uint64_t)(h * 2u) * (uint64_t)(w * 2u);
    } else {
        if (n == 0) return -1;
        total = n;
    }

    uint32_t p[5];
    p[0] = mode; p[1] = n; p[2] = c; p[3] = h; p[4] = w;

    wubumm_vk_buf_t *bufs[3];
    bufs[0] = a; bufs[1] = bb; bufs[2] = out;

    const uint32_t gx = (uint32_t)((total + 255ull) / 256ull);
    if (b) { wubumm_vk_batch_add(b, g_tae_ops_id, bufs, 3, p, 5, gx, 1, 1); return 0; }
    return wubumm_vk_dispatch(ctx, g_tae_ops_id, bufs, 3, p, 5, gx, 1, 1);
}

int wubumm_vk_buf_zero(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, size_t bytes) {
    if (!ctx || !buf || bytes == 0) return -1;

    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = work_pool_get(ctx);
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    if (vkAllocateCommandBuffers(ctx->device, &ai, &cmd) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    vkCmdFillBuffer(cmd, buf->buffer, buf->offset, bytes, 0);
    VkMemoryBarrier bar = {0};
    bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &bar, 0, NULL, 0, NULL);
    vkEndCommandBuffer(cmd);
    VkFence fence;
    VkFenceCreateInfo fi = {0};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device, &fi, NULL, &fence) != VK_SUCCESS) {
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        return -1;
    }
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    submit_lock();
    submit_locked(ctx->queue, 1, &si, fence);
    submit_unlock();
    vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, 60000000000ULL);
    vkDestroyFence(ctx->device, fence, NULL);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    return 0;
}

/* Narrow a float buffer to float16 for the tensor-core A operand. H3 GEMM inputs are
 * RMSNorm-bounded (max |x| = 18.83 measured), so no power-of-two scaling is needed. */
/* dst[s] = rows[which*hidden + i] for every token row s, replicated on the GPU.
 * which is 1 (text) for s < text_len, 2 (audio) for s < mid_end, else 0 (video) - identical
 * selection to the CPU h3_fill_bcast it replaces. rows is a 3*hidden buffer. */
/* Apply the ComfyUI ConvRot Hadamard-256 rotation to an activation and emit f16.
 * One workgroup per (row, 256-column group); cols must be a multiple of 256. */
int wubumm_vk_rot_x_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *src_f32, wubumm_vk_buf_t *dst_f16,
                        uint32_t rows, uint32_t cols) {
    if (!ctx || !src_f32 || !dst_f16 || s_rot_x_id < 0) return -1;
    if (rows == 0 || cols == 0 || (cols % 256u) != 0u) {
        fprintf(stderr, "VK-ROTX: cols %u is not a multiple of 256\n", cols);
        return -1;
    }
    uint32_t p[4] = { rows, cols, 0, 0 };
    wubumm_vk_buf_t *bufs[2] = { src_f32, dst_f16 };
    return wubumm_vk_dispatch(ctx, s_rot_x_id, bufs, 2, p, 4, cols / 256u, rows, 1);
}

/* Row-scaled int8 -> f16 with no rotation, so the stored (still rotated) weights can be used
 * directly against a rotated activation. */
int wubumm_vk_dequant_i8_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *src_i8,
                             wubumm_vk_buf_t *scales, wubumm_vk_buf_t *dst_f16,
                             uint32_t count, uint32_t cols) {
    if (!ctx || !src_i8 || !scales || !dst_f16 || s_deq_f16_id < 0 || count == 0) return -1;
    uint32_t p[4] = { 0, 0, count, cols };
    wubumm_vk_buf_t *bufs[3] = { src_i8, scales, dst_f16 };
    return wubumm_vk_dispatch(ctx, s_deq_f16_id, bufs, 3, p, 4, (count + 255u) / 256u, 1, 1);
}

int wubumm_vk_bcast_rows(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *rows, wubumm_vk_buf_t *dst,
                         uint32_t hidden, uint32_t total_tokens, uint32_t text_len,
                         uint32_t mid_end) {
    if (!ctx || !rows || !dst || s_bcast_id < 0 || hidden == 0 || total_tokens == 0) return -1;
    uint32_t p[5] = { hidden, total_tokens, text_len, mid_end, 0 };
    wubumm_vk_buf_t *bufs[2] = { rows, dst };
    const uint32_t n = (uint32_t)((size_t)total_tokens * hidden);
    return wubumm_vk_dispatch(ctx, s_bcast_id, bufs, 2, p, 5, (n + 255u) / 256u, 1, 1);
}

int wubumm_vk_f32_to_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *dst_f16,
                         wubumm_vk_buf_t *src_f32, uint32_t n) {
    if (!ctx || !dst_f16 || !src_f32 || s_f32_to_f16_id < 0 || n == 0) return -1;
    uint32_t p[4] = { n, 0, 0, 0 };
    wubumm_vk_buf_t *bufs[2] = { src_f32, dst_f16 };
    return wubumm_vk_dispatch(ctx, s_f32_to_f16_id, bufs, 2, p, 4, (n + 255u) / 256u, 1, 1);
}

/* C[M,N] = A[M,K] @ W[N,K]^T on tensor cores. A and W must already be F16 and C F32;
 * C is zeroed here because the shader accumulates into whatever is in memory.
 * M, N and K must be multiples of 16 (the 16x16x16 config). */
int wubumm_vk_gemm_coopmat(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                           wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                           uint32_t M, uint32_t N, uint32_t K, int zero_c) {
    if (!ctx || !c_f32 || !a_f16 || !w_f16 || s_gemm_cm_id < 0) return -1;
    /* The kernel computes a 16 x 64 output block per workgroup (four 16x16x16
     * accumulators sharing one A load), so N must be a multiple of 64. */
    if ((M % 16) || (N % 64) || (K % 16)) {
        fprintf(stderr, "VK-COOPMAT: shape %ux%ux%u not a multiple of 16/64/16\n", M, N, K);
        return -1;
    }
    if (zero_c && wubumm_vk_buf_zero(ctx, c_f32, (size_t)M * N * sizeof(float)) != 0) return -1;
    uint32_t p[4] = { M, N, K, 0 };
    wubumm_vk_buf_t *bufs[3] = { a_f16, w_f16, c_f32 };
    return wubumm_vk_dispatch(ctx, s_gemm_cm_id, bufs, 3, p, 4, N / 64u, M / 16u, 1);
}

/* Shared-memory tiled variant: 32x32 output block per workgroup, A and W staged in
 * workgroup-shared float16 so the MMA is fed from shared instead of strided global
 * reads. Requires M, N and K to be multiples of 32 (pad the buffers otherwise). */
int wubumm_vk_gemm_coopmat_smem(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                                wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                                uint32_t M, uint32_t N, uint32_t K, int zero_c) {
    if (!ctx || !c_f32 || !a_f16 || !w_f16 || s_gemm_smem_id < 0) return -1;
    if ((M % 32u) || (N % 32u) || (K % 32u)) {
        fprintf(stderr, "VK-COOPMAT-SMEM: shape %ux%ux%u not a multiple of 32\n", M, N, K);
        return -1;
    }
    if (zero_c && wubumm_vk_buf_zero(ctx, c_f32, (size_t)M * N * sizeof(float)) != 0) return -1;
    uint32_t p[4] = { M, N, K, 0 };
    wubumm_vk_buf_t *bufs[3] = { a_f16, w_f16, c_f32 };
    return wubumm_vk_dispatch(ctx, s_gemm_smem_id, bufs, 3, p, 4, N / 32u, M / 32u, 1);
}

/* Four-warp, 64x64-tile variant (v4). Needs M%64, N%64, K%32. */
int wubumm_vk_gemm_coopmat_warp4(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                                 wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                                 uint32_t M, uint32_t N, uint32_t K, int zero_c) {
    if (!ctx || !c_f32 || !a_f16 || !w_f16 || s_gemm_warp4_id < 0) return -1;
    if ((M % 64u) || (N % 64u) || (K % 32u)) {
        fprintf(stderr, "VK-COOPMAT-W4: shape %ux%ux%u needs M%64 N%64 K%32\n", M, N, K);
        return -1;
    }
    if (zero_c && wubumm_vk_buf_zero(ctx, c_f32, (size_t)M * N * sizeof(float)) != 0) return -1;
    uint32_t p[4] = { M, N, K, 0 };
    wubumm_vk_buf_t *bufs[3] = { a_f16, w_f16, c_f32 };
    return wubumm_vk_dispatch(ctx, s_gemm_warp4_id, bufs, 3, p, 4, N / 64u, M / 64u, 1);
}

/* v5: four warps, 64x64 tile, vectorised staging (uvec4 loads, 5 bindings). */
int wubumm_vk_gemm_coopmat_v5(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                              wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                              uint32_t M, uint32_t N, uint32_t K, int zero_c) {
    if (!ctx || !c_f32 || !a_f16 || !w_f16 || s_gemm_v5_id < 0) return -1;
    if ((M % 64u) || (N % 64u) || (K % 32u)) {
        fprintf(stderr, "VK-COOPMAT-V5: shape %ux%ux%u needs M%64 N%64 K%32\n", M, N, K);
        return -1;
    }
    if (zero_c && wubumm_vk_buf_zero(ctx, c_f32, (size_t)M * N * sizeof(float)) != 0) return -1;
    uint32_t p[4] = { M, N, K, 0 };
    /* bindings 3 and 4 are the same A/W buffers again, viewed as uvec4 in the shader */
    wubumm_vk_buf_t *bufs[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
    return wubumm_vk_dispatch(ctx, s_gemm_v5_id, bufs, 5, p, 4, N / 64u, M / 64u, 1);
}

/* v6: as v5 but the accumulator is zero-initialised by the cooperative-matrix constructor,
 * so the caller does NOT need to clear C. Drop-in for v5 with zero_c ignored. */
static int s_gemm_v7_id = -1;
static int s_gemm_v8_id = -1;   /* same tiling as v6, no shared staging (see the .comp header) */

static int s_rmsnorm_wide_id = -1;   /* 512 threads/row, 4 interleaved accumulators */
static int s_rmsnorm_generic_id = -1; /* 256 threads/row, the existing kernel */

/* RMSNorm dispatch. rmsnorm_generic measured 8.82 ms/call at 860x5376 - latency-bound, because a
 * 256-thread row means 21 sequential iterations down a single dependency chain. The wide variant
 * uses 512 threads and four independent accumulators. Its summation ORDER differs, so it is not
 * bit-identical; gate on cosine. H3_RMSNORM_WIDE=1 selects it, default off until measured. */
int wubumm_vk_rmsnorm(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *x, wubumm_vk_buf_t *w,
                      wubumm_vk_buf_t *out, uint32_t rows, uint32_t hidden) {
    if (!ctx || !x || !w || !out) return -1;
    static int wide = -1;
    if (wide < 0) {
        const char *e = getenv("H3_RMSNORM_WIDE");
        wide = (e && e[0] && !(e[0] == '0' && e[1] == '\0')) ? 1 : 0;
    }
    const int use_wide = wide && s_rmsnorm_wide_id >= 0;
    const int id = use_wide ? s_rmsnorm_wide_id : s_rmsnorm_generic_id;
    if (id < 0) return -1;
    uint32_t p[3] = { rows, hidden, 0 };
    wubumm_vk_buf_t *bufs[3] = { x, w, out };
    return wubumm_vk_dispatch(ctx, id, bufs, 3, p, 3, rows, 1, 1);
}

/* C[M,N] = A[M,K] @ dequant(W_int8[N,K])^T, v10's tiling and MMA order.
 *
 * The point is memory, not arithmetic: the materialise-then-GEMM path writes a 616 MB f16 expansion
 * that is a per-slot view inside the hive, so a 2-slot ring over 49 blocks can never keep it alive --
 * the dequant is paid again on every block (measured 30.4 ms, RES cached=0 throughout). Staging the
 * dequant leaves the identical f16 values in shared in the identical k order, so the result is
 * bit-identical while the expansion never exists.
 *
 * scale_row_offset is the row base into the per-row scale table: q/k/v are slices of one qkv matrix,
 * so it is qi*IH for those and 0 for out_proj/fc1/fc2. rot is not expressible here on purpose -- this
 * path is for checkpoints that are NOT ConvRot-rotated, and un-rotating one drove cos to 0.0615. */
int wubumm_vk_gemm_cmat_i8raw(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                              wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_i8,
                              wubumm_vk_buf_t *scale, uint32_t M, uint32_t N, uint32_t K,
                              uint32_t scale_row_offset) {
    if (!ctx || !c_f32 || !a_f16 || !w_i8 || !scale) {
        fprintf(stderr, "DIAG i8raw nulls: ctx=%p c=%p a=%p w=%p s=%p\n", (void*)ctx, (void*)c_f32, (void*)a_f16, (void*)w_i8, (void*)scale);
        return -1;
    }
    if (s_gemm_i8raw_id < 0) { fprintf(stderr, "DIAG i8raw id=%d\n", s_gemm_i8raw_id); return -1; }
    if ((M % 128u) || (N % 128u) || (K % 32u)) {
        fprintf(stderr, "DIAG i8raw shape M=%u N=%u K=%u\n", M, N, K);
        return -1;
    }
    uint32_t p[5] = { M, N, K, scale_row_offset, 0u };
    wubumm_vk_buf_t *b[6] = { a_f16, w_i8, c_f32, a_f16, a_f16, scale };
    return wubumm_vk_dispatch(ctx, s_gemm_i8raw_id, b, 6, p, 5, N / 128u, M / 128u, 1);
}

/* INT4 twin of the int8 raw kernel above: same 6 bindings, same 5-word push, same dispatch shape
 * and the same M/N/K guards, so a caller can switch purely on the checkpoint's weight width.
 * `w_i4` holds int4 nibbles packed 8 per uint32 (low nibble = even column) and `scale` is used
 * verbatim - a checkpoint written with the "high nibble" convention must have each per-row scale
 * pre-divided by 16 on the host, which is why no shift appears in the inner loop. */
int wubumm_vk_gemm_cmat_i4raw(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                              wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_i4,
                              wubumm_vk_buf_t *scale, uint32_t M, uint32_t N, uint32_t K,
                              uint32_t scale_row_offset) {
    if (!ctx || !c_f32 || !a_f16 || !w_i4 || !scale) return -1;
    if (s_gemm_i4raw_id < 0) return -1;
    if ((M % 128u) || (N % 128u) || (K % 32u)) return -1;
    uint32_t p[5] = { M, N, K, scale_row_offset, 0u };
    wubumm_vk_buf_t *b[6] = { a_f16, w_i4, c_f32, a_f16, a_f16, scale };
    return wubumm_vk_dispatch(ctx, s_gemm_i4raw_id, b, 6, p, 5, N / 128u, M / 128u, 1);
}

/* Group-wise int4: identical to wubumm_vk_gemm_cmat_i4raw except that `scale` is a [N, NG]
 * table with one scale per G contracting elements, instead of one per row. G must be a multiple
 * of 32 (the k-tile width) so every thread sees a single group inside a tile; NG must equal
 * ceil(K / G). Measured on real H3 weights, G=64 moves cos from 0.976-0.987 (per-row) to
 * 0.993-0.9998 for 12.5% more scale bytes, i.e. 4.5 bits per weight. */
int wubumm_vk_gemm_cmat_i4g(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                            wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_i4,
                            wubumm_vk_buf_t *scale, uint32_t M, uint32_t N, uint32_t K,
                            uint32_t scale_row_offset, uint32_t G) {
    if (!ctx || !c_f32 || !a_f16 || !w_i4 || !scale) {
        fprintf(stderr, "DIAG i4g nulls ctx=%p c=%p a=%p w=%p s=%p ", (void*)ctx,(void*)c_f32,(void*)a_f16,(void*)w_i4,(void*)scale);
        return -1;
    }
    if (s_gemm_i4g_id < 0) { fprintf(stderr, "DIAG i4g id=%d ", s_gemm_i4g_id); return -1; }
    if ((M % 128u) || (N % 128u) || (K % 32u)) {
        fprintf(stderr, "DIAG i4g shape M=%u N=%u K=%u ", M, N, K); return -1;
    }
    if (!G || (G % 32u) || (K % G)) {
        fprintf(stderr, "DIAG i4g G=%u K=%u ", G, K); return -1;
    }
    uint32_t NG = K / G;
    uint32_t p[7] = { M, N, K, scale_row_offset, NG, G, 0u };
    static int once = 0;
    if (!once) { once = 1; fprintf(stderr, "I4G: id=%d NG=%u G=%u K=%u\n", s_gemm_i4g_id, NG, G, K); }
    wubumm_vk_buf_t *b[6] = { a_f16, w_i4, c_f32, a_f16, a_f16, scale };
    {
        int rc = wubumm_vk_dispatch(ctx, s_gemm_i4g_id, b, 6, p, 7, N / 128u, M / 128u, 1);
        if (rc != 0)
            fprintf(stderr, "DIAG i4g dispatch rc=%d M=%u N=%u K=%u off=%u G=%u ",
                    rc, M, N, K, scale_row_offset, G);
        return rc;
    }
}

int wubumm_vk_gemm_coopmat_v6(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                              wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                              uint32_t M, uint32_t N, uint32_t K) {
    if (!ctx || !c_f32 || !a_f16 || !w_f16) return -1;
    if (getenv("H3_GEMM_TRACE"))
        fprintf(stderr, "GEMMTRACE v6 M=%u N=%u K=%u A=(%p,%zu) W=(%p,%zu) C=(%p,%zu)\n",
                M, N, K, (void *)a_f16->buffer, (size_t)a_f16->offset,
                (void *)w_f16->buffer, (size_t)w_f16->offset,
                (void *)c_f32->buffer, (size_t)c_f32->offset);
    /* v9: 8 warps over a 128x64 tile. v6 sits at 17% of tensor peak and 44% of DRAM peak at the
     * SAME time, so nothing is saturated and the limiter is work-in-flight; doubling the tile in M
     * halves the weight re-reads (M/128 instead of M/64) and doubling the warps doubles the
     * arithmetic the same staging feeds. Opt-in until the bench and the latent both agree. */
    /* DEFAULT ON since it was proven bit-identical to v6 and 2.23 s faster end to end
     * (28.35 s vs 30.58 s, both 4a18d01e8eae9919c0685c45). H3_NO_CMAT_V9=1 restores v6, and any
     * shape v9 cannot tile (M % 128 != 0) falls through to v6 automatically. */
    const char *v9off = getenv("H3_NO_CMAT_V9");
    static int use_v9 = -1;
    if (use_v9 < 0)
        use_v9 = (v9off && v9off[0] && !(v9off[0] == '0' && v9off[1] == '\0')) ? 0 : 1;
    /* v10: 16 warps over 128x128. Same axis as v9, one step further. Opt-in, and verified first by
     * the bench numeric check before it is ever allowed near the default path. */
    /* v10 IS NOW THE DEFAULT. Adopted on four full runs, every one BIT-IDENTICAL 4a18d01e8eae9919,
     * at 29,544 ms mean against 30,035 for v9 - never slower in any run, and its per-block compute is
     * 83.7 ms against 95.4, a 12% cut that the wall clock only partially shows because the upload
     * becomes the binding stage once compute drops. It is shape-guarded below (M%128, N%128, K%32)
     * and falls through to v9 then v6 for anything it cannot tile, the same rule that made v9 safe
     * after the "uncomputed buffer" divergence. H3_NO_CMAT_V10=1 restores v9. */
    static int use_v10 = -1;
    if (use_v10 < 0) use_v10 = getenv("H3_NO_CMAT_V10") ? 0 : 1;
    (void)getenv("H3_CMAT_V10");
    const int want_v10 = (g_gemm_force == 3) ? 1 : ((g_gemm_force == 1 || g_gemm_force == 2) ? 0 : use_v10);
    /* v11 (256x128, 32 warps) ahead of v10 when asked for. pad_rows is 12032 = 47 x 256 at 11,984
     * tokens, so the M guard is satisfiable without touching the padding. Falls through to v10 for
     * any shape it cannot tile, same rule that made v9/v10 safe. */
    /* v14 (K chunk 64) is NOT REACHABLE: it needs sA[256][72] + sB[128][72] = 54.0 KB of static shared,
     * past the 48 KB this GPU gives a compute workgroup, and the first dispatch returned
     * VK_ERROR_DEVICE_LOST (-4) on every submit. Measured, not guessed. Keeping the branch dead rather
     * than env-gated, because a crash behind an env var is still a crash - the same rule that retired
     * the level-2 hive path. The shader and its header stay in the tree as evidence.
     * Barrier count therefore cannot be halved at this tile size: 384 rows x stride x 2 <= 48 KB caps
     * the stride at 64 halves, and 64 halves = 32 dwords = gcd(32,32) = 32-way conflicts. Dead end. */
    static int use_v14 = 0;
    if (0 && use_v14 && s_gemm_v14_id >= 0 && !(M % 256u) && !(N % 128u) && !(K % 64u)) {
        uint32_t p14[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b14[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v14_id, b14, 5, p14, 4, N / 128u, M / 256u, 1);
    }
    static int use_v10s = -1;
    /* v10s (v10 math + L2 band swizzle) is the DEFAULT for tileable shapes: bit-identical
     * to v10/v13 at every gated shape (256p/480p full + 720p step1 state), and fastest
     * where it matters -- 720p step1 595s vs v13 748s vs v10 ~870s (est). H3_NO_CMAT_V10S=1
     * restores the v13-first order below. */
    if (use_v10s < 0) use_v10s = getenv("H3_NO_CMAT_V10S") ? 0 : 1;
    {   /* v20: v16 + PAD=8 shared skew (WuBuTiling TENSOR_CORES recipe). Env H3_CMAT_V20. */
        static int use_v20 = -1;
        if (use_v20 < 0) use_v20 = (getenv("H3_CMAT_V20") && getenv("H3_CMAT_V20")[0] != '0') ? 1 : 0;
        if (use_v20 && s_gemm_v20_id >= 0 && !(M % 128u) && !(N % 128u) && !(K % 32u)) {
            uint32_t p20[4] = { M, N, K, 0 };
            wubumm_vk_buf_t *b20[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
            return wubumm_vk_dispatch(ctx, s_gemm_v20_id, b20, 5, p20, 4, N / 128u, M / 128u, 1);
        }
    }
    {   /* v19: spike_gemm6 port (64x64 tile, uvec4 staging, PAD skew, register prefetch;
         * measured 19.4 TFLOPS at fc shapes on this card vs v16 ~3.5-4). Env H3_CMAT_V19. */
        static int use_v19 = -1;
        if (use_v19 < 0) use_v19 = (getenv("H3_CMAT_V19") && getenv("H3_CMAT_V19")[0] != '0') ? 1 : 0;
        if (use_v19 && s_gemm_v19_id >= 0 && !(M % 64u) && !(N % 64u) && !(K % 32u)) {
            uint32_t p19[4] = { M, N, K, 0 };
            wubumm_vk_buf_t *b19[3] = { a_f16, w_f16, c_f32 };
            return wubumm_vk_dispatch(ctx, s_gemm_v19_id, b19, 3, p19, 4, N / 64u, M / 64u, 1);
        }
    }
    {   /* v18: v16 + FP16 accumulate (env H3_CMAT_V18; wins over v17/v16 when on).
         * Draft-tier numerics: accumulation in f16 (max 65504, rel err ~1e-3/step). */
        static int use_v18 = -1;
        if (use_v18 < 0) use_v18 = (getenv("H3_CMAT_V18") && getenv("H3_CMAT_V18")[0] != '0') ? 1 : 0;
        if (use_v18 && s_gemm_v18_id >= 0 && !(M % 128u) && !(N % 128u) && !(K % 32u)) {
            uint32_t p18[4] = { M, N, K, 0 };
            wubumm_vk_buf_t *b18[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
            return wubumm_vk_dispatch(ctx, s_gemm_v18_id, b18, 5, p18, 4, N / 128u, M / 128u, 1);
        }
    }
    {   /* v17: 128x256 tile + double-buffer (env H3_CMAT_V17; wins over v16 when on). */
        static int use_v17 = -1;
        if (use_v17 < 0) use_v17 = (getenv("H3_CMAT_V17") && getenv("H3_CMAT_V17")[0] != '0') ? 1 : 0;
        if (use_v17 && s_gemm_v17_id >= 0 && !(M % 128u) && !(N % 256u) && !(K % 32u)) {
            uint32_t p17[4] = { M, N, K, 0 };
            wubumm_vk_buf_t *b17[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
            return wubumm_vk_dispatch(ctx, s_gemm_v17_id, b17, 5, p17, 4, N / 256u, M / 128u, 1);
        }
    }
    {   /* v16: v10s tile/swizzle + double-buffered mainloop. Env opt-in (H3_CMAT_V16=1)
         * until bench + md5 gates pass; same shape guards as v10s. */
        static int use_v16 = -1;
        if (use_v16 < 0) use_v16 = getenv("H3_NO_CMAT_V16") ? 0 : 1;  /* default ON: bit-identical @256p, 720p step0 590s vs ~900s v10s-era */
        if (use_v16 && s_gemm_v16_id >= 0 && !(M % 128u) && !(N % 128u) && !(K % 32u)) {
            uint32_t p16[4] = { M, N, K, 0 };
            wubumm_vk_buf_t *b16[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
            return wubumm_vk_dispatch(ctx, s_gemm_v16_id, b16, 5, p16, 4, N / 128u, M / 128u, 1);
        }
    }
    {   /* M-Chunk experiment (H3_GEMM_MCHUNK=<rows>): split large-M GEMMs into row chunks.
         * Hypothesis: the 720p tile collapse (11 -> 2.3 TFLOPS eff.) is large-M occupancy/L2
         * behaviour; @480p-sized chunks may restore per-tile efficiency. Off by default. */
        static int gemm_mchunk = -1;
        if (gemm_mchunk < 0) { const char *e = getenv("H3_GEMM_MCHUNK"); gemm_mchunk = e ? atoi(e) : 0; }
        if (gemm_mchunk > 0 && use_v10s && s_gemm_v10s_id >= 0 && !(M % 128u) && !(N % 128u) && !(K % 32u)
            && (int)M > gemm_mchunk && ((int)M % gemm_mchunk) == 0 && (gemm_mchunk % 128) == 0) {
            uint32_t ao0 = a_f16->offset, co0 = c_f32->offset;
            int rc = 0;
            for (uint32_t m0 = 0; m0 < M; m0 += (uint32_t)gemm_mchunk) {
                uint32_t p10s[4] = { (uint32_t)gemm_mchunk, N, K, 0 };
                wubumm_vk_buf_t *b10s[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
                a_f16->offset = ao0 + m0 * K * 2u;
                c_f32->offset = co0 + m0 * N * 4u;
                rc = wubumm_vk_dispatch(ctx, s_gemm_v10s_id, b10s, 5, p10s, 4, N / 128u, (uint32_t)gemm_mchunk / 128u, 1);
                if (rc) break;
            }
            a_f16->offset = ao0; c_f32->offset = co0;
            return rc;
        }
    }
    if (use_v10s && s_gemm_v10s_id >= 0 && !(M % 128u) && !(N % 128u) && !(K % 32u)) {
        uint32_t p10s[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b10s[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v10s_id, b10s, 5, p10s, 4, N / 128u, M / 128u, 1);
    }
    static int use_v13 = -1;
    /* DEFAULT ON. Five interleaved runs each, ranges NON-OVERLAPPING, all bit-identical to a26
     * (cos 1.000000000 / maxabs 0.000e+00):
     *   v11 (stride 32): 927.14 / 927.27 / 933.22 / 941.51 / 945.33 ms
     *   v13 (stride 40): 773.98 / 777.31 / 784.09 / 791.34 / 791.83 ms
     * -154 ms/block = 16.4%, six noise floors wide, from ONE constant. H3_NO_CMAT_V13=1 restores v11. */
    /* v15 = v13 with PADW 56. Both are gcd(stride,32)=4, so this tests whether the bank ROTATION
     * matters at all, or whether only the gcd does. Opt-in (H3_CMAT_V15=1) until measured. */
    static int use_v15 = -1;
    if (use_v15 < 0) use_v15 = (getenv("H3_CMAT_V15") && getenv("H3_CMAT_V15")[0] != '0') ? 1 : 0;
    if (use_v15 && s_gemm_v15_id >= 0 && !(M % 256u) && !(N % 128u) && !(K % 32u)) {
        uint32_t p15[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b15[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v15_id, b15, 5, p15, 4, N / 128u, M / 256u, 1);
    }
    if (use_v13 < 0) use_v13 = getenv("H3_NO_CMAT_V13") ? 0 : 1;
    if (use_v13 && s_gemm_v13_id >= 0 && !(M % 256u) && !(N % 128u) && !(K % 32u)) {
        uint32_t p13[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b13[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v13_id, b13, 5, p13, 4, N / 128u, M / 256u, 1);
    }
    static int use_v12 = -1;
    /* FALSIFIED on measurement (2 runs, bit-identical cos 1.000000000 / maxabs 0):
     *   v11 928.08 / 930.98 ms      v12 4469.18 / 4470.26 ms  -> 4.8x SLOWER
     * Eight 16x16 accumulators per warp is 64 registers of C alone, so the warp spills; the doubled
     * tile also doubles nothing that matters because the resident-warp count is already pinned at 32
     * by the 1024-thread block. Bigger tiles past 256x128 lose. Kept registered but OFF, env-gated,
     * so the negative is reproducible instead of folklore. */
    if (use_v12 < 0) use_v12 = getenv("H3_CMAT_V12") ? 1 : 0;
    if (use_v12 && s_gemm_v12_id >= 0 && !(M % 256u) && !(N % 256u) && !(K % 32u)) {
        uint32_t p12[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b12[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v12_id, b12, 5, p12, 4, N / 256u, M / 256u, 1);
    }
    static int use_v11 = -1;
    /* DEFAULT ON: three runs each, non-overlapping ranges, all BIT-IDENTICAL to a26
     * (cos 1.000000000 / maxabs 0.000e+00):
     *   v10 1020.72 / 1028.45 / 1028.77 ms
     *   v11  917.09 /  939.61 /  946.19 ms
     * ~92 ms/block, 9%, far outside the 25 ms noise floor. H3_NO_CMAT_V11=1 restores v10, and any
     * shape v11 cannot tile (M % 256 != 0) falls through to v10 then v9 then v6. */
    if (use_v11 < 0) use_v11 = getenv("H3_NO_CMAT_V11") ? 0 : 1;
    if (use_v11 && s_gemm_v11_id >= 0 && !(M % 256u) && !(N % 128u) && !(K % 32u)) {
        uint32_t p11[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b11[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v11_id, b11, 5, p11, 4, N / 128u, M / 256u, 1);
    }
    if (want_v10 && s_gemm_v10_id >= 0 && !(M % 128u) && !(N % 128u) && !(K % 32u)) {
        uint32_t p10[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b10[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v10_id, b10, 5, p10, 4, N / 128u, M / 128u, 1);
    }
    const int want_v9 = (g_gemm_force == 2) ? 1 : ((g_gemm_force == 1) ? 0 : use_v9);
    if (want_v9 && s_gemm_v9_id >= 0 && !(M % 128u) && !(N % 64u) && !(K % 32u)) {
        uint32_t p9[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b9[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v9_id, b9, 5, p9, 4, N / 64u, M / 128u, 1);
    }
    /* A shape v9 cannot tile must FALL THROUGH to v6, not return -1: the caller does not treat a
     * failed GEMM as fatal, so returning -1 here silently produced an uncomputed output and made
     * the whole model diverge ("After block 50: range=[-723347.9, 790578.8]"). The M=64 bench
     * shape, and any model GEMM whose M is not a multiple of 128, land here. */
    /* v7 is the same tiling with the shared-memory staging removed: coopMatLoad reads straight
     * from the storage buffers, which deletes 10,752 staging instructions per 32 MMAs (L104)
     * along with all 336 barriers. Opt-in until it is measured against v6. */
    const char *v7env = getenv("H3_CMAT_V7");
    static int use_v7 = -1;
    if (use_v7 < 0)
        use_v7 = (v7env && v7env[0] && !(v7env[0] == '0' && v7env[1] == '\0')) ? 1 : 0;
    if (use_v7 && s_gemm_v7_id >= 0) {
        if ((M % 64u) || (N % 64u) || (K % 16u)) {
            fprintf(stderr, "VK-COOPMAT-V7: shape %ux%ux%u needs M%64 N%64 K%16\n", M, N, K);
            return -1;
        }
        uint32_t pv7[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b7[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v7_id, b7, 5, pv7, 4, N / 64u, M / 64u, 1);
    }
    /* v8 is v6 with the shared staging rows padded 32 -> 36 halves, which spreads the staging
     * stores over 16 distinct banks instead of 2 (8-way conflicts removed). Opt-in until it is
     * measured and cosine-compared against v6. */
    const char *v8env = getenv("H3_CMAT_V8");
    static int use_v8 = -1;
    if (use_v8 < 0)
        use_v8 = (v8env && v8env[0] && !(v8env[0] == '0' && v8env[1] == '\0')) ? 1 : 0;
    if (use_v8 && s_gemm_v8_id >= 0 && !(M % 64u) && !(N % 64u) && !(K % 32u)) {
        uint32_t p8[4] = { M, N, K, 0 };
        wubumm_vk_buf_t *b8[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
        return wubumm_vk_dispatch(ctx, s_gemm_v8_id, b8, 5, p8, 4, N / 64u, M / 64u, 1);
    }
    if (s_gemm_v6_id < 0) return -1;
    if ((M % 64u) || (N % 64u) || (K % 32u)) {
        fprintf(stderr, "VK-COOPMAT-V6: shape %ux%ux%u needs M%64 N%64 K%32\n", M, N, K);
        return -1;
    }
    uint32_t p[4] = { M, N, K, 0 };
    wubumm_vk_buf_t *bufs[5] = { a_f16, w_f16, c_f32, a_f16, w_f16 };
    return wubumm_vk_dispatch(ctx, s_gemm_v6_id, bufs, 5, p, 4, N / 64u, M / 64u, 1);
}

/* int8 GEMM on the KHR cooperative-matrix path: A and W are int8 [M][K] / [N][K] row-major, C is f32 [M][N].
 * Tile contract: M % 128 == 0, N % 128 == 0, K % 32 == 0. Any other shape returns -1 so the caller keeps the f16
 * path instead of consuming a half-computed matrix. */
/* f16 GEMM from the source-built kernel (src/vulkan/gemm_f16cm.comp): 128x128 tile, 16 subgroups, f32 output.
 * M % 128 == 0 and N % 128 == 0 required; K % 16 == 0. Returns -1 otherwise so the caller keeps the blob path. */
int wubumm_vk_gemm_f16cm(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                         wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                         uint32_t M, uint32_t N, uint32_t K) {
    if (!ctx || !c_f32 || !a_f16 || !w_f16 || s_gemm_f16cm_id < 0) return -1;
    if ((M % 128u) || (N % 128u) || (K % 16u)) return -1;
    uint32_t p[4] = { M, N, K, 0 };
    wubumm_vk_buf_t *bufs[3] = { a_f16, w_f16, c_f32 };
    return wubumm_vk_dispatch(ctx, s_gemm_f16cm_id, bufs, 3, p, 4, N / 128u, M / 128u, 1);
}

/* Diagnostic twin of the tiled int8 kernel: one subgroup, one 16x16 tile, int32 output, no staging. Exists so a
 * wrong answer can be attributed to the muladd itself or to the tiling layer instead of both at once. */
int wubumm_vk_gemm_coopmat_i8_probe(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_i32,
                                    wubumm_vk_buf_t *a_i8, wubumm_vk_buf_t *w_i8,
                                    uint32_t M, uint32_t N, uint32_t K) {
    if (!ctx || !c_i32 || !a_i8 || !w_i8 || s_gemm_i8cm_probe_id < 0) return -1;
    if ((M % 16u) || (N % 16u) || (K % 32u)) return -1;
    uint32_t p[4] = { M, N, K, 0 };
    wubumm_vk_buf_t *bufs[3] = { a_i8, w_i8, c_i32 };
    return wubumm_vk_dispatch(ctx, s_gemm_i8cm_probe_id, bufs, 3, p, 4, N / 16u, M / 16u, 1);
}

/* Self-test for the int8 cooperative-matrix GEMM: synthetic int8 operands checked against a CPU
 * integer reference, so "does the int8 path compute the right integers" is answered before anyone builds
 * a quantisation pipeline on top of it. 128x128x32 satisfies the kernel's M%128 / N%128 / K%32 guards. */
int wubumm_vk_quant_act_i8(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *q_i8, wubumm_vk_buf_t *s_f32,
                           wubumm_vk_buf_t *x_f16, uint32_t M, uint32_t K) {
    if (getenv("H3_I8_SELFTEST"))
    if (s_quant_i8_id < 0) return -1;
    uint32_t p[4] = { M, K, 0u, 0u };
    wubumm_vk_buf_t *b[3] = { x_f16, q_i8, s_f32 };
    /* The shader is one-invocation-per-row with local_size_x=64, so the grid must cover M threads:
     * dispatching M *workgroups* would launch 64x the rows and most would early-out. */
    const uint32_t gx = (M + 63u) / 64u;
    const int rc = wubumm_vk_dispatch(ctx, s_quant_i8_id, b, 3, p, 4, gx, 1, 1);
    if (getenv("H3_I8_SELFTEST"))
    return rc;
}

/* Applies sa[row] * sw[col] to an int8 GEMM result in place. This is the whole difference between the
 * integer kernel output and a usable product, and it lives here rather than inside the GEMM because the
 * GEMM must stay a pure integer machine that can be tested against a CPU reference exactly. */
int wubumm_vk_gemm_scale_rowcol(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                                wubumm_vk_buf_t *sr_f32, wubumm_vk_buf_t *sc_f32,
                                uint32_t M, uint32_t N) {
    if (!ctx || !c_f32 || !sr_f32 || !sc_f32) return -1;
    if (s_scale_rowcol_id < 0) return -1;
    uint32_t p[4] = { M, N, 0u, 0u };
    wubumm_vk_buf_t *b[3] = { c_f32, sr_f32, sc_f32 };
    const uint32_t gx = (N + 15u) / 16u, gy = (M + 15u) / 16u;
    return wubumm_vk_dispatch(ctx, s_scale_rowcol_id, b, 3, p, 4, gx, gy, 1);
}

/* Diagnostic only: proves whether int8 SSBO reads survive a large grid. Contains no cooperative
 * matrix and no int8 arithmetic, so it separates "int8 storage is broken here" from "int8 coopmat is
 * broken here" - the two explanations for the same device loss. */
int wubumm_vk_i8ssbo_probe(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out_i32, wubumm_vk_buf_t *a_i8, uint32_t n) {
    if (!ctx || !out_i32 || !a_i8 || s_i8ssbo_probe_id < 0) return -1;
    uint32_t p[4] = { n, 0u, 0u, 0u };
    wubumm_vk_buf_t *b[2] = { a_i8, out_i32 };
    const uint32_t gx = (n + 1023u) / 1024u;
    return wubumm_vk_dispatch(ctx, s_i8ssbo_probe_id, b, 2, p, 4, gx, 1, 1);
}

int wubumm_vk_i8gemm_selftest(wubumm_vk_ctx_t *ctx) {
    const uint32_t M = 128u, N = 128u, K = 32u;
    int8_t *a = (int8_t *)malloc((size_t)M * K), *w = (int8_t *)malloc((size_t)N * K);
    int32_t *ref = (int32_t *)malloc((size_t)M * N * sizeof(int32_t));
    for (uint32_t i = 0; i < M; i++)
        for (uint32_t k = 0; k < K; k++)
            a[(size_t)i * K + k] = (int8_t)((int)((i * 7u + k * 13u) % 17u) - 8);
    for (uint32_t n = 0; n < N; n++)
        for (uint32_t k = 0; k < K; k++)
            w[(size_t)n * K + k] = (int8_t)((int)((n * 5u + k * 3u) % 19u) - 9);
    for (uint32_t i = 0; i < M; i++)
        for (uint32_t n = 0; n < N; n++) {
            int32_t s = 0;
            for (uint32_t k = 0; k < K; k++) s += (int32_t)a[(size_t)i * K + k] * (int32_t)w[(size_t)n * K + k];
            ref[(size_t)i * N + n] = s;
        }
    wubumm_vk_buf_t *ba = wubumm_vk_buf_create(ctx, (size_t)M * K, 1);
    wubumm_vk_buf_t *bw = wubumm_vk_buf_create(ctx, (size_t)N * K, 1);
    wubumm_vk_buf_t *bc = wubumm_vk_buf_create(ctx, (size_t)M * N * sizeof(float), 1);
    float *out = (float *)malloc((size_t)M * N * sizeof(float));
    if (!ba || !bw || !bc || !out) { fprintf(stderr, "I8SELFTEST alloc failed\n"); return 1; }
    wubumm_vk_buf_upload(ctx, ba, a, (size_t)M * K);
    wubumm_vk_buf_upload(ctx, bw, w, (size_t)N * K);
    wubumm_vk_buf_zero(ctx, bc, (size_t)M * N * sizeof(float));
    const int rc = wubumm_vk_gemm_coopmat_i8(ctx, bc, ba, bw, M, N, K);
    wubumm_vk_buf_download(ctx, bc, out, (size_t)M * N * sizeof(float));
    int bad = 0; float worst = 0.f; float sample_got = 0.f, sample_ref = 0.f;
    for (size_t t = 0; t < (size_t)M * N; t++) {
        const float d = fabsf(out[t] - (float)ref[t]);
        if (d > worst) { worst = d; sample_got = out[t]; sample_ref = (float)ref[t]; }
        if (d > 0.5f) bad++;
    }
    fprintf(stderr, "I8SELFTEST rc=%d worst=%.1f got=%.0f ref=%.0f mismatches=%d/%u %s\n",
            rc, worst, sample_got, sample_ref, bad, M * N, bad ? "FAIL" : "PASS");
    free(a); free(w); free(ref); free(out);
    return bad ? 1 : 0;
}

int wubumm_vk_gemm_coopmat_i8(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                              wubumm_vk_buf_t *a_i8, wubumm_vk_buf_t *w_i8,
                              uint32_t M, uint32_t N, uint32_t K) {
    if (!ctx || !c_f32 || !a_i8 || !w_i8 || s_gemm_i8cm_id < 0) return -1;
    if ((M % 128u) || (N % 128u) || (K % 32u)) return -1;
    uint32_t p[4] = { M, N, K, 0 };
    wubumm_vk_buf_t *bufs[3] = { a_i8, w_i8, c_f32 };
    return wubumm_vk_dispatch(ctx, s_gemm_i8cm_id, bufs, 3, p, 4, N / 128u, M / 128u, 1);
}

/* Same GEMM through GL_NV_cooperative_matrix (NVIDIA's native path). The KHR flavour
 * produced zeros on Turing in L22 despite correct SPIR-V, so this is the control. */
int wubumm_vk_gemm_coopmat_nv(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                              wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                              uint32_t M, uint32_t N, uint32_t K, int zero_c) {
    if (!ctx || !c_f32 || !a_f16 || !w_f16 || s_gemm_cm_nv_id < 0) return -1;
    if ((M % 16) || (N % 16) || (K % 16)) {
        fprintf(stderr, "VK-COOPMAT-NV: shape %ux%ux%u is not a multiple of 16\n", M, N, K);
        return -1;
    }
    if (zero_c && wubumm_vk_buf_zero(ctx, c_f32, (size_t)M * N * sizeof(float)) != 0) return -1;
    uint32_t p[4] = { M, N, K, 0 };
    wubumm_vk_buf_t *bufs[3] = { a_f16, w_f16, c_f32 };
    return wubumm_vk_dispatch(ctx, s_gemm_cm_nv_id, bufs, 3, p, 4, N / 16u, M / 16u, 1);
}

/* Widen src_f16 (packed halves) into dst_f32 at element offset dst_elem_off.
 * Returns 0 on success. The caller must have the F16 data already resident on the
 * device (it is uploaded like any other buffer). */
int wubumm_vk_widen_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *src_f16,
                        wubumm_vk_buf_t *dst_f32, uint32_t n_elems,
                        uint32_t src_elem_off, uint32_t dst_elem_off) {
    if (!ctx || s_f16_to_f32_id < 0 || n_elems == 0) return -1;
    uint32_t p[4] = {n_elems, src_elem_off, dst_elem_off, 0};
    wubumm_vk_buf_t *bufs[2] = {src_f16, dst_f32};
    uint32_t groups = (n_elems + 511u) / 512u;
    return wubumm_vk_dispatch(ctx, s_f16_to_f32_id, bufs, 2, p, 4, groups, 1, 1);
}

void wubumm_vk_upload_end(wubumm_vk_ctx_t *ctx) {
    if (wubumm_vk_r2x_mode == 1) return;
    if (wubumm_vk_r2x_mode == 2) {
        if (getenv("H3_ASYNC_R2X") || wubumm_vk_r2x_chunked(r2x_parity)) wubumm_vk_r2x_wait(r2x_parity);
        else wubumm_vk_r2x_replay(ctx, r2x_parity);
        return;
    }
    if (up_pipe_on() && up_cap > 0) {
        if (upload_count) up_flush(ctx);   /* ship the tail region; do NOT drain the ring here:
             * slot fences are waited lazily on reuse (upload_begin/up_flush). Draining queued
             * behind the previous block's compute in this same queue and cost ~a full block
             * of compute per block at 720p (PHASE weights ~11 s paced by GPU completion). */
        if (getenv("H3_UPLOAD_SPLIT"))
            fprintf(stderr, "VK-UPLOAD-PIPE: cpu memcpy %.1fms, submit+wait %.1fms (cumulative)\n",
                    up_cpu_ms, up_gpu_ms);
        return;
    }
    if (!upload_cmd || upload_count == 0) return;
    vkEndCommandBuffer(upload_cmd);
    /* Submit and wait */
    VkFence fence;
    VkFenceCreateInfo fi = {0};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(upload_dev, &fi, NULL, &fence);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &upload_cmd;
    double up_g0 = up_now_ms();
    submit_lock();
    submit_locked(upload_queue, 1, &si, fence);
    submit_unlock();
    vkWaitForFences(upload_dev, 1, &fence, VK_TRUE, 60000000000ULL);
    vkDestroyFence(upload_dev, fence, NULL);
    up_gpu_ms += up_now_ms() - up_g0;
    fprintf(stderr, "VK-UPLOAD-BATCH: %d copies, %zu bytes\n", upload_count, upload_stg_used);
    if (getenv("H3_UPLOAD_SPLIT"))
        fprintf(stderr, "VK-UPLOAD-SPLIT: cpu memcpy %.1fms, gpu submit+wait %.1fms (cumulative)\n",
                up_cpu_ms, up_gpu_ms);
}

/* Wait for queued copies to finish. Both wubumm_vk_buf_upload paths already submit on their own fence and block on
 * it before returning, and the mapped path is a plain memcpy into host-visible memory, so today this drains the queue
 * rather than tracking fences: it stays correct if a caller switches to wubumm_vk_buf_upload_nowait later, which was
 * declared and is not yet used anywhere. It existed only as a declaration until a bench that calls it was built, which
 * is why nobody noticed there was no definition. */
void wubumm_vk_wait_uploads(wubumm_vk_ctx_t *ctx) {
    if (!ctx || !ctx->queue) return;
    vkQueueWaitIdle(ctx->queue);
}

/* Legacy single-upload function (uses batch path internally) */
void wubumm_vk_buf_upload(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size) {
    if (!ctx || !buf || !data) return;
    /* Refuse an oversize copy instead of issuing it. vkCmdCopyBuffer with dstOffset + size past the
     * end of the buffer is undefined behaviour; on this driver the tail was silently dropped, which
     * is how a 2x-under-allocated weight buffer (dc0dc62 sized bq..bf2 as f16 while both their
     * writer and their GEMM are f32) still "ran" and produced a mosaic instead of an error. Check
     * against `alloc` -- the parent allocation -- because on a view `size` is a length that starts
     * at `offset`; fall back to `size` for buffers created without an explicit alloc. Loud, never
     * silent: a refused upload leaves stale bytes and must be visible in the log. */
    {
        const size_t room = buf->alloc ? buf->alloc : buf->size;
        const size_t need = (size_t)buf->offset + size;
        if (room && need > room) {
            static int overruns = 0;
            if (overruns++ < 24)
                fprintf(stderr, "VK-UPLOAD-OVERRUN: refusing %zu bytes at offset %u into a %zu-byte "
                                "buffer (%zu over) -- the caller sized the buffer for a different element width\n",
                        size, (unsigned)buf->offset, room, need - room);
            return;
        }
    }
    if (buf->mapped) { memcpy((char*)buf->mapped + buf->offset, data, size); return; }
    /* Persistent staging buffer (allocated once, reused) */
    static VkBuffer stg_buf = VK_NULL_HANDLE;
    static VkDeviceMemory stg_mem = VK_NULL_HANDLE;
    static void *stg_ptr = NULL;
    static size_t stg_size = 0;
    static VkDevice stg_dev = VK_NULL_HANDLE;
    static int initialized = 0;
    
    if (!initialized) {
        /* Sized to hold the LARGEST single upload (one block's int8 weights ~= 280-370 MB).
         * At 200 MB every block exceeded it and fell into the per-call dedicated-staging path below:
         * vkCreateBuffer + vkAllocateMemory + map for 280 MB, once per block per step, measured at
         * 24055 ms/block of load+upload against 67 ms of compute. Allocate it once instead. */
        stg_size = 512u * 1024u * 1024u;
        VkBufferCreateInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = stg_size;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    set_staging_sharing(ctx, &bi, fams_stg);
        set_staging_sharing(ctx, &bi, fams_stg);
        vkCreateBuffer(ctx->device, &bi, NULL, &stg_buf);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx->device, stg_buf, &mr);
        VkMemoryAllocateInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u<<i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                ai.memoryTypeIndex = i; break;
            }
        }
        vkAllocateMemory(ctx->device, &ai, NULL, &stg_mem);
        vkBindBufferMemory(ctx->device, stg_buf, stg_mem, 0);
        vkMapMemory(ctx->device, stg_mem, 0, stg_size, 0, &stg_ptr);
        stg_dev = ctx->device;
        initialized = 1;
    }
    
    /* For large uploads, allocate dedicated staging */
    if (size > stg_size) {
        VkBufferCreateInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    set_staging_sharing(ctx, &bi, fams_stg);
        set_staging_sharing(ctx, &bi, fams_stg);
        VkBuffer lcl_stg;
        vkCreateBuffer(stg_dev, &bi, NULL, &lcl_stg);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(stg_dev, lcl_stg, &mr);
        VkMemoryAllocateInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u<<i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                ai.memoryTypeIndex = i; break;
            }
        }
        VkDeviceMemory lcl_mem;
        vkAllocateMemory(stg_dev, &ai, NULL, &lcl_mem);
        vkBindBufferMemory(stg_dev, lcl_stg, lcl_mem, 0);
        void *lcl_ptr;
        vkMapMemory(stg_dev, lcl_mem, 0, size, 0, &lcl_ptr);
        memcpy(lcl_ptr, data, size);
        
        VkCommandBufferAllocateInfo cai = {0};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = work_pool_get(ctx);
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cmd;
        vkAllocateCommandBuffers(stg_dev, &cai, &cmd);
        VkCommandBufferBeginInfo bbi = {0};
        bbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bbi);
        /* Global barrier: ensure all CPU writes are visible to GPU */
        VkMemoryBarrier barrier2 = {0};
        barrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier2.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        barrier2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier2, 0, NULL, 0, NULL);
        VkBufferCopy copy = {0};
        copy.srcOffset = 0; copy.dstOffset = buf->offset; copy.size = size;
        vkCmdCopyBuffer(cmd, lcl_stg, buf->buffer, 1, &copy);
        vkEndCommandBuffer(cmd);
        VkFence fence;
        VkFenceCreateInfo fi = {0};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vkCreateFence(stg_dev, &fi, NULL, &fence);
        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        submit_locked(ctx->queue, 1, &si, fence);
        vkWaitForFences(stg_dev, 1, &fence, VK_TRUE, 60000000000ULL);
        vkDestroyFence(stg_dev, fence, NULL);
        vkFreeCommandBuffers(stg_dev, ctx->cmd_pool, 1, &cmd);
        vkUnmapMemory(stg_dev, lcl_mem);
        vkDestroyBuffer(stg_dev, lcl_stg, NULL);
        vkFreeMemory(stg_dev, lcl_mem, NULL);
        return;
    }
    
    /* Standard path: persistent staging + dedicated command buffer per upload + wait */
    memcpy(stg_ptr, data, size);
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = work_pool_get(ctx);
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);
    VkCommandBufferBeginInfo bbi = {0};
    bbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bbi);
    /* Global barrier: ensure all CPU writes are visible to GPU */
    VkMemoryBarrier barrier = {0};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, NULL, 0, NULL);
    VkBufferCopy copy = {0};
    copy.srcOffset = 0; copy.dstOffset = buf->offset; copy.size = size;
    vkCmdCopyBuffer(cmd, stg_buf, buf->buffer, 1, &copy);
    vkEndCommandBuffer(cmd);
    VkFence fence;
    VkFenceCreateInfo fi = {0}; fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(stg_dev, &fi, NULL, &fence);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    submit_locked(ctx->queue, 1, &si, fence);
    vkWaitForFences(stg_dev, 1, &fence, VK_TRUE, 60000000000ULL);
    vkDestroyFence(stg_dev, fence, NULL);
    vkFreeCommandBuffers(stg_dev, ctx->cmd_pool, 1, &cmd);
}

/* Batch upload path: record multiple copies into one command buffer, submit once. */
#define BATCH_STG_SIZE (512*1024*1024)  /* 512MB staging per batch */
static VkCommandBuffer batch_cmd = NULL;
static VkCommandBuffer batch_cmd_get(void) { return batch_cmd; }
static VkBuffer batch_stg_buf = VK_NULL_HANDLE;
static VkDeviceMemory batch_stg_mem = VK_NULL_HANDLE;
static void *batch_stg_ptr = NULL;
static size_t batch_stg_used = 0;
static VkDevice batch_dev = VK_NULL_HANDLE;
static VkQueue batch_queue = VK_NULL_HANDLE;
static VkCommandPool batch_pool = VK_NULL_HANDLE;

void wubumm_vk_upload_batch2_begin(wubumm_vk_ctx_t *ctx) {
    if (!ctx) return;
    batch_dev = ctx->device;
    batch_queue = ctx->queue;
    batch_pool = ctx->cmd_pool;
    batch_stg_used = 0;
    if (!batch_stg_ptr) {
        VkBufferCreateInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = BATCH_STG_SIZE;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    set_staging_sharing(ctx, &bi, fams_stg);
        set_staging_sharing(ctx, &bi, fams_stg);
        vkCreateBuffer(ctx->device, &bi, NULL, &batch_stg_buf);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx->device, batch_stg_buf, &mr);
        VkMemoryAllocateInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u<<i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                ai.memoryTypeIndex = i; break;
            }
        }
        vkAllocateMemory(ctx->device, &ai, NULL, &batch_stg_mem);
        vkBindBufferMemory(ctx->device, batch_stg_buf, batch_stg_mem, 0);
        vkMapMemory(ctx->device, batch_stg_mem, 0, BATCH_STG_SIZE, 0, &batch_stg_ptr);
    }
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = work_pool_get(ctx); cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    vkAllocateCommandBuffers(ctx->device, &cai, &batch_cmd);
    VkCommandBufferBeginInfo bbi = {0};
    bbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(batch_cmd, &bbi);
}

void wubumm_vk_upload_batch2_add(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size) {
    if (!ctx || !buf || !data || !batch_cmd) return;
    if (buf->mapped) { memcpy((char*)buf->mapped + buf->offset, data, size); return; }
    if (batch_stg_used + size > BATCH_STG_SIZE) {
        fprintf(stderr, "BATCH OVERFLOW: used=%zu size=%zu\n", batch_stg_used, size);
        return;
    }
    memcpy((uint8_t*)batch_stg_ptr + batch_stg_used, data, size);
    VkBufferCopy copy = {0};
    copy.srcOffset = batch_stg_used;
    copy.dstOffset = buf->offset;
    copy.size = size;
    vkCmdCopyBuffer(batch_cmd, batch_stg_buf, buf->buffer, 1, &copy);
    batch_stg_used += size;
}

void wubumm_vk_upload_batch2_flush(wubumm_vk_ctx_t *ctx) {
    if (!batch_cmd) return;
    vkEndCommandBuffer(batch_cmd);
    VkFence fence;
    VkFenceCreateInfo fi = {0};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(batch_dev, &fi, NULL, &fence);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &batch_cmd;
    submit_locked(batch_queue, 1, &si, fence);
    vkWaitForFences(batch_dev, 1, &fence, VK_TRUE, 60000000000ULL); /* 60s timeout for large uploads */
    vkDestroyFence(batch_dev, fence, NULL);
    vkFreeCommandBuffers(batch_dev, batch_pool, 1, &batch_cmd);
    batch_cmd = NULL;
}

/* Upload without wait — for batching. Caller must ensure GPU is done before buffer is used. */
void wubumm_vk_buf_upload_nowait(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size) {
    if (!ctx || !buf || !data) return;
    if (buf->mapped) { memcpy((char*)buf->mapped + buf->offset, data, size); return; }
    if (!ctx->staging || ctx->staging->size < size) {
        if (ctx->staging) wubumm_vk_buf_destroy(ctx, ctx->staging);
        ctx->staging = wubumm_vk_buf_create(ctx, size, 1);
        if (!ctx->staging) { fprintf(stderr, "VK-UPLOAD-NOSTG\n"); return; }
    }
    wubumm_vk_buf_t *stg = ctx->staging;
    if (!stg->mapped) return;
    memcpy(stg->mapped, data, size);
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = work_pool_get(ctx); ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy copy = {0};
    copy.srcOffset = 0; copy.dstOffset = buf->offset; copy.size = size;
    vkCmdCopyBuffer(cmd, stg->buffer, buf->buffer, 1, &copy);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    submit_locked(ctx->queue, 1, &si, VK_NULL_HANDLE);
    /* Don't wait — just free the command buffer later */
    /* NOTE: This is unsafe without proper synchronization! */
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
}

/* Upload batching: record multiple copies into one command buffer, submit once.
 * Uses a large staging buffer (128MB) to hold all weights for one block. */
/* THREAD-LOCAL batch state. This is the path prepare_block_weights uses for weights, and sharing it
 * meant two threads recording into ONE command buffer: the second thread's begin/end re-records a
 * buffer the first is still submitting. Symptoms are a truncated batch, dropped copies and
 * VK_ERROR_DEVICE_LOST. Per thread also means a per-thread fence, so the flush never has to call
 * vkQueueWaitIdle - which the spec requires to be externally synchronised across the WHOLE device
 * and which thus races with the other thread's vkQueueSubmit. */
static __declspec(thread) VkCommandBuffer upload_batch_cmd = NULL;
static __declspec(thread) wubumm_vk_ctx_t *upload_batch_ctx = NULL;
static __declspec(thread) uint8_t *upload_batch_staging = NULL;
static __declspec(thread) VkBuffer upload_batch_staging_buf = VK_NULL_HANDLE;
static __declspec(thread) size_t upload_batch_staging_size = 0;
static __declspec(thread) size_t upload_batch_staging_used = 0;
static __declspec(thread) VkFence upload_batch_fence = VK_NULL_HANDLE;

void wubumm_vk_upload_batch_begin(wubumm_vk_ctx_t *ctx) {
    if (!ctx) return;
    upload_batch_ctx = ctx;
    upload_batch_staging_used = 0;
    /* Allocate 128MB staging buffer if needed */
    if (!upload_batch_staging || upload_batch_staging_size < 128*1024*1024) {
        if (upload_batch_staging) wubumm_vk_buf_destroy(ctx, (wubumm_vk_buf_t*)upload_batch_staging);
        // Create a host-visible buffer for staging
        VkBufferCreateInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 128*1024*1024;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    set_staging_sharing(ctx, &bi, fams_stg);
        set_staging_sharing(ctx, &bi, fams_stg);
        VkBuffer buf; VkDeviceMemory mem;
        vkCreateBuffer(ctx->device, &bi, NULL, &buf);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(ctx->device, buf, &mr);
        VkMemoryAllocateInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        // Find host-visible + coherent memory
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((mr.memoryTypeBits & (1u<<i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                ai.memoryTypeIndex = i; break;
            }
        }
        vkAllocateMemory(ctx->device, &ai, NULL, &mem);
        vkBindBufferMemory(ctx->device, buf, mem, 0);
        vkMapMemory(ctx->device, mem, 0, 128*1024*1024, 0, (void**)&upload_batch_staging);
        upload_batch_staging_buf = buf;
        upload_batch_staging_size = 128*1024*1024;
    }
    /* Allocate command buffer */
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    /* pool family MUST match the queue this batch submits to (now the transfer queue) */
    cai.commandPool = copy_pool_get(ctx); cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    vkAllocateCommandBuffers(ctx->device, &cai, &upload_batch_cmd);
    if (upload_batch_fence == VK_NULL_HANDLE) {
        VkFenceCreateInfo fci = {0};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vkCreateFence(ctx->device, &fci, NULL, &upload_batch_fence);
    }
    VkCommandBufferBeginInfo bbi = {0};
    bbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(upload_batch_cmd, &bbi);
}

void wubumm_vk_upload_batch_add(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size) {
    if (!ctx || !buf || !data) return;
    if (!upload_batch_cmd) {
        /* This used to return silently, which turned "called add() before begin()" into an
         * all-zero result with no diagnostic anywhere. Say it out loud. */
        fprintf(stderr, "UPLOAD BATCH: add() called with no batch open - upload DROPPED\n");
        return;
    }
    if (buf->mapped) { memcpy((char*)buf->mapped + buf->offset, data, size); return; }
    /* Copy data into staging buffer at current offset */
    if (upload_batch_staging_used + size > upload_batch_staging_size) {
        fprintf(stderr, "UPLOAD BATCH OVERFLOW\\n");
        return;
    }
    memcpy(upload_batch_staging + upload_batch_staging_used, data, size);
    /* Record copy command */
    VkBufferCopy copy = {0};
    copy.srcOffset = upload_batch_staging_used;
    copy.dstOffset = buf->offset;
    copy.size = size;
    vkCmdCopyBuffer(upload_batch_cmd, upload_batch_staging_buf, buf->buffer, 1, &copy);
    upload_batch_staging_used += size;
}

void wubumm_vk_upload_batch_flush(wubumm_vk_ctx_t *ctx) {
    if (!upload_batch_cmd || !upload_batch_ctx) return;
    vkEndCommandBuffer(upload_batch_cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &upload_batch_cmd;
    submit_lock();
    /* Submit on the TRANSFER queue when the device exposes a separate one. Vulkan: submits to the same
     * queue start in order, so copies placed on the compute queue can never overlap the dispatches that
     * follow them - that is why hiding the upload made compute go 60 -> 86.5 ms instead of speeding the
     * run up. A different queue is the only way two threads make progress at once. The fence still
     * synchronises the handoff, so this stays correct. */
    VkQueue _uq = upload_batch_ctx->copy_queue ? upload_batch_ctx->copy_queue : upload_batch_ctx->queue;
    VkResult _sr = submit_locked(_uq, 1, &si, upload_batch_fence);
    submit_unlock();
    /* Wait on OUR fence, never vkQueueWaitIdle: that requires external synchronisation of every queue
     * on the device and would race with the other thread's submits. But an UNSIGNALLED fence waits
     * forever, so if the submit itself failed (a lost device being the common cause) the fence will
     * never signal - report and skip the wait instead of hanging the run with no output. */
    if (_sr != VK_SUCCESS) {
        fprintf(stderr, "VK-UPLOAD-BATCH: submit failed %d - %d copies dropped, not waiting on fence\n",
                (int)_sr, (int)si.commandBufferCount);
    } else {
        vkWaitForFences(upload_batch_ctx->device, 1, &upload_batch_fence, VK_TRUE, UINT64_MAX);
        vkResetFences(upload_batch_ctx->device, 1, &upload_batch_fence);
    }
    vkFreeCommandBuffers(upload_batch_ctx->device, copy_pool_get(upload_batch_ctx), 1, &upload_batch_cmd);
    upload_batch_cmd = NULL;
    upload_batch_ctx = NULL;
}

void wubumm_vk_buf_flush(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf) {
    if (!ctx || !buf || !buf->mapped) return;
    VkMappedMemoryRange range = {0};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = buf->memory;
    range.offset = 0;
    range.size = buf->size;
    vkFlushMappedMemoryRanges(ctx->device, 1, &range);
}

/* A readback must never observe dispatches that exist only in a recorded (unsubmitted) command
 * buffer, so every download first closes an open record session. Declared here because g_rec lives
 * further down the file. */
static void vk_rec_flush_if_open(wubumm_vk_ctx_t *ctx);

void wubumm_vk_buf_download(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, void *data, size_t size) {
    if (!ctx || !buf || !data) return;
    vk_rec_flush_if_open(ctx);
    /* Bounds check. Without it an over-long `size` is an out-of-bounds host read and a SIGSEGV
     * (run=139), which presents to the caller as a mysterious crash after a correct dispatch. */
    {
        /* `size` is the view's LENGTH STARTING AT `offset`, so `size - offset` underflows for any
         * view whose slot base is larger than its own length (hive slot 1+: offset 154 MB, size
         * 154 MB -> avail 0 -> a silent zero-length read that looks exactly like all-zero weights).
         * Bounds must be checked within the PARENT allocation: `alloc` when known, else offset+size. */
        size_t parent = (buf->alloc > buf->offset) ? buf->alloc : (size_t)(buf->offset + buf->size);
        size_t avail = (parent > buf->offset) ? (size_t)(parent - buf->offset) : 0;
        if (size > avail) {
            fprintf(stderr, "VK-DOWNLOAD-CLAMP: requested %zu but only %zu available (buf=%zu off=%zu)\n",
                    size, avail, (size_t)buf->size, (size_t)buf->offset);
            size = avail;
        }
        if (size == 0) return;
    }
    /* Destination capacity is NOT known to this function and was not checked anywhere: two call sites were
     * observed passing 78,167,040 bytes with destinations 36,864 bytes apart, which is a heap smash that surfaces
     * later as a SIGSEGV wherever the corruption lands. _msize asks the allocator directly, so this both proves the
     * mismatch and prevents it.
     *
     * BUT: _msize is only defined for a pointer returned by malloc/calloc/realloc, and several callers pass a
     * stack struct member or an interior pointer. Calling _msize on one of those raises the CRT invalid-parameter
     * handler, which calls _invoke_watson -> __fastfail(FAST_FAIL_INVALID_ARG) = 0xC0000409, printing NOTHING.
     * That was the whole "Vulkan-only binary crashes after two 512-byte buffers" mystery: it was this probe, not
     * the kernel, not CUDA, not the driver. Measured: exactly 2 hits per run, and once the guard stopped fastfailing
     * the run completed 50/50 blocks.
     *
     * HeapValidate first, and treat "not a heap block" as "capacity unknown, skip the clamp" -- an unverifiable
     * destination is not evidence of a mismatch, and killing the process over it is worse than not checking. */
#ifdef _MSC_VER
    if (HeapValidate(GetProcessHeap(), 0, data)) {
        size_t cap = _msize(data);
        if (size > cap) {
            fprintf(stderr, "VK-DOWNLOAD-DST-CLAMP: requested %zu but destination holds only %zu\n", size, cap);
            size = cap;
        }
    } else if (getenv("H3_DL_TRACE")) {
        fprintf(stderr, "DL-CAP: %p is not a default-heap block (stack/interior pointer) - capacity check skipped\n",
                data);
    }
#endif
    if (getenv("H3_DL_TRACE"))
        fprintf(stderr, "DL-ENTER buf=%p mapped=%p off=%zu size=%zu buf_size=%zu data=%p\n",
                (void*)buf, (void*)buf->mapped, (size_t)buf->offset, size,
                (size_t)buf->size, data);
    if (buf->mapped) {
        if (getenv("H3_DL_TRACE")) fprintf(stderr, "DL-MEMCPY start\n");
        memcpy(data, (const char*)buf->mapped + buf->offset, size);
        if (getenv("H3_DL_TRACE")) fprintf(stderr, "DL-MEMCPY done\n");
        return;
    }
    if (getenv("H3_DL_TRACE")) fprintf(stderr, "DL-STAGING path\n");
    const size_t CHUNK = 4 * 1024 * 1024;
    if (!ctx->staging || ctx->staging->size < CHUNK) {
        if (ctx->staging) wubumm_vk_buf_destroy(ctx, ctx->staging);
        g_prefer_cached = 1;
        ctx->staging = wubumm_vk_buf_create(ctx, CHUNK, 1);
        g_prefer_cached = 0;
        if (!ctx->staging) { fprintf(stderr, "VK-DOWNLOAD-NOSTG\n"); return; }
    }
    wubumm_vk_buf_t *stg = ctx->staging;
    size_t done = 0;
    while (done < size) {
        size_t n = size - done; if (n > CHUNK) n = CHUNK;
        VkCommandBufferAllocateInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = work_pool_get(ctx); ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(ctx->device, &ai, &cmd) != VK_SUCCESS || cmd == VK_NULL_HANDLE) {
            fprintf(stderr, "VK-DOWNLOAD-ALLOC-FAIL at done=%zu\n", done);
            return;
        }
        VkCommandBufferBeginInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        /* Barrier: flush GPU L2 cache after shader writes before DMA read */
        VkMemoryBarrier dbarrier = {0};
        dbarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        dbarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        dbarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &dbarrier, 0, NULL, 0, NULL);
        VkBufferCopy copy = {0};
        copy.srcOffset = buf->offset + done; copy.dstOffset = 0; copy.size = n;
        vkCmdCopyBuffer(cmd, buf->buffer, stg->buffer, 1, &copy);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        submit_locked(ctx->queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx->queue);
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        if (!stg->mapped) {
            fprintf(stderr, "VK-DOWNLOAD-NOMAP: staging buffer has no host mapping (size=%zu) - "
                            "aborting instead of memcpy from NULL (this was a SIGSEGV)\n", (size_t)stg->size);
            return;
        }
        memcpy((char*)data + done, stg->mapped, n);
        done += n;
    }
}

void wubumm_vk_buf_copy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *dst, wubumm_vk_buf_t *src, size_t size) {
    if (!ctx || !dst || !src) return;
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = work_pool_get(ctx); ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    /* Full barrier in separate command buffer to flush L2 cache */
    VkMemoryBarrier copy_barrier = {0};
    copy_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    copy_barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    copy_barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &copy_barrier, 0, NULL, 0, NULL);
    VkBufferCopy copy = {0, 0, size};
    vkCmdCopyBuffer(cmd, src->buffer, dst->buffer, 1, &copy);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    VkFence fence;
    VkFenceCreateInfo fi = {0}; fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(ctx->device, &fi, NULL, &fence);
    submit_locked(ctx->queue, 1, &si, fence);
    vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, 30000000000ULL);
    vkDestroyFence(ctx->device, fence, NULL);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
}

void wubumm_vk_buf_destroy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf) {
    if (!ctx || !buf) return;
    if (buf->buffer) vkDestroyBuffer(ctx->device, buf->buffer, NULL);
    if (buf->memory) vkFreeMemory(ctx->device, buf->memory, NULL);
    free(buf);
}

/* ---- Context ---- */

/* Fused INT8 dequant (+ optional ConvRot inverse) into an F32 destination. This is the kernel the
 * engine uses for INT8 checkpoints: the f16 variant it replaces could not fill an f32 buffer (it
 * packed halves, skipped the row term in its store address and ignored the per-matrix scale base). */
int wubumm_vk_convrot_i8_f32(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *i8_packed,
                             wubumm_vk_buf_t *scale, wubumm_vk_buf_t *out_f32,
                             uint32_t src_byte_offset, uint32_t dst_elem_offset,
                             uint32_t row_stride_bytes, uint32_t rows, uint32_t k,
                             uint32_t scale_row_offset, uint32_t rot) {
    if (!ctx || !i8_packed || !scale || !out_f32) return -1;
    if (rows == 0 || k == 0) return -1;
    if (k % 256u) {
        fprintf(stderr, "convrot_i8_f32: k=%u is not a multiple of 256 (ConvRot groups)\n", k);
        return -1;
    }
    int id = wubumm_vk_shader_id(ctx, "convrot_i8_f32_shader");
    if (id < 0) { fprintf(stderr, "convrot_i8_f32: shader not registered\n"); return -1; }
    /* Both ranges are checked against the PARENT allocation before dispatch. A shader store past the
     * end of its buffer is undefined behaviour in Vulkan and this driver aliases the allocations, so
     * an oversize write corrupts a neighbouring tensor instead of faulting - the exact failure that
     * made a 2x weight-buffer under-allocation look like a model bug. */
    const uint64_t src_need = (uint64_t)src_byte_offset
                            + (uint64_t)(rows - 1u) * row_stride_bytes + (uint64_t)k;
    const uint64_t src_have = i8_packed->alloc ? i8_packed->alloc : i8_packed->size;
    if (src_need > src_have) {
        fprintf(stderr, "CONVROT-INPUT-OVERRUN src needs %llu B, buffer %llu B\n",
                (unsigned long long)src_need, (unsigned long long)src_have);
        return -1;
    }
    const uint64_t dst_need = ((uint64_t)dst_elem_offset + (uint64_t)rows * (uint64_t)k) * sizeof(float);
    const uint64_t dst_have = out_f32->alloc ? out_f32->alloc : out_f32->size;
    if (dst_need > dst_have) {
        fprintf(stderr, "CONVROT-OUTPUT-OVERRUN dst needs %llu B, buffer %llu B (rows %u k %u off %u)\n",
                (unsigned long long)dst_need, (unsigned long long)dst_have, rows, k, dst_elem_offset);
        return -1;
    }
    const uint64_t sc_need = ((uint64_t)scale_row_offset + rows) * sizeof(float);
    const uint64_t sc_have = scale->alloc ? scale->alloc : scale->size;
    if (sc_need > sc_have) {
        fprintf(stderr, "CONVROT-SCALE-OVERRUN scale needs %llu B, buffer %llu B\n",
                (unsigned long long)sc_need, (unsigned long long)sc_have);
        return -1;
    }
    uint32_t p[7] = { src_byte_offset, dst_elem_offset, row_stride_bytes, rows, k, scale_row_offset, rot };
    wubumm_vk_buf_t *bufs[3] = { i8_packed, scale, out_f32 };
    /* rot=0 runs the vectorised path: 256 invocations x 32 elements = 8192 k-elements per
     * workgroup. rot!=0 keeps the 256-element butterfly group. Sizing the grid for the wrong path
     * silently dequantises only part of the matrix (or reads past the end), so it is derived here
     * from the same `rot` that is pushed to the shader. */
    uint32_t gx = rot ? (k / 256u) : ((k + 8191u) / 8192u);
    int rc = wubumm_vk_dispatch(ctx, id, bufs, 3, p, 7, gx, rows, 1u);
    if (getenv("H3_CONVROT_CALLS"))
        fprintf(stderr, "CONVROT-CALL id=%d src=%p dst=%p srcbuf=%p dstbuf=%p rows=%u k=%u stride=%u sbase=%u rot=%u rc=%d\n",
                id, (void *)i8_packed, (void *)out_f32, (void *)i8_packed->buffer,
                (void *)out_f32->buffer, rows, k, row_stride_bytes, scale_row_offset, rot, rc);
    return rc;
}

static int register_shader(wubumm_vk_ctx_t *ctx, const void *spirv, size_t spirv_size,
                           uint32_t num_buffers, uint32_t push_size);

/* Records the shader's own name next to its id so callers can ask for it by name instead of
 * depending on the registration order. See the shader_names field comment. */
static int register_shader_named(wubumm_vk_ctx_t *ctx, const char *name, const void *spirv,
                                 size_t spirv_size, uint32_t num_buffers, uint32_t push_size) {
    int id = register_shader(ctx, spirv, spirv_size, num_buffers, push_size);
    if (id >= 0 && id < MAX_SHADERS) ctx->shader_names[id] = name;
    if (id >= 0 && id < VKPROF_MAX) g_shader_names[id] = name;
    return id;
}

int wubumm_vk_shader_id(wubumm_vk_ctx_t *ctx, const char *name) {
    if (!ctx || !name) return -1;
    for (int i = 0; i < ctx->num_shaders; i++)
        if (ctx->shader_names[i] && strcmp(ctx->shader_names[i], name) == 0) return i;
    return -1;
}

/* Fused INT8 dequant + register-blocked GEMM.
 * C[M,N] = A[M,K] * (B[N,K] * scale[N])^T, B packed 4 int8 per uint32, scale per output column.
 * Dispatches gemm_i8_rb (64x64 workgroup tile, 4x4 register tile per thread, 256 threads).
 * Resolved by SPIR-V variable name, not by a hard-coded index: shader ids shift whenever a shader
 * is added above them, and a silent id shift is exactly how a GEMM ends up running attention. */
int wubumm_vk_gemm_i8_rb(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *a_f32, wubumm_vk_buf_t *b_packed,
                         wubumm_vk_buf_t *scale, wubumm_vk_buf_t *c_f32,
                         uint32_t M, uint32_t N, uint32_t K) {
    if (!ctx || !a_f32 || !b_packed || !scale || !c_f32) return -1;
    if (M == 0 || N == 0 || K == 0) return -1;
    int id = wubumm_vk_shader_id(ctx, "gemm_i8_rb_shader");
    if (id < 0) { fprintf(stderr, "gemm_i8_rb: shader not registered\n"); return -1; }
    uint32_t p[6] = { M, N, K, 0, 0, 0 };
    wubumm_vk_buf_t *bufs[4] = { a_f32, b_packed, scale, c_f32 };
    uint32_t gx = (M + 63u) / 64u;
    uint32_t gy = (N + 63u) / 64u;
    return wubumm_vk_dispatch(ctx, id, bufs, 4, p, 6, gx, gy, 1u);
}

/* Fused INT8 dequant + ConvRot inverse (see convrot_i8_f16.slang). The transform is defined only on
 * groups of 256, so a k that is not a multiple of 256 is refused rather than rounded: silently
 * rotating a partial group would corrupt the tail columns of the matrix and look like a weight bug. */
int wubumm_vk_convrot_i8_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *i8_packed,
                             wubumm_vk_buf_t *scale, wubumm_vk_buf_t *out_f16,
                             uint32_t src_byte_offset, uint32_t dst_elem_offset,
                             uint32_t row_stride_bytes, uint32_t rows, uint32_t k,
                             uint32_t scale_row_offset, uint32_t rot) {
    if (!ctx || !i8_packed || !scale || !out_f16) return -1;
    if (rows == 0 || k == 0) return -1;
    if (k % 256u) {
        fprintf(stderr, "convrot_i8_f16: k=%u is not a multiple of 256 (ConvRot groups)\n", k);
        return -1;
    }
    int id = wubumm_vk_shader_id(ctx, "convrot_i8_f16_shader");
    if (id < 0) { fprintf(stderr, "convrot_i8_f16: shader not registered\n"); return -1; }
    /* 7 words now, matching convrot_i8_f32 and the shader's push block. With 4 the shader could not
     * see k (so the store had no row stride) or the scale row offset, and the last three words of
     * the push were silently dropped - the same failure mode as a register_shader push_size
     * mismatch. */
    /* scale_row_offset and rot were hardcoded 0 here while the shader has always read both
     * (convrot_i8_f16.slang: scale[pc.scale_row_offset + row], and the butterfly gated on pc.rot),
     * so an f16 dequant of a row-sliced tensor or of a rotated checkpoint could not be expressed.
     * Both now arrive as arguments, matching convrot_i8_f32 exactly. */
    uint32_t p[7] = { src_byte_offset, dst_elem_offset, row_stride_bytes, rows, k,
                      scale_row_offset, rot };
    /* The same three overrun checks as convrot_i8_f32. An oversize shader store is undefined
     * behaviour in Vulkan and this driver aliases allocations, so it corrupts a neighbouring tensor
     * instead of faulting - the failure that once made a 2x under-allocation look like a model bug.
     * Destination is f16 here, hence sizeof(uint16_t), not sizeof(float). */
    const uint64_t src_need = (uint64_t)src_byte_offset
                            + (uint64_t)(rows - 1u) * row_stride_bytes + (uint64_t)k;
    const uint64_t src_have = i8_packed->alloc ? i8_packed->alloc : i8_packed->size;
    if (src_need > src_have) {
        fprintf(stderr, "CONVROT16-INPUT-OVERRUN src needs %llu B, buffer %llu B\n",
                (unsigned long long)src_need, (unsigned long long)src_have);
        return -1;
    }
    const uint64_t dst_need = ((uint64_t)dst_elem_offset + (uint64_t)rows * (uint64_t)k)
                            * sizeof(uint16_t);
    const uint64_t dst_have = out_f16->alloc ? out_f16->alloc : out_f16->size;
    if (dst_need > dst_have) {
        fprintf(stderr, "CONVROT16-OUTPUT-OVERRUN dst needs %llu B, buffer %llu B (rows %u k %u off %u)\n",
                (unsigned long long)dst_need, (unsigned long long)dst_have, rows, k, dst_elem_offset);
        return -1;
    }
    const uint64_t sc_need = ((uint64_t)scale_row_offset + rows) * sizeof(float);
    const uint64_t sc_have = scale->alloc ? scale->alloc : scale->size;
    if (sc_need > sc_have) {
        fprintf(stderr, "CONVROT16-SCALE-OVERRUN scale needs %llu B, buffer %llu B\n",
                (unsigned long long)sc_need, (unsigned long long)sc_have);
        return -1;
    }
    /* H3_CONVROT_PROBE=<n>: dispatch only the first n rows. A bisect on input size, not a fix: if a
     * small dispatch returns and the full one does not, the kernel is correct-but-pathological at
     * scale (granularity), not deadlocked; if even n=1 hangs, the deadlock is in the shader body. */
    const char *pr = getenv("H3_CONVROT_PROBE");
    if (pr) {
        long want = strtol(pr, NULL, 10);
        if (want > 0 && (uint32_t)want < rows) {
            p[3] = (uint32_t)want;
            fprintf(stderr, "CONVROT probe: rows %u -> %u (k=%u stride=%u)\n", rows, p[3], k, row_stride_bytes);
            rows = (uint32_t)want;
        }
    }
    wubumm_vk_buf_t *bufs[3] = { i8_packed, scale, out_f16 };
    return wubumm_vk_dispatch(ctx, id, bufs, 3, p, 7, k / 256u, rows, 1u);
}

static int register_shader(wubumm_vk_ctx_t *ctx, const void *spirv, size_t spirv_size,
                           uint32_t num_buffers, uint32_t push_size) {
    int id = ctx->num_shaders;
    if (id >= MAX_SHADERS) {
        fprintf(stderr, "VK: shader table full (%d); this shader will not be dispatchable\n", MAX_SHADERS);
        return -1;
    }
    if (num_buffers > MAX_BUFFERS) {
        fprintf(stderr, "VK: shader %d buffers %u exceeds MAX_BUFFERS %d\n", id, num_buffers, MAX_BUFFERS);
        return -1;
    }
    if (push_size > PUSH_CONST_SIZE) {
        fprintf(stderr, "VK: shader %d push_size %u exceeds batch push capacity %d words\n", id, push_size, PUSH_CONST_SIZE);
        return -1;
    }
    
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
    /* Shaders declare a 32-byte push block; declaring less leaves bytes past the range undefined
     * (validation: "range [0, 32] outside the VkPushConstantRange of [0, 24]"). A superset is legal. */
    pcr.size = push_size * sizeof(uint32_t);
    if (pcr.size < 32) pcr.size = 32;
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
    double _p0 = up_now_ms();
    VkResult pipeResult = vkCreateComputePipelines(ctx->device, ctx->pipe_cache, 1, &cp_info, NULL, &pipeline);
    /* Compilation cost per pipeline. If these are expensive on EVERY run the pipeline cache is not
     * being hit, and that is a fixed multi-second tax on the first block. */
    {
        static int _pon = -1;
        if (_pon < 0) _pon = getenv("H3_VK_TIME") ? 1 : 0;
        static double _ptot = 0; static int _pn = 0;
        double _pd = up_now_ms() - _p0; _ptot += _pd; _pn++;
        if (_pon) fprintf(stderr, "VK-PIPE: id=%d create=%.2fms (cum %.1fms over %d)\n", id, _pd, _ptot, _pn);
    }
    if (pipeResult != VK_SUCCESS) {
        fprintf(stderr, "VK: shader %d FAILED pipeline creation (result=%d, VK_SUCCESS=0, VK_ERROR_OUT_OF_HOST_MEMORY=-1, VK_ERROR_OUT_OF_DEVICE_MEMORY=-2, VK_ERROR_INVALID_SHADER_NV=-3)\n", id, (int)pipeResult);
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

/* Opt-in Vulkan validation. Synchronization validation is the only tool that names a race; without it the
 * only evidence available is a crash whose position moves between runs, which is what we have. */
static VkDebugUtilsMessengerEXT g_dbg_messenger = VK_NULL_HANDLE;
static VKAPI_ATTR VkBool32 VKAPI_CALL wubumm_vk_dbg_cb(
        VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT type,
        const VkDebugUtilsMessengerCallbackDataEXT *data, void *user) {
    (void)type; (void)user;
    fprintf(stderr, "VK-VALIDATION[%s] %s\n",
            (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "ERROR" : "WARN",
            data && data->pMessage ? data->pMessage : "(null)");
    return VK_FALSE;
}

wubumm_vk_ctx_t *wubumm_vk2_create(void) {
#if defined(_WIN32)
    /* 1 ms process timer instead of the 15.6 ms default. Cheap, reversible, and it is the single
     * cheapest test of the WDDM-pacing hypothesis: if the inter-dispatch gap collapses, the engine was
     * being paced by the OS scheduler and not by the GPU, the driver, or the kernel dispatch path. */
    static int timer_raised = 0;
    if (!timer_raised && getenv("H3_TIMER_RES_OFF") == NULL) { timeBeginPeriod(1); timer_raised = 1; }
#endif

    wubumm_vk_ctx_t *ctx = (wubumm_vk_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    
    /* Instance */
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "WuBuMM";
    /* Device reports 1.4.351 and our coopmat shaders carry SPV_KHR_cooperative_matrix, which requires
     * SPIR-V 1.6 / Vulkan 1.3. Declaring 1.2 made every coopmat pipeline technically illegal (9 validation
     * errors). 1.3 is the minimum that legalises them. */
    app.apiVersion = VK_API_VERSION_1_3;
    const char *inst_exts[] = {
        VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME
    };
    const char *inst_exts2[3];
    uint32_t n_ext2 = 0;
    for (uint32_t i = 0; i < (uint32_t)(sizeof(inst_exts)/sizeof(inst_exts[0])); ++i) inst_exts2[n_ext2++] = inst_exts[i];
    int want_val = 0;
    { const char *ve = getenv("H3_VK_VALIDATE"); if (ve && ve[0] == '1') want_val = 1; }
    const char *val_layers[1] = { "VK_LAYER_KHRONOS_validation" };
    VkValidationFeatureEnableEXT val_feats[2] = {
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
        VK_VALIDATION_FEATURE_ENABLE_BEST_PRACTICES_EXT
    };
    VkValidationFeaturesEXT val_features = {0};
    val_features.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
    val_features.enabledValidationFeatureCount = 2;
    val_features.pEnabledValidationFeatures = val_feats;
    if (want_val) inst_exts2[n_ext2++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;

    VkInstanceCreateInfo inst_info = {0};
    inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_info.pApplicationInfo = &app;
    inst_info.enabledExtensionCount = n_ext2;
    inst_info.ppEnabledExtensionNames = inst_exts2;
    if (want_val) {
        inst_info.enabledLayerCount = 1;
        inst_info.ppEnabledLayerNames = val_layers;
        inst_info.pNext = &val_features;
        fprintf(stderr, "VK: validation layers ON (sync validation + best practices)\n");
    }
    if (vkCreateInstance(&inst_info, NULL, &ctx->instance) != VK_SUCCESS) {
        fprintf(stderr, "VK: failed to create instance\n"); free(ctx); return NULL;
    }
    
    if (want_val) {
        PFN_vkCreateDebugUtilsMessengerEXT mk =
            (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(ctx->instance, "vkCreateDebugUtilsMessengerEXT");
        if (mk) {
            VkDebugUtilsMessengerCreateInfoEXT d = {0};
            d.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            d.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
            d.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            d.pfnUserCallback = wubumm_vk_dbg_cb;
            if (mk(ctx->instance, &d, NULL, &g_dbg_messenger) != VK_SUCCESS)
                fprintf(stderr, "VK: messenger create failed\n");
        } else {
            fprintf(stderr, "VK: vkCreateDebugUtilsMessengerEXT unavailable\n");
        }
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
    if (getenv("H3_QUEUES")) {
        for (uint32_t i = 0; i < nqf; i++)
            fprintf(stderr, "QF %u: n=%u flags=%s%s%s%s%s\n", i, qf[i].queueCount,
                    (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) ? "GRAPHICS " : "",
                    (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) ? "COMPUTE " : "",
                    (qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) ? "TRANSFER " : "",
                    (qf[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) ? "SPARSE " : "",
                    (qf[i].queueFlags & VK_QUEUE_PROTECTED_BIT) ? "PROTECTED" : "");
    }
    for (uint32_t i = 0; i < nqf; i++) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx->queue_family = i; break; }
    }
    if (ctx->queue_family == UINT32_MAX) { fprintf(stderr, "VK: no compute queue\n"); goto fail; }
    /* A DEDICATED transfer-only family, if the device has one. Queues taken from the compute family
     * are the same hardware channel and serialise against compute, so a copy submitted there cannot
     * overlap the SMs - measured: the deferred wait bought 0.2 s SLOWER instead of hiding 6.5 s
     * (L183, L185). This GPU exposes two such families (QF 1 n=2, QF 3/4 n=1). */
    ctx->copy_family = ctx->queue_family;
    /* OPT-IN. With the dedicated family the run no longer crashes (VUID-vkQueueSubmit fixed) but the
     * latent changes to 00efeb5b, so the copy->compute handoff across two families is not yet
     * correctly synchronised. Default stays on the same-family queue where results are bit-identical;
     * enable with H3_DMA_QUEUE=1 to reproduce and fix. */
    if (getenv("H3_DMA_QUEUE")) {
        for (uint32_t i = 0; i < nqf; i++) {
            if ((qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
                !(qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) &&
                qf[i].queueCount >= 1) { ctx->copy_family = i; break; }
        }
    }
    const int split_families = (ctx->copy_family != ctx->queue_family);
    if (getenv("H3_QUEUES"))
        fprintf(stderr, "QF: compute family %u, copy family %u (%s)\n", ctx->queue_family,
                ctx->copy_family, split_families ? "DEDICATED TRANSFER" : "same family");
    
    /* Device */
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qinfo = {0};
    qinfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qinfo.queueFamilyIndex = ctx->queue_family;
    /* Two queues from the same family: queue 0 drives compute, queue 1 drives the copy
     * engine. NVIDIA exposes 16 queues per compute family, so the transfer of block N+1
     * can run on the DMA engine while the SMs chew block N -- see docs/H3_CODE_FLOW_AUDIT.md
     * sections 6-7. Falls back to 1 queue (serialised) if the family only reports one. */
    uint32_t want_q = (qf[ctx->queue_family].queueCount >= 2) ? 2u : 1u;
    float qprio2[2] = {1.0f, 1.0f};
    qinfo.queueCount = want_q;
    qinfo.pQueuePriorities = (want_q == 2) ? qprio2 : &qprio;
    VkDeviceQueueCreateInfo qinfo2 = {0};
    if (split_families) {
        qinfo.queueCount = 1;                  /* one compute queue */
        qinfo.pQueuePriorities = &qprio;
        qinfo2.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qinfo2.queueFamilyIndex = ctx->copy_family;
        qinfo2.queueCount = 1;                 /* one dedicated transfer queue */
        qinfo2.pQueuePriorities = &qprio;
    }
    /* 5 unconditional extensions, plus up to four conditional ones (external memory host,
     * KHR cooperative matrix, NV cooperative matrix) = 8 possible appends. This array was 7,
     * and only the external-memory-host append was bounds-guarded, so on any device exposing all
     * of them the last cooperative-matrix pointer was written 8 bytes past the end of the stack
     * array. Latent in every build; AddressSanitizer names it as a stack-buffer-overflow at the
     * NV_cooperative_matrix append. Guard every append against the real bound. */
    enum { DEV_EXTS_MAX = 8 };
    const char *dev_exts[DEV_EXTS_MAX];
    uint32_t n_dev_exts = 0;
    if (n_dev_exts < DEV_EXTS_MAX) dev_exts[n_dev_exts++] = VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME;
    if (n_dev_exts < DEV_EXTS_MAX) dev_exts[n_dev_exts++] = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
    if (n_dev_exts < DEV_EXTS_MAX) dev_exts[n_dev_exts++] = VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME;
    /* Zero-copy weight import. Verified present on this NVIDIA Windows driver (revision 1) by
     * build/spike_zerocopy.c - do NOT assume it is missing because it is Windows. */
    if (n_dev_exts < DEV_EXTS_MAX) dev_exts[n_dev_exts++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    if (n_dev_exts < DEV_EXTS_MAX) dev_exts[n_dev_exts++] = VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME;
    if (n_dev_exts < DEV_EXTS_MAX) dev_exts[n_dev_exts++] = VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME;
    /* Host-memory import: lets the copy engine DMA straight out of the page-cached
     * safetensors mapping, so the CPU never stages the weights at all. */
    int have_emh = 0;
    {   uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx->physical, NULL, &n, NULL);
        VkExtensionProperties *e = (VkExtensionProperties *)calloc(n ? n : 1, sizeof(*e));
        if (e && n) vkEnumerateDeviceExtensionProperties(ctx->physical, NULL, &n, e);
        for (uint32_t i = 0; e && i < n; i++)
            if (strcmp(e[i].extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) have_emh = 1;
        free(e);
    }
    if (have_emh && n_dev_exts < DEV_EXTS_MAX) dev_exts[n_dev_exts++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    {   VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp = {0};
        hp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2 = {0};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &hp;
        vkGetPhysicalDeviceProperties2(ctx->physical, &p2);
        fprintf(stderr, "VK-HOSTIMPORT: ext=%s minImportedHostPointerAlignment=%llu\n",
                have_emh ? "yes" : "NO", (unsigned long long)hp.minImportedHostPointerAlignment);
        if (hp.minImportedHostPointerAlignment) wubumm_vk_hostimp_set_alignment(hp.minImportedHostPointerAlignment);
    }

    /* Tensor cores via VK_KHR_cooperative_matrix (see tools/probe_coopmat.c, L20).
     * Only enabled when the device both advertises the extension AND reports the
     * feature as supported -- enabling it blind makes vkCreateDevice fail. */
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feat = {0};
    cm_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceCooperativeMatrixFeaturesNV cm_nv_feat = {0};
    cm_nv_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV;
    int have_khr = 0, have_nv = 0;
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx->physical, NULL, &n, NULL);
        VkExtensionProperties *e = (VkExtensionProperties *)calloc(n ? n : 1, sizeof(*e));
        if (e && n) vkEnumerateDeviceExtensionProperties(ctx->physical, NULL, &n, e);
        for (uint32_t i = 0; e && i < n; i++) {
            if (strcmp(e[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) have_khr = 1;
            if (strcmp(e[i].extensionName, "VK_NV_cooperative_matrix") == 0) have_nv = 1;
        }
        free(e);
        if (have_khr) {
            VkPhysicalDeviceFeatures2 f2 = {0};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &cm_feat;
            vkGetPhysicalDeviceFeatures2(ctx->physical, &f2);
            if (cm_feat.cooperativeMatrix) {
                if (n_dev_exts < DEV_EXTS_MAX) dev_exts[n_dev_exts++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
                s_has_coopmat = 1;
            }
        }
        if (have_nv) {
            VkPhysicalDeviceFeatures2 f2 = {0};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &cm_nv_feat;
            vkGetPhysicalDeviceFeatures2(ctx->physical, &f2);
            if (cm_nv_feat.cooperativeMatrix) {
                if (n_dev_exts < DEV_EXTS_MAX) dev_exts[n_dev_exts++] = "VK_NV_cooperative_matrix";
                s_has_coopmat_nv = 1;
            }
        }
        fprintf(stderr, "VK: coopmat KHR=%d NV=%d\n", s_has_coopmat, s_has_coopmat_nv);
    }

    VkDeviceCreateInfo dev_info = {0};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.queueCreateInfoCount = 1;
    {   static VkDeviceQueueCreateInfo qinfos[2];
        qinfos[0] = qinfo;
        if (split_families) qinfos[1] = qinfo2;
        dev_info.queueCreateInfoCount = split_families ? 2u : 1u;
        dev_info.pQueueCreateInfos = qinfos;
    }
    if (0) dev_info.pQueueCreateInfos = &qinfo;
    dev_info.enabledExtensionCount = n_dev_exts;
    dev_info.ppEnabledExtensionNames = dev_exts;
    /* f16 cooperative matrix needs more than the coopmat feature: Vulkan's own
     * validation-layer tests (shader_cooperative_matrix_positive.cpp) enable
     * shaderFloat16 + storageBuffer16BitAccess + uniformAndStorageBuffer16BitAccess.
     * Without them load/store still work but the MMA is a silent no-op - which is
     * exactly the symptom we measured (L22/L23). */
    VkPhysicalDeviceVulkan12Features v12 = {0};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDevice16BitStorageFeatures st16 = {0};
    st16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    /* 8-bit storage: the int8 GEMM and the per-row activation quantiser declare int8_t SSBOs.
     * Without these flags such shaders cannot be created at all - which is why the quantiser
     * dispatch returned rc=-1 while the int8 coopmat GEMM (int8 read as raw dwords) worked. */
    {
        VkPhysicalDeviceFeatures2 f2 = {0};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        v12.pNext = &st16;
        f2.pNext = &v12;
        vkGetPhysicalDeviceFeatures2(ctx->physical, &f2);
        fprintf(stderr, "VK: shaderFloat16=%d storageBuffer16Bit=%d uniformStorage16Bit=%d shaderInt8=%d storage8Bit=%d\n",
                v12.shaderFloat16, st16.storageBuffer16BitAccess, st16.uniformAndStorageBuffer16BitAccess,
                (int)v12.shaderInt8, (int)v12.storageBuffer8BitAccess);
    }
    /* Validation proved this gate is wrong: shaders declare 16-bit StorageBuffer and Uniform
     * variables whether or not the cooperative-matrix path is taken, so gating the features on coopmat
     * left them off for every other shader (22 validation errors, undefined behaviour in the driver).
     * Enable both whenever the device advertises them - they are process-wide flags, not a mode. */
    int want_f16 = v12.shaderFloat16 && st16.storageBuffer16BitAccess &&
                   st16.uniformAndStorageBuffer16BitAccess;

    if (want_f16 || s_has_coopmat || s_has_coopmat_nv) {
        void *head = NULL, *tail = NULL;
        if (want_f16) {
            v12.shaderFloat16 = VK_TRUE;
            st16.storageBuffer16BitAccess = VK_TRUE;
            st16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
            v12.pNext = &st16;
            /* head is v12 but the TAIL must be st16: setting tail=&v12 meant the next append
             * overwrote v12.pNext and severed st16 from the chain, so the 16-bit storage features
             * never reached vkCreateDevice no matter that they were set to VK_TRUE. That is why the
             * validator kept reporting "storageBuffer16BitAccess was not enabled" while the device
             * query printed 1 for every one of the three flags. */
            head = &v12;
            tail = &st16;
            /* The 8-bit flags MUST live on VkPhysicalDeviceVulkan12Features, not on a separate
             * VkPhysicalDevice8BitStorageFeatures: aliased structs alongside v12 violate
             * VUID-VkDeviceCreateInfo-pNext-02830 and the driver then fails pipeline creation for any
             * shader needing StorageBuffer8BitAccess (measured: VK_ERROR_UNKNOWN, -13). */
            if (0 && v12.storageBuffer8BitAccess && v12.shaderInt8) {   /* BISECT: temporarily off */
                v12.shaderInt8 = VK_TRUE;
                v12.storageBuffer8BitAccess = VK_TRUE;
                v12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
            }
        }
        if (s_has_coopmat) {
            cm_feat.cooperativeMatrix = VK_TRUE;
            if (tail) { ((VkBaseOutStructure *)tail)->pNext = (VkBaseOutStructure *)&cm_feat; }
            else head = &cm_feat;
            tail = &cm_feat;
        }
        if (s_has_coopmat_nv) {
            cm_nv_feat.cooperativeMatrix = VK_TRUE;
            if (tail) { ((VkBaseOutStructure *)tail)->pNext = (VkBaseOutStructure *)&cm_nv_feat; }
            else head = &cm_nv_feat;
            tail = &cm_nv_feat;
        }
        dev_info.pNext = head;
    }
    if (vkCreateDevice(ctx->physical, &dev_info, NULL, &ctx->device) != VK_SUCCESS) {
        fprintf(stderr, "VK: failed to create device\n"); goto fail;
    }
    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);
    ctx->queue_count = want_q;
    ctx->copy_queue = ctx->queue;
    if (split_families) {
        /* Dedicated transfer family: one queue, index 0. The legacy line below would fetch queue 1
         * of the COMPUTE family, which does not exist in split mode - that produced
         * VUID-vkQueueSubmit-queue-parameter (Invalid queue) at the first replay. */
        vkGetDeviceQueue(ctx->device, ctx->copy_family, 0, &ctx->copy_queue);
    } else if (want_q >= 2) {
        vkGetDeviceQueue(ctx->device, ctx->queue_family, 1, &ctx->copy_queue);
    }
    fprintf(stderr, "VK-QUEUES: family %u reports %u, requested %u (copy queue %s)\n",
            ctx->queue_family, qf[ctx->queue_family].queueCount, want_q,
            (want_q >= 2) ? "separate" : "shared");

    /* Persistent pipeline cache. Turing compiles every compute pipeline from
     * SPIR-V at first use, and H3's first DiT block absorbed ~43 s of it.
     * Loading a serialized cache at startup makes later runs skip the compile. */
    {
        const char *cpath = getenv("WUBU_VK_CACHE");
        if (!cpath) cpath = "build/vk_pipe_cache.bin";
        size_t csz = 0;
        void *cdata = NULL;
        FILE *cf = fopen(cpath, "rb");
        if (cf) {
            fseek(cf, 0, SEEK_END);
            long n = ftell(cf);
            fseek(cf, 0, SEEK_SET);
            if (n > 0) {
                cdata = malloc((size_t)n);
                if (cdata && fread(cdata, 1, (size_t)n, cf) == (size_t)n) csz = (size_t)n;
                else { free(cdata); cdata = NULL; }
            }
            fclose(cf);
        }
        VkPipelineCacheCreateInfo pci = {0};
        pci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pci.initialDataSize = csz;
        pci.pInitialData = cdata;
        if (vkCreatePipelineCache(ctx->device, &pci, NULL, &ctx->pipe_cache) != VK_SUCCESS) {
            ctx->pipe_cache = VK_NULL_HANDLE;
            fprintf(stderr, "VK: pipeline cache unavailable, compiling from scratch\n");
        } else {
            fprintf(stderr, "VK: pipeline cache %s (%zu KB)\n",
                    csz ? "loaded" : "cold", csz >> 10);
        }
        free(cdata);
    }

    /* Command pool */
    VkCommandPoolCreateInfo cp_info = {0};
    cp_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_info.queueFamilyIndex = ctx->queue_family;
    cp_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(ctx->device, &cp_info, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        fprintf(stderr, "VK: failed to create command pool\n"); goto fail;
    }
    /* Dedicated transfer family needs its own pool for copy CBs (see copy_pool comment above). */
    ctx->copy_pool = ctx->cmd_pool;
    if (ctx->copy_family != ctx->queue_family) {
        VkCommandPoolCreateInfo cpi = {0};
        cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpi.queueFamilyIndex = ctx->copy_family;
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(ctx->device, &cpi, NULL, &ctx->copy_pool) != VK_SUCCESS) {
            fprintf(stderr, "VK: copy-family pool create failed; falling back to same-family queue\n");
            ctx->copy_pool = ctx->cmd_pool;
            ctx->copy_family = ctx->queue_family;
            vkGetDeviceQueue(ctx->device, ctx->copy_family, 0, &ctx->copy_queue);
        } else {
            fprintf(stderr, "VK: copy pool created on family %u\n", ctx->copy_family);
        }
    }
    
    /* Descriptor pool */
    VkDescriptorPoolSize ps = {0};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 4096;
    VkDescriptorPoolCreateInfo dp_info = {0};
    dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_info.poolSizeCount = 1;
    dp_info.pPoolSizes = &ps;
    dp_info.maxSets = 4096;
    dp_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    if (vkCreateDescriptorPool(ctx->device, &dp_info, NULL, &ctx->desc_pool) != VK_SUCCESS) {
        fprintf(stderr, "VK: failed to create descriptor pool\n"); goto fail;
    }

    /* Batch descriptor pool: large, frees sets explicitly after each submit */
    {
        VkDescriptorPoolSize bps = {0};
        bps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bps.descriptorCount = 65536 * 4;
        VkDescriptorPoolCreateInfo bdp = {0};
        bdp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        bdp.poolSizeCount = 1; bdp.pPoolSizes = &bps;
        bdp.maxSets = 65536;
        bdp.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        if (vkCreateDescriptorPool(ctx->device, &bdp, NULL, &ctx->batch_pool) != VK_SUCCESS) {
            fprintf(stderr, "VK: failed to create batch descriptor pool\n"); goto fail;
        }
    }
    
    /* Register all shaders */
    /* Name-capturing wrapper: `#spv` stringifies the SPIR-V variable at the call site, so every
     * registration below records its own name with no call-site edit. */
    #define register_shader(c_, spv_, sz_, nb_, ps_) \
        register_shader_named((c_), #spv_, (spv_), (sz_), (nb_), (ps_))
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
    /* AdaLN: output = rmsnorm(x) * (1+gamma) + beta, push = {offset_x, offset_params, n, mode} */
    register_shader(ctx, adaln_shader, adaln_shader_size, 2, 4);
    /* AdaLN modulate: output = rmsnorm(x) * gamma + beta, push = {off_x, off_gamma, off_beta, n_rows, hidden} */
    register_shader(ctx, adaln_modulate_shader, adaln_modulate_shader_size, 3, 5);
    /* RMSNorm v2: per-row RMSNorm for arbitrary hidden, push = {n_rows, hidden, pad} */
    register_shader(ctx, rmsnorm_v2_shader, rmsnorm_v2_shader_size, 2, 3);
    /* AdaLN prep: extract gamma/beta from raw params, push = {off_raw, off_gamma, off_beta, mode, hidden} */
    register_shader(ctx, adaln_prep_shader, adaln_prep_shader_size, 3, 5);
    /* Simple GEMM: C[M,N] = A[M,K] * B[N,K], push = {M,N,K,off_A,off_B,off_C} */
    register_shader(ctx, gemm_simple_shader, gemm_simple_shader_size, 3, 6);
    /* SwiGLU: out = SiLU(gate) * up, push = {n_elements, 0, 0, 0} */
    register_shader(ctx, swiglu_shader, swiglu_shader_size, 3, 4);
    /* H3 Attention v2 (incomplete) */
    // #include "vulkan/h3_attention_shader.h"
    // register_shader(ctx, h3_attention_shader, (size_t)h3_attention_shader_size, 4, 4);
    /* H3 Attention v3 — full softmax, N=800 HEADS=56 HDIM=128 (STABLE) */
    #include "vulkan/h3_attention_v3_shader.h"
    register_shader(ctx, h3_attention_v3_shader, (size_t)h3_attention_v3_shader_size, 4, 4);
    #include "vulkan/h3_attention_v5_shader.h"
    register_shader(ctx, h3_attention_v5_shader, (size_t)h3_attention_v5_shader_size, 4, 4);
    /* H3 Attention v6 — chunked for TDR avoidance, push={start_q,end_q,HEADS,HDIM,STRIDE,N} */
    #include "vulkan/h3_attention_v6_shader.h"
    register_shader(ctx, h3_attention_v6_shader, (size_t)h3_attention_v6_shader_size, 4, 6);
    /* H3 SiLU Mul: out = SiLU(gate) * up, push = {N, 0, 0, 0} */
    #include "vulkan/h3_silu_mul_shader.h"
    register_shader(ctx, h3_silu_mul_shader, (size_t)h3_silu_mul_shader_size, 3, 4);
    /* H3 Residual: out = x + residual, push = {N, 0, 0, 0} */
    #include "vulkan/h3_residual_shader.h"
    register_shader(ctx, h3_residual_shader, (size_t)h3_residual_shader_size, 3, 4);
    /* INT8 GEMM: C[M,N] = A[M,K] * dequant(B_i8[N,K], scale[N]), push = {M,N,K,0,0,0} */
    #include "vulkan/gemm_i8_shader.h"
    register_shader(ctx, gemm_i8_shader, (size_t)gemm_i8_shader_size, 4, 6);
    /* INT8 Raw GEMM: C[M,N] = A[M,K] * float(B_i8[N,K]), push = {M,N,K,0,0,0} */
    #include "vulkan/gemm_i8_raw_shader.h"
    register_shader(ctx, gemm_i8_raw_shader, (size_t)gemm_i8_raw_shader_size, 4, 6);
    /* QK norm + RoPE: per-head RMSNorm + 3D RoPE, push = {total_tokens, HEADS, HDIM, ROPE_DIM} */
    #include "vulkan/h3_qknorm_rope_shader.h"
    register_shader(ctx, qknorm_rope_shader, (size_t)sizeof(qknorm_rope_shader), 4, 4);
    /* QK norm + RoPE v2: wave intrinsics, 2 barriers, push = {N, HEADS, HDIM, ROPE_DIM, STRIDE} */
    #include "vulkan/h3_qknorm_rope_v2_shader.h"
    register_shader(ctx, h3_qknorm_rope_v2_shader, (size_t)h3_qknorm_rope_v2_shader_size, 3, 5);
    /* QK norm + RoPE v6: full 96-dim 3-axis RoPE for H3 DiT, push = {N, HEADS, HDIM, STRIDE} */
    #include "vulkan/h3_qknorm_rope_v6_shader.h"
    register_shader(ctx, h3_qknorm_rope_v6_shader, (size_t)h3_qknorm_rope_v6_shader_size, 3, 4);
    /* QK norm + RoPE v4 (spec-correct: includes q/k norm weights): 4 buffers {Q,K,cos_sin,qk_w}, push{6} */
    #include "vulkan/h3_qknorm_rope_v4_shader.h"
    register_shader(ctx, h3_qknorm_rope_v4_shader, (size_t)h3_qknorm_rope_v4_shader_size, 4, 6);
    /* Tiled FP32 GEMM: C[M,N]=A[M,K]*B[N,K], BM=64,BN=64,BK=16,TM=4,TN=4, 256 threads, push{6} */
    #include "vulkan/gemm_tiled_shader.h"
    register_shader(ctx, gemm_tiled_shader, (size_t)gemm_tiled_shader_size, 3, 6);
    /* VAE Attention: full softmax attention for VAE decoder, push = {N, HEADS, HDIM, STRIDE} */
    #include "vulkan/h3_vae_attention_shader.h"
    register_shader(ctx, vae_attention_shader, (size_t)sizeof(vae_attention_shader), 4, 4);
    /* VAE Attention GPU — chunked for TDR, push={start_q,end_q,HEADS,HDIM,STRIDE,N} */
    #include "vulkan/h3_vae_attention_gpu_shader.h"
    /* push is {start_q,end_q,HEADS,HDIM,STRIDE,N} = SIX uints (see the shader's push_constant
     * params[6]). This was registered with push_size 4, so STRIDE and N arrived as ZERO in the shader:
     * the token loops never executed, sh_sum stayed 0, and the attention output was exactly 0.0 for
     * every element -- which is why block 0 read cos 0.943752 as x + out_proj(0) instead of matching
     * the reference. The push size must equal the shader's declared param count. */
    register_shader(ctx, h3_vae_attention_gpu_shader, (size_t)h3_vae_attention_gpu_shader_size, 4, 6);
    /* Attention-as-GEMM kernels: scores = Q@K^T needs K^T materialised, and the row softmax normalises
     * the [N,N] score matrix before the P@V GEMM. Both are tiny and let the attention matmuls run on the
     * tiled GEMM kernel (~178 GFLOPS) instead of the bespoke shader (68 GFLOPS). */
    #include "vulkan/h3_vae_transpose_k.h"
    register_shader_named(ctx, "h3_vae_transpose_k_shader", h3_vae_transpose_k, (size_t)h3_vae_transpose_k_size, 2, 2);
    #include "vulkan/h3_vae_softmax_rows.h"
    register_shader_named(ctx, "h3_vae_softmax_rows_shader", h3_vae_softmax_rows, (size_t)h3_vae_softmax_rows_size, 2, 4); /* push {stride, scale, rows, valid}: was 3, silently zero-filled params[3] */
    /* GPU qkv post-processing: deinterleave + per-head RMSNorm + split-half rope in one pass, so the block
     * stops needing a host round-trip (and therefore stops needing a mid-block flush at ~34 ms each). */
    #include "vulkan/h3_vae_qkv_post.h"
    register_shader_named(ctx, "h3_vae_qkv_post_shader", h3_vae_qkv_post, (size_t)h3_vae_qkv_post_size, 6, 6);
    #include "vulkan/h3_vae_repack.h"
    register_shader_named(ctx, "h3_vae_repack_shader", h3_vae_repack, (size_t)h3_vae_repack_size, 2, 5);
    #include "vulkan/gemm_tiled_f16.h"
    register_shader_named(ctx, "gemm_tiled_f16_shader", gemm_tiled_f16, (size_t)gemm_tiled_f16_size, 3, 6);
    /* gemm_tiled_v7: 8x8 register blocking (64 accumulators, 4.0 FMA per shared load) on half tiles, where
     * gemm_tiled is 4x4 (2.0 FMA per load). Same contract as the f16 kernel - half A, half B, float C, and
     * the same six push words - so a call site switches by name without changing its push block.
     * Selectable via H3_GEMM_KERNEL; default path untouched. */
    #include "vulkan/gemm_tiled_v7.h"
    register_shader_named(ctx, "gemm_tiled_v7_shader", gemm_tiled_v7_shader, (size_t)gemm_tiled_v7_shader_size, 3, 6);
    /* gemm_tiled_v8: shader 33's launch geometry (64x64 tile) with v7's 8x8 blocking and half shared tiles.
     * Because the tile is 64 the grid is the one shader 33 already uses, so this isolates "does 8x8 blocking pay"
     * from "does the 128 tile change what the submit path does". */
    #include "vulkan/gemm_tiled_v8.h"
    register_shader_named(ctx, "gemm_tiled_v8_shader", gemm_tiled_v8_shader, (size_t)gemm_tiled_v8_shader_size, 3, 6);
    /* gemm_tiled_v9: same 8x8 blocking on FLOAT A/B storage. Consumes the attention output and the f32 weights
     * directly, so it needs no widen and no f16 scratch at all - shader 33's plumbing with twice the FMA per
     * shared load. */
    #include "vulkan/gemm_tiled_v9.h"
    register_shader_named(ctx, "gemm_tiled_v9_shader", gemm_tiled_v9_shader, (size_t)gemm_tiled_v9_shader_size, 3, 6);
    /* gemm_tiled_v10: v9 with TN=4, i.e. 32 accumulators per thread instead of 64. Threshold probe. */
    #include "vulkan/gemm_tiled_v10.h"
    register_shader_named(ctx, "gemm_tiled_v10_shader", gemm_tiled_v10_shader, (size_t)gemm_tiled_v10_shader_size, 3, 6);
    /* gemm_tiled_v11: generated, every accumulator a distinct scalar with literal indices. */
    #include "vulkan/gemm_tiled_v11.h"
    register_shader_named(ctx, "gemm_tiled_v11_shader", gemm_tiled_v11_shader, (size_t)gemm_tiled_v11_shader_size, 3, 6);
    #include "vulkan/h3_cast_f16.h"
    register_shader_named(ctx, "h3_cast_f16_shader", h3_cast_f16, (size_t)h3_cast_f16_size, 2, 1);


    /* SLA Attention: sparse top-k + linear attention */
    #include "vulkan/h3_sla_attention_shader.h"
    register_shader(ctx, h3_sla_attention_shader, (size_t)h3_sla_attention_shader_size, 7, 8);
    /* FP16 Tiled GEMM: C=A*B^T, 16x16 tile, push={M,N,K,pad0,pad1,pad2} */
    #include "vulkan/gemm_fp16_tc_shader.h"
    register_shader(ctx, gemm_fp16_tc_shader, (size_t)gemm_fp16_tc_shader_size, 3, 6);
    /* INT8 Tiled GEMM: shared memory tiling for INT8 weights, push={M,N,K,pad0,pad1,pad2} */
    #include "vulkan/gemm_i8_tiled_shader.h"
    register_shader(ctx, gemm_i8_tiled_shader, (size_t)gemm_i8_tiled_shader_size, 4, 6);
    /* QK norm + RoPE v5: linear dispatch (N*HEADS,1,1), separate Q/K RMSNorm, push={N,HEADS,HDIM,ROPE_DIM,STRIDE} */
    #include "vulkan/h3_qknorm_rope_v5_shader.h"
    register_shader(ctx, h3_qknorm_rope_v5_shader, (size_t)h3_qknorm_rope_v5_shader_size, 3, 5);

    // Qwen3 text encoder RoPE (shader 40)
    #include "vulkan/qwen3_rope_shader.h"
    register_shader(ctx, qwen3_rope_shader, (size_t)qwen3_rope_shader_size, 4, 4);

    // Qwen3 GQA attention (shader 41)
    #include "vulkan/qwen3_gqa_attention_shader.h"
    register_shader(ctx, qwen3_gqa_attention_shader, (size_t)qwen3_gqa_attention_shader_size, 4, 4);

    /* Readback: GPU-to-GPU copy for reliable CPU readback (shader 43) */
    #include "vulkan/readback_shader.h"
    g_shader_readback = register_shader(ctx, readback_shader_data, (size_t)readback_shader_size, 2, 1);

    /* H3 RMSNorm3: separate input/output buffers, supports any hidden dim */
    #include "vulkan/h3_rmsnorm3_shader.h"
    register_shader(ctx, h3_rmsnorm3_shader, (size_t)h3_rmsnorm3_shader_size, 3, 3);
    /* Generic RMSNorm: GLSL version, supports any hidden dim */
    #include "vulkan/rmsnorm_generic_shader.h"
#include "vulkan/rmsnorm_wide_shader.h"
    s_rmsnorm_generic_id = register_shader(ctx, rmsnorm_generic_shader_data,
                                          (size_t)rmsnorm_generic_shader_size, 3, 3);
    s_rmsnorm_wide_id = register_shader(ctx, rmsnorm_wide_shader,
                                        rmsnorm_wide_shader_size, 3, 3);
    /* Clamp: clamp values to [-50, 50], replace NaN/Inf with 0 */
    #include "vulkan/clamp_shader.h"
    register_shader(ctx, clamp_shader_data, (size_t)clamp_shader_size, 1, 1);
    /* Final layer v2: simple per-thread RMSNorm + matmul (shader 46) */
    #include "vulkan/final_layer2_shader.h"
    register_shader(ctx, final_layer2_shader_data, (size_t)final_layer2_shader_size, 4, 4);
    /* H3 fused elementwise (shader 47): gated residual / modulation / SwiGLU */
    #include "vulkan/h3_fuse_shader.h"
    register_shader(ctx, h3_fuse_shader_data, (size_t)h3_fuse_shader_size, 4, 4);
    register_shader(ctx, dequant_i8_shader, dequant_i8_shader_size, 3, 4);
    /* F16 -> F32 widen: H3 weights are F16 on disk (737 MB/block) but the GEMM
     * wants F32 (1474 MB/block). Uploading F16 and widening here halves the
     * bytes crossing the link. */
    s_f16_to_f32_id = register_shader(ctx, f16_to_f32_shader,
                                      f16_to_f32_shader_size, 2, 4);
    /* Tensor-core GEMM (Vulkan cooperative matrix, L20/L21). Registered only when the
     * device enabled VK_KHR_cooperative_matrix, so a non-CoOpMat machine keeps working. */
    if (s_has_coopmat || s_has_coopmat_nv) {
        s_f32_to_f16_id = register_shader(ctx, f32_to_f16_shader,
                                          f32_to_f16_shader_size, 2, 4);
        if (s_has_coopmat) {
            s_gemm_cm_id = register_shader(ctx, gemm_coopmat_f16_shader,
                                           gemm_coopmat_f16_shader_size, 3, 4);
    s_bcast_id = register_shader(ctx, h3_bcast_shader, h3_bcast_shader_size, 2, 5);
    s_rot_x_id  = register_shader(ctx, h3_rot_x_shader, h3_rot_x_shader_size, 2, 4);
    s_deq_f16_id = register_shader(ctx, dequant_i8_f16_shader, dequant_i8_f16_shader_size, 3, 4);
            s_gemm_smem_id = register_shader(ctx, gemm_coopmat_smem_shader,
                                             gemm_coopmat_smem_shader_size, 3, 4);
            s_gemm_warp4_id = register_shader(ctx, gemm_coopmat_warp4_shader,
                                              gemm_coopmat_warp4_shader_size, 3, 4);
            s_gemm_v5_id = register_shader(ctx, gemm_coopmat_v5_shader,
                                           gemm_coopmat_v5_shader_size, 5, 4);
            s_gemm_v7_id = register_shader(ctx, gemm_coopmat_v7_shader,
                                           gemm_coopmat_v7_shader_size, 5, 4);

            s_gemm_v8_id = register_shader(ctx, gemm_coopmat_v8_shader,

                                               sizeof(gemm_coopmat_v8_shader), 5, 4);
            s_gemm_v6_id = register_shader(ctx, gemm_coopmat_v6_shader,
                                           gemm_coopmat_v6_shader_size, 5, 4);
            s_gemm_v9_id = register_shader(ctx, gemm_coopmat_v9_shader,
                                           gemm_coopmat_v9_shader_size, 5, 4);
            s_gemm_v10_id = register_shader(ctx, gemm_coopmat_v10_shader,
                                            gemm_coopmat_v10_shader_size, 5, 4);
            s_gemm_v10s_id = register_shader(ctx, gemm_coopmat_v10s_shader,
                                             gemm_coopmat_v10s_shader_size, 5, 4);
            s_gemm_v16_id = register_shader(ctx, gemm_coopmat_v16_shader,
                                            gemm_coopmat_v16_shader_size, 5, 4);
            s_gemm_v17_id = register_shader(ctx, gemm_coopmat_v17_shader,
                                            gemm_coopmat_v17_shader_size, 5, 4);
            s_gemm_v18_id = register_shader(ctx, gemm_coopmat_v18_shader,
                                            gemm_coopmat_v18_shader_size, 5, 4);
            s_gemm_v19_id = register_shader(ctx, gemm_coopmat_v19_shader,
                                            gemm_coopmat_v19_shader_size, 3, 4);
            s_gemm_v20_id = register_shader(ctx, gemm_coopmat_v20_shader,
                                            gemm_coopmat_v20_shader_size, 5, 4);
            /* 6 bindings (A f16, W int8 words, C, A uvec4, unused, scale) and a 5-word push that
             * carries scale_row_offset: the per-row scale table is sliced for q/k/v, so the row base
             * cannot be assumed 0. rot is the 5th word and must stay 0 for a non-ConvRot checkpoint. */
            s_gemm_i8raw_id = register_shader(ctx, gemm_coopmat_i8raw_shader,
                                              gemm_coopmat_i8raw_shader_size, 6, 5);
            /* int4 sibling: identical binding count and push size, so the two are interchangeable
             * at the call site - only the weight buffer is packed 8-per-word instead of 4. */
            s_gemm_i4raw_id = register_shader(ctx, gemm_coopmat_i4raw_shader,
                                              gemm_coopmat_i4raw_shader_size, 6, 5);
            /* int4 with group-wise scales: same bindings, but the push carries NG and G as well,
             * because the scale table is [N, NG] instead of [N]. 4.5 bits/weight at G=64. */
            s_gemm_i4g_id = register_shader(ctx, gemm_coopmat_i4g_shader,
                                            gemm_coopmat_i4g_shader_size, 6, 7);
            fprintf(stderr, "SHADERIDS v6=%d v9=%d i8raw=%d i4g=%d ",
                    s_gemm_v6_id, s_gemm_v9_id, s_gemm_i8raw_id, s_gemm_i4g_id);
            s_gemm_v11_id = register_shader(ctx, gemm_coopmat_v11_shader,
                                            gemm_coopmat_v11_shader_size, 5, 4);
            s_gemm_v12_id = register_shader(ctx, gemm_coopmat_v12_shader,
                                            gemm_coopmat_v12_shader_size, 5, 4);
            s_gemm_v13_id = register_shader(ctx, gemm_coopmat_v13_shader,
                                            gemm_coopmat_v13_shader_size, 5, 4);
            s_gemm_v15_id = register_shader(ctx, gemm_coopmat_v15_shader,
                                            gemm_coopmat_v15_shader_size, 5, 4);
            s_gemm_v14_id = register_shader(ctx, gemm_coopmat_v14_shader,
                                            gemm_coopmat_v14_shader_size, 5, 4);



            /* Say it out loud. register_shader returns a negative id on failure and every caller just
             * checks `id < 0`, so a failed registration used to be invisible until something was
             * dispatched - the "gate that cannot fail" failure mode. One line makes it a fact in the
             * log instead of an assumption. */
            fprintf(stderr, "I8RAW: shader id=%d (6 bindings, 5-word push) %s\n",
                    s_gemm_i8raw_id, s_gemm_i8raw_id >= 0 ? "registered" : "FAILED");
            /* int8 path: A and W are int8 tiles, C is f32, one 128x128 tile over 16 subgroups. */
            s_gemm_i8cm_id = register_shader(ctx, gemm_i8cm_shader, gemm_i8cm_shader_size, 3, 4);
            s_gemm_i8cm_probe_id = register_shader(ctx, gemm_i8cm_probe_shader,
                                                  gemm_i8cm_probe_shader_size, 3, 4);
            s_gemm_f16cm_id = register_shader(ctx, gemm_f16cm_shader, gemm_f16cm_shader_size, 3, 4);
        }
        if (s_has_coopmat_nv)
            s_gemm_cm_nv_id = register_shader(ctx, gemm_coopmat_nv_shader,
                                              gemm_coopmat_nv_shader_size, 3, 4);
        fprintf(stderr, "VK: tensor-core GEMM (f32_to_f16=%d, khr=%d, nv=%d)\n",
                s_f32_to_f16_id, s_gemm_cm_id, s_gemm_cm_nv_id);
    }

    g_conv2d_tae_id = register_shader(ctx, conv2d_tae_shader,
                                      (size_t)sizeof(conv2d_tae_shader), 4, 6);
    g_conv2d_tae_tiled_id = register_shader(ctx, conv2d_tae_tiled_shader,
                                            (size_t)sizeof(conv2d_tae_tiled_shader), 4, 6);
    g_conv2d_tae_tiled8_id = register_shader(ctx, conv2d_tae_tiled8_shader,
                                             (size_t)sizeof(conv2d_tae_tiled8_shader), 4, 6);
    g_conv2d_tae_tiled8w_id = register_shader(ctx, conv2d_tae_tiled8w_shader,
                                              (size_t)sizeof(conv2d_tae_tiled8w_shader), 4, 7);
    g_conv2d_tae_tiled8x4_id = register_shader(ctx, conv2d_tae_tiled8x4_shader,
                                               (size_t)sizeof(conv2d_tae_tiled8x4_shader), 4, 6);
    g_tae_ops_id = register_shader(ctx, tae_ops_shader,
                                   (size_t)sizeof(tae_ops_shader), 3, 5);

    /* APPEND-ONLY: new shaders register here, after every existing one, so that the numeric ids the
     * engine dispatches with never move. Inserting a shader in the middle of this function shifted
     * every later id by one and made a GEMM dispatch arrive at a 2-buffer shader with 4 buffers
     * ("VK-DISPATCH: FATAL ... shader ids have drifted", 2026-11-29). Numeric ids are still a hazard;
     * resolve new kernels by name with wubumm_vk_shader_id() and treat this block as frozen. */
    #include "vulkan/gemm_i8_rb_shader.h"
    register_shader(ctx, gemm_i8_rb_shader, (size_t)gemm_i8_rb_shader_size, 4, 6);
    /* Fused int8 dequant + ConvRot inverse (the CPU oracle is wubumm_convrot_group256; the GPU
     * arithmetic was proven against it by ROT_SELFTEST, max_rel 9.6e-4 vs f16 eps ~5e-4).
     * Registered only: nothing dispatches it yet. Wiring it in place of the CPU dequant+rotate in
     * src/h3vk2_blockw.c is the next step, gated on cos >= 0.999 vs the f16 latent and
     * PHASE blocks < 2177 ms. 4 buffers, 4 push constants. */
    #include "vulkan/convrot_i8_f16_shader.h"
    #include "vulkan/convrot_i8_f32_shader.h"
    /* push_size 7, not 4: the shader now declares {src, dst, stride, rows, k, scale_row_offset,
     * rot}. A push_size smaller than the shader's block is silently zero-filled, which is how the
     * row stride stayed 0. */
    register_shader(ctx, convrot_i8_f16_shader, (size_t)convrot_i8_f16_shader_size, 3, 7);
    register_shader(ctx, convrot_i8_f32_shader, (size_t)convrot_i8_f32_shader_size, 3, 7);

/* Row-mode elementwise ops: y = a * rows[which] and y = a + rows[which], where the operand is a
 * 3-row AdaLN table (text/audio/video) instead of a per-token [total_tokens x hdim] tensor. The six
 * such tensors cost 6 x 245 MB of VRAM (which did not fit, so they ran at PCIe speed) and 243 ms per
 * block. Appended LAST on purpose: ids are positional, so inserting earlier would renumber shaders
 * 33/74/86 and silently break those dispatches. */
wubumm_vk_mul_rows_id = register_shader(ctx, elementwise_mul_rows_shader,
                                        (size_t)elementwise_mul_rows_shader_size, 3, 4);
wubumm_vk_add_rows_id = register_shader(ctx, elementwise_add_rows_shader,
                                        (size_t)elementwise_add_rows_shader_size, 3, 4);




    fprintf(stderr, "VK: %d shaders registered\n", ctx->num_shaders);
    /* Registered at the very END of create(): shader ids are positional and code resolves some
     * shaders by index, so inserting anywhere earlier shifts every later id and the engine then
     * dispatches the wrong shader. Measured three times: default output cos 0.133 instead of 1.0. */
    s_quant_i8_id = register_shader(ctx, quant_act_i8_shader, quant_act_i8_shader_size, 3, 4);
    /* Also last: ids are positional (see the note above). */
    s_scale_rowcol_id = register_shader(ctx, gemm_scale_rowcol_shader,
                                       gemm_scale_rowcol_shader_size, 3, 4);
    s_i8ssbo_probe_id = register_shader(ctx, i8ssbo_probe_shader, i8ssbo_probe_shader_size, 2, 4);
    /* ALSO last, same reason as above: {Q,K,V,O} = 4 buffers, push = {T, row_stride, scale, head}.
     * Registered by NAME so the bench and the engine resolve it by identity, not by a drifting id. */
    s_flash_attn_cm1_id = register_shader_named(ctx, "flash_attn_cm1_shader", flash_attn_cm1_shader,
                                               flash_attn_cm1_shader_size, 4, 4);
    fprintf(stderr, "VK: flash_attn_cm1 id=%d (vulkan coopmat attention)\n", s_flash_attn_cm1_id);
    /* qknorm+rope: the CUDA-free replacement for cuda_h3_qknorm_rope_fast. Registered last for the
     * same reason as everything above - shader ids are positional. 5 buffers {Q,K,norm_q,norm_k,cos_sin}. */
    s_qknorm_rope_v1_id = register_shader_named(ctx, "qknorm_rope_v1_shader", qknorm_rope_v1_shader,
                                                qknorm_rope_v1_shader_size, 5, 4);
    fprintf(stderr, "VK: qknorm_rope_v1 id=%d (vulkan qknorm+rope)\n", s_qknorm_rope_v1_id);
    /* Occupancy variant of the attention kernel: BR=32/BC=16 -> ~21 KB shared, two workgroups per SM.
     * Same maths as cm1. Registered last, for the same positional-id reason as everything above. */
    s_flash_attn_cm2_id = register_shader_named(ctx, "flash_attn_cm2_shader", flash_attn_cm2_shader,
                                                flash_attn_cm2_shader_size, 4, 4);
    register_shader_named(ctx, "flash_attn_cm2b32_shader", flash_attn_cm2b32_shader,
                          flash_attn_cm2b32_shader_size, 4, 4);   /* BC=32 variant; select via H3_ATTN_CM_NAME */
    register_shader_named(ctx, "flash_attn_cm4_shader", flash_attn_cm4_shader,
                          flash_attn_cm4_shader_size, 4, 4);   /* register-Q + double-buffered KV; select via H3_ATTN_CM_NAME */
    register_shader_named(ctx, "flash_attn_cm5_shader", flash_attn_cm5_shader,
                          flash_attn_cm5_shader_size, 4, 4);   /* cm5: single-buffer KV + register prefetch (2 WG/SM); select via H3_ATTN_CM_NAME */
    register_shader_named(ctx, "flash_attn_cm6_shader", flash_attn_cm6_shader,
                          flash_attn_cm6_shader_size, 4, 4);   /* cm6: cm5 + exact dead-tile skip (tela pattern); select via H3_ATTN_CM_NAME */
    fprintf(stderr, "VK: flash_attn_cm2 id=%d (vulkan coopmat attention, 2 wg/SM)\n", s_flash_attn_cm2_id);
    /* Same kernel, K/V bound as packed f16 (-DKV_HALF=1 in attn_kv_decl.glsl). Half the bytes for
     * bit-identical maths: the staging tiles are float16_t in both builds.
     * Registered last, same positional-id reason as everything above. */
    s_flash_attn_cm2h_id = register_shader_named(ctx, "flash_attn_cm2h_shader", flash_attn_cm2h_shader,
                                                 flash_attn_cm2h_shader_size, 4, 4);
    fprintf(stderr, "VK: flash_attn_cm2h id=%d (vulkan coopmat attention, f16 K/V)\n", s_flash_attn_cm2h_id);
    /* f32 -> packed f16 pairs {src, dst}, 2 push dwords {pairs, pad}. */
    s_h3_pack_f16_id = register_shader_named(ctx, "h3_pack_f16_shader", h3_pack_f16_shader,
                                             h3_pack_f16_shader_size, 2, 2);
    fprintf(stderr, "VK: h3_pack_f16 id=%d (f32 -> packed f16)\n", s_h3_pack_f16_id);
    /* BR=64 attention: cm2's maths with twice the query rows per workgroup. Each staged K/V tile
     * feeds 64 queries instead of 32, so total K/V traffic halves; measured against cm2's
     * 647.60 ms/call. Dispatch MUST use atb=64 (H3_ATTN_CM_BR=64) -- the grid is in units of BR
     * and the kernel stores whole BR-row tiles, so a smaller grid under-covers and a larger one
     * writes past O. Shared 33,536 B -> one workgroup per SM. */
    s_flash_attn_cm3_id = register_shader_named(ctx, "flash_attn_cm3_shader", flash_attn_cm3_shader,
                                                flash_attn_cm3_shader_size, 4, 4);
    fprintf(stderr, "VK: flash_attn_cm3 id=%d (vulkan coopmat attention, BR=64)\n", s_flash_attn_cm3_id);
    /* cm3h = cm3 with KV_HALF: BR=64 rows per workgroup AND packed f16 K/V, i.e. a quarter of cm2's
     * global traffic for bit-identical maths (f16->f32->f16 is exact, see attn_kv_decl.glsl).
     * This is the combination the bandwidth argument predicts is fastest; it still has to be
     * measured, because halving bytes does nothing if the kernel stops being bandwidth-bound. */
    s_flash_attn_cm3h_id = register_shader_named(ctx, "flash_attn_cm3h_shader", flash_attn_cm3h_shader,
                                                 flash_attn_cm3h_shader_size, 4, 4);
    fprintf(stderr, "VK: flash_attn_cm3h id=%d (vulkan coopmat attention, BR=64 + f16 K/V)\n",
            s_flash_attn_cm3h_id);
    /* VAE coopmat attention transpose (f16). Appended at the END: shader ids are positional
       and some call sites still use literals, so nothing above may shift. */
    #include "vulkan/h3_vae_transpose_k_f16_shader.h"
    register_shader_named(ctx, "h3_vae_transpose_k_f16_shader", h3_vae_transpose_k_f16_shader,
                          sizeof(h3_vae_transpose_k_f16_shader), 2, 3);

    /* VAE encoder FCN kernels (appended: shader ids are positional, never insert above). */
    #include "vulkan/h3_conv3d_shader.h"
    register_shader_named(ctx, "h3_conv3d_shader", h3_conv3d_shader,
                          sizeof(h3_conv3d_shader), 4, 14);
    #include "vulkan/h3_gnorm3d_stats_shader.h"
    register_shader_named(ctx, "h3_gnorm3d_stats_shader", h3_gnorm3d_stats_shader,
                          sizeof(h3_gnorm3d_stats_shader), 3, 5);
    #include "vulkan/h3_gnorm3d_apply_shader.h"
    register_shader_named(ctx, "h3_gnorm3d_apply_shader", h3_gnorm3d_apply_shader,
                          sizeof(h3_gnorm3d_apply_shader), 6, 7);

    /* Segment-tagged row ops (ref2va conditioning): tag buffer instead of fixed ranges. */
    #include "vulkan/h3_rows_mul_seg_shader.h"
    #include "vulkan/h3_rows_add_seg_shader.h"
    wubumm_vk_mul_rows_seg_id = register_shader(ctx, h3_rows_mul_seg_shader,
                          (size_t)h3_rows_mul_seg_shader_size, 4, 3);
    wubumm_vk_add_rows_seg_id = register_shader(ctx, h3_rows_add_seg_shader,
                          (size_t)h3_rows_add_seg_shader_size, 4, 3);

    /* VAE encoder im2col + bias/repack (conv3d GEMM path). */
    #include "vulkan/h3_im2col3d_shader.h"
    #include "vulkan/h3_conv_bias_repack_shader.h"
    register_shader_named(ctx, "h3_im2col3d_shader", h3_im2col3d_shader,
                          (size_t)h3_im2col3d_shader_size, 2, 15);
    register_shader_named(ctx, "h3_conv_bias_repack_shader", h3_conv_bias_repack_shader,
                          (size_t)h3_conv_bias_repack_shader_size, 3, 4);
    #include "vulkan/h3_im2col3d2_shader.h"
    register_shader_named(ctx, "h3_im2col3d2_shader", h3_im2col3d2_shader,
                          (size_t)h3_im2col3d2_shader_size, 2, 15);
    #include "vulkan/h3_frame_stack_shader.h"
    #include "vulkan/h3_relu_shader.h"
    register_shader_named(ctx, "h3_frame_stack_shader", h3_frame_stack_shader,
                          (size_t)h3_frame_stack_shader_size, 2, 6);
    register_shader_named(ctx, "h3_relu_shader", h3_relu_shader,
                          (size_t)h3_relu_shader_size, 1, 1);
    #include "vulkan/h3_clamp3_shader.h"
    register_shader_named(ctx, "h3_clamp3_shader", h3_clamp3_shader,
                          (size_t)h3_clamp3_shader_size, 1, 1);
    #include "vulkan/h3_win_gather_shader.h"
    #include "vulkan/h3_postquant_shader.h"
    #include "vulkan/h3_layernorm_shader.h"
    register_shader_named(ctx, "h3_win_gather_shader", h3_win_gather_shader,
                          (size_t)h3_win_gather_shader_size, 3, 10);
    register_shader_named(ctx, "h3_postquant_shader", h3_postquant_shader,
                          (size_t)h3_postquant_shader_size, 4, 1);
    register_shader_named(ctx, "h3_layernorm_shader", h3_layernorm_shader,
                          (size_t)h3_layernorm_shader_size, 4, 3);
    #include "vulkan/h3_embed24_shader.h"
    register_shader_named(ctx, "h3_embed24_shader", h3_embed24_shader,
                          (size_t)h3_embed24_shader_size, 4, 2);

    return ctx;
    
fail:
    wubumm_vk2_destroy(ctx);
    return NULL;
}

void wubumm_vk2_destroy(wubumm_vk_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->device) {
        vkDeviceWaitIdle(ctx->device);
        /* serialize the pipeline cache so the next process skips the compile */
        if (ctx->pipe_cache) {
            size_t psz = 0;
            if (vkGetPipelineCacheData(ctx->device, ctx->pipe_cache, &psz, NULL) == VK_SUCCESS && psz) {
                void *pd = malloc(psz);
                if (pd && vkGetPipelineCacheData(ctx->device, ctx->pipe_cache, &psz, pd) == VK_SUCCESS) {
                    const char *cpath = getenv("WUBU_VK_CACHE");
                    if (!cpath) cpath = "build/vk_pipe_cache.bin";
                    FILE *pf = fopen(cpath, "wb");
                    if (pf) {
                        fwrite(pd, 1, psz, pf);
                        fclose(pf);
                        fprintf(stderr, "VK: pipeline cache saved (%zu KB)\n", psz >> 10);
                    }
                }
                free(pd);
            }
            vkDestroyPipelineCache(ctx->device, ctx->pipe_cache, NULL);
            ctx->pipe_cache = VK_NULL_HANDLE;
        }
        for (int i = 0; i < ctx->num_shaders; i++) {
            if (ctx->shaders[i].pipeline) vkDestroyPipeline(ctx->device, ctx->shaders[i].pipeline, NULL);
            if (ctx->shaders[i].layout) vkDestroyPipelineLayout(ctx->device, ctx->shaders[i].layout, NULL);
            if (ctx->shaders[i].set_layout) vkDestroyDescriptorSetLayout(ctx->device, ctx->shaders[i].set_layout, NULL);
        }
        if (ctx->desc_pool) vkDestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        if (ctx->batch_pool) vkDestroyDescriptorPool(ctx->device, ctx->batch_pool, NULL);
        if (ctx->staging) wubumm_vk_buf_destroy(ctx, ctx->staging);
        if (ctx->copy_pool && ctx->copy_pool != ctx->cmd_pool)
            vkDestroyCommandPool(ctx->device, ctx->copy_pool, NULL);
        if (ctx->cmd_pool) vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}

/* ---- Generic dispatch ---- */


/* ---------------------------------------------------------------------------
 * Overlap probe (H3_TIME_PATH_PLAN.md S1.5).
 *
 * Question: on this Turing/driver pair, does a copy submitted to queue 1 make
 * progress while queue 0 is busy computing? If yes, the island can be fed by
 * boats that sail beside it and block time becomes max(compute, transfer). If
 * the driver serialises queues, the plan collapses back to the sum and only
 * fewer bytes (R5/R6) can help.
 *
 * Runs on its own thread, its own command pool (Vulkan command pools are
 * externally synchronised and ctx->cmd_pool belongs to the compute thread),
 * and copies into a throwaway device buffer. It only READS the staging buffer,
 * whose contents are irrelevant to a bandwidth measurement.
 * --------------------------------------------------------------------------- */
typedef struct { wubumm_vk_ctx_t *ctx; size_t bytes; } probe_job_t;

static DWORD probe_thread(void *arg) {
    probe_job_t *job = (probe_job_t *)arg;
    wubumm_vk_ctx_t *ctx = job->ctx;
    size_t bytes = job->bytes;
    free(job);

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci = {0};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = ctx->queue_family;
    if (vkCreateCommandPool(ctx->device, &pci, NULL, &pool) != VK_SUCCESS) {
        fprintf(stderr, "VK-PROBE: pool create failed\n"); return 0;
    }
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);

    wubumm_vk_buf_t *dst = wubumm_vk_buf_create(ctx, bytes, 0);
    if (!dst) { fprintf(stderr, "VK-PROBE: dst buffer create failed (%.0f MB)\n", bytes/1048576.0); return 0; }

    VkFenceCreateInfo fi = {0}; fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    for (int trial = 0; trial < 3; trial++) {
        VkCommandBufferBeginInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy cp = {0}; cp.srcOffset = 0; cp.dstOffset = 0; cp.size = bytes;
        vkCmdCopyBuffer(cmd, upload_stg_buf, dst->buffer, 1, &cp);
        vkEndCommandBuffer(cmd);

        VkFence fence = VK_NULL_HANDLE;
        vkCreateFence(ctx->device, &fi, NULL, &fence);
        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        double t0 = up_now_ms();
        submit_locked(ctx->copy_queue, 1, &si, fence);
        vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, 60000000000ULL);
        double dt = up_now_ms() - t0;
        vkDestroyFence(ctx->device, fence, NULL);
        fprintf(stderr, "VK-PROBE-OVERLAP: trial %d copied %.0f MB in %.1f ms (%.2f GB/s) while compute queue was busy\n",
                trial, bytes/1048576.0, dt, (bytes/1e9)/(dt/1000.0));
        vkResetCommandBuffer(cmd, 0);
    }
    wubumm_vk_buf_destroy(ctx, dst);
    vkFreeCommandBuffers(ctx->device, pool, 1, &cmd);
    vkDestroyCommandPool(ctx->device, pool, NULL);
    return 0;
}

void wubumm_vk_probe_copy_async(wubumm_vk_ctx_t *ctx, size_t bytes) {
    if (!ctx || !upload_stg_buf) { fprintf(stderr, "VK-PROBE: staging not ready\n"); return; }
    if (bytes > upload_stg_size) bytes = upload_stg_size;
    probe_job_t *job = (probe_job_t *)malloc(sizeof(*job));
    if (!job) return;
    job->ctx = ctx; job->bytes = bytes;
    HANDLE h = CreateThread(NULL, 0, probe_thread, job, 0, NULL);
    if (h) { CloseHandle(h); fprintf(stderr, "VK-PROBE-OVERLAP: thread launched\n"); }
}

/* ── Vulkan device-side dispatch timing (H3_VK_TIME=1) ─────────────────────────────────
 * "No kernels were profiled" is what ncu says about these Vulkan compute shaders, so every
 * GPU-side number for the engine's GEMMs has had to be inferred from CPU-side fences - which is
 * exactly the trap that made a 31 ms host wait look like a 31 ms kernel earlier. These are real
 * device timestamps around a single vkCmdDispatch. */
static int vk_time_on(void) {
    static int v = -1;
    if (v < 0) v = getenv("H3_VK_TIME") ? 1 : 0;
    return v;
}

static int vk_time_pool(wubumm_vk_ctx_t *ctx) {
    if (ctx->ts_pool != VK_NULL_HANDLE) return 0;
    VkQueryPoolCreateInfo qi = {0};
    qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 3;   /* per dispatch: command-buffer start, dispatch start, dispatch end */
    if (vkCreateQueryPool(ctx->device, &qi, NULL, &ctx->ts_pool) != VK_SUCCESS) {
        ctx->ts_pool = VK_NULL_HANDLE;
        return -1;
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx->physical, &props);
    ctx->ts_period_ns = props.limits.timestampPeriod > 0.0f ? props.limits.timestampPeriod : 1.0f;
    if (props.limits.timestampComputeAndGraphics != VK_TRUE) {
        fprintf(stderr, "VK_TIME: queue does not support timestamps\n");
        vkDestroyQueryPool(ctx->device, ctx->ts_pool, NULL);
        ctx->ts_pool = VK_NULL_HANDLE;
        return -1;
    }
    return 0;
}

uint32_t wubumm_vk_shader_buffers(wubumm_vk_ctx_t *ctx, int shader_id) {
    if (!ctx || shader_id < 0 || shader_id >= ctx->num_shaders) return 0;
    return ctx->shaders[shader_id].num_buffers;
}

/* Record mode: dispatches issued while this is non-NULL are recorded, not submitted.
 * THREAD-LOCAL (2026-12-08): a plain file-scope g_rec let the prefetch/prepare worker's
 * dispatches (weight converts in prepare_block_weights) be captured into the MAIN
 * thread's in-progress batch -- two threads recording one VkCommandBuffer is UB and
 * produced nondeterministic corruption that scaled with dispatch count per block
 * (FFN chunking crossed the threshold: chunk512/1024 wrong, chunk2048 lucky, single
 * chunk clean). The thread that calls record_begin owns the batch; every other
 * thread dispatches immediately (register-stacking doc §8c: bind TLS per thread). */
static _Thread_local wubumm_vk_batch_t *g_rec = NULL;

static void vk_rec_flush_if_open(wubumm_vk_ctx_t *ctx) {
    if (!g_rec) return;
    wubumm_vk_batch_t *b = g_rec;
    g_rec = NULL;
    wubumm_vk_batch_submit(b);
}

void wubumm_vk_record_begin(wubumm_vk_ctx_t *ctx) {
    /* H3_NO_RECORD=1 disables batching entirely, so every dispatch submits and completes on its own. This is
     * a debugging switch: buffered readback of a recorded-but-unsubmitted dispatch returns zeros, so any
     * per-stage dump/comparison needs this off. Do not use it for timing -- it is the slow path by design. */
    if (getenv("H3_NO_RECORD")) return;
    if (g_rec) return;
    g_rec = wubumm_vk_batch_begin(ctx);
}
void wubumm_vk_record_flush(wubumm_vk_ctx_t *ctx) {
    (void)ctx;
    if (!g_rec) return;
    wubumm_vk_batch_t *b = g_rec;
    g_rec = NULL;
    wubumm_vk_batch_submit(b);
}

/* Thread-local escape from batch recording: a worker thread doing its own immediate
 * dispatches (e.g. LoRA fold GEMMs in prepare_block_weights) must not have them captured
 * into the main thread's record batch -- the buffers are destroyed right after, which
 * faults the later batch submit (device lost). Suspend around such sequences. */
static _Thread_local int tl_batch_off = 0;
void wubumm_vk_batch_suspend(int off) { tl_batch_off = off; }

int wubumm_vk_dispatch(wubumm_vk_ctx_t *ctx, int shader_id,
                       wubumm_vk_buf_t **buffers, int n_buffers,
                       const uint32_t *push_constants, uint32_t push_count,
                       uint32_t gx, uint32_t gy, uint32_t gz) {
    vk_dispatch_count++;
    if (g_rec && !tl_batch_off) {   /* batch mode: record into the phase's command buffer */
        wubumm_vk_batch_add(g_rec, shader_id, buffers, n_buffers, push_constants, push_count, gx, gy, gz);
        return 0;
    }
    /* HOSTGAP: attribute the ~72 ms/block of host work that sits BETWEEN dispatches but is not
     * inside dispatch() itself (that totals only 2.9 ms). Times the interval since the previous
     * dispatch returned and names the shader that follows, so the offending host call is
     * identified by measurement instead of guessed. */
    /* H3_DISPATCH_TRACE=1: log the dispatch sequence (id + grid) so a grid seen in the VK_TIME
     * table can be matched to its call site by ORDER instead of guessed by shape. */
    if (getenv("H3_DISPATCH_TRACE"))
        fprintf(stderr, "DISP %d %ux%ux%u\n", shader_id, gx, gy, gz);
    if (getenv("H3_HOSTGAP") && hg_last_end > 0.0) {
        double gp = up_now_ms() - hg_last_end;
        if (gp > 3.0) fprintf(stderr, "HOSTGAP before shader %d: %.1f ms\n", shader_id, gp);
        if (gp > hg_worst) { hg_worst = gp;
            fprintf(stderr, "HOSTGAP-WORST before shader %d: %.1f ms\n", shader_id, gp); }
    }
    double dp_t0 = up_now_ms();
    if (!ctx || shader_id < 0 || shader_id >= ctx->num_shaders) {
        fprintf(stderr, "VK-DISPATCH: invalid ctx or shader_id %d/%d\n", shader_id, ctx?ctx->num_shaders:-1);
        return -1;
    }

    VkPipeline pipeline = ctx->shaders[shader_id].pipeline;
    VkPipelineLayout layout = ctx->shaders[shader_id].layout;
    uint32_t num_bufs = ctx->shaders[shader_id].num_buffers;
    
    if (n_buffers < (int)num_bufs) {
        fprintf(stderr, "VK-DISPATCH: n_buffers=%d < num_bufs=%d for shader %d\n", n_buffers, num_bufs, shader_id);
        if (vk_dispatch_strict) {
            /* A rejected dispatch used to return -1 into callers that ignore the result, so a block
             * could silently run on stale buffers and the engine still wrote a "result". Strict mode
             * turns that class into a stop. */
            fprintf(stderr, "VK-DISPATCH: FATAL in strict mode - shader %d needs %u buffers, "
                            "caller passed %d (shader ids have drifted; check the registry order "
                            "in wubumm_vk2_create)\n", shader_id, num_bufs, n_buffers);
            abort();
        }
        return -1;
    }
    
    /* Allocate descriptor set */
    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = desc_batch_get(ctx);
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &ctx->shaders[shader_id].set_layout;
    VkDescriptorSet ds;
    VkResult allocResult = vkAllocateDescriptorSets(ctx->device, &ai, &ds);
    if (allocResult != VK_SUCCESS) {
        fprintf(stderr, "VK-DISPATCH: descriptor alloc failed %d (shader %d, pool %p)\n", (int)allocResult, shader_id, (void*)ctx->batch_pool);
        return -1;
    }
    
    /* Write buffers */
    VkDescriptorBufferInfo bi[MAX_BUFFERS];
    VkWriteDescriptorSet wr[MAX_BUFFERS];
    memset(bi, 0, sizeof(bi));
    memset(wr, 0, sizeof(wr));
    for (uint32_t i = 0; i < num_bufs; i++) {
        bi[i].buffer = buffers[i]->buffer;
        bi[i].offset = buffers[i]->offset;
        /* range must describe the bytes from `offset` to the END of the allocation, not the whole
         * allocation: with offset 1096704 and size 78167040 the old range read 1096704 bytes past the
         * end (validation: "range (78167040) is larger than buffer size (78167040) - offset (1096704)").
         * That over-run is the out_proj corruption candidate, so it is fixed rather than silenced. */
        bi[i].range = (buffers[i]->size > buffers[i]->offset)
                    ? buffers[i]->size - buffers[i]->offset
                    : buffers[i]->size;
        /* The resolved descriptor at submit time, in the path the engine actually uses. */
        if (getenv("H3_DUMP_DESC")) {
            fprintf(stderr, "DESC b=%u shader=%d %llx off=%llu range=%llu pc=[%u %u %u %u]\n",
                    i, shader_id,
                    (unsigned long long)(uintptr_t)bi[i].buffer,
                    (unsigned long long)bi[i].offset, (unsigned long long)bi[i].range,
                    push_count > 0 ? push_constants[0] : 0u, push_count > 1 ? push_constants[1] : 0u,
                    push_count > 2 ? push_constants[2] : 0u, push_count > 3 ? push_constants[3] : 0u);
        }
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &bi[i];
    }
        /* SLOT-RANGE AUDIT: a weight tensor is >= 77 MB, so any binding with a large offset is a
         * hive tensor and must sit inside the range this block owns. Anything outside is a
         * consumer reading another slot - exactly what slots>=2 does and slots=1 hides. */
        if (wubumm_audit_on) {
            for (uint32_t i = 0; i < num_bufs; i++) {
                if (bi[i].offset < (64ULL << 20)) continue;
                if (bi[i].offset < wubumm_audit_lo || bi[i].offset >= wubumm_audit_hi)
                    fprintf(stderr, "AUDIT VIOLATION b=%u shader=%d off=%llu outside [%llu,%llu)\n",
                            i, shader_id, (unsigned long long)bi[i].offset,
                            (unsigned long long)wubumm_audit_lo,
                            (unsigned long long)wubumm_audit_hi);
            }
        }
    vkUpdateDescriptorSets(ctx->device, num_bufs, wr, 0, NULL);
    dp_desc_ms += up_now_ms() - dp_t0;

    /* Dispatch */
    double dp_t1 = up_now_ms();
    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = work_pool_get(ctx);
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx->device, &cai, &cmd);

    VkCommandBufferBeginInfo cbi = {0};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbi);
    const int vk_timed = vk_time_on() && vk_time_pool(ctx) == 0;
    if (vk_timed) vkCmdResetQueryPool(cmd, ctx->ts_pool, 0, 3);
    /* Timestamp 0: the moment this command buffer STARTS on the device. Its distance from the
     * previous dispatch's end is queue delay (the GPU had nothing to run). The distance from here to
     * timestamp 1 is the barrier plus the binds, i.e. everything the dispatch pays before any shader
     * work begins. Those two are the "bubble" Hazy Research attributes to kernel setup/teardown, and
     * until now our ledger merged them into one unlabelled gap. */
    /* OPT-IN: a TOP_OF_PIPE timestamp flushes the pipeline, and 1,554 of them cost 6.8 s - the step
     * went 23,423 -> 30,191 ms with it enabled. So it is behind H3_VK_BUBBLE and off by default; the
     * default ledger uses the two COMPUTE_SHADER timestamps only. */
    const int vk_bub = getenv("H3_VK_BUBBLE") != NULL;
    if (vk_timed && vk_bub)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->ts_pool, 0);
    /* Memory barrier: ensure transfer writes (upload copy) are visible to shader reads */
    VkMemoryBarrier barrier = {0};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, NULL, 0, NULL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, NULL);
    if (push_constants && push_count > 0) {
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_count * sizeof(uint32_t), push_constants);
    }
    /* Timestamp 0 goes HERE, after the pipeline barrier and binds, not at the top of the command
     * buffer. Placed at the top it also measured the barrier draining whatever the queue had not
     * finished - which reported rmsnorm at 8.82 ms when its real cost is 0.13 ms, and would
     * silently inflate any dispatch that followed unwaited work. */
    if (vk_timed)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx->ts_pool, 1);
    vkCmdDispatch(cmd, gx, gy, gz);
    if (vk_timed)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx->ts_pool, 2);
    vkEndCommandBuffer(cmd);
    double dp_t2 = up_now_ms(); dp_rec_ms += dp_t2 - dp_t1;

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    /* Use a fence for async wait instead of vkQueueWaitIdle */
    VkFence fence;
    VkFenceCreateInfo fi = {0};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device, &fi, NULL, &fence) != VK_SUCCESS) {
        fprintf(stderr, "VK: fence create failed\n");
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        vkFreeDescriptorSets(ctx->device , desc_batch_get(ctx), 1, &ds);
        return -1;
    }
    VkResult submitResult = submit_locked(ctx->queue, 1, &si, fence);
    double dp_t3 = up_now_ms(); dp_sub_ms += dp_t3 - dp_t2;
    if (submitResult != VK_SUCCESS) {
        fprintf(stderr, "VK: queue submit failed %d\n", (int)submitResult);
        vkDestroyFence(ctx->device, fence, NULL);
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        vkFreeDescriptorSets(ctx->device , desc_batch_get(ctx), 1, &ds);
        return -1;
    }
    /* Wait up to 120 seconds for GPU to finish */
    VkResult waitResult = vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, 300000000000ULL); /* 300s per dispatch */
    double dp_t4 = up_now_ms(); dp_wait_ms += dp_t4 - dp_t3;
    if (waitResult == VK_ERROR_DEVICE_LOST) {
        fprintf(stderr, "VK: DEVICE LOST! GPU crashed.\n");
        vkDestroyFence(ctx->device, fence, NULL);
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        vkFreeDescriptorSets(ctx->device , desc_batch_get(ctx), 1, &ds);
        return -2;
    } else if (waitResult == VK_TIMEOUT) {
        fprintf(stderr, "VK: fence timeout — possible GPU hang\n");
        vkDestroyFence(ctx->device, fence, NULL);
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        vkFreeDescriptorSets(ctx->device , desc_batch_get(ctx), 1, &ds);
        return -3;
    } else if (waitResult != VK_SUCCESS) {
        fprintf(stderr, "VK: wait failed %d\n", (int)waitResult);
    }
    if (vk_timed) {
        uint64_t ts[3] = {0, 0, 0};
        const uint32_t qfirst = vk_bub ? 0u : 1u;      /* slot 0 only exists in bubble mode */
        const uint32_t qcount = vk_bub ? 3u : 2u;
        if (vkGetQueryPoolResults(ctx->device, ctx->ts_pool, qfirst, qcount,
                                 sizeof(uint64_t) * qcount, ts + qfirst,
                                 sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            const double dev_ms = (double)(ts[2] - ts[1]) * (double)ctx->ts_period_ns / 1e6;
            const double setup_ms = vk_bub
                ? (double)(ts[1] - ts[0]) * (double)ctx->ts_period_ns / 1e6 : 0.0;
            if (shader_id >= 0 && shader_id < VKPROF_MAX) {
                vkprof_gpu_ms[shader_id] += dev_ms;
                vkprof_setup_ms[shader_id] += setup_ms;
                vkprof_n[shader_id]++;
                if (vkprof_prev_valid && ts[1] >= vkprof_prev_end) {
                    vkprof_gap_ms[shader_id] += (double)(ts[1] - vkprof_prev_end) *
                                                (double)ctx->ts_period_ns / 1e6;
                    vkprof_gap_n[shader_id]++;
                }
            }
            static int vkprof_reg = 0;
            vkdev_for_report = ctx->device;
            vkprof_ts_period_ns = (double)ctx->ts_period_ns;
            if (!vkprof_reg) { vkprof_reg = 1; atexit(wubumm_vk_prof_report); }
            vkprof_wall_ms += (dp_t4 - dp_t0);
            vkprof_prev_end = ts[2];
            vkprof_prev_valid = 1;
            vkprof_copy_drain(ctx);
            if (getenv("H3_VK_TIME_VERBOSE"))
                fprintf(stderr, "VK_TIME shader=%d grid=%ux%ux%u %.3f ms\n", shader_id, gx, gy, gz,
                        dev_ms);
        }
    }
    vkDestroyFence(ctx->device, fence, NULL);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    vkFreeDescriptorSets(ctx->device , desc_batch_get(ctx), 1, &ds);
    dp_clean_ms += up_now_ms() - dp_t4;
    hg_last_end = up_now_ms();

    return 0;
}

const char *wubumm_vk_device_name(wubumm_vk_ctx_t *ctx) {
    return ctx ? ctx->device_name : "none";
}

void wubumm_vk_wait(wubumm_vk_ctx_t *ctx) {
    if (ctx && ctx->device) vkDeviceWaitIdle(ctx->device);
}
void wubumm_vk_queue_wait(wubumm_vk_ctx_t *ctx) {
    if (g_rec) wubumm_vk_record_flush(ctx);
    if (ctx && ctx->queue) vkQueueWaitIdle(ctx->queue);
}

void wubumm_vk_reset_pool(wubumm_vk_ctx_t *ctx) {
    if (ctx && ctx->device && ctx->cmd_pool) {
        vkDeviceWaitIdle(ctx->device);
        vkResetCommandPool(ctx->device, ctx->cmd_pool, 0);
    }
}

void wubumm_vk_reset_pool_no_wait(wubumm_vk_ctx_t *ctx) {
    if (ctx && ctx->device && ctx->cmd_pool) {
        vkResetCommandPool(ctx->device, ctx->cmd_pool, 0);
    }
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
/* Persistent arena pool moved to src/wubumm_vk_arena.c (2026-11-29, module 8 of the split plan). */
/* ============================================================ */

/* ============================================================ */
/* Batched dispatch recorder — one command buffer, one submit. */
/* ============================================================ */

struct wubumm_vk_batch {
    wubumm_vk_ctx_t *ctx;
    VkCommandBuffer cmd;
    int n, cap;
    int *shader_id;
    int *n_buffers;
    uint32_t (*push)[PUSH_CONST_SIZE];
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
    cai.commandPool = work_pool_get(ctx); cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(ctx->device, &cai, &b->cmd) != VK_SUCCESS) { wubumm_vk_batch_abort(b); return NULL; }
    VkCommandBufferBeginInfo cbi = {0};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(b->cmd, &cbi);
    /* Initial barrier: make prior uploads/transfers visible to first shader. */
    VkMemoryBarrier mb0 = {0};
    mb0.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb0.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    mb0.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(b->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb0, 0, NULL, 0, NULL);
    return b;
}

void wubumm_vk_batch_add(wubumm_vk_batch_t *b, int shader_id,
                         wubumm_vk_buf_t **buffers, int n_buffers,
                         const uint32_t *push_constants, uint32_t push_count,
                         uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!b) return;
    if (b->n >= b->cap) {
        /* Grow instead of silently dropping dispatches. The old fixed cap=512 return
           truncated chunked VAE attention (611 dispatches/session) at head ~26 with no
           log line: PV writes stopped mid-oh and the final repack never recorded, so
           attention output read back all-zero while timings looked healthy. */
        int ncap = b->cap ? b->cap * 2 : 512;
        void *p;
        p = realloc(b->shader_id, sizeof(int) * ncap);          if (!p) { fprintf(stderr, "BATCH: grow FAIL at n=%d cap=%d\n", b->n, b->cap); return; } b->shader_id = p;
        p = realloc(b->n_buffers, sizeof(int) * ncap);          if (!p) { fprintf(stderr, "BATCH: grow FAIL at n=%d cap=%d\n", b->n, b->cap); return; } b->n_buffers = p;
        p = realloc(b->push, sizeof(uint32_t[PUSH_CONST_SIZE]) * ncap);      if (!p) { fprintf(stderr, "BATCH: grow FAIL at n=%d cap=%d\n", b->n, b->cap); return; } b->push = p;
        p = realloc(b->gx, sizeof(uint32_t) * ncap);            if (!p) { fprintf(stderr, "BATCH: grow FAIL at n=%d cap=%d\n", b->n, b->cap); return; } b->gx = p;
        p = realloc(b->gy, sizeof(uint32_t) * ncap);            if (!p) { fprintf(stderr, "BATCH: grow FAIL at n=%d cap=%d\n", b->n, b->cap); return; } b->gy = p;
        p = realloc(b->gz, sizeof(uint32_t) * ncap);            if (!p) { fprintf(stderr, "BATCH: grow FAIL at n=%d cap=%d\n", b->n, b->cap); return; } b->gz = p;
        p = realloc(b->ds_list, sizeof(VkDescriptorSet) * ncap); if (!p) { fprintf(stderr, "BATCH: grow FAIL at n=%d cap=%d\n", b->n, b->cap); return; } b->ds_list = p;
        b->cap = ncap;
    }
    if (push_count > PUSH_CONST_SIZE) {
        fprintf(stderr, "BATCH: push_count %u exceeds batch push capacity %d words (shader %d)\n", push_count, PUSH_CONST_SIZE, shader_id);
        return;
    }
    wubumm_vk_ctx_t *ctx = b->ctx;
    int id = b->n;
    uint32_t num_bufs = ctx->shaders[shader_id].num_buffers;
    (void)n_buffers;

    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = desc_batch_get(ctx);   /* use the large batch pool */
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
    static int desc_dump_n = 0;
    const int desc_dump_on = getenv("H3_DUMP_DESC") != NULL;
    for (uint32_t i = 0; i < num_bufs; i++) {
        bi[i].buffer = buffers[i]->buffer;
        bi[i].offset = buffers[i]->offset;
        bi[i].range  = (buffers[i]->size > buffers[i]->offset)
                     ? buffers[i]->size - buffers[i]->offset
                     : buffers[i]->size;
        /* Dump what the GPU is actually handed. Every previous theory in this arc was about what
         * the code INTENDS to compute; this prints the resolved descriptor at submit time, so a
         * base applied twice (descriptor + push constant) becomes visible instead of inferred. */
        if (desc_dump_on && desc_dump_n < 400) {
            fprintf(stderr, "DESC d=%d b=%u shader=%d %llx off=%llu range=%llu pc=[%u %u %u %u]\n",
                    desc_dump_n, i, shader_id,
                    (unsigned long long)(uintptr_t)bi[i].buffer,
                    (unsigned long long)bi[i].offset, (unsigned long long)bi[i].range,
                    push_count > 0 ? push_constants[0] : 0u, push_count > 1 ? push_constants[1] : 0u,
                    push_count > 2 ? push_constants[2] : 0u, push_count > 3 ? push_constants[3] : 0u);
        }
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
    /* Strong barrier: flush ALL GPU caches (Turing L2 needs this for coherency) */
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    /* dst must include SHADER_WRITE: a pass that WRITES a buffer another pass also wrote is a
     * write-after-write hazard, which a READ-only destination mask does not order. That is the shape of
     * this pipeline (score -> softmax -> PV all write overlapping scratch), and the reason the batched path
     * has been documented as racy (maxdiff 57 vs 6e-5 per dispatch) since before the attention work. */
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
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
    /* Final barrier: compute writes visible to host readback / next transfer. */
    VkMemoryBarrier mbf = {0};
    mbf.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mbf.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mbf.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(b->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mbf, 0, NULL, 0, NULL);
    vkEndCommandBuffer(b->cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &b->cmd;
    VkFence fence;
    VkFenceCreateInfo fi = {0}; fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device, &fi, NULL, &fence) != VK_SUCCESS) return -1;
    if (submit_locked(ctx->queue, 1, &si, fence) != VK_SUCCESS) {
        vkDestroyFence(ctx->device, fence, NULL); return -2;
    }
    vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, 300000000000ULL);
    vkDestroyFence(ctx->device, fence, NULL);
    for (int i = 0; i < b->n; i++)
        vkFreeDescriptorSets(ctx->device , desc_batch_get(ctx), 1, &b->ds_list[i]);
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
