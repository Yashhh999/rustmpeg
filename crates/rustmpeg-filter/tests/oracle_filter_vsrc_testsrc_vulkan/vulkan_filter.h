/*
 * Minimal stub of libavfilter/vulkan_filter.h + the libavutil/vulkan.h type
 * subset used by libavfilter/vsrc_testsrc_vulkan.c, for the clean-room Rust
 * port's C oracle harness.
 *
 * The reference FFmpeg 9.1 build tree (/home/vscode/ffmpeg9) is configured
 * with CONFIG_VULKAN=0 (no --enable-vulkan), so libavfilter/vulkan_filter.c
 * and libavutil/vulkan.c are not compiled and the Vulkan headers are not
 * installed.  This header provides:
 *   - the Vk* type/constant subset the filter source touches,
 *   - FFVulkanContext / FFVkExecPool / FFVulkanShader /
 *     FFVulkanDescriptorSet / FFVulkanDescriptorSetBinding /
 *     AVVulkanDeviceQueueFamily with the C field names (driver state
 *     omitted — there is no Vulkan device),
 *   - the RET() macro and the ff_vk_* prototypes.
 * The ff_vk_* functions are implemented in harness.c as CPU-side recording
 * stubs (the GPU work is not observable on the CPU).  ff_vk_set_perm is
 * copied verbatim from libavutil/vulkan.c into harness.c (pure CPU).
 */
#ifndef AVFILTER_VULKAN_FILTER_H
#define AVFILTER_VULKAN_FILTER_H

#include <stddef.h>
#include <stdint.h>

#include "libavutil/avutil.h"
#include "libavutil/buffer.h"
#include "libavutil/frame.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/pixfmt.h"

/* ---- Vk type subset (opaque handles are uint64_t like 64-bit C) ---- */
typedef int32_t  VkResult;
typedef int32_t  VkStructureType;
typedef int32_t  VkDescriptorType;
typedef int32_t  VkPipelineBindPoint;
typedef int32_t  VkImageLayout;
typedef int32_t  VkFormat;
typedef uint32_t VkShaderStageFlags;
typedef uint32_t VkPipelineStageFlags;
typedef uint32_t VkQueueFlagBits;
typedef uint32_t VkQueueFlags;
typedef uint32_t VkVideoCodecOperationFlagBitsKHR;
typedef uint32_t VkMemoryPropertyFlagBits;
typedef uint32_t VkDeviceQueueCreateFlags;
typedef uint32_t VkImageUsageFlagBits;
typedef uint64_t VkSampler;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkCommandPool;
typedef uint64_t VkCommandBuffer;
typedef uint64_t VkQueue;
typedef uint64_t VkDevice;
typedef uint64_t VkPipeline;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPhysicalDevice;
typedef uint64_t VkInstance;
typedef uint64_t VkDeviceSize;
typedef uint64_t VkDeviceAddress;

#define VK_NULL_HANDLE 0ULL
#define VK_SUCCESS 0
#define VK_ERROR_INITIALIZATION_FAILED (-3)

#define VK_QUEUE_COMPUTE_BIT 0x00000002U
#define VK_QUEUE_VIDEO_DECODE_BIT_KHR 0x00000010U
#define VK_QUEUE_VIDEO_ENCODE_BIT_KHR 0x00000020U

#define VK_SHADER_STAGE_COMPUTE_BIT 0x00000020U

#define VK_DESCRIPTOR_TYPE_STORAGE_IMAGE 3

#define VK_PIPELINE_BIND_POINT_COMPUTE 5

#define VK_IMAGE_TILING_LINEAR 0
#define VK_IMAGE_TILING_OPTIMAL 1

#define VK_FORMAT_UNDEFINED 0

#define VK_IMAGE_USAGE_SAMPLED_BIT 0x00000010U
#define VK_IMAGE_USAGE_STORAGE_BIT 0x00000080U

#define VK_STRUCTURE_TYPE_PUSH_CONSTANT_RANGE 0
#define VK_STRUCTURE_TYPE_SPECIALIZATION_INFO 0
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING 0

#define FF_VK_MAX_DESCRIPTOR_SETS 4
#define FF_VK_MAX_DESCRIPTOR_BINDINGS 16
#define FF_VK_MAX_DESCRIPTOR_TYPES 16
#define FF_VK_MAX_PUSH_CONSTS 4
#define FF_VK_MAX_SHADERS 16

/* Default number of in-flight execution contexts per pool */
#define FF_VK_DEFAULT_EXEC_CONTEXTS 4

typedef struct VkPushConstantRange {
    VkShaderStageFlags stageFlags;
    uint32_t offset;
    uint32_t size;
} VkPushConstantRange;

typedef struct VkSpecializationMapEntry {
    uint32_t constantID;
    uint32_t offset;
    size_t size;
} VkSpecializationMapEntry;

typedef struct VkSpecializationInfo {
    uint32_t mapEntryCount;
    const VkSpecializationMapEntry *pMapEntries;
    const void *pData;
} VkSpecializationInfo;

typedef struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    VkDescriptorType descriptorType;
    uint32_t descriptorCount;
    VkShaderStageFlags stageFlags;
    const VkSampler *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct VkDescriptorPoolSize {
    VkDescriptorType type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    VkStructureType sType;
    const void *pNext;
    uint32_t requiredSubgroupSize;
} VkPipelineShaderStageRequiredSubgroupSizeCreateInfo;

/* ---- libavutil/vulkan.h struct subset ---- */

typedef struct FFVulkanDescriptorSetBinding {
    const char *name;
    VkDescriptorType type;
    const char *mem_layout;
    const char *mem_quali;
    const char *buf_content;
    uint32_t dimensions;
    uint32_t elems;
    VkShaderStageFlags stages;
    uint32_t buf_elems;
    VkSampler samplers[4];
} FFVulkanDescriptorSetBinding;

typedef struct FFVulkanDescriptorSet {
    VkDescriptorSetLayoutBinding binding[FF_VK_MAX_DESCRIPTOR_BINDINGS];
    VkDeviceSize binding_offset[FF_VK_MAX_DESCRIPTOR_BINDINGS];
    int nb_bindings;
    int singular;
} FFVulkanDescriptorSet;

typedef struct FFVulkanShader {
    const char *name;
    int precompiled;
    VkSpecializationInfo *specialization_info;
    uint32_t lg_size[3];
    VkPipelineStageFlags stage;
    VkPipelineBindPoint bind_point;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_info;
    VkPipeline pipeline;
    VkPipelineLayout pipeline_layout;
    VkPushConstantRange push_consts[FF_VK_MAX_PUSH_CONSTS];
    int push_consts_num;
    FFVulkanDescriptorSet desc_set[FF_VK_MAX_DESCRIPTOR_SETS];
    int nb_descriptor_sets;
    VkDescriptorSetLayout desc_layout[FF_VK_MAX_DESCRIPTOR_SETS];
    int use_push;
    VkDescriptorPoolSize desc_pool_size[FF_VK_MAX_DESCRIPTOR_TYPES];
    int nb_desc_pool_size;
} FFVulkanShader;

typedef struct FFVkExecPool {
    void *contexts;
    uint64_t idx;
    void *cmd_buf_pools;
    void *cmd_bufs;
    int pool_size;
    void *reg_shd;
    int nb_reg_shd;
} FFVkExecPool;

typedef struct AVVulkanDeviceQueueFamily {
    int idx;
    int num;
    VkQueueFlagBits flags;
    VkVideoCodecOperationFlagBitsKHR video_caps;
} AVVulkanDeviceQueueFamily;

typedef struct FFVulkanContext {
    const AVClass *class;
    void *log_parent;
    /* Driver state (vkfn, props, device, queues, ...) omitted: the harness
     * has no Vulkan device.  Only the fields vsrc_testsrc_vulkan.c and the
     * recording stubs touch are modelled. */
    AVBufferRef *input_frames_ref;
    AVBufferRef *frames_ref;
    int output_width;
    int output_height;
    enum AVPixelFormat output_format;
} FFVulkanContext;

/* RET() from libavutil/vulkan.h */
#define RET(x)                                                                 \
    do {                                                                       \
        if ((err = (x)) < 0)                                                   \
            goto fail;                                                         \
    } while (0)

/* ---- libavfilter/vulkan_filter.h prototypes ---- */
int ff_vk_filter_init(AVFilterContext *avctx);
int ff_vk_filter_init_context(AVFilterContext *avctx, FFVulkanContext *s,
                              AVBufferRef *frames_ref,
                              int width, int height, enum AVPixelFormat sw_format);
int ff_vk_filter_process_simple(FFVulkanContext *vkctx, FFVkExecPool *e,
                                FFVulkanShader *shd, AVFrame *out_f, AVFrame *in_f,
                                VkSampler sampler, uint32_t wgc_z,
                                void *push_src, size_t push_size);

/* ---- libavutil/vulkan.c prototypes ---- */
AVVulkanDeviceQueueFamily *ff_vk_qf_find(FFVulkanContext *s,
                                         VkQueueFlagBits flags, int idx);
int ff_vk_exec_pool_init(FFVulkanContext *s, AVVulkanDeviceQueueFamily *qf,
                         FFVkExecPool *pool, int nb_contexts,
                         int nb_queries, uint32_t query_type, int query_64bit,
                         const void *query_create_pnext);
void ff_vk_exec_pool_free(FFVulkanContext *s, FFVkExecPool *pool);
int ff_vk_shader_load(FFVulkanShader *shd, VkShaderStageFlags stage,
                      const char *name, uint32_t lg_size[3], int precompiled);
int ff_vk_shader_link(FFVulkanContext *s, FFVulkanShader *shd,
                      const void *spv_data, uint32_t spv_len,
                      const char *entry_point);
int ff_vk_shader_add_push_const(FFVulkanShader *shd, int offset, int size,
                                VkShaderStageFlags stages);
void ff_vk_shader_add_descriptor_set(FFVulkanContext *s, FFVulkanShader *shd,
                                     const FFVulkanDescriptorSetBinding *desc,
                                     int nb, int set);
int ff_vk_shader_register_exec(FFVulkanContext *s, FFVkExecPool *pool,
                               FFVulkanShader *shd);
void ff_vk_shader_free(FFVulkanContext *s, FFVulkanShader *shd);
void ff_vk_set_perm(enum AVPixelFormat pix_fmt, int lut[4], int inv);
void ff_vk_uninit(FFVulkanContext *s);

#endif /* AVFILTER_VULKAN_FILTER_H */
