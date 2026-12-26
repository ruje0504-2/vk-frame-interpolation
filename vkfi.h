/* vk-frame-interpolation: GPU frame interpolation for Vulkan. MIT License.
 *
 * Per real frame the recorder copies the image into a history slot and
 * builds a five-level luma pyramid (1/2 .. 1/32) for it. When the frame
 * pairs with the previous one it estimates motion coarse to fine:
 *
 *   search  1/32 field: every displacement within +-192 output pixels and
 *           the last interval's vectors, 4x4 texel blocks
 *   refine  1/16 field: best of 12 propagated candidates, cross search,
 *           sub-texel fit
 *   refine  motion grid: the same from the 1/16 field through 1/8, 1/4 and
 *           1/2, then a whole-pixel snap on the full-resolution colours
 *   filter  motion grid: weighted vector median, confidence gate and a
 *           background/foreground vector pair per tile
 *
 * and synthesizes each intermediate image at full resolution with an
 * occlusion-aware warp. All passes are full-screen triangles on one ordered
 * graphics queue. Resources are made once by vkfi_create (or by the caller,
 * following INTEGRATION.md) and only borrowed while recording. */
#ifndef VKFI_H
#define VKFI_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

/* Pyramid levels, combined image sampler bindings shared by all passes and
 * the size of the single fragment push-constant block. */
enum { VKFI_LEVELS=5, VKFI_BINDINGS=6, VKFI_PUSH_BYTES=32 };
/* Intermediate formats. Vulkan 1.0 requires both to support sampling with
 * linear filtering and colour attachment use, so no format query is needed. */
#define VKFI_LUMA_FORMAT VK_FORMAT_R16_SFLOAT
#define VKFI_MOTION_FORMAT VK_FORMAT_R16G16B16A16_SFLOAT

typedef struct VkfiState {
    uint64_t last_us;
    uint32_t epoch,current,period_us,credit;
} VkfiState;

/* Level k of the pyramid is 1/2^(k+1) of the output, rounded like a mip chain. */
static inline VkExtent2D vkfi_level(VkExtent2D size,unsigned k) {
    VkExtent2D e={size.width/2+size.width%2,size.height/2+size.height%2};
    for(unsigned i=0;i<k;i++) {
        e.width=e.width>1?e.width/2:1;
        e.height=e.height>1?e.height/2:1;
    }
    return e;
}
/* Motion grid: 8 pixel tiles for modes 0 and 1, 16 pixel tiles for mode 2. */
static inline VkExtent2D vkfi_grid_for_mode(VkExtent2D size,unsigned mode) {
    return vkfi_level(size,mode>=2?3:2);
}
static inline VkExtent2D vkfi_grid(VkExtent2D size) {
    return vkfi_grid_for_mode(size,0);
}

/* Shader modules from the SPIR-V built by CMakeLists.txt. The FP32 and the
 * mixed-precision (VKFI_MIXED_PRECISION) builds can be mixed per stage. The
 * vertex stage draws a full-screen triangle from three vertices without
 * inputs, like test_fullscreen.vert. */
typedef struct VkfiShaders {
    VkShaderModule vertex,pyramid,search,refine,filter,midpoint;
} VkfiShaders;

typedef struct VkfiCreateInfo {
    VkPhysicalDevice physical;
    VkDevice device;
    VkExtent2D extent;          /* output size */
    VkFormat format;            /* output format, a UNORM or SRGB colour format */
    VkImageLayout final_layout; /* PRESENT_SRC_KHR, TRANSFER_SRC_OPTIMAL or COLOR_ATTACHMENT_OPTIMAL */
    unsigned mode;              /* 0 quality, 1 balanced, 2 performance */
    VkfiShaders shaders;
    const VkAllocationCallbacks *allocator;
    /* Optional fragment overrides, e.g. mixed precision. A missing module
     * or failed pipeline uses the corresponding default stage above. */
    const VkfiShaders *preferred_fragments;
} VkfiCreateInfo;

/* Everything the recorder reads. Slot s of a pair belongs to history[s]. */
typedef struct VkfiResources {
    VkExtent2D extent,grid;
    unsigned mode;
    VkImageLayout final_layout;
    bool srgb; /* compare 8-bit drift before sRGB decoding */
    /* pass: output format, initial and final COLOR_ATTACHMENT_OPTIMAL. The
     * caller makes one framebuffer per output image with it. luma_pass and
     * motion_pass: internal, UNDEFINED to SHADER_READ_ONLY_OPTIMAL. */
    VkRenderPass pass,luma_pass,motion_pass;
    VkPipelineLayout layout;
    VkPipeline pyramid,search,refine,filter,interpolate;
    /* coarsest: 1/32 field, coarse: 1/16 field, fine: refined motion grid,
     * motion: filtered motion grid per slot (also the next pair's start). */
    VkImage history[2],luma[2],coarsest,coarse,fine,motion[2];
    VkFramebuffer luma_targets[2][VKFI_LEVELS],coarsest_target,coarse_target,fine_target,motion_targets[2];
    VkDescriptorSet luma_sets[2][VKFI_LEVELS],search_sets[2],coarse_sets[2],refine_sets[2],filter_set,sets[2];
    /* Owned by vkfi_create and released by vkfi_destroy. */
    VkDevice device;
    const VkAllocationCallbacks *allocator;
    VkDeviceMemory memory;
    VkImageView views[19];
    VkSampler sampler;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool pool;
    unsigned preferred_mask; /* bits 0..4: pyramid, search, refine, filter, midpoint */
} VkfiResources;

static inline void vkfi_reset(VkfiState *s) { s->last_us=0; }

static inline bool vkfi_advance(VkfiState *s,uint32_t epoch,uint64_t now_us) {
    bool pair=s->last_us && s->epoch==epoch && now_us>s->last_us && now_us-s->last_us<=100000;
    s->last_us=now_us;
    s->epoch=epoch;
    s->current^=1;
    return pair;
}

/* Fractional cadence with bounded work and no catch-up after a cut.
 * The caller supplies the desired presentation rate and an optional real
 * frame cap. Small deviations about a fixed cap are scheduler jitter. */
static inline unsigned vkfi_schedule(VkfiState *s,uint32_t epoch,uint64_t now_us,
                                     uint32_t cap,uint32_t target) {
    uint64_t previous=s->last_us;
    if(!vkfi_advance(s,epoch,now_us)) {
        s->period_us=0;
        s->credit=500000;
        return 0;
    }
    if(!target)return 1; /* explicit fixed 2x */
    uint32_t dt=(uint32_t)(now_us-previous);
    uint32_t nominal=cap?1000000u/cap:0;
    if(!s->period_us)s->period_us=nominal?nominal:dt;
    s->period_us=(s->period_us*7u+dt+4u)/8u;
    uint32_t period=s->period_us;
    if(nominal && period>nominal*9/10 && period<nominal*11/10) {
        /* Use exact integer ratios for stable caps like 30 -> 60. */
        period=nominal;
    }
    uint64_t units=nominal && period==nominal ? (uint64_t)target*1000000/cap :
                   (uint64_t)target*period;
    if(units<=1000000)return 0;
    if(units>=3000000)return 2;
    s->credit+=(uint32_t)units-1000000;
    unsigned inserts=s->credit/1000000;
    s->credit%=1000000;
    return inserts;
}

/* Microseconds to hold the next present so that no two images of one
 * stream share a refresh of a display running at hz. last_us is the time of
 * the previous present, 0 when there is none. A late caller gets 0 and
 * owes nothing afterwards. Queues that already block on every vertical
 * blank do not need it. */
static inline uint64_t vkfi_present_delay(uint64_t last_us,uint64_t now_us,uint32_t hz) {
    if(!last_us || !hz || now_us<last_us)return 0;
    const uint64_t interval=1000000u/hz,spent=now_us-last_us;
    return spent<interval?interval-spent:0;
}

static inline VkImageMemoryBarrier vkfi_edge(VkImage image,VkImageLayout from,VkImageLayout to,
        VkAccessFlags writes,VkAccessFlags access) {
    return (VkImageMemoryBarrier){.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask=writes,.dstAccessMask=access,.oldLayout=from,.newLayout=to,
        .srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
        .image=image,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
}

static inline void vkfi_copy(VkCommandBuffer cmd,VkExtent2D size,VkImage src,VkImage dst) {
    const VkImageSubresourceLayers layer={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
    const VkImageCopy copy={.srcSubresource=layer,.dstSubresource=layer,.extent={size.width,size.height,1}};
    vkCmdCopyImage(cmd,src,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,dst,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&copy);
}

/* One full-screen pass. Push constants: vec2 target size, vec2 output size,
 * float phase, float mode, float first, float last (pyramid: first is 1 for
 * the RGB source; refine: the coarsest and finest pyramid levels used;
 * synthesis: first is 1 for an sRGB output). */
static inline void vkfi_pass(const VkfiResources *r,VkCommandBuffer cmd,VkRenderPass pass,VkPipeline pipeline,
        VkFramebuffer target,VkExtent2D size,VkDescriptorSet set,float phase,float first,float last) {
    const VkRenderPassBeginInfo begin={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass=pass,.framebuffer=target,.renderArea={{0,0},size}};
    vkCmdBeginRenderPass(cmd,&begin,VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);
    const VkViewport viewport={0,0,(float)size.width,(float)size.height,0,1};
    const VkRect2D scissor={{0,0},size};
    vkCmdSetViewport(cmd,0,1,&viewport);
    vkCmdSetScissor(cmd,0,1,&scissor);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,r->layout,0,1,&set,0,NULL);
    const float params[8]={(float)size.width,(float)size.height,(float)r->extent.width,(float)r->extent.height,
                           phase,(float)r->mode,first,last};
    _Static_assert(sizeof(params)==VKFI_PUSH_BYTES,"push constant block");
    vkCmdPushConstants(cmd,r->layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,VKFI_PUSH_BYTES,params);
    vkCmdDraw(cmd,3,1,0,0);
    vkCmdEndRenderPass(cmd);
}

static inline void vkfi_synthesize(const VkfiState *s,const VkfiResources *r,VkCommandBuffer cmd,
                                    VkImage output,VkFramebuffer target,float phase) {
    vkfi_pass(r,cmd,r->pass,r->interpolate,target,r->extent,r->sets[s->current],phase,r->srgb?1.f:0.f,0.f);
    bool readback=r->final_layout==VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkImageMemoryBarrier b=vkfi_edge(output,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,r->final_layout,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,readback?VK_ACCESS_TRANSFER_READ_BIT:0);
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        readback?VK_PIPELINE_STAGE_TRANSFER_BIT:VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,0,0,NULL,0,NULL,1,&b);
}

/* Called once for a three-image interval, on the next acquired image.
 * The motion field and both real endpoints remain immutable. */
static inline void vkfi_second(const VkfiState *s,const VkfiResources *r,VkCommandBuffer cmd,
                               VkImage output,VkFramebuffer target) {
    VkImageMemoryBarrier b=vkfi_edge(output,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        0,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|
        VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,0,0,NULL,0,NULL,1,&b);
    vkfi_synthesize(s,r,cmd,output,target,2.f/3.f);
}

/* Record on one ordered graphics queue outside a render pass. The return
 * value counts intermediate images. The first one is in output. When 2,
 * record vkfi_second before the final vkfi_restore. When 0, present as-is. */
static inline unsigned vkfi_capture_rate(VkfiState *s,const VkfiResources *r,VkCommandBuffer cmd,
        VkImage output,VkFramebuffer target,uint32_t epoch,uint64_t now_us,uint32_t cap,uint32_t hz) {
    const unsigned pair=vkfi_schedule(s,epoch,now_us,cap,hz);
    const unsigned slot=s->current;
    const VkImage image=r->history[slot];
    const VkImageLayout color=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    const VkImageLayout read=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkImageLayout src=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkImageLayout dst=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    const VkPipelineStageFlags graphics=VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    const VkPipelineStageFlags transfer=VK_PIPELINE_STAGE_TRANSFER_BIT;
    const VkAccessFlags final_access=r->final_layout==src?VK_ACCESS_TRANSFER_READ_BIT:0;
    /* Discard the oldest history only after earlier fragment and copy reads. */
    VkImageMemoryBarrier edges[2];
    edges[0]=vkfi_edge(output,r->final_layout,src,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|
                       VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
    edges[1]=vkfi_edge(image,VK_IMAGE_LAYOUT_UNDEFINED,dst,0,VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdPipelineBarrier(cmd,graphics|transfer,transfer,0,0,NULL,0,NULL,2,edges);
    vkfi_copy(cmd,r->extent,output,image);

    edges[0]=vkfi_edge(image,dst,read,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
    edges[1]=vkfi_edge(output,src,pair?color:r->final_layout,0,pair?VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT:final_access);
    vkCmdPipelineBarrier(cmd,graphics|transfer,graphics|transfer,0,0,NULL,0,NULL,2,edges);

    /* The pyramid of every real frame is kept for the next pair. The
     * internal render passes order themselves against earlier reads and
     * make their result visible to later fragment reads. */
    for(unsigned k=0;k<VKFI_LEVELS;k++)
        vkfi_pass(r,cmd,r->luma_pass,r->pyramid,r->luma_targets[slot][k],vkfi_level(r->extent,k),
                  r->luma_sets[slot][k],0.f,k?0.f:1.f,0.f);
    if(!pair) {
        /* No previous vectors for the next pair to start from. */
        const VkClearColorValue zero={{0,0,0,0}};
        const VkImageSubresourceRange range={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
        // Consecutive unpaired captures can overwrite an earlier clear
        // without any intervening shader read of this slot.
        edges[0]=vkfi_edge(r->motion[slot],VK_IMAGE_LAYOUT_UNDEFINED,dst,
                           VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdPipelineBarrier(cmd,graphics|transfer,transfer,0,0,NULL,0,NULL,1,edges);
        vkCmdClearColorImage(cmd,r->motion[slot],dst,&zero,1,&range);
        edges[0]=vkfi_edge(r->motion[slot],dst,read,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
        vkCmdPipelineBarrier(cmd,transfer,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,NULL,0,NULL,1,edges);
        return 0;
    }
    const VkRenderPass mp=r->motion_pass;
    vkfi_pass(r,cmd,mp,r->search,r->coarsest_target,vkfi_level(r->extent,4),r->search_sets[slot],0.f,0.f,0.f);
    vkfi_pass(r,cmd,mp,r->refine,r->coarse_target,vkfi_level(r->extent,3),r->coarse_sets[slot],0.f,3.f,3.f);
    vkfi_pass(r,cmd,mp,r->refine,r->fine_target,r->grid,r->refine_sets[slot],0.f,2.f,0.f);
    vkfi_pass(r,cmd,mp,r->filter,r->motion_targets[slot],r->grid,r->filter_set,0.f,0.f,0.f);
    vkfi_synthesize(s,r,cmd,output,target,1.f/(float)(1+pair));
    return pair;
}

static inline bool vkfi_capture(VkfiState *s,const VkfiResources *r,VkCommandBuffer cmd,
        VkImage output,VkFramebuffer target,uint32_t epoch,uint64_t now_us) {
    return vkfi_capture_rate(s,r,cmd,output,target,epoch,now_us,0,0)!=0;
}

static inline void vkfi_restore(const VkfiState *s,const VkfiResources *r,VkCommandBuffer cmd,VkImage output) {
    const VkImage image=r->history[s->current];
    const VkImageLayout read=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkImageLayout src=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkImageLayout dst=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    const VkPipelineStageFlags transfer=VK_PIPELINE_STAGE_TRANSFER_BIT;
    const VkPipelineStageFlags fragment=VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    VkImageMemoryBarrier edges[2];
    edges[0]=vkfi_edge(image,read,src,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
    edges[1]=vkfi_edge(output,VK_IMAGE_LAYOUT_UNDEFINED,dst,0,VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdPipelineBarrier(cmd,fragment|transfer,transfer,0,0,NULL,0,NULL,2,edges);
    vkfi_copy(cmd,r->extent,image,output);
    edges[0]=vkfi_edge(image,src,read,0,VK_ACCESS_SHADER_READ_BIT);
    edges[1]=vkfi_edge(output,dst,r->final_layout,VK_ACCESS_TRANSFER_WRITE_BIT,
                       r->final_layout==src?VK_ACCESS_TRANSFER_READ_BIT:0);
    vkCmdPipelineBarrier(cmd,transfer,fragment|transfer,0,0,NULL,0,NULL,2,edges);
}

/* ---- Optional resource builder ---------------------------------------- */

static inline void vkfi_destroy(VkfiResources *r) {
    const VkDevice d=r->device;
    const VkAllocationCallbacks *a=r->allocator;
    if(!d)return;
    VkPipeline pipelines[5]={r->pyramid,r->search,r->refine,r->filter,r->interpolate};
    for(unsigned i=0;i<5;i++)vkDestroyPipeline(d,pipelines[i],a);
    vkDestroyPipelineLayout(d,r->layout,a);
    vkDestroyDescriptorPool(d,r->pool,a);
    vkDestroyDescriptorSetLayout(d,r->set_layout,a);
    vkDestroySampler(d,r->sampler,a);
    for(unsigned s=0;s<2;s++) {
        for(unsigned k=0;k<VKFI_LEVELS;k++)vkDestroyFramebuffer(d,r->luma_targets[s][k],a);
        vkDestroyFramebuffer(d,r->motion_targets[s],a);
    }
    vkDestroyFramebuffer(d,r->coarsest_target,a);
    vkDestroyFramebuffer(d,r->coarse_target,a);
    vkDestroyFramebuffer(d,r->fine_target,a);
    for(unsigned i=0;i<sizeof(r->views)/sizeof(*r->views);i++)vkDestroyImageView(d,r->views[i],a);
    VkImage images[9]={r->history[0],r->history[1],r->luma[0],r->luma[1],r->coarsest,r->coarse,r->fine,
                       r->motion[0],r->motion[1]};
    for(unsigned i=0;i<9;i++)vkDestroyImage(d,images[i],a);
    vkFreeMemory(d,r->memory,a);
    VkRenderPass passes[3]={r->pass,r->luma_pass,r->motion_pass};
    for(unsigned i=0;i<3;i++)vkDestroyRenderPass(d,passes[i],a);
    memset(r,0,sizeof(*r));
}

static inline VkResult vkfi__render_pass(const VkfiResources *r,VkFormat format,bool internal,VkRenderPass *out) {
    const VkAttachmentDescription attachment={.format=format,.samples=VK_SAMPLE_COUNT_1_BIT,
        .loadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE,.storeOp=VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE,.stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout=internal?VK_IMAGE_LAYOUT_UNDEFINED:VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .finalLayout=internal?VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference reference={0,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription subpass={.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount=1,.pColorAttachments=&reference};
    /* Internal targets: wait for earlier reads, writes and clears of the same
     * image, and publish the result to later fragment reads. */
    const VkSubpassDependency dependencies[2]={
        {VK_SUBPASS_EXTERNAL,0,
         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,0},
        {0,VK_SUBPASS_EXTERNAL,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,0}};
    const VkRenderPassCreateInfo info={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,.attachmentCount=1,
        .pAttachments=&attachment,.subpassCount=1,.pSubpasses=&subpass,
        .dependencyCount=internal?2u:0u,.pDependencies=dependencies};
    return vkCreateRenderPass(r->device,&info,r->allocator,out);
}

static inline VkResult vkfi__pipeline(const VkfiResources *r,VkShaderModule vertex,VkShaderModule fragment,
                                      VkRenderPass pass,VkPipeline *out) {
    const VkPipelineShaderStageCreateInfo stages[2]={
        {.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_VERTEX_BIT,.module=vertex,.pName="main"},
        {.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_FRAGMENT_BIT,.module=fragment,.pName="main"}};
    const VkPipelineVertexInputStateCreateInfo input={.sType=VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo assembly={.sType=VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    const VkPipelineViewportStateCreateInfo view={.sType=VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount=1,.scissorCount=1};
    const VkPipelineRasterizationStateCreateInfo raster={.sType=VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode=VK_POLYGON_MODE_FILL,.cullMode=VK_CULL_MODE_NONE,.lineWidth=1};
    const VkPipelineMultisampleStateCreateInfo samples={.sType=VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples=VK_SAMPLE_COUNT_1_BIT};
    const VkPipelineColorBlendAttachmentState attachment={.colorWriteMask=0xf};
    const VkPipelineColorBlendStateCreateInfo blend={.sType=VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount=1,.pAttachments=&attachment};
    const VkDynamicState states[2]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic={.sType=VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount=2,.pDynamicStates=states};
    const VkGraphicsPipelineCreateInfo info={.sType=VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,.stageCount=2,
        .pStages=stages,.pVertexInputState=&input,.pInputAssemblyState=&assembly,.pViewportState=&view,
        .pRasterizationState=&raster,.pMultisampleState=&samples,.pColorBlendState=&blend,
        .pDynamicState=&dynamic,.layout=r->layout,.renderPass=pass};
    return vkCreateGraphicsPipelines(r->device,VK_NULL_HANDLE,1,&info,r->allocator,out);
}

/* Creates every image, view, render pass, framebuffer, descriptor and
 * pipeline in one device-local allocation. On failure everything made so
 * far is released and r is zeroed. A mode change needs a new set. */
static inline VkResult vkfi_create(const VkfiCreateInfo *info,VkfiResources *r) {
#define VKFI__TRY(x) do { if((result=(x))!=VK_SUCCESS) { vkfi_destroy(r); return result; } } while(0)
    VkResult result;
    memset(r,0,sizeof(*r));
    // Five mip levels require at least 16 texels on one luma axis.
    if(!info->extent.width || !info->extent.height ||
       (info->extent.width<31 && info->extent.height<31))return VK_ERROR_INITIALIZATION_FAILED;
    r->device=info->device;
    r->allocator=info->allocator;
    r->extent=info->extent;
    r->mode=info->mode>2?2:info->mode;
    r->grid=vkfi_grid_for_mode(info->extent,r->mode);
    r->final_layout=info->final_layout;
    r->srgb=info->format==VK_FORMAT_R8G8B8A8_SRGB || info->format==VK_FORMAT_B8G8R8A8_SRGB ||
            info->format==VK_FORMAT_A8B8G8R8_SRGB_PACK32 || info->format==VK_FORMAT_R8G8B8_SRGB ||
            info->format==VK_FORMAT_B8G8R8_SRGB;
    const VkDevice d=info->device;
    const VkAllocationCallbacks *a=info->allocator;

    /* Images: two histories, two luma pyramids, two motion fields, then the
     * 1/32, 1/16 and refined fields. Internal fields allow transfer reads for
     * inspection tools. */
    typedef struct { VkImage *image; VkFormat format; VkExtent2D size; uint32_t levels; VkImageUsageFlags usage; } Plan;
    Plan plan[9];
    const VkImageUsageFlags sampled=VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags target=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|sampled;
    for(unsigned s=0;s<2;s++) {
        plan[s]=(Plan){&r->history[s],info->format,info->extent,1,
            sampled|VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT};
        plan[2+s]=(Plan){&r->luma[s],VKFI_LUMA_FORMAT,vkfi_level(info->extent,0),VKFI_LEVELS,target};
        plan[6+s]=(Plan){&r->motion[s],VKFI_MOTION_FORMAT,r->grid,1,
            target|VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    }
    const VkImageUsageFlags field=target|VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    plan[4]=(Plan){&r->coarse,VKFI_MOTION_FORMAT,vkfi_level(info->extent,3),1,field};
    plan[5]=(Plan){&r->fine,VKFI_MOTION_FORMAT,r->grid,1,field};
    plan[8]=(Plan){&r->coarsest,VKFI_MOTION_FORMAT,vkfi_level(info->extent,4),1,field};
    VkDeviceSize offsets[9],total=0;
    uint32_t types=~0u;
    for(unsigned i=0;i<9;i++) {
        const VkImageCreateInfo ii={.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,
            .format=plan[i].format,.extent={plan[i].size.width,plan[i].size.height,1},.mipLevels=plan[i].levels,
            .arrayLayers=1,.samples=VK_SAMPLE_COUNT_1_BIT,.tiling=VK_IMAGE_TILING_OPTIMAL,.usage=plan[i].usage};
        VKFI__TRY(vkCreateImage(d,&ii,a,plan[i].image));
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(d,*plan[i].image,&req);
        total=(total+req.alignment-1)/req.alignment*req.alignment;
        offsets[i]=total;
        total+=req.size;
        types&=req.memoryTypeBits;
    }
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(info->physical,&memory);
    uint32_t type=UINT32_MAX;
    for(uint32_t i=0;i<memory.memoryTypeCount && type==UINT32_MAX;i++)
        if((types&(1u<<i)) && (memory.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))type=i;
    for(uint32_t i=0;i<memory.memoryTypeCount && type==UINT32_MAX;i++)
        if(types&(1u<<i))type=i;
    if(type==UINT32_MAX) { vkfi_destroy(r); return VK_ERROR_FEATURE_NOT_PRESENT; }
    const VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=total,.memoryTypeIndex=type};
    VKFI__TRY(vkAllocateMemory(d,&ai,a,&r->memory));
    for(unsigned i=0;i<9;i++)VKFI__TRY(vkBindImageMemory(d,*plan[i].image,r->memory,offsets[i]));

    /* Views: 0-1 history, 2-3 whole pyramids, 4-13 single pyramid levels
     * (slot-major), 14 coarse, 15 fine, 16-17 motion, 18 coarsest. */
    enum { LEVEL_VIEWS=2*VKFI_LEVELS };
    VkImageView *v=r->views;
    for(unsigned i=0;i<19;i++) {
        const bool single=i>=4 && i<4+LEVEL_VIEWS;
        const unsigned p=i<4?i:single?2+(i-4)/VKFI_LEVELS:i-LEVEL_VIEWS;
        const VkImageViewCreateInfo vi={.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=*plan[p].image,
            .viewType=VK_IMAGE_VIEW_TYPE_2D,.format=plan[p].format,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,
            single?(i-4)%VKFI_LEVELS:0,single?1:plan[p].levels,0,1}};
        VKFI__TRY(vkCreateImageView(d,&vi,a,&v[i]));
    }
    VkImageView *history=v,*pyramid=v+2,*level=v+4,coarse=v[14],fine=v[15],*motion=v+16,coarsest=v[18];

    VKFI__TRY(vkfi__render_pass(r,info->format,false,&r->pass));
    VKFI__TRY(vkfi__render_pass(r,VKFI_LUMA_FORMAT,true,&r->luma_pass));
    VKFI__TRY(vkfi__render_pass(r,VKFI_MOTION_FORMAT,true,&r->motion_pass));
    typedef struct { VkFramebuffer *fb; VkRenderPass pass; VkImageView view; VkExtent2D size; } Target;
    enum { TARGETS=LEVEL_VIEWS+5 };
    Target fbs[TARGETS];
    for(unsigned s=0;s<2;s++) {
        for(unsigned k=0;k<VKFI_LEVELS;k++)
            fbs[s*VKFI_LEVELS+k]=(Target){&r->luma_targets[s][k],r->luma_pass,
                level[s*VKFI_LEVELS+k],vkfi_level(info->extent,k)};
        fbs[LEVEL_VIEWS+s]=(Target){&r->motion_targets[s],r->motion_pass,motion[s],r->grid};
    }
    fbs[LEVEL_VIEWS+2]=(Target){&r->coarsest_target,r->motion_pass,coarsest,vkfi_level(info->extent,4)};
    fbs[LEVEL_VIEWS+3]=(Target){&r->coarse_target,r->motion_pass,coarse,vkfi_level(info->extent,3)};
    fbs[LEVEL_VIEWS+4]=(Target){&r->fine_target,r->motion_pass,fine,r->grid};
    for(unsigned i=0;i<TARGETS;i++) {
        const VkFramebufferCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,.renderPass=fbs[i].pass,
            .attachmentCount=1,.pAttachments=&fbs[i].view,.width=fbs[i].size.width,.height=fbs[i].size.height,.layers=1};
        VKFI__TRY(vkCreateFramebuffer(d,&fi,a,fbs[i].fb));
    }

    const VkSamplerCreateInfo si={.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,.magFilter=VK_FILTER_LINEAR,
        .minFilter=VK_FILTER_LINEAR,.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,.addressModeV=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,.maxLod=VK_LOD_CLAMP_NONE};
    VKFI__TRY(vkCreateSampler(d,&si,a,&r->sampler));
    VkDescriptorSetLayoutBinding slots[VKFI_BINDINGS];
    for(unsigned i=0;i<VKFI_BINDINGS;i++)slots[i]=(VkDescriptorSetLayoutBinding){i,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,NULL};
    const VkDescriptorSetLayoutCreateInfo li={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount=VKFI_BINDINGS,.pBindings=slots};
    VKFI__TRY(vkCreateDescriptorSetLayout(d,&li,a,&r->set_layout));
    const VkPushConstantRange push={VK_SHADER_STAGE_FRAGMENT_BIT,0,VKFI_PUSH_BYTES};
    const VkPipelineLayoutCreateInfo pli={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&r->set_layout,.pushConstantRangeCount=1,.pPushConstantRanges=&push};
    VKFI__TRY(vkCreatePipelineLayout(d,&pli,a,&r->layout));

    /* Nineteen sets; each pass statically uses only its own bindings:
     *   pyramid    1 source (RGB history or previous luma level)
     *   search     0,1 older/newer 1/32 luma level, 5 last vectors
     *   refine     0,1 pyramids, 2,3 histories, 4 coarser field, 5 last vectors
     *   filter     4 refined field, 5 1/16 field
     *   midpoint   2,3 histories, 4 motion */
    enum { SETS=2*VKFI_LEVELS+9 };
    const VkDescriptorPoolSize capacity={VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,SETS*VKFI_BINDINGS};
    const VkDescriptorPoolCreateInfo dpi={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets=SETS,.poolSizeCount=1,.pPoolSizes=&capacity};
    VKFI__TRY(vkCreateDescriptorPool(d,&dpi,a,&r->pool));
    VkDescriptorSet *targets[SETS];
    for(unsigned s=0;s<2;s++) {
        for(unsigned k=0;k<VKFI_LEVELS;k++)targets[s*VKFI_LEVELS+k]=&r->luma_sets[s][k];
        targets[LEVEL_VIEWS+s]=&r->search_sets[s];
        targets[LEVEL_VIEWS+2+s]=&r->coarse_sets[s];
        targets[LEVEL_VIEWS+4+s]=&r->refine_sets[s];
        targets[LEVEL_VIEWS+6+s]=&r->sets[s];
    }
    targets[LEVEL_VIEWS+8]=&r->filter_set;
    VkDescriptorSetLayout layouts[SETS];
    VkDescriptorSet sets[SETS];
    for(unsigned i=0;i<SETS;i++)layouts[i]=r->set_layout;
    const VkDescriptorSetAllocateInfo dai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool=r->pool,.descriptorSetCount=SETS,.pSetLayouts=layouts};
    VKFI__TRY(vkAllocateDescriptorSets(d,&dai,sets));
    for(unsigned i=0;i<SETS;i++)*targets[i]=sets[i];

    VkDescriptorImageInfo images[SETS*VKFI_BINDINGS];
    VkWriteDescriptorSet writes[SETS*VKFI_BINDINGS];
    unsigned n=0;
#define VKFI__BIND(set,binding,view) do { \
        images[n]=(VkDescriptorImageInfo){r->sampler,(view),VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}; \
        writes[n]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=(set), \
            .dstBinding=(binding),.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, \
            .pImageInfo=&images[n]}; \
        n++; } while(0)
    for(unsigned s=0;s<2;s++) {
        const unsigned o=s^1;
        for(unsigned k=0;k<VKFI_LEVELS;k++)
            VKFI__BIND(r->luma_sets[s][k],1,k?level[s*VKFI_LEVELS+k-1]:history[s]);
        VKFI__BIND(r->search_sets[s],0,level[o*VKFI_LEVELS+4]);
        VKFI__BIND(r->search_sets[s],1,level[s*VKFI_LEVELS+4]);
        VKFI__BIND(r->search_sets[s],5,motion[o]);
        for(unsigned stage=0;stage<2;stage++) {
            const VkDescriptorSet set=stage?r->refine_sets[s]:r->coarse_sets[s];
            VKFI__BIND(set,0,pyramid[o]);
            VKFI__BIND(set,1,pyramid[s]);
            VKFI__BIND(set,2,history[o]);
            VKFI__BIND(set,3,history[s]);
            VKFI__BIND(set,4,stage?coarse:coarsest);
            VKFI__BIND(set,5,motion[o]);
        }
        VKFI__BIND(r->sets[s],2,history[o]);
        VKFI__BIND(r->sets[s],3,history[s]);
        VKFI__BIND(r->sets[s],4,motion[s]);
    }
    VKFI__BIND(r->filter_set,4,fine);
    VKFI__BIND(r->filter_set,5,coarse);
#undef VKFI__BIND
    vkUpdateDescriptorSets(d,n,writes,0,NULL);

    const VkfiShaders *m=&info->shaders;
    const VkfiShaders none={0};
    const VkfiShaders *alt=info->preferred_fragments?info->preferred_fragments:&none;
    const VkShaderModule defaults[]={m->pyramid,m->search,m->refine,m->filter,m->midpoint};
    const VkShaderModule preferred[]={alt->pyramid,alt->search,alt->refine,alt->filter,alt->midpoint};
    const VkRenderPass passes[]={r->luma_pass,r->motion_pass,r->motion_pass,r->motion_pass,r->pass};
    VkPipeline *pipelines[]={&r->pyramid,&r->search,&r->refine,&r->filter,&r->interpolate};
    for(unsigned i=0;i<5;i++) {
        if(preferred[i] && vkfi__pipeline(r,m->vertex,preferred[i],passes[i],pipelines[i])==VK_SUCCESS)
            r->preferred_mask|=1u<<i;
        else
            VKFI__TRY(vkfi__pipeline(r,m->vertex,defaults[i],passes[i],pipelines[i]));
    }
#undef VKFI__TRY
    return VK_SUCCESS;
}
#endif
