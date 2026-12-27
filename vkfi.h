/* vk-frame-interpolation: GPU frame interpolation for Vulkan. MIT License.
 *
 * Per real frame the recorder copies the image into a history slot and
 * builds a five-level luma pyramid (1/2 .. 1/32) for it. When the frame
 * pairs with the previous one it estimates motion coarse to fine:
 *
 *   search     1/32 field: +-192 output pixels per axis and the last
 *              interval's vectors, 4x4 texel blocks
 *   refine     1/16 field: best of 24 candidates, then least-squares steps
 *              through the 1/16, 1/8 and 1/4 levels
 *   propagate  1/16 field: every place takes the neighbouring vector that
 *              fits its own pixels best
 *   objects    1/16 field: small fast objects the coarse levels cannot see
 *   propagate  motion grid: the same again, a least-squares step on the 1/2
 *              level and a snap to whole pixels on the full colours
 *   filter     motion grid: confidence gate and a background/foreground
 *              vector pair per tile
 *   flow       1/4 resolution: the pair for every 4x4 pixels
 *
 * and builds each intermediate image with a small convolutional network:
 *
 *   context    1/4 resolution: what the two layers explain, encoded into
 *              four channels
 *   network    1/4 resolution: residual 3x3 convolutions over them
 *   midpoint   full resolution: blends the warped samples. Where there are
 *              two layers, a per-pixel perceptron on the network state decides
 *              layer, occlusion side and fallback
 *
 * All passes are full-screen triangles on one ordered graphics queue.
 * Resources are made once by vkfi_create (or by the caller, following
 * INTEGRATION.md) and only borrowed while recording. */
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
/* Fragment stages, and the bits of VkfiResources.preferred_mask. */
enum { VKFI_PYRAMID, VKFI_SEARCH, VKFI_REFINE, VKFI_FILTER, VKFI_MIDPOINT,
       VKFI_PROPAGATE, VKFI_OBJECTS, VKFI_FLOW, VKFI_CONTEXT, VKFI_NETWORK, VKFI_STAGES };
/* Intermediate formats. Vulkan 1.0 requires both to support sampling with
 * linear filtering and colour attachment use, so no format query is needed.
 * The 1/2 luma level is one channel. The coarser levels pack a 2x2 quad per
 * texel and share VKFI_MOTION_FORMAT with the vectors and the network. */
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

/* Residual blocks of the network that a mode runs. */
static inline unsigned vkfi_blocks(unsigned mode) { return mode?1:2; }

/* Shader modules from the SPIR-V built by CMakeLists.txt, all required. The
 * FP32 and the mixed-precision (VKFI_MIXED_PRECISION) builds can be mixed per
 * stage. The vertex stage draws a full-screen triangle from three vertices
 * without inputs, like test_fullscreen.vert. */
typedef struct VkfiShaders {
    VkShaderModule vertex,pyramid,search,refine,filter,midpoint;
    VkShaderModule propagate,objects,flow,context,network;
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
    /* pyramid writes the 1/2 level, pack the coarser ones (same shader). */
    VkPipeline pyramid,pack,search,refine,propagate,objects,filter,flow,context,network,interpolate;
    /* half and luma: pyramid of a slot. coarsest: 1/32 vectors, rough and
     * coarse: 1/16 vectors before and after propagation, found: objects,
     * fine: vectors on the motion grid, motion: the two layers per slot (also
     * the next pair's start), field: the layers per 4x4 pixels, state: the
     * network state, written in turn. */
    VkImage history[2],half[2],luma[2],coarsest,rough,coarse,found,fine,motion[2],field,state[2];
    VkFramebuffer luma_targets[2][VKFI_LEVELS],coarsest_target,rough_target,coarse_target,found_target,
                  fine_target,motion_targets[2],field_target,state_targets[2];
    VkDescriptorSet luma_sets[2][VKFI_LEVELS],search_sets[2],refine_sets[2],coarse_sets[2],object_sets[2],
                    fine_sets[2],filter_set,flow_sets[2],context_sets[2],network_sets[2],sets[2];
    /* Owned by vkfi_create and released by vkfi_destroy. */
    VkDevice device;
    const VkAllocationCallbacks *allocator;
    VkDeviceMemory memory;
    VkImageView views[24];
    VkSampler sampler;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool pool;
    unsigned preferred_mask; /* bit VKFI_x: preferred_fragments supplied stage x */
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
 * the RGB source; propagate: last is 1 for the motion grid; network: first is
 * the residual block; synthesis: first is 1 for an sRGB output). */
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

/* One intermediate image from the vectors of the current pair. The network
 * runs again for every phase, because the phase decides what is hidden. */
static inline void vkfi_synthesize(const VkfiState *s,const VkfiResources *r,VkCommandBuffer cmd,
                                    VkImage output,VkFramebuffer target,float phase) {
    const VkExtent2D quarter=vkfi_level(r->extent,1);
    vkfi_pass(r,cmd,r->motion_pass,r->context,r->state_targets[0],quarter,r->context_sets[s->current],phase,0.f,0.f);
    for(unsigned k=0;k<vkfi_blocks(r->mode);k++)
        vkfi_pass(r,cmd,r->motion_pass,r->network,r->state_targets[~k&1],quarter,r->network_sets[k&1],phase,(float)k,0.f);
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
        vkfi_pass(r,cmd,k?r->motion_pass:r->luma_pass,k?r->pack:r->pyramid,r->luma_targets[slot][k],
                  vkfi_level(r->extent,k),r->luma_sets[slot][k],0.f,k?0.f:1.f,0.f);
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
    const VkExtent2D sixteenth=vkfi_level(r->extent,3);
    vkfi_pass(r,cmd,mp,r->search,r->coarsest_target,vkfi_level(r->extent,4),r->search_sets[slot],0.f,0.f,0.f);
    vkfi_pass(r,cmd,mp,r->refine,r->rough_target,sixteenth,r->refine_sets[slot],0.f,0.f,0.f);
    vkfi_pass(r,cmd,mp,r->propagate,r->coarse_target,sixteenth,r->coarse_sets[slot],0.f,0.f,0.f);
    vkfi_pass(r,cmd,mp,r->objects,r->found_target,sixteenth,r->object_sets[slot],0.f,0.f,0.f);
    vkfi_pass(r,cmd,mp,r->propagate,r->fine_target,r->grid,r->fine_sets[slot],0.f,0.f,1.f);
    vkfi_pass(r,cmd,mp,r->filter,r->motion_targets[slot],r->grid,r->filter_set,0.f,0.f,0.f);
    vkfi_pass(r,cmd,mp,r->flow,r->field_target,vkfi_level(r->extent,1),r->flow_sets[slot],0.f,0.f,0.f);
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
    const VkPipeline pipelines[]={r->pyramid,r->pack,r->search,r->refine,r->propagate,r->objects,r->filter,
                                  r->flow,r->context,r->network,r->interpolate};
    for(unsigned i=0;i<sizeof(pipelines)/sizeof(*pipelines);i++)vkDestroyPipeline(d,pipelines[i],a);
    vkDestroyPipelineLayout(d,r->layout,a);
    vkDestroyDescriptorPool(d,r->pool,a);
    vkDestroyDescriptorSetLayout(d,r->set_layout,a);
    vkDestroySampler(d,r->sampler,a);
    for(unsigned s=0;s<2;s++) {
        for(unsigned k=0;k<VKFI_LEVELS;k++)vkDestroyFramebuffer(d,r->luma_targets[s][k],a);
        vkDestroyFramebuffer(d,r->motion_targets[s],a);
        vkDestroyFramebuffer(d,r->state_targets[s],a);
    }
    const VkFramebuffer targets[]={r->coarsest_target,r->rough_target,r->coarse_target,r->found_target,
                                   r->fine_target,r->field_target};
    for(unsigned i=0;i<sizeof(targets)/sizeof(*targets);i++)vkDestroyFramebuffer(d,targets[i],a);
    for(unsigned i=0;i<sizeof(r->views)/sizeof(*r->views);i++)vkDestroyImageView(d,r->views[i],a);
    const VkImage images[]={r->history[0],r->history[1],r->half[0],r->half[1],r->luma[0],r->luma[1],
                            r->motion[0],r->motion[1],r->state[0],r->state[1],r->coarsest,r->rough,r->coarse,
                            r->found,r->fine,r->field};
    for(unsigned i=0;i<sizeof(images)/sizeof(*images);i++)vkDestroyImage(d,images[i],a);
    vkFreeMemory(d,r->memory,a);
    const VkRenderPass passes[]={r->pass,r->luma_pass,r->motion_pass};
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
    VkRenderPass pass;
    const VkResult status=vkCreateRenderPass(r->device,&info,r->allocator,&pass);
    if(status==VK_SUCCESS)*out=pass;
    return status;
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
    VkPipeline pipeline;
    const VkResult status=vkCreateGraphicsPipelines(r->device,VK_NULL_HANDLE,1,&info,r->allocator,&pipeline);
    if(status==VK_SUCCESS)*out=pipeline;
    return status;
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
    const VkfiShaders *m=&info->shaders;
    const VkfiShaders none={0};
    const VkfiShaders *alt=info->preferred_fragments?info->preferred_fragments:&none;
    const VkShaderModule defaults[VKFI_STAGES]={m->pyramid,m->search,m->refine,m->filter,m->midpoint,
        m->propagate,m->objects,m->flow,m->context,m->network};
    const VkShaderModule preferred[VKFI_STAGES]={alt->pyramid,alt->search,alt->refine,alt->filter,alt->midpoint,
        alt->propagate,alt->objects,alt->flow,alt->context,alt->network};
    for(unsigned i=0;i<VKFI_STAGES;i++)
        if(!m->vertex || !defaults[i])return VK_ERROR_INITIALIZATION_FAILED;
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

    /* Images per slot, then the images one pair needs only while it is
     * recorded. Internal fields allow transfer reads for inspection tools. */
    typedef struct { VkImage *image; VkFormat format; VkExtent2D size; uint32_t levels; VkImageUsageFlags usage; } Plan;
    enum { IMAGES=16 };
    const VkImageUsageFlags sampled=VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags target=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|sampled;
    const VkFormat packed=VKFI_MOTION_FORMAT;
    const VkExtent2D quarter=vkfi_level(info->extent,1),sixteenth=vkfi_level(info->extent,3);
    Plan plan[IMAGES]={
        {&r->coarsest,packed,vkfi_level(info->extent,4),1,target},
        {&r->rough,packed,sixteenth,1,target},
        {&r->coarse,packed,sixteenth,1,target},
        {&r->found,packed,sixteenth,1,target},
        {&r->fine,packed,r->grid,1,target},
        {&r->field,packed,quarter,1,target}};
    for(unsigned s=0;s<2;s++) {
        plan[6+s]=(Plan){&r->state[s],packed,quarter,1,target};
        plan[8+s]=(Plan){&r->history[s],info->format,info->extent,1,sampled|VK_IMAGE_USAGE_TRANSFER_DST_BIT};
        plan[10+s]=(Plan){&r->half[s],VKFI_LUMA_FORMAT,vkfi_level(info->extent,0),1,target};
        plan[12+s]=(Plan){&r->luma[s],packed,quarter,VKFI_LEVELS-1,target};
        plan[14+s]=(Plan){&r->motion[s],packed,r->grid,1,target|VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    }
    VkDeviceSize offsets[IMAGES],total=0;
    uint32_t types=~0u;
    for(unsigned i=0;i<IMAGES;i++) {
        const VkImageCreateInfo ii={.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,
            .format=plan[i].format,.extent={plan[i].size.width,plan[i].size.height,1},.mipLevels=plan[i].levels,
            .arrayLayers=1,.samples=VK_SAMPLE_COUNT_1_BIT,.tiling=VK_IMAGE_TILING_OPTIMAL,.usage=plan[i].usage};
        VkImage image;
        VKFI__TRY(vkCreateImage(d,&ii,a,&image));
        *plan[i].image=image;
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
    VkDeviceMemory allocation;
    VKFI__TRY(vkAllocateMemory(d,&ai,a,&allocation));
    r->memory=allocation;
    for(unsigned i=0;i<IMAGES;i++)VKFI__TRY(vkBindImageMemory(d,*plan[i].image,r->memory,offsets[i]));

    /* Views: one per image over all its levels in the order above, then the
     * single packed levels of both slots. */
    enum { PACKED=VKFI_LEVELS-1, VIEWS=IMAGES+2*PACKED };
    _Static_assert(sizeof(r->views)/sizeof(*r->views)==VIEWS,"image views");
    VkImageView *v=r->views;
    for(unsigned i=0;i<VIEWS;i++) {
        const bool single=i>=IMAGES;
        const unsigned p=single?12+(i-IMAGES)/PACKED:i;
        const VkImageViewCreateInfo vi={.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=*plan[p].image,
            .viewType=VK_IMAGE_VIEW_TYPE_2D,.format=plan[p].format,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,
            single?(i-IMAGES)%PACKED:0,single?1:plan[p].levels,0,1}};
        VkImageView view;
        VKFI__TRY(vkCreateImageView(d,&vi,a,&view));
        v[i]=view;
    }
    const VkImageView coarsest=v[0],rough=v[1],coarse=v[2],found=v[3],fine=v[4],field=v[5];
    const VkImageView *state=v+6,*history=v+8,*half=v+10,*luma=v+12,*motion=v+14,*level=v+IMAGES;

    VKFI__TRY(vkfi__render_pass(r,info->format,false,&r->pass));
    VKFI__TRY(vkfi__render_pass(r,VKFI_LUMA_FORMAT,true,&r->luma_pass));
    VKFI__TRY(vkfi__render_pass(r,packed,true,&r->motion_pass));
    typedef struct { VkFramebuffer *fb; VkRenderPass pass; VkImageView view; VkExtent2D size; } Target;
    enum { TARGETS=6+2*(VKFI_LEVELS+2) };
    Target fbs[TARGETS]={
        {&r->coarsest_target,r->motion_pass,coarsest,vkfi_level(info->extent,4)},
        {&r->rough_target,r->motion_pass,rough,sixteenth},
        {&r->coarse_target,r->motion_pass,coarse,sixteenth},
        {&r->found_target,r->motion_pass,found,sixteenth},
        {&r->fine_target,r->motion_pass,fine,r->grid},
        {&r->field_target,r->motion_pass,field,quarter}};
    for(unsigned s=0;s<2;s++) {
        Target *t=fbs+6+s*(VKFI_LEVELS+2);
        *t++=(Target){&r->motion_targets[s],r->motion_pass,motion[s],r->grid};
        *t++=(Target){&r->state_targets[s],r->motion_pass,state[s],quarter};
        for(unsigned k=0;k<VKFI_LEVELS;k++)
            *t++=(Target){&r->luma_targets[s][k],k?r->motion_pass:r->luma_pass,
                          k?level[s*PACKED+k-1]:half[s],vkfi_level(info->extent,k)};
    }
    for(unsigned i=0;i<TARGETS;i++) {
        const VkFramebufferCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,.renderPass=fbs[i].pass,
            .attachmentCount=1,.pAttachments=&fbs[i].view,.width=fbs[i].size.width,.height=fbs[i].size.height,.layers=1};
        VkFramebuffer framebuffer;
        VKFI__TRY(vkCreateFramebuffer(d,&fi,a,&framebuffer));
        *fbs[i].fb=framebuffer;
    }

    const VkSamplerCreateInfo si={.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,.magFilter=VK_FILTER_LINEAR,
        .minFilter=VK_FILTER_LINEAR,.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,.addressModeV=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,.maxLod=VK_LOD_CLAMP_NONE};
    VkSampler sampler;
    VKFI__TRY(vkCreateSampler(d,&si,a,&sampler));
    r->sampler=sampler;
    VkDescriptorSetLayoutBinding slots[VKFI_BINDINGS];
    for(unsigned i=0;i<VKFI_BINDINGS;i++)slots[i]=(VkDescriptorSetLayoutBinding){i,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,NULL};
    const VkDescriptorSetLayoutCreateInfo li={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount=VKFI_BINDINGS,.pBindings=slots};
    VkDescriptorSetLayout set_layout;
    VKFI__TRY(vkCreateDescriptorSetLayout(d,&li,a,&set_layout));
    r->set_layout=set_layout;
    const VkPushConstantRange push={VK_SHADER_STAGE_FRAGMENT_BIT,0,VKFI_PUSH_BYTES};
    const VkPipelineLayoutCreateInfo pli={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&r->set_layout,.pushConstantRangeCount=1,.pPushConstantRanges=&push};
    VkPipelineLayout layout;
    VKFI__TRY(vkCreatePipelineLayout(d,&pli,a,&layout));
    r->layout=layout;

    /* Each pass statically uses only its own bindings:
     *   pyramid    1 source (RGB history or the level below)
     *   search     0,1 packed luma of the older/newer frame, 5 last vectors
     *   refine     0,1 packed luma, 4 1/32 vectors, 5 last vectors
     *   propagate  0,1 1/2 luma, 2,3 histories, 4 1/16 vectors, 5 objects
     *   objects    0,1 packed luma, 4 1/16 vectors
     *   filter     4 vectors on the motion grid, 5 1/16 vectors
     *   flow       4 motion
     *   context    0,1 packed luma, 4 flow, 5 vectors on the motion grid
     *   network    4 state
     *   midpoint   2,3 histories, 4 flow, 5 state */
    enum { PER_SLOT=VKFI_LEVELS+9, SETS=2*PER_SLOT+1 };
    const VkDescriptorPoolSize capacity={VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,SETS*VKFI_BINDINGS};
    const VkDescriptorPoolCreateInfo dpi={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets=SETS,.poolSizeCount=1,.pPoolSizes=&capacity};
    VkDescriptorPool pool;
    VKFI__TRY(vkCreateDescriptorPool(d,&dpi,a,&pool));
    r->pool=pool;
    VkDescriptorSet *targets[SETS];
    for(unsigned s=0;s<2;s++) {
        VkDescriptorSet **t=targets+s*PER_SLOT;
        for(unsigned k=0;k<VKFI_LEVELS;k++)*t++=&r->luma_sets[s][k];
        *t++=&r->search_sets[s]; *t++=&r->refine_sets[s]; *t++=&r->coarse_sets[s];
        *t++=&r->object_sets[s]; *t++=&r->fine_sets[s]; *t++=&r->flow_sets[s];
        *t++=&r->context_sets[s]; *t++=&r->network_sets[s]; *t++=&r->sets[s];
    }
    targets[SETS-1]=&r->filter_set;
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
    const VkImageView last_state=state[vkfi_blocks(r->mode)&1];
    for(unsigned s=0;s<2;s++) {
        const unsigned o=s^1;
        for(unsigned k=0;k<VKFI_LEVELS;k++)
            VKFI__BIND(r->luma_sets[s][k],1,k>1?level[s*PACKED+k-2]:k?half[s]:history[s]);
        const VkDescriptorSet packs[]={r->search_sets[s],r->refine_sets[s],r->object_sets[s],r->context_sets[s]};
        const VkImageView vectors[][2]={{VK_NULL_HANDLE,motion[o]},{coarsest,motion[o]},{coarse,VK_NULL_HANDLE},{field,fine}};
        for(unsigned i=0;i<4;i++) {
            VKFI__BIND(packs[i],0,luma[o]);
            VKFI__BIND(packs[i],1,luma[s]);
            if(vectors[i][0])VKFI__BIND(packs[i],4,vectors[i][0]);
            if(vectors[i][1])VKFI__BIND(packs[i],5,vectors[i][1]);
        }
        /* The 1/16 propagation runs before there are objects and does not
         * read binding 5; it still has to be a valid image. */
        for(unsigned i=0;i<2;i++) {
            const VkDescriptorSet set=i?r->fine_sets[s]:r->coarse_sets[s];
            VKFI__BIND(set,0,half[o]);
            VKFI__BIND(set,1,half[s]);
            VKFI__BIND(set,2,history[o]);
            VKFI__BIND(set,3,history[s]);
            VKFI__BIND(set,4,i?coarse:rough);
            VKFI__BIND(set,5,i?found:rough);
        }
        VKFI__BIND(r->flow_sets[s],4,motion[s]);
        VKFI__BIND(r->network_sets[s],4,state[s]);
        VKFI__BIND(r->sets[s],2,history[o]);
        VKFI__BIND(r->sets[s],3,history[s]);
        VKFI__BIND(r->sets[s],4,field);
        VKFI__BIND(r->sets[s],5,last_state);
    }
    VKFI__BIND(r->filter_set,4,fine);
    VKFI__BIND(r->filter_set,5,coarse);
#undef VKFI__BIND
    vkUpdateDescriptorSets(d,n,writes,0,NULL);

    VkPipeline *pipelines[VKFI_STAGES]={&r->pyramid,&r->search,&r->refine,&r->filter,&r->interpolate,
        &r->propagate,&r->objects,&r->flow,&r->context,&r->network};
    for(unsigned i=0;i<VKFI_STAGES;i++) {
        const VkRenderPass pass=i==VKFI_PYRAMID?r->luma_pass:i==VKFI_MIDPOINT?r->pass:r->motion_pass;
        for(unsigned attempt=preferred[i]?0:1;;attempt++) {
            const VkShaderModule fragment=attempt?defaults[i]:preferred[i];
            result=vkfi__pipeline(r,m->vertex,fragment,pass,pipelines[i]);
            /* The packed levels use the pyramid shader with the other format. */
            if(result==VK_SUCCESS && i==VKFI_PYRAMID)
                result=vkfi__pipeline(r,m->vertex,fragment,r->motion_pass,&r->pack);
            if(result==VK_SUCCESS) {
                if(!attempt)r->preferred_mask|=1u<<i;
                break;
            }
            if(attempt) { vkfi_destroy(r); return result; }
            vkDestroyPipeline(d,*pipelines[i],a);
            *pipelines[i]=VK_NULL_HANDLE;
        }
    }
#undef VKFI__TRY
    return VK_SUCCESS;
}
#endif
