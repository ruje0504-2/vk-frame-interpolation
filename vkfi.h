#ifndef VKFI_H
#define VKFI_H
#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

/* Borrowed, immutable resources. Each set binds the other history at 0,
 * its own history at 1 and the motion field at 2 (linear clamp samplers).
 * The two full-screen pipelines have static viewports, no vertex inputs. */
typedef struct VkfiResources {
    VkExtent2D extent,grid;
    bool performance;
    VkImage history[2],vectors;
    VkFramebuffer vector_target;
    VkDescriptorSet sets[2];
    VkPipelineLayout layout;
    VkPipeline estimate,interpolate;
    VkRenderPass pass;
    VkImageLayout final_layout;
} VkfiResources;

/* Both fragment stages read one 16-byte push-constant block at offset 0:
 * vec2 motion grid size, float phase in (0,1), float fast-search flag. */
enum { VKFI_PUSH_BYTES=16 };

typedef struct VkfiState {
    uint64_t last_us;
    uint32_t epoch,current,period_us,credit;
} VkfiState;

/* 100%, 75% or 50% linear density, independent of the output resolution. */
static inline VkExtent2D vkfi_grid_for_mode(VkExtent2D size,unsigned mode) {
    uint32_t scale=mode==2?2:mode==1?3:4;
    return (VkExtent2D){(size.width*scale+31)/32,(size.height*scale+31)/32};
}
static inline VkExtent2D vkfi_grid(VkExtent2D size) {
    return vkfi_grid_for_mode(size,0);
}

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

static inline void vkfi_draw(const VkfiResources *r,VkCommandBuffer cmd,VkPipeline pipeline,
                             VkFramebuffer target,VkExtent2D size,VkDescriptorSet set,float phase) {
    const VkRenderPassBeginInfo begin={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass=r->pass,.framebuffer=target,.renderArea={{0,0},size}};
    vkCmdBeginRenderPass(cmd,&begin,VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,r->layout,0,1,&set,0,NULL);
    const float params[4]={(float)r->grid.width,(float)r->grid.height,phase,r->performance?1.f:0.f};
    _Static_assert(sizeof(params)==VKFI_PUSH_BYTES,"push constant block");
    vkCmdPushConstants(cmd,r->layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,VKFI_PUSH_BYTES,params);
    vkCmdDraw(cmd,3,1,0,0);
    vkCmdEndRenderPass(cmd);
}

static inline void vkfi_synthesize(const VkfiState *s,const VkfiResources *r,VkCommandBuffer cmd,
                                    VkImage output,VkFramebuffer target,float phase) {
    vkfi_draw(r,cmd,r->interpolate,target,r->extent,r->sets[s->current],phase);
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
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,0,0,NULL,0,NULL,1,&b);
    vkfi_synthesize(s,r,cmd,output,target,2.f/3.f);
}

/* Record on one ordered graphics queue outside a render pass. The return
 * value counts intermediate images. The first one is in output. When 2,
 * record vkfi_second before the final vkfi_restore. When 0, present as-is. */
static inline unsigned vkfi_capture_rate(VkfiState *s,const VkfiResources *r,VkCommandBuffer cmd,
        VkImage output,VkFramebuffer target,uint32_t epoch,uint64_t now_us,uint32_t cap,uint32_t hz) {
    const unsigned pair=vkfi_schedule(s,epoch,now_us,cap,hz);
    const VkImage image=r->history[s->current];
    const VkImageLayout color=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    const VkImageLayout read=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkImageLayout src=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkImageLayout dst=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    const VkPipelineStageFlags graphics=VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    const VkPipelineStageFlags transfer=VK_PIPELINE_STAGE_TRANSFER_BIT;
    const VkAccessFlags final_access=r->final_layout==src?VK_ACCESS_TRANSFER_READ_BIT:0;
    /* Discard the oldest history only after earlier fragment and copy reads. */
    VkImageMemoryBarrier edges[3];
    edges[0]=vkfi_edge(output,r->final_layout,src,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|
                       VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
    edges[1]=vkfi_edge(image,VK_IMAGE_LAYOUT_UNDEFINED,dst,0,VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdPipelineBarrier(cmd,graphics|transfer,transfer,0,0,NULL,0,NULL,2,edges);
    vkfi_copy(cmd,r->extent,output,image);

    edges[0]=vkfi_edge(image,dst,read,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
    edges[1]=vkfi_edge(output,src,pair?color:r->final_layout,0,pair?VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT:final_access);
    edges[2]=vkfi_edge(r->vectors,VK_IMAGE_LAYOUT_UNDEFINED,color,0,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    vkCmdPipelineBarrier(cmd,graphics|transfer,graphics|transfer,0,0,NULL,0,NULL,pair?3:2,edges);
    if(!pair)return 0;
    vkfi_draw(r,cmd,r->estimate,r->vector_target,r->grid,r->sets[s->current],0.f);
    edges[0]=vkfi_edge(r->vectors,color,read,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
    vkCmdPipelineBarrier(cmd,graphics,graphics,0,0,NULL,0,NULL,1,edges);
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
#endif
