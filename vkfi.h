#ifndef VKFI_H
#define VKFI_H
#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

/* Borrowed, immutable resources. Each set binds the other history at 0,
 * its own history at 1 and the motion field at 2 (linear clamp samplers).
 * The two full-screen pipelines have static viewports, no vertex inputs. */
typedef struct VkfiResources {
    VkExtent2D extent;
    VkImage history[2],vectors;
    VkFramebuffer vector_target;
    VkDescriptorSet sets[2];
    VkPipelineLayout layout;
    VkPipeline estimate,interpolate;
    VkRenderPass pass;
    VkImageLayout final_layout;
} VkfiResources;

typedef struct VkfiState {
    uint64_t last_us;
    uint32_t epoch,current;
} VkfiState;

static inline VkExtent2D vkfi_grid(VkExtent2D size) {
    return (VkExtent2D){size.width/8+(size.width%8!=0),size.height/8+(size.height%8!=0)};
}

static inline void vkfi_reset(VkfiState *s) { s->last_us=0; }

static inline bool vkfi_advance(VkfiState *s,uint32_t epoch,uint64_t now_us) {
    bool pair=s->last_us && s->epoch==epoch && now_us>s->last_us && now_us-s->last_us<=100000;
    s->last_us=now_us;
    s->epoch=epoch;
    s->current^=1;
    return pair;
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
                             VkFramebuffer target,VkExtent2D size,VkDescriptorSet set) {
    const VkRenderPassBeginInfo begin={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass=r->pass,.framebuffer=target,.renderArea={{0,0},size}};
    vkCmdBeginRenderPass(cmd,&begin,VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,r->layout,0,1,&set,0,NULL);
    vkCmdDraw(cmd,3,1,0,0);
    vkCmdEndRenderPass(cmd);
}

/* Record on one ordered graphics queue, outside a render pass. The caller
 * owns submission and must not discard a recorded capture without a reset.
 * On true, display the midpoint, acquire a new image and call vkfi_restore.
 * On false, the original image remains ready for display. */
static inline bool vkfi_capture(VkfiState *s,const VkfiResources *r,VkCommandBuffer cmd,
        VkImage output,VkFramebuffer target,uint32_t epoch,uint64_t now_us) {
    const bool pair=vkfi_advance(s,epoch,now_us);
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
    if(!pair)return false;
    VkExtent2D tiles=vkfi_grid(r->extent);
    vkfi_draw(r,cmd,r->estimate,r->vector_target,tiles,r->sets[s->current]);
    edges[0]=vkfi_edge(r->vectors,color,read,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
    vkCmdPipelineBarrier(cmd,graphics,graphics,0,0,NULL,0,NULL,1,edges);
    vkfi_draw(r,cmd,r->interpolate,target,r->extent,r->sets[s->current]);
    edges[0]=vkfi_edge(output,color,r->final_layout,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,final_access);
    vkCmdPipelineBarrier(cmd,graphics,final_access?transfer:VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,0,0,NULL,0,NULL,1,edges);
    return true;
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
