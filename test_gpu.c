/* Optional GPU regression. Builds the documented resources on any Vulkan
 * device (a software rasterizer is enough), feeds synthetic frames with a
 * known intermediate image and checks what the two shaders reconstruct.
 * Exit code 77 tells CTest that no usable device exists. */
#include "vkfi.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(x) do { if(!(x)) { fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,#x); exit(1); } } while(0)
enum { W=640, H=360, BYTES=W*H*4 };
static const VkFormat format=VK_FORMAT_R8G8B8A8_UNORM;
static const VkImageLayout final=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

typedef struct Target { VkImage image; VkDeviceMemory memory; VkImageView view; VkFramebuffer framebuffer; } Target;
static VkPhysicalDevice physical;
static VkDevice device;
static VkQueue queue;
static VkCommandBuffer cmd;
static VkRenderPass pass;
static VkBuffer buffer;
static uint8_t *pixels; /* [0] upload, [1] first image, [2] restored, [3] second image */
static Target output,history[2],vectors;
static VkfiResources resources;
static VkfiState state;
static bool mixed;

static uint32_t memory_type(uint32_t bits,VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties p;
    vkGetPhysicalDeviceMemoryProperties(physical,&p);
    for(uint32_t i=0;i<p.memoryTypeCount;i++)
        if((bits&(1u<<i)) && (p.memoryTypes[i].propertyFlags&flags)==flags)return i;
    CHECK(!"memory type");
    return 0;
}
static Target target(VkExtent2D size,VkImageUsageFlags usage) {
    Target t;
    const VkImageCreateInfo image={.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,
        .format=format,.extent={size.width,size.height,1},.mipLevels=1,.arrayLayers=1,
        .samples=VK_SAMPLE_COUNT_1_BIT,.tiling=VK_IMAGE_TILING_OPTIMAL,.usage=usage};
    CHECK(vkCreateImage(device,&image,NULL,&t.image)==VK_SUCCESS);
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device,t.image,&req);
    const VkMemoryAllocateInfo alloc={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize=req.size,.memoryTypeIndex=memory_type(req.memoryTypeBits,0)};
    CHECK(vkAllocateMemory(device,&alloc,NULL,&t.memory)==VK_SUCCESS);
    CHECK(vkBindImageMemory(device,t.image,t.memory,0)==VK_SUCCESS);
    const VkImageViewCreateInfo view={.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=t.image,
        .viewType=VK_IMAGE_VIEW_TYPE_2D,.format=format,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
    CHECK(vkCreateImageView(device,&view,NULL,&t.view)==VK_SUCCESS);
    const VkFramebufferCreateInfo fb={.sType=VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,.renderPass=pass,
        .attachmentCount=1,.pAttachments=&t.view,.width=size.width,.height=size.height,.layers=1};
    CHECK(vkCreateFramebuffer(device,&fb,NULL,&t.framebuffer)==VK_SUCCESS);
    return t;
}
static void release(Target *t) {
    vkDestroyFramebuffer(device,t->framebuffer,NULL);
    vkDestroyImageView(device,t->view,NULL);
    vkDestroyImage(device,t->image,NULL);
    vkFreeMemory(device,t->memory,NULL);
}
static VkShaderModule shader(const char *directory,const char *name) {
    char path[1024];
    CHECK(snprintf(path,sizeof(path),"%s/%s.spv",directory,name)<(int)sizeof(path));
    FILE *f=fopen(path,"rb");
    CHECK(f);
    static uint32_t words[16384];
    const size_t n=fread(words,1,sizeof(words),f);
    fclose(f);
    CHECK(n && n<sizeof(words) && n%4==0);
    const VkShaderModuleCreateInfo info={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=n,.pCode=words};
    VkShaderModule module;
    CHECK(vkCreateShaderModule(device,&info,NULL,&module)==VK_SUCCESS);
    return module;
}
static VkPipeline pipeline(VkShaderModule vertex,VkShaderModule fragment,VkExtent2D size) {
    const VkPipelineShaderStageCreateInfo stages[2]={
        {.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_VERTEX_BIT,.module=vertex,.pName="main"},
        {.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_FRAGMENT_BIT,.module=fragment,.pName="main"}};
    const VkPipelineVertexInputStateCreateInfo input={.sType=VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo assembly={.sType=VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    const VkViewport viewport={0,0,(float)size.width,(float)size.height,0,1};
    const VkRect2D scissor={{0,0},size};
    const VkPipelineViewportStateCreateInfo view={.sType=VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount=1,.pViewports=&viewport,.scissorCount=1,.pScissors=&scissor};
    const VkPipelineRasterizationStateCreateInfo raster={.sType=VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode=VK_POLYGON_MODE_FILL,.cullMode=VK_CULL_MODE_NONE,.lineWidth=1};
    const VkPipelineMultisampleStateCreateInfo samples={.sType=VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples=VK_SAMPLE_COUNT_1_BIT};
    const VkPipelineColorBlendAttachmentState attachment={.colorWriteMask=0xf};
    const VkPipelineColorBlendStateCreateInfo blend={.sType=VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount=1,.pAttachments=&attachment};
    const VkGraphicsPipelineCreateInfo info={.sType=VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,.stageCount=2,
        .pStages=stages,.pVertexInputState=&input,.pInputAssemblyState=&assembly,.pViewportState=&view,
        .pRasterizationState=&raster,.pMultisampleState=&samples,.pColorBlendState=&blend,
        .layout=resources.layout,.renderPass=pass};
    VkPipeline p;
    CHECK(vkCreateGraphicsPipelines(device,VK_NULL_HANDLE,1,&info,NULL,&p)==VK_SUCCESS);
    return p;
}

/* Scene callbacks return 0..1 per channel at a continuous time. */
typedef void Scene(float x,float y,float t,float rgb[3]);
/* Deterministic multi-octave value noise: broadband detail without a
 * dominant period, so a match is unique like in rendered scenes. */
static float lattice(int x,int y,unsigned seed) {
    unsigned h=(unsigned)x*0x9e3779b1u^(unsigned)y*0x85ebca77u^seed*0xc2b2ae3du;
    h^=h>>15;h*=0x2c1b3c6du;h^=h>>12;h*=0x297a2d39u;h^=h>>15;
    return (float)(h&0xffffu)/65535.f;
}
static float octave(float x,float y,float cell,unsigned seed) {
    x/=cell;y/=cell;
    const float fx=floorf(x),fy=floorf(y);
    float tx=x-fx,ty=y-fy;
    tx=tx*tx*(3-2*tx);ty=ty*ty*(3-2*ty);
    const int ix=(int)fx,iy=(int)fy;
    const float a=lattice(ix,iy,seed),b=lattice(ix+1,iy,seed),c=lattice(ix,iy+1,seed),d=lattice(ix+1,iy+1,seed);
    return a+(b-a)*tx+(c-a)*ty+(a-b-c+d)*tx*ty;
}
static float texture(float x,float y,unsigned seed) {
    return 0.1f+0.8f*(octave(x,y,64,seed)*8+octave(x,y,32,seed+1)*4+octave(x,y,16,seed+2)*2+octave(x,y,8,seed+3))/15.f;
}
static float pan_speed,pan_vertical;
static void pan(float x,float y,float t,float rgb[3]) {
    const float u=x-pan_speed*t;
    y-=pan_vertical*t;
    rgb[0]=texture(u,y,1);rgb[1]=texture(u,y,2);rgb[2]=texture(u,y,3);
}
/* A bright card crossing a static, detailed background, with a fixed overlay. */
static void card(float x,float y,float t,float rgb[3]) {
    const float left=200.f+24.f*t;
    if(x>=40 && x<120 && y>=20 && y<36) { rgb[0]=rgb[1]=rgb[2]=((int)x/2+(int)y/2)%2?0.95f:0.05f; return; }
    if(x>=left && x<left+96.f && y>=120 && y<240) {
        rgb[0]=0.9f;rgb[1]=texture(x-left,y,7);rgb[2]=0.25f;
        return;
    }
    rgb[0]=texture(x,y,4);rgb[1]=texture(x,y,5);rgb[2]=texture(x,y,6);
}
/* The chart a host renderer's own fixture uses: a wrapping red ramp, a row
 * ramp and 8 pixel stripes, moving 16 pixels per interval. */
static void chart(float x,float y,float t,float rgb[3]) {
    const unsigned px=(unsigned)x,offset=(unsigned)(16.f*t);
    rgb[0]=(float)(uint8_t)(px*2-offset*2)/255.f;
    rgb[1]=(float)(uint8_t)((unsigned)y*4)/255.f;
    rgb[2]=((px-offset)&8)?240.f/255.f:16.f/255.f;
}
/* A detailed picture whose channels all move by whole 8-bit steps between
 * the two real frames, as in a slow fade or temporal dither. */
static int drift_steps;
static void drift(float x,float y,float t,float rgb[3]) {
    for(unsigned c=0;c<3;c++)
        rgb[c]=(float)((int)(texture(x,y,11+c)*250.f)+(t>0.5f?drift_steps:0))/255.f;
}
static void draw(uint8_t *out,Scene *scene,float t) {
    for(unsigned y=0;y<H;y++)for(unsigned x=0;x<W;x++) {
        float rgb[3];
        scene((float)x+0.5f,(float)y+0.5f,t,rgb);
        for(unsigned c=0;c<3;c++) {
            const float v=rgb[c]<0?0:rgb[c]>1?1:rgb[c];
            out[4*(y*W+x)+c]=(uint8_t)(v*255.f+0.5f);
        }
        out[4*(y*W+x)+3]=255;
    }
}
static void edge(VkImageLayout from,VkImageLayout to) {
    const VkImageMemoryBarrier b=vkfi_edge(output.image,from,to,VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,NULL,0,NULL,1,&b);
}
static void readback(unsigned slot) {
    const VkBufferImageCopy area={.bufferOffset=(VkDeviceSize)slot*BYTES,
        .imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1},.imageExtent={W,H,1}};
    vkCmdCopyImageToBuffer(cmd,output.image,final,buffer,1,&area);
}
/* One real frame through the documented call order. Returns the image count. */
static unsigned frame(Scene *scene,float t,uint32_t epoch,uint64_t time_us,uint32_t cap,uint32_t hz) {
    draw(pixels,scene,t);
    const VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(cmd,&begin)==VK_SUCCESS);
    const VkBufferImageCopy area={.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1},.imageExtent={W,H,1}};
    edge(VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdCopyBufferToImage(cmd,buffer,output.image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&area);
    edge(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,final);
    const unsigned images=vkfi_capture_rate(&state,&resources,cmd,output.image,output.framebuffer,epoch,time_us,cap,hz);
    if(images) {
        readback(1);
        if(images==2) {
            vkfi_second(&state,&resources,cmd,output.image,output.framebuffer);
            readback(3);
        }
        vkfi_restore(&state,&resources,cmd,output.image);
    }
    readback(2);
    CHECK(vkEndCommandBuffer(cmd)==VK_SUCCESS);
    const VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};
    CHECK(vkQueueSubmit(queue,1,&submit,VK_NULL_HANDLE)==VK_SUCCESS);
    CHECK(vkQueueWaitIdle(queue)==VK_SUCCESS);
    /* The real endpoint always comes back byte for byte. */
    CHECK(!memcmp(pixels,pixels+2*BYTES,BYTES));
    return images;
}
typedef struct Area { unsigned x0,y0,x1,y1; } Area;
/* Mean and worst absolute 8-bit error against the scene at time t. */
static double compare(unsigned slot,Scene *scene,float t,Area a,unsigned *worst) {
    static uint8_t truth[BYTES];
    draw(truth,scene,t);
    double sum=0;
    unsigned peak=0,n=0;
    for(unsigned y=a.y0;y<a.y1;y++)for(unsigned x=a.x0;x<a.x1;x++)for(unsigned c=0;c<3;c++,n++) {
        const unsigned e=(unsigned)abs(pixels[(size_t)slot*BYTES+4*(y*W+x)+c]-truth[4*(y*W+x)+c]);
        sum+=e;
        if(e>peak)peak=e;
    }
    if(worst)*worst=peak;
    return sum/n;
}

static void build(const char *directory,unsigned mode) {
    const VkExtent2D size={W,H},grid=vkfi_grid_for_mode(size,mode);
    const VkImageUsageFlags colour=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags copies=VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    output=target(size,colour|copies);
    history[0]=target(size,colour|copies);
    history[1]=target(size,colour|copies);
    vectors=target(grid,colour);
    const VkSamplerCreateInfo si={.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,.magFilter=VK_FILTER_LINEAR,
        .minFilter=VK_FILTER_LINEAR,.addressModeU=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    static VkSampler sampler;
    static VkDescriptorSetLayout bindings;
    static VkDescriptorPool pool;
    static VkShaderModule vertex,motion,midpoint;
    if(!sampler) {
        CHECK(vkCreateSampler(device,&si,NULL,&sampler)==VK_SUCCESS);
        VkDescriptorSetLayoutBinding slots[3];
        for(unsigned i=0;i<3;i++)slots[i]=(VkDescriptorSetLayoutBinding){i,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,NULL};
        const VkDescriptorSetLayoutCreateInfo li={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount=3,.pBindings=slots};
        CHECK(vkCreateDescriptorSetLayout(device,&li,NULL,&bindings)==VK_SUCCESS);
        const VkPushConstantRange push={VK_SHADER_STAGE_FRAGMENT_BIT,0,VKFI_PUSH_BYTES};
        const VkPipelineLayoutCreateInfo pi={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount=1,.pSetLayouts=&bindings,.pushConstantRangeCount=1,.pPushConstantRanges=&push};
        CHECK(vkCreatePipelineLayout(device,&pi,NULL,&resources.layout)==VK_SUCCESS);
        const VkDescriptorPoolSize capacity={VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,6};
        const VkDescriptorPoolCreateInfo di={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets=2,.poolSizeCount=1,.pPoolSizes=&capacity};
        CHECK(vkCreateDescriptorPool(device,&di,NULL,&pool)==VK_SUCCESS);
        vertex=shader(directory,"test_fullscreen");
        motion=shader(directory,mixed?"frame_motion_mixed":"frame_motion");
        midpoint=shader(directory,mixed?"frame_midpoint_mixed":"frame_midpoint");
    } else CHECK(vkResetDescriptorPool(device,pool,0)==VK_SUCCESS);
    const VkPipelineLayout layout=resources.layout;
    resources=(VkfiResources){.extent=size,.grid=grid,.performance=mode==2,
        .history={history[0].image,history[1].image},.vectors=vectors.image,
        .vector_target=vectors.framebuffer,.layout=layout,.pass=pass,.final_layout=final};
    resources.estimate=pipeline(vertex,motion,grid);
    resources.interpolate=pipeline(vertex,midpoint,size);
    for(unsigned i=0;i<2;i++) {
        const VkDescriptorSetAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool=pool,.descriptorSetCount=1,.pSetLayouts=&bindings};
        CHECK(vkAllocateDescriptorSets(device,&ai,resources.sets+i)==VK_SUCCESS);
        const VkImageView views[3]={history[i^1].view,history[i].view,vectors.view};
        for(unsigned j=0;j<3;j++) {
            const VkDescriptorImageInfo image={sampler,views[j],VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            const VkWriteDescriptorSet write={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=resources.sets[i],
                .dstBinding=j,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,.pImageInfo=&image};
            vkUpdateDescriptorSets(device,1,&write,0,NULL);
        }
    }
    state=(VkfiState){0};
}
static void teardown(void) {
    vkDestroyPipeline(device,resources.estimate,NULL);
    vkDestroyPipeline(device,resources.interpolate,NULL);
    release(&output);release(&history[0]);release(&history[1]);release(&vectors);
}

static void check(unsigned mode) {
    const Area inner={48,48,W-48,H-48};
    uint64_t now=1000;
    uint32_t epoch=mode*16+1;
    unsigned worst=0;
    /* Slow pans must advance at the midpoint even for weak motion matches. */
    static const float speeds[]={16,15,9,-21,29,3,1};
    for(unsigned i=0;i<sizeof(speeds)/sizeof(*speeds);i++,epoch++) {
        pan_speed=speeds[i];
        CHECK(frame(pan,0,epoch,now,30,60)==0);
        CHECK(frame(pan,1,epoch,now+33333,30,60)==1);
        const double moved=compare(1,pan,0.5f,inner,&worst);
        const double held=compare(2,pan,0.5f,inner,NULL); /* showing the new frame early */
        printf("mode %u pan %+5.1f px: mean error %.2f (unwarped %.2f), worst %u\n",mode,speeds[i],moved,held,worst);
        if(fabsf(speeds[i])>=9 && fabsf(speeds[i])<=21)CHECK(moved<1.5 && moved<held*0.3);
        else if(fabsf(speeds[i])>21)CHECK(moved<held*0.5);
        else if(fabsf(speeds[i])==3)CHECK(moved<held*0.5);
        else CHECK(moved<=held+0.05);
        now+=200000;
    }
    /* The coarse search must still reach all four diagonal quadrants. */
    static const float diagonal[]={8,16,24,-16};
    for(unsigned i=0;i<4;i++,epoch++) {
        pan_speed=i==2?-diagonal[i]:diagonal[i];
        pan_vertical=i==1?-diagonal[i]:diagonal[i];
        CHECK(frame(pan,0,epoch,now,30,60)==0);
        CHECK(frame(pan,1,epoch,now+33333,30,60)==1);
        const double moved=compare(1,pan,0.5f,inner,NULL);
        const double held=compare(2,pan,0.5f,inner,NULL);
        printf("mode %u diagonal %.0f,%.0f: mean error %.2f (unwarped %.2f)\n",
               mode,pan_speed,pan_vertical,moved,held);
        CHECK(moved<held*(fabsf(pan_speed)>20?0.35:0.20));
        now+=200000;
    }
    pan_vertical=0;
    /* One or two 8-bit steps in either direction count as unchanged in both
     * precisions, so the real picture passes through byte for byte. Three
     * steps always blend. */
    static const int drifts[]={1,2,-2,3,-3};
    for(unsigned i=0;i<sizeof(drifts)/sizeof(*drifts);i++,epoch++) {
        drift_steps=drifts[i];
        CHECK(frame(drift,0,epoch,now,30,60)==0);
        CHECK(frame(drift,1,epoch,now+33333,30,60)==1);
        unsigned kept=0;
        for(unsigned at=0;at<W*H;at++)kept+=!memcmp(pixels+4*at,pixels+BYTES+4*at,4);
        printf("mode %u drift of %+d steps: %u of %u pixels pass through\n",mode,drift_steps,kept,(unsigned)(W*H));
        CHECK(abs(drift_steps)<3?kept==W*H:!kept);
        now+=200000;
    }
    /* Three images per interval land on thirds, in order. */
    pan_speed=18;
    CHECK(frame(pan,0,epoch,now,20,60)==0);
    CHECK(frame(pan,1,epoch,now+50000,20,60)==2);
    const double third=compare(1,pan,1.f/3.f,inner,NULL),two=compare(3,pan,2.f/3.f,inner,NULL);
    printf("mode %u thirds: mean error %.2f and %.2f\n",mode,third,two);
    CHECK(third<1.0 && two<1.0);
    CHECK(compare(1,pan,2.f/3.f,inner,NULL)>third*2 && compare(3,pan,1.f/3.f,inner,NULL)>two*2);
    now+=200000;epoch++;
    /* Beyond the search range nothing is warped. Each of the two images
     * then holds its nearer real frame, so the picture steps at an even pace. */
    pan_speed=90;
    CHECK(frame(pan,0,epoch,now,20,60)==0);
    CHECK(frame(pan,1,epoch,now+50000,20,60)==2);
    const double early=compare(1,pan,0,inner,NULL),late=compare(3,pan,1,inner,NULL);
    printf("mode %u out of range: first image %.2f from the old frame (%.2f from the new), second %.2f from the new\n",
        mode,early,compare(1,pan,1,inner,NULL),late);
    CHECK(early<3.0 && late<3.0 && compare(1,pan,1,inner,NULL)>20 && compare(3,pan,0,inner,NULL)>20);
    now+=200000;epoch++;
    /* Occlusion: the card is carried to its halfway position. The fixed
     * overlay and the distant background stay byte exact. The strip the card
     * leaves shows the background. The strip it is about to cover is the known
     * weak spot: it may show the card early but never a blend worse than that. */
    CHECK(frame(card,0,epoch,now,30,60)==0);
    CHECK(frame(card,1,epoch,now+33333,30,60)==1);
    const Area body={228,128,292,232},overlay={40,20,120,36},far={320,40,W-40,H-40};
    const Area trail={196,128,212,232},lead={296,128,320,232};
    const double carried=compare(1,card,0.5f,body,NULL);
    const double trailing=compare(1,card,0.5f,trail,NULL);
    const double leading=compare(1,card,0.5f,lead,NULL),early_card=compare(2,card,0.5f,lead,NULL);
    printf("mode %u card: body %.2f, trailing edge %.2f, leading edge %.2f (new frame %.2f)\n",
        mode,carried,trailing,leading,early_card);
    CHECK(carried<3.0 && trailing<3.0 && leading<=early_card+0.5);
    CHECK(compare(1,card,0.5f,overlay,&worst)==0 && !worst);
    CHECK(compare(1,card,0.5f,far,&worst)==0 && !worst);
    /* A still image and a cut are passed through untouched. */
    CHECK(frame(card,1,epoch,now+66666,30,60)==1);
    CHECK(!memcmp(pixels,pixels+BYTES,BYTES));
    CHECK(frame(pan,0,epoch+1,now+100000,30,60)==0);
    /* Host fixture contract: the stripes land on the half step exactly and the
     * red ramp shows each phase. Both endpoints have identical stripes there,
     * so a plain blend cannot pass. */
    CHECK(frame(chart,0,epoch+2,now+200000,30,60)==0);
    CHECK(frame(chart,1,epoch+2,now+233333,30,60)==1);
    for(unsigned y=0;y<H;y++)for(unsigned x=32;x<72;x++) {
        const uint8_t *mid=pixels+BYTES+4*(y*W+x);
        CHECK(abs(mid[0]-((int)x-8)*2)<=1 && mid[2]==(((x-8)&8)?240:16));
    }
    CHECK(frame(chart,0,epoch+3,now+400000,20,60)==0);
    CHECK(frame(chart,1,epoch+3,now+450000,20,60)==2);
    for(unsigned y=0;y<H;y++) {
        const unsigned at=4*(y*W+57);
        CHECK(abs(pixels[BYTES+at]-103)<=1 && abs(pixels[3*BYTES+at]-93)<=1);
    }
}

int main(int argc,char **argv) {
    mixed=argc==3 && !strcmp(argv[2],"--mixed");
    CHECK(argc==2 || mixed);
    const VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion=mixed?VK_API_VERSION_1_2:VK_API_VERSION_1_1};
    const VkInstanceCreateInfo ii={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VkInstance instance;
    uint32_t count=1;
    if(vkCreateInstance(&ii,NULL,&instance)!=VK_SUCCESS)return 77;
    const VkResult found=vkEnumeratePhysicalDevices(instance,&count,&physical);
    if((found!=VK_SUCCESS && found!=VK_INCOMPLETE) || !count)return 77;
    VkQueueFamilyProperties families[16];
    uint32_t family=0,family_count=16;
    vkGetPhysicalDeviceQueueFamilyProperties(physical,&family_count,families);
    while(family<family_count && !(families[family].queueFlags&VK_QUEUE_GRAPHICS_BIT))family++;
    if(family==family_count)return 77;
    const float priority=1;
    const VkDeviceQueueCreateInfo qi={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex=family,.queueCount=1,.pQueuePriorities=&priority};
    VkPhysicalDeviceShaderFloat16Int8Features half_features={
        .sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    if(mixed) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(physical,&props);
        if(props.apiVersion<VK_API_VERSION_1_2)return 77;
        VkPhysicalDeviceFeatures2 features={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&half_features};
        vkGetPhysicalDeviceFeatures2(physical,&features);
        if(!half_features.shaderFloat16)return 77;
        half_features.shaderInt8=VK_FALSE;
    }
    const VkDeviceCreateInfo di={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.queueCreateInfoCount=1,
        .pQueueCreateInfos=&qi,.pNext=mixed?&half_features:NULL};
    if(vkCreateDevice(physical,&di,NULL,&device)!=VK_SUCCESS)return 77;
    vkGetDeviceQueue(device,family,0,&queue);
    const VkAttachmentDescription attachment={.format=format,.samples=VK_SAMPLE_COUNT_1_BIT,
        .loadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE,.storeOp=VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE,.stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,.finalLayout=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference reference={0,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription subpass={.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount=1,.pColorAttachments=&reference};
    const VkRenderPassCreateInfo ri={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,.attachmentCount=1,
        .pAttachments=&attachment,.subpassCount=1,.pSubpasses=&subpass};
    CHECK(vkCreateRenderPass(device,&ri,NULL,&pass)==VK_SUCCESS);
    const VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=4*BYTES,
        .usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(device,&bi,NULL,&buffer)==VK_SUCCESS);
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device,buffer,&req);
    const VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=req.size,
        .memoryTypeIndex=memory_type(req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    VkDeviceMemory memory;
    CHECK(vkAllocateMemory(device,&ai,NULL,&memory)==VK_SUCCESS);
    CHECK(vkBindBufferMemory(device,buffer,memory,0)==VK_SUCCESS);
    CHECK(vkMapMemory(device,memory,0,VK_WHOLE_SIZE,0,(void **)&pixels)==VK_SUCCESS);
    const VkCommandPoolCreateInfo pi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,.queueFamilyIndex=family};
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(device,&pi,NULL,&pool)==VK_SUCCESS);
    const VkCommandBufferAllocateInfo ci={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool=pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
    CHECK(vkAllocateCommandBuffers(device,&ci,&cmd)==VK_SUCCESS);
    for(unsigned mode=0;mode<3;mode++) {
        build(argv[1],mode);
        check(mode);
        teardown();
    }
    puts("GPU interpolation passed pan, drift, thirds, out-of-range, occlusion, overlay, still and cut checks");
    return 0;
}
