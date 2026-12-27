/* Optional GPU regression. Builds the resources with vkfi_create on any
 * Vulkan device (a software rasterizer is enough), feeds synthetic frames
 * with a known intermediate image and checks what the shaders reconstruct.
 * With --mixed the FP32 build interpolates every pair as well and both have
 * to agree. Without it the CPU copy that trains the network (tools/) has to
 * agree. Exit code 77 tells CTest that no usable device exists. */
#include "vkfi.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#ifdef __GNUC__
#pragma GCC diagnostic ignored "-Wunused-function" /* the training half */
#endif
#include "tools/network.h"

#define CHECK(x) do { if(!(x)) { fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,#x); exit(1); } } while(0)
#ifdef VKFI_BENCH
enum { W=1280, H=720, BYTES=W*H*4 };
#else
enum { W=640, H=360, BYTES=W*H*4 };
#endif
static VkFormat format=VK_FORMAT_R8G8B8A8_UNORM;
static const VkImageLayout final=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

static VkPhysicalDevice physical;
static VkDevice device;
static VkQueue queue;
static VkCommandBuffer cmd;
static VkBuffer buffer;
/* [0] upload, [1] first image, [2] restored, [3] second image, [4] and [5]
 * the first and second image of the FP32 build in a mixed run */
enum { SLOTS=6 };
static uint8_t *pixels;
static struct { VkImage image; VkDeviceMemory memory; VkImageView view; VkFramebuffer framebuffer; } output;
static VkfiResources resources,reference; /* reference: the FP32 build */
static VkfiShaders shaders,reference_shaders;
static VkfiState state,reference_state;
static bool mixed;
static VkPipeline control_search,control_refine;
static bool vary_alpha;

static uint32_t memory_type(uint32_t bits,VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties p;
    vkGetPhysicalDeviceMemoryProperties(physical,&p);
    for(uint32_t i=0;i<p.memoryTypeCount;i++)
        if((bits&(1u<<i)) && (p.memoryTypes[i].propertyFlags&flags)==flags)return i;
    CHECK(!"memory type");
    return 0;
}
static VkShaderModule shader(const char *directory,const char *name,const char *build) {
    char path[1024];
    CHECK(snprintf(path,sizeof(path),"%s/%s%s.spv",directory,name,build)<(int)sizeof(path));
    FILE *f=fopen(path,"rb");
    CHECK(f);
    static uint32_t words[65536];
    const size_t n=fread(words,1,sizeof(words),f);
    fclose(f);
    CHECK(n && n<sizeof(words) && n%4==0);
    const VkShaderModuleCreateInfo info={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=n,.pCode=words};
    VkShaderModule module;
    CHECK(vkCreateShaderModule(device,&info,NULL,&module)==VK_SUCCESS);
    return module;
}
static VkfiShaders load_shaders(const char *directory,const char *build) {
    return (VkfiShaders){.vertex=shader(directory,"test_fullscreen",""),
        .pyramid=shader(directory,"frame_pyramid",build),.search=shader(directory,"frame_search",build),
        .refine=shader(directory,"frame_refine",build),.propagate=shader(directory,"frame_propagate",build),
        .objects=shader(directory,"frame_objects",build),.filter=shader(directory,"frame_filter",build),
        .flow=shader(directory,"frame_flow",build),.context=shader(directory,"frame_context",build),
        .network=shader(directory,"frame_network",build),.midpoint=shader(directory,"frame_midpoint",build)};
}
static void destroy_shaders(const VkfiShaders *s) {
    const VkShaderModule modules[]={s->vertex,s->pyramid,s->search,s->refine,s->propagate,s->objects,
                                    s->filter,s->flow,s->context,s->network,s->midpoint};
    for(unsigned i=0;i<sizeof(modules)/sizeof(*modules);i++)vkDestroyShaderModule(device,modules[i],NULL);
}

/* ---- Scenes: callbacks return 0..1 per channel at a continuous time ---- */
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
typedef float Pattern(float x,float y,unsigned channel);
/* Smooth, mostly low-frequency noise. */
static float smooth(float x,float y,unsigned c) { return texture(x,y,1+c); }
/* Sharp, high-frequency detail: a facade of 16x12 cells whose windows have
 * hard edges, a one-pixel mullion, their own colour and a reflection, on a
 * wall of unfiltered 3x2 pixel blocks with broadband 4 pixel noise on top.
 * (A thin line crossing a perfectly flat area would leave pixels identical
 * in both real frames, which pass through unchanged by design.) */
static float sharp(float x,float y,unsigned c) {
    const int cx=(int)floorf(x/16.f),cy=(int)floorf(y/12.f);
    const float fx=x-16.f*(float)cx,fy=y-12.f*(float)cy;
    if(fx>=3 && fx<13 && fy>=2 && fy<9)
        return fx>=7 && fx<8 ? 0.08f : 0.15f+0.6f*lattice(cx,cy,40+c)+0.2f*octave(x,y,3,45+c);
    return 0.3f+0.35f*lattice((int)floorf(x/3.f),(int)floorf(y/2.f),50+c)+0.25f*octave(x,y,4,60+c);
}
/* A dark scene: the sharp facade and smooth shading squeezed into about
 * 4 to 40 of 255, as in a night level. */
static float dark(float x,float y,unsigned c) {
    return 0.015f+0.09f*sharp(x,y,c)+0.06f*(texture(x,y,21+c)-0.1f);
}
/* Haze: low-contrast mid grey of about 105 to 140 of 255 with fine detail. */
static float haze(float x,float y,unsigned c) {
    return 0.41f+0.08f*(texture(x,y,31+c)-0.1f)+0.06f*sharp(x*0.7f,y*0.7f,c+1);
}
static Pattern *pattern=smooth;
static float pan_speed,pan_vertical;
static void pan(float x,float y,float t,float rgb[3]) {
    const float u=x-pan_speed*t,v=y-pan_vertical*t;
    for(unsigned c=0;c<3;c++)rgb[c]=pattern(u,v,c);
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
/* The same over a panning, high-frequency background: the camera follows a
 * slower textured sprite, so both layers move and the sprite occludes. */
static void chase(float x,float y,float t,float rgb[3]) {
    const float left=220.f+10.f*t;
    if(x>=left && x<left+120.f && y>=100 && y<250) {
        rgb[0]=0.85f;rgb[1]=texture(x-left,y,8);rgb[2]=sharp(x-left,y,2)*0.5f;
        return;
    }
    for(unsigned c=0;c<3;c++)rgb[c]=sharp(x+40.f*t,y,c);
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
/* Two unrelated pictures without an epoch change (an unannounced cut). */
static void cut(float x,float y,float t,float rgb[3]) {
    for(unsigned c=0;c<3;c++)rgb[c]=t<0.5f?texture(x,y,70+c):sharp(x*1.3f+7.f,y*0.9f,c+3);
}
/* ---- Stress scenes: the flow of the surface seen at t=1/2 is known, so a
 * bilinear warp with the exact flow shows what warping can reach. The
 * training scenes (tools/scenes.h) share neither code nor seeds with them. */
typedef void Flow(float x,float y,float v[2]);
/* Smooth shading with medium detail. */
static float mixed_detail(float x,float y,unsigned c) {
    return 0.6f*texture(x,y,81+c)+0.36f*sharp(x*0.5f,y*0.5f,c);
}
/* A dolly about an off-centre point: x(t)=c+u*(1+k*t), so neighbouring 8
 * pixel tiles differ by 8k pixels. */
static float zoom_rate;
static const float zoom_x=300.f,zoom_y=170.f;
static void zoom(float x,float y,float t,float rgb[3]) {
    const float k=1.f+zoom_rate*t;
    for(unsigned c=0;c<3;c++)rgb[c]=mixed_detail(zoom_x+(x-zoom_x)/k,zoom_y+(y-zoom_y)/k,c);
}
static void zoom_flow(float x,float y,float v[2]) {
    const float k=zoom_rate/(1.f+0.5f*zoom_rate);
    v[0]=(x-zoom_x)*k;v[1]=(y-zoom_y)*k;
}
/* A camera roll by `spin` radians per interval about a point in the picture. */
static float spin;
static void roll(float x,float y,float t,float rgb[3]) {
    const float cs=cosf(-spin*t),sn=sinf(-spin*t),dx=x-330.f,dy=y-180.f;
    for(unsigned c=0;c<3;c++)rgb[c]=mixed_detail(330.f+cs*dx-sn*dy,180.f+sn*dx+cs*dy,c);
}
static void roll_flow(float x,float y,float v[2]) {
    /* The chord between the positions half an angle before and after. */
    const float dx=x-330.f,dy=y-180.f,k=2.f*sinf(0.5f*spin);
    v[0]=-k*dy;v[1]=k*dx;
}
/* A small or medium object that moves fast on its own over a panning,
 * detailed background. Its parts, rings and grain give it structure at
 * every scale, like a character or a vehicle. */
static float object_size,object_vx,object_vy,ground_vx,ground_vy;
static bool on_object(float x,float y,float t,float *u,float *v) {
    *u=x-320.f-object_vx*(t-0.5f);*v=y-180.f-object_vy*(t-0.5f);
    return fabsf(*u)<0.5f*object_size && fabsf(*v)<0.5f*object_size;
}
static void object(float x,float y,float t,float rgb[3]) {
    float u,v;
    if(on_object(x,y,t,&u,&v)) {
        const float part=u*v>0?0.75f:0.2f,ring=fmodf(fabsf(u)+fabsf(v),16.f)<8.f?0.12f:0.f;
        const float shade=0.15f*texture(u*1.2f+11.f,v*1.2f,91),grain=0.06f*octave(u,v,3,94);
        rgb[0]=part+shade+ring+grain;rgb[1]=0.7f*part+shade+grain;rgb[2]=0.3f*part+ring+grain;
        return;
    }
    for(unsigned c=0;c<3;c++)rgb[c]=0.8f*sharp(x-ground_vx*t,y-ground_vy*t,c)+0.1f*texture(x-ground_vx*t,y-ground_vy*t,93+c);
}
static void object_flow(float x,float y,float v[2]) {
    float u,w;
    const bool on=on_object(x,y,0.5f,&u,&w);
    v[0]=on?object_vx:ground_vx;v[1]=on?object_vy:ground_vy;
}
/* A pan while gain and lift ramp up, as when leaving a tunnel. */
static void exposure(float x,float y,float t,float rgb[3]) {
    for(unsigned c=0;c<3;c++)rgb[c]=(0.8f+0.3f*t)*mixed_detail(x-34.f*t,y+6.f*t,c)+0.04f*t;
}
static void exposure_flow(float x,float y,float v[2]) { (void)x;(void)y;v[0]=34.f;v[1]=-6.f; }
static void pan_flow(float x,float y,float v[2]) { (void)x;(void)y;v[0]=pan_speed;v[1]=pan_vertical; }
static void draw(uint8_t *out,Scene *scene,float t) {
    for(unsigned y=0;y<H;y++)for(unsigned x=0;x<W;x++) {
        float rgb[3];
        scene((float)x+0.5f,(float)y+0.5f,t,rgb);
        for(unsigned c=0;c<3;c++) {
            const float v=rgb[c]<0?0:rgb[c]>1?1:rgb[c];
            out[4*(y*W+x)+c]=(uint8_t)(v*255.f+0.5f);
        }
        out[4*(y*W+x)+3]=vary_alpha?(uint8_t)(x+3*y+(unsigned)((t+1)*37)):255;
    }
}

/* ---- Recording ---- */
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
/* Difference of the two shader builds in a mixed run, per image. */
static struct { double sum,worst; unsigned images; } builds;
static void compare_builds(unsigned images) {
    for(unsigned i=0;i<images;i++) {
        const uint8_t *a=pixels+(size_t)(i?3:1)*BYTES,*b=pixels+(size_t)(4+i)*BYTES;
        double sum=0;
        for(size_t j=0;j<BYTES;j++)sum+=abs(a[j]-b[j]);
        sum/=W*H*3;
        builds.sum+=sum;builds.images++;
        if(sum>builds.worst)builds.worst=sum;
        CHECK(sum<3.0);
    }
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
    if(mixed) {
        /* The output holds the real frame again, so the FP32 build starts
         * from the same bytes. */
        CHECK(vkfi_capture_rate(&reference_state,&reference,cmd,output.image,output.framebuffer,epoch,time_us,cap,hz)==images);
        if(images) {
            readback(4);
            if(images==2) {
                vkfi_second(&reference_state,&reference,cmd,output.image,output.framebuffer);
                readback(5);
            }
            vkfi_restore(&reference_state,&reference,cmd,output.image);
        }
    }
    CHECK(vkEndCommandBuffer(cmd)==VK_SUCCESS);
    const VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};
    CHECK(vkQueueSubmit(queue,1,&submit,VK_NULL_HANDLE)==VK_SUCCESS);
    CHECK(vkQueueWaitIdle(queue)==VK_SUCCESS);
    /* The real endpoint always comes back byte for byte. */
    CHECK(!memcmp(pixels,pixels+2*BYTES,BYTES));
    if(mixed)compare_builds(images);
    return images;
}
/* A mip level of a 16-bit float image of the pipeline. */
static void read_image(VkImage image,unsigned mip,Map *o) {
    static uint8_t keep[BYTES];
    const size_t n=(size_t)o->w*(size_t)o->h*(size_t)o->c;
    CHECK(2*n<=sizeof(keep));
    memcpy(keep,pixels,sizeof(keep));
    const VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(cmd,&begin)==VK_SUCCESS);
    VkImageMemoryBarrier b=vkfi_edge(image,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,0,VK_ACCESS_TRANSFER_READ_BIT);
    b.subresourceRange.baseMipLevel=mip;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,NULL,0,NULL,1,&b);
    const VkBufferImageCopy area={.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,mip,0,1},.imageExtent={(uint32_t)o->w,(uint32_t)o->h,1}};
    vkCmdCopyImageToBuffer(cmd,image,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,buffer,1,&area);
    b.srcAccessMask=0;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;b.newLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,0,NULL,0,NULL,1,&b);
    CHECK(vkEndCommandBuffer(cmd)==VK_SUCCESS);
    const VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};
    CHECK(vkQueueSubmit(queue,1,&submit,VK_NULL_HANDLE)==VK_SUCCESS);
    CHECK(vkQueueWaitIdle(queue)==VK_SUCCESS);
    for(size_t i=0;i<n;i++) {
        const uint16_t u=((const uint16_t *)pixels)[i];
        const int e=(u>>10)&31,m=u&1023;
        CHECK(e!=31); /* NaN or infinity */
        o->p[i]=(u>>15?-1.f:1.f)*(e?ldexpf(1.f+(float)m/1024.f,e-15):ldexpf((float)m/1024.f,-14));
    }
    memcpy(pixels,keep,sizeof(keep));
}

/* ---- Measurements ---- */
typedef struct Area { unsigned x0,y0,x1,y1; } Area;
static const Area inner={48,48,W-48,H-48};
static uint8_t truth[BYTES];
/* Mean and worst absolute 8-bit error against the scene at time t. */
static double compare(unsigned slot,Scene *scene,float t,Area a,unsigned *worst) {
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
/* Share of moving pixels (truth at least 6 steps from the newer real frame
 * in some channel) that the image shows as that real frame anyway (within
 * two steps in every channel). Pixels whose two real frames agree within two
 * steps pass through by design and are not counted. Uses the truth of the
 * last compare call and the older frame drawn by the caller. */
static uint8_t older[BYTES];
static double stuck(unsigned slot,Area a) {
    unsigned moving=0,held=0;
    for(unsigned y=a.y0;y<a.y1;y++)for(unsigned x=a.x0;x<a.x1;x++) {
        const uint8_t *now=pixels+4*(y*W+x),*out=pixels+(size_t)slot*BYTES+4*(y*W+x),*ref=truth+4*(y*W+x);
        const uint8_t *old=older+4*(y*W+x);
        bool far=false,same=true,changed=false;
        for(unsigned c=0;c<3;c++) {
            far=far || abs(ref[c]-now[c])>=6;
            same=same && abs(out[c]-now[c])<=2;
            changed=changed || abs(old[c]-now[c])>2;
        }
        far=far && changed;
        moving+=far?1u:0u;
        held+=far && same?1u:0u;
    }
    return moving?100.0*held/moving:0;
}
static double held(Scene *scene,float t,Area a) { return compare(2,scene,t,a,NULL); }
/* Error of an oracle: the two-sided bilinear warp with the exact vector of
 * a pan, the best any warping interpolator can do on point-sampled detail. */
static uint8_t endpoints[3][BYTES];
static float bilinear(const uint8_t *image,float x,float y,unsigned c) {
    x-=0.5f;y-=0.5f;
    x=x<0?0:x>W-1?W-1:x;y=y<0?0:y>H-1?H-1:y;
    const unsigned x0=(unsigned)x,y0=(unsigned)y,x1=x0+1<W?x0+1:x0,y1=y0+1<H?y0+1:y0;
    const float tx=x-(float)x0,ty=y-(float)y0;
    const float a=image[4*(y0*W+x0)+c],b=image[4*(y0*W+x1)+c],d=image[4*(y1*W+x0)+c],e=image[4*(y1*W+x1)+c];
    return (a+(b-a)*tx)*(1-ty)+(d+(e-d)*tx)*ty;
}
static double oracle(Scene *scene,float dx,float dy,float f,Area a) {
    draw(endpoints[0],scene,0);
    draw(endpoints[1],scene,1);
    draw(truth,scene,f);
    double sum=0;
    unsigned n=0;
    for(unsigned y=a.y0;y<a.y1;y++)for(unsigned x=a.x0;x<a.x1;x++)for(unsigned c=0;c<3;c++,n++) {
        const float px=(float)x+0.5f,py=(float)y+0.5f;
        const float v=(1-f)*bilinear(endpoints[0],px-f*dx,py-f*dy,c)+f*bilinear(endpoints[1],px+(1-f)*dx,py+(1-f)*dy,c);
        sum+=fabsf(floorf(v+0.5f)-truth[4*(y*W+x)+c]);
    }
    return sum/n;
}

/* The same warp for any flow, kept as an image in endpoints[2]. */
static double flow_oracle(Scene *scene,Flow *flow,float f,Area a) {
    draw(endpoints[0],scene,0);
    draw(endpoints[1],scene,1);
    draw(truth,scene,f);
    double sum=0;
    unsigned n=0;
    for(unsigned y=a.y0;y<a.y1;y++)for(unsigned x=a.x0;x<a.x1;x++) {
        const float px=(float)x+0.5f,py=(float)y+0.5f;
        float v[2];
        flow(px,py,v);
        for(unsigned c=0;c<3;c++,n++) {
            const float o=floorf((1-f)*bilinear(endpoints[0],px-f*v[0],py-f*v[1],c)+
                                 f*bilinear(endpoints[1],px+(1-f)*v[0],py+(1-f)*v[1],c)+0.5f);
            endpoints[2][4*(y*W+x)+c]=(uint8_t)o;
            sum+=fabsf(o-truth[4*(y*W+x)+c]);
        }
    }
    return sum/n;
}
/* Mean step between neighbouring pixels, as a share of the true picture's. */
static double crispness(const uint8_t *image,Area a) {
    double own=0,ideal=0;
    for(unsigned y=a.y0;y+1<a.y1;y++)for(unsigned x=a.x0;x+1<a.x1;x++)for(unsigned c=0;c<3;c++) {
        const size_t i=4*(y*W+x)+c;
        own+=abs(image[i+4]-image[i])+abs(image[i+4*W]-image[i]);
        ideal+=abs(truth[i+4]-truth[i])+abs(truth[i+4*W]-truth[i]);
    }
    return 100.0*own/ideal;
}
/* Error next to the borders of the 8 pixel tiles against the error inside
 * them. Blocky vectors show as a ratio well above 1. */
static double seams(const uint8_t *image,Area a) {
    double sum[2]={0,0};
    unsigned n[2]={0,0};
    for(unsigned y=a.y0;y<a.y1;y++)for(unsigned x=a.x0;x<a.x1;x++) {
        const unsigned border=(x+1)%8<2 || (y+1)%8<2;
        for(unsigned c=0;c<3;c++)sum[border]+=abs(image[4*(y*W+x)+c]-truth[4*(y*W+x)+c]);
        n[border]+=3;
    }
    return (sum[1]/n[1]+0.1)/(sum[0]/n[0]+0.1);
}
/* Share of pixels more than 12 steps outside the range of the true 3x3
 * neighbourhood: ringing. */
static double overshoot(const uint8_t *image,Area a) {
    unsigned over=0,n=0;
    for(unsigned y=a.y0;y<a.y1;y++)for(unsigned x=a.x0;x<a.x1;x++,n++) {
        bool bad=false;
        for(unsigned c=0;c<3;c++) {
            int low=255,high=0;
            for(unsigned k=0;k<9;k++) {
                const int v=truth[4*((y+k/3-1)*W+x+k%3-1)+c];
                low=v<low?v:low;high=v>high?v:high;
            }
            const int v=image[4*(y*W+x)+c];
            bad=bad || v>high+12 || v<low-12;
        }
        over+=bad;
    }
    return 100.0*over/n;
}

typedef struct Totals { double moved,unwarped,stuck; unsigned scenes; } Totals;
static Totals totals[3];
static uint64_t now_us=1000;
static uint32_t epoch=1;

/* Diagnostics, off unless VKFI_TEST_DEBUG names a field (coarsest, rough,
 * coarse, found, fine, motion or flow): an error map per 8x12 pixels and the
 * field after each pair. VKFI_TEST_DENSE=x,y prints a window of it. */
static void debug(unsigned slot) {
    const char *which=getenv("VKFI_TEST_DEBUG");
    if(!which)return;
    for(unsigned by=0;by<H;by+=12) {
        for(unsigned bx=0;bx<W;bx+=8) {
            double e=0;
            for(unsigned y=by;y<by+12 && y<H;y++)for(unsigned x=bx;x<bx+8;x++)for(unsigned c=0;c<3;c++)
                e+=abs(pixels[(size_t)slot*BYTES+4*(y*W+x)+c]-truth[4*(y*W+x)+c]);
            e/=8*12*3;
            putchar(e<1?'.':e<3?':':e<8?'o':e<20?'O':'#');
        }
        putchar('\n');
    }
    const struct { const char *name; VkImage image; VkExtent2D size; } fields[]={
        {"coarsest",resources.coarsest,vkfi_level(resources.extent,4)},{"rough",resources.rough,vkfi_level(resources.extent,3)},
        {"coarse",resources.coarse,vkfi_level(resources.extent,3)},{"found",resources.found,vkfi_level(resources.extent,3)},
        {"fine",resources.fine,resources.grid},{"motion",resources.motion[state.current],resources.grid},
        {"flow",resources.field,vkfi_level(resources.extent,1)}};
    unsigned x0=0,y0=0;
    const bool dense=getenv("VKFI_TEST_DENSE") && sscanf(getenv("VKFI_TEST_DENSE"),"%u,%u",&x0,&y0)==2;
    for(unsigned i=0;i<sizeof(fields)/sizeof(*fields);i++) {
        if(strcmp(which,fields[i].name))continue;
        const VkExtent2D g=fields[i].size;
        Map v=map_new((int)g.width,(int)g.height,4);
        read_image(fields[i].image,0,&v);
        const unsigned nx=dense?1:g.width/12+1,ny=dense?1:g.height/12+1;
        for(unsigned y=y0;y<g.height && y<y0+12*ny;y+=ny) {
            for(unsigned x=x0;x<g.width && x<x0+12*nx;x+=nx) {
                const float *t=texel(&v,(int)x,(int)y);
                printf("%6.1f,%6.1f|%6.1f,%6.1f ",t[0],t[1],t[2],t[3]);
            }
            putchar('\n');
        }
        map_free(&v);
    }
}
/* One pair of real frames 1/30 s apart and the midpoint between them. */
static double pair(Scene *scene,unsigned mode,const char *name,double *unwarped,double *share) {
    CHECK(frame(scene,0,epoch,now_us,30,60)==0);
    CHECK(frame(scene,1,epoch,now_us+33333,30,60)==1);
    unsigned worst;
    draw(older,scene,0);
    const double moved=compare(1,scene,0.5f,inner,&worst);
    const double s=stuck(1,inner);
    debug(1);
    const double h=held(scene,0.5f,inner);
    printf("mode %u %-26s mean error %5.2f (unwarped %5.2f, %4.1f%%), worst %3u, stuck at newer frame %5.2f%%\n",
           mode,name,moved,h,100.0*moved/h,worst,s);
    totals[mode].moved+=moved;totals[mode].unwarped+=h;totals[mode].stuck+=s;totals[mode].scenes++;
    if(unwarped)*unwarped=h;
    if(share)*share=s;
    now_us+=200000;epoch++;
    return moved;
}
static double pan_pair(Pattern *p,float dx,float dy,unsigned mode,double *unwarped,double *share,double *ideal) {
    char name[64];
    pattern=p;pan_speed=dx;pan_vertical=dy;
    snprintf(name,sizeof(name),"%s pan %+.0f,%+.0f px:",p==smooth?"smooth":p==sharp?"sharp":p==dark?"dark":"haze",dx,dy);
    const double moved=pair(pan,mode,name,unwarped,share);
    if(ideal) {
        *ideal=oracle(pan,dx,dy,0.5f,inner);
        printf("mode %u %-26s exact-vector bilinear warp %5.2f\n",mode,"",*ideal);
    }
    return moved;
}

static void check(unsigned mode) {
    double h,s;
    /* Slow and medium pans of smooth detail. */
    static const float speeds[]={16,15,9,-21,29,3,1};
    for(unsigned i=0;i<sizeof(speeds)/sizeof(*speeds);i++) {
        const double moved=pan_pair(smooth,speeds[i],0,mode,&h,&s,NULL);
        const float v=fabsf(speeds[i]);
        if(v>=9)CHECK(moved<1.5 && moved<h*0.15 && s<1.0);
        else if(v==3)CHECK(moved<h*0.5);
        else CHECK(moved<=h+0.05);
    }
    /* Large pans and diagonals, far beyond the former 30 pixel cap. */
    static const float large[][2]={{48,0},{80,0},{120,0},{-150,0},{8,8},{16,-16},{-24,24},{64,48},{80,-60},{-110,40}};
    for(unsigned i=0;i<sizeof(large)/sizeof(*large);i++) {
        const double moved=pan_pair(smooth,large[i][0],large[i][1],mode,&h,&s,NULL);
        CHECK(moved<h*0.15 && moved<2.5 && s<1.5);
    }
    /* Sharp, high-frequency detail at small, medium and large pans. */
    static const float detail[][2]={{6,0},{-13,0},{26,0},{55,-20},{90,0},{-130,30}};
    for(unsigned i=0;i<sizeof(detail)/sizeof(*detail);i++) {
        double ideal;
        const double moved=pan_pair(sharp,detail[i][0],detail[i][1],mode,&h,&s,&ideal);
        CHECK(moved<ideal*1.25+0.5 && moved<h*0.3 && s<2.0);
    }
    /* Dark and hazy low-contrast scenes must be tracked, not held. */
    static const float faint[][2]={{20,0},{-60,0},{110,-30}};
    for(unsigned i=0;i<sizeof(faint)/sizeof(*faint);i++) {
        double ideal;
        const double moved=pan_pair(dark,faint[i][0],faint[i][1],mode,&h,&s,&ideal);
        CHECK(moved<ideal*1.25+0.6 && moved<h*0.3 && s<2.0);
    }
    {
        double ideal;
        const double moved=pan_pair(haze,35,10,mode,&h,&s,&ideal);
        CHECK(moved<ideal*1.25+0.6 && moved<h*0.3 && s<2.0);
    }
    pattern=smooth;pan_vertical=0;

    /* A sustained fast pan over three real frames also starts the later
     * pairs from the previous vectors. */
    pan_speed=140;
    CHECK(frame(pan,0,epoch,now_us,30,60)==0);
    for(unsigned k=1;k<=3;k++) {
        CHECK(frame(pan,(float)k,epoch,now_us+33333ull*k,30,60)==1);
        const double moved=compare(1,pan,(float)k-0.5f,inner,NULL),before=held(pan,(float)k-0.5f,inner);
        printf("mode %u sustained 140 px pan, pair %u: mean error %.2f (unwarped %.2f)\n",mode,k,moved,before);
        CHECK(moved<before*0.15);
    }
    now_us+=400000;epoch++;

    /* One or two 8-bit steps in either direction count as unchanged in both
     * precisions, so the real picture passes through byte for byte. Three
     * steps always blend instead. */
    static const int drifts[]={1,2,-2,3,-3};
    for(unsigned i=0;i<sizeof(drifts)/sizeof(*drifts);i++,epoch++) {
        drift_steps=drifts[i];
        CHECK(frame(drift,0,epoch,now_us,30,60)==0);
        CHECK(frame(drift,1,epoch,now_us+33333,30,60)==1);
        unsigned kept=0;
        for(unsigned at=0;at<W*H;at++)kept+=!memcmp(pixels+4*at,pixels+BYTES+4*at,4);
        printf("mode %u drift of %+d steps: %u of %u pixels pass through\n",mode,drift_steps,kept,(unsigned)(W*H));
        if(getenv("VKFI_TEST_DEBUG") && abs(drift_steps)>=3)
            for(unsigned at=0,shown=0;at<W*H && shown<20;at++)
                if(!memcmp(pixels+4*at,pixels+BYTES+4*at,4)) {
                    printf("  kept at %u,%u: now %u,%u,%u older",at%W,at/W,pixels[4*at],pixels[4*at+1],pixels[4*at+2]);
                    draw(older,drift,0);
                    printf(" %u,%u,%u\n",older[4*at],older[4*at+1],older[4*at+2]);
                    shown++;
                }
        if(getenv("VKFI_TEST_DEBUG") && abs(drift_steps)>=3)debug(1);
        /* A small vector may land on an equal value by coincidence. */
        CHECK(abs(drift_steps)<3?kept==W*H:kept<=W*H/10000);
        now_us+=200000;
    }

    /* Three images per interval land on thirds, in order, for medium and
     * large pans. */
    static const float thirds[]={18,-75};
    for(unsigned i=0;i<2;i++,epoch++) {
        pan_speed=thirds[i];
        CHECK(frame(pan,0,epoch,now_us,20,60)==0);
        CHECK(frame(pan,1,epoch,now_us+50000,20,60)==2);
        const double third=compare(1,pan,1.f/3.f,inner,NULL),two=compare(3,pan,2.f/3.f,inner,NULL);
        const double h1=compare(1,pan,2.f/3.f,inner,NULL),h2=compare(3,pan,1.f/3.f,inner,NULL);
        printf("mode %u thirds at %+.0f px: mean error %.2f and %.2f (swapped phases %.2f and %.2f)\n",
               mode,pan_speed,third,two,h1,h2);
        CHECK(third<(i?2.0:1.0) && two<(i?2.0:1.0));
        CHECK(h1>third*2 && h2>two*2);
        now_us+=200000;
    }

    /* Beyond the search range, and across an unannounced cut, nothing is
     * warped. Each of the two images then holds its nearer real frame, so
     * the picture steps at an even pace. */
    for(unsigned i=0;i<2;i++,epoch++) {
        Scene *scene=i?cut:pan;
        pan_speed=420;
        CHECK(frame(scene,0,epoch,now_us,20,60)==0);
        CHECK(frame(scene,1,epoch,now_us+50000,20,60)==2);
        const double early=compare(1,scene,0,inner,NULL),late=compare(3,scene,1,inner,NULL);
        debug(1);
        const double wrong=compare(1,scene,1,inner,NULL),wrong2=compare(3,scene,0,inner,NULL);
        printf("mode %u %s: first image %.2f from the old frame (%.2f from the new), second %.2f from the new\n",
            mode,i?"unannounced cut":"out of range (420 px)",early,wrong,late);
        CHECK(early<3.0 && late<3.0 && wrong>20 && wrong2>20);
        now_us+=200000;
    }

    /* Occlusion: the card is carried to its halfway position, the strip it
     * leaves shows the background from the newer frame and the strip it is
     * about to cover shows it from the older frame. The fixed overlay and
     * the distant background stay byte exact. */
    for(unsigned phases=0;phases<2;phases++,epoch++) {
        const float f=phases?1.f/3.f:0.5f;
        CHECK(frame(card,0,epoch,now_us,phases?20:30,60)==0);
        CHECK(frame(card,1,epoch,now_us+(phases?50000:33333),phases?20:30,60)==1+phases);
        const float left=200.f+24.f*f;
        const Area body={(unsigned)left+8,128,(unsigned)left+88,232},overlay={40,20,120,36},far={330,40,W-40,H-40};
        const Area trail={196,128,(unsigned)left,232},lead={(unsigned)left+84,128,232+96,232};
        const double carried=compare(1,card,f,body,NULL),body_held=held(card,f,body);
        const double trailing=compare(1,card,f,trail,NULL),trail_held=held(card,f,trail);
        const double leading=compare(1,card,f,lead,NULL),lead_held=held(card,f,lead);
        draw(older,card,0);
        compare(1,card,f,lead,NULL);
        const double share=stuck(1,lead);
        debug(1);
        printf("mode %u card at phase %.2f: body %.2f (unwarped %.2f), trailing edge %.2f (%.2f), "
               "leading edge %.2f (%.2f), stuck %.1f%%\n",mode,f,carried,body_held,trailing,trail_held,leading,lead_held,share);
        CHECK(carried<2.0 && carried<body_held*0.2);
        CHECK(trailing<3.0 && leading<3.0 && leading<lead_held*0.15);
        unsigned worst;
        CHECK(compare(1,card,f,overlay,&worst)==0 && !worst);
        CHECK(compare(1,card,f,far,&worst)==0 && !worst);
        if(phases) {
            const double second=compare(3,card,2.f/3.f,body,NULL);
            printf("mode %u card at phase 0.67: body %.2f\n",mode,second);
            CHECK(second<2.0);
        }
        now_us+=200000;
    }
    /* Both layers move: a sprite followed by the camera over sharp detail. */
    {
        CHECK(frame(chase,0,epoch,now_us,30,60)==0);
        CHECK(frame(chase,1,epoch,now_us+33333,30,60)==1);
        const Area sprite={233,108,337,242},edges={180,100,460,250};
        const double body=compare(1,chase,0.5f,sprite,NULL),body_held=held(chase,0.5f,sprite);
        const double around=compare(1,chase,0.5f,edges,NULL),around_held=held(chase,0.5f,edges);
        const double all=compare(1,chase,0.5f,inner,NULL),all_held=held(chase,0.5f,inner);
        printf("mode %u chase: sprite %.2f (unwarped %.2f), sprite edges %.2f (%.2f), picture %.2f (%.2f)\n",
               mode,body,body_held,around,around_held,all,all_held);
        CHECK(body<body_held*0.3 && around<around_held*0.3 && all<all_held*0.2);
        now_us+=200000;epoch++;
    }
    /* A still image and a cut are passed through untouched. */
    CHECK(frame(card,0,epoch,now_us,30,60)==0);
    CHECK(frame(card,0,epoch,now_us+33333,30,60)==1);
    CHECK(!memcmp(pixels,pixels+BYTES,BYTES));
    CHECK(frame(pan,0,epoch+1,now_us+66666,30,60)==0);
    epoch+=2;now_us+=200000;
    /* Host fixture contract: the stripes land on the half step exactly and the
     * red ramp shows each phase. Both endpoints have identical stripes there,
     * so a plain blend cannot pass. */
    CHECK(frame(chart,0,epoch,now_us,30,60)==0);
    CHECK(frame(chart,1,epoch,now_us+33333,30,60)==1);
    if(getenv("VKFI_TEST_DEBUG"))debug(1);
    if(getenv("VKFI_TEST_DEBUG"))
        for(unsigned y=0;y<H;y+=45) {
            printf("chart row %3u:",y);
            for(unsigned x=24;x<80;x+=2)printf(" %3u/%3u",pixels[BYTES+4*(y*W+x)],pixels[BYTES+4*(y*W+x)+2]);
            putchar('\n');
        }
    for(unsigned y=0;y<H;y++)for(unsigned x=32;x<72;x++) {
        const uint8_t *mid=pixels+BYTES+4*(y*W+x);
        if(getenv("VKFI_TEST_DEBUG") && !(abs(mid[0]-((int)x-8)*2)<=1 && mid[2]==(((x-8)&8)?240:16)))
            printf("chart off at %u,%u: %u/%u\n",x,y,mid[0],mid[2]);
        CHECK(abs(mid[0]-((int)x-8)*2)<=1 && mid[2]==(((x-8)&8)?240:16));
    }
    epoch++;now_us+=200000;
    CHECK(frame(chart,0,epoch,now_us,20,60)==0);
    CHECK(frame(chart,1,epoch,now_us+50000,20,60)==2);
    for(unsigned y=0;y<H;y++) {
        const unsigned at=4*(y*W+57);
        CHECK(abs(pixels[BYTES+at]-103)<=1 && abs(pixels[3*BYTES+at]-93)<=1);
    }
    epoch++;now_us+=200000;
    printf("mode %u summary over %u pan scenes: mean error %.2f vs unwarped %.2f (%.1f%%), stuck at newer frame %.2f%%\n",
           mode,totals[mode].scenes,totals[mode].moved/totals[mode].scenes,totals[mode].unwarped/totals[mode].scenes,
           100.0*totals[mode].moved/totals[mode].unwarped,totals[mode].stuck/totals[mode].scenes);
}

/* One stress pair with one image (phase 1/2) or two (1/3 and 2/3), measured
 * over both. */
typedef struct Metrics { double error,unwarped,ideal,crisp,ideal_crisp,seams,stuck,overshoot; } Metrics;
static uint8_t images[2][BYTES];
static Metrics measure(Scene *scene,Flow *flow,Area a,bool thirds) {
    const unsigned n=thirds?2:1;
    CHECK(frame(scene,0,epoch,now_us,60/(n+1),60)==0);
    CHECK(frame(scene,1,epoch,now_us+1000000*(n+1)/60,60/(n+1),60)==n);
    now_us+=200000;epoch++;
    Metrics m={0};
    draw(older,scene,0);
    for(unsigned i=0;i<n;i++) {
        const unsigned slot=i?3:1;
        const float f=(float)(i+1)/(float)(n+1);
        m.ideal+=flow_oracle(scene,flow,f,a)/n;
        m.ideal_crisp+=crispness(endpoints[2],a)/n;
        m.unwarped+=held(scene,f,a)/n;
        m.error+=compare(slot,scene,f,a,NULL)/n;
        memcpy(images[i],pixels+(size_t)slot*BYTES,BYTES);
        m.crisp+=crispness(images[i],a)/n;
        m.seams+=seams(images[i],a)/n;
        m.stuck+=stuck(slot,a)/n;
        m.overshoot+=overshoot(images[i],a)/n;
        if(!i)debug(slot);
    }
    return m;
}
static void report(unsigned mode,const char *name,Metrics m) {
    printf("mode %u %-26s mean error %5.2f (unwarped %5.2f, exact flow %5.2f), gradient %3.0f%% (exact flow %3.0f%%), "
           "tile seams %4.2f, stuck %5.2f%%, overshoot %4.2f%%\n",
           mode,name,m.error,m.unwarped,m.ideal,m.crisp,m.ideal_crisp,m.seams,m.stuck,m.overshoot);
}
/* Mean error inside or outside the object at phase f of the last pair. */
static double object_error(const uint8_t *image,float f,Area a,bool body) {
    draw(truth,object,f);
    double sum=0;
    unsigned n=0;
    for(unsigned y=a.y0;y<a.y1;y++)for(unsigned x=a.x0;x<a.x1;x++) {
        float u,v;
        if(on_object((float)x+0.5f,(float)y+0.5f,f,&u,&v)!=body)continue;
        for(unsigned c=0;c<3;c++,n++)sum+=abs(image[4*(y*W+x)+c]-truth[4*(y*W+x)+c]);
    }
    return sum/n;
}
static void stress(unsigned mode) {
    char name[64];
    /* Continuous motion that differs from tile to tile. */
    static const float zooms[]={0.06f,-0.07f,0.12f},spins[]={0.05f,-0.08f};
    for(unsigned i=0;i<5;i++) {
        if(i<3) { zoom_rate=zooms[i];snprintf(name,sizeof(name),"zoom %+.0f%%:",100*zooms[i]); }
        else { spin=spins[i-3];snprintf(name,sizeof(name),"roll %+.1f degrees:",57.2958f*spins[i-3]); }
        const Metrics m=i<3?measure(zoom,zoom_flow,inner,i==2):measure(roll,roll_flow,inner,i==4);
        report(mode,name,m);
        /* Close to an exact warp, sharper than it, and no steps between tiles. */
        CHECK(m.error<1.7*m.ideal && m.error<0.25*m.unwarped && m.crisp>95 && m.seams<1.3 && m.stuck<0.5 && m.overshoot<0.5);
    }
    /* Small and medium objects that move faster than they are wide, over a
     * panning background. (Over a still one both real frames are equal where
     * the object is in between, and equal pixels pass through.) */
    static const float objects[][5]={{32,56,0,-16,0},{48,-40,24,24,0},{24,36,-30,6,2},{40,-64,-8,-20,10}};
    for(unsigned i=0;i<4;i++) {
        object_size=objects[i][0];object_vx=objects[i][1];object_vy=objects[i][2];
        ground_vx=objects[i][3];ground_vy=objects[i][4];
        const bool thirds=i==3;
        const float ex=0.5f*(fabsf(object_vx-ground_vx)+object_size)+8,ey=0.5f*(fabsf(object_vy-ground_vy)+object_size)+8;
        const Area around={(unsigned)(320-ex),(unsigned)(180-ey),(unsigned)(320+ex),(unsigned)(180+ey)};
        snprintf(name,sizeof(name),"%.0f px object %+.0f,%+.0f:",object_size,object_vx,object_vy);
        const Metrics m=measure(object,object_flow,around,thirds);
        double body=0,edges=0,held_body=0,held_edges=0;
        for(unsigned k=0;k<(thirds?2u:1u);k++) {
            const float f=thirds?(float)(k+1)/3.f:0.5f,share=thirds?0.5f:1.f;
            body+=share*object_error(images[k],f,around,true);edges+=share*object_error(images[k],f,around,false);
            held_body+=share*object_error(pixels,f,around,true);held_edges+=share*object_error(pixels,f,around,false);
        }
        printf("mode %u %-26s body %5.2f (unwarped %5.2f), around it %5.2f (%5.2f), stuck %5.2f%%\n",
               mode,name,body,held_body,edges,held_edges,m.stuck);
        CHECK(body<0.35*held_body && edges<0.45*held_edges && m.stuck<0.5);
    }
    /* Changing light must neither stop the motion nor show as a double image. */
    {
        const Metrics m=measure(exposure,exposure_flow,inner,false);
        report(mode,"exposure ramp and pan:",m);
        CHECK(m.error<2 && m.error<0.1*m.unwarped && m.crisp>95 && m.stuck<0.5 && m.overshoot<0.5);
    }
    /* Half-pixel positions on hard-edged detail: sharper than a bilinear warp
     * with the exact vector, without ringing. */
    static const float odd[][2]={{7,0},{-13,0},{21,-5},{-33,9}};
    for(unsigned i=0;i<4;i++) {
        pattern=sharp;pan_speed=odd[i][0];pan_vertical=odd[i][1];
        snprintf(name,sizeof(name),"odd sharp pan %+.0f,%+.0f:",odd[i][0],odd[i][1]);
        const Metrics m=measure(pan,pan_flow,inner,false);
        report(mode,name,m);
        CHECK(m.error<1.35*m.ideal && m.crisp>m.ideal_crisp+5 && m.seams<1.5 && m.stuck<0.5 && m.overshoot<6);
    }
    pattern=smooth;pan_vertical=0;
}

/* The network is trained with the CPU copy of the pipeline in tools/, so
 * every shader has to repeat its stage there. Each stage of the copy starts
 * from what the GPU gave the shader: small differences in filtering and
 * rounding would otherwise add up from stage to stage. Returns the share of
 * texels, in percent, off by more than `near` in some channel, or by more than
 * `fourth` in the last of four. */
static double different(const Map *mine,Map theirs,float near,float fourth) {
    unsigned n=0;
    for(int i=0;i<mine->w*mine->h;i++) {
        bool far=false;
        for(int c=0;c<mine->c;c++)far=far || !(fabsf(theirs.p[i*mine->c+c]-mine->p[i*mine->c+c])<=(c<3?near:fourth));
        n+=far;
    }
    return 100.0*n/(mine->w*mine->h);
}
static double follow(VkImage image,unsigned mip,Map *mine,float near,float fourth) {
    Map theirs=map_new(mine->w,mine->h,mine->c);
    read_image(image,mip,&theirs);
    const double share=different(mine,theirs,near,fourth);
    map_free(mine);
    *mine=theirs;
    return share;
}
static void begin_pass(void) {
    const VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(cmd,&begin)==VK_SUCCESS);
}
static void submit_pass(void) {
    CHECK(vkEndCommandBuffer(cmd)==VK_SUCCESS);
    const VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};
    CHECK(vkQueueSubmit(queue,1,&submit,VK_NULL_HANDLE)==VK_SUCCESS);
    CHECK(vkQueueWaitIdle(queue)==VK_SUCCESS);
}
/* The 1/32 parabola can amplify a few sampler ulps into tenths of a
 * pixel. Replay the same shader on exactly the same inputs with texelFetch
 * and FP32 interpolation. Only forgive discrepancies reproduced by changing
 * the filter alone. Keep the production field as the next stage's input. */
static void check_sampler(Map *mine,bool first) {
    const unsigned slot=state.current;
    const VkExtent2D size={(unsigned)mine->w,(unsigned)mine->h};
    Map control=map_new(mine->w,mine->h,4);
    begin_pass();
    vkfi_pass(&resources,cmd,resources.motion_pass,first?control_search:control_refine,
              resources.state_targets[0],size,first?resources.search_sets[slot]:resources.refine_sets[slot],0,0,0);
    submit_pass();
    read_image(resources.state[0],0,&control);
    const double exact=different(mine,control,0.25f,0.25f);
    Map native=map_new(mine->w,mine->h,4);
    read_image(first?resources.coarsest:resources.rough,0,&native);
    const double raw=different(mine,native,0.25f,0.25f);
    const double filter=different(&native,control,0.25f,0.25f);
    /* Attribute errors per component, never by subtracting population
     * counts. Even a sampler-only change must stay within 1/8 of a search
     * texel on 95% of tiles. Costs and confidence keep the 0.25 bound. */
    const int scale=first?32:16,n=mine->w*mine->h;
    int unexplained=0,large=0;
    for(int i=0;i<n;i++) {
        bool other=false,far=false;
        for(int c=0;c<4;c++) {
            const int j=4*i+c;
            const float delta=fabsf(native.p[j]-control.p[j]);
            if(fabsf(native.p[j]-mine->p[j])>0.25f &&
               (delta<=0.125f || fabsf(control.p[j]-mine->p[j])>0.25f))other=true;
            if(delta>(c<2?0.125f*scale:0.25f))far=true;
        }
        unexplained+=other; large+=far;
    }
    printf("  1/%d >0.25: native %.2f%%, FP32 control %.2f%%, sampler delta %.2f%%, unexplained %.2f%%, large %.2f%%\n",
           scale,raw,exact,filter,100.*unexplained/n,100.*large/n);
    CHECK(exact<5 && 20*unexplained<n && 20*large<n);
    map_free(mine);
    *mine=native;
    map_free(&control);
}
static void packed_neighbours(const Map *m) {
    for(int y=0;y<m->h;y++)for(int x=0;x<m->w;x++) {
        const float *q=texel(m,x,y);
        for(int c=1;c<4;c++)CHECK(fabsf(q[c]-*fetch(m,x+(c&1),y+(c>>1)))<=0.0005f);
        if(x+1==m->w)CHECK(q[0]==q[1] && q[2]==q[3]);
        if(y+1==m->h)CHECK(q[0]==q[2] && q[1]==q[3]);
    }
    /* Check outside and fractional taps against independently clamped R.
     * At 640x360 the 1/8 -> 1/16 reduction includes 45 -> 22. */
    for(int j=-4;j<=5;j++)for(int i=-4;i<=5;i++) {
        const float x=i*0.25f,y=j*0.25f;
        float q[4];
        sample_quad(m,x,y,q);
        for(int c=0;c<4;c++)CHECK(fabsf(q[c]-sample1(m,x+(c&1),y+(c>>1)))<0.0006f);
    }
}
static double state_error(const Work *work,int block) {
    Map gpu=map_new(W/4,H/4,4);
    read_image(resources.state[block&1],0,&gpu);
    const int n=gpu.w*gpu.h;
    double sum=0;
    for(int i=0;i<n;i++)for(int c=0;c<4;c++)sum+=fabsf(work->s[block][c*n+i]-gpu.p[i*4+c]);
    map_free(&gpu);
    return sum/(4*n);
}
static void parity(const Motion *m,const float *weights,float phase,bool independent_run,const char *scene) {
    const Region all={0,0,W,H};
    Map features=map_new(W/4,H/4,EVIDENCE);
    Work k={0};
    const int blocks=blocks_of(m->mode);
    evidence_all(m,phase,&features);
    network_forward(&k,m,&features,phase,blocks,weights,all);
    network_image(&k,m,phase,all,images[0]);
    double sum=0,changed=0;
    unsigned count=0;
    for(size_t i=0;i<W*H;i++) {
        const uint8_t *a=images[0]+4*i,*b=pixels+BYTES+4*i;
        CHECK(a[3]==b[3] && b[3]==m->newer.rgba[4*i+3]);
        const int d=abs(a[0]-b[0])+abs(a[1]-b[1])+abs(a[2]-b[2]);
        sum+=d;
        if(k.pixel[i].kind!=STILL) { changed+=d; count++; }
        else CHECK(!d);
    }
    CHECK(count);
    sum/=W*H*3;
    changed/=count*3;
    const double previous=state_error(&k,blocks-1),last=state_error(&k,blocks);
    printf("mode %d %s %s %.3f: image %.4f, changed %.4f, state MAE %.5f / %.5f\n",
           m->mode,independent_run?"independent":"stage",scene,phase,sum,changed,previous,last);
    CHECK(sum<1 && changed<1);
    /* With identical inputs only sampler/ALU error remains. Independent
     * states also reflect discrete changes in the selected motion layer. */
    const double limit=independent_run?0.25:0.02;
    CHECK(previous<limit && last<limit);
    if(!independent_run && blocks==2) {
        /* Mode 0 overwrote the encoder output with its second residual.
         * Replay only the encoder and check that missing state as well. */
        begin_pass();
        vkfi_pass(&resources,cmd,resources.motion_pass,resources.context,resources.state_targets[0],
                  vkfi_level(resources.extent,1),resources.context_sets[state.current],phase,0,0);
        submit_pass();
        CHECK(state_error(&k,0)<limit);
    }
    work_free(&k);
    map_free(&features);
}
/* Re-synthesize from the two GPU histories without any CPU input. */
static void synthesize(float phase) {
    begin_pass();
    VkImageMemoryBarrier b=vkfi_edge(output.image,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                     0,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         0,0,NULL,0,NULL,1,&b);
    vkfi_synthesize(&state,&resources,cmd,output.image,output.framebuffer,phase);
    readback(1);
    submit_pass();
}
static void independent(Scene *scene,const char *name,int mode,const float *weights) {
    Motion m=motion_new(W,H,mode);
    vary_alpha=true;
    CHECK(frame(scene,-1,epoch,now_us,20,60)==0);
    CHECK(frame(scene,0,epoch,now_us+50000,20,60)==2);
    CHECK(frame(scene,1,epoch,now_us+100000,20,60)==2);
    now_us+=250000;epoch++;
    draw(endpoints[0],scene,-1); draw(endpoints[1],scene,0); draw(endpoints[2],scene,1);
    vary_alpha=false;
    memcpy(images[1],pixels+BYTES,BYTES);
    estimate(&m,endpoints[0],endpoints[1]);
    const size_t n=(size_t)m.last.w*m.last.h*4;
    memcpy(m.last.p,m.motion.p,n*sizeof(float));
    size_t active=0;
    for(size_t i=0;i<n;i++)active+=m.last.p[i]!=0;
    CHECK(active);
    estimate(&m,endpoints[1],endpoints[2]);
    /* Neither GPU maps nor a GPU history vector enter this CPU chain. */
    static const float phases[]={1.f/3.f,0.5f,2.f/3.f};
    for(int j=0;j<3;j++) {
        synthesize(phases[j]);
        if(j!=1)CHECK(!memcmp(pixels+BYTES,j==0?images[1]:pixels+3*BYTES,BYTES));
        parity(&m,weights,phases[j],true,name);
    }
    motion_free(&m);
}
static void check_mirror(unsigned mode,const char *directory) {
    VkShaderModule a=shader(directory,"frame_search","_control"),b=shader(directory,"frame_refine","_control");
    CHECK(vkfi__pipeline(&resources,shaders.vertex,a,resources.motion_pass,&control_search)==VK_SUCCESS);
    CHECK(vkfi__pipeline(&resources,shaders.vertex,b,resources.motion_pass,&control_refine)==VK_SUCCESS);
    vkDestroyShaderModule(device,a,NULL); vkDestroyShaderModule(device,b,NULL);
    static float weights[WEIGHTS];
    CHECK(weights_read(VKFI_WEIGHTS,weights));
    CHECK(blocks_of((int)mode)==(int)vkfi_blocks(mode));
    zoom_rate=0.06f;object_size=48;object_vx=-40;object_vy=24;ground_vx=24;ground_vy=0;
    static const struct { const char *name; Scene *scene; } scenes[]={{"zoom",zoom},{"object",object},{"chase",chase},{"exposure",exposure}};
    for(unsigned i=0;i<sizeof(scenes)/sizeof(*scenes);i++) {
        Scene *scene=scenes[i].scene;
        CHECK(frame(scene,0,epoch,now_us,30,60)==0);
        CHECK(frame(scene,1,epoch,now_us+33333,30,60)==1);
        now_us+=200000;epoch++;
        draw(older,scene,0);
        Motion m=motion_new(W,H,(int)mode);
        Picture *picture[2]={&m.older,&m.newer};
        double luma=0,worst=0,snapped=0;
#define FOLLOW(to,image,mip,map,near,fourth) do { const double e=follow(image,mip,map,near,fourth); if(e>to)to=e; } while(0)
        for(unsigned s=0;s<2;s++) {
            const unsigned slot=s?state.current:state.current^1;
            pyramid(picture[s],s?pixels:older,W,H);
            FOLLOW(luma,resources.half[slot],0,&picture[s]->half,0.006f,0.006f);
            for(unsigned k=0;k<PACKED;k++) {
                packed_neighbours(&picture[s]->quad[k]);
                FOLLOW(luma,resources.luma[slot],k,&picture[s]->quad[k],0.006f,0.006f);
                packed_neighbours(&picture[s]->quad[k]);
            }
        }
        search(&m); check_sampler(&m.coarsest,true);
        refine(&m); check_sampler(&m.rough,false);
        propagate(&m,&m.rough,&m.coarse,false);FOLLOW(worst,resources.coarse,0,&m.coarse,0.25f,0.25f);
        objects(&m);                         FOLLOW(worst,resources.found,0,&m.objects,0.25f,0.25f);
        /* Half a pixel more: the snap to whole pixels compares colours. The
         * last channel is the certainty of the picture, 0 to 1. */
        propagate(&m,&m.coarse,&m.fine,true);FOLLOW(snapped,resources.fine,0,&m.fine,0.75f,0.02f);
        filter(&m);                          FOLLOW(worst,resources.motion[state.current],0,&m.motion,0.25f,0.25f);
        quarter_flow(&m);                    FOLLOW(worst,resources.field,0,&m.flow,0.25f,0.25f);
#undef FOLLOW
        printf("mode %u CPU copy, %s: luma %.2f%%, vectors %.2f%%, fine %.2f%%\n",mode,scenes[i].name,luma,worst,snapped);
        CHECK(luma<1 && worst<5 && snapped<10);
        synthesize(0.5f); /* restore state[0] used by the control passes */
        parity(&m,weights,0.5f,false,scenes[i].name);
        motion_free(&m);
        independent(scene,scenes[i].name,(int)mode,weights);
    }
    vkDestroyPipeline(device,control_search,NULL);
    vkDestroyPipeline(device,control_refine,NULL);
}

static void constant_map(VkFramebuffer target,const float value[4]) {
    const VkExtent2D size=vkfi_level(resources.extent,1);
    const VkRenderPassBeginInfo begin={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass=resources.motion_pass,.framebuffer=target,.renderArea={{0,0},size}};
    vkCmdBeginRenderPass(cmd,&begin,VK_SUBPASS_CONTENTS_INLINE);
    VkClearAttachment clear={.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT};
    memcpy(clear.clearValue.color.float32,value,4*sizeof(float));
    const VkClearRect all={{{0,0},size},0,1};
    vkCmdClearAttachments(cmd,1,&clear,1,&all);
    vkCmdEndRenderPass(cmd);
}
/* Force fractional flow and a known state. Compare only pixels with
 * partial fallback whose RGB would actually change under double damping. */
static void check_detail(unsigned mode) {
    float weights[WEIGHTS];
    CHECK(weights_read(VKFI_WEIGHTS,weights));
    pattern=sharp; pan_speed=7.5f; pan_vertical=-1.25f;
    CHECK(frame(pan,0,epoch,now_us,30,60)==0);
    CHECK(frame(pan,1,epoch,now_us+33333,30,60)==1);
    now_us+=200000;epoch++;
    draw(older,pan,0);
    Motion m={.w=W,.h=H,.older.rgba=older,.newer.rgba=pixels};
    for(int layered=0;layered<=1;layered++) {
        const float s[]={-0.75f,0.75f,1.f,layered?2.25f:0.5f};
        float flow[]={2.75f,-1.25f,layered?-1.5f:2.75f,layered?2.5f:-1.25f};
        m.flow=(Map){1,1,4,flow};
        begin_pass();
        constant_map(resources.field_target,flow);
        constant_map(resources.state_targets[vkfi_blocks(mode)&1],s);
        submit_pass();
        for(int j=0;j<3;j++) {
            const float f=j==0?1.f/3.f:j==1?0.5f:2.f/3.f;
            begin_pass();
            VkImageMemoryBarrier start=vkfi_edge(output.image,VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,0,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0,0,NULL,0,NULL,1,&start);
            vkfi_pass(&resources,cmd,resources.pass,resources.interpolate,output.framebuffer,
                      resources.extent,resources.sets[state.current],f,0,0);
            VkImageMemoryBarrier b=vkfi_edge(output.image,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,final,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,0,NULL,0,NULL,1,&b);
            readback(1);
            submit_pass();
            unsigned count=0;
            double sum=0,wrong=0;
            for(int y=8;y<H-8;y+=2)for(int x=8;x<W-8;x+=2) {
                Pixel p;
                float features[PIXEL+STATE],hidden[HIDDEN],z[DECISIONS],correct[3],twice[3];
                pixel_features(&m,x,y,f,features,&p);
                if(p.kind!=(layered?LAYERED:SINGLE))continue;
                /* Avoid a different branch after 8-bit sampler rounding. */
                const float d=largest(p.old0,p.new0);
                if(!layered && d<0.03f)continue;
                if(layered && fabsf(d-largest(p.old1,p.new1)-0.0125f)<0.015f)continue;
                memcpy(features+PIXEL,s,sizeof(s));
                convolve(&CONV[JOIN],weights,features,hidden,1,1,NULL);
                leaky(hidden,HIDDEN);
                convolve(&CONV[DECIDE],weights,hidden,z,1,1,NULL);
                const float fallback=layered?z[3]:s[3];
                if(!(fallback>0.15f && fallback<0.85f))continue;
                compose(&p,f,z,s,correct,NULL,0,NULL,NULL);
                for(int i=0;i<2;i++)for(int c=0;c<3;c++)p.detail[i][c]*=1-fallback;
                compose(&p,f,z,s,twice,NULL,0,NULL,NULL);
                const uint8_t *gpu=pixels+BYTES+4*(y*W+x);
                for(int c=0;c<3;c++) {
                    const int a=(int)(255*fclamp(correct[c],0,1)+0.5f),b=(int)(255*fclamp(twice[c],0,1)+0.5f);
                    if(abs(a-b)<3)continue;
                    sum+=abs(a-gpu[c]);wrong+=abs(b-gpu[c]);count++;
                }
            }
            printf("  %s detail %.3f: %u channels, MAE %.3f vs double %.3f\n",
                   layered?"layered":"single",f,count,sum/(count+1e-9),wrong/(count+1e-9));
            CHECK(count>64 && sum<count && sum*2<wrong);
        }
    }
}

/* Exercise the real filter in isolation. A clamped border texel must not
 * vote for itself. A genuine pair at the same border must survive. */
static void check_filter_edges(void) {
    const VkExtent2D size=resources.grid;
    const int w=(int)size.width-1,h=(int)size.height-1;
    const VkOffset2D isolated[]={{0,0},{w,0},{0,h},{w,h},{w/2,0},{w/2,h},{0,h/2},{w,h/2},{w/2,h/2}};
    const VkOffset2D adjacent[]={{0,0},{1,0}};
    for(unsigned pair=0;pair<2;pair++) {
        const VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        CHECK(vkBeginCommandBuffer(cmd,&begin)==VK_SUCCESS);
        for(unsigned fine=0;fine<2;fine++) {
            const VkExtent2D area=fine ? size : vkfi_level(resources.extent,3);
            const VkRenderPassBeginInfo info={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass=resources.motion_pass,.framebuffer=fine?resources.fine_target:resources.coarse_target,
                .renderArea={{0,0},area}};
            vkCmdBeginRenderPass(cmd,&info,VK_SUBPASS_CONTENTS_INLINE);
            VkClearAttachment clear={.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT};
            const VkClearRect all={{{0,0},area},0,1};
            vkCmdClearAttachments(cmd,1,&clear,1,&all);
            if(fine) {
                clear.clearValue.color.float32[0]=32.f;
                clear.clearValue.color.float32[2]=1.f;
                unsigned count=pair?2u:(unsigned)(sizeof(isolated)/sizeof(*isolated));
                for(unsigned i=0;i<count;i++) {
                    const VkClearRect tile={{pair?adjacent[i]:isolated[i],{1,1}},0,1};
                    vkCmdClearAttachments(cmd,1,&clear,1,&tile);
                }
            }
            vkCmdEndRenderPass(cmd);
        }
        vkfi_pass(&resources,cmd,resources.motion_pass,resources.filter,resources.motion_targets[0],
                  size,resources.filter_set,0,0,0);
        VkImageMemoryBarrier barrier=vkfi_edge(resources.motion[0],VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,0,NULL,0,NULL,1,&barrier);
        const VkBufferImageCopy copy={.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1},
            .imageExtent={size.width,size.height,1}};
        vkCmdCopyImageToBuffer(cmd,resources.motion[0],VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,buffer,1,&copy);
        CHECK(vkEndCommandBuffer(cmd)==VK_SUCCESS);
        const VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};
        CHECK(vkQueueSubmit(queue,1,&submit,VK_NULL_HANDLE)==VK_SUCCESS);
        CHECK(vkQueueWaitIdle(queue)==VK_SUCCESS);
        const uint16_t *tiles=(const uint16_t *)pixels;
        if(pair) {
            // Both layers agree with the two neighbouring inputs (32 in binary16).
            for(unsigned i=0;i<8;i++)CHECK(tiles[i]==(i%2?0u:0x5000u));
        } else {
            for(unsigned i=0;i<size.width*size.height*4;i++)CHECK(!(tiles[i]&0x7fffu));
        }
    }
}

static void build(unsigned mode) {
    // Exercise both partial and complete overrides without changing precision.
    const VkfiShaders partial={.search=shaders.search,.midpoint=shaders.midpoint};
    const VkfiCreateInfo info={.physical=physical,.device=device,.extent={W,H},.format=format,
        .final_layout=final,.mode=mode,.shaders=shaders,
        .preferred_fragments=mode==0?NULL:mode==1?&partial:&shaders};
    CHECK(vkfi_create(&info,&resources)==VK_SUCCESS);
    CHECK(resources.preferred_mask==(mode==0?0u:mode==1?18u:(1u<<VKFI_STAGES)-1));
    if(mixed) {
        VkfiCreateInfo full=info;
        full.shaders=reference_shaders;
        full.preferred_fragments=NULL;
        CHECK(vkfi_create(&full,&reference)==VK_SUCCESS);
    }
    const VkImageCreateInfo image={.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,
        .format=format,.extent={W,H,1},.mipLevels=1,.arrayLayers=1,.samples=VK_SAMPLE_COUNT_1_BIT,
        .tiling=VK_IMAGE_TILING_OPTIMAL,.usage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateImage(device,&image,NULL,&output.image)==VK_SUCCESS);
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device,output.image,&req);
    const VkMemoryAllocateInfo alloc={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize=req.size,.memoryTypeIndex=memory_type(req.memoryTypeBits,0)};
    CHECK(vkAllocateMemory(device,&alloc,NULL,&output.memory)==VK_SUCCESS);
    CHECK(vkBindImageMemory(device,output.image,output.memory,0)==VK_SUCCESS);
    const VkImageViewCreateInfo view={.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=output.image,
        .viewType=VK_IMAGE_VIEW_TYPE_2D,.format=format,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
    CHECK(vkCreateImageView(device,&view,NULL,&output.view)==VK_SUCCESS);
    const VkFramebufferCreateInfo fb={.sType=VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,.renderPass=resources.pass,
        .attachmentCount=1,.pAttachments=&output.view,.width=W,.height=H,.layers=1};
    CHECK(vkCreateFramebuffer(device,&fb,NULL,&output.framebuffer)==VK_SUCCESS);
    state=reference_state=(VkfiState){0};
}
static void teardown(void) {
    vkDestroyFramebuffer(device,output.framebuffer,NULL);
    vkfi_destroy(&resources);
    if(mixed)vkfi_destroy(&reference);
    vkDestroyImageView(device,output.view,NULL);
    vkDestroyImage(device,output.image,NULL);
    vkFreeMemory(device,output.memory,NULL);
}

#ifdef VKFI_BENCH
#include "tools/bench_fg.h"
#endif

int main(int argc,char **argv) {
#ifdef VKFI_BENCH
    CHECK(argc==3);
    mixed=!getenv("VKFI_BENCH_FP32");
#else
    mixed=argc==3 && !strcmp(argv[2],"--mixed");
#endif
    VkfiResources invalid;
    VkfiCreateInfo small={.extent={30,30}};
    CHECK(vkfi_create(&small,&invalid)==VK_ERROR_INITIALIZATION_FAILED && !invalid.device);
    small.extent=(VkExtent2D){1280,0};
    CHECK(vkfi_create(&small,&invalid)==VK_ERROR_INITIALIZATION_FAILED && !invalid.device);
#ifndef VKFI_BENCH
    CHECK(argc==2 || mixed);
#endif
    const VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_2};
    const VkInstanceCreateInfo ii={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VkInstance instance;
    uint32_t count=1;
    if(vkCreateInstance(&ii,NULL,&instance)!=VK_SUCCESS)return 77;
    const VkResult found=vkEnumeratePhysicalDevices(instance,&count,&physical);
    if((found!=VK_SUCCESS && found!=VK_INCOMPLETE) || !count)return 77;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical,&props);
    if(props.apiVersion<VK_API_VERSION_1_2)return 77; /* the SPIR-V targets Vulkan 1.2 */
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
        VkPhysicalDeviceFeatures2 features={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&half_features};
        vkGetPhysicalDeviceFeatures2(physical,&features);
        if(!half_features.shaderFloat16)return 77;
        half_features.shaderInt8=VK_FALSE;
    }
    const VkDeviceCreateInfo di={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.queueCreateInfoCount=1,
        .pQueueCreateInfos=&qi,.pNext=mixed?&half_features:NULL};
    if(vkCreateDevice(physical,&di,NULL,&device)!=VK_SUCCESS)return 77;
    vkGetDeviceQueue(device,family,0,&queue);
    printf("device: %s, %s shaders\n",props.deviceName,mixed?"mixed-precision":"FP32");
    const VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=SLOTS*BYTES,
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
    const char *directory=argv[1];
    shaders=load_shaders(directory,mixed?"_mixed":"");
#ifdef VKFI_BENCH
    benchmark(argv[2],families[family].timestampValidBits);
#else
    if(mixed)reference_shaders=load_shaders(directory,"");
    /* VKFI_TEST_MODE=n runs a single mode while tuning. */
    const char *single=getenv("VKFI_TEST_MODE");
    const unsigned only=single?(unsigned)atoi(single):3;
    for(unsigned mode=0;mode<3;mode++) {
        if(only<3 && mode!=only)continue;
        build(mode);
        check(mode);
        stress(mode);
        if(mixed) {
            printf("mode %u mixed and FP32 builds: %u images differ by %.3f steps on average, %.3f at most\n",
                   mode,builds.images,builds.sum/builds.images,builds.worst);
            memset(&builds,0,sizeof(builds));
        } else check_mirror(mode,directory);
        check_detail(mode);
        check_filter_edges();
        teardown();
    }
    // A two-code change in a bright sRGB pixel can be much larger than
    // 2/255 after sampling. The encoded values still have to pass through.
    format=VK_FORMAT_R8G8B8A8_SRGB;
    build(only<3?only:0);
    for(int delta=-2;delta<=2;delta+=2) {
        drift_steps=delta;
        CHECK(frame(drift,0,++epoch,now_us,30,60)==0);
        CHECK(frame(drift,1,epoch,now_us+33333,30,60)==1);
        CHECK(!memcmp(pixels,pixels+BYTES,BYTES));
        now_us+=200000;
    }
    teardown();
#endif
    destroy_shaders(&shaders);
    if(mixed)destroy_shaders(&reference_shaders);
    vkDestroyCommandPool(device,pool,NULL);
    vkUnmapMemory(device,memory);
    vkDestroyBuffer(device,buffer,NULL);
    vkFreeMemory(device,memory,NULL);
    vkDestroyDevice(device,NULL);
    vkDestroyInstance(instance,NULL);
#ifndef VKFI_BENCH
    puts("GPU interpolation passed large-pan, sharp-detail, low-contrast, sustained, drift, thirds, "
         "out-of-range, cut, occlusion, overlay, still, chart, zoom, roll, small object, exposure, half-pixel, "
         "edge support, sRGB drift and build parity checks");
#endif
    return 0;
}
