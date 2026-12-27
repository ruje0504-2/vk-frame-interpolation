/* Optional paired, headless 720p shader benchmark. Included by test_gpu.c
 * for the Vulkan fixture and deterministic scenes. The production recorder
 * is shared by both builds. No uploads or pixel checks in the timing window. */
#include <time.h>
static double clock_us(void) {
    struct timespec ts;
    CHECK(!clock_gettime(CLOCK_MONOTONIC,&ts));
    return ts.tv_sec*1e6+ts.tv_nsec/1e3;
}
static void smoke(float x,float y,float t,float rgb[3]) {
    float u=x+54.3f*t, v=y-11*t;
    float cloud=texture(x-39*t,y+25*t,71)+0.33f*octave(x+17*t,y,32,28);
    float a=fminf(1.f,fmaxf(0.f,(cloud-.54f)*4.f));
    for(int k=0;k<3;k++)rgb[k]=(1-a)*sharp(u,v,k)+a*cloud*(.74f-.11f*k);
}
static void crowd(float x,float y,float t,float rgb[3]) {
    /* Independent textured patches cross a translating background. */
    float u=fmodf(x+90,180)-90, v=fmodf(y+60,120)-60;
    int i=(int)((x+90)/180)+9*(int)((y+60)/120);
    u-=(i&1?61:-36)*(t-0.5f); v-=(i&2?31:-22)*(t-0.5f);
    for(int k=0;k<3;k++)
        rgb[k]=fabsf(u)<24 && fabsf(v)<26 ? texture(u,v,94+i+k) : sharp(x+24*t,y,k);
}
static void fast_pan(float x,float y,float t,float rgb[3]) {
    for(int k=0;k<3;k++)rgb[k]=sharp(x-137*t,y,k);
}
static void subpixel(float x,float y,float t,float rgb[3]) {
    for(int k=0;k<3;k++)rgb[k]=haze(x+27.5f*t,y+4.3f*t,k);
}
static const struct { const char *name; Scene *draw; } cases[]={
    {"fast",fast_pan},{"chase",chase},{"haze",subpixel},{"zoom",zoom},{"roll",roll},
    {"small",object},{"crowd",crowd},{"smoke",smoke},{"cut",cut},{"overlay",card}};
enum { NCASES=sizeof(cases)/sizeof(*cases), FRAMES=3 };
static uint8_t *inputs[NCASES][FRAMES];
static void upload(const uint8_t *src) {
    memcpy(pixels,src,BYTES);
    begin_pass();
    const VkBufferImageCopy area={.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1},.imageExtent={W,H,1}};
    edge(VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdCopyBufferToImage(cmd,buffer,output.image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&area);
    edge(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,final);
    submit_pass();
}
static VkQueryPool stamps;
static double ns;
static uint64_t tick_mask;
static void record_one(int b,int t,int cap,int check) {
    const VkfiResources *r=b?&reference:&resources;
    VkfiState *s=b?&reference_state:&state;
    unsigned n=vkfi_capture_rate(s,r,cmd,output.image,output.framebuffer,1,
                                 100000+t*(1000000/cap),cap,60);
    CHECK(n==(t?60/cap-1:0));
    if(n) {
        if(check)readback(b?4:1);
        if(n==2) {
            vkfi_second(s,r,cmd,output.image,output.framebuffer);
            if(check)readback(b?5:3);
        }
        vkfi_restore(s,r,cmd,output.image);
    }
}
static void run_one(int b,int round,int sc,int t,int cap,int check) {
    upload(inputs[sc][t]);
    const double begin=clock_us();
    begin_pass();
    record_one(b,t,cap,check);
    if(check)readback(2);
    const double recorded=clock_us();
    submit_pass();
    const double done=clock_us();
    if(check)CHECK(!memcmp(pixels,pixels+2*BYTES,BYTES));
    if(t && !check && round>=0)
        printf("time,%d,%s,%d,%d,%d,%.3f,%.3f\n",cap,cases[sc].name,round,t,b,recorded-begin,done-begin);
}
/* Both variants share one upload and one queue submission. Each restores
 * the input and owns its history. Alternate the first variant every round.
 * A full execution dependency makes the two timestamp spans disjoint. */
static void timed_pair(int first,int round,int sc,int t,int cap) {
    upload(inputs[sc][t]);
    begin_pass();
    vkCmdResetQueryPool(cmd,stamps,0,4);
    double cpu[2];
    for(int j=0;j<2;j++) {
        if(j)vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,0,NULL,0,NULL,0,NULL);
        vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,stamps,2*j);
        const double begin=clock_us();
        record_one(first^j,t,cap,0);
        cpu[j]=clock_us()-begin;
        vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,stamps,2*j+1);
    }
    submit_pass();
    uint64_t ts[4];
    CHECK(vkGetQueryPoolResults(device,stamps,0,4,sizeof(ts),ts,8,
                                VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)==VK_SUCCESS);
    if(round>=0 && t)for(int j=0;j<2;j++) {
        const uint64_t ticks=(ts[2*j+1]-ts[2*j])&tick_mask;
        CHECK(ticks>0);
        printf("ticks,%d,%s,%d,%d,%d,%.3f,%.3f\n",cap,cases[sc].name,round,t,first^j,
               cpu[j],ticks*ns*.001);
    }
}
static void check_pair(int cap,int sc,int t) {
    for(int phase=0;phase<60/cap-1;phase++) {
        const uint8_t *a=pixels+(phase?3:1)*BYTES,*b=pixels+(4+phase)*BYTES;
        if(sc<NCASES) {
            draw(truth,cases[sc].draw,(float)t-2+(float)(phase+1)/(60/cap));
            for(int j=0;j<2;j++) {
                const uint8_t *image=j?b:a;
                uint64_t abs_err=0,squared=0;
                for(int i=0;i<BYTES;i++)if((i&3)!=3) {
                    int err=image[i]-truth[i];
                    abs_err+=abs(err); squared+=err*err;
                }
                printf("truth,%d,%s,%d,%d,%d,%llu,%llu\n",cap,cases[sc].name,t,phase+1,j,
                       (unsigned long long)abs_err,(unsigned long long)squared);
            }
        }
        unsigned count=0,peak=0;
        uint64_t sum=0;
        for(unsigned i=0;i<BYTES;i++) {
            unsigned delta=abs(a[i]-b[i]);
            if(delta) { sum+=delta; count++; if(delta>peak)peak=delta; }
        }
        printf("diff,%d,%s,%d,%d,%u,%llu,%u\n",cap,sc<NCASES?cases[sc].name:"particles",t,phase+1,count,(unsigned long long)sum,peak);
    }
}
/* Repeat a single draw on fixed inputs to locate bottlenecks. The batch
 * includes submission and one drain, and is not a whole-frame measurement. */
static void isolate(int b,int round,int sc,int stage) {
    VkfiResources *r=b?&reference:&resources;
    VkfiState *s=b?&reference_state:&state;
    unsigned slot=s->current;
    const VkExtent2D a=vkfi_level(r->extent,4),c=vkfi_level(r->extent,3),q=vkfi_level(r->extent,1);
    const int repeats=stage==3?4:25;
    const double begin=clock_us();
    begin_pass();
    for(int j=0;j<repeats;j++) {
#define DRAW(pipe,target,extent,set,phase,last) vkfi_pass(r,cmd,r->motion_pass,r->pipe,r->target,extent,r->set,phase,0,last)
        switch(stage) {
        case 0: DRAW(search,coarsest_target,a,search_sets[slot],0,0); break;
        case 1: DRAW(refine,rough_target,c,refine_sets[slot],0,0); break;
        case 2: DRAW(propagate,coarse_target,c,coarse_sets[slot],0,0); break;
        case 3: DRAW(objects,found_target,c,object_sets[slot],0,0); break;
        case 4: DRAW(propagate,fine_target,r->grid,fine_sets[slot],0,1); break;
        case 5: DRAW(filter,motion_targets[slot],r->grid,filter_set,0,0); break;
        case 6: DRAW(flow,field_target,q,flow_sets[slot],0,0); break;
        case 7: DRAW(context,state_targets[0],q,context_sets[slot],.5f,0); break;
        case 8: DRAW(network,state_targets[1],q,network_sets[0],.5f,0); break;
        case 9: {
            VkImageMemoryBarrier barrier=vkfi_edge(output.image,VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,0,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0,0,NULL,0,NULL,1,&barrier);
            vkfi_pass(r,cmd,r->pass,r->interpolate,output.framebuffer,r->extent,r->sets[slot],.5f,0,0);
            break;
        }
        }
#undef DRAW
    }
    const double recorded=clock_us();
    submit_pass();
    const double done=clock_us();
    if(round>=0)printf("stage,%d,%s,%d,%d,%d,%.3f,%.3f\n",stage,cases[sc].name,round,repeats,b,
                       (recorded-begin)/repeats,(done-begin)/repeats);
}
/* Keep the intermediate comparison separate from all timed submissions. */
static void check_field(const char *name,VkImage a,VkImage b,int w,int h,int sc,int t) {
    Map x=map_new(w,h,4),y=map_new(w,h,4);
    read_image(a,0,&x);
    read_image(b,0,&y);
    int changes=0,active=0;
    float peak=0;
    for(int i=0;i<w*h*4;i++)if(x.p[i]!=y.p[i]) {
        if(changes==0 && w==80)printf("first,%s,%d,%d,%d,%d,%.5f,%.5f\n",name,sc,t,i/4%w,i/4/w,x.p[i],y.p[i]);
        changes++;
        peak=fmaxf(peak,fabsf(x.p[i]-y.p[i]));
    }
    for(int i=0;i<w*h;i++)active+=x.p[i*4+2]<9000;
    printf("field,%s,%d,%d,%d,%d,%.6f\n",name,sc,t,active,changes,peak);
    map_free(&x);map_free(&y);
}
static void verify_fields(int sc,int t) {
    check_field("rough",resources.rough,reference.rough,80,45,sc,t);
    check_field("found",resources.found,reference.found,80,45,sc,t);
    check_field("flow",resources.field,reference.field,320,180,sc,t);
}
static int variation;
static void particles(float x,float y,float t,float rgb[3]) {
    int v=variation;
    float u=x+v*11, h=y+v*13;
    int tile=(int)(u/156.f)+17*(int)(h/100.f);
    float dx=fmodf(u,156)-78,dy=fmodf(h,100)-50;
    float px=dx-(t-.5f)*(102*lattice(tile,v,19)-54),py=dy-(t-.5f)*(60*lattice(tile,v,25)-30);
    float j=6+22*lattice(tile,v,17);
    float tx=x+t*(31.25f+v%8*5.03125f)+v,ty=y-t*(v%7+.34f);
    if(fabsf(px)<j && fabsf(py)<j) {
        for(int k=0;k<3;k++)rgb[k]=.1f+.8f*octave(px,py,6,125+3*tile+k);
    } else for(int k=0;k<3;k++)rgb[k]=sharp(tx,ty,k);
}
static void extra_pairs(int count) {
    for(variation=1;variation<=count;variation++) {
        state=reference_state=(VkfiState){0};
        int cap=variation%2?20:30;
        for(int t=0;t<FRAMES;t++) {
            draw(inputs[0][t],particles,(float)t-1);
            for(int b=0;b<2;b++)run_one(b,-1,0,t,cap,1);
            if(t) {
                check_pair(cap,NCASES+variation,t);
                verify_fields(NCASES+variation,t);
            }
        }
    }
}
/* Sum of Vulkan image requirements, excluding inter-image padding. */
static unsigned long long packed_bytes(const VkfiResources *r) {
    VkDeviceSize size=0;
    for(unsigned i=0;i<2;i++) {
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device,r->luma[i],&req);
        size+=req.size;
    }
    return size;
}
static void benchmark(const char *directory,unsigned bits) {
    if(getenv("VKFI_TICKS")) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(physical,&props);
        ns=props.limits.timestampPeriod;
        CHECK(bits && bits<=64 && ns>0);
        tick_mask=UINT64_MAX>>(64-bits);
        printf("clock,%u,%.5f ns\n",bits,ns);
        const VkQueryPoolCreateInfo info={.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=4};
        CHECK(vkCreateQueryPool(device,&info,NULL,&stamps)==VK_SUCCESS);
    }
    const bool half=mixed;
    reference_shaders=load_shaders(directory,half?"_mixed":"");
    mixed=true; /* allocate a second pipeline with independent history */
    build(2);
    CHECK(resources.preferred_mask==1023);
    printf("packed_luma_bytes,%llu,%llu\n",packed_bytes(&resources),packed_bytes(&reference));
    const int rounds=getenv("VKFI_ROUNDS")?atoi(getenv("VKFI_ROUNDS")):10;
    printf("720p PERF A/B, %s, rounds %d\n",half?"mixed":"FP32",rounds);
    object_size=40; object_vx=64; object_vy=-20; ground_vx=-14; ground_vy=5;
    zoom_rate=.073f; spin=.055f;
    vary_alpha=true;
    for(int sc=0;sc<NCASES;sc++)for(int t=0;t<FRAMES;t++) {
        inputs[sc][t]=malloc(BYTES);
        CHECK(inputs[sc][t]);
        draw(inputs[sc][t],cases[sc].draw,(float)t-1);
    }
    const char *stages=getenv("VKFI_STAGES");
    if(stages)for(int sc=0;sc<NCASES;sc++) {
        state=reference_state=(VkfiState){0};
        for(int t=0;t<FRAMES;t++)for(int b=0;b<2;b++)run_one(b,-1,sc,t,30,0);
        for(int k=0;k<10;k++)if(strchr(stages,'0'+k))for(int j=-1;j<rounds;j++) {
            isolate((j+sc)&1,j,sc,k); isolate(1-((j+sc)&1),j,sc,k);
        }
        fflush(stdout);
    }
    for(int round=-2;round<(stages?-1:rounds);round++) {
        for(int rate=0;rate<2;rate++) {
            const int cap=((round+rate)&1)?20:30;
            for(int i=0;i<NCASES;i++) {
                int sc=(i+3*(round+2))%NCASES;
                state=reference_state=(VkfiState){0};
                for(int t=0;t<FRAMES;t++) {
                    int b=round==-2?0:((round+sc+t)&1);
                    if(stamps && round!=-2) { timed_pair(b,round,sc,t,cap); continue; }
                    run_one(b,round,sc,t,cap,round==-2);
                    run_one(1-b,round,sc,t,cap,round==-2);
                    if(t && round==-2) {
                        check_pair(cap,sc,t);
                        if(cap==30)verify_fields(sc,t);
                    }
                }
            }
        }
        fflush(stdout);
    }
    if(getenv("VKFI_EXTRA"))extra_pairs(atoi(getenv("VKFI_EXTRA")));
    for(int sc=0;sc<NCASES;sc++)for(int t=0;t<FRAMES;t++)free(inputs[sc][t]);
    if(stamps)vkDestroyQueryPool(device,stamps,NULL);
    teardown();
}
