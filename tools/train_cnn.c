/* Trains, measures and exports the network of vk-frame-interpolation.
 * MIT License.
 *
 *   train_cnn                                   from scratch, procedural scenes
 *   train_cnn --from tools/weights.txt --steps 6000 --rate 5e-4
 *             --clip play.rgb:1280x720          continue on recorded footage
 *   train_cnn --from tools/weights.txt --steps 0
 *                                               measure only, no writes
 *   train_cnn --from tools/weights.txt --steps 0 --export
 *                                               explicitly regenerate files
 *   train_cnn --check-grad                      finite differences, no writes
 *
 * With positive steps or --export, the result goes to tools/weights.txt and the
 * weight blocks of frame_context, frame_network and frame_midpoint.
 *
 * A clip is raw RGB24 at 60 fps with sides that are multiples of 4, e.g.
 *   ffmpeg -i play.mp4 -vf scale=1280:720 -pix_fmt rgb24 -f rawvideo play.rgb
 * Every second frame pairs up for 30 to 60 fps (phase 1/2) and every third for
 * 20 to 60 fps (phases 1/3 and 2/3), the frames between are the answers. The
 * last tenth of every clip is never trained on and shows the progress.
 *
 * The vectors come from the real motion passes (motion.h), so the network sees
 * the mistakes it will meet. Runs repeat exactly for the same build, options
 * and seed, whatever the number of threads. */
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include <limits.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
#endif
#include "scenes.h"
#include "network.h"

enum { BATCH=32, CROP=128, MARGIN=16, MAX_CLIPS=64 };
/* Seeds of the training, validation and held-out scenes never meet. The
 * held-out scenes also use textures that no training scene has. */
static const uint64_t VALID_SEED=900000000ull,HELD_SEED=500000000ull;

typedef struct Window { long at; int step; bool history; } Window;
typedef struct Index { Window *v; size_t n; } Index;
typedef struct Clip {
    const char *path;
    int w,h;
    long frames;
    Index train[2],held[2]; /* stride 2, stride 3 */
} Clip;
typedef struct Example { const Clip *clip; Window window; int inner; } Example;
static Clip clips[MAX_CLIPS];
static int clip_count;
static float procedural=1; /* share of procedural pairs */

static double seconds(void) { struct timespec t; timespec_get(&t,TIME_UTC); return (double)t.tv_sec+(double)t.tv_nsec*1e-9; }
static void fail(const char *what,const char *name) { fprintf(stderr,"%s: %s\n",what,name); exit(1); }

/* ---- Training items ---- */
/* Two real frames, the wanted frame between them, the vectors and features. */
typedef struct Item {
    Motion m;                   /* only sizes, pictures, motion and flow */
    uint8_t *older,*newer,*truth,*marked;
    Map evidence;
    float f;
    bool cut;
    Scene scene;
} Item;
static uint8_t *picture(int w,int h) { return grow(NULL,(size_t)w*(size_t)h*4); }
static void item_free(Item *it) {
    map_free(&it->m.flow); map_free(&it->m.motion); map_free(&it->evidence);
    free(it->older); free(it->newer); free(it->truth); free(it->marked);
}
static void item_size(Item *it,int w,int h,int mode) {
    if(it->m.w!=w || it->m.h!=h || it->m.mode!=mode) {
        if(it->m.w)item_free(it);
        it->m=(Motion){.w=w,.h=h,.mode=mode};
        it->m.flow=level_map(w,h,1,4);
        it->m.motion=level_map(w,h,mode>=2?3:2,4);
        it->evidence=map_new(it->m.flow.w,it->m.flow.h,EVIDENCE);
        it->older=picture(w,h); it->newer=picture(w,h); it->truth=picture(w,h);
        it->marked=grow(NULL,(size_t)w*(size_t)h);
    }
    it->m.older.rgba=it->older; it->m.newer.rgba=it->newer;
    memset(it->marked,0,(size_t)w*(size_t)h);
}
static Motion *scratch(Motion work[3],int w,int h,int mode) {
    Motion *m=&work[mode];
    if(m->w!=w || m->h!=h) { if(m->w)motion_free(m); *m=motion_new(w,h,mode); }
    return m;
}
/* Vectors and features of the pair; `before` is the frame before it, if known. */
static void item_finish(Item *it,Motion *work,const uint8_t *before) {
    const size_t last=(size_t)work->last.w*(size_t)work->last.h*4*sizeof(float);
    memset(work->last.p,0,last);
    if(before) { estimate(work,before,it->older); memcpy(work->last.p,work->motion.p,last); }
    estimate(work,it->older,it->newer);
    memcpy(it->m.motion.p,work->motion.p,last);
    memcpy(it->m.flow.p,work->flow.p,(size_t)work->flow.w*(size_t)work->flow.h*4*sizeof(float));
    evidence_all(work,it->f,&it->evidence);
}
static const float PHASES[4]={0.5f,1.f/3.f,0.5f,2.f/3.f};
/* Does a turn by d take the backdrop beyond the search range, also from the
 * repeats of its texture? */
static bool beyond(const Layer *l,Vec d) {
    const float u=2*(l->ta*d.x-l->tb*d.y)/TEX,v=2*(l->tb*d.x+l->ta*d.y)/TEX,k=0.5f*TEX/(l->ta*l->ta+l->tb*l->tb);
    for(int i=0;i<9;i++) {
        const float a=u-floorf(u)-(float)(i%3-1),b=v-floorf(v)-(float)(i/3-1);
        if(fabsf(k*(l->ta*a+l->tb*b))<215 && fabsf(k*(l->ta*b-l->tb*a))<215)return false;
    }
    return true;
}
/* The held-out and validation sets run through modes and phases evenly. */
static void procedural_item(Item *it,Motion work[3],uint64_t seed,bool held,int mode,float f,int8_t *owner) {
    Rng r={seed^0x6a09e667f3bcc908ull};
    item_size(it,FW,FH,mode);
    it->f=f;
    it->cut=chance(&r,0.1f);
    Scene *s=&it->scene;
    random_scene(s,seed,held);
    render(s,0,it->older,NULL);
    if(it->cut) {
        /* Another scene, or a turn beyond the search range: there is nothing
         * to follow, so the nearer real frame is wanted. */
        Scene other;
        random_scene(&other,seed^0x3c6ef372ull,held);
        if(chance(&r,0.5f))for(int i=0;i<30;i++) {
            const Vec turn={either(&r)*uniform(&r,230,700),uniform(&r,-250,250)};
            if(!beyond(&s->layer[0],turn))continue;
            other=*s;
            for(int k=0;k<other.layers;k++) { other.layer[k].c1.x+=turn.x; other.layer[k].c1.y+=turn.y; }
            break;
        }
        render(&other,1,it->newer,NULL);
        memcpy(it->truth,f<0.5f?it->older:it->newer,FW*FH*4);
    } else {
        render(s,1,it->newer,NULL);
        render(s,f,it->truth,owner);
        occlusions(s,f,it->marked);
    }
    uint8_t *before=NULL;
    if(chance(&r,0.7f)) { before=picture(FW,FH); render(s,-1,before,NULL); }
    item_finish(it,scratch(work,FW,FH,mode),before);
    free(before);
}
static bool read_frame(FILE *file,const Clip *c,long at,uint8_t *rgba) {
    const size_t n=(size_t)c->w*(size_t)c->h;
    uint8_t *rgb=grow(NULL,n*3);
    const bool ok=!fseek(file,(long)(n*3)*at,SEEK_SET) && fread(rgb,3,n,file)==n;
    for(size_t i=0;ok && i<n;i++) { memcpy(rgba+4*i,rgb+3*i,3); rgba[4*i+3]=255; }
    free(rgb);
    return ok;
}
/* One sequential scan per clip. Keep four RGB frames and differences
 * for lags 1..3. A window must be continuous through *both* third phases.
 * The same checks apply to history, entirely within its partition. */
typedef struct Delta { double mean; bool changed; } Delta;
typedef struct Differences { Delta lag[3]; } Differences;
static Delta difference(const uint8_t *a,const uint8_t *b,size_t bytes) {
    uint64_t sum=0;
    int maximum=0;
    for(size_t i=0;i<bytes;i++) {
        const int d=abs(a[i]-b[i]);
        sum+=(unsigned)d;
        maximum=imax(maximum,d);
    }
    return (Delta){(double)sum/(double)bytes,maximum>2};
}
static bool continuous(const Differences *d,long at,int step) {
    double low=256,high=0;
    for(int i=0;i<step;i++) {
        const double change=d[at+i].lag[0].mean;
        low=fmin(low,change); high=fmax(high,change);
    }
    /* RGB code values. Reject stills, large jumps and isolated cuts. */
    if(low<0.2 || high>55 || high>=6*low)return false;
    for(int span=2;span<=step;span++)for(int i=0;i+span<=step;i++) {
        const Delta gap=d[at+i].lag[span-1];
        if(gap.mean<0.2 || gap.mean<0.2*low)return false; /* A -> B -> A */
    }
    return d[at].lag[step-1].changed;
}
static void index_clip(Clip *c,FILE *file) {
    const size_t bytes=(size_t)c->w*c->h*3;
    const long split=c->frames-c->frames/10;
    Differences *d=calloc((size_t)c->frames,sizeof(*d));
    if(!d)fail("cannot allocate clip index",c->path);
    uint8_t *ring=grow(NULL,4*bytes);
    rewind(file);
    for(long i=0;i<c->frames;i++) {
        uint8_t *now=ring+(i%4)*bytes;
        if(fread(now,1,bytes,file)!=bytes)fail("cannot read",c->path);
        for(int lag=1;lag<=3 && i>=lag;lag++)
            d[i-lag].lag[lag-1]=difference(now,ring+((i-lag)%4)*bytes,bytes);
    }
    free(ring);
    for(int held=0;held<2;held++)for(int step=2;step<=3;step++) {
        const long first=held?split:0,last=held?c->frames:split;
        Index *idx=&(held?c->held:c->train)[step-2];
        idx->v=grow(NULL,(size_t)(last-first)*sizeof(Window));
        size_t seeds=0;
        for(long at=first;at+step<last;at++) {
            if(!continuous(d,at,step))continue;
            const bool history=at>=first+step && continuous(d,at-step,step);
            idx->v[idx->n++]=(Window){at,step,history};
            seeds+=history;
        }
        printf("%s %s %d->60: %zu valid / %ld windows, %zu with history\n",
               c->path,held?"held":"train",60/step,idx->n,last-first-step,seeds);
    }
    free(d);
    if(!c->train[0].n && !c->train[1].n)fail("no valid training windows",c->path);
}
static void recorded_item(Item *it,Motion work[3],Example sample,int mode) {
    const Clip *c=sample.clip;
    const Window a=sample.window;
    FILE *file=fopen(c->path,"rb");
    if(!file)fail("cannot read",c->path);
    item_size(it,c->w,c->h,mode);
    uint8_t *before=a.history?picture(c->w,c->h):NULL;
    if(!read_frame(file,c,a.at,it->older) || !read_frame(file,c,a.at+a.step,it->newer) ||
       !read_frame(file,c,a.at+sample.inner,it->truth) ||
       (before && !read_frame(file,c,a.at-a.step,before)))fail("cannot read",c->path);
    fclose(file);
    it->f=(float)sample.inner/(float)a.step;
    it->cut=false;
    item_finish(it,scratch(work,c->w,c->h,mode),before);
    free(before);
}
static Example training_example(Rng *rng) {
    const Clip *c=&clips[choose(rng,clip_count)];
    int j=choose(rng,2);
    if(!c->train[j].n)j^=1;
    const Index *index=&c->train[j];
    const Window w=index->v[rng_next(rng)%index->n];
    return (Example){c,w,1+choose(rng,j+1)};
}
static void training_item(Item *it,Motion work[3],uint64_t seed) {
    Rng r={seed^0xa54ff53a5f1d36f1ull};
    const bool recorded=clip_count && !chance(&r,procedural);
    const int mode=choose(&r,3);
    if(recorded) { recorded_item(it,work,training_example(&r),mode); return; }
    procedural_item(it,work,seed,false,mode,PHASES[choose(&r,4)],NULL);
}
/* A crop with changing pixels, and the region around it that decides it. */
static void random_crop(Rng *r,const Item *it,Region *region,Region *inner) {
    const int w=it->m.w&~3,h=it->m.h&~3,cw=imin(CROP,w),ch=imin(CROP,h);
    int x=0,y=0;
    for(int attempt=0;attempt<8;attempt++) {
        x=choose(r,(w-cw)/4+1)*4; y=choose(r,(h-ch)/4+1)*4;
        int busy=0;
        for(int i=0;i<16;i++) {
            const size_t at=4*((size_t)(y+(2*(i/4)+1)*ch/8)*(size_t)it->m.w+(size_t)(x+(2*(i%4)+1)*cw/8));
            for(int c=0;c<3;c++)if(abs(it->older[at+(size_t)c]-it->newer[at+(size_t)c])>2) { busy++; break; }
        }
        if(busy>=4)break;
    }
    const int x0=imax(x-MARGIN,0),y0=imax(y-MARGIN,0),x1=imin(x+cw+MARGIN,w),y1=imin(y+ch+MARGIN,h);
    *region=(Region){x0,y0,x1-x0,y1-y0};
    *inner=(Region){x-x0,y-y0,cw,ch};
}

/* ---- Weights: text file and shader blocks ---- */
static const char *const FILE_HEAD=
    "# Network weights of vk-frame-interpolation. MIT License.\n"
    "# Trained from random numbers by tools/train_cnn.c. Per layer: name,\n"
    "# outputs, inputs, taps (1x1 or 3x3) and dilation, then one row of input\n"
    "# weights per output for each tap (row by row from the top left), then a\n"
    "# row of biases. Values are binary16 numbers.\n";
/* Stage all selected outputs before publishing any of them. Each rename
 * replaces one complete file. Keep sibling hard links until the whole set
 * succeeds, so a failed rename can restore every earlier replacement. */
typedef struct Output {
    char path[1024],tmp[1032],backup[1032];
    bool staged,saved,installed;
} Output;
static Output outputs[4];
static int output_count;
static void cleanup_export(void) {
    while(output_count) {
        Output *o=&outputs[--output_count];
        if(o->installed) {
            if(o->saved?rename(o->backup,o->path):remove(o->path))
                fprintf(stderr,"rollback failed for %s (backup %s)\n",o->path,o->backup);
        } else if(o->saved && remove(o->backup))perror(o->backup);
        if(o->staged && remove(o->tmp))perror(o->tmp);
    }
}
static FILE *stage(const char *path) {
    Output *o=&outputs[output_count++];
    if(strlen(path)>=sizeof(o->path))fail("path too long",path);
    strcpy(o->path,path);
    snprintf(o->tmp,sizeof(o->tmp),"%s.tmp",path);
    snprintf(o->backup,sizeof(o->backup),"%s.bak",path);
    struct stat st;
    if(!lstat(path,&st)) {
        if(!S_ISREG(st.st_mode) || link(path,o->backup))fail("cannot back up",path);
        o->saved=true;
    } else if(errno!=ENOENT)fail("cannot inspect",path);
    FILE *f=fopen(o->tmp,"wbx");
    if(!f)fail("cannot stage",path);
    o->staged=true;
    return f;
}
static void finish_file(FILE *f,const char *path) {
    const int error=ferror(f);
    if(fclose(f) || error)fail("cannot write",path);
}
static void publish(void) {
    for(int i=0;i<output_count;i++) {
        Output *o=&outputs[i];
        if(rename(o->tmp,o->path))fail("cannot install",o->path);
        o->staged=false;
        o->installed=true;
    }
    for(int i=0;i<output_count;i++)outputs[i].installed=false;
    cleanup_export();
}
static void write_weights(const char *path,const float *w) {
    FILE *f=stage(path);
    fputs(FILE_HEAD,f);
    for(int c=0;c<CONVS;c++) {
        const Conv *k=&CONV[c];
        const int taps=k->size*k->size;
        fprintf(f,"%s %d %d %d %d\n",CONV_NAME[c],k->out,k->in,taps,k->dilation);
        const float *p=w+k->at;
        for(int row=0;row<=taps*k->out;row++) {
            const int n=row<taps*k->out?k->in:k->out;
            for(int i=0;i<n;i++)fprintf(f,"%s%.9g",i?" ":"",(double)*p++);
            fputc('\n',f);
        }
    }
    finish_file(f,path);
    float check[WEIGHTS];
    if(!weights_read(outputs[output_count-1].tmp,check) || memcmp(w,check,sizeof(check)))
        fail("invalid staged weights",path);
}
/* Export normal binary16 literals or zero so mixed shaders can flush
 * subnormals. Validate the unrounded optimizer output before saturation. */
static void round_weights(float *w) {
    for(int i=0;i<WEIGHTS;i++) {
        if(!weight_valid(w[i]))fail("non-finite or out-of-range weights","binary16");
        const float q=half(w[i]);
        w[i]=fabsf(q)<0x1p-14f?0:q;
    }
}

/* Push the decisions a little further from the middle of their ranges, so the
 * ones training leaves within a few percent of a limit reach it exactly.
 * Further training starts by taking it back, so it never adds up. */
static void sharpen(float *w,bool on) {
    const Conv *k=&CONV[DECIDE];
    float *fallback=w+k->at+k->in*k->out+3; /* spans 0..1, the others are centred */
    if(!on)*fallback+=0.03125f;
    for(int i=0;i<CONV_SIZE(k->in,k->out,1);i++)w[k->at+i]*=on?1.0625f:1/1.0625f;
    if(on)*fallback-=0.03125f;
}

typedef struct Text { char *p; size_t n,cap; } Text;
static void append(Text *t,const char *s) {
    const size_t n=strlen(s);
    if(t->n+n+1>t->cap) {
        t->cap=2*(t->n+n+1);
        char *p=realloc(t->p,t->cap);
        if(!p)fail("out of memory","text");
        t->p=p;
    }
    memcpy(t->p+t->n,s,n+1);
    t->n+=n;
}
static void append_values(Text *t,const char *type,const float *v,int n) {
    char s[32];
    append(t,type); append(t,"(");
    for(int i=0;i<n;i++) {
        snprintf(s,sizeof(s),"%s%.9g",i?",":"",(double)v[i]);
        append(t,s);
        /* GLSL reads a number without point or exponent as an integer. */
        if(!strpbrk(s,".e"))append(t,".0");
    }
    append(t,")");
}
/* Four outputs from `group`: one chain of multiply-adds that starts at the
 * bias, a column of weights per input. */
static void append_group(Text *t,const float *w,const Conv *k,int group,const char *const *inputs) {
    const int taps=k->size*k->size;
    append(t,"        ");
    append_values(t,"VALUE4",w+k->at+k->in*k->out*taps+4*group,4);
    for(int i=0;i<k->in*taps;i++) {
        float column[4];
        const char part[3]={'.',"xyzw"[i%4],0};
        for(int r=0;r<4;r++)column[r]=w[k->at+(i/k->in*k->out+4*group+r)*k->in+i%k->in];
        append(t,i%2?"+":"+\n        ");
        append_values(t,"VALUE4",column,4);
        append(t,"*"); append(t,inputs[i/4]); append(t,part);
    }
}
static void append_layer(Text *t,const float *w,const Conv *k,const char *const *inputs,const char *name,const char *indent) {
    for(int g=0;g<k->out/4;g++) {
        char s[64];
        snprintf(s,sizeof(s),"%sVALUE4 %s%d=leaky(\n",indent,name,g);
        append(t,s);
        append_group(t,w,k,g,inputs);
        append(t,");\n");
    }
}
static void replace_block(const char *folder,const char *name,const char *block) {
    static const char *const begin="// BEGIN WEIGHTS\n",*const end="// END WEIGHTS";
    char path[1024];
    if(snprintf(path,sizeof(path),"%s/%s",folder,name)>=(int)sizeof(path))fail("path too long",folder);
    FILE *f=fopen(path,"rb");
    if(!f)fail("cannot read",path);
    Text old={0},new={0};
    char line[4096];
    while(fgets(line,sizeof(line),f))append(&old,line);
    const int error=ferror(f);
    if(fclose(f) || error)fail("cannot read",path);
    char *a=old.p?strstr(old.p,begin):NULL,*b=a?strstr(a,end):NULL;
    if(!b || strstr(a+1,begin) || strstr(old.p,end)!=b || strstr(b+1,end))fail("invalid weight block in",path);
    while(b[-1]==' ')b--;
    a+=strlen(begin);
    const char keep=*a;
    *a=0; append(&new,old.p); *a=keep;
    append(&new,block);
    append(&new,b);
    f=stage(path);
    if(fwrite(new.p,1,new.n,f)!=new.n)fail("cannot write",path);
    finish_file(f,path);
    free(old.p); free(new.p);
}
static void write_shaders(const char *folder,const float *w) {
    static const char *const hidden[4]={"h0","h1","h2","h3"};
    static const char *const features[EVIDENCE/4]={"e0","e1","e2","e3","e4","e5","e6","e7","e8"};
    static const char *const taps[9]={"s0","s1","s2","s3","s4","s5","s6","s7","s8"};
    static const char *const pixel[(PIXEL+STATE)/4]={"p0","p1","p2","p3","s"};
    Text t={0};
    append_layer(&t,w,&CONV[ENCODE],features,"h","    ");
    append(&t,"    state=vec4(\n");
    append_group(&t,w,&CONV[REDUCE],0,hidden);
    append(&t,");\n");
    replace_block(folder,"frame_context.frag",t.p);
    t.n=0;
    for(int b=0;b<BLOCKS;b++) {
        append(&t,b?"    } else {\n":"    if(cfg.first<0.5) {\n");
        append_layer(&t,w,&CONV[SPREAD0+2*b],taps,"h","    ");
        append(&t,"    result=vec4(s4+\n");
        append_group(&t,w,&CONV[MERGE0+2*b],0,hidden);
        append(&t,");\n");
    }
    append(&t,"    }\n");
    replace_block(folder,"frame_network.frag",t.p);
    t.n=0;
    append_layer(&t,w,&CONV[JOIN],pixel,"h","        ");
    append(&t,"        z=\n");
    append_group(&t,w,&CONV[DECIDE],0,hidden);
    append(&t,";\n");
    replace_block(folder,"frame_midpoint.frag",t.p);
    free(t.p);
}

/* ---- Measurement ---- */
/* The synthesis rules of the release before the network (184bfa9), on the same
 * vectors: the "without" side of the comparison. */
static float trusted(float e,float change) { return e<=0.03f?1:1-smooth_step(0.55f*change,0.9f*change,e); }
static bool within(const Motion *m,float x,float y) { return !outside(m,x,y); }
static Vec2 vector_at(const float *t[4],int c,float tx,float ty,const float *n) {
    float far=0;
    const Vec2 near={n[c],n[c+1]};
    for(int i=0;i<4;i++)far=fmaxf(far,apart((Vec2){t[i][c],t[i][c+1]},near));
    if(far>0.5f)return near;
    const float w[4]={(1-tx)*(1-ty),tx*(1-ty),(1-tx)*ty,tx*ty};
    Vec2 v={0,0};
    for(int i=0;i<4;i++) { v.x+=w[i]*t[i][c]; v.y+=w[i]*t[i][c+1]; }
    return v;
}
static void rules(const Motion *m,int x,int y,float f,float out[3]) {
    const int w=m->w,h=m->h;
    const uint8_t *o=m->older.rgba+4*(y*w+x),*n=m->newer.rgba+4*(y*w+x);
    float old[3],now[3],rest[3],A[3],B[3],C[3],D[3],T[3];
    for(int c=0;c<3;c++) { old[c]=(float)o[c]/255.f; now[c]=(float)n[c]/255.f; }
    const float change=largest(old,now),history=0.5f*(1-smooth_step(0.07f,0.25f,change));
    for(int c=0;c<3;c++) { rest[c]=f<0.5f?old[c]:f==0.5f?now[c]+(old[c]-now[c])*history:now[c]; out[c]=now[c]; }
    if(change<=0.008f)return;
    const Map *L=&m->motion;
    const float px=(float)x+0.5f,py=(float)y+0.5f,g=1-f;
    const float gx=px/(float)w*(float)L->w-0.5f,gy=py/(float)h*(float)L->h-0.5f,fx=floorf(gx),fy=floorf(gy),tx=gx-fx,ty=gy-fy;
    const float *t[4]={fetch(L,(int)fx,(int)fy),fetch(L,(int)fx+1,(int)fy),fetch(L,(int)fx,(int)fy+1),fetch(L,(int)fx+1,(int)fy+1)};
    const float *nearest=t[(ty>=0.5f)*2+(tx>=0.5f)];
    const Vec2 v=vector_at(t,0,tx,ty,nearest);
    Vec2 u=vector_at(t,2,tx,ty,nearest);
    bool borrowed=false;
    const float separation=apart(u,v);
    float best=separation+0.5f;
    for(int i=0;i<8;i++) {
        const Vec2 q={t[i>>1][2*(i&1)],t[i>>1][2*(i&1)+1]};
        if(apart(q,v)>best) { best=apart(q,v); u=q; borrowed=true; }
    }
    const float ax=px-f*v.x,ay=py-f*v.y,bx=px+g*v.x,by=py+g*v.y;
    const bool ina=within(m,ax,ay),inb=within(m,bx,by);
    colour_at(m->older.rgba,w,h,ax,ay,A); colour_at(m->newer.rgba,w,h,bx,by,B);
    const float e=ina && inb?largest(A,B):2;
    float share=trusted(e,change),warped[3];
    for(int c=0;c<3;c++)out[c]=warped[c]=g*A[c]+f*B[c];
    if(share>=1)return;
    if(borrowed || separation>0.5f) {
        const float cx=px-f*u.x,cy=py-f*u.y,dx=px+g*u.x,dy=py+g*u.y;
        const bool in1=within(m,cx,cy) && within(m,dx,dy);
        colour_at(m->older.rgba,w,h,cx,cy,C); colour_at(m->newer.rgba,w,h,dx,dy,D);
        const float e1=in1?largest(C,D):2,tolerance=borrowed?0.04f:fmaxf(0.04f,0.4f*fminf(e,1));
        if(e1<=0.03f) { for(int c=0;c<3;c++)out[c]=g*C[c]+f*D[c]; return; }
        float covered=2,uncovered=2;
        if(inb && within(m,bx-u.x,by-u.y)) { colour_at(m->older.rgba,w,h,bx-u.x,by-u.y,T); covered=largest(B,T); }
        if(ina && within(m,ax+u.x,ay+u.y)) { colour_at(m->newer.rgba,w,h,ax+u.x,ay+u.y,T); uncovered=largest(A,T); }
        if(covered<=tolerance && covered<0.5f*uncovered && ina) { memcpy(out,A,sizeof(A)); return; }
        if(uncovered<=tolerance && uncovered<0.5f*covered && inb) { memcpy(out,B,sizeof(B)); return; }
        if(in1 && !borrowed && trusted(e1,change)>share) {
            share=trusted(e1,change);
            for(int c=0;c<3;c++)warped[c]=g*C[c]+f*D[c];
        }
    }
    if(ina!=inb && (v.x!=0 || v.y!=0)) { memcpy(out,ina?A:B,sizeof(A)); return; }
    for(int c=0;c<3;c++)out[c]=rest[c]+(warped[c]-rest[c])*share;
}
/* Sums over the pixels of a set. */
enum { CHANGED, HIDDEN_ONCE, OBJECTS, ZOOMED, CUT, EVERY, KINDS };
typedef struct Score { double error[KINDS],count[KINDS],square,detail,sharp,stuck,moved; } Score;
static float grey(const uint8_t *p) { return 0.25f*(float)p[0]+0.5f*(float)p[1]+0.25f*(float)p[2]; }
static void measure(Score *s,const Item *it,const uint8_t *image,const int8_t *owner,const uint8_t *hidden) {
    const int w=it->m.w,h=it->m.h;
    for(int y=0;y<h;y++)for(int x=0;x<w;x++) {
        const size_t i=(size_t)y*(size_t)w+(size_t)x;
        const uint8_t *o=image+4*i,*t=it->truth+4*i,*a=it->older+4*i,*b=it->newer+4*i;
        int e=0,q=0,change=0,away=0,step=0;
        for(int c=0;c<3;c++) {
            const int d=abs(o[c]-t[c]);
            e+=d; q+=d*d;
            change=imax(change,abs(a[c]-b[c])); away=imax(away,abs(b[c]-t[c])); step=imax(step,abs(b[c]-o[c]));
        }
        if(it->cut) { s->error[CUT]+=e; s->count[CUT]+=3; continue; }
        s->error[EVERY]+=e; s->count[EVERY]+=3; s->square+=q;
        if(change<=2)continue;
        s->error[CHANGED]+=e; s->count[CHANGED]+=3;
        if(owner[i]) { s->error[OBJECTS]+=e; s->count[OBJECTS]+=3; }
        if(hidden[i]) { s->error[HIDDEN_ONCE]+=e; s->count[HIDDEN_ONCE]+=3; }
        else if(x+1<w && y+1<h) { /* gradient kept where nothing is hidden */
            s->sharp+=fabsf(grey(o+4)-grey(o))+fabsf(grey(o+4*w)-grey(o));
            s->detail+=fabsf(grey(t+4)-grey(t))+fabsf(grey(t+4*w)-grey(t));
        }
        if(it->scene.camera>=2) { s->error[ZOOMED]+=e; s->count[ZOOMED]+=3; }
        if(away>8) { s->moved++; s->stuck+=step<=2; }
    }
}
static void add_score(Score *a,const Score *b) {
    for(int i=0;i<KINDS;i++) { a->error[i]+=b->error[i]; a->count[i]+=b->count[i]; }
    a->square+=b->square; a->detail+=b->detail; a->sharp+=b->sharp;
    a->stuck+=b->stuck; a->moved+=b->moved;
}
static void print_score(const char *name,const Score *s) {
    double mean[KINDS];
    char text[KINDS][16];
    for(int k=0;k<KINDS;k++) {
        mean[k]=s->error[k]/(s->count[k]+1e-9);
        snprintf(text[k],sizeof(text[k]),s->count[k]>0?"%.3f":"-",mean[k]);
    }
    printf("  %-22s %6s %7.2f %8s %8s %9s %7.1f%% %7.2f%% %7s\n",name,text[CHANGED],
           s->count[EVERY]?10*log10(65025.0*s->count[EVERY]/(s->square+1e-9)):0,text[HIDDEN_ONCE],text[OBJECTS],text[ZOOMED],
           100*s->sharp/(s->detail+1e-9),100*s->stuck/(s->moved+1e-9),text[CUT]);
}
/* A fixed list per cadence for all three modes and all baselines. */
enum { VALIDATION, HELD_OUT, RECORDED };
static void compare(int kind,int n,const Example *examples,const float *weights,const float *baseline) {
    static const char *const title[]={"Validation scenes","Held-out scenes","Recorded pairs kept out of training"};
    printf("%s: mean error (0..255) of changed pixels, PSNR (dB) of all, error where the\n"
           "surface is hidden in one real frame, on independent objects, under zoom/roll/tilt, gradient\n"
           "kept, share stuck at the newer frame, error at cuts\n",title[kind]);
    for(int mode=0;mode<3;mode++) {
        const int columns=baseline?3:2;
        Score sum[3]={0},*each=calloc((size_t)n*columns,sizeof(Score));
        if(!each)fail("out of memory","scores");
#pragma omp parallel
        {
            Motion work[3];
            Item it;
            Work k;
            memset(work,0,sizeof(work));
            memset(&it,0,sizeof(it));
            memset(&k,0,sizeof(k));
            int8_t *owner=NULL;
            uint8_t *hidden=NULL,*image=NULL;
#pragma omp for schedule(dynamic)
            for(int i=0;i<n;i++) {
                int w=FW,h=FH;
                if(kind==RECORDED) {
                    memset(&it.scene,0,sizeof(it.scene));
                    recorded_item(&it,work,examples[i],mode);
                    w=it.m.w; h=it.m.h;
                }
                const size_t full=(size_t)w*(size_t)h;
                owner=grow(owner,full); hidden=grow(hidden,full); image=grow(image,4*full);
                memset(owner,0,full); memset(hidden,0,full);
                if(kind!=RECORDED)procedural_item(&it,work,(kind==HELD_OUT?HELD_SEED:VALID_SEED)+(uint64_t)i,kind==HELD_OUT,mode,PHASES[i%4],owner);
                if(kind!=RECORDED && !it.cut)for(int y=0;y<h;y++)for(int x=0;x<w;x++) {
                    const int l=owner[y*w+x];
                    const float px=(float)x+0.5f,py=(float)y+0.5f;
                    hidden[y*w+x]=!seen_at(&it.scene,l,px,py,it.f,0) || !seen_at(&it.scene,l,px,py,it.f,1);
                }
                const Region all={0,0,w,h};
                network_forward(&k,&it.m,&it.evidence,it.f,blocks_of(mode),weights,all);
                network_image(&k,&it.m,it.f,all,image);
                Score *row=each+(size_t)columns*i;
                measure(row,&it,image,owner,hidden);
                if(baseline) {
                    if(!memcmp(weights,baseline,sizeof(float)*WEIGHTS))row[2]=row[0];
                    else {
                        network_forward(&k,&it.m,&it.evidence,it.f,blocks_of(mode),baseline,all);
                        network_image(&k,&it.m,it.f,all,image);
                        measure(row+2,&it,image,owner,hidden);
                    }
                }
                for(int y=0;y<h;y++)for(int x=0;x<w;x++) {
                    float c[3];
                    rules(&it.m,x,y,it.f,c);
                    for(int j=0;j<3;j++)image[4*(y*w+x)+j]=(uint8_t)(fclamp(c[j],0,1)*255.f+0.5f);
                }
                measure(row+1,&it,image,owner,hidden);
            }
            for(int i=0;i<3;i++)if(work[i].w)motion_free(&work[i]);
            work_free(&k); free(owner); free(hidden); free(image);
            if(it.m.w)item_free(&it);
        }
        for(int i=0;i<n;i++)for(int j=0;j<columns;j++)add_score(&sum[j],each+(size_t)columns*i+j);
        free(each);
        if(!mode)printf("  %-22s %6s %7s %8s %8s %9s %8s %8s %7s\n","","error","PSNR","hidden","objects","zoom/roll","gradient","stuck","cut");
        char line[64];
        snprintf(line,sizeof(line),"mode %d with network",mode);
        print_score(line,&sum[0]);
        if(baseline) {
            snprintf(line,sizeof(line),"mode %d frozen --from",mode);
            print_score(line,&sum[2]);
        }
        snprintf(line,sizeof(line),"mode %d 184bfa9 rules",mode);
        print_score(line,&sum[1]);
    }
    fflush(stdout);
}

/* Spread a bounded number of unique starts across each clip's last
 * tenth. Never reuse a short tail to fill a quota. Both thirds use the
 * very same windows, and each target contributes once to the table. */
static void compare_clips(int limit,const float *weights,const float *baseline) {
    for(int j=0;j<2;j++) {
        size_t n=0;
        for(int i=0;i<clip_count;i++) {
            const size_t count=clips[i].held[j].n;
            n+=count<(size_t)limit?count:(size_t)limit;
        }
        const int step=j+2;
        if(n>(size_t)INT_MAX/(step-1))fail("too many held examples","--evaluate");
        printf("Held %d->60: %zu distinct windows, %zu targets (%s) per mode\n",
               60/step,n,n*(step-1),j?"1/3 and 2/3":"1/2");
        if(!n)continue;
        Example *examples=grow(NULL,n*(step-1)*sizeof(*examples));
        size_t at=0;
        for(int i=0;i<clip_count;i++) {
            const Index *idx=&clips[i].held[j];
            const size_t take=idx->n<(size_t)limit?idx->n:(size_t)limit;
            for(size_t k=0;k<take;k++) {
                const Window w=idx->v[k*(idx->n/take)+k*(idx->n%take)/take];
                for(int inner=1;inner<step;inner++)examples[at++]=(Example){&clips[i],w,inner};
            }
        }
        compare(RECORDED,(int)at,examples,weights,baseline);
        free(examples);
    }
}

/* ---- Training ---- */
static void initialise(float *w,uint64_t seed) {
    /* He initialisation scaled per layer: residual and decision layers start
     * small, so training starts near a plain two-sided blend. */
    static const float scale[CONVS]={1,0.7f,1,0.3f,1,0.3f,1,0.1f};
    Rng r={seed};
    memset(w,0,WEIGHTS*sizeof(float));
    for(int c=0;c<CONVS;c++) {
        const Conv *k=&CONV[c];
        const int taps=k->size*k->size;
        const float s=scale[c]*sqrtf(2.f/(float)(k->in*taps));
        for(int i=0;i<k->in*k->out*taps;i++) {
            const float a=sqrtf(-2*logf(uniform(&r,1e-6f,1))),b=6.2831853f*uniform(&r,0,1);
            w[k->at+i]=s*a*cosf(b);
        }
    }
}
/* The last warm-up step is the unique peak. The final step reaches
 * exactly zero, except for a one-update run which uses the peak. */
static float schedule(int step,int steps) {
    const int warm=imin(200,steps/10+1);
    if(step<warm)return (float)(step+1)/(float)warm;
    if(step+1==steps)return 0;
    return 0.5f*(1+cosf(3.14159265f*(float)(step+1-warm)/(float)(steps-warm)));
}
static void train(float *w,int steps,float rate,int pool,int fresh,uint64_t seed) {
    const int threads=omp_get_max_threads();
    Item *items=calloc((size_t)pool,sizeof(Item));
    Motion (*work)[3]=calloc((size_t)threads,sizeof(*work));
    Work *nets=calloc((size_t)threads,sizeof(Work));
    float *grads=grow(NULL,BATCH*WEIGHTS*sizeof(float)),*m=calloc(WEIGHTS,sizeof(float)),*v=calloc(WEIGHTS,sizeof(float));
    if(!items || !work || !nets || !m || !v)fail("out of memory","training pool");
    const uint64_t first=seed*1000003ull;
    double start=seconds(),shown=start,loss=0;
#pragma omp parallel for schedule(dynamic)
    for(int i=0;i<pool;i++)training_item(&items[i],work[omp_get_thread_num()],first+(uint64_t)i);
    uint64_t made=(uint64_t)pool;
    printf("%d training pairs in %.1f s\n",pool,seconds()-start);
    fflush(stdout);
    Rng r={seed^0x1f83d9abfb41bd6bull};
    size_t since=0;
    for(int step=0;step<steps;step++) {
        /* New pairs replace the oldest ones while the others are used. */
        const int spot=(int)(made%(uint64_t)pool);
        struct { int item; Region region,inner; } job[BATCH];
        double part[BATCH];
        size_t changed[BATCH];
        for(int b=0;b<BATCH;b++) {
            job[b].item=(spot+fresh+choose(&r,pool-fresh))%pool;
            random_crop(&r,&items[job[b].item],&job[b].region,&job[b].inner);
        }
        memset(grads,0,BATCH*WEIGHTS*sizeof(float));
#pragma omp parallel for schedule(dynamic)
        for(int j=0;j<fresh+BATCH;j++) {
            const int t=omp_get_thread_num(),b=j-fresh;
            if(b<0) { training_item(&items[(spot+j)%pool],work[t],first+made+(uint64_t)j); continue; }
            const Item *it=&items[job[b].item];
            const int blocks=blocks_of(it->m.mode);
            network_forward(&nets[t],&it->m,&it->evidence,it->f,blocks,w,job[b].region);
            part[b]=network_backward(&nets[t],it->truth,it->marked,it->m.w,it->f,blocks,w,grads+b*WEIGHTS,job[b].region,job[b].inner);
            changed[b]=nets[t].changed;
        }
        made+=(uint64_t)fresh;
        size_t pixels=0;
        for(int b=0;b<BATCH;b++) { pixels+=changed[b]; loss+=part[b]*(double)changed[b]; }
        since+=pixels;
        /* Adam with decoupled decay, linear warm-up and a cosine to zero. */
        const float lr=rate*schedule(step,steps);
        const float ca=1-powf(0.9f,(float)(step+1)),cb=1-powf(0.999f,(float)(step+1));
        for(int i=0;pixels && i<WEIGHTS;i++) {
            float g=0;
            for(int b=0;b<BATCH;b++)g+=grads[b*WEIGHTS+i]*(float)changed[b];
            g/=(float)pixels;
            m[i]=0.9f*m[i]+0.1f*g;
            v[i]=0.999f*v[i]+0.001f*g*g;
            w[i]-=lr*(m[i]/ca/(sqrtf(v[i]/cb)+1e-8f)+1e-4f*w[i]);
        }
        if(step+1==steps || seconds()-shown>20) {
            shown=seconds();
            printf("step %6d/%d  loss %.5f  %.0f s\n",step+1,steps,since?loss/(double)since:0,shown-start);
            fflush(stdout);
            loss=0; since=0;
        }
    }
    for(int t=0;t<threads;t++) { work_free(&nets[t]); for(int i=0;i<3;i++)if(work[t][i].w)motion_free(&work[t][i]); }
    for(int i=0;i<pool;i++)item_free(&items[i]);
    free(items); free(work); free(nets); free(grads); free(m); free(v);
}
/* Independent loss evaluation in double precision, using the unquantized
 * composited colour as in training. Do not call the gradient routine here. */
static double numeric_loss(const Work *k,const Item *it) {
    const size_t full=(size_t)it->m.w*it->m.h;
    size_t count=0;
    double sum=0;
    for(size_t i=0;i<full;i++) {
        if(k->pixel[i].kind==STILL)continue;
        float z[DECISIONS],s[STATE],colour[3];
        for(int c=0;c<DECISIONS;c++)z[c]=k->z[c*full+i];
        for(int c=0;c<STATE;c++)s[c]=k->up[c*full+i];
        compose(k->pixel+i,it->f,z,s,colour,NULL,0,NULL,NULL);
        for(int c=0;c<3;c++) {
            const double e=colour[c]-it->truth[4*i+c]/255.;
            sum+=(it->marked[i]?OCCLUDED:1)*sqrt(e*e+1e-5);
        }
        count++;
    }
    return count?sum/(3*count):0;
}
static int gradient_check(void) {
    /* Include both dilations, repeated edges, interpolation, single and
     * layered flow, skipped pixels, marks and both signs of the leaky ReLU.
     * Biases keep finite differences away from switches and clip points. */
    enum { SIDE=12, N=SIDE*SIDE };
    Item it={0};
    item_size(&it,SIDE,SIDE,0);
    it.f=1.f/3.f;
    const Region all={0,0,SIDE,SIDE};
    Rng rng={111};
    for(int i=0;i<N;i++) {
        for(int c=0;c<3;c++) {
            it.older[4*i+c]=(uint8_t)(50+choose(&rng,100));
            it.newer[4*i+c]=i%5?(uint8_t)(110+choose(&rng,90)):it.older[4*i+c];
            it.truth[4*i+c]=(uint8_t)(35+choose(&rng,180));
        }
        it.marked[i]=i%7==0;
    }
    for(int i=0;i<N/16;i++) {
        float *v=it.m.flow.p+4*i;
        v[0]=0.625f; v[1]=-0.375f;
        v[2]=i%3?-0.75f:v[0]; v[3]=i%3?0.5f:v[1];
        for(int c=0;c<EVIDENCE;c++)it.evidence.p[i*EVIDENCE+c]=uniform(&rng,-1,1);
    }
    float w[WEIGHTS],grad[WEIGHTS]={0},errors[(BLOCKS+1)*STATE*N/16];
    for(int i=0;i<WEIGHTS;i++)w[i]=uniform(&rng,-0.04f,0.04f);
    for(int l=0;l<CONVS;l++) {
        const Conv *c=&CONV[l];
        float *bias=w+c->at+c->in*c->out*c->size*c->size;
        if(!(l&1))for(int j=0;j<c->out;j++)bias[j]=j%3?0.35f:-0.35f;
        else if(l==REDUCE)bias[3]=0.4f;
        else if(l==DECIDE) { bias[0]=0.08f; bias[1]=0.12f; bias[2]=-0.2f; bias[3]=0.32f; }
    }
    Work k={.round_error=errors};
    network_forward(&k,&it.m,&it.evidence,it.f,BLOCKS,w,all);
    const double loss=network_backward(&k,it.truth,it.marked,SIDE,it.f,BLOCKS,w,grad,all,all);
    if(k.changed!=N-(N+4)/5 || fabs(loss-numeric_loss(&k,&it))>1e-6)fail("incorrect loss","--check-grad");
    k.frozen=true;
    const float epsilon=0.002f;
    double worst=0;
    unsigned bad=0;
    for(int i=0;i<WEIGHTS;i++) {
        const float orig=w[i];
        w[i]=orig+epsilon;
        network_forward(&k,&it.m,&it.evidence,it.f,BLOCKS,w,all);
        const double plus=numeric_loss(&k,&it);
        w[i]=orig-epsilon;
        network_forward(&k,&it.m,&it.evidence,it.f,BLOCKS,w,all);
        const double minus=numeric_loss(&k,&it);
        w[i]=orig;
        const double numeric=(plus-minus)/((orig+epsilon)-(orig-epsilon)),err=fabs(numeric-grad[i]);
        if(!(err<=5e-6+0.005*fabs(numeric))) {
            if(bad<5)fprintf(stderr,"weight %d: analytic %.8g, numerical %.8g\n",i,grad[i],numeric);
            bad++;
        }
        worst=fmax(worst,err);
    }
    printf("gradient check: %d weights, %zu changed pixels, max abs error %.3g, %u failures (frozen binary16 rounding errors)\n",
           WEIGHTS,k.changed,worst,bad);
    work_free(&k);
    item_free(&it);
    return bad?1:0;
}
static int count_arg(const char *text) {
    char *end;
    const long n=strtol(text,&end,10);
    if(end==text || *end || n<0 || n>INT_MAX)fail("invalid count",text);
    return (int)n;
}
static void add_clip(char *text) {
    Clip c={.path=text};
    char *colon=strrchr(text,':');
    char *sep=colon?strchr(colon+1,'x'):NULL;
    if(!sep || clip_count==MAX_CLIPS)fail("--clip needs FILE:WIDTHxHEIGHT",text);
    *sep=0;
    c.w=count_arg(colon+1);
    c.h=count_arg(sep+1);
    *colon=0;
    if(c.w<128 || c.h<128 || c.w%4 || c.h%4)
        fail("clip dimensions must be multiples of 4 and at least 128",text);
    FILE *f=fopen(text,"rb");
    if(!f || fseek(f,0,SEEK_END))fail("cannot read",text);
    const long size=ftell(f);
    if(size<0 || c.w>INT_MAX/4/c.h)fail("unsupported clip size",text);
    const long bytes=(long)c.w*c.h*3;
    if(size%bytes)fail("partial RGB frame",text);
    c.frames=size/bytes;
    if(c.frames<100)fail("a clip needs 100 frames",text);
    for(int i=0;i<clip_count;i++)if(!strcmp(text,clips[i].path))fail("duplicate clip",text);
    index_clip(&c,f);
    fclose(f);
    clips[clip_count++]=c;
}
int main(int argc,char **argv) {
    const char *from=NULL,*to="tools/weights.txt",*shaders=".";
    int steps=12000,pool=384,fresh=1,scenes=96;
    float rate=3e-3f,mixed=-1;
    uint64_t seed=1;
    bool export_files=false,check_grad=false;
    for(int i=1;i<argc;i++) {
        const char *o=argv[i];
        if(!strcmp(o,"--check-grad")) { check_grad=true; continue; }
        if(!strcmp(o,"--export")) { export_files=true; continue; }
        if(!strcmp(o,"--help")) {
            puts("train_cnn [--from FILE] [--steps N] [--rate R] [--seed S] [--pool N] [--fresh N]\n"
                 "          [--clip FILE:WxH ...] [--procedural P] [--evaluate N]\n"
                 "          [--to FILE|-] [--shaders DIR|-] [--export] [--check-grad]\n"
                 "Positive steps export. --steps 0 measures only unless --export is given.\n"
                 "--check-grad runs finite differences only and writes nothing.");
            return 0;
        }
        if(i+1>=argc)fail("option without value",o);
        char *v=argv[++i];
        if(!strcmp(o,"--from"))from=v;
        else if(!strcmp(o,"--to"))to=v;
        else if(!strcmp(o,"--shaders"))shaders=v;
        else if(!strcmp(o,"--steps"))steps=count_arg(v);
        else if(!strcmp(o,"--rate"))rate=(float)atof(v);
        else if(!strcmp(o,"--pool"))pool=imax(count_arg(v),2);
        else if(!strcmp(o,"--fresh"))fresh=imax(count_arg(v),0);
        else if(!strcmp(o,"--seed"))seed=strtoull(v,NULL,10);
        else if(!strcmp(o,"--evaluate"))scenes=count_arg(v);
        else if(!strcmp(o,"--procedural"))mixed=(float)atof(v);
        else if(!strcmp(o,"--clip"))add_clip(v);
        else fail("unknown option",o);
    }
    if(check_grad)return gradient_check();
    if(!isfinite(rate) || rate<0 || !isfinite(mixed) || mixed>1)fail("invalid rate or procedural share","--help");
    fresh=imin(fresh,pool/2);
    procedural=mixed>=0?mixed:clip_count?0.25f:1.f;
    static float w[WEIGHTS],frozen[WEIGHTS];
    if(!from)initialise(w,seed);
    else {
        if(!weights_read(from,w))fail("invalid weights in",from);
        memcpy(frozen,w,sizeof(frozen));
    }
    const double start=seconds();
    if(scenes || (steps && procedural>0))bake_textures(1);
    printf("%d weights, %d threads, textures in %.1f s\n",WEIGHTS,omp_get_max_threads(),seconds()-start);
    if(steps>0) {
        if(from)sharpen(w,false);
        train(w,steps,rate,pool,fresh,seed);
        sharpen(w,true);
    }
    round_weights(w);
    if(steps || export_files) {
        if(atexit(cleanup_export))fail("cannot register export rollback","atexit");
        if(strcmp(to,"-"))write_weights(to,w);
        if(strcmp(shaders,"-"))write_shaders(shaders,w);
        publish();
    }
    if(scenes>0) {
        const float *baseline=from?frozen:NULL;
        compare(VALIDATION,scenes,NULL,w,baseline);
        compare(HELD_OUT,scenes,NULL,w,baseline);
        if(clip_count)compare_clips(scenes,w,baseline);
    }
    for(int i=0;i<clip_count;i++)for(int j=0;j<2;j++) {
        free(clips[i].train[j].v);
        free(clips[i].held[j].v);
    }
    free(texture_bank);
    return 0;
}
