/* The occlusion and synthesis network of vk-frame-interpolation on the CPU:
 * features, forward pass, composition and hand-written gradients. MIT License.
 *
 * frame_context, frame_network and frame_midpoint repeat this file; change
 * them together. The network has two scales.
 *
 *   1/4 resolution: 36 features of what the two motion layers explain around
 *   each 4x4 pixels -> 1x1 convolution to 16 channels -> leaky ReLU -> 1x1 to
 *   a state of 4 channels, then up to two residual blocks (3x3 to 16, leaky
 *   ReLU, 1x1 to 4; the second one with dilation 2).
 *
 *   Full resolution, where there are two layers: the state, read bilinearly,
 *   and 16 features of the pixel's own colours -> 8 hidden units -> leaky ReLU
 *   -> 4 decisions. They mix the two layers, lean each towards one real frame
 *   where the other one hides the surface, and fall back to the nearer real
 *   frame. Where there is one layer its two samples are blended, and where
 *   they disagree the fourth state channel alone decides the fallback. The
 *   third one scales the interpolation detail everywhere.
 *
 * Every output is a convex mix of real samples plus bounded detail, so the
 * network can choose badly but never invent a colour. */
#ifndef VKFI_NETWORK_H
#define VKFI_NETWORK_H
#include "motion.h"
#include <ctype.h>

enum { EVIDENCE=36, WIDTH=16, STATE=4, PIXEL=16, HIDDEN=8, DECISIONS=4, BLOCKS=2 };
typedef struct Conv { int in,out,size,dilation,at; } Conv; /* weights [tap][out][in], then biases */
enum { ENCODE,REDUCE,SPREAD0,MERGE0,SPREAD1,MERGE1,JOIN,DECIDE,CONVS };
#define CONV_SIZE(in,out,taps) ((in)*(out)*(taps)+(out))
enum {
    AT_REDUCE=CONV_SIZE(EVIDENCE,WIDTH,1), AT_SPREAD0=AT_REDUCE+CONV_SIZE(WIDTH,STATE,1),
    AT_MERGE0=AT_SPREAD0+CONV_SIZE(STATE,WIDTH,9), AT_SPREAD1=AT_MERGE0+CONV_SIZE(WIDTH,STATE,1),
    AT_MERGE1=AT_SPREAD1+CONV_SIZE(STATE,WIDTH,9), AT_JOIN=AT_MERGE1+CONV_SIZE(WIDTH,STATE,1),
    AT_DECIDE=AT_JOIN+CONV_SIZE(PIXEL+STATE,HIDDEN,1), WEIGHTS=AT_DECIDE+CONV_SIZE(HIDDEN,DECISIONS,1)
};
static const Conv CONV[CONVS]={
    {EVIDENCE,WIDTH,1,0,0},{WIDTH,STATE,1,0,AT_REDUCE},
    {STATE,WIDTH,3,1,AT_SPREAD0},{WIDTH,STATE,1,0,AT_MERGE0},
    {STATE,WIDTH,3,2,AT_SPREAD1},{WIDTH,STATE,1,0,AT_MERGE1},
    {PIXEL+STATE,HIDDEN,1,0,AT_JOIN},{HIDDEN,DECISIONS,1,0,AT_DECIDE}};
static const float LEAK=0.1f;
/* Occlusion decides few pixels but the edges of everything that moves. */
static const float OCCLUDED=3;
static const char *const CONV_NAME[CONVS]={"encode","reduce","spread0","merge0","spread1","merge1","join","decide"};
/* Validate even when a caller uses finite-math optimizations. */
static inline bool weight_valid(float x) {
    uint32_t bits;
    memcpy(&bits,&x,sizeof(bits));
    return (bits&0x7fffffffu)<=0x477fe000u;
}
/* Do not split an overlong number or let an embedded NUL hide junk. */
static bool weight_token(FILE *f,char *out,size_t cap) {
    int c;
    do { c=fgetc(f); } while(c!=EOF && isspace(c));
    size_t n=0;
    while(c!=EOF && !isspace(c)) {
        if(!c || n+1>=cap)return false;
        out[n++]=(char)c;
        c=fgetc(f);
    }
    out[n]=0;
    return n!=0;
}
/* Weights in the text format of weights.txt. False if they do not fit. */
static bool weights_read(const char *path,float *w) {
    FILE *f=fopen(path,"r");
    if(!f)return false;
    int ch;
    while((ch=fgetc(f))=='#')while(ch!='\n' && ch!=EOF)ch=fgetc(f);
    bool ok=ch!=EOF && ungetc(ch,f)==ch;
    for(int c=0;ok && c<CONVS;c++) {
        const Conv *k=&CONV[c];
        const int taps=k->size*k->size;
        char name[32];
        const int shape[]={k->out,k->in,taps,k->dilation};
        ok=weight_token(f,name,sizeof(name)) && !strcmp(name,CONV_NAME[c]);
        for(int i=0;ok && i<4;i++) {
            char want[16];
            snprintf(want,sizeof(want),"%d",shape[i]);
            ok=weight_token(f,name,sizeof(name)) && !strcmp(name,want);
        }
        for(int i=0;ok && i<CONV_SIZE(k->in,k->out,taps);i++) {
            char token[96],*end;
            if(!weight_token(f,token,sizeof(token))) { ok=false; break; }
            const double value=strtod(token,&end);
            ok=end!=token && !*end && fabs(value)<=65504.0;
            if(ok) {
                w[k->at+i]=(float)value;
                ok=weight_valid(w[k->at+i]);
            }
        }
    }
    do { ch=fgetc(f); } while(ch!=EOF && isspace(ch));
    ok=ok && ch==EOF && !ferror(f);
    return fclose(f)==0 && ok;
}
static inline int blocks_of(int mode) { return mode?1:2; } /* vkfi_blocks */

/* How clearly one sample of a layer is hidden behind the other layer: the two
 * samples of the layer differ, and the other layer's motion explains this one
 * (`own` is small) but not its partner. Small networks cannot build such a
 * conjunction from the single differences. */
static inline float covered(float differ,float own,float partner) { return fmaxf(fminf(differ,partner)-own,-0.5f); }

/* ---- Features at 1/4 resolution (frame_context) ---- */
static inline float limit(float v) { return fclamp(v,-1.5f,1.5f); }
static inline float mean4(const float q[4]) { return 0.25f*(q[0]+q[1]+q[2]+q[3]); }
static inline float deviation(const float a[4],const float b[4],float mean) {
    return fabsf(a[0]-b[0]-mean)+fabsf(a[1]-b[1]-mean)+fabsf(a[2]-b[2]-mean)+fabsf(a[3]-b[3]-mean);
}
/* Zero-mean difference of two quads relative to their contrast. */
static inline float mismatch(const float a[4],const float b[4],float ma,float mb) {
    float sum=0,spread=0;
    for(int i=0;i<4;i++) { const float x=a[i]-ma,y=b[i]-mb; sum+=fabsf(x-y); spread+=fabsf(x)+fabsf(y); }
    return fminf(sum/(0.5f*spread+0.016f),2)-0.7f;
}
/* Mean difference of two quads, brightness included. */
static inline float gap(const float a[4],const float b[4]) {
    return fminf(2*(fabsf(a[0]-b[0])+fabsf(a[1]-b[1])+fabsf(a[2]-b[2])+fabsf(a[3]-b[3])),1.5f);
}
static inline bool outside(const Motion *m,float x,float y) {
    const float w=0.5f*(float)m->w,h=0.5f*(float)m->h;
    return fabsf(x-w)>w || fabsf(y-h)>h;
}
static void evidence(const Motion *m,int x,int y,float f,float e[EVIDENCE]) {
    const Map *O=&m->older.quad[0],*N=&m->newer.quad[0];
    const float sx=(float)O->w/(float)m->w,sy=(float)O->h/(float)m->h,g=1-f;
    const float px=((float)x+0.5f)*(float)m->w/(float)m->flow.w,py=((float)y+0.5f)*(float)m->h/(float)m->flow.h;
    const float *v=texel(&m->flow,x,y),*w=v+2;
    /* Quads sit half a level texel up and left, centred on the position. */
#define QUAD(map,ax,ay,out) sample_quad(map,(ax)*sx-0.5f,(ay)*sy-0.5f,out)
    float a0[4],b0[4],a1[4],b1[4],still0[4],still1[4],ca[4],cb[4],da[4],db[4],t[4],d0[4],d1[4];
    static const float zero[4]={0,0,0,0};
    QUAD(O,px-f*v[0],py-f*v[1],a0); QUAD(N,px+g*v[0],py+g*v[1],b0);
    QUAD(O,px-f*w[0],py-f*w[1],a1); QUAD(N,px+g*w[0],py+g*w[1],b1);
    QUAD(O,px,py,still0); QUAD(N,px,py,still1);
    /* Does the foreground carry the background's older sample to the newer
     * picture (the background was hidden before), or the reverse? And does the
     * background's motion explain the foreground's samples? Then they are no
     * object, but another piece of the background. */
    QUAD(N,px-f*v[0]+w[0],py-f*v[1]+w[1],ca); QUAD(O,px+g*v[0]-w[0],py+g*v[1]-w[1],cb);
    QUAD(N,px-f*w[0]+v[0],py-f*w[1]+v[1],da); QUAD(O,px+g*w[0]-v[0],py+g*w[1]-v[1],db);
#undef QUAD
    const float ma0=mean4(a0),mb0=mean4(b0),ma1=mean4(a1),mb1=mean4(b1),ms0=mean4(still0),ms1=mean4(still1),mca=mean4(ca),mcb=mean4(cb);
    for(int i=0;i<4;i++) { d0[i]=0.5f*(a0[i]+b0[i]); d1[i]=0.5f*(a1[i]+b1[i]); }
    const float dx=w[0]-v[0],dy=w[1]-v[1],apart_=sqrtf(dx*dx+dy*dy),r=1.f/(apart_+0.5f);
    sample(&m->fine,((float)x+0.5f)/(float)m->flow.w*(float)m->fine.w,((float)y+0.5f)/(float)m->flow.h*(float)m->fine.h,t);
    e[0]=limit(4*(ma0-mb0)); e[1]=mismatch(a0,b0,ma0,mb0);
    e[2]=limit(4*(ma1-mb1)); e[3]=mismatch(a1,b1,ma1,mb1);
    e[4]=limit(4*(ma0-mca)); e[5]=mismatch(a0,ca,ma0,mca);
    e[6]=limit(4*(mb0-mcb)); e[7]=mismatch(b0,cb,mb0,mcb);
    e[8]=limit(4*(ms0-ms1)); e[9]=limit(2*deviation(still0,still1,ms0-ms1));
    e[10]=limit(2*deviation(a0,zero,ma0)); e[11]=limit(2*deviation(b0,zero,mb0));
    e[12]=limit(4*(mean4(d0)-mean4(d1))); e[13]=fminf(apart_/16,1.5f);
    e[14]=2*f-1; e[15]=fminf(6*t[3],1.5f); /* the picture as a whole */
    e[16]=outside(m,px-f*v[0],py-f*v[1]) || outside(m,px+g*v[0],py+g*v[1])?1.f:0.f;
    e[17]=outside(m,px-f*w[0],py-f*w[1]) || outside(m,px+g*w[0],py+g*w[1])?1.f:0.f;
    e[18]=dx*r; e[19]=dy*r;
    e[20]=limit(2*deviation(a1,zero,ma1)); e[21]=limit(2*deviation(b1,zero,mb1));
    /* Explained share, and 1 more on tiles that took a landed object. */
    e[22]=fminf(t[2],1)-0.5f; e[23]=fmaxf(t[2]-1,0);
    /* Which layer do four tiles about 24 pixels away support, and how many
     * contradict both? Near a border that the background vector crosses no
     * tile could be matched, so ask at the nearest place where that worked. */
    static const float around[4][2]={{24,8},{-8,24},{-24,-8},{8,-24}};
    const float rx=fminf(0.5f*fabsf(v[0])+24,0.5f*(float)m->w),ry=fminf(0.5f*fabsf(v[1])+24,0.5f*(float)m->h);
    const float ux=fclamp(px,rx,(float)m->w-rx),uy=fclamp(py,ry,(float)m->h-ry);
    float back=0,front=0,other=0;
    for(int i=0;i<4;i++) {
        const float *n=fetch(&m->fine,(int)floorf((ux+around[i][0])*(float)m->fine.w/(float)m->w),
                                      (int)floorf((uy+around[i][1])*(float)m->fine.h/(float)m->h));
        const float sure=certain(n[2]),with_back=alike(n,v),with_front=alike(n,w);
        back+=sure*with_back; front+=sure*with_front; other+=sure*(1-fmaxf(with_back,with_front));
    }
    e[24]=0.25f*back; e[25]=0.25f*front; e[26]=0.25f*other;
    /* And the tile right here? */
    const float *own=fetch(&m->fine,(int)(((float)x+0.5f)*(float)m->fine.w/(float)m->flow.w),
                                   (int)(((float)y+0.5f)*(float)m->fine.h/(float)m->flow.h));
    e[27]=certain(own[2])*(alike(own,w)-alike(own,v));
    const float differ=gap(a1,b1),both=fminf(gap(a0,b0),differ),ga=gap(a0,ca),gb=gap(b0,cb),gc=gap(a1,da),gd=gap(b1,db);
    e[28]=covered(fminf(e[1],e[3]),e[5],e[7]); e[29]=covered(fminf(e[1],e[3]),e[7],e[5]);
    e[30]=covered(both,ga,gb); e[31]=covered(both,gb,ga);
    e[32]=fminf(gc,gd); e[33]=fminf(mismatch(a1,da,ma1,mean4(da)),mismatch(b1,db,mb1,mean4(db)));
    e[34]=covered(differ,gc,gd); e[35]=covered(differ,gd,gc);
}

/* ---- Features and composition per pixel (frame_midpoint) ---- */
typedef struct Pixel {
    float old0[3],new0[3],old1[3],new1[3]; /* both layers in both pictures */
    float detail[2][3];                    /* of the layer that matches better */
    float kernel[2];                       /* max axis coefficient before share and gain */
    float rest[3];                         /* the nearer real frame */
    uint8_t out0,out1;                     /* 1: the older, 2: the newer sample is outside */
    uint8_t kind;                          /* below */
    bool front;                            /* the foreground matches better */
} Pixel;
/* What frame_midpoint does with a pixel: decide between two layers, blend one
 * layer and fall back as far as the state says, blend one layer whose samples
 * agree, or pass the newer frame through. */
enum { LAYERED, SINGLE, AGREED, STILL };
static inline float largest(const float a[3],const float b[3]) {
    return fmaxf(fabsf(a[0]-b[0]),fmaxf(fabsf(a[1]-b[1]),fabsf(a[2]-b[2])));
}
/* What a Catmull-Rom kernel adds to the bilinear sample s at x,y. It is zero
 * on whole pixels. */
static float detail_at(const uint8_t *im,int w,int h,float x,float y,const float s[3],float out[3]) {
    float l[3],r[3],u[3],d[3];
    colour_at(im,w,h,x-1,y,l); colour_at(im,w,h,x+1,y,r);
    colour_at(im,w,h,x,y-1,u); colour_at(im,w,h,x,y+1,d);
    float fx=x-0.5f-floorf(x-0.5f),fy=y-0.5f-floorf(y-0.5f);
    fx*=1-fx; fy*=1-fy;
    for(int c=0;c<3;c++)out[c]=fx*(s[c]-0.5f*(l[c]+r[c]))+fy*(s[c]-0.5f*(u[c]+d[c]));
    return fmaxf(fx,fy);
}
static void pixel_features(const Motion *m,int x,int y,float f,float e[PIXEL],Pixel *q) {
    const int w=m->w,h=m->h;
    const uint8_t *older=m->older.rgba,*newer=m->newer.rgba;
    const uint8_t *o=older+4*((size_t)y*(size_t)w+(size_t)x),*n=newer+4*((size_t)y*(size_t)w+(size_t)x);
    float was[3],is[3];
    int change=0;
    for(int c=0;c<3;c++) { change=imax(change,abs(o[c]-n[c])); was[c]=(float)o[c]/255.f; is[c]=(float)n[c]/255.f; }
    memset(e,0,PIXEL*sizeof(float));
    q->kind=STILL;
    if(change<=2)return;
    const float px=(float)x+0.5f,py=(float)y+0.5f,g=1-f;
    const float *v=texel(&m->flow,(int)(px*(float)m->flow.w/(float)w),(int)(py*(float)m->flow.h/(float)h));
    const float ax=px-f*v[0],ay=py-f*v[1],bx=px+g*v[0],by=py+g*v[1],cx=px-f*v[2],cy=py-f*v[3],dx=px+g*v[2],dy=py+g*v[3];
    colour_at(older,w,h,ax,ay,q->old0); colour_at(newer,w,h,bx,by,q->new0);
    colour_at(older,w,h,cx,cy,q->old1); colour_at(newer,w,h,dx,dy,q->new1);
    q->out0=(uint8_t)(outside(m,ax,ay)+2*outside(m,bx,by));
    q->out1=(uint8_t)(outside(m,cx,cy)+2*outside(m,dx,dy));
    memcpy(q->rest,f<0.5f?was:is,sizeof(was));
    if(v[0]==v[2] && v[1]==v[3]) { /* the flow stage stores one layer twice */
        q->kind=q->out0 || largest(q->old0,q->new0)>0.02f?SINGLE:AGREED;
        q->front=false;
        q->kernel[0]=detail_at(older,w,h,ax,ay,q->old0,q->detail[0]);
        q->kernel[1]=detail_at(newer,w,h,bx,by,q->new0,q->detail[1]);
        return;
    }
    q->kind=LAYERED;
    const float r0=largest(q->old0,q->new0),r1=largest(q->old1,q->new1);
    /* A layer with a sample outside the picture cannot be compared. */
    const float d0=q->out0?0:r0,d1=q->out1?0:r1;
    float s0[3],s1[3],t[3];
    for(int c=0;c<3;c++) { s0[c]=0.5f*(q->old0[c]+q->new0[c]); s1[c]=0.5f*(q->old1[c]+q->new1[c]); }
    /* What is left of the background's older sample where the foreground's
     * motion takes it in the newer picture, of its newer sample in the older
     * one, and of the foreground's samples along the background's motion. */
    float left[4]={1.5f,1.5f,1.5f,1.5f};
#define LEFT(i,image,mine,at_x,at_y) if(!outside(m,at_x,at_y)) { colour_at(image,w,h,at_x,at_y,t); left[i]=fminf(4*largest(mine,t),1.5f); }
    if(!(q->out0&1))LEFT(0,newer,q->old0,ax+v[2],ay+v[3])
    if(!(q->out0&2))LEFT(1,older,q->new0,bx-v[2],by-v[3])
    if(!(q->out1&1))LEFT(2,newer,q->old1,cx+v[0],cy+v[1])
    if(!(q->out1&2))LEFT(3,older,q->new1,dx-v[0],dy-v[1])
#undef LEFT
    const float differ=fminf(4*r1,1.5f),both=fminf(4*r0,differ);
    e[0]=fminf(4*d0,1.5f); e[1]=fminf(4*d1,1.5f);
    e[2]=fminf(4*largest(s0,s1),1.5f); e[3]=(d0-d1)/(d0+d1+0.02f);
    e[4]=fminf(4*largest(was,is),1.5f); e[5]=2*f-1; e[6]=left[0]; e[7]=left[1];
    e[8]=covered(both,left[0],left[1]); e[9]=covered(both,left[1],left[0]);
    /* Does a background sample agree with the foreground's in the other picture? */
    e[10]=fminf(4*largest(q->old0,q->new1),1.5f); e[11]=fminf(4*largest(q->new0,q->old1),1.5f);
    e[12]=fminf(left[2],left[3]); e[13]=both;
    e[14]=covered(differ,left[2],left[3]); e[15]=covered(differ,left[3],left[2]);
    q->front=r1+0.0125f<r0;
    if(q->front) {
        q->kernel[0]=detail_at(older,w,h,cx,cy,q->old1,q->detail[0]);
        q->kernel[1]=detail_at(newer,w,h,dx,dy,q->new1,q->detail[1]);
    } else {
        q->kernel[0]=detail_at(older,w,h,ax,ay,q->old0,q->detail[0]);
        q->kernel[1]=detail_at(newer,w,h,bx,by,q->new0,q->detail[1]);
    }
}
/* The colour from the decisions z and the state s. With `truth`, the mean
 * Charbonnier loss instead, with its gradient (times scale) in dz and ds. */
static float compose(const Pixel *q,float f,const float z[DECISIONS],const float s[STATE],float out[3],
                     const float *truth,float scale,float dz[DECISIONS],float ds[STATE]) {
    const bool single=q->kind!=LAYERED;
    const float gain=fclamp(1+s[2],0,2);
    const float m=single?0:fclamp(0.5f+z[0],0,1),back=q->kind==AGREED?0:fclamp(single?s[3]:z[3],0,1);
    float t0=single?0:fclamp(z[1],-1,1),t1=single?0:fclamp(z[2],-1,1);
    /* A sample outside the picture never counts while the other is inside. */
    if(q->out0==1)t0=1; else if(q->out0==2)t0=-1;
    if(q->out1==1)t1=1; else if(q->out1==2)t1=-1;
    const float w0=f+(t0>0?t0*(1-f):t0*f),w1=f+(t1>0?t1*(1-f):t1*f);
    const float share=q->front?m:1-m;
    const int source=(q->front?w1:w0)<0.5f?0:1;
    static const float zero[3]={0};
    const float *detail=q->kernel[source]*(share*gain)>0.002f?q->detail[source]:zero;
    float loss=0,gm=0,g0=0,g1=0,gb=0,gg=0;
    for(int c=0;c<3;c++) {
        const float a=q->old0[c]+(q->new0[c]-q->old0[c])*w0,b=q->old1[c]+(q->new1[c]-q->old1[c])*w1;
        const float warped=a+(b-a)*m+share*gain*detail[c],o=warped+(q->rest[c]-warped)*back;
        if(!truth) { out[c]=o; continue; }
        const float e=o-truth[c],l=sqrtf(e*e+1e-5f),g=e/l*scale/3,k=g*(1-back);
        loss+=l;
        gb+=g*(q->rest[c]-warped);
        gm+=k*(b-a+(q->front?1.f:-1.f)*gain*detail[c]);
        g0+=k*(1-m)*(q->new0[c]-q->old0[c]);
        g1+=k*m*(q->new1[c]-q->old1[c]);
        gg+=k*share*detail[c];
    }
    if(!truth)return 0;
    g0*=t0>0 || (t0==0 && g0<0)?1-f:f;
    g1*=t1>0 || (t1==0 && g1<0)?1-f:f;
    if(q->out0==1 || q->out0==2)g0=0;
    if(q->out1==1 || q->out1==2)g1=0;
    /* The derivative of a clamped decision vanishes outside its range. */
#define HELD(g,v,low,high) ((v)<(low) || (v)>(high)?0:(g))
    memset(dz,0,DECISIONS*sizeof(float)); memset(ds,0,STATE*sizeof(float));
    ds[2]=HELD(gg,s[2],-1.f,1.f);
    if(q->kind==SINGLE)ds[3]=HELD(gb,s[3],0.f,1.f);
    if(!single) { dz[0]=HELD(gm,z[0],-0.5f,0.5f); dz[1]=HELD(g0,z[1],-1.f,1.f); dz[2]=HELD(g1,z[2],-1.f,1.f); dz[3]=HELD(gb,z[3],0.f,1.f); }
#undef HELD
    return loss/3;
}

/* ---- Convolutions on planar tensors with repeated edges ---- */
typedef struct Region { int x,y,w,h; } Region; /* pixels, all multiples of 4 */
typedef struct Work { /* tensors and gradients of one region */
    size_t cap,pad_cap,changed;
    /* The gradient check freezes the current rounding errors so that the
     * local numerical derivative of each storage operation is one. */
    float *round_error;
    bool frozen;
    float *x,*h[3],*s[3],*up,*px,*hp,*z;     /* features, hidden, states, upsampled, pixel, hidden, decisions */
    float *gh[3],*gs[3],*gup,*ghp,*gz;
    float *pad,*gpad;
    Pixel *pixel;
} Work;
static void *grow(void *p,size_t n) { free(p); p=malloc(n); if(!p) { fputs("out of memory\n",stderr); exit(1); } return p; }
static void work_reserve(Work *k,int w,int h) {
    const size_t full=(size_t)w*(size_t)h,quarter=full/16,padded=(size_t)(w/4+4)*(size_t)(h/4+4),f=sizeof(float);
    /* Equal areas can have different perimeters at the dilated block. */
    if(k->pad_cap<padded) {
        k->pad=grow(k->pad,padded*STATE*f);
        k->gpad=grow(k->gpad,padded*STATE*f);
        k->pad_cap=padded;
    }
    if(k->cap>=full)return;
    k->cap=full;
    k->x=grow(k->x,quarter*EVIDENCE*f);
    for(int i=0;i<=BLOCKS;i++) {
        k->h[i]=grow(k->h[i],quarter*WIDTH*f); k->gh[i]=grow(k->gh[i],quarter*WIDTH*f);
        k->s[i]=grow(k->s[i],quarter*STATE*f); k->gs[i]=grow(k->gs[i],quarter*STATE*f);
    }
    k->up=grow(k->up,full*STATE*f); k->gup=grow(k->gup,full*STATE*f);
    k->px=grow(k->px,full*(PIXEL+STATE)*f);
    k->hp=grow(k->hp,full*HIDDEN*f); k->ghp=grow(k->ghp,full*HIDDEN*f);
    k->z=grow(k->z,full*DECISIONS*f); k->gz=grow(k->gz,full*DECISIONS*f);
    k->pixel=grow(k->pixel,full*sizeof(Pixel));
}
static void work_free(Work *k) {
    float *p[]={k->x,k->up,k->gup,k->px,k->hp,k->ghp,k->z,k->gz,k->pad,k->gpad};
    for(unsigned i=0;i<sizeof(p)/sizeof(*p);i++)free(p[i]);
    for(int i=0;i<=BLOCKS;i++) { free(k->h[i]); free(k->gh[i]); free(k->s[i]); free(k->gs[i]); }
    free(k->pixel);
    memset(k,0,sizeof(*k));
}
static void pad_edges(const float *x,float *p,int channels,int w,int h,int d) {
    for(int c=0;c<channels;c++)for(int y=-d;y<h+d;y++) {
        const float *s=x+((size_t)c*(size_t)h+(size_t)iclamp(y,0,h-1))*(size_t)w;
        for(int i=0;i<d;i++)*p++=s[0];
        memcpy(p,s,(size_t)w*sizeof(float)); p+=w;
        for(int i=0;i<d;i++)*p++=s[w-1];
    }
}
static void fold_edges(float *x,const float *p,int channels,int w,int h,int d) {
    for(int c=0;c<channels;c++)for(int y=-d;y<h+d;y++) {
        float *s=x+((size_t)c*(size_t)h+(size_t)iclamp(y,0,h-1))*(size_t)w;
        for(int i=0;i<d;i++)s[0]+=*p++;
        for(int i=0;i<w;i++)s[i]+=p[i];
        p+=w;
        for(int i=0;i<d;i++)s[w-1]+=*p++;
    }
}
static void convolve(const Conv *c,const float *weights,const float *x,float *out,int w,int h,float *pad) {
    const int taps=c->size*c->size,d=c->dilation,pw=w+2*d,ph=h+2*d,n=taps*c->in;
    const float *weight=weights+c->at,*bias=weight+n*c->out;
    if(d) { pad_edges(x,pad,c->in,w,h,d); x=pad; }
    for(int y=0;y<h;y++)for(int o=0;o<c->out;o++) {
        float *restrict r=out+((size_t)o*(size_t)h+(size_t)y)*(size_t)w;
        const float *from[64];
        float k[64];
        for(int j=0;j<n;j++) {
            const int t=j/c->in,i=j%c->in,ty=c->size==3?t/3:0,tx=c->size==3?t%3:0;
            from[j]=x+((size_t)i*(size_t)ph+(size_t)(y+ty*d))*(size_t)pw+tx*d;
            k[j]=weight[(t*c->out+o)*c->in+i];
        }
        for(int i=0;i<w;i++)r[i]=bias[o];
        int j=0;
        for(;j+4<=n;j+=4) {
            const float *restrict a=from[j],*restrict b=from[j+1],*restrict e=from[j+2],*restrict f=from[j+3];
            const float ka=k[j],kb=k[j+1],ke=k[j+2],kf=k[j+3];
            for(int i=0;i<w;i++)r[i]+=ka*a[i]+kb*b[i]+ke*e[i]+kf*f[i];
        }
        for(;j<n;j++) { const float *restrict a=from[j]; const float ka=k[j]; for(int i=0;i<w;i++)r[i]+=ka*a[i]; }
    }
}
/* Adds the weight gradient to grad and the input gradient, if wanted, to gx. */
static void convolve_back(const Conv *c,const float *weights,const float *x,float *gx,const float *gout,
                          float *grad,int w,int h,float *pad,float *gpad) {
    const int taps=c->size*c->size,d=c->dilation,pw=w+2*d,ph=h+2*d;
    const float *weight=weights+c->at;
    float *gw=grad+c->at,*gb=gw+taps*c->in*c->out,*to=gx;
    if(d) {
        pad_edges(x,pad,c->in,w,h,d); x=pad;
        if(gx) { memset(gpad,0,(size_t)c->in*(size_t)pw*(size_t)ph*sizeof(float)); to=gpad; }
    }
    for(int o=0;o<c->out;o++) {
        const float *g=gout+(size_t)o*(size_t)h*(size_t)w;
        float sum=0;
        for(int i=0;i<w*h;i++)sum+=g[i];
        gb[o]+=sum;
    }
    for(int y=0;y<h;y++)for(int t=0;t<taps;t++)for(int i=0;i<c->in;i++) {
        const int ty=c->size==3?t/3:0,tx=c->size==3?t%3:0;
        const size_t at=((size_t)i*(size_t)ph+(size_t)(y+ty*d))*(size_t)pw+(size_t)(tx*d);
        const float *restrict s=x+at;
        for(int o=0;o<c->out;o+=4) { /* every output count is a multiple of 4 */
            const float *restrict a=gout+((size_t)o*(size_t)h+(size_t)y)*(size_t)w,*restrict b=a+(size_t)h*(size_t)w;
            const float *restrict e=b+(size_t)h*(size_t)w,*restrict f=e+(size_t)h*(size_t)w;
            float *k=gw+(t*c->out+o)*c->in+i;
            const float *v=weight+(t*c->out+o)*c->in+i;
            float sa=0,sb=0,se=0,sf=0;
            for(int j=0;j<w;j++) { sa+=s[j]*a[j]; sb+=s[j]*b[j]; se+=s[j]*e[j]; sf+=s[j]*f[j]; }
            k[0]+=sa; k[c->in]+=sb; k[2*c->in]+=se; k[3*c->in]+=sf;
            if(!gx)continue;
            float *restrict r=to+at;
            const float va=v[0],vb=v[c->in],ve=v[2*c->in],vf=v[3*c->in];
            for(int j=0;j<w;j++)r[j]+=va*a[j]+vb*b[j]+ve*e[j]+vf*f[j];
        }
    }
    if(d && gx)fold_edges(gx,gpad,c->in,w,h,d);
}
static void leaky(float *x,size_t n) { for(size_t i=0;i<n;i++)x[i]=x[i]>0?x[i]:LEAK*x[i]; }
/* The sign of a leaky ReLU's output is that of its input. */
static void leaky_back(const float *y,float *g,size_t n) { for(size_t i=0;i<n;i++)g[i]*=y[i]>0?1.f:LEAK; }

/* The state at every pixel (bilinear, 4:1), and its transpose. */
static inline void upsample_axis(int i,int n,int *a,int *b,float *t) {
    const float u=((float)i+0.5f)*0.25f-0.5f,f=floorf(u);
    *a=iclamp((int)f,0,n-1); *b=iclamp((int)f+1,0,n-1); *t=u-f;
}
static void upsample(const float *s,float *up,int w,int h) {
    const int qw=w/4,qh=h/4;
    for(int c=0;c<STATE;c++)for(int y=0;y<h;y++) {
        int y0,y1;
        float ty;
        upsample_axis(y,qh,&y0,&y1,&ty);
        const float *a=s+((size_t)c*(size_t)qh+(size_t)y0)*(size_t)qw,*b=s+((size_t)c*(size_t)qh+(size_t)y1)*(size_t)qw;
        for(int x=0;x<w;x++) {
            int x0,x1;
            float tx;
            upsample_axis(x,qw,&x0,&x1,&tx);
            *up++=(1-ty)*((1-tx)*a[x0]+tx*a[x1])+ty*((1-tx)*b[x0]+tx*b[x1]);
        }
    }
}
static void upsample_back(const float *gup,float *gs,int w,int h) {
    const int qw=w/4,qh=h/4;
    memset(gs,0,(size_t)STATE*(size_t)qw*(size_t)qh*sizeof(float));
    for(int c=0;c<STATE;c++)for(int y=0;y<h;y++) {
        int y0,y1;
        float ty;
        upsample_axis(y,qh,&y0,&y1,&ty);
        float *a=gs+((size_t)c*(size_t)qh+(size_t)y0)*(size_t)qw,*b=gs+((size_t)c*(size_t)qh+(size_t)y1)*(size_t)qw;
        for(int x=0;x<w;x++) {
            int x0,x1;
            float tx;
            upsample_axis(x,qw,&x0,&x1,&tx);
            const float g=*gup++;
            a[x0]+=(1-ty)*(1-tx)*g; a[x1]+=(1-ty)*tx*g; b[x0]+=ty*(1-tx)*g; b[x1]+=ty*tx*g;
        }
    }
}

static void store_state(Work *k,int b,size_t n) {
    float *s=k->s[b];
    if(!k->round_error) {
        for(size_t i=0;i<n;i++)s[i]=half(s[i]);
        return;
    }
    float *error=k->round_error+(size_t)b*n;
    for(size_t i=0;i<n;i++) {
        if(!k->frozen)error[i]=half(s[i])-s[i];
        s[i]+=error[i];
    }
}

/* ---- The network on one region of a pair ---- */
/* Decisions and pixels of the region stay in k. evidence_map holds the
 * features of the whole picture for this phase, EVIDENCE per 4x4 pixels. */
static void network_forward(Work *k,const Motion *m,const Map *evidence_map,float f,int blocks,const float *weights,Region r) {
    const int w=r.w/4,h=r.h/4;
    const size_t quarter=(size_t)w*(size_t)h,full=(size_t)r.w*(size_t)r.h;
    work_reserve(k,r.w,r.h);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++) {
        const float *e=texel(evidence_map,r.x/4+x,r.y/4+y);
        for(int c=0;c<EVIDENCE;c++)k->x[((size_t)c*(size_t)h+(size_t)y)*(size_t)w+(size_t)x]=e[c];
    }
    convolve(&CONV[ENCODE],weights,k->x,k->h[0],w,h,NULL);
    leaky(k->h[0],quarter*WIDTH);
    convolve(&CONV[REDUCE],weights,k->h[0],k->s[0],w,h,NULL);
    /* Every state crosses an RGBA16F attachment. Backward passes its
     * gradient through as the identity, including the skip connection. */
    store_state(k,0,quarter*STATE);
    for(int b=0;b<blocks;b++) {
        convolve(&CONV[SPREAD0+2*b],weights,k->s[b],k->h[b+1],w,h,k->pad);
        leaky(k->h[b+1],quarter*WIDTH);
        convolve(&CONV[MERGE0+2*b],weights,k->h[b+1],k->s[b+1],w,h,NULL);
        for(size_t i=0;i<quarter*STATE;i++)k->s[b+1][i]+=k->s[b][i];
        store_state(k,b+1,quarter*STATE);
    }
    upsample(k->s[blocks],k->up,r.w,r.h);
    memcpy(k->px+full*PIXEL,k->up,full*STATE*sizeof(float));
    for(int y=0;y<r.h;y++)for(int x=0;x<r.w;x++) {
        const size_t i=(size_t)y*(size_t)r.w+(size_t)x;
        float e[PIXEL];
        pixel_features(m,r.x+x,r.y+y,f,e,&k->pixel[i]);
        for(int c=0;c<PIXEL;c++)k->px[(size_t)c*full+i]=e[c];
    }
    convolve(&CONV[JOIN],weights,k->px,k->hp,r.w,r.h,NULL);
    leaky(k->hp,full*HIDDEN);
    convolve(&CONV[DECIDE],weights,k->hp,k->z,r.w,r.h,NULL);
}
/* Mean loss over the pixels of `inner` (relative to the region) that are not
 * passed through, adding the weight gradient to grad. Marked pixels count
 * OCCLUDED times. */
static double network_backward(Work *k,const uint8_t *truth,const uint8_t *marked,int width,float f,int blocks,
                               const float *weights,float *grad,Region r,Region inner) {
    const int w=r.w/4,h=r.h/4;
    const size_t quarter=(size_t)w*(size_t)h,full=(size_t)r.w*(size_t)r.h;
    memset(k->gz,0,full*DECISIONS*sizeof(float));
    memset(k->gup,0,full*STATE*sizeof(float));
    size_t changed=0;
    for(int y=inner.y;y<inner.y+inner.h;y++)for(int x=inner.x;x<inner.x+inner.w;x++)
        changed+=k->pixel[(size_t)y*(size_t)r.w+(size_t)x].kind!=STILL;
    k->changed=changed;
    if(!changed)return 0;
    const float scale=1.f/(float)changed;
    double loss=0;
    for(int y=inner.y;y<inner.y+inner.h;y++)for(int x=inner.x;x<inner.x+inner.w;x++) {
        const size_t i=(size_t)y*(size_t)r.w+(size_t)x;
        const Pixel *q=&k->pixel[i];
        if(q->kind==STILL)continue;
        const size_t at=(size_t)(r.y+y)*(size_t)width+(size_t)(r.x+x);
        const uint8_t *t=truth+4*at;
        const float weight=marked[at]?OCCLUDED:1.f;
        const float want[3]={(float)t[0]/255.f,(float)t[1]/255.f,(float)t[2]/255.f};
        float z[DECISIONS],s[STATE],dz[DECISIONS],ds[STATE];
        for(int c=0;c<DECISIONS;c++)z[c]=k->z[(size_t)c*full+i];
        for(int c=0;c<STATE;c++)s[c]=k->up[(size_t)c*full+i];
        loss+=weight*compose(q,f,z,s,NULL,want,scale*weight,dz,ds);
        for(int c=0;c<DECISIONS;c++)k->gz[(size_t)c*full+i]=dz[c];
        for(int c=0;c<STATE;c++)k->gup[(size_t)c*full+i]=ds[c];
    }
    /* Pixel perceptron; the state is part of its input. */
    memset(k->ghp,0,full*HIDDEN*sizeof(float));
    convolve_back(&CONV[DECIDE],weights,k->hp,k->ghp,k->gz,grad,r.w,r.h,NULL,NULL);
    leaky_back(k->hp,k->ghp,full*HIDDEN);
    convolve_back(&CONV[JOIN],weights,k->px,NULL,k->ghp,grad,r.w,r.h,NULL,NULL);
    const float *join=weights+CONV[JOIN].at;
    for(int o=0;o<HIDDEN;o++)for(int c=0;c<STATE;c++) {
        const float v=join[o*(PIXEL+STATE)+PIXEL+c];
        const float *restrict g=k->ghp+(size_t)o*full;
        float *restrict to=k->gup+(size_t)c*full;
        for(size_t i=0;i<full;i++)to[i]+=v*g[i];
    }
    upsample_back(k->gup,k->gs[blocks],r.w,r.h);
    for(int b=blocks-1;b>=0;b--) {
        memcpy(k->gs[b],k->gs[b+1],quarter*STATE*sizeof(float));
        memset(k->gh[b+1],0,quarter*WIDTH*sizeof(float));
        convolve_back(&CONV[MERGE0+2*b],weights,k->h[b+1],k->gh[b+1],k->gs[b+1],grad,w,h,NULL,NULL);
        leaky_back(k->h[b+1],k->gh[b+1],quarter*WIDTH);
        convolve_back(&CONV[SPREAD0+2*b],weights,k->s[b],k->gs[b],k->gh[b+1],grad,w,h,k->pad,k->gpad);
    }
    memset(k->gh[0],0,quarter*WIDTH*sizeof(float));
    convolve_back(&CONV[REDUCE],weights,k->h[0],k->gh[0],k->gs[0],grad,w,h,NULL,NULL);
    leaky_back(k->h[0],k->gh[0],quarter*WIDTH);
    convolve_back(&CONV[ENCODE],weights,k->x,NULL,k->gh[0],grad,w,h,NULL,NULL);
    return loss*scale;
}
/* The image from the last forward pass, 8-bit RGBA like the output of
 * frame_midpoint. `out` has the size of the region. */
static void network_image(const Work *k,const Motion *m,float f,Region r,uint8_t *out) {
    const size_t full=(size_t)r.w*(size_t)r.h;
    for(int y=0;y<r.h;y++)for(int x=0;x<r.w;x++) {
        const size_t i=(size_t)y*(size_t)r.w+(size_t)x;
        const Pixel *q=&k->pixel[i];
        uint8_t *o=out+4*i;
        if(q->kind==STILL) { memcpy(o,m->newer.rgba+4*((size_t)(r.y+y)*(size_t)m->w+(size_t)(r.x+x)),4); continue; }
        float z[DECISIONS],s[STATE],c[3];
        for(int j=0;j<DECISIONS;j++)z[j]=k->z[(size_t)j*full+i];
        for(int j=0;j<STATE;j++)s[j]=k->up[(size_t)j*full+i];
        compose(q,f,z,s,c,NULL,0,NULL,NULL);
        for(int j=0;j<3;j++)o[j]=(uint8_t)(fclamp(c[j],0,1)*255.f+0.5f);
        o[3]=m->newer.rgba[4*((size_t)(r.y+y)*(size_t)m->w+(size_t)(r.x+x))+3];
    }
}
/* Features of the whole picture for one phase. */
static void evidence_all(const Motion *m,float f,Map *out) {
    for(int y=0;y<out->h;y++)for(int x=0;x<out->w;x++)evidence(m,x,y,f,texel(out,x,y));
}
#endif
