/* Procedural training pictures with exact motion. MIT License.
 *
 * A scene is a stack of layers (a full background, independent objects, an
 * optional fixed overlay), each with its own texture and its own motion:
 * pans, zoom, rotation, shear and perspective, all linear in their
 * parameters over the interval. Exposure ramps and moving soft shadows act
 * on top. Pictures are anti-aliased or point sampled, then rounded to 8 bits.
 *
 * Nothing here is shared with test_gpu.c: other hash, other textures, other
 * sizes. Textures come in two groups, one for training and one that only the
 * held-out evaluation uses. */
#ifndef VKFI_SCENES_H
#define VKFI_SCENES_H
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { FW=512, FH=288 };                 /* training picture, a multiple of 32 */
enum { TEX=1024, TRAIN_TEXTURES=36, HELD_TEXTURES=12, TEXTURES=TRAIN_TEXTURES+HELD_TEXTURES };
enum { LAYERS=7 };

/* ---- Random numbers: splitmix64, one stream per purpose ---- */
typedef struct Rng { uint64_t s; } Rng;
static inline uint64_t rng_next(Rng *r) {
    uint64_t z=(r->s+=0x9e3779b97f4a7c15ull);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;
    z=(z^(z>>27))*0x94d049bb133111ebull;
    return z^(z>>31);
}
static inline float uniform(Rng *r,float a,float b) { return a+(b-a)*(float)(rng_next(r)>>40)*(1.f/16777216.f); }
static inline int choose(Rng *r,int n) { return (int)((rng_next(r)>>33)%(uint64_t)n); }
static inline bool chance(Rng *r,float p) { return uniform(r,0,1)<p; }
static inline float either(Rng *r) { return chance(r,0.5f)?1.f:-1.f; }
/* Log-uniform magnitude: as many slow as fast motions. */
static inline float spread(Rng *r,float a,float b) { return a*powf(b/a,uniform(r,0,1)); }

/* ---- Periodic textures, two texels per picture pixel ---- */
static uint8_t (*texture_bank)[TEX*TEX][4];

static inline float hash2(int x,int y,uint32_t seed) {
    uint32_t h=seed+0x27d4eb2fu*(uint32_t)x;
    h=((h<<13)|(h>>19))*0x9e3779b1u+0x165667b1u*(uint32_t)y;
    h=(h^(h>>15))*0x85ebca6bu;
    h=(h^(h>>13))*0xc2b2ae35u;
    return (float)((h^(h>>16))>>8)*(1.f/16777216.f);
}
static inline int wrap(int x,int n) { x%=n; return x<0?x+n:x; }
/* Smooth value noise with cells of TEX/n texels. */
static float value_noise(float x,float y,int n,uint32_t seed) {
    x*=(float)n/TEX;y*=(float)n/TEX;
    const float fx=floorf(x),fy=floorf(y);
    float tx=x-fx,ty=y-fy;
    tx=tx*tx*(3-2*tx);ty=ty*ty*(3-2*ty);
    const int ix=wrap((int)fx,n),iy=wrap((int)fy,n),jx=(ix+1)%n,jy=(iy+1)%n;
    const float a=hash2(ix,iy,seed),b=hash2(jx,iy,seed),c=hash2(ix,jy,seed),d=hash2(jx,jy,seed);
    return a+(b-a)*tx+(c-a)*ty+(a-b-c+d)*tx*ty;
}
/* Octaves from 256 texel cells down to `finest`, amplitude ~ cell^slope. */
static float fractal(float x,float y,int finest,float slope,uint32_t seed) {
    float sum=0,weight=0;
    for(int cell=256;cell>=finest;cell/=2) {
        const float a=powf((float)cell/256.f,slope);
        sum+=a*value_noise(x,y,TEX/cell,seed+(uint32_t)cell);weight+=a;
    }
    return sum/weight;
}
/* Nearest and second nearest jittered point; id is the cell of the nearest. */
static void cells(float x,float y,int n,uint32_t seed,float *f1,float *f2,float *id) {
    x*=(float)n/TEX;y*=(float)n/TEX;
    const int cx=(int)floorf(x),cy=(int)floorf(y);
    *f1=*f2=9;*id=0;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++) {
        const int gx=wrap(cx+i,n),gy=wrap(cy+j,n);
        const float dx=(float)(cx+i)+0.1f+0.8f*hash2(gx,gy,seed)-x,dy=(float)(cy+j)+0.1f+0.8f*hash2(gx,gy,seed+7)-y;
        const float d=sqrtf(dx*dx+dy*dy);
        if(d<*f1) { *f2=*f1;*f1=d;*id=hash2(gx,gy,seed+13); } else if(d<*f2)*f2=d;
    }
}
typedef struct Style { uint32_t seed; int a,b,c; float p,q,r; } Style;
/* A texture value: base shade, accent (0..1, picks the palette) and light. */
static void texture_value(int kind,const Style *s,int ix,int iy,float *shade,float *accent) {
    const float x=(float)ix,y=(float)iy;
    const uint32_t seed=s->seed;
    float v=0.5f,k=0;
    switch(kind) {
    case 0: { /* facade: windows with frames and mullions in a rough wall */
        const int cw=TEX/(8+4*s->a),ch=TEX/(8+4*s->b);
        const int cx=ix/cw,cy=iy/ch,fx=ix-cx*cw,fy=iy-cy*ch;
        const int mx=(int)(s->p*(float)cw)+1,my=(int)(s->q*(float)ch)+1;
        if(fx>=mx && fx<cw-mx && fy>=my && fy<ch-my) {
            const int edge=2+s->c;
            if(fx<mx+edge || fx>=cw-mx-edge || fy<my+edge || fy>=ch-my-edge) { v=0.85f;k=0.1f; }
            else if(abs(fx-cw/2)<=s->c) { v=0.12f;k=0.2f; }
            else { v=0.1f+0.7f*hash2(cx,cy,seed)+0.2f*value_noise(x+y,y,64,seed+1);k=0.5f+0.5f*hash2(cx,cy,seed+2); }
        } else { v=0.35f+0.35f*hash2(ix/6,iy/4,seed+3)+0.2f*fractal(x,y,4,0.4f,seed+4);k=0.3f; }
        break; }
    case 1: /* broadband surface */
        v=fractal(x,y,2+2*s->a,0.15f+s->p,seed);v=0.5f+(v-0.5f)*2.2f;k=fractal(x,y,64,0.8f,seed+90);
        break;
    case 2: { /* fine stripes or a fence in front of a surface */
        const int a=s->a,b=s->b;
        const float phase=((float)a*x+(float)b*y)/TEX,cross=((float)b*x-(float)a*y)/TEX;
        const bool bar=phase-floorf(phase)<0.15f+0.4f*s->p || (s->c && cross-floorf(cross)<0.12f+0.2f*s->q);
        const float back=fractal(x,y,8,0.6f,seed);
        v=bar?0.12f+0.25f*s->r+0.1f*back:0.35f+0.6f*back;k=bar?0.9f:0.2f*back;
        break; }
    case 3: { /* bricks */
        const int cw=TEX/(12+4*s->a),ch=TEX/(24+8*s->b),cy=iy/ch;
        const int sx=ix+(cy&1)*cw/2,cx=sx/cw,fx=sx-cx*cw,fy=iy-cy*ch;
        const int n=TEX/cw;
        if(fx<2+s->c || fy<2+s->c)v=0.75f+0.1f*value_noise(x,y,256,seed+1);
        else { v=0.25f+0.4f*hash2(cx%n,cy,seed)+0.2f*fractal(x,y,4,0.3f,seed+2);k=0.4f+0.3f*hash2(cx%n,cy,seed+3); }
        break; }
    case 4: { /* foliage: thresholded noise at two scales */
        const float n1=fractal(x,y,4,0.5f,seed),n2=value_noise(x,y,TEX/6,seed+5);
        v=n1>0.52f?0.55f+0.4f*n2:n1>0.45f?0.3f+0.2f*n2:0.08f+0.1f*n2;k=n1>0.5f?0.7f:0.1f;
        break; }
    case 5: { /* paving stones with dark joints */
        float f1,f2,id;
        cells(x,y,16+8*s->a,seed,&f1,&f2,&id);
        v=f2-f1<0.08f+0.1f*s->p?0.1f:0.3f+0.5f*id+0.15f*value_noise(x,y,256,seed+1);k=id;
        break; }
    case 6: { /* smooth shading with sparse small features */
        v=0.2f+0.6f*fractal(x,y,128,1.f,seed);k=v;
        const int n=TEX/(48+16*s->a),cx=ix/n,cy=iy/n;
        if(hash2(cx,cy,seed+1)<0.35f) {
            const float dx=x-((float)cx+0.3f+0.4f*hash2(cx,cy,seed+2))*(float)n,dy=y-((float)cy+0.3f+0.4f*hash2(cx,cy,seed+3))*(float)n;
            if(dx*dx+dy*dy<(float)(n*n)*0.05f) { v=hash2(cx,cy,seed+4);k=1-k; }
        }
        break; }
    case 7: { /* panels, pipes and labels */
        const int n=TEX/(4+4*s->a),cx=ix/n,cy=iy/n,fx=ix%n,fy=iy%n;
        const float u=(float)fx/(float)n,w=(float)fy/(float)n;
        v=0.3f+0.45f*hash2(cx,cy,seed);k=hash2(cx,cy,seed+1);
        if(fx<3 || fy<3)v=0.05f;
        else if(hash2(cx,cy,seed+2)<0.5f && w>0.3f && w<0.7f && hash2(ix/5,iy/7,seed+3)<0.55f && (iy/7)%2)v=0.95f-v*0.3f;
        else if(hash2(cx,cy,seed+4)<0.5f && fabsf(u-0.5f)<0.2f)v=0.9f-3.f*fabsf(u-0.5f);
        v+=0.08f*(value_noise(x,y,512,seed+5)-0.5f);
        break; }
    case 8: { /* grain: fine noise on slow shading, like asphalt or carpet */
        v=0.45f+0.35f*(fractal(x,y,64,0.8f,seed)-0.5f)+(0.2f+0.35f*s->p)*(value_noise(x,y,TEX/(3+s->a),seed+1)-0.5f);k=0.2f;
        break; }
    /* Held-out families. */
    case 9: { /* arcs that join into a maze */
        const int n=TEX/(16+8*s->a),cx=ix/n,cy=iy/n;
        float u=(float)(ix%n)/(float)n,w=(float)(iy%n)/(float)n;
        if(hash2(cx,cy,seed)<0.5f)u=1-u;
        const float d=fminf(fabsf(sqrtf(u*u+w*w)-0.5f),fabsf(sqrtf((1-u)*(1-u)+(1-w)*(1-w))-0.5f));
        v=d<0.1f+0.1f*s->p?0.85f-0.3f*value_noise(x,y,128,seed+1):0.2f+0.3f*fractal(x,y,8,0.5f,seed+2);k=d<0.15f?0.8f:0.1f;
        break; }
    case 10: { /* woven bands with fine threads */
        const int n=TEX/(32+16*s->a),cx=ix/n,cy=iy/n;
        const bool over=(cx+cy)&1;
        const float u=(float)(over?ix%n:iy%n)/(float)n;
        v=0.25f+0.5f*sinf(3.14159f*u)*(0.7f+0.3f*hash2(cx,cy,seed));
        v*=((over?iy:ix)%4)<2?1.f:0.75f;k=over?0.75f:0.15f;
        v+=0.12f*(fractal(x,y,16,0.8f,seed+1)-0.5f);
        break; }
    default: { /* 11: shards with creased light across each face */
        float f1,f2,id;
        cells(x+20.f*value_noise(x,y,32,seed+3),y,24+8*s->a,seed,&f1,&f2,&id);
        v=0.15f+0.55f*id+0.5f*(f1-0.4f)*(id>0.5f?1.f:-1.f)+0.1f*value_noise(x,y,300,seed+4);k=1-id;
        break; }
    }
    *shade=v<0?0:v>1?1:v;*accent=k<0?0:k>1?1:k;
}
static void bake_textures(uint64_t seed) {
    static const int held_kind[3]={9,10,11};
    texture_bank=malloc((size_t)TEXTURES*sizeof(*texture_bank));
#pragma omp parallel for schedule(dynamic)
    for(int t=0;t<TEXTURES;t++) {
        Rng r={seed*7919u+(uint64_t)t*104729u};
        const int kind=t<TRAIN_TEXTURES?t%9:held_kind[(t-TRAIN_TEXTURES)%3];
        const Style s={(uint32_t)rng_next(&r),kind==2?choose(&r,80)-40:choose(&r,4),kind==2?16+choose(&r,70):choose(&r,4),
                       choose(&r,2),uniform(&r,0.02f,0.9f)*(kind==0?0.3f:1.f),uniform(&r,0.02f,0.9f)*(kind==0?0.3f:1.f),uniform(&r,0,1)};
        /* Two palette ends; mostly close in hue, sometimes opposed. */
        float dark[3],light[3];
        for(int c=0;c<3;c++) { dark[c]=uniform(&r,0.45f,1.f);light[c]=uniform(&r,0.45f,1.f); }
        for(int y=0;y<TEX;y++)for(int x=0;x<TEX;x++) {
            float v,k;
            texture_value(kind,&s,x,y,&v,&k);
            uint8_t *o=texture_bank[t][y*TEX+x];
            for(int c=0;c<3;c++) {
                const float a=v*(dark[c]+(light[c]-dark[c])*k)*1.1f;
                o[c]=(uint8_t)((a>1?1:a)*255.f+0.5f);
            }
            o[3]=255;
        }
    }
}

/* ---- Layers and their motion ---- */
typedef struct Vec { float x,y; } Vec;
typedef struct Shape { int kind; float x,y,w,h; } Shape; /* 0 box, 1 ellipse; half sizes */
typedef struct Layer {
    bool full;                  /* covers the whole picture */
    Shape part[4]; int parts;   /* union of simple parts around the origin */
    float reach;
    int tex;
    float ta,tb,tx,ty;          /* texture: rotation and scale, offset */
    float gain[3],lift[3];
    /* Position at time t: centre + (R(angle)*scale*(1+shear)) * u / (1+tilt.u) */
    Vec c0,c1; float a0,a1,s0,s1,shear0,shear1; Vec tilt0,tilt1;
} Layer;
typedef struct Pose { float cx,cy,m00,m01,m10,m11,wx,wy; } Pose;
typedef struct Blob { float x0,y0,x1,y1,r,strength; } Blob;
typedef struct Scene {
    Layer layer[LAYERS]; int layers; /* back to front */
    float gain0,gain1,lift0,lift1;
    Blob blob[3]; int blobs;
    int samples;                 /* 1 point sampled, 2 or 3 squared sub-samples */
    float noise; uint64_t seed;
    int camera;                  /* 0 fixed, 1 pan, 2 zoom, 3 roll, 4 shear and tilt */
} Scene;

static Pose pose(const Layer *l,float t) {
    const float a=l->a0+(l->a1-l->a0)*t,s=l->s0+(l->s1-l->s0)*t,k=l->shear0+(l->shear1-l->shear0)*t;
    const float ca=cosf(a)*s,sa=sinf(a)*s;
    return (Pose){l->c0.x+(l->c1.x-l->c0.x)*t,l->c0.y+(l->c1.y-l->c0.y)*t,ca,ca*k-sa,sa,sa*k+ca,
                  l->tilt0.x+(l->tilt1.x-l->tilt0.x)*t,l->tilt0.y+(l->tilt1.y-l->tilt0.y)*t};
}
static inline Vec forward(const Pose *p,Vec u) {
    const float w=1.f/(1.f+p->wx*u.x+p->wy*u.y);
    return (Vec){p->cx+(p->m00*u.x+p->m01*u.y)*w,p->cy+(p->m10*u.x+p->m11*u.y)*w};
}
static inline Vec inverse(const Pose *p,float x,float y) {
    x-=p->cx;y-=p->cy;
    const float a=p->m00-x*p->wx,b=p->m01-x*p->wy,c=p->m10-y*p->wx,d=p->m11-y*p->wy;
    const float k=1.f/(a*d-b*c);
    return (Vec){(d*x-b*y)*k,(a*y-c*x)*k};
}
static inline bool covers(const Layer *l,Vec u) {
    if(l->full)return true;
    if(fabsf(u.x)>l->reach || fabsf(u.y)>l->reach)return false;
    for(int i=0;i<l->parts;i++) {
        const Shape *s=&l->part[i];
        const float x=fabsf(u.x-s->x)/s->w,y=fabsf(u.y-s->y)/s->h;
        if(s->kind?x*x+y*y<1:x<1 && y<1)return true;
    }
    return false;
}
/* The front one of the first n layers at x,y, and the place on it. */
static int top_of(const Scene *s,const Pose *poses,int n,float x,float y,Vec *u) {
    for(int i=n-1;i>0;i--) {
        const Vec v=inverse(&poses[i],x,y);
        if(covers(&s->layer[i],v)) { *u=v; return i; }
    }
    *u=inverse(&poses[0],x,y);
    return 0;
}
static int top_layer(const Scene *s,const Pose *poses,float x,float y,Vec *u) { return top_of(s,poses,s->layers,x,y,u); }
/* Frame-to-frame displacement of the point of layer l seen at (x,y) at time t. */
static Vec layer_flow(const Layer *l,float x,float y,float t) {
    const Pose now=pose(l,t),first=pose(l,0),last=pose(l,1);
    const Vec u=inverse(&now,x,y),a=forward(&first,u),b=forward(&last,u);
    return (Vec){b.x-a.x,b.y-a.y};
}
static void texture_colour(const Layer *l,Vec u,float rgb[3]) {
    const float x=(l->ta*u.x-l->tb*u.y+l->tx)*2.f,y=(l->tb*u.x+l->ta*u.y+l->ty)*2.f;
    const float fx=floorf(x),fy=floorf(y),tx=x-fx,ty=y-fy;
    const int ix=(int)fx&(TEX-1),iy=(int)fy&(TEX-1),jx=(ix+1)&(TEX-1),jy=(iy+1)&(TEX-1);
    const uint8_t (*b)[4]=(const uint8_t (*)[4])texture_bank[l->tex];
    const uint8_t *p=b[iy*TEX+ix],*q=b[iy*TEX+jx],*r=b[jy*TEX+ix],*s=b[jy*TEX+jx];
    for(int c=0;c<3;c++) {
        const float top=(float)p[c]+((float)q[c]-(float)p[c])*tx,low=(float)r[c]+((float)s[c]-(float)r[c])*tx;
        rgb[c]=l->gain[c]*(top+(low-top)*ty)*(1.f/255.f)+l->lift[c];
    }
}
/* 8-bit RGBA picture at time t; `owner`, when given, gets the layer at each
 * pixel centre. */
static void render(const Scene *s,float t,uint8_t *out,int8_t *owner) {
    Pose poses[LAYERS];
    for(int i=0;i<s->layers;i++)poses[i]=pose(&s->layer[i],t);
    const float gain=s->gain0+(s->gain1-s->gain0)*t,lift=s->lift0+(s->lift1-s->lift0)*t;
    const int n=s->samples;
    for(int y=0;y<FH;y++)for(int x=0;x<FW;x++) {
        float sum[3]={0,0,0};
        for(int j=0;j<n;j++)for(int i=0;i<n;i++) {
            Vec u;
            float rgb[3];
            const int l=top_layer(s,poses,(float)x+((float)i+0.5f)/(float)n,(float)y+((float)j+0.5f)/(float)n,&u);
            texture_colour(&s->layer[l],u,rgb);
            for(int c=0;c<3;c++)sum[c]+=rgb[c];
        }
        float light=gain/(float)(n*n);
        for(int i=0;i<s->blobs;i++) {
            const Blob *b=&s->blob[i];
            const float dx=(float)x-b->x0-(b->x1-b->x0)*t,dy=(float)y-b->y0-(b->y1-b->y0)*t,d=(dx*dx+dy*dy)/(b->r*b->r);
            if(d<1)light*=1.f+b->strength*(1-d)*(1-d);
        }
        const float grain=s->noise>0?s->noise*(hash2(x,y,(uint32_t)(s->seed+(uint64_t)(int64_t)(t*977.f)))-0.5f):0;
        uint8_t *o=out+4*(y*FW+x);
        for(int c=0;c<3;c++) {
            const float v=sum[c]*light+lift+grain;
            o[c]=(uint8_t)((v<0?0:v>1?1:v)*255.f+0.5f);
        }
        o[3]=255;
        if(owner) { Vec u; owner[y*FW+x]=(int8_t)top_layer(s,poses,(float)x+0.5f,(float)y+0.5f,&u); }
    }
}
/* Is the point of layer l that is at (x,y) at time t also seen at time at? */
static bool seen_at(const Scene *s,int l,float x,float y,float t,float at) {
    const Pose now=pose(&s->layer[l],t);
    Pose poses[LAYERS];
    for(int i=0;i<s->layers;i++)poses[i]=pose(&s->layer[i],at);
    const Vec p=forward(&poses[l],inverse(&now,x,y));
    if(p.x<0.5f || p.y<0.5f || p.x>FW-0.5f || p.y>FH-0.5f)return false;
    Vec u;
    return top_layer(s,poses,p.x,p.y,&u)==l;
}

/* Is the place u of layer l not behind another layer? */
static bool in_view(const Scene *s,const Pose *poses,int l,Vec u) {
    const Vec p=forward(&poses[l],u);
    Vec other;
    return p.x<0 || p.y<0 || p.x>FW || p.y>FH || top_layer(s,poses,p.x,p.y,&other)==l;
}
/* Marks the pixels of time t that occlusion decides: one real frame hides
 * their surface, or they hide a surface that both real frames show, because an
 * object passes by in between. */
static void occlusions(const Scene *s,float t,uint8_t *out) {
    Pose now[LAYERS],first[LAYERS],last[LAYERS];
    for(int i=0;i<s->layers;i++) { now[i]=pose(&s->layer[i],t);first[i]=pose(&s->layer[i],0);last[i]=pose(&s->layer[i],1); }
    for(int y=0;y<FH;y++)for(int x=0;x<FW;x++) {
        const float px=(float)x+0.5f,py=(float)y+0.5f;
        Vec u,v;
        const int l=top_layer(s,now,px,py,&u);
        bool mark=!in_view(s,first,l,u) || !in_view(s,last,l,u);
        if(!mark && l>0) { const int k=top_of(s,now,l,px,py,&v); mark=in_view(s,first,k,v) && in_view(s,last,k,v); }
        *out++=mark;
    }
}

/* ---- Random scenes ---- */
static void random_look(Rng *r,Layer *l,bool held,float gain,float lift) {
    l->tex=held?TRAIN_TEXTURES+choose(r,HELD_TEXTURES):choose(r,TRAIN_TEXTURES);
    const float a=chance(r,0.5f)?0:uniform(r,-3.1f,3.1f),s=spread(r,0.7f,1.7f);
    l->ta=cosf(a)*s;l->tb=sinf(a)*s;
    l->tx=uniform(r,0,512);l->ty=uniform(r,0,512);
    for(int c=0;c<3;c++) { l->gain[c]=gain*uniform(r,0.75f,1.15f);l->lift[c]=lift; }
}
static void random_motion(Rng *r,Layer *l,Vec at,Vec v,float turn,float grow,float shear,float tilt) {
    l->c0=(Vec){at.x-0.5f*v.x,at.y-0.5f*v.y};l->c1=(Vec){at.x+0.5f*v.x,at.y+0.5f*v.y};
    l->a0=-0.5f*turn;l->a1=0.5f*turn;
    l->s0=1.f-0.5f*grow;l->s1=1.f+0.5f*grow;
    l->shear0=-0.5f*shear;l->shear1=0.5f*shear;
    const float a=uniform(r,0,6.2832f);
    l->tilt0=(Vec){0,0};l->tilt1=(Vec){cosf(a)*tilt,sinf(a)*tilt};
}
static Vec random_step(Rng *r,float low,float high) {
    /* Mostly near-horizontal, like camera turns; whole, half and arbitrary
     * fractions of a pixel are all common. */
    const float m=spread(r,low,high),a=chance(r,0.5f)?uniform(r,-0.25f,0.25f):uniform(r,-1.57f,1.57f);
    Vec v={m*cosf(a)*either(r),m*sinf(a)};
    const int kind=choose(r,4);
    if(kind==0) { v.x=roundf(v.x);v.y=roundf(v.y); }
    else if(kind==1) { v.x=roundf(v.x);v.y=0; }
    return v;
}
static void random_object(Rng *r,Layer *l,float size) {
    const float w=0.5f*size,h=w*uniform(r,0.7f,1.5f);
    const int kind=choose(r,5);
    if(kind<=1)l->part[l->parts++]=(Shape){0,0,0,w,h};
    else if(kind==2)l->part[l->parts++]=(Shape){1,0,0,w,h};
    else if(kind==3) { /* a figure: head, body, legs */
        l->part[l->parts++]=(Shape){1,0,-0.72f*h,0.4f*w,0.3f*h};
        l->part[l->parts++]=(Shape){0,0,-0.05f*h,0.62f*w,0.45f*h};
        l->part[l->parts++]=(Shape){0,-0.36f*w,0.65f*h,0.24f*w,0.36f*h};
        l->part[l->parts++]=(Shape){0,0.36f*w,0.65f*h,0.24f*w,0.36f*h};
    } else { /* a vehicle: hull and cabin */
        l->part[l->parts++]=(Shape){0,0,0.25f*h,w,0.45f*h};
        l->part[l->parts++]=(Shape){1,-0.1f*w,-0.25f*h,0.6f*w,0.6f*h};
    }
    l->reach=1.5f*(w>h?w:h);
}
static void random_scene(Scene *s,uint64_t seed,bool held) {
    Rng r={seed*0x2545f4914f6cdd1dull+(held?77:0)};
    memset(s,0,sizeof(*s));
    s->seed=seed;
    s->gain0=s->gain1=1;
    /* Overall tone: normal, dark, hazy. */
    float gain=uniform(&r,0.75f,1.05f),lift=0;
    const float tone=uniform(&r,0,1);
    if(tone<0.13f) { gain=uniform(&r,0.08f,0.25f);lift=uniform(&r,0.01f,0.04f); }
    else if(tone<0.25f) { gain=uniform(&r,0.12f,0.35f);lift=uniform(&r,0.3f,0.5f); }

    /* Camera. */
    Layer *back=&s->layer[s->layers++];
    back->full=true;
    random_look(&r,back,held,gain,lift);
    const float camera=uniform(&r,0,1);
    Vec v={0,0};
    float turn=0,grow=0,shear=0,tilt=0;
    s->camera=camera<0.12f?0:camera<0.55f?1:camera<0.75f?2:camera<0.88f?3:4;
    if(s->camera==1)v=random_step(&r,0.6f,130.f);
    else if(s->camera==2) { grow=either(&r)*spread(&r,0.01f,0.16f);if(chance(&r,0.5f))v=random_step(&r,0.6f,40.f); }
    else if(s->camera==3) { turn=either(&r)*spread(&r,0.008f,0.12f);if(chance(&r,0.4f))v=random_step(&r,0.6f,30.f); }
    else if(s->camera==4) {
        shear=either(&r)*spread(&r,0.01f,0.1f);tilt=spread(&r,2e-5f,2.5e-4f);grow=uniform(&r,-0.05f,0.05f);
        if(chance(&r,0.5f))v=random_step(&r,0.6f,40.f);
    }
    random_motion(&r,back,(Vec){uniform(&r,0.25f,0.75f)*FW,uniform(&r,0.25f,0.75f)*FH},v,turn,grow,shear,tilt);

    /* Independent objects, most of them 20 to 64 pixels. */
    const int objects=chance(&r,0.25f)?0:1+choose(&r,4);
    for(int i=0;i<objects && s->layers<LAYERS-1;i++) {
        Layer *l=&s->layer[s->layers++];
        const bool large=chance(&r,0.3f);
        const float size=large?uniform(&r,64,190):uniform(&r,20,64);
        random_object(&r,l,size);
        random_look(&r,l,held,gain*uniform(&r,0.7f,1.3f),lift);
        const Vec at={uniform(&r,0.08f,0.92f)*FW,uniform(&r,0.1f,0.9f)*FH};
        const Vec b=layer_flow(back,at.x,at.y,0.5f);
        Vec d=random_step(&r,1.5f,large?60.f:75.f);
        if(!large && chance(&r,0.35f)) {
            /* A small one that moves about its own size or more against the
             * scenery: it leaves its place in both real frames. */
            const float m=size*uniform(&r,0.8f,2.5f),a=uniform(&r,-3.1416f,3.1416f);
            d.x=b.x+fmaxf(-80,fminf(m*cosf(a),80));d.y=b.y+fmaxf(-44,fminf(m*sinf(a),44));
            if(chance(&r,0.5f)) { d.x=roundf(d.x);d.y=roundf(d.y); }
        }
        /* Relative to the scenery or, like a followed character, to the screen. */
        else if(chance(&r,0.6f)) { d.x+=b.x;d.y+=b.y; }
        else if(chance(&r,0.3f))d.x=d.y=0;
        random_motion(&r,l,at,d,chance(&r,0.3f)?uniform(&r,-0.2f,0.2f):0,chance(&r,0.3f)?uniform(&r,-0.12f,0.12f):0,0,0);
    }
    /* A fixed overlay with its own look. */
    if(chance(&r,0.12f)) {
        Layer *l=&s->layer[s->layers++];
        l->part[l->parts++]=(Shape){0,0,0,uniform(&r,20,70),uniform(&r,6,22)};
        l->reach=80;
        random_look(&r,l,held,1.f,0.f);
        random_motion(&r,l,(Vec){uniform(&r,0.15f,0.85f)*FW,chance(&r,0.5f)?28.f:FH-28.f},(Vec){0,0},0,0,0,0);
    }
    /* Light. */
    if(chance(&r,0.22f)) {
        const float d=uniform(&r,-0.3f,0.3f);
        s->gain0=1-0.5f*d;s->gain1=1+0.5f*d;
        if(chance(&r,0.4f)) { s->lift0=uniform(&r,-0.03f,0.03f);s->lift1=-s->lift0; }
    }
    if(chance(&r,0.25f))
        for(s->blobs=0;s->blobs<1+choose(&r,2);s->blobs++) {
            const Vec at={uniform(&r,0,FW),uniform(&r,0,FH)},d=random_step(&r,2,50);
            s->blob[s->blobs]=(Blob){at.x-0.5f*d.x,at.y-0.5f*d.y,at.x+0.5f*d.x,at.y+0.5f*d.y,uniform(&r,50,180),uniform(&r,-0.5f,0.35f)};
        }
    s->samples=chance(&r,0.25f)?1:2;
    s->noise=chance(&r,0.2f)?uniform(&r,1,3)/255.f:0;
}
#endif
