/* The motion passes of vk-frame-interpolation on the CPU. MIT License.
 *
 * The network is trained on the vectors it will really see, so this file
 * repeats frame_pyramid, frame_search, frame_refine, frame_propagate,
 * frame_objects, frame_filter and frame_flow step by step: same sampling,
 * same order of candidates, same 16-bit storage. Any picture size works.
 * Change a shader and this file together. */
#ifndef VKFI_MOTION_H
#define VKFI_MOTION_H
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Map { int w,h,c; float *p; } Map; /* c floats per texel */
typedef struct Vec2 { float x,y; } Vec2;

static inline int imin(int a,int b) { return a<b?a:b; }
static inline int imax(int a,int b) { return a>b?a:b; }
static inline int iclamp(int v,int a,int b) { return v<a?a:v>b?b:v; }
static inline float fclamp(float v,float a,float b) { return v<a?a:v>b?b:v; }
static inline float smooth_step(float a,float b,float x) { x=fclamp((x-a)/(b-a),0,1); return x*x*(3-2*x); }
static inline float apart(Vec2 a,Vec2 b) { a.x-=b.x; a.y-=b.y; return sqrtf(a.x*a.x+a.y*a.y); }
static inline bool same(Vec2 a,Vec2 b) { return a.x==b.x && a.y==b.y; }
/* Binary32 to binary16, returned as float. Saturate overflow and retain
 * signed zero. Subnormals have a fixed quantum of 2^-24, including ties
 * to zero and to the smallest normal. Leave NaNs visible to validation. */
static inline float half(float v) {
    uint32_t u;
    memcpy(&u,&v,sizeof(u));
    const uint32_t a=u&0x7fffffffu;
    if(a>0x7f800000u)return v;
    if(a>=0x477fe000u)return copysignf(65504.f,v);
    if(a<0x38800000u) {
        if(a<=0x33000000u)return copysignf(0.f,v);
        const unsigned shift=126u-(a>>23);
        const uint32_t m=(a&0x7fffffu)|0x800000u;
        const uint32_t rounded=(m+((1u<<(shift-1))-1u)+((m>>shift)&1u))>>shift;
        return copysignf((float)rounded*0x1p-24f,v);
    }
    u=(u+0xfffu+((u>>13)&1u))&~0x1fffu;
    memcpy(&v,&u,sizeof(u));
    return v;
}
static Map map_new(int w,int h,int c) {
    Map m={w,h,c,calloc((size_t)w*(size_t)h*(size_t)c,sizeof(float))};
    if(!m.p) { fputs("out of memory\n",stderr); exit(1); }
    return m;
}
static void map_free(Map *m) { free(m->p); m->p=NULL; }
static inline float *texel(const Map *m,int x,int y) { return m->p+((size_t)y*(size_t)m->w+(size_t)x)*(size_t)m->c; }
static inline float *fetch(const Map *m,int x,int y) { return texel(m,iclamp(x,0,m->w-1),iclamp(y,0,m->h-1)); }
/* Bilinear sample at x,y in texels (0.5 is the centre of the first one). */
static inline void sample(const Map *m,float x,float y,float *out) {
    x-=0.5f; y-=0.5f;
    const float fx=floorf(x),fy=floorf(y),tx=x-fx,ty=y-fy;
    const int ix=(int)fx,iy=(int)fy;
    const float *a=fetch(m,ix,iy),*b=fetch(m,ix+1,iy),*c=fetch(m,ix,iy+1),*d=fetch(m,ix+1,iy+1);
    const float wa=(1-tx)*(1-ty),wb=tx*(1-ty),wc=(1-tx)*ty,wd=tx*ty;
    for(int i=0;i<m->c;i++)out[i]=wa*a[i]+wb*b[i]+wc*c[i]+wd*d[i];
}
/* A packed read clamps the base texel before its +1 channels. At
 * the top/left edge those channels must instead clamp independently. */
static inline void sample_quad(const Map *m,float x,float y,float out[4]) {
    sample(m,x,y,out);
    if(x<0.5f) {
        const float t=fmaxf(0,x+0.5f);
        out[1]=out[0]+t*(out[1]-out[0]);
        out[3]=out[2]+t*(out[3]-out[2]);
    }
    if(y<0.5f) {
        const float t=fmaxf(0,y+0.5f);
        out[2]=out[0]+t*(out[2]-out[0]);
        out[3]=out[1]+t*(out[3]-out[1]);
    }
}
static inline float sample1(const Map *m,float x,float y) {
    x-=0.5f; y-=0.5f;
    const float fx=floorf(x),fy=floorf(y),tx=x-fx,ty=y-fy;
    const int ix=(int)fx,iy=(int)fy;
    const float a=*fetch(m,ix,iy),b=*fetch(m,ix+1,iy),c=*fetch(m,ix,iy+1),d=*fetch(m,ix+1,iy+1);
    return (1-ty)*((1-tx)*a+tx*b)+ty*((1-tx)*c+tx*d);
}

/* ---- One interval ---- */
enum { PACKED=4 }; /* 1/4 .. 1/32 */
typedef struct Picture { const uint8_t *rgba; Map half,quad[PACKED]; } Picture;
typedef struct Motion {
    int w,h,mode;
    Picture older,newer;
    Map last;      /* the previous interval's motion, zero without one */
    Map coarsest,rough,coarse,objects,fine,motion,flow;
} Motion;

static void level_size(int w,int h,int k,int *lw,int *lh) {
    w=w/2+w%2; h=h/2+h%2;
    for(int i=0;i<k;i++) { w=imax(w/2,1); h=imax(h/2,1); }
    *lw=w; *lh=h;
}
static Map level_map(int w,int h,int k,int c) { int a,b; level_size(w,h,k,&a,&b); return map_new(a,b,c); }
static Motion motion_new(int w,int h,int mode) {
    Motion m={.w=w,.h=h,.mode=mode};
    Picture *p[2]={&m.older,&m.newer};
    for(int s=0;s<2;s++) {
        p[s]->half=level_map(w,h,0,1);
        for(int k=0;k<PACKED;k++)p[s]->quad[k]=level_map(w,h,k+1,4);
    }
    const int grid=mode>=2?3:2;
    m.last=level_map(w,h,grid,4);
    m.coarsest=level_map(w,h,4,4);
    m.rough=level_map(w,h,3,4);
    m.coarse=level_map(w,h,3,4);
    m.objects=level_map(w,h,3,4);
    m.fine=level_map(w,h,grid,4);
    m.motion=level_map(w,h,grid,4);
    m.flow=level_map(w,h,1,4);
    return m;
}
static void motion_free(Motion *m) {
    Picture *p[2]={&m->older,&m->newer};
    for(int s=0;s<2;s++) { map_free(&p[s]->half); for(int k=0;k<PACKED;k++)map_free(&p[s]->quad[k]); }
    Map *maps[]={&m->last,&m->coarsest,&m->rough,&m->coarse,&m->objects,&m->fine,&m->motion,&m->flow};
    for(unsigned i=0;i<sizeof(maps)/sizeof(*maps);i++)map_free(maps[i]);
}
/* Bilinear RGB sample of an 8-bit picture at x,y in pixels, 0..1. */
static inline void colour_at(const uint8_t *im,int w,int h,float x,float y,float out[3]) {
    x-=0.5f; y-=0.5f;
    const float fx=floorf(x),fy=floorf(y),tx=x-fx,ty=y-fy;
    const int ix=(int)fx,iy=(int)fy;
    const int x0=iclamp(ix,0,w-1),x1=iclamp(ix+1,0,w-1),y0=iclamp(iy,0,h-1),y1=iclamp(iy+1,0,h-1);
    const uint8_t *a=im+4*((size_t)y0*(size_t)w+(size_t)x0),*b=im+4*((size_t)y0*(size_t)w+(size_t)x1);
    const uint8_t *c=im+4*((size_t)y1*(size_t)w+(size_t)x0),*d=im+4*((size_t)y1*(size_t)w+(size_t)x1);
    const float wa=(1-tx)*(1-ty)*(1.f/255.f),wb=tx*(1-ty)*(1.f/255.f),wc=(1-tx)*ty*(1.f/255.f),wd=tx*ty*(1.f/255.f);
    for(int i=0;i<3;i++)out[i]=wa*a[i]+wb*b[i]+wc*c[i]+wd*d[i];
}

/* ---- frame_pyramid ---- */
static void pyramid(Picture *p,const uint8_t *rgba,int w,int h) {
    p->rgba=rgba;
    Map *o=&p->half;
    for(int y=0;y<o->h;y++)for(int x=0;x<o->w;x++) {
        const float cx=((float)x+0.5f)*(float)w/(float)o->w,cy=((float)y+0.5f)*(float)h/(float)o->h;
        float sum=0;
        for(int i=0;i<4;i++) {
            float c[3];
            colour_at(rgba,w,h,cx+(float)((i&1)*2-1),cy+(float)((i>>1)*2-1),c);
            sum+=0.0625f*c[0]+0.125f*c[1]+0.0625f*c[2];
        }
        *texel(o,x,y)=half(sum);
    }
    for(int k=0;k<PACKED;k++) {
        const Map *s=k?&p->quad[k-1]:&p->half;
        o=&p->quad[k];
        for(int y=0;y<o->h;y++)for(int x=0;x<o->w;x++) {
            /* Shared corners are boundaries of the destination cells, even
             * for odd reductions (45 -> 22). Duplicate the final cell. */
            float t[3][3],*q=texel(o,x,y);
            for(int j=0;j<3;j++)for(int i=0;i<3;i++)
                t[j][i]=sample1(s,(float)(x+i)/(float)o->w*(float)s->w,
                                   (float)(y+j)/(float)o->h*(float)s->h);
            for(int i=0;i<4;i++) {
                const int a=(i&1) && x+1<o->w,b=(i>>1) && y+1<o->h;
                q[i]=half(0.25f*((t[b][a]+t[b+1][a])+(t[b][a+1]+t[b+1][a+1])));
            }
        }
    }
}

/* ---- 4x4 blocks on the packed levels ---- */
static const float NONE=1000.f;
typedef struct Block { float a[4][4],b[4][4],mx[4],my[4],offset,share; } Block;
static inline void valid_taps(float c,float h,float size,float m[4]) {
    h=fabsf(h);
    for(int i=0;i<4;i++) { const float o=(float)i-1.5f; m[i]=c-h+o>0.499f && c+h+o<size-0.499f?1.f:0.f; }
}
/* Block around p (output pixels) at displacement d on packed level k. */
static float block_cost(const Motion *m,int k,Vec2 p,Vec2 d,Block *b) {
    const Map *A=&m->older.quad[k],*B=&m->newer.quad[k];
    const float sx=(float)A->w/(float)m->w,sy=(float)A->h/(float)m->h,cx=p.x*sx,cy=p.y*sy,hx=0.5f*d.x*sx,hy=0.5f*d.y*sy;
    valid_taps(cx,hx,(float)A->w,b->mx);
    valid_taps(cy,hy,(float)A->h,b->my);
    const float n=(b->mx[0]+b->mx[1]+b->mx[2]+b->mx[3])*(b->my[0]+b->my[1]+b->my[2]+b->my[3]);
    b->offset=b->share=0;
    if(n<7.5f)return NONE;
    for(int j=0;j<4;j+=2)for(int i=0;i<4;i+=2) {
        float q[4],r[4];
        const float ox=(float)i-1.5f,oy=(float)j-1.5f;
        sample_quad(A,cx-hx+ox,cy-hy+oy,q);
        sample_quad(B,cx+hx+ox,cy+hy+oy,r);
        for(int c=0;c<4;c++) { b->a[j+(c>>1)][i+(c&1)]=q[c]; b->b[j+(c>>1)][i+(c&1)]=r[c]; }
    }
    float ma=0,mb=0,sum=0,spread=0;
    for(int j=0;j<4;j++)for(int i=0;i<4;i++) { const float w=b->mx[i]*b->my[j]; ma+=w*b->a[j][i]; mb+=w*b->b[j][i]; }
    ma/=n; mb/=n;
    for(int j=0;j<4;j++)for(int i=0;i<4;i++) {
        const float w=b->mx[i]*b->my[j],x=(b->a[j][i]-ma)*w,y=(b->b[j][i]-mb)*w;
        b->a[j][i]=x; b->b[j][i]=y;
        sum+=fabsf(x-y); spread+=0.5f*(fabsf(x)+fabsf(y));
    }
    const float r=1.f/(spread+0.004f*n);
    b->offset=fabsf(ma-mb);
    b->share=fmaxf(spread-sum,0)*r;
    return sum*r;
}
/* Least-squares displacement change of the last block, in taps. */
static Vec2 block_step(const Block *b) {
    float n=0,gx=0,gy=0,gd=0,xx=0,xy=0,yy=0,xd=0,yd=0;
    for(int j=0;j<3;j++)for(int i=0;i<3;i++) {
        const float w=b->mx[i]*b->mx[i+1]*b->my[j]*b->my[j+1];
        float s[4],d[4];
        for(int c=0;c<4;c++) { const int y=j+(c>>1),x=i+(c&1); s[c]=b->a[y][x]+b->b[y][x]; d[c]=b->b[y][x]-b->a[y][x]; }
        const float x=0.25f*(s[1]+s[3]-s[0]-s[2]),y=0.25f*(s[2]+s[3]-s[0]-s[1]),e=0.25f*(d[0]+d[1]+d[2]+d[3]);
        n+=w; gx+=w*x; gy+=w*y; gd+=w*e; xx+=w*x*x; xy+=w*x*y; yy+=w*y*y; xd+=w*x*e; yd+=w*y*e;
    }
    if(n<3.5f)return (Vec2){0,0};
    const float r=1.f/n;
    gx*=r; gy*=r; gd*=r;
    xx=xx*r-gx*gx; xy=xy*r-gx*gy; yy=yy*r-gy*gy; xd=xd*r-gx*gd; yd=yd*r-gy*gd;
    const float e=0.02f*(xx+yy)+4e-6f;
    xx+=e; yy+=e;
    const float q=1.f/(xx*yy-xy*xy);
    return (Vec2){fclamp((xy*yd-yy*xd)*q,-1,1),fclamp((xy*xd-xx*yd)*q,-1,1)};
}

static inline float median3(float a,float b,float c) { return fmaxf(fminf(a,b),fminf(fmaxf(a,b),c)); }
static float median9(const float v[9]) { return median3(median3(v[0],v[1],v[2]),median3(v[3],v[4],v[5]),median3(v[6],v[7],v[8])); }
/* Median vector of nine places spread over a field. */
static Vec2 dominant(const Map *f) {
    float x[9],y[9];
    for(int i=0;i<9;i++) {
        const float *v=texel(f,(int)((float)(i%3*2+1)/6.f*(float)f->w),(int)((float)(i/3*2+1)/6.f*(float)f->h));
        x[i]=v[0]; y[i]=v[1];
    }
    return (Vec2){median9(x),median9(y)};
}
/* How sure a place is of its vector, from the contrast it explains. */
static inline float certain(float share) { return fclamp((share-0.3f)*2.25f,0,1); }
/* Are two vectors one motion? Yes within 2 pixels, no beyond 4. */
static inline float alike(const float *a,const float *b) {
    const float x=a[0]-b[0],y=a[1]-b[1];
    return fclamp(1.333f-0.0833f*(x*x+y*y),0,1);
}
static inline void store(Map *o,int x,int y,float a,float b,float c,float d) {
    float *q=texel(o,x,y);
    q[0]=half(a); q[1]=half(b); q[2]=half(c); q[3]=half(d);
}

/* ---- frame_search ---- */
static float vertex(float l,float m,float r) {
    if(fmaxf(l,r)>=NONE)return 0;
    const float d=l+r-2*m;
    return d>1e-6f?fclamp(0.5f*(l-r)/d,-0.5f,0.5f):0;
}
static void search(Motion *m) {
    Map *o=&m->coarsest;
    const float sx=(float)m->w/(float)o->w,sy=(float)m->h/(float)o->h;
    for(int y=0;y<o->h;y++)for(int x=0;x<o->w;x++) {
        const Vec2 p={(float)(x+1)*sx,(float)(y+1)*sy};
        const float *last=texel(&m->last,(int)(((float)x+0.5f)/(float)o->w*(float)m->last.w),(int)(((float)y+0.5f)/(float)o->h*(float)m->last.h));
        Vec2 best={0,0},start={0,0},grid={0,0};
        float score=NONE,grid_score=NONE;
        Block b;
        for(int i=0;i<72;i++) {
            Vec2 v={0,0};
            if(i<3) {
                if(i>0)v=(Vec2){floorf(last[2*i-2]/sx+0.5f),floorf(last[2*i-1]/sy+0.5f)};
                if(i>0 && v.x==0 && v.y==0)continue;
            } else if(i<52) {
                if(i==3)start=best;
                v=(Vec2){(float)((i-3)%7*2-6),(float)((i-3)/7*2-6)};
            } else if(i<68) {
                if(i>=60 && same(start,grid))continue;
                int k=(i-52)&7;
                k+=k>3;
                v=i<60?grid:start;
                v.x+=(float)(k%3-1); v.y+=(float)(k/3-1);
            } else {
                const float s=i&1?-0.5f:0.5f;
                v=i<70?(Vec2){s,0}:(Vec2){0,s};
            }
            float e=block_cost(m,3,p,(Vec2){v.x*sx,v.y*sy},&b);
            if(e>=NONE)continue;
            e+=0.004f*sqrtf(v.x*v.x+v.y*v.y)+b.offset;
            if(e<score) { score=e; best=v; }
            if(i>2 && i<52 && e<grid_score) { grid_score=e; grid=v; }
        }
        float c[5];
        for(int i=0;i<5;i++)c[i]=block_cost(m,3,p,(Vec2){(best.x+(float)((i==2)-(i==1)))*sx,(best.y+(float)((i==4)-(i==3)))*sy},&b);
        store(o,x,y,(best.x+vertex(c[1],c[0],c[2]))*sx,(best.y+vertex(c[3],c[0],c[4]))*sy,0,c[0]);
    }
}

/* ---- frame_refine ---- */
static void refine(Motion *m) {
    const Map *C=&m->coarsest;
    Map *o=&m->rough;
    for(int y=0;y<o->h;y++)for(int x=0;x<o->w;x++) {
        const float u=((float)x+0.5f)/(float)o->w,v=((float)y+0.5f)/(float)o->h;
        const Vec2 p={u*(float)m->w,v*(float)m->h};
        const int qx=(int)(u*(float)C->w),qy=(int)(v*(float)C->h);
        float nx[9],ny[9];
        for(int i=0;i<9;i++) { const float *c=fetch(C,qx+i%3-1,qy+i/3-1); nx[i]=c[0]; ny[i]=c[1]; }
        const Vec2 prior={median9(nx),median9(ny)};
        const float *last=texel(&m->last,(int)(u*(float)m->last.w),(int)(v*(float)m->last.h));
        Vec2 D={0,0},move={0,0};
        float best=NONE,e=NONE,kept=0;
        Block b;
        for(int i=0;i<24;i++) {
            Vec2 c={0,0};
            if(i<9)c=(Vec2){nx[i],ny[i]};
            else if(i<11)c=(Vec2){last[2*(i-9)],last[2*(i-9)+1]};
            else if(i>11) {
                const float *g=texel(C,(int)(((float)(i&3)+0.5f)*0.25f*(float)C->w),(int)(((float)((i>>2)-3)+0.5f)*(1.f/3.f)*(float)C->h));
                c=(Vec2){g[0],g[1]};
            }
            float s=block_cost(m,2,p,c,&b);
            if(s>=NONE)continue;
            s+=0.06f*fminf(apart(c,prior)*0.0625f,4)+b.offset;
            if(s<best) { best=s; D=c; }
        }
        bool go=false;
        for(int i=0;i<9;i++) {
            const int k=i<3?2:i<6?1:0;
            const bool fresh=i%3==0;
            if(!fresh && !go)continue;
            const Vec2 c=fresh?D:(Vec2){D.x+move.x,D.y+move.y};
            const float s=block_cost(m,k,p,c,&b);
            go=s<NONE && (fresh || s<e);
            if(fresh) { e=s; kept=0; }
            if(!go)continue;
            D=c; e=s; kept=b.share;
            move=block_step(&b);
            move.x*=(float)m->w/(float)m->older.quad[k].w; move.y*=(float)m->h/(float)m->older.quad[k].h;
        }
        store(o,x,y,D.x,D.y,kept,fminf(e,4));
    }
}

/* ---- frame_propagate ---- */
static const float TAP_X[8]={-1,3,1,-3,-5,5,-5,5},TAP_Y[8]={-3,-1,3,1,-5,-5,5,5};
/* Eight taps of the 1/2 level around p at displacement d. */
static float taps_cost(const Motion *m,Vec2 p,Vec2 d,float *share,float *offset) {
    const Map *A=&m->older.half,*B=&m->newer.half;
    const float sx=(float)A->w/(float)m->w,sy=(float)A->h/(float)m->h,hx=0.5f*d.x,hy=0.5f*d.y,W=(float)m->w,H=(float)m->h;
    float a[8],b[8],w[8],n=0,ma=0,mb=0,sum=0,spread=0;
    *share=*offset=0;
    for(int i=0;i<8;i++) {
        const float x=p.x+TAP_X[i],y=p.y+TAP_Y[i];
        w[i]=x-fabsf(hx)>0.999f && y-fabsf(hy)>0.999f && x+fabsf(hx)<W-0.999f && y+fabsf(hy)<H-0.999f?1.f:0.f;
        n+=w[i];
    }
    if(n<3.5f)return NONE;
    for(int i=0;i<8;i++) {
        const float x=p.x+TAP_X[i],y=p.y+TAP_Y[i];
        a[i]=sample1(A,(x-hx)*sx,(y-hy)*sy); b[i]=sample1(B,(x+hx)*sx,(y+hy)*sy);
        ma+=w[i]*a[i]; mb+=w[i]*b[i];
    }
    ma/=n; mb/=n;
    for(int i=0;i<8;i++) {
        const float x=(a[i]-ma)*w[i],y=(b[i]-mb)*w[i];
        sum+=fabsf(x-y); spread+=0.5f*(fabsf(x)+fabsf(y));
    }
    const float r=1.f/(spread+0.004f*n);
    *share=fmaxf(spread-sum,0)*r;
    *offset=fabsf(ma-mb);
    return sum*r;
}
/* Least-squares step on 4x4 taps of the 1/2 level, two pixels apart. */
static Vec2 taps_step(const Motion *m,Vec2 p,Vec2 d) {
    const Map *A=&m->older.half,*B=&m->newer.half;
    const float sx=(float)A->w/(float)m->w,sy=(float)A->h/(float)m->h,hx=0.5f*d.x,hy=0.5f*d.y;
    Block b;
    for(int i=0;i<4;i++) {
        const float o=(float)(2*i-3);
        b.mx[i]=p.x-fabsf(hx)+o>0.999f && p.x+fabsf(hx)+o<(float)m->w-0.999f?1.f:0.f;
        b.my[i]=p.y-fabsf(hy)+o>0.999f && p.y+fabsf(hy)+o<(float)m->h-0.999f?1.f:0.f;
    }
    for(int j=0;j<4;j++)for(int i=0;i<4;i++) {
        const float x=p.x+(float)(2*i-3),y=p.y+(float)(2*j-3);
        b.a[j][i]=sample1(A,(x-hx)*sx,(y-hy)*sy); b.b[j][i]=sample1(B,(x+hx)*sx,(y+hy)*sy);
    }
    const Vec2 s=block_step(&b);
    return (Vec2){2*s.x,2*s.y};
}
static float colours(const Motion *m,Vec2 p,Vec2 d) {
    const float hx=0.5f*d.x,hy=0.5f*d.y;
    if(fminf(fminf(p.x-fabsf(hx),p.y-fabsf(hy)),fminf((float)m->w-p.x-fabsf(hx),(float)m->h-p.y-fabsf(hy)))<1.499f)return NONE;
    float e[5][3],mean[3]={0,0,0},sum=0;
    for(int i=0;i<5;i++) {
        const float ox=i?(float)(((i-1)&1)*2-1):0,oy=i?(float)(((i-1)>>1)*2-1):0;
        float a[3],b[3];
        colour_at(m->older.rgba,m->w,m->h,p.x-hx+ox,p.y-hy+oy,a);
        colour_at(m->newer.rgba,m->w,m->h,p.x+hx+ox,p.y+hy+oy,b);
        for(int c=0;c<3;c++) { e[i][c]=a[c]-b[c]; mean[c]+=e[i][c]*(i?1.f/6.f:2.f/6.f); }
    }
    for(int i=0;i<5;i++)for(int c=0;c<3;c++)sum+=(i?1.f:2.f)*fabsf(e[i][c]-mean[c]);
    return sum;
}
/* How sure the picture is as a whole: the mean certainty of nine places whose
 * vector also holds two blocks to the right or below, within 4 to 8 pixels, so
 * that fast zooms count. Where nothing can be matched, at a cut or beyond the
 * search range, single blocks still look certain by chance, but their
 * neighbours disagree. */
static float picture_certainty(const Map *f) {
    float sum=0;
    for(int i=0;i<9;i++) {
        const int x=(int)((float)(i%3*2+1)/6.f*(float)f->w),y=(int)((float)(i/3*2+1)/6.f*(float)f->h);
        const float *v=texel(f,x,y),*r=fetch(f,x+2,y),*b=fetch(f,x,y+2);
        const float own[2]={0.5f*v[0],0.5f*v[1]},right[2]={0.5f*r[0],0.5f*r[1]},below[2]={0.5f*b[0],0.5f*b[1]};
        sum+=certain(v[2])*fmaxf(alike(own,right),alike(own,below));
    }
    return sum/9;
}
static void propagate(const Motion *m,const Map *field,Map *o,bool last) {
    const float whole=last?picture_certainty(field):0;
    const Vec2 global=dominant(field);
    const bool finer=o->w>field->w;
    const int count=last?(finer?4:1):9;
    const Vec2 cell={(float)m->w/(float)field->w,(float)m->h/(float)field->h},tile={(float)m->w/(float)o->w,(float)m->h/(float)o->h};
    for(int y=0;y<o->h;y++)for(int x=0;x<o->w;x++) {
        const float u=((float)x+0.5f)/(float)o->w,v=((float)y+0.5f)/(float)o->h;
        Vec2 p={u*(float)m->w,v*(float)m->h};
        const int qx=(int)(u*(float)field->w),qy=(int)(v*(float)field->h);
        const int sx=u*(float)field->w-(float)qx<0.5f?-1:1,sy=v*(float)field->h-(float)qy<0.5f?-1:1;
        Vec2 D={0,0};
        float best=NONE,kept=0,rank=NONE,share,offset,object=0;
        for(int i=0;i<=count;i++) {
            const int k=i==0?4:i<5?i-1:i;
            const float *n=last?fetch(field,qx+(i&1)*sx,qy+(i>>1)*sy):fetch(field,qx+k%3-1,qy+k/3-1);
            const Vec2 c=i==count?global:(Vec2){n[0],n[1]};
            if(i>0 && apart(c,D)<0.1f)continue;
            const float e=taps_cost(m,p,c,&share,&offset),score=fminf(e,1.5f)+0.03f*fminf(apart(c,global)*0.0625f,4)+offset;
            if(score<rank) { rank=score; best=e; D=c; kept=share; }
        }
        if(last) {
            Vec2 found={0,0},land={0,0};
            float nearest=1e9f;
            for(int i=0;i<35;i++) {
                const int ax=qx+i%7-3,ay=qy+i/7-2;
                if(ax<0 || ay<0 || ax>=field->w || ay>=field->h)continue;
                const float *b=texel(&m->objects,ax,ay);
                const float dx=((float)ax+0.5f)*cell.x+b[2]-p.x,dy=((float)ay+0.5f)*cell.y+b[3]-p.y;
                if(fabsf(dx)>12+0.5f*tile.x || fabsf(dy)>12+0.5f*tile.y || dx*dx+dy*dy>=nearest)continue;
                nearest=dx*dx+dy*dy;
                found=(Vec2){b[0],b[1]}; land=(Vec2){dx,dy};
            }
            if(nearest<1e8f && apart(found,D)>1.5f) {
                /* A small object can miss the centre of a large tile. */
                const Vec2 middle=p;
                p.x+=fclamp(land.x,fminf(8-tile.x,0),fmaxf(tile.x-8,0));
                p.y+=fclamp(land.y,fminf(8-tile.y,0),fmaxf(tile.y-8,0));
                float e=taps_cost(m,p,found,&share,&offset),explained=share;
                const Vec2 s=taps_step(m,p,found),c={found.x+s.x,found.y+s.y};
                const float finer=taps_cost(m,p,c,&share,&offset);
                if(finer<e) { e=finer; explained=share; found=c; }
                if(e<fmaxf(0.3f,fminf(best,0.4f))) { best=e; D=found; kept=explained; object=1; }
                else p=middle;
            }
            const Vec2 s=taps_step(m,p,D),c={D.x+s.x,D.y+s.y};
            const float e=taps_cost(m,p,c,&share,&offset);
            if(e<=best) { best=e; D=c; kept=share; }
            const Vec2 whole={floorf(D.x+0.5f),floorf(D.y+0.5f)};
            if(!same(whole,D)) {
                const float snapped=colours(m,p,whole);
                if(snapped<NONE && snapped<=colours(m,p,D))D=whole;
            }
        }
        store(o,x,y,D.x,D.y,kept+object,last?whole:fminf(best,4));
    }
}

/* ---- frame_objects ---- */
/* 4x4 samples of the 1/4 level around x,y (texels), four per read. */
typedef struct Patch { float v[16]; } Patch;
static inline bool inside(const Map *m,float x,float y,float r) { return x>=r && y>=r && x<=(float)m->w-r && y<=(float)m->h-r; }
static inline bool patch(const Map *m,float x,float y,Patch *p) {
    if(!inside(m,x,y,1.5f))return false;
    for(int i=0;i<4;i++)sample_quad(m,x-1.5f+(float)(i&1)*2,y-1.5f+(float)(i>>1)*2,p->v+4*i);
    return true;
}
/* Weighted difference between `now` and the older picture around x,y. */
static inline float remains(const Map *older,const Patch *now,const float w[16],float x,float y) {
    Patch was;
    if(!patch(older,x,y,&was))return NONE;
    float sum=0;
    for(int i=0;i<16;i++)sum+=w[i]*fabsf(was.v[i]-now->v[i]);
    return sum;
}
/* The same over 8x8 samples around x,y of the newer picture: v is the motion
 * of the scenery, d that of the object relative to it. With e=d instead of 0
 * it is what the scenery leaves unexplained where the object was. */
static float wider(const Map *older,const Map *newer,float x,float y,Vec2 v,Vec2 d,Vec2 e) {
    float sum=0,all=0;
    for(int i=0;i<16;i++) {
        const float ax=x+(float)(2*(i&3))-2.5f,ay=y+(float)(2*(i>>2))-2.5f; /* middle of the quad */
        float now[4],was[4],here[4],there[4];
        if(!inside(newer,ax,ay,0.5f) || !inside(older,ax-v.x,ay-v.y,0.5f) ||
           !inside(older,ax-v.x-d.x,ay-v.y-d.y,0.5f) || !inside(newer,ax-e.x,ay-e.y,0.5f))continue;
        sample_quad(newer,ax-0.5f,ay-0.5f,now);
        sample_quad(older,ax-0.5f-v.x,ay-0.5f-v.y,was);
        sample_quad(older,ax-0.5f-v.x-d.x,ay-0.5f-v.y-d.y,here);
        sample_quad(newer,ax-0.5f-e.x,ay-0.5f-e.y,there);
        for(int c=0;c<4;c++) { const float w=fabsf(was[c]-now[c]); sum+=w*fabsf(here[c]-there[c]); all+=w*w; }
    }
    return all>0?sum/all:NONE;
}
typedef struct Place { float x,y,e; } Place;
static const float FAIR=0.8f;
/* Keeps the three best places that are not next to each other. */
static inline void enter(Place s[3],float x,float y,float e) {
    int at=-1;
    for(int i=0;i<3 && at<0;i++)if(s[i].e<FAIR && fabsf(s[i].x-x)<1.3f && fabsf(s[i].y-y)<1.3f)at=i;
    if(at<0)at=s[0].e>=s[1].e && s[0].e>=s[2].e?0:s[1].e>=s[2].e?1:2;
    if(e<s[at].e)s[at]=(Place){x,y,e};
}
static void objects(Motion *m) {
    Map *o=&m->objects;
    const Map *F=&m->coarse,*A=&m->older.quad[0],*B=&m->newer.quad[0];
    const Vec2 cell={(float)m->w/(float)A->w,(float)m->h/(float)A->h};
    /* Where most places are unsure there is no scenery: a cut or chaos. */
    float sure=0;
    for(int i=0;i<16;i++)sure+=certain(texel(F,(2*(i&3)+1)*F->w/8,(2*(i>>2)+1)*F->h/8)[2]);
    for(int y=0;y<o->h;y++)for(int x=0;x<o->w;x++) {
        store(o,x,y,0,0,1e4f,1e4f);
        if(texel(F,x,y)[3]<0.35f || sure<4)continue;
        float z=0.5f;
        Vec2 scenery={0,0};
        for(int i=0;i<16;i++) {
            const int k=(i&7)+((i&7)>3),r=i<8?1:3,ax=x+(k%3-1)*r,ay=y+(k/3-1)*r;
            if(ax<0 || ay<0 || ax>=F->w || ay>=F->h)continue;
            const float *n=texel(F,ax,ay);
            if(n[2]>z) { z=n[2]; scenery=(Vec2){n[0],n[1]}; }
        }
        if(z<=0.5f)continue;
        Block b;
        const Vec2 centre={((float)x+0.5f)*(float)m->w/(float)o->w,((float)y+0.5f)*(float)m->h/(float)o->h};
        if(block_cost(m,0,centre,scenery,&b)<0.35f)continue;
        /* What the scenery leaves unexplained of the newer picture here, at
         * the worst of nine places two texels apart. It weighs the samples. */
        const Vec2 v={scenery.x/cell.x,scenery.y/cell.y};
        const float cx=centre.x/cell.x+0.5f*v.x,cy=centre.y/cell.y+0.5f*v.y;
        Patch now,was;
        float w[16],most=0,norm=0,tx=0,ty=0;
        for(int i=0;i<9;i++) {
            const float ax=cx+(float)(i%3*2-2),ay=cy+(float)(i/3*2-2);
            if(!patch(B,ax,ay,&now) || !patch(A,ax-v.x,ay-v.y,&was))continue;
            float left=0;
            for(int k=0;k<16;k++)left+=fabsf(was.v[k]-now.v[k]);
            if(i==4)left*=1.05f;
            if(left>most) { most=left; tx=ax; ty=ay; }
        }
        if(most<0.16f)continue;
        patch(B,tx,ty,&now); patch(A,tx-v.x,ty-v.y,&was);
        for(int k=0;k<16;k++) { w[k]=fabsf(was.v[k]-now.v[k]); norm+=w[k]*w[k]; }
        for(int k=0;k<16;k++)w[k]/=norm;
        /* Where was that in the older picture? */
        Place s[3]={{0,0,FAIR},{0,0,FAIR},{0,0,FAIR}};
        for(int j=-12;j<=12;j++)for(int i=-23;i<=22;i++) {
            const float dx=(float)-i,dy=(float)-j,far=sqrtf(dx*dx+dy*dy);
            if(far>1.4f)enter(s,dx,dy,remains(A,&now,w,tx-v.x-dx,ty-v.y-dy)*(1+0.004f*far));
        }
        /* The three best places to half a texel, then compared over twice the
         * size: a pattern on the object repeats less often there. */
        float best=NONE,second=NONE;
        Vec2 D={0,0};
        for(int k=0;k<3;k++) {
            if(s[k].e>=FAIR)continue;
            float mine=NONE;
            Vec2 at={0,0};
            for(int i=0;i<9;i++) {
                const Vec2 d={s[k].x+0.5f*(float)(i%3-1),s[k].y+0.5f*(float)(i/3-1)};
                const float e=remains(A,&now,w,tx-v.x-d.x,ty-v.y-d.y);
                if(e<mine) { mine=e; at=d; }
            }
            mine=wider(A,B,tx,ty,v,at,(Vec2){0,0});
            const bool other=apart(at,D)>1.5f;
            if(mine<best) { if(other)second=best; best=mine; D=at; }
            else if(mine<second && other)second=mine;
        }
        /* An object has left the place it came from. Scenery that looks alike
         * by chance is still there, so its own motion explains that place. */
        second=fminf(second,wider(A,B,tx,ty,v,D,D));
        /* Good, and clearly better than all of these. */
        if(best>0.45f || best+0.02f>0.75f*second)continue;
        D=(Vec2){scenery.x+D.x*cell.x,scenery.y+D.y*cell.y};
        if(apart(D,scenery)<3)continue;
        /* Least-squares steps where the object is at the intermediate time. */
        const Vec2 here={tx*cell.x,ty*cell.y},p={here.x-0.5f*D.x,here.y-0.5f*D.y};
        Vec2 move={0,0};
        float e=NONE;
        for(int i=0;i<3;i++) {
            const Vec2 c={D.x+move.x,D.y+move.y};
            const float cost=block_cost(m,0,p,c,&b);
            if(cost>=e)break;
            D=c; e=cost;
            move=block_step(&b);
            move.x*=cell.x; move.y*=cell.y;
        }
        store(o,x,y,D.x,D.y,here.x-0.5f*D.x-centre.x,here.y-0.5f*D.y-centre.y);
    }
}

/* ---- frame_filter ---- */
typedef struct Slot { Vec2 v; float w; } Slot;
static inline float confidence(float share) { return share>1?2*smooth_step(0.3f,0.6f,share-1):smooth_step(0.3f,0.75f,share); }
static inline Slot further(Slot best,Slot s,Vec2 from) {
    const float d=apart(s.v,from),w=s.w*(1+0.05f*fminf(d,20));
    return d>2.5f && w>best.w?(Slot){s.v,w}:best;
}
/* Change of the 1/16 field per motion tile along one axis, where it is linear
 * (zoom, roll, tilt) and not a step between two motions. */
static inline Vec2 slope(const Map *f,int x,int y,int dx,int dy,float k) {
    if(x<dx || y<dy || x+dx>=f->w || y+dy>=f->h)return (Vec2){0,0};
    const float *c=texel(f,x,y),*l=texel(f,x-dx,y-dy),*r=texel(f,x+dx,y+dy);
    return apart((Vec2){l[0]+r[0],l[1]+r[1]},(Vec2){2*c[0],2*c[1]})<=2.5f?(Vec2){(r[0]-l[0])*k,(r[1]-l[1])*k}:(Vec2){0,0};
}
static void filter(Motion *m) {
    const Map *F=&m->fine,*C=&m->coarse;
    Map *o=&m->motion;
    const Vec2 global=dominant(F);
    int agree=0,exact=0;
    for(int i=0;i<9;i++) {
        const float *v=texel(F,(int)((float)(i%3*2+1)/6.f*(float)F->w),(int)((float)(i/3*2+1)/6.f*(float)F->h));
        const Vec2 a={v[0],v[1]};
        agree+=apart(a,global)<=fmaxf(1.5f,0.03f*sqrtf(global.x*global.x+global.y*global.y)) && confidence(v[2])>0.25f;
        exact+=same(a,global) && v[2]>=0.5f;
    }
    const bool pan=exact>=7 && (global.x!=0 || global.y!=0) && F->w>=3 && F->h>=3;
    const float tile=fmaxf((float)m->w/(float)F->w,(float)m->h/(float)F->h);
    for(int y=0;y<o->h;y++)for(int x=0;x<o->w;x++) {
        const float u=((float)x+0.5f)/(float)o->w,v=((float)y+0.5f)/(float)o->h;
        const float *here=texel(F,x,y);
        const Vec2 own={here[0],here[1]};
        const int cx=(int)(u*(float)C->w),cy=(int)(v*(float)C->h);
        float spread=0;
        for(int i=0;i<9;i++) { const float *c=fetch(C,cx+i%3-1,cy+i/3-1); spread=fmaxf(spread,apart((Vec2){c[0],c[1]},own)); }
        const Vec2 sx=slope(C,cx,cy,1,0,0.5f*(float)C->w/(float)F->w),sy=slope(C,cx,cy,0,1,0.5f*(float)C->h/(float)F->h);
        const int radius=(int)fclamp(floorf(0.6f*spread/tile+0.5f)+1,2,8);
        const int middle=(radius+1)/2<2?radius+1:(radius+1)/2;
        Slot s[4]={{own,0},{{0,0},0},{{0,0},0},{{0,0},0}};
        for(int i=0;i<24;i++) {
            const int k=(i&7)+((i&7)>3),r=i<8?1:i<16?radius:middle,ax=x+(k%3-1)*r,ay=y+(k/3-1)*r;
            if(ax<0 || ay<0 || ax>=F->w || ay>=F->h)continue;
            const float *n=texel(F,ax,ay),w=confidence(n[2]);
            const float ox=(float)((k%3-1)*r),oy=(float)((k/3-1)*r);
            const Vec2 a={n[0],n[1]},grown={own.x+ox*sx.x+oy*sy.x,own.y+ox*sx.y+oy*sy.y};
            if(w<=0.15f)continue;
            int at=fminf(apart(a,own),apart(a,grown))<=1.25f+0.25f*(float)r?0:-1;
            for(int j=1;j<4 && at<0;j++)if(s[j].w>0 && apart(a,s[j].v)<=1.5f)at=j;
            if(at>=0) { s[at].w+=w; continue; }
            at=s[1].w<=s[2].w && s[1].w<=s[3].w?1:s[2].w<=s[3].w?2:3;
            if(s[at].w<=0)s[at]=(Slot){a,w}; else s[at].w-=0.34f*w;
        }
        Slot near={{0,0},1};
        if(confidence(here[2])>0.3f && s[0].w+(here[2]>1?1.f:0.f)>=0.75f)near=(Slot){own,1e3f};
        else for(int j=0;j<4;j++)if(s[j].w>near.w)near=s[j];
        if(near.w<=1) {
            const float hx=fabsf(0.5f*global.x/(float)m->w),hy=fabsf(0.5f*global.y/(float)m->h);
            const bool border=u-hx<0 || v-hy<0 || u+hx>1 || v+hy>1,use=pan || (agree>=6 && border);
            const Vec2 a=use?global:(Vec2){0,0};
            store(o,x,y,a.x,a.y,a.x,a.y);
            continue;
        }
        Slot far={near.v,0.9f};
        for(int j=0;j<4;j++)far=further(far,s[j],near.v);
        Vec2 a=near.v,b=far.v;
        if(pan) {
            if(same(a,b))b=global;
            if(apart(a,global)<=1.5f)a=global;
            if(apart(b,global)<=1.5f)b=global;
        }
        if(apart(b,global)<apart(a,global)) { const Vec2 t=a; a=b; b=t; }
        store(o,x,y,a.x,a.y,b.x,b.y);
    }
}

/* ---- frame_flow ---- */
static Vec2 blend_layer(const float *t[4],const float w[4],Vec2 layer) {
    float x=0,y=0,sum=0;
    for(int i=0;i<4;i++) {
        const Vec2 a={t[i][0],t[i][1]},b={t[i][2],t[i][3]};
        const float da=apart(a,layer),db=apart(b,layer),k=w[i]*fclamp(2-0.5f*fminf(da,db),0,1);
        const Vec2 v=da<=db?a:b;
        x+=k*v.x; y+=k*v.y; sum+=k;
    }
    return sum>1e-4f?(Vec2){x/sum,y/sum}:layer;
}
static void quarter_flow(Motion *m) {
    const Map *L=&m->motion;
    Map *o=&m->flow;
    for(int y=0;y<o->h;y++)for(int x=0;x<o->w;x++) {
        const float gx=((float)x+0.5f)/(float)o->w*(float)L->w-0.5f,gy=((float)y+0.5f)/(float)o->h*(float)L->h-0.5f;
        const float fx=floorf(gx),fy=floorf(gy),tx=gx-fx,ty=gy-fy,w[4]={(1-tx)*(1-ty),tx*(1-ty),(1-tx)*ty,tx*ty};
        const int ix=(int)fx,iy=(int)fy;
        const float *t[4]={fetch(L,ix,iy),fetch(L,ix+1,iy),fetch(L,ix,iy+1),fetch(L,ix+1,iy+1)},*n=t[(ty>=0.5f)*2+(tx>=0.5f)];
        const Vec2 back=blend_layer(t,w,(Vec2){n[0],n[1]});
        Vec2 front=blend_layer(t,w,(Vec2){n[2],n[3]});
        if(apart(front,back)<1) {
            float best=2;
            for(int i=0;i<8;i++) {
                const Vec2 v={t[i>>1][2*(i&1)],t[i>>1][2*(i&1)+1]};
                const float d=apart(v,back);
                if(d>best) { best=d; front=v; }
            }
        }
        if(apart(front,back)<0.5f)front=back;
        store(o,x,y,back.x,back.y,front.x,front.y);
    }
}

/* The whole chain between two 8-bit RGBA pictures. m->last holds the last
 * interval's motion or zero. */
static void estimate(Motion *m,const uint8_t *older,const uint8_t *newer) {
    pyramid(&m->older,older,m->w,m->h);
    pyramid(&m->newer,newer,m->w,m->h);
    search(m);
    refine(m);
    propagate(m,&m->rough,&m->coarse,false);
    objects(m);
    propagate(m,&m->coarse,&m->fine,true);
    filter(m);
    quarter_flow(m);
}
#endif
