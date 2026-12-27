#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#define VALUE3 f16vec3
#define VALUE4 f16vec4
#else
#define VALUE float
#define VALUE3 vec3
#define VALUE4 vec4
#endif
#ifdef VKFI_FILTER_CONTROL
#extension GL_GOOGLE_include_directive : require
#include "test_filter.glsl"
#endif
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the 1/16 vector field written here
    vec2 extent;   // pixel size of the output stream
    float phase, mode, first, last; // unused here
} cfg;
// Coarse-to-fine refinement on the packed luma levels, one vector per 16x16
// output pixels.
// 1. The 1/32 vectors of this position and its eight neighbours, the last
//    interval's two vectors, zero and twelve vectors spread over the whole
//    picture compete on 4x4 blocks of the 1/16 level, so a good vector
//    reaches places whose own coarse match failed. A candidate pays a little
//    for its distance from the median of the nine nearest vectors, so
//    repeating patterns do not pull single places onto a wrong period.
// 2. The winner descends through the 1/16, 1/8 and 1/4 levels. On each one
//    the least-squares displacement of the block (a Gauss-Newton step from
//    the gradients of both pictures) is taken up to twice, and kept only
//    when it lowers the cost. One step finds the sub-texel minimum that a
//    cross search needs five or more block costs for.
// Matching is centred on the intermediate time: the older picture is read at
// -D/2 and the newer at +D/2. Vectors, coordinates and the least-squares sums
// stay in FP32; the mixed build uses FP16 for samples and costs. A block is
// eight packed reads that stay in registers; there are no arrays.
layout(binding=0) uniform sampler2D previous;  // packed luma, 1/4 .. 1/32
layout(binding=1) uniform sampler2D current;
layout(binding=4) uniform sampler2D coarse;    // 1/32 vectors
layout(binding=5) uniform sampler2D history;   // last interval's two vectors
layout(location=0) out vec4 motion;            // full displacement, explained share, cost

const VALUE NONE=VALUE(1000.0);
const VALUE4 ONE=VALUE4(1.0);
const vec4 TAPS=vec4(-1.5,-0.5,0.5,1.5);
vec2 p;                             // centre of the block, normalized
VALUE4 A0,A1,A2,A3,B0,B1,B2,B3;     // the last block without its means, in quads
VALUE4 mx,my;                       // its valid taps per axis
VALUE offset,share;                 // difference of its means; contrast it explains
// Least-squares sums over the nine cells between the taps.
float n; vec3 mean; vec3 square; vec2 slope;

// A negative first tap can still have a valid neighbour in the
// packed read. Restore its weight without fetching another texel.
void clampFirst(vec2 at,inout VALUE4 a,inout VALUE4 right,inout VALUE4 below) {
    if(at.x<0.5) {
        VALUE t=VALUE(max(at.x+0.5,0.0));
        a.yw=mix(a.xz,a.yw,t);
        below.yw=mix(below.xz,below.yw,t);
    }
    if(at.y<0.5) {
        VALUE t=VALUE(max(at.y+0.5,0.0));
        a.zw=mix(a.xy,a.zw,t);
        right.zw=mix(right.xy,right.zw,t);
    }
}
VALUE4 inside(float c,float h,float size) {
    vec4 low=c-abs(h)+TAPS, high=c+abs(h)+TAPS;
    return VALUE4(greaterThan(low,vec4(0.499)))*VALUE4(lessThan(high,vec4(size-0.499)));
}
// Zero-mean absolute difference of the 4x4 block at displacement D (output
// pixels), relative to the mean absolute deviation of both blocks. At least
// half of the block has to be inside.
VALUE cost(int lod,vec2 D) {
    vec2 size=vec2(textureSize(previous,lod)), centre=p*size, h=0.5*D/cfg.extent*size;
    mx=inside(centre.x,h.x,size.x);
    my=inside(centre.y,h.y,size.y);
    VALUE count=dot(mx,ONE)*dot(my,ONE);
    if(count<VALUE(7.5))return NONE;
    vec2 a=(centre-h-1.5)/size, b=(centre+h-1.5)/size, two=2.0/size;
    float level=float(lod);
    A0=VALUE4(textureLod(previous,a,level)); A1=VALUE4(textureLod(previous,a+vec2(two.x,0.0),level));
    A2=VALUE4(textureLod(previous,a+vec2(0.0,two.y),level)); A3=VALUE4(textureLod(previous,a+two,level));
    B0=VALUE4(textureLod(current,b,level)); B1=VALUE4(textureLod(current,b+vec2(two.x,0.0),level));
    B2=VALUE4(textureLod(current,b+vec2(0.0,two.y),level)); B3=VALUE4(textureLod(current,b+two,level));
    if(any(lessThan(centre-abs(h),vec2(2.0)))) {
        clampFirst(centre-h-1.5,A0,A1,A2);
        clampFirst(centre+h-1.5,B0,B1,B2);
    }
    VALUE4 w0=mx.xyxy*my.xxyy, w1=mx.zwzw*my.xxyy, w2=mx.xyxy*my.zzww, w3=mx.zwzw*my.zzww;
    VALUE r=VALUE(1.0)/count;
    VALUE ma=(dot(w0,A0)+dot(w1,A1)+dot(w2,A2)+dot(w3,A3))*r;
    VALUE mb=(dot(w0,B0)+dot(w1,B1)+dot(w2,B2)+dot(w3,B3))*r;
    offset=abs(ma-mb);
    A0=(A0-ma)*w0; A1=(A1-ma)*w1; A2=(A2-ma)*w2; A3=(A3-ma)*w3;
    B0=(B0-mb)*w0; B1=(B1-mb)*w1; B2=(B2-mb)*w2; B3=(B3-mb)*w3;
    VALUE sum=dot(abs(A0-B0)+abs(A1-B1)+abs(A2-B2)+abs(A3-B3),ONE);
    VALUE spread=VALUE(0.5)*dot(abs(A0)+abs(A1)+abs(A2)+abs(A3)+abs(B0)+abs(B1)+abs(B2)+abs(B3),ONE);
    // The floor keeps flat blocks (about 1/255 of deviation) from looking
    // distinct through noise alone.
    r=VALUE(1.0)/(spread+VALUE(0.004)*count);
    share=max(spread-sum,VALUE(0.0))*r;
    return sum*r;
}
// Three cells between two rows of taps: gradients of the mean picture and
// the difference of the two.
void cells(VALUE4 a0,VALUE4 a1,VALUE4 b0,VALUE4 b1,VALUE rows) {
    VALUE4 upper=a0+b0, lower=a1+b1, both=upper+lower, down=lower-upper, change=b0-a0+b1-a1;
    vec3 w=vec3(mx.xyz*mx.yzw*rows);
    vec3 gx=vec3(both.yzw-both.xyz)*0.25, gy=vec3(down.xyz+down.yzw)*0.25, d=vec3(change.xyz+change.yzw)*0.25;
    vec3 wx=w*gx, wy=w*gy;
    n+=dot(w,vec3(1.0));
    mean+=vec3(dot(wx,vec3(1.0)),dot(wy,vec3(1.0)),dot(w,d));
    square+=vec3(dot(wx,gx),dot(wx,gy),dot(wy,gy));
    slope+=vec2(dot(wx,d),dot(wy,d));
}
// Displacement change, in taps, that explains the difference of the last
// block after removing its mean, at most one tap per axis.
vec2 solve() {
    n=0.0; mean=vec3(0); square=vec3(0); slope=vec2(0);
    VALUE4 a1=VALUE4(A0.zw,A1.zw), b1=VALUE4(B0.zw,B1.zw), a2=VALUE4(A2.xy,A3.xy), b2=VALUE4(B2.xy,B3.xy);
    cells(VALUE4(A0.xy,A1.xy),a1,VALUE4(B0.xy,B1.xy),b1,my.x*my.y);
    cells(a1,a2,b1,b2,my.y*my.z);
    cells(a2,VALUE4(A2.zw,A3.zw),b2,VALUE4(B2.zw,B3.zw),my.z*my.w);
    if(n<3.5)return vec2(0);
    float r=1.0/n;
    mean*=r;
    vec3 s=square*r-vec3(mean.x*mean.x,mean.x*mean.y,mean.y*mean.y);
    vec2 q=slope*r-mean.xy*mean.z;
    float e=0.02*(s.x+s.z)+4e-6;
    s.xz+=e;
    return clamp(vec2(s.y*q.y-s.z*q.x,s.y*q.x-s.x*q.y)/(s.x*s.z-s.y*s.y),-1.0,1.0);
}
vec2 median3(vec2 a,vec2 b,vec2 c) { return max(min(a,b),min(max(a,b),c)); }

void main() {
    p=gl_FragCoord.xy/cfg.target;
    ivec2 cs=textureSize(coarse,0), q=ivec2(p*vec2(cs));
#define NEAR(x,y) texelFetch(coarse,clamp(q+ivec2(x,y),ivec2(0),cs-1),0).xy
    vec2 prior=median3(median3(NEAR(-1,-1),NEAR(0,-1),NEAR(1,-1)),
                       median3(NEAR(-1,0),NEAR(0,0),NEAR(1,0)),
                       median3(NEAR(-1,1),NEAR(0,1),NEAR(1,1)));
    vec4 last=texelFetch(history,ivec2(p*vec2(textureSize(history,0))),0);
    vec2 D=vec2(0);
    VALUE best=NONE;
    for(int i=0;i<24;i++) {
        vec2 v=vec2(0);
        if(i<9)v=NEAR(i%3-1,i/3-1);
        else if(i<11)v=i==9?last.xy:last.zw;
        else if(i>11)v=texelFetch(coarse,ivec2((vec2(i&3,(i>>2)-3)+0.5)*vec2(0.25,1.0/3.0)*vec2(cs)),0).xy;
        VALUE e=cost(2,v);
        if(e>=NONE)continue;
        // Equal costs go to the candidate that keeps the brightness.
        e+=VALUE(0.06*min(distance(v,prior)*0.0625,4.0))+offset;
        if(e<best) { best=e; D=v; }
    }
    // Three visits per level: the vector from above, then two steps.
    vec2 move=vec2(0);
    VALUE e=NONE, kept=VALUE(0.0);
    bool go=false;
    for(int i=0;i<9;i++) {
        int lod=i<3?2:i<6?1:0;
        bool fresh=i==0 || i==3 || i==6;
        if(!fresh && !go)continue;
        vec2 v=fresh?D:D+move;
        VALUE c=cost(lod,v);
        go=c<NONE && (fresh || c<e);
        if(fresh) { e=c; kept=VALUE(0.0); }
        if(!go)continue;
        D=v; e=c; kept=share;
        // The next level starts from D and discards the last step.
        if(i%3!=2)move=solve()*cfg.extent/vec2(textureSize(previous,lod));
    }
    motion=vec4(D,float(kept),float(min(e,VALUE(4.0))));
}
