#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#define VALUE4 f16vec4
#else
#define VALUE float
#define VALUE4 vec4
#endif
#ifdef VKFI_FILTER_CONTROL
#extension GL_GOOGLE_include_directive : require
#include "test_filter.glsl"
#endif
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the 1/32 vector field written here
    vec2 extent;   // pixel size of the output stream
    float phase, mode, first, last; // unused here
} cfg;
// Wide search on the 1/32 luma level, one vector per texel of that level.
// Each candidate is a displacement D between the two real frames, split
// evenly: the older picture is read at -D/2 and the newer at +D/2, so
// matching is centred on the intermediate time. 4x4 texel blocks (128x128
// output pixels) are compared after removing their means and relative to
// their contrast, so fades cost nothing and dark and bright scenes score
// alike.
// The window is +-6 texels per axis (192 output pixels, about 15% of a 720p
// width). A block spans four texels and the level is band limited, so the
// cost changes slowly between neighbouring displacements: every second
// displacement of the window is tried first, then all neighbours of the
// best. The two vectors of the last interval start their own descent, so
// sustained motion beyond the window keeps being tracked. Half-texel axial
// steps and a parabola add sub-texel precision.
// Nothing here is an array: a block is eight packed reads (frame_pyramid)
// that stay in registers.
layout(binding=0) uniform sampler2D previous;  // packed luma, 1/4 .. 1/32
layout(binding=1) uniform sampler2D current;
layout(binding=5) uniform sampler2D history;   // last interval: two vectors in output pixels
layout(location=0) out vec4 motion;            // full displacement, 0, cost

const float LOD=3.0; // 1/32
const VALUE NONE=VALUE(1000.0);
const VALUE4 ONE=VALUE4(1.0);
const vec4 TAPS=vec4(-1.5,-0.5,0.5,1.5);
vec2 centre, size;   // block centre and level size in texels
VALUE offset;        // difference of the block means of the last cost

// Weights of the four taps along one axis: a tap counts while it lies
// inside both pictures.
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
VALUE4 inside(float c,float h,float n) {
    vec4 low=c-abs(h)+TAPS, high=c+abs(h)+TAPS;
    return VALUE4(greaterThan(low,vec4(0.499)))*VALUE4(lessThan(high,vec4(n-0.499)));
}
// Zero-mean absolute difference of the 4x4 block at displacement D (texels),
// relative to the mean absolute deviation of both blocks. At least half of
// the block has to be inside.
VALUE cost(vec2 D) {
    vec2 h=0.5*D;
    VALUE4 mx=inside(centre.x,h.x,size.x), my=inside(centre.y,h.y,size.y);
    VALUE n=dot(mx,ONE)*dot(my,ONE);
    if(n<VALUE(7.5))return NONE;
    vec2 a=(centre-h-1.5)/size, b=(centre+h-1.5)/size, two=2.0/size;
    VALUE4 A0=VALUE4(textureLod(previous,a,LOD)), A1=VALUE4(textureLod(previous,a+vec2(two.x,0.0),LOD));
    VALUE4 A2=VALUE4(textureLod(previous,a+vec2(0.0,two.y),LOD)), A3=VALUE4(textureLod(previous,a+two,LOD));
    VALUE4 B0=VALUE4(textureLod(current,b,LOD)), B1=VALUE4(textureLod(current,b+vec2(two.x,0.0),LOD));
    VALUE4 B2=VALUE4(textureLod(current,b+vec2(0.0,two.y),LOD)), B3=VALUE4(textureLod(current,b+two,LOD));
    if(any(lessThan(centre-abs(h),vec2(2.0)))) {
        clampFirst(centre-h-1.5,A0,A1,A2);
        clampFirst(centre+h-1.5,B0,B1,B2);
    }
    VALUE4 w0=mx.xyxy*my.xxyy, w1=mx.zwzw*my.xxyy, w2=mx.xyxy*my.zzww, w3=mx.zwzw*my.zzww;
    VALUE r=VALUE(1.0)/n;
    VALUE ma=(dot(w0,A0)+dot(w1,A1)+dot(w2,A2)+dot(w3,A3))*r;
    VALUE mb=(dot(w0,B0)+dot(w1,B1)+dot(w2,B2)+dot(w3,B3))*r;
    offset=abs(ma-mb);
    A0=(A0-ma)*w0; A1=(A1-ma)*w1; A2=(A2-ma)*w2; A3=(A3-ma)*w3;
    B0=(B0-mb)*w0; B1=(B1-mb)*w1; B2=(B2-mb)*w2; B3=(B3-mb)*w3;
    VALUE sum=dot(abs(A0-B0)+abs(A1-B1)+abs(A2-B2)+abs(A3-B3),ONE);
    VALUE spread=dot(abs(A0)+abs(A1)+abs(A2)+abs(A3)+abs(B0)+abs(B1)+abs(B2)+abs(B3),ONE);
    // The floor keeps flat blocks (about 1/255 of deviation) from looking
    // distinct through noise alone.
    return sum/(VALUE(0.5)*spread+VALUE(0.004)*n);
}
float vertex(VALUE l,VALUE m,VALUE r) {
    if(max(l,r)>=NONE)return 0.0;
    float den=float(l)+float(r)-2.0*float(m);
    return den>1e-6 ? clamp(0.5*(float(l)-float(r))/den,-0.5,0.5) : 0.0;
}

void main() {
    size=vec2(textureSize(previous,int(LOD)));
    // The block is centred on the corner after this texel.
    centre=floor(gl_FragCoord.xy)+1.0;
    vec2 scale=cfg.extent/size; // output pixels per texel
    vec4 last=texelFetch(history,ivec2(gl_FragCoord.xy/cfg.target*vec2(textureSize(history,0))),0);

    // 0 to 2: zero and the last vectors. 3 to 51: every second displacement.
    // 52 to 67: the neighbours of the best of either group. 68 to 71: small
    // axial pans that would otherwise fall exactly between whole texels and
    // lose to a distant copy of a repeating pattern.
    vec2 best=vec2(0), start=vec2(0), grid=vec2(0);
    VALUE score=NONE, grid_score=NONE;
    for(int i=0;i<72;i++) {
        vec2 v=vec2(0);
        if(i<3) {
            if(i>0)v=floor((i==1?last.xy:last.zw)/scale+0.5);
            if(i>0 && v==vec2(0))continue;
        } else if(i<52) {
            if(i==3)start=best;
            int k=i-3;
            v=vec2(k%7,k/7)*2.0-6.0;
        } else if(i<68) {
            if(i>=60 && start==grid)continue;
            int k=(i-52)&7;
            k+=int(k>3);
            v=(i<60?grid:start)+vec2(k%3,k/3)-1.0;
        } else {
            float s=(i&1)==0?0.5:-0.5;
            v=i<70?vec2(s,0.0):vec2(0.0,s);
        }
        VALUE e=cost(v);
        if(e>=NONE)continue;
        // A small preference for short vectors and for equal brightness;
        // costs are already relative.
        e+=VALUE(0.004*length(v))+offset;
        if(e<score) { score=e; best=v; }
        if(i>2 && i<52 && e<grid_score) { grid_score=e; grid=v; }
    }
    VALUE m=NONE, l=NONE, r=NONE, d=NONE, u=NONE;
    for(int i=0;i<5;i++) {
        VALUE e=cost(best+vec2(i==1?-1:i==2?1:0,i==3?-1:i==4?1:0));
        if(i==0)m=e; else if(i==1)l=e; else if(i==2)r=e; else if(i==3)d=e; else u=e;
    }
    motion=vec4((best+vec2(vertex(l,m,r),vertex(d,m,u)))*scale,0.0,float(m));
}
