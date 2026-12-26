#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#else
#define VALUE float
#endif
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the 1/32 vector field written here
    vec2 extent;   // pixel size of the output stream
    float phase, mode, first, last; // unused here
} cfg;
// Exhaustive search on the 1/32 luma level, one vector per texel of that
// level. Each candidate is a whole-texel displacement D between the two real
// frames, split evenly: the older picture is sampled at -D/2 and the newer at
// +D/2 with bilinear filtering, so matching is centred on the intermediate
// time and the nearest candidate is never more than a quarter texel off at
// either end. (A whole-texel split would leave up to three quarters of a
// texel at one end, which at this level decorrelates fine detail as much as
// a wrong vector.) Every displacement within +-6 texels (192 output pixels,
// about 15% of a 720p width) is tried on 4x4 texel blocks (128x128 output
// pixels). Costs are normalised by the contrast of both blocks, so odd
// candidates, whose half-texel samples are slightly blurred, gain nothing,
// and dark and bright scenes score alike. The two vectors of the last
// interval are tried as well, so sustained motion beyond the window keeps
// being tracked, and a parabolic fit adds sub-texel precision. The
// refinement passes then work down to the motion grid.
layout(binding=0) uniform sampler2D previous;  // luma, 1/32, single level
layout(binding=1) uniform sampler2D current;
layout(binding=5) uniform sampler2D history;   // last interval: two vectors in output pixels
layout(location=0) out vec4 motion;            // full displacement, distinctness, residual

const VALUE NONE=VALUE(1000.0);
vec2 texel;

bool inside(vec2 at) {
    return all(greaterThanEqual(at,0.5*texel)) && all(lessThanEqual(at,1.0-0.5*texel));
}
// Zero-mean absolute difference over a 4x4 block, relative to the mean
// absolute deviation of the two blocks. Removing the mean difference makes
// fades, flashes and exposure changes cost nothing. Samples that leave the
// picture are left out; a candidate needs at least half of the block.
VALUE difference(vec2 c,vec2 D) {
    VALUE a[16], b[16];
    bool valid[16];
    VALUE ma=VALUE(0.0), mb=VALUE(0.0);
    int count=0;
    vec2 half_d=0.5*D;
    for(int i=0;i<16;i++) {
        vec2 o=vec2(i&3,i>>2)-1.5;
        vec2 p=c+(o-half_d)*texel, q=c+(o+half_d)*texel;
        valid[i]=inside(p) && inside(q);
        a[i]=valid[i] ? VALUE(textureLod(previous,p,0.0).r) : VALUE(0.0);
        b[i]=valid[i] ? VALUE(textureLod(current,q,0.0).r) : VALUE(0.0);
        ma+=a[i]; mb+=b[i];
        count+=int(valid[i]);
    }
    if(count<8)return NONE;
    VALUE n=VALUE(1.0)/VALUE(count);
    ma*=n; mb*=n;
    VALUE sum=VALUE(0.0), spread=VALUE(0.0);
    for(int i=0;i<16;i++)
        if(valid[i]) {
            VALUE x=a[i]-ma, y=b[i]-mb;
            sum+=abs(x-y);
            spread+=abs(x)+abs(y);
        }
    // The floor keeps flat blocks (about 1/255 of deviation) from looking
    // distinct through noise alone.
    return sum/(VALUE(0.5)*spread+VALUE(0.004*float(count)));
}
float vertex(VALUE l,VALUE m,VALUE r) {
    if(max(l,r)>=NONE)return 0.0;
    float den=float(l)+float(r)-2.0*float(m);
    return den>1e-6 ? clamp(0.5*(float(l)-float(r))/den,-0.5,0.5) : 0.0;
}

// How clearly the match stands out: the relative rise of the cost one
// texel away. Near 1 for a sharp unique match, near 0 in flat or
// unrelated pictures. Sides outside the picture do not count.
float distinct(VALUE m,VALUE l,VALUE r,VALUE d,VALUE u) {
    float side=1e9;
    if(l<NONE)side=min(side,float(l));
    if(r<NONE)side=min(side,float(r));
    if(d<NONE)side=min(side,float(d));
    if(u<NONE)side=min(side,float(u));
    if(side>=1e9 || m>=NONE)return 0.0;
    return clamp((side-float(m))/(side+0.02),0.0,1.0);
}

vec2 best;
VALUE score, lambda;
void try_vector(vec2 v,vec2 c) {
    VALUE e=difference(c,v);
    if(e>=NONE)return;
    e+=lambda*VALUE(length(v));
    if(e<score) { score=e; best=v; }
}

void main() {
    texel=1.0/vec2(textureSize(previous,0));
    // The block is centred on the corner after this texel.
    vec2 c=(floor(gl_FragCoord.xy)+1.0)*texel;
    vec2 scale=cfg.extent*texel; // output pixels per texel

    // A small preference for short vectors; costs are already relative.
    lambda=VALUE(0.004);

    best=vec2(0);
    score=difference(c,best);
    vec4 last=texelFetch(history,ivec2(gl_FragCoord.xy/cfg.target*vec2(textureSize(history,0))),0);
    try_vector(round(last.xy/scale),c);
    try_vector(round(last.zw/scale),c);
    for(int y=-6;y<=6;y++)
        for(int x=-6;x<=6;x++)
            if(x!=0 || y!=0)try_vector(vec2(x,y),c);
    // Include small axial pans that would otherwise fall exactly between
    // whole texels and lose to a distant copy of a repeating pattern.
    for(int i=0;i<4;i++) {
        float delta=(i&1)==0 ? 0.5 : -0.5;
        try_vector(i<2 ? vec2(delta,0) : vec2(0,delta),c);
    }
    VALUE m=difference(c,best);
    VALUE l=difference(c,best-vec2(1,0)), r=difference(c,best+vec2(1,0));
    VALUE d=difference(c,best-vec2(0,1)), u=difference(c,best+vec2(0,1));
    vec2 sub=vec2(vertex(l,m,r),vertex(d,m,u));
    motion=vec4((best+sub)*scale,distinct(m,l,r,d,u),float(m));
}
