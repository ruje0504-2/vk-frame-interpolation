#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#define RGB f16vec3
#else
#define VALUE float
#define RGB vec3
#endif
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the vector field written here
    vec2 extent;   // pixel size of the output stream
    float phase;   // unused here
    float mode;    // 0 quality (3x3 taps), otherwise 5 taps
    float first;   // coarsest pyramid level refined (0 is 1/2, 4 is 1/32)
    float last;    // finest pyramid level refined; 0 adds the full-resolution snap
} cfg;
// Coarse-to-fine refinement, one vector per texel of the target. It runs
// twice per pair: from the 1/32 search to the 1/16 field (level 3 only) and
// from there to the motion grid (levels 2, 1 and 0, then full resolution).
// 1. The coarser vectors of this position and its eight neighbours, the last
//    interval's two vectors and zero compete on the first level, so a good
//    vector spreads into places whose own coarse match failed and a moving
//    edge keeps its vector on both sides.
// 2. The winner descends level by level with a cross search in steps of one
//    texel of displacement (half a texel at each picture, so matching stays
//    centred on the intermediate time) and a parabolic sub-texel fit.
// 3. For the motion grid the same cross search runs once more on the
//    full-resolution colours, then a whole-pixel descent from the vector and
//    from the best starting candidate snaps it when that matches at least as
//    well. A near-exact whole-pixel match also counts as confidence.
// Coordinates and vectors stay in FP32; only sampled values and local costs
// use FP16 in the mixed build.
layout(binding=0) uniform sampler2D previous;     // luma pyramid, 1/2 .. 1/32
layout(binding=1) uniform sampler2D current;
layout(binding=2) uniform sampler2D previous_rgb; // full-resolution history
layout(binding=3) uniform sampler2D current_rgb;
layout(binding=4) uniform sampler2D coarse;       // coarser vector field
layout(binding=5) uniform sampler2D history;      // last interval's two vectors
layout(location=0) out vec4 motion;               // full displacement, distinctness, residual

const VALUE NONE=VALUE(1000.0);
const VALUE OFFSET=VALUE(0.5); // share of the channel-specific mean difference that counts
vec2 p;
bool wide;

bool inside(vec2 a,vec2 texel) {
    return all(greaterThanEqual(a,0.5*texel)) && all(lessThanEqual(a,1.0-0.5*texel));
}
vec3 tap(int i) { // offset and weight
    if(wide)return vec3(i%3-1,i/3-1,1.0);
    return i==0 ? vec3(0,0,2.0) : vec3(vec2((i-1)&1,(i-1)>>1)*2.0-1.0,1.0);
}
// Use constant indices for the two passes over each patch. NVN otherwise
// spills a separate pair of dynamically indexed arrays at every inlined
// cost call. Keep both the tap order and the five-tap fast path.
#define EACH_TAP(F) F(0) F(1) F(2) F(3) F(4) if(wide) { F(5) F(6) F(7) F(8) }

// Weighted zero-mean absolute luma difference at half displacement h
// (normalized), taps one texel apart. Removing the mean difference makes
// fades, flashes and exposure changes cost nothing. Taps reading outside
// either picture are left out; a candidate needs at least half of the weight.
VALUE difference(int level,vec2 h) {
    vec2 texel=1.0/vec2(textureSize(previous,level));
    VALUE d[9], w[9], mean=VALUE(0.0), weight=VALUE(0.0);
#define LUMA_TAP(i) { \
        vec3 t=tap(i); \
        vec2 a=p-h+t.xy*texel, b=p+h+t.xy*texel; \
        w[i]=inside(a,texel) && inside(b,texel) ? VALUE(t.z) : VALUE(0.0); \
        d[i]=w[i]>VALUE(0.0) ? VALUE(textureLod(previous,a,float(level)).r)-VALUE(textureLod(current,b,float(level)).r) : VALUE(0.0); \
        mean+=w[i]*d[i]; \
        weight+=w[i]; \
    }
    EACH_TAP(LUMA_TAP)
#undef LUMA_TAP
    if(weight*VALUE(2.0)<VALUE(wide?9.0:6.0))return NONE;
    mean/=weight;
    VALUE sum=VALUE(0.0);
#define LUMA_RESIDUAL(i) { \
        sum+=w[i]*abs(d[i]-mean); \
    }
    EACH_TAP(LUMA_RESIDUAL)
#undef LUMA_RESIDUAL
    return sum/weight;
}
// The same on the full-resolution colours, one pixel apart.
VALUE colour_difference(vec2 h) {
    vec2 px=1.0/cfg.extent;
    RGB d[9], mean=RGB(0.0);
    VALUE w[9], weight=VALUE(0.0);
#define COLOUR_TAP(i) { \
        vec3 t=tap(i); \
        vec2 a=p-h+t.xy*px, b=p+h+t.xy*px; \
        w[i]=inside(a,px) && inside(b,px) ? VALUE(t.z) : VALUE(0.0); \
        d[i]=w[i]>VALUE(0.0) ? RGB(textureLod(previous_rgb,a,0.0).rgb)-RGB(textureLod(current_rgb,b,0.0).rgb) : RGB(0.0); \
        mean+=w[i]*d[i]; \
        weight+=w[i]; \
    }
    EACH_TAP(COLOUR_TAP)
#undef COLOUR_TAP
    if(weight*VALUE(2.0)<VALUE(wide?9.0:6.0))return NONE;
    mean/=weight;
    VALUE sum=VALUE(0.0);
#define COLOUR_RESIDUAL(i) { \
        RGB e=abs(d[i]-mean); \
        sum+=w[i]*(e.r+e.g+e.b); \
    }
    EACH_TAP(COLOUR_RESIDUAL)
#undef COLOUR_RESIDUAL
    // The part of the mean difference that differs between the channels
    // counts: fades and dithering shift all channels alike, but a moving
    // colour ramp only differs from a still one by such an offset.
    RGB o=abs(mean-RGB((mean.r+mean.g+mean.b)/VALUE(3.0)));
    return sum/weight+OFFSET*(o.r+o.g+o.b);
}
#undef EACH_TAP

// How clearly a match stands out: the relative rise of the cost one texel
// of displacement away. Near 1 for a sharp unique match, near 0 in flat or
// unrelated pictures. Sides outside the picture do not count.
float distinct(VALUE m,VALUE l,VALUE r,VALUE d,VALUE u) {
    float side=1e9;
    if(l<NONE)side=min(side,float(l));
    if(r<NONE)side=min(side,float(r));
    if(d<NONE)side=min(side,float(d));
    if(u<NONE)side=min(side,float(u));
    if(side>=1e9 || m>=NONE)return 0.0;
    return clamp((side-float(m))/(side+0.0004),0.0,1.0);
}
// Level -1 is the full-resolution colour picture.
VALUE cost(int level,vec2 h) { return level<0 ? colour_difference(h) : difference(level,h); }

// Keep a single cost call site for the four neighbours. Direction order
// also defines the tie break in the descent below.
void cross_cost(int level,vec2 h,vec2 step,out VALUE l,out VALUE r,out VALUE d,out VALUE u) {
    for(int axis=0;axis<4;axis++) {
        vec2 offset=axis<2?vec2(step.x,0):vec2(0,step.y);
        VALUE side=cost(level,h+((axis&1)==0?-offset:offset));
        if(axis==0)l=side;
        else if(axis==1)r=side;
        else if(axis==2)d=side;
        else u=side;
    }
}
vec2 median3(vec2 a,vec2 b,vec2 c) { return max(min(a,b),min(max(a,b),c)); }
float vertex(VALUE l,VALUE m,VALUE r) {
    if(max(l,r)>=NONE)return 0.0;
    float den=float(l)+float(r)-2.0*float(m);
    return den>1e-6 ? clamp(0.5*(float(l)-float(r))/den,-0.5,0.5) : 0.0;
}

// Whole-pixel descent on the full-resolution colours from centre: up to four
// moves to a better neighbour. Whole pixels win ties against a fractional
// vector (a ramp or a patch without edges matches equally well at any
// fraction), and among themselves the one nearest the refined vector does.
void descend(vec2 centre,vec2 D,inout VALUE a,inout vec2 snap) {
    vec2 half_scale=0.5/cfg.extent;
    for(int pass=0;pass<4;pass++) {
        for(int i=0;i<9;i++) {
            if(pass>0 && i==4)continue;
            vec2 c=centre+vec2(i%3-1,i/3-1);
            VALUE b=colour_difference(c*half_scale);
            if(b<a || (b==a && (snap!=round(snap) || distance(c,D)<distance(snap,D)))) { a=b; snap=c; }
        }
        if(snap==centre || snap!=round(snap))break;
        centre=snap;
    }
}

void main() {
    wide=cfg.mode<0.5;
    p=gl_FragCoord.xy/cfg.target;
    const int first=int(cfg.first), last=int(cfg.last);
    vec2 half_scale=0.5/cfg.extent; // output pixels of displacement to normalized half displacement

    vec2 candidates[12];
    ivec2 cs=textureSize(coarse,0);
    ivec2 cq=clamp(ivec2(p*vec2(cs)),ivec2(0),cs-1);
    candidates[0]=texelFetch(coarse,cq,0).xy;
    for(int i=0;i<8;i++) {
        ivec2 o=ivec2(i<3?i-1:i==3?-1:i==4?1:i-6,i<3?-1:i<5?0:1);
        candidates[1+i]=texelFetch(coarse,clamp(cq+o,ivec2(0),cs-1),0).xy;
    }
    vec4 previous_vectors=texelFetch(history,ivec2(p*vec2(textureSize(history,0))),0);
    candidates[9]=previous_vectors.xy;
    candidates[10]=previous_vectors.zw;
    candidates[11]=vec2(0);

    // Choose the start on the first level. Near duplicates are skipped. A
    // candidate's cost grows by up to a third with its distance from the
    // median of the nine coarser vectors, so repeating patterns (windows,
    // fences, tiles) do not pull single places onto a wrong period while a
    // clearly better match across a motion edge still wins.
    vec2 prior=median3(median3(candidates[0],candidates[1],candidates[2]),
                       median3(candidates[3],candidates[4],candidates[5]),
                       median3(candidates[6],candidates[7],candidates[8]));
    vec2 cell=cfg.extent/vec2(textureSize(previous,first));
    float near=0.5*max(cell.x,cell.y);
    vec2 h=candidates[0]*half_scale;
    VALUE s=NONE, ranked=NONE;
    for(int i=0;i<12;i++) {
        bool seen=false;
        for(int j=0;j<i;j++)seen=seen || distance(candidates[i],candidates[j])<near;
        if(seen)continue;
        vec2 v=candidates[i]*half_scale;
        VALUE e=difference(first,v);
        VALUE score=e*VALUE(1.0+0.08*min(distance(candidates[i],prior)/max(cell.x,cell.y),4.0));
        if(score<ranked) { ranked=score; s=e; h=v; }
    }

    VALUE l=NONE,r=NONE,d=NONE,u=NONE;
    float coarse_distinct=0.0, fine_distinct=0.0;
    const int finest=last==0?-1:last;
    for(int level=first;level>=finest;level--) {
        vec2 step=0.5/(level<0?cfg.extent:vec2(textureSize(previous,level)));
        if(level<first)s=cost(level,h);
        for(int move=0;move<2;move++) {
            cross_cost(level,h,step,l,r,d,u);
            VALUE m=min(min(l,r),min(d,u));
            if(m<s && move==0) {
                h+=m==l?vec2(-step.x,0):m==r?vec2(step.x,0):m==d?vec2(0,-step.y):vec2(0,step.y);
                s=m;
                continue;
            }
            if(level==first)coarse_distinct=distinct(s,l,r,d,u);
            if(level==max(finest,0))fine_distinct=distinct(s,l,r,d,u);
            h+=vec2(vertex(l,s,r),vertex(d,s,u))*step;
            break;
        }
    }

    // Snap to the best whole pixel of displacement when the full-resolution
    // colours agree at least as well there. Coarse levels of smooth content
    // leave the vector a few pixels off, and next to a moving edge their wide
    // footprint matches neither side, while the colours one pixel apart still
    // find the exact match of the side this tile is on. The search descends
    // from the rounded vector, and again from the best rounded starting
    // candidate (including zero) when that matches better.
    vec2 D=h/half_scale;
    float exact=0.0;
    if(last==0) {
        VALUE a=colour_difference(h);
        vec2 snap=D;
        descend(round(D),D,a,snap);
        // A starting candidate that matches better gets its own descent.
        vec2 from=snap;
        VALUE best=a;
        for(int i=0;i<12;i++) {
            vec2 c=round(candidates[i]);
            bool seen=max(abs(c.x-from.x),abs(c.y-from.y))<=1.0;
            for(int j=0;j<i;j++)seen=seen || round(candidates[j])==c;
            if(seen)continue;
            VALUE b=colour_difference(c*half_scale);
            if(b<best) { best=b; from=c; }
        }
        if(best<a) { a=best; snap=from; descend(from,D,a,snap); }
        D=snap;
        // How clearly a near-exact whole-pixel match (within about 2/255 per
        // channel) stands out one pixel away; unrelated pictures never get there.
        if(D==round(D) && a<=VALUE(0.015)) {
            vec2 one=2.0*half_scale;
            cross_cost(-1,D*half_scale,one,l,r,d,u);
            exact=distinct(a,l,r,d,u);
        }
    }

    // Confidence for the filter pass: the mean distinctness on the first and
    // the last level, so smooth content (clear only at the coarse level) and
    // fine content (clear at both) count while unrelated pictures do not, or
    // a clear whole-pixel match of the full-resolution colours.
    motion=vec4(D,max(0.5*(coarse_distinct+fine_distinct),exact),float(s));
}
