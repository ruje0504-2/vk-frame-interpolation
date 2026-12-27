#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#else
#define VALUE float
#endif
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the motion grid
    vec2 extent;   // pixel size of the output stream
    float phase, mode, first, last; // unused here
} cfg;
// Spatial regularization and layer assignment for one motion tile.
// 1. The confident vectors of the neighbours, of a ring whose radius grows
//    with the local spread of the 1/16 field and of a ring halfway to it are
//    sorted into the tile's own motion and up to three others while they are
//    read, without keeping the list. Under zoom and rotation the own motion
//    changes from tile to tile; it is followed along the slope of the 1/16
//    field, so it is not mistaken for a second layer.
// 2. A confident vector that a neighbour shares is kept. Otherwise the best
//    supported motion around takes its place, and without one the tile gets
//    no motion at all, which the synthesis turns into the real frames (scene
//    cuts, motion beyond the search range).
// 3. The best supported different motion, seen about once or more, is the
//    second layer, so pixels near a moving edge can pick either side.
// 4. Of the two, the vector closer to the dominant (camera) motion is
//    stored first as the background; the other occludes it.
// Vectors stay in FP32; the mixed build uses FP16 for the weights only.
layout(binding=4) uniform sampler2D fine;    // xy, explained share (+1 for an object), cost
layout(binding=5) uniform sampler2D coarse;  // 1/16 vectors
layout(location=0) out vec4 motion;          // background xy, foreground xy, output pixels

const float SAME=1.5, APART=2.5; // output pixels
vec2 own;
vec3 one, two, three; // other motions around: vector and weight
float support;        // weight of the tile's own motion

float confidence(float share) {
    // An object match (frame_objects) is much stronger evidence than a block.
    return share>1.0 ? 2.0*smoothstep(0.3,0.6,share-1.0) : smoothstep(0.3,0.75,share);
}
bool holds(vec3 slot,vec2 v) { return slot.z>0.0 && distance(slot.xy,v)<=SAME; }
// An empty slot takes the vector. A full one loses a third of its weight,
// so a slot opened by an outlier is freed again.
vec3 enter(vec3 slot,vec2 v,float w) { return slot.z<=0.0 ? vec3(v,w) : vec3(slot.xy,slot.z-0.34*w); }
// `grown` is the own motion expected at the voter's place, `range` the
// distance to it that still counts as the same.
void vote(vec2 v,float w,vec2 grown,float range) {
    if(min(distance(v,own),distance(v,grown))<=range)support+=w;
    else if(holds(one,v))one.z+=w;
    else if(holds(two,v))two.z+=w;
    else if(holds(three,v))three.z+=w;
    else if(one.z<=two.z && one.z<=three.z)one=enter(one,v,w);
    else if(two.z<=three.z)two=enter(two,v,w);
    else three=enter(three,v,w);
}
// The better of the best second layer so far and a slot; distance helps a
// little, so the scenery behind two similar motions wins.
vec3 further(vec3 best,vec3 slot,vec2 from) {
    float d=distance(slot.xy,from), w=slot.z*(1.0+0.05*min(d,20.0));
    return d>APART && w>best.z ? vec3(slot.xy,w) : best;
}
vec2 median3(vec2 a,vec2 b,vec2 c) { return max(min(a,b),min(max(a,b),c)); }

void main() {
    ivec2 q=ivec2(gl_FragCoord.xy), size=textureSize(fine,0);
    vec4 here=texelFetch(fine,q,0);
    own=here.xy;

    // Dominant motion: median of nine places spread over the picture. A
    // nearly unanimous translation can bridge holes and is a second
    // candidate where fine detail repeats. Do not extrapolate an arbitrary
    // median into independent motion.
#define SPREAD(x,y) texelFetch(fine,ivec2(vec2(x,y)/6.0*vec2(size)),0)
    // The confidence vote and the camera estimate use the same nine taps.
    vec3 m0=SPREAD(1,1).xyz,m1=SPREAD(3,1).xyz,m2=SPREAD(5,1).xyz;
    vec3 m3=SPREAD(1,3).xyz,m4=SPREAD(3,3).xyz,m5=SPREAD(5,3).xyz;
    vec3 m6=SPREAD(1,5).xyz,m7=SPREAD(3,5).xyz,m8=SPREAD(5,5).xyz;
    vec2 global=median3(median3(m0.xy,m1.xy,m2.xy),median3(m3.xy,m4.xy,m5.xy),median3(m6.xy,m7.xy,m8.xy));
    int agree=0, exact=0;
    float tolerance=max(SAME,0.03*length(global));
#define COUNT(m) agree+=int(distance(m.xy,global)<=tolerance && confidence(m.z)>0.25); \
                 exact+=int(m.xy==global && m.z>=0.5);
    COUNT(m0) COUNT(m1) COUNT(m2) COUNT(m3) COUNT(m4) COUNT(m5) COUNT(m6) COUNT(m7) COUNT(m8)
#undef COUNT
    bool pan=exact>=7 && global!=vec2(0) && all(greaterThanEqual(size,ivec2(3)));

    // The strip only one frame shows is up to half the motion difference
    // wide, plus the tiles whose coarse match straddles the edge.
    ivec2 cs=textureSize(coarse,0), cq=ivec2(gl_FragCoord.xy/cfg.target*vec2(cs));
#define COARSE(x,y) texelFetch(coarse,clamp(cq+ivec2(x,y),ivec2(0),cs-1),0).xy
    vec2 c=COARSE(0,0), l=COARSE(-1,0), r=COARSE(1,0), t=COARSE(0,-1), d=COARSE(0,1);
    float spread=max(max(max(distance(c,own),distance(l,own)),max(distance(r,own),distance(t,own))),
                     max(max(distance(d,own),distance(COARSE(-1,-1),own)),
                         max(distance(COARSE(1,-1),own),max(distance(COARSE(-1,1),own),distance(COARSE(1,1),own)))));
    // Its change per tile, where it is linear and not a step between motions.
    vec2 k=0.5*vec2(cs)/vec2(size), sx=vec2(0), sy=vec2(0);
    if(cq.x>0 && cq.x+1<cs.x && distance(l+r,2.0*c)<=2.5)sx=(r-l)*k.x;
    if(cq.y>0 && cq.y+1<cs.y && distance(t+d,2.0*c)<=2.5)sy=(d-t)*k.y;
    vec2 tile=cfg.extent/vec2(size);
    int radius=int(clamp(floor(0.6*spread/max(tile.x,tile.y)+0.5)+1.0,2.0,8.0)), middle=(radius+1)/2;
    if(middle<2)middle=radius+1;

    one=two=three=vec3(0);
    support=0.0;
    for(int i=0;i<24;i++) {
        int n=(i&7)+int((i&7)>3), away=i<8?1:i<16?radius:middle;
        ivec2 o=(ivec2(n%3,n/3)-1)*away, at=q+o;
        // Never count a clamped copy as another vote.
        if(at!=clamp(at,ivec2(0),size-1))continue;
        vec4 m=texelFetch(fine,at,0);
        float w=confidence(m.z);
        if(w>0.15)vote(m.xy,w,own+float(o.x)*sx+float(o.y)*sy,1.25+0.25*float(away));
    }

    // The first layer: the own vector, or the best supported one around.
    vec3 near=vec3(0,0,1);
    if(confidence(here.z)>0.3 && support+(here.z>1.0?1.0:0.0)>=0.75)near=vec3(own,1e3);
    else {
        if(support>near.z)near=vec3(own,support);
        if(one.z>near.z)near=one;
        if(two.z>near.z)near=two;
        if(three.z>near.z)near=three;
    }
    if(near.z<=1.0) {
        // No match here or around: a cut, motion beyond the search range or
        // a flat area. At the picture border, where one endpoint of a fast
        // pan leaves the frame, borrow a well supported dominant motion.
        vec2 p=gl_FragCoord.xy/cfg.target, h=abs(0.5*global/cfg.extent);
        bool border=any(lessThan(p-h,vec2(0))) || any(greaterThan(p+h,vec2(1)));
        motion=pan || (agree>=6 && border) ? vec4(global,global) : vec4(0);
        return;
    }
    vec3 far=vec3(near.xy,0.9);
    far=further(far,vec3(own,support),near.xy);
    far=further(far,one,near.xy);
    far=further(far,two,near.xy);
    far=further(far,three,near.xy);
    vec2 a=near.xy, b=far.xy;
    if(pan) {
        // With one distinct local layer, keep it alongside the camera pan.
        if(a==b)b=global;
        if(distance(a,global)<=SAME)a=global;
        if(distance(b,global)<=SAME)b=global;
    }
    motion=distance(b,global)<distance(a,global) ? vec4(b,a) : vec4(a,b);
}
