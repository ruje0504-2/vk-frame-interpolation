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
// 1. A confidence-weighted vector median of the 3x3 neighbourhood removes
//    outliers without averaging across motion boundaries.
// 2. Tiles without enough confident support get no motion at all, which
//    the synthesis pass turns into the plain real-frame fallback (scene cuts,
//    motion beyond the search range), unless two supported motions meet
//    there: then the tile is a strip only one frame shows and keeps both.
// 3. The most different confident vector nearby, seen at least twice and
//    searched over a radius that grows with the local spread of the 1/16
//    field, is kept as the second layer, so pixels near a moving edge can
//    pick either side.
// 4. Of the two, the vector closer to the dominant (camera) motion is
//    stored first as the background; the other occludes it.
// Vectors stay in FP32; the mixed build uses FP16 for the weights only.
layout(binding=4) uniform sampler2D fine;    // refined vectors: xy, distinctness, residual
layout(binding=5) uniform sampler2D coarse;  // 1/16 vectors: xy, distinctness, residual
layout(location=0) out vec4 motion;          // background xy, foreground xy, output pixels

VALUE confidence(vec4 m) { return VALUE(smoothstep(0.1,0.35,m.z)); }
float median3(float a,float b,float c) { return max(min(a,b),min(max(a,b),c)); }
float median9(float v[9]) {
    // Median of medians is exact enough for a dominant-motion estimate.
    return median3(median3(v[0],v[1],v[2]),median3(v[3],v[4],v[5]),median3(v[6],v[7],v[8]));
}

void main() {
    ivec2 q=ivec2(gl_FragCoord.xy), size=textureSize(fine,0);
    // Clamp addresses, but never count a clamped copy as another vote.
    vec2 v[9];
    VALUE c[9];
    for(int i=0;i<9;i++) {
        ivec2 pos=q+ivec2(i%3-1,i/3-1);
        ivec2 bounded=clamp(pos,ivec2(0),size-1);
        vec4 m=texelFetch(fine,bounded,0);
        v[i]=m.xy;
        c[i]=pos==bounded ? confidence(m)*VALUE(i==4?2.0:1.0) : VALUE(0.0);
    }
    int pick=4;
    float lowest=1e30;
    for(int k=0;k<9;k++) {
        if(c[k]<=VALUE(0.0))continue;
        float total=0.0;
        for(int j=0;j<9;j++)total+=float(c[j])*distance(v[k],v[j]);
        if(total<lowest) { lowest=total; pick=k; }
    }
    vec2 own=v[pick];
    // Support counts the centre once: a lone tile, however confident, is
    // not enough without a neighbour that agrees.
    VALUE support=VALUE(0.0);
    for(int j=0;j<9;j++)
        if(distance(v[j],own)<=max(1.0,0.1*length(own)))support+=c[j]*VALUE(j==4?0.5:1.0);

    // Dominant motion: median of the refined field at nine fixed points,
    // kept only when most of them agree and match well.
    ivec2 cs=textureSize(coarse,0);
    float gx[9], gy[9];
    vec4 gm[9];
    for(int i=0;i<9;i++) {
        gm[i]=texelFetch(fine,ivec2(vec2(i%3*2+1,i/3*2+1)/6.0*vec2(size)),0);
        gx[i]=gm[i].x;
        gy[i]=gm[i].y;
    }
    vec2 global=vec2(median9(gx),median9(gy));
    // A nearly unanimous, high-confidence translation provides a second
    // candidate where fine detail repeats or the local search has a hole.
    // Do not extrapolate an arbitrary median into independent motion.
    int agree=0, exact=0;
    for(int i=0;i<9;i++) {
        agree+=int(distance(gm[i].xy,global)<=max(1.5,0.03*length(global)) && confidence(gm[i])>VALUE(0.25));
        exact+=int(gm[i].xy==global && gm[i].z>=0.5);
    }
    bool pan=exact>=7 && global!=vec2(0) && all(greaterThanEqual(size,ivec2(3)));
    vec2 p=gl_FragCoord.xy/cfg.target;
    // Candidate layers: the direct neighbours and a ring whose radius
    // follows the 1/16 spread around this tile. Smooth surfaces match with
    // little distinctness, so a modest confidence is enough here; being seen
    // twice keeps outliers out.
    ivec2 cq=clamp(ivec2(p*vec2(cs)),ivec2(0),cs-1);
    float spread=0.0;
    for(int i=0;i<9;i++)
        spread=max(spread,distance(texelFetch(coarse,clamp(cq+ivec2(i%3-1,i/3-1),ivec2(0),cs-1),0).xy,own));
    vec2 tile=cfg.extent/vec2(size);
    // The strip only one frame shows is up to half the motion difference
    // wide, plus the tiles whose coarse match straddles the edge.
    int radius=int(clamp(round(0.6*spread/max(tile.x,tile.y))+1.0,2.0,8.0));
    // A candidate must be seen at least twice, so a lone outlier is never a
    // layer. Tiles without their own match only take clearly matched ones.
    bool alone=support<VALUE(1.5);
    VALUE least=alone ? VALUE(0.3) : VALUE(0.15);
    vec2 seen[16];
    // One bit per candidate. Only the winner needs a vote count after
    // the inner loop. Strict comparison preserves the first equal winner.
    uint usable=0u;
    for(int i=0;i<8;i++) {
        int k=i<4?i:i+1;
        seen[i]=v[k];
        if(c[k]>=least)usable|=1u<<i;
        ivec2 pos=q+ivec2(k%3-1,k/3-1)*radius;
        ivec2 bounded=clamp(pos,ivec2(0),size-1);
        vec4 m=texelFetch(fine,bounded,0);
        seen[8+i]=m.xy;
        if(pos==bounded && confidence(m)>=least)usable|=1u<<(8+i);
    }
    uint supported=0u;
    int best=-1, most=0;
    for(int i=0;i<16;i++) {
        if((usable & (1u<<i))==0u)continue;
        int count=0;
        for(int j=0;j<16;j++)
            count+=int(j!=i && (usable & (1u<<j))!=0u && distance(seen[j],seen[i])<=1.5);
        if(count>0)supported|=1u<<i;
        if(count>most) { most=count; best=i; }
    }

    if(alone) {
        // No local match: a cut, motion beyond the search range, or a strip
        // that only one frame shows next to a moving edge. In the last case
        // the neighbours hold two well supported motions, and the synthesis
        // pass uses them for one-sided reads; take the most common one first.
        bool pair=false;
        if(best>=0) {
            own=seen[best];
            for(int i=0;i<16;i++)pair=pair || ((supported & (1u<<i))!=0u && distance(seen[i],own)>1.0);
        }
        if(!pair) {
            // A reliable pan can bridge a low-contrast hole anywhere.
            // At the picture border, where one endpoint of a fast pan leaves
            // the frame, borrow a well supported dominant motion.
            vec2 h=0.5*global/cfg.extent;
            bool border=any(lessThan(min(p-h,p+h),vec2(0))) || any(greaterThan(max(p-h,p+h),vec2(1)));
            motion=pan || (agree>=6 && border) ? vec4(global,global) : vec4(0);
            return;
        }
    }

    // Second layer: the most different candidate.
    vec2 other=own;
    float far=1.0;
    for(int i=0;i<16;i++) {
        float d=distance(seen[i],own);
        if((supported & (1u<<i))!=0u && d>far) { far=d; other=seen[i]; }
    }
    if(pan) {
        // Snap only within the same layer tolerance as the ring above.
        // With one distinct local layer, keep it alongside the camera pan.
        if(own==other)other=global;
        if(distance(own,global)<=1.5)own=global;
        if(distance(other,global)<=1.5)other=global;
    }
    bool swap=distance(other,global)<distance(own,global);
    motion=swap ? vec4(other,own) : vec4(own,other);
}
