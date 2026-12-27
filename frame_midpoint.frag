#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#define VALUE2 f16vec2
#define VALUE4 f16vec4
#define RGB f16vec3
// Half precision holds an 8-bit channel to within 2^-11 in any rounding
// mode. A two-step difference (2/255) then reads as at most 0.0089 and
// three steps as at least 0.0107. Split them at 2.5/255 so the same pixels
// pass through as with the FP32 comparison.
#define STILL float16_t(0.0098)
#else
#define VALUE float
#define VALUE2 vec2
#define VALUE4 vec4
#define RGB vec3
#define STILL VALUE(0.008)
#endif
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the output
    vec2 extent;   // the same
    float phase;   // time of the image being built, between the two real frames
    float mode;    // unused here
    float first;   // 1 for sRGB input and output
    float last;    // unused here
} cfg;
// Builds one intermediate image at full resolution. Each place has a
// background and a foreground vector (equal away from motion edges).
// 1. Unchanged pixels (overlays, still areas) are the newer frame, byte for
//    byte.
// 2. Where there is one motion, its two samples are blended. If they
//    disagree, the network state says how far to fall back to the nearer
//    real frame, because nothing matches here or the scene was cut.
// 3. Where there are two, the last stage of the network (tools/network.h)
//    decides from its state and the pixel's own colours: which layer is on
//    top, whether a layer's surface is hidden in one of the real frames, and
//    whether neither explains the pixel.
//    A sample outside the picture never counts while its partner is inside.
// 4. Reading between pixels blurs, so the detail a Catmull-Rom kernel would
//    keep is added back from the sample that counts most, scaled by the
//    network. On whole-pixel motion it is zero and is not read.
layout(binding=2) uniform sampler2D previous;
layout(binding=3) uniform sampler2D current;
layout(binding=4) uniform sampler2D flow;   // background xy, foreground xy
layout(binding=5) uniform sampler2D state;  // network state at 1/4 resolution
layout(location=0) out vec4 colour;

VALUE error(RGB a,RGB b) {
    a=abs(a-b);
    return max(a.r,max(a.g,a.b));
}
// Conditions on single comparisons are written as vector tests and mix():
// && and ?: would become branches, which cost more than what they skip.
bool inside(vec2 p) {
    vec2 h=0.5*cfg.extent;
    return all(lessThanEqual(abs(p-h),h));
}
VALUE4 leaky(VALUE4 v) { return max(v,VALUE(0.1)*v); }
// How clearly each of a layer's two samples is hidden behind the other layer:
// they differ, and the other layer explains this one but not its partner.
VALUE2 covered(VALUE differ,VALUE2 own) { return max(min(VALUE2(differ),own.yx)-own,VALUE2(-0.5)); }
#define OLDER(p) RGB(textureLod(previous,(p)*texel,0.0).rgb)
#define NEWER(p) RGB(textureLod(current,(p)*texel,0.0).rgb)
// Weight of the newer sample: the phase, leant towards one side by t. A
// sample outside the picture does not count while the other is inside.
VALUE lean(VALUE t,bool older,bool newer) {
    const VALUE none=VALUE(0.0), all_=VALUE(1.0);
    VALUE f=VALUE(cfg.phase), w=f+t*mix(f,all_-f,t>none);
    return mix(w,mix(all_,none,older),older!=newer);
}
// texelFetch returns linear values for sRGB views. The drift threshold
// is defined in the original 8-bit codes, not in linear luminance.
vec3 srgbCode(vec3 x) {
    vec3 encoded=mix(1.055*pow(x,vec3(1.0/2.4))-0.055,12.92*x,lessThanEqual(x,vec3(0.0031308)));
    return round(255.0*encoded);
}

void main() {
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    vec4 newer=texelFetch(current,pixel,0), older=texelFetch(previous,pixel,0);
    VALUE change=error(RGB(older.rgb),RGB(newer.rgb));
    bool still=change<=STILL;
    if(cfg.first>0.5)
        still=all(lessThanEqual(abs(srgbCode(newer.rgb)-srgbCode(older.rgb)),vec3(2.0)));
    if(still) {
        colour=newer;
        return;
    }

    vec2 p=gl_FragCoord.xy, texel=1.0/cfg.extent;
    vec4 v=texelFetch(flow,ivec2(p*texel*vec2(textureSize(flow,0))),0);
    VALUE4 s=VALUE4(textureLod(state,p*texel,0.0));
    float f=cfg.phase, g=1.0-f;
    vec2 pa=p-f*v.xy, pb=p+g*v.xy;
    bool ina=inside(pa), inb=inside(pb);
    RGB a=OLDER(pa), b=NEWER(pb);

    const VALUE none=VALUE(0.0), all_=VALUE(1.0);
    VALUE back=lean(none,ina,inb), r0=error(a,b);
    VALUE fallback=mix(none,clamp(s.w,none,all_),any(bvec3(r0>VALUE(0.02),!ina,!inb))), share=all_;
    RGB warped=mix(a,b,back);
    // The sample that gives the detail: its picture, place and colour.
    bool old=back<VALUE(0.5);
    vec2 at=mix(pb,pa,bvec2(old));
    RGB here=mix(b,a,bvec3(old));
    if(any(notEqual(v.xy,v.zw))) {
        const VALUE most=VALUE(1.5), four=VALUE(4.0);
        vec2 pc=p-f*v.zw, pd=p+g*v.zw;
        bool inc=inside(pc), ind=inside(pd);
        RGB c=OLDER(pc), d=NEWER(pd);
        // What is left of each sample where the other layer's motion takes it
        // in the other picture. A background sample that the foreground
        // explains is the hiding object itself. Foreground samples that the
        // background's motion explains are no object, but more background.
        vec2 a1=pa+v.zw, b1=pb-v.zw, c1=pc+v.xy, d1=pd-v.xy;
        VALUE4 left=mix(VALUE4(most),min(four*VALUE4(error(a,NEWER(a1)),error(b,OLDER(b1)),error(c,NEWER(c1)),error(d,OLDER(d1))),most),
                        bvec4(uvec4(ina,inb,inc,ind)&uvec4(inside(a1),inside(b1),inside(c1),inside(d1))));
        VALUE r1=error(c,d), differ=min(four*r1,most), both=min(four*r0,differ);
        // A layer with a sample outside the picture cannot be compared.
        VALUE2 match=mix(VALUE2(none),VALUE2(r0,r1),bvec2(uvec2(ina,inc)&uvec2(inb,ind)));
        VALUE4 p0=VALUE4(min(four*match,most),min(VALUE(2.0)*error(a+b,c+d),most),(match.x-match.y)/(match.x+match.y+VALUE(0.02)));
        VALUE4 p1=VALUE4(min(four*change,most),VALUE(2.0*f-1.0),left.xy);
        VALUE4 p2=VALUE4(covered(both,left.xy),min(four*VALUE2(error(a,d),error(b,c)),most));
        VALUE4 p3=VALUE4(min(left.z,left.w),both,covered(differ,left.zw));
        VALUE4 z;
        // BEGIN WEIGHTS
        VALUE4 h0=leaky(
        VALUE4(-0.170166016,0.155029297,0.7734375,-1.00292969)+
        VALUE4(0.481445312,-0.181762695,-0.0653686523,-0.0835571289)*p0.x+VALUE4(-0.21081543,-0.467773438,0.0304718018,-0.503417969)*p0.y+
        VALUE4(0.120483398,-0.261962891,0.0347900391,-0.160644531)*p0.z+VALUE4(-0.436523438,-0.140014648,0.0903320312,-0.11517334)*p0.w+
        VALUE4(-0.126953125,-0.395751953,0.0261077881,-0.352050781)*p1.x+VALUE4(0.0817871094,0.127075195,0.0276184082,0.0950317383)*p1.y+
        VALUE4(-0.229858398,0.34375,-0.083984375,0.232177734)*p1.z+VALUE4(0.0869750977,0.211303711,-0.0615844727,0.0737304688)*p1.w+
        VALUE4(-0.0444030762,0.349853516,0.031463623,0.224487305)*p2.x+VALUE4(0.356445312,0.0905151367,0.0580749512,-0.0673217773)*p2.y+
        VALUE4(-0.49609375,-0.167114258,0.0144271851,-0.0844726562)*p2.z+VALUE4(0.899414062,-0.215209961,0.0521850586,-0.196655273)*p2.w+
        VALUE4(-0.137695312,0.202514648,-0.083984375,0.11328125)*p3.x+VALUE4(-0.005027771,0.0532531738,0.0450744629,0.200073242)*p3.y+
        VALUE4(-0.0262756348,0.00511932373,-0.304199219,-0.116882324)*p3.z+VALUE4(0.617675781,-0.017868042,-0.244384766,-0.0869140625)*p3.w+
        VALUE4(-0.327148438,-0.817382812,0.143676758,-0.659179688)*s.x+VALUE4(0.114501953,-0.331542969,-0.210327148,-0.425048828)*s.y+
        VALUE4(-0.0170593262,0.116149902,-0.0440063477,6.29425049e-05)*s.z+VALUE4(0.268798828,0.545898438,0.0686035156,-0.191894531)*s.w);
        VALUE4 h1=leaky(
        VALUE4(0.5,-0.630859375,0.536621094,0.634277344)+
        VALUE4(-0.276611328,0.459472656,0.0273742676,0.319091797)*p0.x+VALUE4(-0.167358398,0.0894775391,0.21862793,0.07421875)*p0.y+
        VALUE4(0.112060547,0.469482422,0.00712966919,-0.0704956055)*p0.z+VALUE4(0.339355469,-0.128417969,0.671875,0.200561523)*p0.w+
        VALUE4(-0.00486755371,-0.0750732422,-0.0355529785,-0.0835571289)*p1.x+VALUE4(0.0725097656,0.0116424561,-0.0502319336,0.0535888672)*p1.y+
        VALUE4(-0.166137695,-0.0728149414,0.00816345215,-0.174316406)*p1.z+VALUE4(-0.210327148,-0.313720703,-0.154052734,0.0420532227)*p1.w+
        VALUE4(0.223876953,0.374755859,0.161376953,-0.00263023376)*p2.x+VALUE4(0.231079102,0.486572266,0.146728516,0.302001953)*p2.y+
        VALUE4(-0.0665893555,0.944335938,0.845214844,-0.7421875)*p2.z+VALUE4(-0.0250396729,-0.622070312,-0.829589844,0.870605469)*p2.w+
        VALUE4(0.0322265625,-0.468261719,-0.551269531,-0.53515625)*p3.x+VALUE4(0.258300781,-0.344726562,0.393554688,0.349365234)*p3.y+
        VALUE4(-1.11230469,0.221557617,-0.0814819336,-0.35546875)*p3.z+VALUE4(-1.00292969,0.238525391,-0.306640625,0.21472168)*p3.w+
        VALUE4(0.282226562,-0.400878906,-0.583984375,-0.135864258)*s.x+VALUE4(-1.04980469,0.124511719,-0.303710938,-0.272216797)*s.y+
        VALUE4(-0.17956543,0.357666016,0.66015625,-1.37597656)*s.z+VALUE4(0.193237305,0.145507812,-1.03222656,-0.211791992)*s.w);
        z=
        VALUE4(-0.397705078,-0.0804443359,0.0545349121,-0.0942993164)+
        VALUE4(0.00490951538,0.599121094,0.107055664,-0.01121521)*h0.x+VALUE4(0.0629272461,-0.308105469,0.0283813477,0.390380859)*h0.y+
        VALUE4(-0.194335938,0.101623535,-0.0294036865,0.000213980675)*h0.z+VALUE4(-0.302978516,0.127563477,-0.0653076172,-0.394042969)*h0.w+
        VALUE4(0.586914062,-0.071105957,-0.00751113892,-0.0165863037)*h1.x+VALUE4(-0.00285720825,-0.454833984,-0.181396484,-0.0103988647)*h1.y+
        VALUE4(0.0108184814,0.750976562,-0.0278015137,-0.0115585327)*h1.z+VALUE4(0.00790405273,-0.731445312,0.0169219971,-0.0165252686)*h1.w;
        // END WEIGHTS
        VALUE m=clamp(VALUE(0.5)+z.x,none,all_);
        VALUE front=lean(clamp(z.z,-all_,all_),inc,ind);
        back=lean(clamp(z.y,-all_,all_),ina,inb);
        fallback=clamp(z.w,none,all_);
        warped=mix(mix(a,b,back),mix(c,d,front),m);
        // Detail comes from the layer that matches better.
        bool top=r1+VALUE(0.0125)<r0;
        old=mix(back,front,top)<VALUE(0.5);
        at=mix(mix(pb,pd,bvec2(top)),mix(pa,pc,bvec2(top)),bvec2(old));
        here=mix(mix(b,d,bvec3(top)),mix(a,c,bvec3(top)),bvec3(old));
        share=mix(all_-m,m,top);
    }
    vec2 t=fract(at-0.5);
    t*=1.0-t;
    t*=float(share*clamp(VALUE(1.0)+s.z,VALUE(0.0),VALUE(2.0)));
    if(max(t.x,t.y)>0.002) {
        RGB across, along;
        vec2 uv=at*texel, low=uv-texel, high=uv+texel;
        if(old) {
            across=RGB(textureLod(previous,vec2(low.x,uv.y),0.0).rgb)+RGB(textureLod(previous,vec2(high.x,uv.y),0.0).rgb);
            along=RGB(textureLod(previous,vec2(uv.x,low.y),0.0).rgb)+RGB(textureLod(previous,vec2(uv.x,high.y),0.0).rgb);
        } else {
            across=RGB(textureLod(current,vec2(low.x,uv.y),0.0).rgb)+RGB(textureLod(current,vec2(high.x,uv.y),0.0).rgb);
            along=RGB(textureLod(current,vec2(uv.x,low.y),0.0).rgb)+RGB(textureLod(current,vec2(uv.x,high.y),0.0).rgb);
        }
        const VALUE half_=VALUE(0.5);
        warped+=VALUE(t.x)*(here-half_*across)+VALUE(t.y)*(here-half_*along);
    }
    colour=vec4(mix(warped,RGB(f<0.5?older.rgb:newer.rgb),fallback),newer.a);
}
