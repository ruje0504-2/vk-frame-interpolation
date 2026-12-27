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
    VALUE fallback=mix(none,clamp(s.w,none,all_),any(bvec3(r0>VALUE(0.02),!ina,!inb))), share=all_-fallback;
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
        VALUE4(-0.16796875,0.168457031,0.783691406,-1.00878906)+
        VALUE4(0.485595703,-0.166503906,-0.0570678711,-0.0956420898)*p0.x+VALUE4(-0.216674805,-0.461669922,0.0314025879,-0.511230469)*p0.y+
        VALUE4(0.125366211,-0.248046875,0.0300750732,-0.173339844)*p0.z+VALUE4(-0.418701172,-0.122558594,0.104797363,-0.125610352)*p0.w+
        VALUE4(-0.125366211,-0.377685547,0.033416748,-0.364746094)*p1.x+VALUE4(0.0775756836,0.118652344,0.0111999512,0.100708008)*p1.y+
        VALUE4(-0.238769531,0.362792969,-0.0794067383,0.219482422)*p1.z+VALUE4(0.0796508789,0.229125977,-0.0650024414,0.0608825684)*p1.w+
        VALUE4(-0.0423278809,0.329833984,0.0258636475,0.235961914)*p2.x+VALUE4(0.358398438,0.073425293,0.0632324219,-0.0549621582)*p2.y+
        VALUE4(-0.505859375,-0.15246582,0.0092010498,-0.0966186523)*p2.z+VALUE4(0.902832031,-0.200927734,0.0501403809,-0.209106445)*p2.w+
        VALUE4(-0.146118164,0.219848633,-0.0759277344,0.102294922)*p3.x+VALUE4(-0.0102996826,0.0665283203,0.0519104004,0.191894531)*p3.y+
        VALUE4(-0.0197296143,-0.0173187256,-0.295898438,-0.102722168)*p3.z+VALUE4(0.604980469,-0.0308380127,-0.254150391,-0.0770263672)*p3.w+
        VALUE4(-0.336669922,-0.823242188,0.148925781,-0.657226562)*s.x+VALUE4(0.11907959,-0.3359375,-0.220825195,-0.424560547)*s.y+
        VALUE4(-0.0341186523,0.121887207,-0.0397338867,0.000492095947)*s.z+VALUE4(0.272460938,0.555664062,0.0827026367,-0.194946289)*s.w);
        VALUE4 h1=leaky(
        VALUE4(0.490722656,-0.621582031,0.533691406,0.635742188)+
        VALUE4(-0.290771484,0.468994141,0.0223846436,0.317138672)*p0.x+VALUE4(-0.15625,0.0901489258,0.223266602,0.0775756836)*p0.y+
        VALUE4(0.111572266,0.479003906,0.000156164169,-0.0723266602)*p0.z+VALUE4(0.307617188,-0.113464355,0.662597656,0.18762207)*p0.w+
        VALUE4(-0.0135726929,-0.069152832,-0.0386047363,-0.0844116211)*p1.x+VALUE4(0.0830688477,0.0207519531,-0.0623474121,0.0591430664)*p1.y+
        VALUE4(-0.177368164,-0.0626831055,-0.00266265869,-0.161254883)*p1.z+VALUE4(-0.208984375,-0.302001953,-0.157714844,0.0488891602)*p1.w+
        VALUE4(0.234863281,0.373046875,0.170898438,-0.0154037476)*p2.x+VALUE4(0.222290039,0.483154297,0.142333984,0.303955078)*p2.y+
        VALUE4(-0.0690307617,0.95703125,0.834472656,-0.731933594)*p2.z+VALUE4(-0.0269622803,-0.623046875,-0.827148438,0.866699219)*p2.w+
        VALUE4(0.0211791992,-0.466308594,-0.551757812,-0.527832031)*p3.x+VALUE4(0.253662109,-0.341796875,0.39453125,0.3515625)*p3.y+
        VALUE4(-1.109375,0.220336914,-0.0710449219,-0.369628906)*p3.z+VALUE4(-0.9921875,0.237304688,-0.312988281,0.227783203)*p3.w+
        VALUE4(0.284667969,-0.396240234,-0.583007812,-0.122619629)*s.x+VALUE4(-1.04980469,0.137817383,-0.318359375,-0.268310547)*s.y+
        VALUE4(-0.1796875,0.375244141,0.655273438,-1.37109375)*s.z+VALUE4(0.182495117,0.147094727,-1.03320312,-0.221923828)*s.w);
        z=
        VALUE4(-0.409912109,-0.088684082,0.0469665527,-0.0810546875)+
        VALUE4(0.00944519043,0.617675781,0.0797729492,-0.0011882782)*h0.x+VALUE4(0.0555114746,-0.297851562,0.0319213867,0.396240234)*h0.y+
        VALUE4(-0.213623047,0.0973510742,-0.0352783203,0.0126953125)*h0.z+VALUE4(-0.298095703,0.139892578,-0.0602111816,-0.395507812)*h0.w+
        VALUE4(0.576171875,-0.0602416992,-0.008934021,-0.00169086456)*h1.x+VALUE4(0.00531387329,-0.466064453,-0.166625977,-0.00232505798)*h1.y+
        VALUE4(-0.00163841248,0.740234375,-0.0100021362,0.000915050507)*h1.z+VALUE4(-0.0016374588,-0.719238281,-0.00523757935,0.000205755234)*h1.w;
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
        share=mix(all_-m,m,top)*(all_-fallback);
    }
    vec2 t=fract(at-0.5);
    t*=(1.0-t)*float(share*clamp(VALUE(1.0)+s.z,VALUE(0.0),VALUE(2.0)));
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
