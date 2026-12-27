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
        VALUE4(-0.169799805,0.164672852,0.780273438,-1.01074219)+
        VALUE4(0.482666016,-0.173461914,-0.0582275391,-0.08984375)*p0.x+VALUE4(-0.217895508,-0.459960938,0.033782959,-0.509765625)*p0.y+
        VALUE4(0.122009277,-0.255126953,0.0343933105,-0.167724609)*p0.z+VALUE4(-0.424804688,-0.131591797,0.0935668945,-0.120849609)*p0.w+
        VALUE4(-0.127441406,-0.386962891,0.0322570801,-0.359130859)*p1.x+VALUE4(0.0817871094,0.127075195,0.0276184082,0.0950317383)*p1.y+
        VALUE4(-0.23828125,0.352539062,-0.0790405273,0.224487305)*p1.z+VALUE4(0.0888061523,0.220092773,-0.0565795898,0.0667724609)*p1.w+
        VALUE4(-0.0338134766,0.340820312,0.0285186768,0.231933594)*p2.x+VALUE4(0.344238281,0.0817871094,0.0517272949,-0.0603027344)*p2.y+
        VALUE4(-0.502929688,-0.16015625,0.0139770508,-0.0913085938)*p2.z+VALUE4(0.898925781,-0.207397461,0.0524291992,-0.204467773)*p2.w+
        VALUE4(-0.142700195,0.210449219,-0.0809326172,0.106262207)*p3.x+VALUE4(-0.0103759766,0.0614318848,0.0510253906,0.193969727)*p3.y+
        VALUE4(-0.0157318115,-0.00473403931,-0.295654297,-0.10760498)*p3.z+VALUE4(0.602050781,-0.0248565674,-0.250244141,-0.0795288086)*p3.w+
        VALUE4(-0.341308594,-0.825195312,0.142211914,-0.651855469)*s.x+VALUE4(0.11730957,-0.338134766,-0.21081543,-0.419189453)*s.y+
        VALUE4(-0.0198822021,0.123779297,-0.0360717773,-0.00630950928)*s.z+VALUE4(0.271484375,0.5546875,0.0771484375,-0.199829102)*s.w);
        VALUE4 h1=leaky(
        VALUE4(0.495361328,-0.625976562,0.537597656,0.636230469)+
        VALUE4(-0.286376953,0.465576172,0.026473999,0.318359375)*p0.x+VALUE4(-0.169433594,0.0935668945,0.21875,0.078918457)*p0.y+
        VALUE4(0.111328125,0.477294922,0.00423049927,-0.0704345703)*p0.z+VALUE4(0.326904297,-0.122558594,0.670898438,0.19140625)*p0.w+
        VALUE4(-0.0101470947,-0.0705566406,-0.0364990234,-0.0822143555)*p1.x+VALUE4(0.0725097656,0.0116424561,-0.0502319336,0.0535888672)*p1.y+
        VALUE4(-0.174682617,-0.0622253418,-0.00158214569,-0.164306641)*p1.z+VALUE4(-0.212402344,-0.314208984,-0.149414062,0.0390319824)*p1.w+
        VALUE4(0.231445312,0.361328125,0.177001953,-0.0183410645)*p2.x+VALUE4(0.228393555,0.499511719,0.131591797,0.315917969)*p2.y+
        VALUE4(-0.0686035156,0.953125,0.839355469,-0.736328125)*p2.z+VALUE4(-0.0259857178,-0.62109375,-0.827148438,0.869628906)*p2.w+
        VALUE4(0.0290527344,-0.462402344,-0.555664062,-0.532714844)*p3.x+VALUE4(0.250244141,-0.340820312,0.392822266,0.352294922)*p3.y+
        VALUE4(-1.11523438,0.2109375,-0.0684204102,-0.368408203)*p3.z+VALUE4(-1.00292969,0.247070312,-0.318359375,0.23059082)*p3.w+
        VALUE4(0.286376953,-0.388671875,-0.594726562,-0.121643066)*s.x+VALUE4(-1.05664062,0.131347656,-0.307373047,-0.270996094)*s.y+
        VALUE4(-0.181640625,0.360839844,0.6640625,-1.37792969)*s.z+VALUE4(0.1875,0.142700195,-1.02929688,-0.216186523)*s.w);
        z=
        VALUE4(-0.406982422,-0.0855102539,0.0506896973,-0.0844116211)+
        VALUE4(0.00301933289,0.604980469,0.0944824219,-0.00281524658)*h0.x+VALUE4(0.0576171875,-0.29296875,0.0308074951,0.399658203)*h0.y+
        VALUE4(-0.203369141,0.0955810547,-0.0319213867,0.0103988647)*h0.z+VALUE4(-0.296630859,0.137329102,-0.0609130859,-0.387695312)*h0.w+
        VALUE4(0.590820312,-0.0744018555,-0.00497817993,-0.0064201355)*h1.x+VALUE4(-0.00385284424,-0.459716797,-0.178222656,-0.00461196899)*h1.y+
        VALUE4(-0.0013551712,0.752929688,-0.0273132324,-0.00259399414)*h1.z+VALUE4(0.00385475159,-0.729492188,0.008644104,-0.00677108765)*h1.w;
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
