#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#define RGB f16vec3
#define RGBA f16vec4
// Half precision holds an 8-bit channel to within 2^-11 in any rounding
// mode. A two-step difference (2/255) then reads as at most 0.0089 and
// three steps as at least 0.0107. Split them at 2.5/255 so the same pixels
// pass through as with the FP32 comparison.
#define STILL float16_t(0.0098)
#else
#define VALUE float
#define RGB vec3
#define RGBA vec4
#define STILL VALUE(0.008)
#endif
layout(push_constant) uniform Config { vec2 grid; float phase; float fast; } cfg;
layout(binding=0) uniform sampler2D previous;
layout(binding=1) uniform sampler2D current;
layout(binding=2) uniform sampler2D vectors;
layout(location=0) out vec4 colour;

VALUE error(RGB a,RGB b) {
    RGB d=abs(a-b);
    return max(d.r,max(d.g,d.b));
}
void main() {
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    RGBA now=RGBA(texelFetch(current,pixel,0));
    RGBA old=RGBA(texelFetch(previous,pixel,0));
    VALUE change=error(old.rgb,now.rgb);
    if(change<=STILL) {
        colour=vec4(now);
        return;
    }
    // Ease small changes through the midpoint, but keep one endpoint at
    // sharp edges where two unwarped pictures would leave a double image.
    RGBA rest=cfg.phase<0.5?old:now;
    if(cfg.phase==0.5) {
        VALUE history=VALUE(0.5)*(VALUE(1.0)-smoothstep(VALUE(0.07),VALUE(0.25),change));
        rest.rgb=mix(now.rgb,old.rgb,history);
    }

    // Keep normalized coordinates and decoding in FP32. Subtracting the
    // RG8 bias in half precision loses the subpixel part of small moves.
    vec2 px=1.0/vec2(textureSize(current,0));
    vec2 p=gl_FragCoord.xy*px;
    vec3 flow=textureLod(vectors,p,0).rgb;
    if(flow.z<0.002) {
        colour=vec4(rest);
        return;
    }
    vec2 v=(flow.xy*255.0-128.0)*(px/(2.0+6.0*flow.z));
    vec2 from=p-v*(2.0*cfg.phase);
    vec2 to=p+v*(2.0*(1.0-cfg.phase));
    if(any(lessThan(min(from,to),vec2(0))) || any(greaterThan(max(from,to),vec2(1)))) {
        colour=vec4(rest);
        return;
    }
    RGBA a=RGBA(textureLod(previous,from,0));
    RGBA b=RGBA(textureLod(current,to,0));
    VALUE agree=VALUE(1.0)-smoothstep(VALUE(0.035),VALUE(0.16),error(a.rgb,b.rgb));
    VALUE changed=smoothstep(VALUE(0.008),VALUE(0.055),change);
    VALUE weight=VALUE(flow.z)*agree*changed;
    colour=vec4(mix(rest,mix(a,b,VALUE(cfg.phase)),weight));
}
