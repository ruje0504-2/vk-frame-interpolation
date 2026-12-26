#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#define RGBA f16vec4
#define RGB f16vec3
#else
#define VALUE float
#define RGBA vec4
#define RGB vec3
#endif
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the image written by this pass
    vec2 extent;   // pixel size of the output stream
    float phase, mode; // unused here
    float first;   // 1 reads the RGB history, 0 the previous luma level
    float last;    // unused here
} cfg;
// One level of the luma pyramid. Each level halves the previous one with a
// 4x4 box (four bilinear taps on texel corners), so the coarse levels used
// for large motion carry no aliasing from fine texture.
layout(binding=1) uniform sampler2D source;
layout(location=0) out vec4 luma;

void main() {
    vec2 uv=gl_FragCoord.xy/cfg.target;
    vec2 px=1.0/vec2(textureSize(source,0));
    VALUE sum=VALUE(0.0);
    for(int i=0;i<4;i++) {
        vec2 o=vec2(i&1,i>>1)*2.0-1.0;
        RGBA c=RGBA(textureLod(source,uv+o*px,0.0));
        sum+=cfg.first>0.5 ? dot(c.rgb,RGB(0.25,0.5,0.25)) : c.r;
    }
    luma=vec4(float(sum*VALUE(0.25)));
}
