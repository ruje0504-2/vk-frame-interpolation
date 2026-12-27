#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#define VALUE3 f16vec3
#define VALUE4 f16vec4
#else
#define VALUE float
#define VALUE3 vec3
#define VALUE4 vec4
#endif
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the image written by this pass
    vec2 extent;   // pixel size of the output stream
    float phase, mode; // unused here
    float first;   // 1 reads the RGB history, 0 the luma level below
    float last;    // unused here
} cfg;
// One level of the luma pyramid. Each level halves the previous one with four
// bilinear taps at destination cell corners (a 4x4 box at exact 2:1).
// The 1/2 level is a plain luma image. Every coarser level keeps a 2x2 quad
// of its own texels in each texel: (x,y), (x+1,y), (x,y+1), (x+1,y+1). One
// bilinear read of such a level returns four filtered luma samples a texel
// apart, so a 4x4 matching block costs four reads instead of sixteen with
// the same values.
layout(binding=1) uniform sampler2D source;
layout(location=0) out vec4 luma;

vec2 uv, px;
VALUE tap(float x,float y) { return VALUE(textureLod(source,(uv+vec2(x,y))/cfg.target,0.0).r); }
VALUE3 row(float y) { return VALUE3(tap(0.0,y),tap(1.0,y),tap(2.0,y)); }

void main() {
    uv=gl_FragCoord.xy/cfg.target;
    px=1.0/vec2(textureSize(source,0));
    if(cfg.first>0.5) {
        VALUE3 sum=VALUE3(textureLod(source,uv+vec2(-px.x,-px.y),0.0).rgb);
        sum+=VALUE3(textureLod(source,uv+vec2(px.x,-px.y),0.0).rgb);
        sum+=VALUE3(textureLod(source,uv+vec2(-px.x,px.y),0.0).rgb);
        sum+=VALUE3(textureLod(source,uv+vec2(px.x,px.y),0.0).rgb);
        luma=vec4(float(dot(sum,VALUE3(0.0625,0.125,0.0625))));
        return;
    }
    // Nine shared corners also pack exact neighbours at e.g. 45 -> 22.
    uv=floor(gl_FragCoord.xy);
    VALUE3 middle=row(1.0);
    VALUE3 upper=row(0.0)+middle, lower=middle+row(2.0);
    luma=vec4(VALUE4(upper.xy+upper.yz,lower.xy+lower.yz)*VALUE(0.25));
    // Clamp the neighbour itself, not just the source of its outer tap.
    if(uv.x+1.0>=cfg.target.x)luma.yw=luma.xz;
    if(uv.y+1.0>=cfg.target.y)luma.zw=luma.xy;
}
