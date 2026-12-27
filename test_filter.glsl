// Test-only control. The only difference from the production pipeline is
// interpolation of the four actual RGBA16F texels in shader FP32.
vec4 controlSample(sampler2D s,vec2 uv,float level) {
    int lod=int(level);
    ivec2 size=textureSize(s,lod);
    vec2 p=uv*vec2(size)-0.5, f=fract(p);
    ivec2 q=ivec2(floor(p)), a=clamp(q,ivec2(0),size-1), b=clamp(q+1,ivec2(0),size-1);
    return mix(mix(texelFetch(s,a,lod),texelFetch(s,ivec2(b.x,a.y),lod),f.x),
               mix(texelFetch(s,ivec2(a.x,b.y),lod),texelFetch(s,b,lod),f.x),f.y);
}
#define textureLod controlSample
