#version 450
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the 1/4 resolution field written here
    vec2 extent;   // pixel size of the output stream
    float phase, mode, first, last; // unused here
} cfg;
// Background and foreground vector for every 4x4 output pixels, from the two
// layers of the four nearest motion tiles. Within a layer the vectors are
// blended, so zoom and rotation have no tile steps. A tile takes part with
// the one of its two vectors that belongs to the layer, and drops out where
// neither does, so nothing is ever blended across a motion edge.
layout(binding=4) uniform sampler2D motion;  // background xy, foreground xy per tile
layout(location=0) out vec4 flow;            // the same per 4x4 pixels

vec4 m00, m10, m01, m11;
vec2 t;
vec3 part(vec4 m,vec2 layer,float w) {
    float a=distance(m.xy,layer), b=distance(m.zw,layer);
    w*=clamp(2.0-0.5*min(a,b),0.0,1.0);
    return vec3((a<=b?m.xy:m.zw)*w,w);
}
vec2 blend(vec2 layer) {
    vec3 sum=part(m00,layer,(1.0-t.x)*(1.0-t.y))+part(m10,layer,t.x*(1.0-t.y))+
             part(m01,layer,(1.0-t.x)*t.y)+part(m11,layer,t.x*t.y);
    return sum.z>1e-4 ? sum.xy/sum.z : layer;
}

void main() {
    ivec2 grid=textureSize(motion,0);
    vec2 g=gl_FragCoord.xy/cfg.target*vec2(grid)-0.5;
    ivec2 base=ivec2(floor(g));
    t=g-floor(g);
    m00=texelFetch(motion,clamp(base,ivec2(0),grid-1),0);
    m10=texelFetch(motion,clamp(base+ivec2(1,0),ivec2(0),grid-1),0);
    m01=texelFetch(motion,clamp(base+ivec2(0,1),ivec2(0),grid-1),0);
    m11=texelFetch(motion,clamp(base+ivec2(1,1),ivec2(0),grid-1),0);
    vec4 nearest=t.y<0.5 ? (t.x<0.5?m00:m10) : (t.x<0.5?m01:m11);
    vec2 back=blend(nearest.xy), front=blend(nearest.zw);
    // Next to a tile with another layer, a tile with only one also needs it.
    float best=distance(front,back)+0.5;
    if(best<1.5) {
        best=2.0;
#define OTHER(v) if(distance(v,back)>best) { best=distance(v,back); front=v; }
        OTHER(m00.xy) OTHER(m00.zw) OTHER(m10.xy) OTHER(m10.zw)
        OTHER(m01.xy) OTHER(m01.zw) OTHER(m11.xy) OTHER(m11.zw)
    }
    if(distance(front,back)<0.5)front=back;
    flow=vec4(back,front);
}
