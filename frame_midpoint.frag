#version 450
layout(push_constant) uniform Config { vec2 grid; float phase; float fast; } cfg;
layout(binding=0) uniform sampler2D previous;
layout(binding=1) uniform sampler2D current;
layout(binding=2) uniform sampler2D vectors;
layout(location=0) out vec4 colour;

float error(vec3 a,vec3 b) {
    vec3 d=abs(a-b);
    return max(d.r,max(d.g,d.b));
}
void main() {
    vec2 px=1.0/vec2(textureSize(current,0));
    vec2 p=gl_FragCoord.xy*px;
    vec4 now=textureLod(current,p,0);
    vec4 old=textureLod(previous,p,0);
    vec3 flow=textureLod(vectors,p,0).rgb;
    // Where nothing can be warped, hold the nearer real image. With two
    // intermediate images the first keeps the old frame and the second
    // shows the new one, so such regions still advance at an even pace.
    vec4 rest=cfg.phase<0.5?old:now;
    if(error(old.rgb,now.rgb)<=0.008) {
        colour=now;
        return;
    }
    if(flow.z<0.002) {
        colour=rest;
        return;
    }
    vec2 v=(flow.xy*255.0-16.0)*px;
    vec2 from=p-v*(2.0*cfg.phase);
    vec2 to=p+v*(2.0*(1.0-cfg.phase));
    vec4 a=textureLod(previous,from,0);
    vec4 b=textureLod(current,to,0);
    // Prefer unwarped stationary detail (including HUD glyphs). At a cut
    // or a disocclusion, use a real image instead of a double exposure.
    float agree=1.0-smoothstep(0.035,0.16,error(a.rgb,b.rgb));
    float changed=smoothstep(0.008,0.055,error(old.rgb,now.rgb));
    float weight=flow.z*agree*changed;
    if(any(lessThan(min(from,to),vec2(0)))||any(greaterThan(max(from,to),vec2(1))))weight=0.0;
    colour=mix(rest,mix(a,b,cfg.phase),weight);
}
