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
    float change=error(old.rgb,now.rgb);
    if(change<=0.008) {
        colour=now;
        return;
    }
    // Weak motion matches used to advance straight to the next endpoint
    // and hold for two refreshes. Ease small changes through the midpoint,
    // fading back to the nearer real frame across high-contrast edges.
    vec4 rest=cfg.phase<0.5?old:now;
    if(cfg.phase==0.5) {
        float history=0.5*(1.0-smoothstep(0.06,0.22,change));
        rest.rgb=mix(now.rgb,old.rgb,history);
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
    // Only warp where the projected samples agree.
    float agree=1.0-smoothstep(0.035,0.16,error(a.rgb,b.rgb));
    float changed=smoothstep(0.008,0.055,change);
    float weight=flow.z*agree*changed;
    if(any(lessThan(min(from,to),vec2(0)))||any(greaterThan(max(from,to),vec2(1))))weight=0.0;
    colour=mix(rest,mix(a,b,cfg.phase),weight);
}
