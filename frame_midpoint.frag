#version 450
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
    if(flow.z<0.002 || error(old.rgb,now.rgb)<=0.008) {
        colour=now;
        return;
    }
    vec2 v=(flow.xy*255.0-16.0)*px;
    vec4 a=textureLod(previous,p-v,0);
    vec4 b=textureLod(current,p+v,0);
    // Prefer unwarped stationary detail (including HUD glyphs). At a cut
    // or a disocclusion, use the new image instead of a double exposure.
    float agree=1.0-smoothstep(0.035,0.16,error(a.rgb,b.rgb));
    float changed=smoothstep(0.008,0.055,error(old.rgb,now.rgb));
    float weight=flow.z*agree*changed;
    if(any(lessThan(min(p,1.0-p),abs(v))))weight=0.0;
    colour=mix(now,(a+b)*0.5,weight);
}
