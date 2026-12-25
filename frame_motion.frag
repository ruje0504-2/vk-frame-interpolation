#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define COST float16_t
#define RGB f16vec3
#else
#define COST float
#define RGB vec3
#endif
layout(push_constant) uniform Config { vec2 grid; float phase; float fast; } cfg;
// One vector per motion tile. Search symmetrically about the
// intermediate time, so no forward splat or hole-filling pass is needed.
layout(binding=0) uniform sampler2D previous;
layout(binding=1) uniform sampler2D current;
layout(location=0) out vec4 motion;

// Keep the sampling grid and all coordinates in FP32. Round only the
// sampled colours and the local matching cost before comparing candidates.
COST difference(vec2 p, vec2 v) {
    RGB delta=RGB(textureLod(previous,p-v,0).rgb)-RGB(textureLod(current,p+v,0).rgb);
    return dot(abs(delta),RGB(0.25,0.5,0.25));
}
COST cost(vec2 p, vec2 v, vec2 px) {
    vec2 a=px*vec2(2.5,2.5), b=vec2(a.x,-a.y);
    if(cfg.fast>0.5)return (difference(p,v)*COST(2.0)+difference(p-a,v)+difference(p+a,v))*COST(0.25);
    return (difference(p,v)*COST(2.0)+difference(p-a,v)+difference(p+a,v)
          +difference(p-b,v)+difference(p+b,v))/COST(6.0);
}
void main() {
    vec2 px=1.0/vec2(textureSize(current,0));
    // Keep tile centers aligned with normalized sampling of the motion field
    // when the last row or column is partial (for example, 960x540).
    vec2 p=gl_FragCoord.xy/cfg.grid;
    vec2 best=vec2(0);
    float initial=cost(p,best,px), score=initial;
    // Keep all eight coarse directions for fast diagonal motion. At the
    // last two scales refine on the four axes, 25 scores including zero.
    const vec2 offsets[8]=vec2[8](vec2(0,-1),vec2(-1,0),vec2(1,0),vec2(0,1),
                                  vec2(-1,-1),vec2(1,-1),vec2(-1,1),vec2(1,1));
    if(initial>0.012) {
        for(int stepSize=8;stepSize>=1;stepSize/=2) {
            vec2 center=best;
            int candidates=stepSize>=4 ? 8 : 4;
            for(int i=0;i<candidates;i++) {
                vec2 v=center+offsets[i]*float(stepSize);
                float error=cost(p,v*px,px)+0.0011*length(v);
                if(error<score){best=v;score=error;}
            }
        }
    }
    float confidence=(1.0-smoothstep(0.035,0.12,score))*smoothstep(0.1,0.6,(initial-score)/max(initial,0.012));
    // Premultiply before hardware bilinear interpolation. A small floor
    // keeps weak neighbours from amplifying RG8 quantization at edges.
    float scale=2.0+6.0*confidence;
    motion=vec4((best*scale+128.0)/255.0,confidence,1.0);
}
