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
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the output
    vec2 extent;   // the same
    float phase;   // time of the image being built, between the two real frames
    float mode, first, last; // first: sRGB input and output
} cfg;
// Builds one intermediate image at full resolution. Each motion tile holds
// a background and a foreground vector (equal away from motion edges).
// 1. Unchanged pixels (overlays, still areas) are the newer frame, byte for byte.
// 2. Two-sided warp with the background vector: read the older frame at
//    p - f*v and the newer one at p + (1-f)*v. It is trusted while it agrees
//    clearly better than the unwarped pair does, so small vector errors on
//    sharp edges still move with the picture.
// 3. Otherwise the foreground vector (or, from a neighbouring tile, the
//    vector most different from the background) is tried: an exact
//    two-sided match first, then occlusion. Where the foreground explains
//    the background's newer sample, the background is being covered and the
//    older sample is used alone, and the reverse where it is being
//    uncovered. Then a merely better two-sided match of the tile's own
//    foreground. One-sided reads also cover content that enters or leaves
//    across the picture border.
// 4. Otherwise blend towards the nearer real frame as before.
layout(binding=2) uniform sampler2D previous;
layout(binding=3) uniform sampler2D current;
layout(binding=4) uniform sampler2D vectors;
layout(location=0) out vec4 colour;

VALUE error(RGB a,RGB b) {
    RGB d=abs(a-b);
    return max(d.r,max(d.g,d.b));
}
bool inside(vec2 a) { return all(greaterThanEqual(a,vec2(0))) && all(lessThanEqual(a,vec2(1))); }
// Weight of a warped pair with error e where the unwarped pair differs by change.
VALUE trust(VALUE e,VALUE change) {
    if(e<=VALUE(0.03))return VALUE(1.0);
    return VALUE(1.0)-smoothstep(VALUE(0.55)*change,VALUE(0.9)*change,e);
}
// Bilinear vector across the four nearest tiles where they agree, the
// nearest tile's vector across a motion edge.
vec2 blend(vec2 a,vec2 b,vec2 c,vec2 d,vec2 t,vec2 nearest) {
    float spread=max(max(distance(a,nearest),distance(b,nearest)),max(distance(c,nearest),distance(d,nearest)));
    return spread<=0.5 ? mix(mix(a,b,t.x),mix(c,d,t.x),t.y) : nearest;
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
    RGBA now=RGBA(newer), old=RGBA(older);
    VALUE change=error(old.rgb,now.rgb);
    bool still=change<=STILL;
    if(cfg.first>0.5)
        still=all(lessThanEqual(abs(srgbCode(newer.rgb)-srgbCode(older.rgb)),vec3(2.0)));
    if(still) {
        colour=newer;
        return;
    }
    // Ease small changes through the midpoint, but keep one endpoint at
    // sharp edges where two unwarped pictures would leave a double image.
    RGBA rest=cfg.phase<0.5?old:now;
    if(cfg.phase==0.5) {
        VALUE history=VALUE(0.5)*(VALUE(1.0)-smoothstep(VALUE(0.07),VALUE(0.25),change));
        rest.rgb=mix(now.rgb,old.rgb,history);
    }

    // Coordinates and vectors in FP32.
    vec2 px=1.0/vec2(textureSize(current,0));
    vec2 p=gl_FragCoord.xy*px;
    ivec2 grid=textureSize(vectors,0);
    vec2 g=p*vec2(grid)-0.5;
    ivec2 base=ivec2(floor(g));
    vec2 t=g-floor(g);
    vec4 m00=texelFetch(vectors,clamp(base,ivec2(0),grid-1),0);
    vec4 m10=texelFetch(vectors,clamp(base+ivec2(1,0),ivec2(0),grid-1),0);
    vec4 m01=texelFetch(vectors,clamp(base+ivec2(0,1),ivec2(0),grid-1),0);
    vec4 m11=texelFetch(vectors,clamp(base+ivec2(1,1),ivec2(0),grid-1),0);
    vec4 nearest=t.y<0.5 ? (t.x<0.5?m00:m10) : (t.x<0.5?m01:m11);
    vec2 back=blend(m00.xy,m10.xy,m01.xy,m11.xy,t,nearest.xy);
    vec2 front=blend(m00.zw,m10.zw,m01.zw,m11.zw,t,nearest.zw);
    float f=cfg.phase;
    // Away from the nearest tile's own edge, a neighbouring tile may hold
    // the other layer: take the vector most different from the background.
    vec2 layers[8]=vec2[8](m00.xy,m00.zw,m10.xy,m10.zw,m01.xy,m01.zw,m11.xy,m11.zw);
    bool borrowed=false;
    // Measure layer separation in output pixels. A subpixel change is
    // still the same layer (see blend); do not replace it with a borrowed
    // vector and thereby lose the tile's own occlusion tests.
    float separation=distance(front,back);
    float best=separation+0.5;
    for(int i=0;i<8;i++) {
        float d=distance(layers[i],back);
        if(d>best) { front=layers[i]; best=d; borrowed=true; }
    }
    bool layered=borrowed || separation>0.5;
    back*=px;
    front*=px;

    vec2 a0=p-f*back, b0=p+(1.0-f)*back;
    bool ina=inside(a0), inb=inside(b0);
    RGBA A=RGBA(textureLod(previous,a0,0.0)), B=RGBA(textureLod(current,b0,0.0));
    VALUE e=ina && inb ? error(A.rgb,B.rgb) : VALUE(2.0);
    VALUE w=trust(e,change);
    RGBA warped=mix(A,B,VALUE(f));
    if(w>=VALUE(1.0)) {
        colour=vec4(warped);
        return;
    }
    if(layered) {
        // An exact two-sided match of the other layer comes first, then the
        // occlusion claims, and only then a merely better two-sided match:
        // next to a high-contrast object, two unrelated samples of a smooth
        // background can agree better than the unwarped pair without being
        // the same surface.
        vec2 a1=p-f*front, b1=p+(1.0-f)*front;
        bool in1=inside(a1) && inside(b1);
        RGBA A1=RGBA(textureLod(previous,a1,0.0)), B1=RGBA(textureLod(current,b1,0.0));
        VALUE e1=in1 ? error(A1.rgb,B1.rgb) : VALUE(2.0);
        if(e1<=VALUE(0.03)) {
            colour=vec4(mix(A1,B1,VALUE(f)));
            return;
        }
        // Does the foreground own the background's newer or older sample?
        // The claim that explains its sample clearly better wins. A vector
        // borrowed from a neighbouring tile has to explain it almost exactly.
        VALUE tolerance=borrowed ? VALUE(0.04) : max(VALUE(0.04),VALUE(0.4)*min(e,VALUE(1.0)));
        vec2 ca=a0+front, cb=b0-front;
        VALUE ec=inb && inside(cb) ? error(B.rgb,RGBA(textureLod(previous,cb,0.0)).rgb) : VALUE(2.0);
        VALUE eu=ina && inside(ca) ? error(A.rgb,RGBA(textureLod(current,ca,0.0)).rgb) : VALUE(2.0);
        if(ec<=tolerance && ec<VALUE(0.5)*eu && ina) { colour=vec4(A); return; }
        if(eu<=tolerance && eu<VALUE(0.5)*ec && inb) { colour=vec4(B); return; }
        if(in1 && !borrowed) {
            VALUE w1=trust(e1,change);
            if(w1>=VALUE(1.0)) {
                colour=vec4(mix(A1,B1,VALUE(f)));
                return;
            }
            if(w1>w) { w=w1; warped=mix(A1,B1,VALUE(f)); }
        }
    }
    // A supported vector that carries one endpoint out of the picture.
    if(ina!=inb && length(back)>0.0) {
        colour=vec4(ina?A:B);
        return;
    }
    colour=vec4(mix(rest,warped,w));
}
