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
    vec2 target;   // pixel size of the vector field written here
    vec2 extent;   // pixel size of the output stream
    float phase, mode, first; // unused here
    float last;    // 1 for the motion grid, 0 for the 1/16 field
} cfg;
// Spreads good vectors to the places they fit. It runs twice per pair.
// On the 1/16 field, every place tries the refined vectors of its own and
// the eight neighbouring blocks and the dominant (median) vector on eight
// taps of the 1/2 luma level. The large blocks of the refinement straddle
// motion edges; the small pattern picks the side this place is on.
// On the motion grid, every tile tries the four nearest 1/16 vectors and the
// dominant one the same way, then an object that frame_objects found to land
// here. The winner gets a least-squares step on a 4x4 block of the 1/2 level
// and is snapped to whole pixels where the full-resolution colours agree at
// least as well there, so exact pans stay byte sharp.
// Coordinates, vectors and least-squares sums stay in FP32.
layout(binding=0) uniform sampler2D previous;     // 1/2 luma
layout(binding=1) uniform sampler2D current;
layout(binding=2) uniform sampler2D previous_rgb; // full-resolution history
layout(binding=3) uniform sampler2D current_rgb;
layout(binding=4) uniform sampler2D field;        // 1/16 vectors
layout(binding=5) uniform sampler2D objects;      // 1/16: object vector, offset of where it lands
layout(location=0) out vec4 motion; // displacement, explained share (+1 for an object), cost; on the motion grid certainty

const VALUE NONE=VALUE(1000.0);
const VALUE4 ONE=VALUE4(1.0);
// Eight taps in output pixels: a rotated square and the corners of the tile.
const vec4 X0=vec4(-1,3,1,-3), Y0=vec4(-3,-1,3,1), X1=vec4(-5,5,-5,5), Y1=vec4(-5,-5,5,5);
vec2 centre;  // of the place written here, in output pixels
VALUE share;  // contrast the last cost explains
VALUE offset; // difference of its means

VALUE4 inside(vec4 x,vec4 y,vec2 h) {
    x+=centre.x; y+=centre.y; h=abs(h);
    return VALUE4(greaterThan(x-h.x,vec4(0.999)))*VALUE4(greaterThan(y-h.y,vec4(0.999)))*
           VALUE4(lessThan(x+h.x,vec4(cfg.extent.x-0.999)))*VALUE4(lessThan(y+h.y,vec4(cfg.extent.y-0.999)));
}
#define OLD(x,y) VALUE(textureLod(previous,(centre-h+vec2(x,y))/cfg.extent,0.0).r)
#define NEW(x,y) VALUE(textureLod(current,(centre+h+vec2(x,y))/cfg.extent,0.0).r)
// Zero-mean absolute difference of the eight taps at displacement D, relative
// to their mean absolute deviation. Half of them have to be inside.
VALUE cost(vec2 D) {
    vec2 h=0.5*D;
    share=offset=VALUE(0.0);
    VALUE4 w0=inside(X0,Y0,h), w1=inside(X1,Y1,h);
    VALUE n=dot(w0+w1,ONE);
    if(n<VALUE(3.5))return NONE;
    VALUE4 a0=VALUE4(OLD(X0.x,Y0.x),OLD(X0.y,Y0.y),OLD(X0.z,Y0.z),OLD(X0.w,Y0.w));
    VALUE4 a1=VALUE4(OLD(X1.x,Y1.x),OLD(X1.y,Y1.y),OLD(X1.z,Y1.z),OLD(X1.w,Y1.w));
    VALUE4 b0=VALUE4(NEW(X0.x,Y0.x),NEW(X0.y,Y0.y),NEW(X0.z,Y0.z),NEW(X0.w,Y0.w));
    VALUE4 b1=VALUE4(NEW(X1.x,Y1.x),NEW(X1.y,Y1.y),NEW(X1.z,Y1.z),NEW(X1.w,Y1.w));
    VALUE r=VALUE(1.0)/n, ma=(dot(w0,a0)+dot(w1,a1))*r, mb=(dot(w0,b0)+dot(w1,b1))*r;
    a0=(a0-ma)*w0; a1=(a1-ma)*w1; b0=(b0-mb)*w0; b1=(b1-mb)*w1;
    VALUE sum=dot(abs(a0-b0)+abs(a1-b1),ONE), spread=VALUE(0.5)*dot(abs(a0)+abs(a1)+abs(b0)+abs(b1),ONE);
    r=VALUE(1.0)/(spread+VALUE(0.004)*n);
    share=max(spread-sum,VALUE(0.0))*r;
    offset=abs(ma-mb);
    return sum*r;
}
// One row of the 4x4 block, taps one texel (two output pixels) apart, and
// the least-squares sums over the nine cells between the taps.
VALUE4 old_row(vec2 h,float y) { return VALUE4(OLD(-3.0,y),OLD(-1.0,y),OLD(1.0,y),OLD(3.0,y)); }
VALUE4 new_row(vec2 h,float y) { return VALUE4(NEW(-3.0,y),NEW(-1.0,y),NEW(1.0,y),NEW(3.0,y)); }
float n; vec3 mean; vec3 square; vec2 slope;
void cells(VALUE4 a0,VALUE4 a1,VALUE4 b0,VALUE4 b1,vec3 w) {
    VALUE4 upper=a0+b0, lower=a1+b1, both=upper+lower, down=lower-upper, change=b0-a0+b1-a1;
    vec3 gx=vec3(both.yzw-both.xyz)*0.25, gy=vec3(down.xyz+down.yzw)*0.25, d=vec3(change.xyz+change.yzw)*0.25;
    vec3 wx=w*gx, wy=w*gy;
    n+=dot(w,vec3(1.0));
    mean+=vec3(dot(wx,vec3(1.0)),dot(wy,vec3(1.0)),dot(w,d));
    square+=vec3(dot(wx,gx),dot(wx,gy),dot(wy,gy));
    slope+=vec2(dot(wx,d),dot(wy,d));
}
vec2 step_at(vec2 D) {
    const vec4 taps=vec4(-3,-1,1,3);
    vec2 h=0.5*D;
    vec4 mx=vec4(greaterThan(centre.x-abs(h.x)+taps,vec4(0.999)))*vec4(lessThan(centre.x+abs(h.x)+taps,vec4(cfg.extent.x-0.999)));
    vec4 my=vec4(greaterThan(centre.y-abs(h.y)+taps,vec4(0.999)))*vec4(lessThan(centre.y+abs(h.y)+taps,vec4(cfg.extent.y-0.999)));
    vec3 column=mx.xyz*mx.yzw, row=my.xyz*my.yzw;
    n=0.0; mean=vec3(0); square=vec3(0); slope=vec2(0);
    VALUE4 a0=old_row(h,-3.0), a1=old_row(h,-1.0), b0=new_row(h,-3.0), b1=new_row(h,-1.0);
    cells(a0,a1,b0,b1,column*row.x);
    a0=old_row(h,1.0); b0=new_row(h,1.0);
    cells(a1,a0,b1,b0,column*row.y);
    a1=old_row(h,3.0); b1=new_row(h,3.0);
    cells(a0,a1,b0,b1,column*row.z);
    if(n<3.5)return vec2(0);
    float r=1.0/n;
    mean*=r;
    vec3 s=square*r-vec3(mean.x*mean.x,mean.x*mean.y,mean.y*mean.y);
    vec2 q=slope*r-mean.xy*mean.z;
    float e=0.02*(s.x+s.z)+4e-6;
    s.xz+=e;
    return 2.0*clamp(vec2(s.y*q.y-s.z*q.x,s.y*q.x-s.x*q.y)/(s.x*s.z-s.y*s.y),-1.0,1.0);
}
// Zero-mean difference of five full-resolution colours, the centre counting
// twice.
VALUE colours(vec2 D) {
    vec2 h=0.5*D, low=centre-abs(h), high=cfg.extent-centre-abs(h);
    if(min(min(low.x,low.y),min(high.x,high.y))<1.499)return NONE;
#define DIFFERENCE(x,y) VALUE3(textureLod(previous_rgb,(centre-h+vec2(x,y))/cfg.extent,0.0).rgb-textureLod(current_rgb,(centre+h+vec2(x,y))/cfg.extent,0.0).rgb)
    VALUE3 c=DIFFERENCE(0.0,0.0), d0=DIFFERENCE(-1.0,-1.0), d1=DIFFERENCE(1.0,-1.0), d2=DIFFERENCE(-1.0,1.0), d3=DIFFERENCE(1.0,1.0);
    VALUE3 m=(c+c+d0+d1+d2+d3)*VALUE(1.0/6.0);
    return dot(VALUE(2.0)*abs(c-m)+abs(d0-m)+abs(d1-m)+abs(d2-m)+abs(d3-m),VALUE3(1.0));
}
vec2 median3(vec2 a,vec2 b,vec2 c) { return max(min(a,b),min(max(a,b),c)); }
// How sure a block is of its vector, from its explained share, and whether two
// vectors are one motion: 1 up to 2 pixels apart, 0 from 4.
float certain(float share) { return clamp((share-0.3)*2.25,0.0,1.0); }
float alike(vec2 a,vec2 b) { a-=b; return clamp(1.333-0.0833*dot(a,a),0.0,1.0); }

void main() {
    vec2 p=gl_FragCoord.xy/cfg.target;
    centre=p*cfg.extent;
    ivec2 size=textureSize(field,0), q=ivec2(p*vec2(size));
    vec2 inner=p*vec2(size)-vec2(q);
    // Dominant motion: median of nine places spread over the picture.
#define PLACE(x,y) ivec2(vec2(x,y)/6.0*vec2(size))
#define SPREAD(x,y) texelFetch(field,PLACE(x,y),0).xyz
    vec3 m0=SPREAD(1,1), m1=SPREAD(3,1), m2=SPREAD(5,1), m3=SPREAD(1,3), m4=SPREAD(3,3), m5=SPREAD(5,3);
    vec3 m6=SPREAD(1,5), m7=SPREAD(3,5), m8=SPREAD(5,5);
    vec2 global=median3(median3(m0.xy,m1.xy,m2.xy),median3(m3.xy,m4.xy,m5.xy),median3(m6.xy,m7.xy,m8.xy));
    bool last=cfg.last>0.5, finer=cfg.target.x>float(size.x);
    int count=last?(finer?4:1):9;
    ivec2 side=ivec2(inner.x<0.5?-1:1,inner.y<0.5?-1:1);
    vec2 D=vec2(0);
    VALUE best=NONE, kept=VALUE(0.0), rank=NONE;
    for(int i=0;i<=count;i++) {
        // The own vector first: it wins ties.
        int k=i==0?4:i<5?i-1:i;
        ivec2 o=last?ivec2(i&1,i>>1)*side:ivec2(k%3,k/3)-1;
        vec2 v=i==count?global:texelFetch(field,clamp(q+o,ivec2(0),size-1),0).xy;
        // Where the picture moves as one, all of them are the same vector.
        if(i>0 && distance(v,D)<0.1)continue;
        VALUE e=cost(v);
        // Close costs go to the dominant motion and to equal brightness.
        VALUE score=min(e,VALUE(1.5))+VALUE(0.03*min(distance(v,global)*0.0625,4.0))+offset;
        if(score<rank) { rank=score; best=e; D=v; kept=share; }
    }
    float object=0.0, whole=0.0;
    if(last) {
        // How sure the picture is as a whole: the mean certainty of the nine
        // places whose vector also holds two blocks to the right or below,
        // within 4 to 8 pixels, so that fast zooms count. Where nothing can
        // be matched, at a cut or beyond the search range, single blocks
        // still look certain by chance, but their neighbours disagree. The
        // network takes it as one of its features.
#define HALF(x,y,dx,dy) 0.5*texelFetch(field,min(PLACE(x,y)+ivec2(dx,dy),size-1),0).xy
#define SURE(m,x,y) whole+=certain(m.z)*max(alike(0.5*m.xy,HALF(x,y,2,0)),alike(0.5*m.xy,HALF(x,y,0,2)));
        SURE(m0,1,1) SURE(m1,3,1) SURE(m2,5,1) SURE(m3,1,3) SURE(m4,3,3) SURE(m5,5,3) SURE(m6,1,5) SURE(m7,3,5) SURE(m8,5,5)
        // The object whose landing place is nearest to this tile.
        vec2 cell=cfg.extent/vec2(size), size_here=cfg.extent/cfg.target, found=vec2(0), land=vec2(0);
        float nearest=1e9;
        for(int i=0;i<35;i++) {
            ivec2 at=q+ivec2(i%7-3,i/7-2);
            if(at!=clamp(at,ivec2(0),size-1))continue;
            vec4 o=texelFetch(objects,at,0);
            vec2 d=(vec2(at)+0.5)*cell+o.zw-centre;
            if(any(greaterThan(abs(d),12.0+0.5*size_here)) || dot(d,d)>=nearest)continue;
            nearest=dot(d,d);
            found=o.xy; land=d;
        }
        // First the object, after its step, where a small one is if it misses
        // the centre of a large tile. Then the step of the winner.
        bool landed=nearest<1e8 && distance(found,D)>1.5;
        vec2 middle=centre, before=D, v;
        VALUE before_cost=best, before_share=kept;
        if(landed) {
            centre+=clamp(land,min(8.0-size_here,0.0),max(size_here-8.0,0.0));
            D=found; best=NONE;
        }
        for(int i=landed?0:2;i<3;i++) {
            // 0: the object's vector, 1: its step, 2: the last step
            if(i==2 && landed) {
                // What lay in front in both images lies in front between them,
                // even where the background fits as well because the object
                // has left this block in both.
                if(best<max(VALUE(0.3),min(before_cost,VALUE(0.4))))object=1.0;
                else { centre=middle; D=before; best=before_cost; kept=before_share; }
            }
            v=D;
            if(i>0)v+=step_at(D);
            VALUE e=cost(v);
            if(i==2?e<=best:e<best) { best=e; D=v; kept=share; }
        }
        v=floor(D+0.5);
        if(v!=D) {
            VALUE snapped=colours(v);
            if(snapped<NONE && snapped<=colours(D))D=v;
        }
    }
    motion=vec4(D,float(kept)+object,last?whole/9.0:float(min(best,VALUE(4.0))));
}
