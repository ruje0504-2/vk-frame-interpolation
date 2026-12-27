#version 450
#ifdef VKFI_MIXED_PRECISION
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUE float16_t
#define VALUE2 f16vec2
#define VALUE3 f16vec3
#define VALUE4 f16vec4
#else
#define VALUE float
#define VALUE2 vec2
#define VALUE3 vec3
#define VALUE4 vec4
#endif
layout(push_constant) uniform Config {
    vec2 target;   // pixel size of the 1/16 field written here
    vec2 extent;   // pixel size of the output stream
    float phase, mode, first, last; // unused here
} cfg;
// Finds small, fast objects the coarse levels cannot see. An object of 20 to
// 60 pixels is one or two texels of the 1/32 level and vanishes in the
// scenery there, so its tiles end up with a vector that matches badly.
// Only tiles whose own vector fails next to scenery that matches well search.
// They take the 4x4 samples of the 1/4 level that the scenery explains worst
// in the newer picture, weigh each by how badly it does, and compare them with
// every place of the older picture within +-88 by +-48 output pixels around
// the scenery's motion. The weights keep background next to the object out of
// it. The three best places are refined to half a sample and compared over
// 8x8 samples; the winner has to beat the others clearly, or it could be any
// piece of a pattern. It also has to have left the place it came from: scenery
// that looks alike by chance is still there.
// At the intermediate time the object is not at this tile but half its
// relative motion away. The result carries that landing offset, and
// frame_propagate offers the vector to the tiles there.
// Tiles that already match, which is most of a picture, cost one fetch.
layout(binding=0) uniform sampler2D previous;  // packed luma, 1/4 .. 1/32
layout(binding=1) uniform sampler2D current;
layout(binding=4) uniform sampler2D field;     // 1/16 vectors: xy, explained share, cost
layout(location=0) out vec4 found;             // object vector, offset of its landing place

const VALUE NONE=VALUE(1000.0);
const VALUE4 ONE=VALUE4(1.0);
const vec4 TAPS=vec4(-1.5,-0.5,0.5,1.5);
vec2 p;
VALUE4 A0,A1,A2,A3,B0,B1,B2,B3;
VALUE4 mx,my;
float n; vec3 mean; vec3 square; vec2 slope;

// A negative first tap can still have a valid neighbour in the
// packed read. Restore its weight without fetching another texel.
void clampFirst(vec2 at,inout VALUE4 a,inout VALUE4 right,inout VALUE4 below) {
    if(at.x<0.5) {
        VALUE t=VALUE(max(at.x+0.5,0.0));
        a.yw=mix(a.xz,a.yw,t);
        below.yw=mix(below.xz,below.yw,t);
    }
    if(at.y<0.5) {
        VALUE t=VALUE(max(at.y+0.5,0.0));
        a.zw=mix(a.xy,a.zw,t);
        right.zw=mix(right.xy,right.zw,t);
    }
}
VALUE4 inside(float c,float h,float size) {
    vec4 low=c-abs(h)+TAPS, high=c+abs(h)+TAPS;
    return VALUE4(greaterThan(low,vec4(0.499)))*VALUE4(lessThan(high,vec4(size-0.499)));
}
// Block cost and least-squares step on the 1/4 level as in frame_refine.
VALUE cost(vec2 D) {
    vec2 size=vec2(textureSize(previous,0)), centre=p*size, h=0.5*D/cfg.extent*size;
    mx=inside(centre.x,h.x,size.x);
    my=inside(centre.y,h.y,size.y);
    VALUE count=dot(mx,ONE)*dot(my,ONE);
    if(count<VALUE(7.5))return NONE;
    vec2 a=(centre-h-1.5)/size, b=(centre+h-1.5)/size, two=2.0/size;
    A0=VALUE4(textureLod(previous,a,0.0)); A1=VALUE4(textureLod(previous,a+vec2(two.x,0.0),0.0));
    A2=VALUE4(textureLod(previous,a+vec2(0.0,two.y),0.0)); A3=VALUE4(textureLod(previous,a+two,0.0));
    B0=VALUE4(textureLod(current,b,0.0)); B1=VALUE4(textureLod(current,b+vec2(two.x,0.0),0.0));
    B2=VALUE4(textureLod(current,b+vec2(0.0,two.y),0.0)); B3=VALUE4(textureLod(current,b+two,0.0));
    if(any(lessThan(centre-abs(h),vec2(2.0)))) {
        clampFirst(centre-h-1.5,A0,A1,A2);
        clampFirst(centre+h-1.5,B0,B1,B2);
    }
    VALUE4 w0=mx.xyxy*my.xxyy, w1=mx.zwzw*my.xxyy, w2=mx.xyxy*my.zzww, w3=mx.zwzw*my.zzww;
    VALUE r=VALUE(1.0)/count;
    VALUE ma=(dot(w0,A0)+dot(w1,A1)+dot(w2,A2)+dot(w3,A3))*r;
    VALUE mb=(dot(w0,B0)+dot(w1,B1)+dot(w2,B2)+dot(w3,B3))*r;
    A0=(A0-ma)*w0; A1=(A1-ma)*w1; A2=(A2-ma)*w2; A3=(A3-ma)*w3;
    B0=(B0-mb)*w0; B1=(B1-mb)*w1; B2=(B2-mb)*w2; B3=(B3-mb)*w3;
    VALUE sum=dot(abs(A0-B0)+abs(A1-B1)+abs(A2-B2)+abs(A3-B3),ONE);
    VALUE spread=VALUE(0.5)*dot(abs(A0)+abs(A1)+abs(A2)+abs(A3)+abs(B0)+abs(B1)+abs(B2)+abs(B3),ONE);
    return sum/(spread+VALUE(0.004)*count);
}
void cells(VALUE4 a0,VALUE4 a1,VALUE4 b0,VALUE4 b1,VALUE rows) {
    VALUE4 upper=a0+b0, lower=a1+b1, both=upper+lower, down=lower-upper, change=b0-a0+b1-a1;
    vec3 w=vec3(mx.xyz*mx.yzw*rows);
    vec3 gx=vec3(both.yzw-both.xyz)*0.25, gy=vec3(down.xyz+down.yzw)*0.25, d=vec3(change.xyz+change.yzw)*0.25;
    vec3 wx=w*gx, wy=w*gy;
    n+=dot(w,vec3(1.0));
    mean+=vec3(dot(wx,vec3(1.0)),dot(wy,vec3(1.0)),dot(w,d));
    square+=vec3(dot(wx,gx),dot(wx,gy),dot(wy,gy));
    slope+=vec2(dot(wx,d),dot(wy,d));
}
vec2 solve() {
    n=0.0; mean=vec3(0); square=vec3(0); slope=vec2(0);
    VALUE4 a1=VALUE4(A0.zw,A1.zw), b1=VALUE4(B0.zw,B1.zw), a2=VALUE4(A2.xy,A3.xy), b2=VALUE4(B2.xy,B3.xy);
    cells(VALUE4(A0.xy,A1.xy),a1,VALUE4(B0.xy,B1.xy),b1,my.x*my.y);
    cells(a1,a2,b1,b2,my.y*my.z);
    cells(a2,VALUE4(A2.zw,A3.zw),b2,VALUE4(B2.zw,B3.zw),my.z*my.w);
    if(n<3.5)return vec2(0);
    float r=1.0/n;
    mean*=r;
    vec3 s=square*r-vec3(mean.x*mean.x,mean.x*mean.y,mean.y*mean.y);
    vec2 q=slope*r-mean.xy*mean.z;
    float e=0.02*(s.x+s.z)+4e-6;
    s.xz+=e;
    return clamp(vec2(s.y*q.y-s.z*q.x,s.y*q.x-s.x*q.y)/(s.x*s.z-s.y*s.y),-1.0,1.0);
}

// Reads of the 1/4 level at x,y in its texels, four samples each.
vec2 level;
VALUE4 edgeQuad(VALUE4 q,vec2 at) {
    if(at.x<0.5)q.yw=mix(q.xz,q.yw,VALUE(max(at.x+0.5,0.0)));
    if(at.y<0.5)q.zw=mix(q.xy,q.zw,VALUE(max(at.y+0.5,0.0)));
    return q;
}
#define OLDER(at) edgeQuad(VALUE4(textureLod(previous,(at)/level,0.0)),at)
#define NEWER(at) edgeQuad(VALUE4(textureLod(current,(at)/level,0.0)),at)
bool outside(vec2 at,float r) { return any(lessThan(at,vec2(r))) || any(greaterThan(at,level-r)); }
// 4x4 samples of the newer picture and what each of them counts.
VALUE4 n0,n1,n2,n3,w0,w1,w2,w3;
// Two quads of the older picture, one below the other: their weighted
// difference as the left and as the right half of the samples.
VALUE2 halves(vec2 at) {
    VALUE4 upper=OLDER(at), lower=OLDER(at+vec2(0.0,2.0));
    return VALUE2(dot(w0,abs(upper-n0))+dot(w2,abs(lower-n2)),dot(w1,abs(upper-n1))+dot(w3,abs(lower-n3)));
}
// The difference around a place.
VALUE remains(vec2 at) { return outside(at,1.5)?NONE:halves(at-1.5).x+halves(at+vec2(0.5,-1.5)).y; }
// The same over 8x8 samples around `at` of the newer picture for an object
// that moves by D relative to the scenery's motion v. With E=D instead of 0 it
// is what the scenery leaves unexplained where the object was.
VALUE wider(vec2 at,vec2 v,vec2 D,vec2 E) {
    float sum=0.0, all=0.0;
    for(int i=0;i<16;i++) {
        vec2 quad=at+vec2(2*(i&3),2*(i>>2))-2.5; // its middle
        if(outside(quad,0.5) || outside(quad-v,0.5) || outside(quad-v-D,0.5) || outside(quad-E,0.5))continue;
        // The energy of a low-contrast patch can be subnormal in FP16.
        vec4 currentQuad=vec4(NEWER(quad-0.5));
        vec4 w=abs(vec4(OLDER(quad-0.5-v))-currentQuad);
        vec4 other=E==vec2(0)?currentQuad:vec4(NEWER(quad-0.5-E));
        sum+=dot(w,abs(vec4(OLDER(quad-0.5-v-D))-other));
        all+=dot(w,w);
    }
    return all>0.0?VALUE(min(sum/all,1000.0)):NONE;
}
// Scores of four places in a row, x samples from the scenery's.
VALUE4 place(VALUE4 e,vec4 x,float y,float from) {
    vec4 far=sqrt(x*x+y*y);
    e*=VALUE4(1.0+0.004*far);
    bvec4 no=bvec4(uvec4(lessThan(far,vec4(1.4)))|uvec4(lessThan(x+from,vec4(1.5)))|uvec4(greaterThan(x+from,vec4(level.x-1.5))));
    return mix(e,VALUE4(NONE),no);
}
VALUE least(VALUE4 e) { return min(min(e.x,e.y),min(e.z,e.w)); }
// The three best places so far: relative motion and score. A place next to
// one of them competes with it, any other one with the worst.
const VALUE FAIR=VALUE(0.8);
vec2 at0,at1,at2;
VALUE3 score;
void enter(vec2 at,VALUE e) {
    // Preserve first-neighbour and worst-slot tie order without serial
    // branches through each of the three slots.
    vec3 dx=abs(vec3(at.x)-vec3(at0.x,at1.x,at2.x));
    vec3 dy=abs(vec3(at.y)-vec3(at0.y,at1.y,at2.y));
    bvec3 near=bvec3(uvec3(lessThan(max(dx,dy),vec3(1.3)))&uvec3(lessThan(score,VALUE3(FAIR))));
    bvec3 worst=greaterThanEqual(score,max(score.yzx,score.zxy));
    uvec3 hit=any(near)?uvec3(near):uvec3(worst);
    hit&=uvec3(1,1-hit.x,1-max(hit.x,hit.y));
    bvec3 take=bvec3(hit&uvec3(lessThan(VALUE3(e),score)));
    score=mix(score,VALUE3(e),take);
    at0=mix(at0,at,bvec2(take.x));
    at1=mix(at1,at,bvec2(take.y));
    at2=mix(at2,at,bvec2(take.z));
}

void main() {
    found=vec4(0,0,1e4,1e4);
    ivec2 tile=ivec2(gl_FragCoord.xy), size=textureSize(field,0);
    if(texelFetch(field,tile,0).w<0.35)return;

    // Where most of 16 places spread over the picture are unsure of their
    // vectors there is no scenery: a cut or chaos.
    float sure=0.0;
    for(int i=0;i<16 && sure<4.0;i++)sure+=clamp((texelFetch(field,(2*ivec2(i&3,i>>2)+1)*size/8,0).z-0.3)*2.25,0.0,1.0);
    if(sure<4.0)return;
    // The scenery here: the best explained vector on two rings around the
    // tile.
    vec3 scenery=vec3(0,0,0.5);
    for(int i=0;i<16;i++) {
        int k=(i&7)+int((i&7)>3);
        ivec2 at=tile+(ivec2(k%3,k/3)-1)*(i<8?1:3);
        if(at!=clamp(at,ivec2(0),size-1))continue;
        vec3 m=texelFetch(field,at,0).xyz;
        if(m.z>scenery.z)scenery=m;
    }
    if(scenery.z<=0.5)return;
    p=gl_FragCoord.xy/cfg.target;
    if(cost(scenery.xy)<VALUE(0.35))return;

    // The place under this tile, of nine two samples apart, where the scenery
    // leaves most of the newer picture unexplained.
    level=vec2(textureSize(current,0));
    vec2 cell=cfg.extent/level, v=scenery.xy/cell, centre=p*level+0.5*v, to=centre;
    VALUE most=VALUE(0.0);
    for(int i=0;i<9;i++) {
        vec2 at=centre+vec2(2*(i%3)-2,2*(i/3)-2);
        if(outside(at,1.5) || outside(at-v,1.5))continue;
        VALUE left=VALUE(0.0);
        for(int k=0;k<4;k++) {
            vec2 quad=at-1.5+vec2(2*(k&1),k&2);
            left+=dot(abs(OLDER(quad-v)-NEWER(quad)),ONE);
        }
        if(i==4)left*=VALUE(1.05);
        if(left>most) { most=left; to=at; }
    }
    if(most<VALUE(0.16))return;
    vec2 from=to-v;
    n0=NEWER(to-1.5); n1=NEWER(to+vec2(0.5,-1.5)); n2=NEWER(to+vec2(-1.5,0.5)); n3=NEWER(to+0.5);
    w0=abs(OLDER(from-1.5)-n0); w1=abs(OLDER(from+vec2(0.5,-1.5))-n1);
    w2=abs(OLDER(from+vec2(-1.5,0.5))-n2); w3=abs(OLDER(from+0.5)-n3);
    // The centre bonus can lift a sum below 0.16 past the gate.
    float energy=dot(vec4(w0),vec4(w0))+dot(vec4(w1),vec4(w1))
                +dot(vec4(w2),vec4(w2))+dot(vec4(w3),vec4(w3));
    if(energy<=0.0)return;
    VALUE norm=VALUE(1.0/energy);
    w0*=norm; w1*=norm; w2*=norm; w3*=norm;

    // Where was that in the older picture? Row by row, eight columns of quads
    // at a time. A place takes its left half from one column and its right
    // half two columns on, so it costs two reads. Farther ones have to be
    // better, and the scenery's own place does not count.
    at0=at1=at2=vec2(0);
    score=VALUE3(FAIR);
    for(int y=-12;y<=12;y++) {
        vec2 row=from+vec2(-23,y);
        if(row.y<1.5 || row.y>level.y-1.5)continue;
        VALUE2 last=VALUE2(NONE);
        for(int i=0;i<6;i++) {
            // No score outside the picture can be accepted. The last two
            // columns must still be produced if the next group needs them.
            float first=from.x+float(8*i-25);
            if(first>level.x-1.5)break;
            if(from.x+float(8*i-16)<1.5)continue;
            vec2 at=row+vec2(8*i,0)-1.5;
            VALUE2 c0=halves(at), c1=halves(at+vec2(1,0)), c2=halves(at+vec2(2,0)), c3=halves(at+vec2(3,0));
            VALUE2 c4=halves(at+vec2(4,0)), c5=halves(at+vec2(5,0)), c6=halves(at+vec2(6,0)), c7=halves(at+vec2(7,0));
            vec4 x0=float(8*i-25)+vec4(0,1,2,3), x1=x0+4.0;
            VALUE4 e0=VALUE4(last,c0.x,c1.x)+VALUE4(c0.y,c1.y,c2.y,c3.y);
            VALUE4 e1=VALUE4(c2.x,c3.x,c4.x,c5.x)+VALUE4(c4.y,c5.y,c6.y,c7.y);
            last=VALUE2(c6.x,c7.x);
            // Distance penalties and border exclusions cannot improve
            // a score. Carry the last two left halves even on a rejection.
            VALUE worst=max(score.x,max(score.y,score.z));
            if(min(least(e0),least(e1))>=worst)continue;
            e0=place(e0,x0,float(y),from.x); e1=place(e1,x1,float(y),from.x);
            // Scores only decrease. Visit possible improvements in their
            // original order without comparing all eight to all three slots.
            VALUE4 bound=VALUE4(worst);
            uvec4 mask=uvec4(lessThan(e0,bound))+16u*uvec4(lessThan(e1,bound));
            uint live=mask.x+2u*mask.y+4u*mask.z+8u*mask.w;
            while(live!=0u) {
                int k=findLSB(live);
                VALUE4 four=k<4?e0:e1;
                VALUE2 two=(k&2)==0?four.xy:four.zw;
                enter(-vec2(8*i-25+k,y),(k&1)==0?two.x:two.y);
                live&=live-1u;
            }
        }
    }
    VALUE best=NONE, second=NONE;
    vec2 D=vec2(0);
    for(int k=0;k<4;k++) {
        // After the three places comes the one that the winner has left: the
        // scenery must not explain it nearly as well.
        bool old=k==3;
        VALUE e=k==0?score.x:k==1?score.y:old?best:score.z, mine=NONE;
        if(e>=FAIR)continue;
        vec2 middle=k==0?at0:k==1?at1:at2, at=old?D:vec2(0);
        for(int i=old?9:0;i<9;i++) {
            vec2 near=middle+0.5*vec2(i%3-1,i/3-1);
            e=remains(from-near);
            if(e<mine) { mine=e; at=near; }
        }
        mine=wider(to,v,at,old?D:vec2(0));
        bool other=old || distance(at,D)>1.5;
        if(mine<best && !old) { if(other)second=best; best=mine; D=at; }
        else if(mine<second && other)second=mine;
    }
    if(best>VALUE(0.45) || best+VALUE(0.02)>VALUE(0.75)*second)return;
    D=scenery.xy+D*cell;
    if(distance(D,scenery.xy)<3.0)return;

    // Least-squares steps, centred where the object is at the intermediate
    // time.
    vec2 here=to*cell, move=vec2(0);
    p=(here-0.5*D)/cfg.extent;
    best=NONE;
    for(int i=0;i<3;i++) {
        VALUE e=cost(D+move);
        if(e>=best)break;
        D+=move; best=e;
        if(i<2)move=solve()*cell;
    }
    found=vec4(D,here-0.5*D-gl_FragCoord.xy*cfg.extent/vec2(size));
}
