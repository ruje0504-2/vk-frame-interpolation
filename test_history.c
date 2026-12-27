#include "vkfi.h"
#include <assert.h>
int main(void) {
    const VkExtent2D sizes[]={{960,540},{1280,720},{1920,1080},{2560,1440}};
    const VkExtent2D grids[]={{120,67},{160,90},{240,135},{320,180}};
    for(unsigned i=0;i<4;i++) {
        VkExtent2D grid=vkfi_grid(sizes[i]);
        assert(grid.width==grids[i].width && grid.height==grids[i].height);
    }
    const unsigned rates[]={20,25,30,40,60,120};
    for(unsigned i=0;i<6;i++) {
        VkfiState t={0};
        unsigned hz=rates[i],target=hz>=60?120:60,n=0;
        for(unsigned j=0;j<=hz;j++)
            n+=vkfi_schedule(&t,1,1000+1000000ull*j/hz,hz,target);
        assert(n+hz==target);
        assert(!vkfi_schedule(&t,2,1020000,hz,target));
        assert(!vkfi_schedule(&t,2,1300000,hz,target));
    }
    /* A cap below the real pace adapts without ever exceeding two images,
     * and a stall or a cut inserts nothing and leaves no debt. */
    {
        VkfiState t={0};
        unsigned n=0,most=0;
        uint64_t at=1000;
        for(unsigned j=0;j<=240;j++,at+=41666) { /* 24 real frames per second under a 30 cap */
            const unsigned k=vkfi_schedule(&t,1,at,30,60);
            n+=k;
            if(k>most)most=k;
        }
        assert(most==2 && n>=350 && n<=362); /* 240 real + n generated fill 10 s at 60 Hz */
        assert(!vkfi_schedule(&t,1,at+150000,30,60));
        assert(vkfi_schedule(&t,1,at+150000+33333,30,60)==1);
    }
    /* Present spacing: 30 real frames per second whose render time jitters.
     * Unguarded, a generated image can follow the previous real one within
     * the same 60 Hz refresh. Guarded, every gap is a whole refresh. */
    {
        uint64_t last[2]={0,0},closest[2]={UINT64_MAX,UINT64_MAX},final[2]={0,0};
        uint32_t seed=12345;
        for(unsigned k=0;k<600;k++) {
            seed=seed*1664525u+1013904223u;
            const uint64_t render=2000+(seed>>8)%13500;
            for(unsigned guarded=0;guarded<2;guarded++) {
                uint64_t ready=1000+33333ull*k+render;
                if(ready<last[guarded])ready=last[guarded];
                if(guarded)ready+=vkfi_present_delay(last[1],ready,60);
                if(last[guarded] && ready-last[guarded]<closest[guarded])closest[guarded]=ready-last[guarded];
                last[guarded]=ready+16666; /* the real frame follows one refresh later */
                final[guarded]=last[guarded];
            }
        }
        assert(closest[0]<4000);
        assert(closest[1]>=16666);
        assert(final[1]<=final[0]+13500); /* bounded by one frame of jitter, never cumulative */
    }
    assert(!vkfi_present_delay(0,5000,60) && !vkfi_present_delay(5000,4000,60) && !vkfi_present_delay(5000,9000,0));
    assert(vkfi_present_delay(5000,9000,60)==12666 && !vkfi_present_delay(5000,30000,60));
    /* Residual blocks per mode, and the stage bits earlier callers rely on. */
    assert(vkfi_blocks(0)==2 && vkfi_blocks(1)==1 && vkfi_blocks(2)==1);
    assert(VKFI_PYRAMID==0 && VKFI_SEARCH==1 && VKFI_REFINE==2 && VKFI_FILTER==3 && VKFI_MIDPOINT==4);
    assert(vkfi_grid_for_mode(sizes[1],1).width==160);
    assert(vkfi_grid_for_mode(sizes[1],2).width==80);
    VkfiState s={0};
    assert(!vkfi_advance(&s,1,1000));
    assert(vkfi_advance(&s,1,34333) && !s.current);
    assert(!vkfi_advance(&s,2,67666));
    assert(!vkfi_advance(&s,2,67666));
    assert(!vkfi_advance(&s,2,200000));
    assert(vkfi_advance(&s,2,250000));
    vkfi_reset(&s);
    assert(!vkfi_advance(&s,2,266666));
    assert(!vkfi_advance(&s,2,2000));
}
