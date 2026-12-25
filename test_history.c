#include "vkfi.h"
#include <assert.h>
int main(void) {
    const VkExtent2D sizes[]={{960,540},{1280,720},{1920,1080},{2560,1440}};
    const VkExtent2D grids[]={{120,68},{160,90},{240,135},{320,180}};
    for(unsigned i=0;i<4;i++) {
        VkExtent2D grid=vkfi_grid(sizes[i]);
        assert(grid.width==grids[i].width && grid.height==grids[i].height);
    }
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
