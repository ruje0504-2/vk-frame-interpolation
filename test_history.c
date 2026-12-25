#include "vkfi.h"
#include <assert.h>
int main(void) {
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
