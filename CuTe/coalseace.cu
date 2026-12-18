#include <cstdio>
#include <cute/layout.hpp>

using namespace cute;

int main() {
    // 1. Contiguous nested layout -> collapses to 12:1
    auto a = make_layout(make_shape(make_shape(Int<2>{}, Int<2>{}), Int<3>{}),
                         make_stride(make_stride(Int<1>{}, Int<2>{}), Int<4>{}));

    // 2. Non-contiguous (padded) layout -> CANNOT fully collapse
    auto b = make_layout(make_shape(Int<2>{}, Int<4>{}),
                         make_stride(Int<1>{}, Int<4>{}));

    printf("a original:  "); print(a); printf("\n");
    printf("a coalesced: "); print(coalesce(a)); printf("\n\n");

    printf("b original:  "); print(b); printf("\n");
    printf("b coalesced: "); print(coalesce(b)); printf("\n");
    return 0;
}
