#include <cstdio>
#include <cute/layout.hpp>

using namespace cute;

int main() {
    // A: 12 elements mapped with stride 8 down rows, stride 2 across cols
    auto A = make_layout(make_shape(Int<6>{}, Int<2>{}),
                         make_stride(Int<8>{}, Int<2>{}));

    // B: Re-indexes those 12 elements as a (4, 3) row-major view
    auto B = make_layout(make_shape(Int<4>{}, Int<3>{}),
                         make_stride(Int<3>{}, Int<1>{}));

    auto R = composition(A, B);

    printf("A: "); print(A); printf("\n");
    printf("B: "); print(B); printf("\n");
    printf("R = composition(A, B): "); print(R); printf("\n");
    return 0;
}
