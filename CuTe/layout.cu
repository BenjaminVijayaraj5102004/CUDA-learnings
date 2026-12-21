#include <cstdio>
#include <cute/layout.hpp>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    // 1. 2D Column-Major: Shape (4, 3), Stride (1, 4)
    // Innermost dim (rows) steps by 1 -> contiguous down each column
    auto col_major = make_layout(make_shape(Int<4>{}, Int<3>{}),
                                 make_stride(Int<1>{}, Int<4>{}));

    // 2. 2D Row-Major: Shape (4, 3), Stride (3, 1)
    // Outermost dim (cols) steps by 1 -> contiguous across each row
    auto row_major = make_layout(make_shape(Int<4>{}, Int<3>{}),
                                 make_stride(Int<3>{}, Int<1>{}));

    printf("=== 1. Column-Major (4, 3):(1, 4) ===\n");
    print_layout(col_major);

    printf("\n=== 2. Row-Major (4, 3):(3, 1) ===\n");
    print_layout(row_major);

    // 3. 3D Layout: Shape (2, 2, 2), Stride (1, 2, 4)
    // Remember: print_layout() only accepts 2D, so use print() for 3D+
    auto layout_3d = make_layout(make_shape(Int<2>{}, Int<2>{}, Int<2>{}),
                                 make_stride(Int<1>{}, Int<2>{}, Int<4>{}));

    printf("\n=== 3. 3D Layout (2, 2, 2):(1, 2, 4) ===\n");
    print(layout_3d);
    printf("\n");

    // Verify the dot-product math directly:
    // (1, 0, 1) -> (1*1) + (0*2) + (1*4) = 5
    printf("Offset at (1, 0, 1) = %d\n", layout_3d(1, 0, 1));

    return 0;
}
