#include <cstdio>
#include <cute/layout.hpp>

using namespace cute;

int main() {

    auto L1 = make_layout(
        make_shape(make_shape(Int<2>{}, Int<3>{}), Int<2>{}),
        make_stride(make_stride(Int<1>{}, Int<2>{}), Int<6>{})
    );
    printf("Q1 coalesce: "); print(coalesce(L1)); printf("\n");


    auto L2 = make_layout(make_shape(Int<2>{}, Int<3>{}) , make_stride(Int<2>{}, Int<8>{}));
    printf("Q2 coalesce: "); print(coalesce(L2)); printf("\n");

    auto A = make_layout(make_shape(Int<4>{}, Int<3>{}), make_stride(Int<1>{}, Int<16>{}));
    auto B = make_layout(make_shape(Int<2>{}, Int<3>{}), make_stride(Int<2>{}, Int<4>{}));
    printf("Q3 composition: "); print(composition(A, B)); printf("\n");

 
    auto buf  = make_layout(make_shape(Int<24>{}), make_stride(Int<1>{}));
    auto tile = make_layout(make_shape(Int<6>{}), make_stride(Int<1>{}));
    auto R = logical_divide(buf, tile);
    printf("Q4 logical_divide: "); print(R); printf("\n");
    printf("Q4 R(4, 2) = %d\n", R(4, 2));

    return 0;
}
