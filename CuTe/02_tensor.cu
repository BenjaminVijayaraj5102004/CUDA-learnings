#include <cstdio>
#include <vector>
#include <cute/tensor.hpp> // Notice: tensor.hpp includes layout.hpp automatically

using namespace cute;

int main() {
    // 1. Allocate a 4x6 matrix (24 floats) filled with 0..23
    std::vector<float> data(24);
    for (int i = 0; i < 24; ++i) data[i] = float(i);

    // 2. Wrap pointer + column-major layout (4, 6) : (1, 4) into a Tensor
    auto layout = make_layout(make_shape(Int<4>{}, Int<6>{}),
                              make_stride(Int<1>{}, Int<4>{}));
    auto T = make_tensor(data.data(), layout);

    printf("Full Tensor T(2, 3) = %.0f\n", T(2, 3)); // 2*1 + 3*4 = 14

    // 3. Slice row 1 across all columns using '_'
    auto row1 = T(1, _);
    printf("Row 1 layout: "); print(row1.layout()); printf("\n");
    printf("Row 1 elements: ");
    for (int j = 0; j < size(row1); ++j) printf("%.0f ", row1(j));
    printf("\n\n");

    // 4. Tile into 2x2 tiles using tiled_divide -> ((2,2), 2, 3)
    auto tiled_T = zipped_divide(T, make_tile(Int<2>{}, Int<2>{}));
    // Grab tile (1, 2) -> bottom-right 2x2 tile
    auto my_tile = tiled_T(_, make_coord(1, 2));

    printf("Tile (1,2) layout: "); print(my_tile.layout()); printf("\n");
    printf("Tile (1,2) values:\n");
    print_tensor(my_tile); // CuTe's built-in pretty printer!

    return 0;
}
