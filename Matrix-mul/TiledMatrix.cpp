#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm> // for std::min

#define TILE_SIZE 32
using namespace std;

void normal_matrix(const float* alpha, const float* beta, float* c, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += alpha[i * N + k] * beta[k * N + j];
            }
            c[i * N + j] = sum;
        }
    }
}

void tiled_matrix(const float* alpha, const float* beta, float* c, int N) {
    for (int i1 = 0; i1 < N; i1 += TILE_SIZE) {
        for (int j1 = 0; j1 < N; j1 += TILE_SIZE) {
            for (int k1 = 0; k1 < N; k1 += TILE_SIZE) {

                int i_max = min(i1 + TILE_SIZE, N);
                int j_max = min(j1 + TILE_SIZE, N);
                int k_max = min(k1 + TILE_SIZE, N);

                for (int i = i1; i < i_max; i++) {
                    for (int j = j1; j < j_max; j++) {
                        float sum = c[i * N + j];
                        for (int k = k1; k < k_max; k++) {
                            sum += alpha[i * N + k] * beta[k * N + j];
                        }
                        c[i * N + j] = sum;
                    }
                }
            }
        }
    }
}

int main() {
    int N = 1 << 10; // 1024
    int size = N * N;

    vector<float> alpha(size, 1.0f);
    vector<float> beta(size, 2.0f);
    vector<float> c_naive(size, 0.0f);
    vector<float> c_tiled(size, 0.0f);

    // 1. Naive Matrix Multiplication
    auto start_naive = chrono::high_resolution_clock::now();
    normal_matrix(alpha.data(), beta.data(), c_naive.data(), N);
    auto end_naive = chrono::high_resolution_clock::now();
    auto naive_ms = chrono::duration_cast<chrono::milliseconds>(end_naive - start_naive).count();

    // 2. Tiled Matrix Multiplication
    auto start_tiled = chrono::high_resolution_clock::now();
    tiled_matrix(alpha.data(), beta.data(), c_tiled.data(), N);
    auto end_tiled = chrono::high_resolution_clock::now();
    auto tiled_ms = chrono::duration_cast<chrono::milliseconds>(end_tiled - start_tiled).count();

    // Results & Verification
    cout << "Expected value: " << 2.0f * N << "\n\n";
    cout << "Naive Time: " << naive_ms << " ms | c[0] = " << c_naive[0] << " | c[last] = " << c_naive[size - 1] << "\n";
    cout << "Tiled Time: " << tiled_ms << " ms | c[0] = " << c_tiled[0] << " | c[last] = " << c_tiled[size - 1] << "\n";

    if (tiled_ms > 0) {
        cout << "Speedup: " << static_cast<double>(naive_ms) / tiled_ms << "x\n";
    }

    return 0;
}