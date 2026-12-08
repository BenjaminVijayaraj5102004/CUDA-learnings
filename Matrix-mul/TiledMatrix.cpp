#include <iostream>
#include <vector>
#include <chrono>
#define TILE_SIZE 16
using namespace std;

void tiled_matrix(const float* alpha , const float* beta , float* c , int N){
    
}



void normal_matrix(const float* alpha , const float* beta , float* c , int N){
    for (int i = 0 ; i < N ; i++){
        for(int j = 0 ; j < N ; j++){
            c[i*N + j] = 0.0f;
            for(int k = 0 ; k < N ; k++){
                c[i*N + j] += a[i*N + k] * b[k*N + j];
            }
        }
    }
}