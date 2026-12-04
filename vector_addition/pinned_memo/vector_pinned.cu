#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <vector>

using std::begin;
using std::end;
using std::copy;
using std::cout;
using std::generate;
using std::vector;


__global__ void vectoradd(int* a ,int* b , int* c ,int n){
    
    int tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    
    if(tid < n){
        c[tid] = a[tid] + b[tid];
    }
}

void verfiy_result(int *a , int *b ,int *c ,int n){
    for (int i =0 ; i< n ; i++){
        assert(c[i] == a[i] + b[i]);
    }
}


int main(){
    constexpr int n = 1 << 26 ;

    size_t bytes  = n * sizeof(int);

    int *h_a , *h_b , *h_c;

    cudaMallocHost(&h_a , bytes);
    cudaMallocHost(&h_b , bytes);
    cudaMallocHost(&h_c , bytes);

    for(int i = 0 ; i< n ; i++){
        h_a[i] = rand() % 100;
        h_b[i] = rand() % 100;
    }

    int *d_a , *d_b , *d_c;
    cudaMalloc(&d_a , bytes);
    cudaMalloc(&d_b , bytes);
    cudaMalloc(&d_c , bytes);


    cudaMemcpy(d_a , h_a , bytes , cudaMemcpyHostToDevice);
    cudaMemcpy(d_b , h_b , bytes , cudaMemcpyHostToDevice);


    int nums_thread = 1 << 10;

    int nums_block = (n + (nums_thread -1)) / nums_thread;

    vectoradd <<<nums_block , nums_thread>>> (d_a , d_b ,d_c , n);

    cudaMemcpy(h_c ,d_c ,bytes , cudaMemcpyDeviceToHost);

    verfiy_result(h_a , h_b , h_c , n);

    cudaFreeHost(h_a);
    cudaFreeHost(h_b);
    cudaFreeHost(h_c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    cout << "Vector addition completed successfully!" << std::endl;

    return 0;
}