#include <iostream>

using namespace std;

void matrix_mul(const float* a , const float* b , float* c , int n , int m , int K , int alpha , int beta){
    for (int i = 0 ; i< n ; i++){
        for(int j = 0 ; j< m ; j++){
            float sum = 0.0f;
            for (int k = 0 ; k < K ; k++){
                sum += a[i* K + k]* b[k * m + j];
            }
            c[i * m + j] = (alpha * sum) + (beta * c[i* m + j]);
        }           
    }
}

int main(){
    const int n = 2 , K = 3 ,m = 2;
    float* A = new float[n * K]{1,2,3,4,5,6};
    float* B = new float[K * m]{7,8,9,10,11,12};
    float* C = new float[n * m]{1,1,1,1};

    matrix_mul(A, B, C , n , m , K ,1.0f, 1.0f);


    for (int i = 0 ; i < n ; i++){
        for (int j = 0 ; j < m ; j++){
            cout << C[i * m + j] << "";
        }
        cout << "\n";
    }

    delete[] A;
    delete[] B;
    delete[] C;
    return 0;
}