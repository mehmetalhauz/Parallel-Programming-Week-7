#include <iostream>
using namespace std;

#define N 4

__global__ void matrixAdd(int *a, int *b, int *c) {
    int row = threadIdx.y;
    int col = threadIdx.x;

    int index = row * N + col;

    c[index] = a[index] + b[index];
}

int main() { 
    int size = N * N * sizeof(int);

    int a[N][N], b[N][N], c[N][N];

    int *d_a, *d_b, *d_c;

    for (int i = 0; i < N; i++) { 
        for (int j = 0; j < N; j++) { 
            a[i][j] = i;
            b[i][j] = j;
        }
    }

    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

    dim3 threads(N, N);

    matrixAdd<<<1, threads>>>(d_a, d_b, d_c);

    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);

    for (int i = 0; i < N; i++) { 
        for (int j = 0; j < N; j++) {
            cout << c[i][j] << " ";
        }
        cout << endl;

    }
}