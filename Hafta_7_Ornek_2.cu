#include <iostream>
#include <chrono>
using namespace std;

#define N 1000000

__global__ void multiply(int *a, int *b, int *c) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if(i < N) {
        c[i] = a[i] * b[i];
    }
}

int main() { 
    int *a = new int[N];
    int *b = new int[N];
    int *c_cpu = new int[N];
    int *c_gpu = new int[N];

    int *d_a, *d_b, *d_c;

    for(int i = 0; i < N; i++) {
        a[i] = i;
        b[i] = i;
    }

    // CPU HESAPLAMA
    auto start = chrono::high_resolution_clock::now();
    for(int i = 0; i < N; i++) {
        c_cpu[i] = a[i] * b[i];
    }
    auto end = chrono::high_resolution_clock::now();
    cout << "CPU Time: "
         << chrono::duration<double>(end - start).count()
         << endl;

    cudaMalloc(&d_a, N * sizeof(int));
    cudaMalloc(&d_b, N * sizeof(int));
    cudaMalloc(&d_c, N * sizeof(int));

    cudaMemcpy(d_a, a, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, N * sizeof(int), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads; 

    start = chrono::high_resolution_clock::now();

    multiply<<<blocks, threads>>>(d_a, d_b, d_c);

    cudaDeviceSynchronize();

    end = chrono::high_resolution_clock::now();

    cout << "GPU Time: "
         << chrono::duration<double>(end - start).count()
         << endl;

    cudaMemcpy(c_gpu, d_c, N * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_a);
    cudaFree(d_b);  
    cudaFree(d_c);
}