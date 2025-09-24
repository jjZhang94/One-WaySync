#include <stdio.h>
#define N 512  // 定义数组大小

// CUDA Kernel 函数，执行GPU上的加法
__global__ void add(int *a, int *b, int *c) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < N)
        c[index] = a[index] + b[index];
}

int main() {
    int *a, *b, *c;

    // 使用cudaMallocManaged分配Unified Memory
    cudaMallocManaged(&a, N*sizeof(int));
    cudaMallocManaged(&b, N*sizeof(int));
    cudaMallocManaged(&c, N*sizeof(int));

    // 初始化数组a和b
    for (int i = 0; i < N; i++) {
        a[i] = -i;
        b[i] = i * i;
    }

    // 确保所有初始化完成后才启动CUDA核心
    cudaDeviceSynchronize();

    // 执行核函数
    add<<<N/256, 256>>>(a, b, c);

    // 等待GPU完成
    cudaDeviceSynchronize();

    // 打印结果
    for (int i = 0; i < N; i++) {
        printf("%d + %d = %d\n", a[i], b[i], c[i]);
    }

    // 释放内存
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);

    return 0;
}