#include <stdio.h>

__global__ void write_value(int* ptr,int v)
{
    *ptr = v;
}

int main() 
{
    // Requires System-Allocated Memory support
    int* ptr = (int*)malloc(sizeof(int)); 
    *ptr = 2;
    write_value<<<1, 1>>>(ptr, 1);
    // Synchronize required (before, cudaMemcpy was synchronizing) 
    cudaDeviceSynchronize(); 
    printf("value = %d\n", *ptr); 
    free(ptr);
    return 0;
}