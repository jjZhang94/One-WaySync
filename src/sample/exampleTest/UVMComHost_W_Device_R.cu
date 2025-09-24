#include <stdio.h>
#include <stdint.h> // 包含 uintptr_t 定义
#include <unistd.h>

#define TPB 2048

//This code is used for a chunk of memory written only by the host and accessed for the device.

__global__ void writeNumber(char* dataPtr, int* d_array)
{
    
    // for(int i=0; i<99999; i++)
    // {
    //     int cc=0;
    //     for(int m=0; m<9999; m++)
    //     {
    //         if((i%m)== 0)
    //         {
    //             cc++;
    //         }
    //     }
    // }

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx%32 == 0)
    {
        char* tmp = dataPtr + idx * TPB;
        int a = *((int*)tmp);
        a++;
        *(d_array+idx) = a;
        printf("XXX id %d\n", a);
    }
    
    for(int i=0; i<9999; i++)
    {
        int cc=0;
        for(int m=0; m<9999; m++)
        {
            if((i%m)== 0)
            {
                cc++;
                *(d_array+idx) = cc;
            }
        }
    }

    if(idx%32 == 0)
    {
        char* tmp = dataPtr + idx * TPB;
        int a = *((int*)tmp);
        a++;
        *(d_array+idx) = a;
        printf("XXX id %d\n", a);
    }
    // if(idx%32 == 0)
    // {
    //     char* tmp = dataPtr + idx * TPB;
    //     int a = *((int*)tmp);
    //     a++;
    //     *(d_array+idx) = a;
    //     printf("XXX id %d\n", a);
    // }
    // if(idx%32 == 0)
    // {
    //     char* tmp = dataPtr + idx * TPB;
    //     int a = *((int*)tmp);
    //     a++;
    //     *(d_array+idx) = a;
    //     printf("XXX id %d\n", a);
    // }
}

typedef unsigned long long NvU64;
int main()
{
    int currentDeviceID;
    cudaGetDevice(&currentDeviceID);
    printf("current ID %d\n", currentDeviceID);
    char *dataPtr;
    size_t dataSize = 64 * TPB;
    cudaMallocManaged(&dataPtr, dataSize*sizeof(char));
    *((int*)dataPtr) = 11;
    int *d_array;
    cudaError_t err = cudaMalloc((void **)&d_array, 64*sizeof(int));
    cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetReadMostly, currentDeviceID);
    cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
    // cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetAccessedBy, currentDeviceID);
    printf("UVM Address %p\n", dataPtr);
    writeNumber<<<1, 32>>>(dataPtr, d_array);
    sleep(1);
    *((int*)dataPtr) = 14;
    // sleep(1);
    // *((int*)(dataPtr)) = 15;
    cudaDeviceSynchronize();
    
    //printf("modify ptr:%d\n", *(int*)(dataPtr+64));
    cudaFree(d_array);
    cudaFree(dataPtr);

    return 0;
}