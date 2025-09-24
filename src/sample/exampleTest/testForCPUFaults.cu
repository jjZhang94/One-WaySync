#include <stdio.h>
#include <stdint.h> // 包含 uintptr_t 定义
#include <unistd.h>

#define TPB 2048
#define blockSize 1

//This code is used for a chunk of memory written only by the host and accessed for the device.

__global__ void writeNumber(char* allocationAddress,char* allocationAddressPair, int* d_array)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // for(int i=0; i<9999; i++)
    // {
    //     int cc=0;
    //     for(int m=0; m<9999; m++)
    //     {
    //         if((i%m)== 0)
    //         {
    //             cc++;
    //             *(d_array+idx) = cc;
    //         }
    //     }
    // }

    //read allocationAddress first time
    if(idx%32 == 0)
    {
        char* tmp = allocationAddress + idx * TPB;
        int a = *((int*)tmp);
        a++;
        *(d_array+idx) = a;
        printf("XXX id %d\n", a);
    }

    // for(int i=0; i<99; i++)
    // {
    //     int cc=0;
    //     for(int m=0; m<99; m++)
    //     {
    //         if((i%m)== 0)
    //         {
    //             cc++;
    //             *(d_array+idx) = cc;
    //         }
    //     }
    // }

    //read allocationAddressPair first time
    if(idx%32 == 0)
    {
        char* tmp = allocationAddressPair + idx * TPB;
        int a = *((int*)tmp);
        a++;
        *(d_array+idx) = a;
        printf("XXX id %d\n", a);
    }
    // for(int i=0; i<9999; i++)
    // {
    //     int cc=0;
    //     for(int m=0; m<9999; m++)
    //     {
    //         if((i%m)== 0)
    //         {
    //             cc++;
    //             *(d_array+idx) = cc;
    //         }
    //     }
    // }
    //read allocationAddress second time
    if(idx%32 == 0)
    {
        char* tmp = allocationAddress + idx * TPB;
        int a = *((int*)tmp);
        a++;
        *(d_array+idx) = a;
        printf("XXX id %d\n", a);
    }
    
    // for(int i=0; i<9999; i++)
    // {
    //     int cc=0;
    //     for(int m=0; m<9999; m++)
    //     {
    //         if((i%m)== 0)
    //         {
    //             cc++;
    //             *(d_array+idx) = cc;
    //         }
    //     }
    // }
    // if(idx%32 == 0)
    // {
    //     char* tmp = allocationAddress + idx * TPB;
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
    size_t dataSize = blockSize * TPB;    
    int *d_array;
    cudaError_t err = cudaMalloc((void **)&d_array, blockSize*sizeof(int));
    char *allocationAddressPair;
    cudaMallocManaged(&allocationAddressPair, dataSize*sizeof(char));
    char *allocationAddress;
    cudaMallocManaged(&allocationAddress, dataSize*sizeof(char));
    
    cudaMemAdvise(allocationAddress, dataSize, cudaMemAdviseSetReadMostly, currentDeviceID);
    cudaMemAdvise(allocationAddress, dataSize, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
    // cudaMemAdvise(allocationAddress, dataSize, cudaMemAdviseSetAccessedBy, currentDeviceID);

    cudaMemAdvise(allocationAddressPair, dataSize, cudaMemAdviseSetReadMostly, currentDeviceID);
    cudaMemAdvise(allocationAddressPair, dataSize, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
    // cudaMemAdvise(allocationAddressPair, dataSize, cudaMemAdviseSetAccessedBy, currentDeviceID);

    *((int*)allocationAddress) = 1;
    *((int*)allocationAddressPair) = 100;
    memcpy((allocationAddressPair+4), &allocationAddress, 8);
    printf("allocationAddress pointers in pair %p\n", *((void**)(allocationAddressPair+4)));
    printf("allocationAddress pointers %p\n", allocationAddress);
    printf("allocationAddressPair pointers %p\n", allocationAddressPair);
    writeNumber<<<1, blockSize>>>(allocationAddress, allocationAddressPair, d_array);
    // sleep(1);
    // int cc = 0;
    // while(1)
    // {
    //     int a1 = *((int*)allocationAddressPair);
    //     //int a2 = *((int*)(allocationAddressPair + 32 * TPB));
    //     //printf("count: %d, data1:%d, data2:%d \n", cc, a1, a2);
    //     if(a1 == 14)
    //     {
    //         printf("count: %d, data1:%d \n", cc, a1);
    //         break;
    //     } 
    //     cc++;
    // }
    // *((int*)allocationAddress) = 14;
    // *((int*)(dataPtr)) = 15;
    cudaDeviceSynchronize();
    
    //printf("modify ptr:%d\n", *(int*)(dataPtr+64));
    cudaFree(d_array);
    cudaFree(allocationAddressPair);
    cudaFree(allocationAddress);

    return 0;
}