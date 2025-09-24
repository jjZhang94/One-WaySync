#include <stdio.h>
#include <stdint.h> // 包含 uintptr_t 定义
#include <unistd.h>

#define TPB 2048
#define SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK 4096
#define SYNCMALLOC_ALLOCSIZE_PAGE_4_TOTAL 2*1024*1024
#define SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK 4096
#define SYNCMALLOC_ALLOCADDR_PAGE_4_TOTAL 2*1024*1024

#define ALLOCATION_SIZE_4_COM 4
#define ALLOCATION_ADDRESS_4_COM 4

#define blockSize 1024
#define blockNumber 4
#define WARP_SIZE 32

//This code is used for a chunk of memory written only by the host and accessed for the device.

__global__ void writeNumber(char* allocationAddress, char* allocationSize, char* allocationAddressPair, int* d_array)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    //init to migrate the allocation Size
    //caculate the allocation size
    if(threadIdx.x % WARP_SIZE == 0)
    {
        char* tmp = allocationSize + blockIdx.x * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_SIZE_4_COM;
        *((int*)tmp) = 0;
    }
    __syncthreads();
    //computing task start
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

    //first memory allocation
    //write allocation Size
    if(threadIdx.x % WARP_SIZE == 0)
    {
        char* tmp = allocationSize + blockIdx.x * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_SIZE_4_COM;
        *((int*)tmp) = blockIdx.x + 5;
    }

    __syncthreads();
    //read allocation address fault page
    if(threadIdx.x % WARP_SIZE == 0)
    {
        char* tmp = allocationAddress + blockIdx.x * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_ADDRESS_4_COM;
        int a = *((int*)tmp);
        //distribute the adress
        
        a++;
        *(d_array+idx) = a;
        //printf("allocation address is %llu \n", tmp);
        printf("XXX id %d\n", a);
    }
    __syncthreads();
    //read address pair
    if(threadIdx.x == 0)
    {
        char* tmp = allocationAddressPair + blockIdx.x * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK;
        int a = *((int*)tmp);
        //distribute the adress
        a++;
        *(d_array+idx) = a;
    }

    //memory allocation end

    //the task continues
    for(int i=0; i<99; i++)
    {
        int cc=0;
        for(int m=0; m<99; m++)
        {
            if((i%m)== 0)
            {
                cc++;
                *(d_array+idx) = cc;
            }
        }
    }
    
    //Second memory allocation
    //write allocation Size
    if(threadIdx.x % WARP_SIZE == 0)
    {
        char* tmp = allocationSize + blockIdx.x * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_SIZE_4_COM;
        *((int*)tmp) = blockIdx.x + 15;
    }
    __syncthreads();

    //read allocation address fault page
    if(threadIdx.x % WARP_SIZE == 0)
    {
        char* tmp = allocationAddress + blockIdx.x * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_ADDRESS_4_COM;
        int a = *((int*)tmp);
        //distribute the adress
        for(int i=0; i<99; i++)
        {
            int cc=0;
            for(int m=0; m<99; m++)
            {
                if((i%m)== 0)
                {
                    cc++;
                    *(d_array+idx) = cc;
                }
            }
        }
        a++;
        *(d_array+idx) = a;
        //printf("allocation address is %llu \n", tmp);
        printf("Second allocation id %d\n", a);
    }
    __syncthreads();
    //read address pair
    if(threadIdx.x == 0)
    {
        char* tmp = allocationAddressPair + blockIdx.x * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK;
        int a = *((int*)tmp);
        //distribute the adress
        a++;
        *(d_array+idx) = a;
    }
}

typedef unsigned long long NvU64;
int main()
{
    int currentDeviceID;
    cudaGetDevice(&currentDeviceID);
    printf("current ID %d\n", currentDeviceID);
    size_t dataSize = SYNCMALLOC_ALLOCSIZE_PAGE_4_TOTAL;    
    int *d_array;
    cudaError_t err = cudaMalloc((void **)&d_array, blockSize*blockNumber*sizeof(int)/WARP_SIZE);
    char *allocationSize;
    cudaMallocManaged(&allocationSize, dataSize*sizeof(char));
    char *allocationAddress;
    cudaMallocManaged(&allocationAddress, dataSize*sizeof(char));
    char *allocationAddressPair;
    cudaMallocManaged(&allocationAddressPair, dataSize*sizeof(char));
    
    
    cudaMemAdvise(allocationAddress, dataSize, cudaMemAdviseSetReadMostly, currentDeviceID);
    cudaMemAdvise(allocationAddress, dataSize, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
    // cudaMemAdvise(allocationAddress, dataSize, cudaMemAdviseSetAccessedBy, currentDeviceID);
    cudaMemAdvise(allocationAddressPair, dataSize, cudaMemAdviseSetReadMostly, currentDeviceID);
    cudaMemAdvise(allocationAddressPair, dataSize, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
    
    
    //*((int*)allocationSize) = -1;

    cudaMemAdvise(allocationSize, dataSize, cudaMemAdviseSetReadMostly, cudaCpuDeviceId);
    cudaMemAdvise(allocationSize, dataSize, cudaMemAdviseSetPreferredLocation, currentDeviceID);
    cudaMemAdvise(allocationSize, dataSize, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId);

    //according to the blcok number, init allocation size, address and pair
    for(int i=0; i<blockNumber; i++)
    {
        //each block has blocksize/warpsize addresses.
        int *tmpSize =  (int*)(allocationSize + i * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK);
        int *tmpAddress =  (int*)(allocationAddress + i * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK);
        int *tmpAddressPair =  (int*)(allocationAddressPair + i * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK);
        int addressNumberinBlock = blockSize/WARP_SIZE;
        for(int j = 0; j<addressNumberinBlock; j++)
        {
            *tmpSize = -1;
            *tmpAddress = -1;
            *tmpAddressPair = -1;
            tmpSize++;
            tmpAddress++;
            tmpAddressPair++;
        }
    }

    //memcpy(allocationAddress+4, &allocationSize, 8);
    //memcpy((allocationAddressPair+4), &allocationAddress, 8);
    printf("allocationAddress pointers %p\n", allocationAddress);
    printf("allocationSize pointers %p\n", allocationSize);
    printf("allocationAddressPair pointers %p\n", allocationAddressPair);
    writeNumber<<<blockNumber, blockSize>>>(allocationAddress, allocationSize, allocationAddressPair, d_array);
    // sleep(1);
    // int cc = 0;
    // while(1)
    // {
    //     int a1 = *((int*)allocationSize);
    //     //int a2 = *((int*)(allocationSize + WARP_SIZE * TPB));
    //     //printf("count: %d, data1:%d, data2:%d \n", cc, a1, a2);
    //     if(cc>9000000||a1==14)
    //     {
    //         printf("finish count: %d, data1:%d \n", cc, a1);
    //         break;
    //     }
    //     sleep(0.01);
    //     cc++;
    // }
    // *((int*)dataPtr) = 14;
    // *((int*)(dataPtr)) = 15;
    cudaDeviceSynchronize();
    
    //printf("modify ptr:%d\n", *(int*)(dataPtr+64));
    cudaFree(d_array);
    cudaFree(allocationSize);
    cudaFree(allocationAddress);

    return 0;
}