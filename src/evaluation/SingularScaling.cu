#include <stdio.h>
#include <stdint.h> // 包含 uintptr_t 定义
#include <unistd.h>
#include "MMUOnCPU.hpp"
#include <cuda_runtime.h>
#include <fstream>

#include <time.h>


//This code is used for a chunk of memory written only by the host and accessed for the device.

/* 
Version 1.1 
In the host, memoryManagement calls the function, allocateMem(), to allocate memory

Version 1.2
add block sychronization
reconstruct the code. users could call the allocateThr and freeThr to call it.
All the scheduling for allocation and free is in the host.
CPU use a number of thread to deal with the allocation and free requests from GPU. ALLOCATIONMANAGEMENTTHREADNUMBER is used for defining how many threads.
Supports multi-kernel allocation. For each kernel, the host allocate an independent memory meta data to manage it and a thread to deal with.

compiler command
nvcc -rdc=true UVMCom.cu MMUOnCPU.cu -lpthread

Version 1.3
add memory pool allocation for samll allocation.

Details: 
Implementing a memory pool in CUDA, where each block manages a portion of the memory for dynamic allocation by its threads, with concurrency and atomic operations to manage memory safely. In this example, each CUDA block manages 256 portions of memory, each 64 bytes in size, stored in global memory.

For each thread check the free blocks in a highly parallel manner, the array which tracks the next free portion for each block is stored as bool array, instead of bits.
Since each element would be checked in parallel.

version 1.3.1
Details:
threads search for free pages randomly keeping from heave sychronization.

add a test:
Each thread repeatedly allocates and frees a number of randomly-sized blocks in random order

version 1.3.2
an optimizaiton of allocateMemoryPoolGPURandomly()
Details:
When free the memory from the thread, the memory portions would not be instantsly free to the block.

version 1.3.3
Details:
add test for CPU-GPU kernel

--------------------------------------------------
Version 2.1
memory allocation is scheduled by UVM interuption
*/


__global__ void writeNumber(char* allocationAddress, char* allocationSize, char* allocationAddressPair, int* d_array, char* memoryAllocationSpace)
{
    ThreadPointersSizeStore store;
    initializeStoreSecond(&store);

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    //init to migrate the allocation Size
    //by reading the allocation size
    if(threadIdx.x % WARP_SIZE == 0)
    {
        char* tmp = allocationSize + blockIdx.x * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_SIZE_4_COM;
        *((int*)tmp) = 0;
    }
    __syncthreads();
    
    // //computing task start
    // for(int i=0; i<999; i++)
    // {
    //     int cc=0;
    //     for(int m=0; m<999; m++)
    //     {
    //         if((i%m)== 0)
    //         {
    //             cc++;
    //             *(d_array+idx) = cc;
    //         }
    //     }
    // }
    int * a;
    a = (int*)allocateSyncbyThr(1024, allocationAddress, allocationAddressPair, allocationSize, &store, memoryAllocationSpace);

    // int* a;
    // for(int i=0; i<8000; i++)
    // {
    //     a = (int*)allocateSyncbyThr(8, allocationAddress, allocationAddressPair, allocationSize, &store, memoryAllocationSpace);
    //     for(int i=0; i<99; i++)
    //     {
    //         int cc=0;
    //         for(int m=0; m<99; m++)
    //         {
    //             if((i%m)== 0)
    //             {
    //                 cc++;
    //                 *(d_array+idx) = cc;
    //             }
    //         }
    //     }
    //     __syncthreads();
    // }
    
    // for(int i=0; i<999; i++)
    // {
    //     int cc=0;
    //     for(int m=0; m<999; m++)
    //     {
    //         if((i%m)== 0)
    //         {
    //             cc++;
    //             *(d_array+idx) = cc;
    //         }
    //     }
    // }
    // int* b = (int*)allocateSyncbyThr(1024, allocationAddress, allocationAddressPair, allocationSize, &store, memoryAllocationSpace);


    //first memory allocation
    // int* a = (int*)allocateSyncbyThr(4096*4096, allocationAddress, allocationAddressPair, allocationSize, d_sizeTotalallocate, &store, memoryAllocationSpace);

    // for(int i=0; i<999; i++)
    // {
    //     int cc=0;
    //     for(int m=0; m<999; m++)
    //     {
    //         if((i%m)== 0)
    //         {
    //             cc++;
    //             *(d_array+idx) = cc;
    //         }
    //     }
    // }

    // int* b = (int*)allocateSyncbyThr(256, allocationAddress, allocationAddressPair, allocationSize, d_sizeTotalallocate, &store, memoryAllocationSpace);

    // for(int i=0; i<999; i++)
    // {
    //     int cc=0;
    //     for(int m=0; m<999; m++)
    //     {
    //         if((i%m)== 0)
    //         {
    //             cc++;
    //             *(d_array+idx) = cc;
    //         }
    //     }
    // }

    // int* c = (int*)allocateSyncbyThr(1024, allocationAddress, allocationAddressPair, allocationSize, d_sizeTotalallocate, &store, memoryAllocationSpace);

    //finished

    // if(threadIdx.x % WARP_SIZE == 0)
    // {
    //     char* tmp = allocationSize + blockIdx.x * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_SIZE_4_COM;
    //     *((int*)tmp) = blockIdx.x + 5;
    // }

    // __syncthreads();
    
    // //read allocation address fault page
    // if(threadIdx.x % WARP_SIZE == 0)
    // {
    //     char* tmp = allocationAddress + blockIdx.x * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_ADDRESS_4_COM;
    //     int a = *((int*)tmp);
    //     //distribute the adress
        
    //     a++;
    //     *(d_array+idx) = a;
    //     //printf("allocation address is %llu \n", tmp);
    //     printf("XXX id %d\n", a);
    // }
    // __syncthreads();
    // //read address pair
    // if(threadIdx.x == 0)
    // {
    //     char* tmp = allocationAddressPair + blockIdx.x * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK;
    //     int a = *((int*)tmp);
    //     //distribute the adress
    //     a++;
    //     *(d_array+idx) = a;
    // }

    // //memory allocation end

    // //the task continues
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
    
    // //Second memory allocation
    // //write allocation Size
    // if(threadIdx.x % WARP_SIZE == 0)
    // {
    //     char* tmp = allocationSize + blockIdx.x * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_SIZE_4_COM;
    //     *((int*)tmp) = blockIdx.x + 15;
    // }
    // __syncthreads();

    // //read allocation address fault page
    // if(threadIdx.x % WARP_SIZE == 0)
    // {
    //     char* tmp = allocationAddress + blockIdx.x * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_ADDRESS_4_COM;
    //     int a = *((int*)tmp);
    //     //distribute the adress
    //     for(int i=0; i<99; i++)
    //     {
    //         int cc=0;
    //         for(int m=0; m<99; m++)
    //         {
    //             if((i%m)== 0)
    //             {
    //                 cc++;
    //                 *(d_array+idx) = cc;
    //             }
    //         }
    //     }
    //     a++;
    //     *(d_array+idx) = a;
    //     //printf("allocation address is %llu \n", tmp);
    //     printf("Second allocation id %d\n", a);
    // }
    // __syncthreads();
    // //read address pair
    // if(threadIdx.x == 0)
    // {
    //     char* tmp = allocationAddressPair + blockIdx.x * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK;
    //     int a = *((int*)tmp);
    //     //distribute the adress
    //     a++;
    //     *(d_array+idx) = a;
    // }
}

typedef unsigned long long NvU64;
int main()
{
    //set a runing device
    int currentDeviceID;
    cudaGetDevice(&currentDeviceID);
    printf("current ID %d\n", currentDeviceID);

    //init space for allocation size, pairs and allocation address.
    size_t dataSize = SYNCMALLOC_ALLOCSIZE_PAGE_4_TOTAL;    
    int *d_array;
    cudaError_t err = cudaMalloc((void **)&d_array, BLOCKSIZE*BLOCKNUMBER*sizeof(int)/WARP_SIZE);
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
    for(int i=0; i<BLOCKNUMBER; i++)
    {
        //each block has BLOCKSIZE/warpsize addresses.
        int *tmpSize =  (int*)(allocationSize + i * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK);
        int *tmpAddress =  (int*)(allocationAddress + i * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK);
        int *tmpAddressPair =  (int*)(allocationAddressPair + i * SYNCMALLOC_ALLOCADDR_PAGE_4_BLOCK);
        int addressNumberinBlock = BLOCKSIZE/WARP_SIZE;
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

    // //init memory management data in GPU for warp allocation management
    // int* d_sizeTotalallocate;
    // cudaMalloc(&d_sizeTotalallocate, sizeof(int)*BLOCKNUMBER*MAX_SECOND_ALLOCATE/WARP_SIZE);
    // int h_sizeTotalallocate[BLOCKNUMBER*MAX_SECOND_ALLOCATE/WARP_SIZE];
    // for(int i = 0; i < BLOCKNUMBER*MAX_SECOND_ALLOCATE/WARP_SIZE; i++)
    // {
    //     h_sizeTotalallocate[i] = 0;
    // }
    // cudaMemcpy(d_sizeTotalallocate, &h_sizeTotalallocate, sizeof(int)*BLOCKNUMBER*MAX_SECOND_ALLOCATE/WARP_SIZE, cudaMemcpyHostToDevice);

    //memcpy(allocationAddress+4, &allocationSize, 8);
    //memcpy((allocationAddressPair+4), &allocationAddress, 8);
    // printf("allocationAddress pointers %p\n", allocationAddress);
    // printf("allocationSize pointers %p\n", allocationSize);
    // printf("allocationAddressPair pointers %p\n", allocationAddressPair);
    
    //init memory allocation space
    char* memoryAllocationSpace;
    long long size = 1024LL*1024LL*1024LL * 256ULL;
    cudaMallocManaged(&memoryAllocationSpace, size);

    //create event for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, 0);

    writeNumber<<<BLOCKNUMBER, BLOCKSIZE>>>(allocationAddress, allocationSize, allocationAddressPair, d_array, memoryAllocationSpace);
    cudaDeviceSynchronize();
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    // timing
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %.3f ms\n", milliseconds);
    
    std::ofstream log("kernel_time.log", std::ios::app);  // append
    if (log.is_open()) {
        log << milliseconds << " ";
        log.close();
    } else {
        fprintf(stderr, "Failed to open log file\n");
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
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
    
    //printf("modify ptr:%d\n", *(int*)(dataPtr+64));
    cudaFree(d_array);
    // cudaFree(d_sizeTotalallocate);
    cudaFree(allocationAddressPair);
    cudaFree(allocationSize);
    cudaFree(allocationAddress);

    return 0;
}

