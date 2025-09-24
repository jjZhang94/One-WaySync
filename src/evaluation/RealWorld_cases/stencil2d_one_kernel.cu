#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <unistd.h>
#include "MMUOnCPU.hpp"
#include <fstream>

#include <time.h>


//nvcc -O2 -std=c++14 -arch=sm_70 -rdc=true stencil2d_one_kernel.cu MMUOnCPU.cu -lpthread -o gcn_infer
//==================== 可调宏（规模 / 网格 / 堆） ====================//
// 让输入 / 输出各 ~512 MiB，总 ~1 GiB：
// 选 NX*NY = 134,217,728 ( = 16,384 * 8,192 )，float 4B → 512 MiB
#define NX  (16384u*8)
#define NY  8192u

// 网格配置（仅 x 维）
#define BLOCK_SIZE_X  1024
#define GRID_SIZE_X   16

// 每线程 device 端动态内存（仅示例少量 scratch）
#define THREAD_SCRATCH_BYTES  512

// device 端 malloc 堆大小
#define DEVICE_HEAP_BYTES  (256ULL << 20)  // 256 MiB
//===================================================================//

static inline void ck(cudaError_t e, const char* msg){
    if (e != cudaSuccess){
        fprintf(stderr, "CUDA Error: %s : %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ inline uint32_t xorshift32(uint32_t &s){
    uint32_t x = s; x ^= x<<13; x ^= x>>17; x ^= x<<5; s = x; return x;
}

//---------------- 单 kernel：随机初始化 + 2D stencil -----------------//
__global__ void InitAndStencil2DOneKernel(
    float* __restrict__ in,     // [NY * NX]
    float* __restrict__ out,    // [NY * NX]
    uint32_t nx, uint32_t ny,
    char* allocationAddress, char* allocationSize, char* allocationAddressPair, int* d_array, char* memoryAllocationSpace
){
    /*start one-waySync*/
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
    /*end one-waySync*/


    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t gsz = gridDim.x * blockDim.x;
    const uint64_t Ntot = (uint64_t)nx * (uint64_t)ny;

    // 每线程动态内存（示例 scratch）
    float* acc1 = (float*)allocateSyncbyThr(THREAD_SCRATCH_BYTES, allocationAddress, allocationAddressPair, allocationSize, &store, memoryAllocationSpace);
    void* scratch = malloc(THREAD_SCRATCH_BYTES);
    if (!scratch) return;

    // 1) 随机初始化输入
    for (uint64_t idx = gid; idx < Ntot; idx += gsz){
        uint32_t seed = 0x9e3779b9u ^ (uint32_t)idx ^ gid;
        uint32_t r = xorshift32(seed);
        in[idx] = (r & 0xFFFF) / 65535.0f; // [0,1] 的随机数
    }
    __syncthreads(); // block 内同步（不同 block 通过全局内存一致性即可）

    // 2) 一次 5 点 stencil：out[y,x] = a*center + b*(N+S+W+E)
    const float a = 0.5f;
    const float b = 0.125f;

    for (uint64_t idx = gid; idx < Ntot; idx += gsz){
        uint32_t y = (uint32_t)(idx / nx);
        uint32_t x = (uint32_t)(idx % nx);

        // 边界：直接拷贝
        if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1){
            out[idx] = in[idx];
            continue;
        }

        uint64_t c  = idx;
        uint64_t n  = c - nx;      // (y-1,x)
        uint64_t s  = c + nx;      // (y+1,x)
        uint64_t w  = c - 1;       // (y,x-1)
        uint64_t e  = c + 1;       // (y,x+1)

        float center = in[c];
        float north  = in[n];
        float south  = in[s];
        float west   = in[w];
        float east   = in[e];

        out[idx] = a * center + b * (north + south + west + east);
    }

    free(scratch);
}
//-------------------------------------------------------------------//
typedef unsigned long long NvU64;
int main(){
    /*start one-waySync*/
    int currentDeviceID;
    cudaGetDevice(&currentDeviceID);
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

    //init memory allocation space
    char* memoryAllocationSpace;
    long long size = 1024LL*1024LL*1024LL * 256ULL;
    cudaMallocManaged(&memoryAllocationSpace, size);

    /*end one-waySync*/

    // 支持 device 端 malloc
    ck(cudaDeviceSetLimit(cudaLimitMallocHeapSize, DEVICE_HEAP_BYTES),
       "cudaDeviceSetLimit(cudaLimitMallocHeapSize)");

    const uint64_t nElem = (uint64_t)NX * (uint64_t)NY;
    const size_t bytes_in  = (size_t)nElem * sizeof(float); // ~512 MiB
    const size_t bytes_out = (size_t)nElem * sizeof(float); // ~512 MiB

    // 线程动态内存峰值（估算）
    const size_t threads_total = (size_t)BLOCK_SIZE_X * (size_t)GRID_SIZE_X;
    const size_t dyn_peak = threads_total * THREAD_SCRATCH_BYTES;

    auto MB  = [](double b){ return b / (1024.0*1024.0); };
    auto GiB = [](double b){ return b / (1024.0*1024.0*1024.0); };

    printf("==== 2D Stencil Config ====\n");
    printf("Grid: NY=%u, NX=%u, elements=%llu\n", NY, NX, (unsigned long long)nElem);
    printf("Input bytes : %.2f MB\n", MB((double)bytes_in));
    printf("Output bytes: %.2f MB\n", MB((double)bytes_out));
    printf("PERSISTENT  : %.2f MB (%.3f GiB)\n",
           MB((double)(bytes_in + bytes_out)), GiB((double)(bytes_in + bytes_out)));
    printf("Dynamic peak: %.2f MB (threads=%zu, per-thread=%dB)\n",
           MB((double)dyn_peak), threads_total, THREAD_SCRATCH_BYTES);
    printf("Device heap : %.2f MB\n", MB((double)DEVICE_HEAP_BYTES));
    printf("===========================\n");

    // 分配持久显存（全部 cudaMalloc）
    float *d_in = nullptr, *d_out = nullptr;
    ck(cudaMalloc(&d_in,  bytes_in),  "cudaMalloc d_in");
    ck(cudaMalloc(&d_out, bytes_out), "cudaMalloc d_out");

    // 置零（可选）
    ck(cudaMemset(d_in,  0, bytes_in),  "memset in");
    ck(cudaMemset(d_out, 0, bytes_out), "memset out");

    // 计时
    cudaEvent_t evS, evT;
    ck(cudaEventCreate(&evS), "event start");
    ck(cudaEventCreate(&evT), "event stop");

    dim3 block(BLOCK_SIZE_X);
    dim3 grid (GRID_SIZE_X);

    ck(cudaEventRecord(evS), "record start");
    InitAndStencil2DOneKernel<<<grid, block>>>(d_in, d_out, NX, NY, allocationAddress, allocationSize, allocationAddressPair, d_array, memoryAllocationSpace);
    ck(cudaEventRecord(evT), "record stop");
    ck(cudaEventSynchronize(evT), "sync stop");

    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, evS, evT), "elapsed");
    printf("Kernel time: %.3f ms\n", ms);

    std::ofstream log("kernel_time.log", std::ios::app);  // append
    if (log.is_open()) {
        log << ms << " ";
        log.close();
    } else {
        fprintf(stderr, "Failed to open log file\n");
    }

    // 读回少量结果，防止编译器过度优化
    float sample[8];
    ck(cudaMemcpy(sample, d_out, sizeof(sample), cudaMemcpyDeviceToHost), "memcpy sample");
    printf("out sample[0..7]: ");
    for (int i = 0; i < 8; ++i) printf("%.6f ", sample[i]);
    printf("\n");

    // 释放
    cudaEventDestroy(evS);
    cudaEventDestroy(evT);
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}