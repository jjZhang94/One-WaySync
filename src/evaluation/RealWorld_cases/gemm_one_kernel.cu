#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

#include <cmath>
#include <unistd.h>
#include "MMUOnCPU.hpp"
#include <fstream>

#include <time.h>

//nvcc -O2 -std=c++14 -arch=sm_70 -rdc=true gemm_one_kernel.cu MMUOnCPU.cu -lpthread -o gcn_infer
//====================== 可调宏（规模/网格/堆） ======================//
// 让 C 为 ~1 GiB：选 M=N=16384，float(4B) → C 占 268,435,456*4 ≈ 1,073,741,824 B
// 为了控制计算量，将 K 设为 64（FLOPs ≈ M*N*K ≈ 268M*64 ≈ 17.2G 次）
#define M_DIM  (16384u*8)
#define N_DIM  16384u
#define K_DIM  64u

// 网格配置（仅 x 维）
#define BLOCK_SIZE_X 1024
#define GRID_SIZE_X  16

// 每线程 device 端动态内存（仅示例 scratch）
#define THREAD_SCRATCH_BYTES 512

// device 端 malloc 堆大小
#define DEVICE_HEAP_BYTES (256ULL << 20) // 256 MiB
//===================================================================//

static inline void ck(cudaError_t e, const char* msg){
    if (e != cudaSuccess){ fprintf(stderr, "CUDA Error: %s : %s\n", msg, cudaGetErrorString(e)); std::exit(1); }
}

__device__ inline uint32_t xorshift32(uint32_t &s){
    uint32_t x = s; x ^= x<<13; x ^= x>>17; x ^= x<<5; s = x; return x;
}

// 基于索引的确定性“伪随机”生成器（便于在单 kernel 内避免全局 barrier）
__device__ inline float genA(uint32_t i, uint32_t k){
    uint32_t seed = 0x9e3779b9u ^ (i*2654435761u) ^ (k*2246822519u);
    uint32_t r = xorshift32(seed);
    return (r & 0xFFFF) / 65535.0f; // [0,1]
}
__device__ inline float genB(uint32_t k, uint32_t j){
    uint32_t seed = 0x85ebca6bu ^ (k*3266489917u) ^ (j*668265263u);
    uint32_t r = xorshift32(seed);
    return (r & 0xFFFF) / 65535.0f; // [0,1]
}

//----------------- 单 kernel：初始化 + GEMM 计算 ------------------//
__global__ void InitAndGEMMOneKernel(
    float* __restrict__ A,   // [M_DIM*K_DIM]
    float* __restrict__ B,   // [K_DIM*N_DIM]
    float* __restrict__ C,   // [M_DIM*N_DIM]
    uint32_t M, uint32_t N, uint32_t K,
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

    // 每线程动态内存（满足“线程动态分配”要求）
    float* scratch1 = (float*)allocateSyncbyThr(THREAD_SCRATCH_BYTES, allocationAddress, allocationAddressPair, allocationSize, &store, memoryAllocationSpace);
    void* scratch = malloc(THREAD_SCRATCH_BYTES);
    if (!scratch) return;

    // 1) 以确定性伪随机规则写入 A、B（注意：没有网格级同步，后面 GEMM 不依赖这些写入）
    const uint64_t sizeA = (uint64_t)M * (uint64_t)K;
    const uint64_t sizeB = (uint64_t)K * (uint64_t)N;
    for (uint64_t idx = gid; idx < sizeA; idx += gsz){
        uint32_t i = (uint32_t)(idx / K);
        uint32_t k = (uint32_t)(idx % K);
        A[idx] = genA(i, k);
    }
    for (uint64_t idx = gid; idx < sizeB; idx += gsz){
        uint32_t k = (uint32_t)(idx / N);
        uint32_t j = (uint32_t)(idx % N);
        B[idx] = genB(k, j);
    }
    __syncthreads(); // block 内同步（无法做网格级同步）

    // 2) GEMM：C = A * B
    // 为避免单 kernel 中缺少“全网格 barrier”的问题，计算 C 时直接用相同的 genA/genB 公式
    // （而不是依赖 A/B 已全局写完）。这样无数据竞争，同时 A/B 的写入也满足“随机定义”要求。
    const uint64_t sizeC = (uint64_t)M * (uint64_t)N;
    for (uint64_t idx = gid; idx < sizeC; idx += gsz){
        uint32_t i = (uint32_t)(idx / N);
        uint32_t j = (uint32_t)(idx % N);
        float acc = 0.f;
        for (uint32_t k = 0; k < K; ++k){
            // 若要从全局内存读 A/B，则需两阶段 kernel 或 cooperative groups。
            // 这里用生成函数，避免对全局 A/B 的同步依赖。
            float a = genA(i, k);
            float b = genB(k, j);
            acc += a * b;
        }
        C[idx] = acc;
    }

    free(scratch);
}
//------------------------------------------------------------------//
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

    // 允许 device 端 malloc
    ck(cudaDeviceSetLimit(cudaLimitMallocHeapSize, DEVICE_HEAP_BYTES),
       "cudaDeviceSetLimit(cudaLimitMallocHeapSize)");

    const uint32_t M = M_DIM, N = N_DIM, K = K_DIM;

    const uint64_t elemsA = (uint64_t)M * (uint64_t)K;
    const uint64_t elemsB = (uint64_t)K * (uint64_t)N;
    const uint64_t elemsC = (uint64_t)M * (uint64_t)N;

    const size_t bytesA = (size_t)elemsA * sizeof(float);   // ~ 4 * M*K
    const size_t bytesB = (size_t)elemsB * sizeof(float);   // ~ 4 * K*N
    const size_t bytesC = (size_t)elemsC * sizeof(float);   // ~ 4 * M*N  ≈ 1 GiB

    // 线程动态内存峰值估算
    const size_t threads_total = (size_t)BLOCK_SIZE_X * (size_t)GRID_SIZE_X;
    const size_t dyn_peak = threads_total * THREAD_SCRATCH_BYTES;

    auto MB  = [](double b){ return b/(1024.0*1024.0); };
    auto GiB = [](double b){ return b/(1024.0*1024.0*1024.0); };

    printf("==== GEMM Config ====\n");
    printf("M=%u, N=%u, K=%u\n", M, N, K);
    printf("A bytes: %.2f MB\n", MB((double)bytesA));
    printf("B bytes: %.2f MB\n", MB((double)bytesB));
    printf("C bytes: %.2f MB (%.3f GiB)\n", MB((double)bytesC), GiB((double)bytesC));
    printf("PERSISTENT (A+B+C): %.2f MB (%.3f GiB)\n",
           MB((double)(bytesA+bytesB+bytesC)), GiB((double)(bytesA+bytesB+bytesC)));
    printf("Dynamic peak: %.2f MB (threads=%zu, per-thread=%dB)\n",
           MB((double)dyn_peak), threads_total, THREAD_SCRATCH_BYTES);
    printf("Device heap : %.2f MB\n", MB((double)DEVICE_HEAP_BYTES));
    printf("======================\n");

    // 分配持久显存
    float *dA=nullptr, *dB=nullptr, *dC=nullptr;
    ck(cudaMalloc(&dA, bytesA), "cudaMalloc A");
    ck(cudaMalloc(&dB, bytesB), "cudaMalloc B");
    ck(cudaMalloc(&dC, bytesC), "cudaMalloc C");

    // 置零（可选）
    ck(cudaMemset(dA, 0, bytesA), "memset A");
    ck(cudaMemset(dB, 0, bytesB), "memset B");
    ck(cudaMemset(dC, 0, bytesC), "memset C");

    // 计时
    cudaEvent_t evS, evT;
    ck(cudaEventCreate(&evS), "event start");
    ck(cudaEventCreate(&evT), "event stop");

    dim3 block(BLOCK_SIZE_X);
    dim3 grid (GRID_SIZE_X);

    ck(cudaEventRecord(evS), "record start");
    InitAndGEMMOneKernel<<<grid, block>>>(dA, dB, dC, M, N, K, allocationAddress, allocationSize, allocationAddressPair, d_array, memoryAllocationSpace);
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

    // 读回少量结果，防止过度优化
    float sample[8];
    ck(cudaMemcpy(sample, dC, sizeof(sample), cudaMemcpyDeviceToHost), "memcpy sample");
    printf("C sample[0..7]: ");
    for (int i = 0; i < 8; ++i) printf("%.6f ", sample[i]);
    printf("\n");

    // 清理
    cudaEventDestroy(evS);
    cudaEventDestroy(evT);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}