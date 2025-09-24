#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cmath>

#include <unistd.h>
#include "MMUOnCPU.hpp"
#include <fstream>

#include <time.h>

//nvcc -O2 -std=c++14 -arch=sm_70 -rdc=true bfs_one_kernel.cu MMUOnCPU.cu -lpthread -o gcn_infer
//================== 可调宏：规模 / 网格 / 堆 / 填充 ==================//
// 图规模（尽量让总显存 ~1 GiB；按显存调大/调小）
#define NUM_NODES        (20u * 1024u * 1024u*8)   // 约 20,971,520 更接近；此处取 20,971,520 附近
#define AVG_DEGREE       8u                      // 每节点固定出度（随机邻居）
#define NUM_EDGES        (NUM_NODES * AVG_DEGREE)

#define BLOCK_SIZE_X     1024
#define GRID_SIZE_X      16

// 线程动态内存（bytes）
#define THREAD_SCRATCH_BYTES 512

// 设备端 malloc 堆
#define DEVICE_HEAP_BYTES    (256ULL << 20) // 256 MB

// 为了凑近 1GB，可加一个 padding
#define PADDING_BYTES        (128ULL << 20) // 128 MB
//===================================================================//

static inline void ck(cudaError_t e, const char* msg){
    if (e != cudaSuccess){ fprintf(stderr, "CUDA Error: %s : %s\n", msg, cudaGetErrorString(e)); std::exit(1); }
}

__device__ inline uint32_t xorshift32(uint32_t &s){
    uint32_t x = s; x ^= x<<13; x ^= x>>17; x ^= x<<5; s = x; return x;
}

typedef unsigned long long NvU64;
//------------------ 单 kernel：随机初始化 CSR + BFS ------------------//
__global__ void InitAndBFSSingleKernel(
    // CSR
    uint32_t* __restrict__ row_ptr,   // [NUM_NODES+1]
    uint32_t* __restrict__ col_idx,   // [NUM_EDGES]
    // BFS 状态
    int*      __restrict__ visited,   // [NUM_NODES] 0/1
    int*      __restrict__ dist,      // [NUM_NODES] -1 初始
    // 设备端工作队列
    uint32_t* __restrict__ queue,     // [NUM_NODES]（足够大）
    unsigned int* __restrict__ d_head,
    unsigned int* __restrict__ d_tail,
    // 其它
    uint32_t num_nodes,
    uint32_t avg_degree,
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

    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gsz = gridDim.x * blockDim.x;

    // 每线程动态内存
    float* scratch1 = (float*)allocateSyncbyThr(THREAD_SCRATCH_BYTES, allocationAddress, allocationAddressPair, allocationSize, &store, memoryAllocationSpace);
    void* scratch = malloc(THREAD_SCRATCH_BYTES);
    if (!scratch) return;

    // -------- 1) 随机初始化 CSR --------
    // 规则：row_ptr[i] = i*avg_degree；col_idx[ rp + k ] = rand()%num_nodes
    for (uint32_t v = gid; v < num_nodes; v += gsz){
        row_ptr[v] = v * avg_degree;
        uint32_t base = row_ptr[v];
        uint32_t seed = 0x9e3779b9u ^ v ^ gid;
        for (uint32_t k = 0; k < avg_degree; ++k){
            uint32_t r = xorshift32(seed);
            col_idx[base + k] = r % num_nodes;
        }
    }
    if (gid == 0){
        row_ptr[num_nodes] = num_nodes * avg_degree;
    }

    // -------- 2) 初始化 BFS 状态 --------
    for (uint32_t v = gid; v < num_nodes; v += gsz){
        visited[v] = 0;
        dist[v]    = -1;
    }

    // -------- 3) 初始化队列（源点 0） --------
    if (gid == 0){
        *d_head = 0;
        *d_tail = 1;
        queue[0] = 0;
        visited[0] = 1;
        dist[0] = 0;
    }
    __syncthreads(); // block 内同步

    // -------- 4) 无需全局 barrier 的并行 BFS（全局工作队列） --------
    // 线程不断从队列中 pop 顶点 u，遍历邻居 v；
    // 若 visited[v] 由 0->1（atomicCAS 成功），则设置 dist 并入队。
    while (true){
        unsigned int idx = atomicAdd(d_head, 1u);
        unsigned int tail_snapshot = *d_tail; // 非原子读，近似即可
        if (idx >= tail_snapshot) break;

        uint32_t u = queue[idx];
        int du = dist[u];

        uint32_t beg = row_ptr[u];
        uint32_t end = row_ptr[u+1];

        for (uint32_t e = beg; e < end; ++e){
            uint32_t v = col_idx[e];
            if (atomicCAS(&visited[v], 0, 1) == 0){
                dist[v] = du + 1;
                unsigned int pos = atomicAdd(d_tail, 1u);
                queue[pos] = v;
            }
        }
    }

    free(scratch);
}
//----------------------------------------------------------------------//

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

    // 为 device 端 malloc 预留堆
    ck(cudaDeviceSetLimit(cudaLimitMallocHeapSize, DEVICE_HEAP_BYTES),
       "cudaDeviceSetLimit(cudaLimitMallocHeapSize)");

    const uint32_t N = NUM_NODES;
    const uint32_t DG= AVG_DEGREE;
    const uint64_t E = (uint64_t)N * (uint64_t)DG;

    // 显存分解
    size_t row_bytes   = (size_t)(N + 1) * sizeof(uint32_t);
    size_t col_bytes   = (size_t)E * sizeof(uint32_t);
    size_t vis_bytes   = (size_t)N * sizeof(int);
    size_t dist_bytes  = (size_t)N * sizeof(int);
    size_t q_bytes     = (size_t)N * sizeof(uint32_t); // 队列容量按 N
    size_t ptr_bytes   = 2 * sizeof(unsigned int);     // head/tail
    size_t pad_bytes   = PADDING_BYTES;

    const size_t threads_total = (size_t)BLOCK_SIZE_X * (size_t)GRID_SIZE_X;
    size_t dyn_peak_bytes = threads_total * THREAD_SCRATCH_BYTES;

    auto MB  = [](double b){ return b/(1024.0*1024.0); };
    auto GiB = [](double b){ return b/(1024.0*1024.0*1024.0); };

    size_t persistent_bytes =
        row_bytes + col_bytes + vis_bytes + dist_bytes + q_bytes + ptr_bytes + pad_bytes;

    size_t total_peak_bytes = persistent_bytes + dyn_peak_bytes;

    printf("==== Memory breakdown (estimate) ====\n");
    printf("N=%u, DEG=%u, E=%llu\n", N, DG, (unsigned long long)E);
    printf("row_ptr     : %.2f MB\n", MB((double)row_bytes));
    printf("col_idx     : %.2f MB\n", MB((double)col_bytes));
    printf("visited     : %.2f MB\n", MB((double)vis_bytes));
    printf("dist        : %.2f MB\n", MB((double)dist_bytes));
    printf("queue       : %.2f MB\n", MB((double)q_bytes));
    printf("padding     : %.2f MB\n", MB((double)pad_bytes));
    printf("Dynamic peak: %.2f MB (threads=%zu, per-thread=%dB)\n",
           MB((double)dyn_peak_bytes), threads_total, THREAD_SCRATCH_BYTES);
    printf("PERSISTENT  : %.2f MB (%.3f GiB)\n",
           MB((double)persistent_bytes), GiB((double)persistent_bytes));
    printf("TOTAL peak  : %.2f MB (%.3f GiB)\n",
           MB((double)total_peak_bytes), GiB((double)total_peak_bytes));
    printf("Device heap : %.2f MB\n", MB((double)DEVICE_HEAP_BYTES));
    printf("=====================================\n");

    // 分配持久显存（全部 cudaMalloc）
    uint32_t *d_row=nullptr, *d_col=nullptr, *d_queue=nullptr;
    int *d_vis=nullptr, *d_dist=nullptr;
    unsigned int *d_head=nullptr, *d_tail=nullptr;
    void* d_padding=nullptr;

    ck(cudaMalloc(&d_row,   row_bytes), "malloc row_ptr");
    ck(cudaMalloc(&d_col,   col_bytes), "malloc col_idx");
    ck(cudaMalloc(&d_vis,   vis_bytes), "malloc visited");
    ck(cudaMalloc(&d_dist,  dist_bytes),"malloc dist");
    ck(cudaMalloc(&d_queue, q_bytes),   "malloc queue");
    ck(cudaMalloc(&d_head,  sizeof(unsigned int)), "malloc head");
    ck(cudaMalloc(&d_tail,  sizeof(unsigned int)), "malloc tail");
    ck(cudaMalloc(&d_padding, pad_bytes), "malloc padding"); // 仅为了凑显存，不参与计算

    // 置零
    ck(cudaMemset(d_row,  0, row_bytes), "memset row");
    ck(cudaMemset(d_vis,  0, vis_bytes), "memset vis");
    ck(cudaMemset(d_dist, 0xff, dist_bytes), "memset dist"); // -1
    ck(cudaMemset(d_head, 0, sizeof(unsigned int)), "memset head");
    ck(cudaMemset(d_tail, 0, sizeof(unsigned int)), "memset tail");

    // 计时并发 kernel
    cudaEvent_t evS, evT;
    ck(cudaEventCreate(&evS), "evS");
    ck(cudaEventCreate(&evT), "evT");

    dim3 block(BLOCK_SIZE_X);
    dim3 grid (GRID_SIZE_X);

    ck(cudaEventRecord(evS), "record S");
    InitAndBFSSingleKernel<<<grid, block>>>(
        d_row, d_col, d_vis, d_dist, d_queue, d_head, d_tail, N, AVG_DEGREE, allocationAddress, allocationSize, allocationAddressPair, d_array, memoryAllocationSpace
    );
    ck(cudaEventRecord(evT), "record T");
    ck(cudaEventSynchronize(evT), "sync T");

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

    // 读回少量结果，防止编译器优化
    int h_sample[8];
    ck(cudaMemcpy(h_sample, d_dist, sizeof(h_sample), cudaMemcpyDeviceToHost), "cpy sample");
    printf("dist sample[0..7]: ");
    for (int i = 0; i < 8; ++i) printf("%d ", h_sample[i]);
    printf("\n");

    // 释放
    cudaEventDestroy(evS); cudaEventDestroy(evT);
    cudaFree(d_row); cudaFree(d_col);
    cudaFree(d_vis); cudaFree(d_dist);
    cudaFree(d_queue);
    cudaFree(d_head); cudaFree(d_tail);
    cudaFree(d_padding);
    return 0;
}