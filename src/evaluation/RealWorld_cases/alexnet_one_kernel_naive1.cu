#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdint>

#include "MMUOnCPU.hpp"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

#include <curand_kernel.h>

#include <unistd.h>
#include <fstream>

#include <time.h>
#include <unistd.h>

//nvcc -O2 -arch=sm_70 -rdc=true alexnet_one_kernel.cu MMUOnCPU.cu -lpthread -o gcn_infer
//================= 可调宏（控制数据规模＆网格） =================//
#define BATCH_SIZE       32     // 批大小
#define IN_C             3      // 输入通道数 (RGB)
#define IN_H             64     // 输入高
#define IN_W             64     // 输入宽

#define C1               64     // Conv1 输出通道
#define C2               128    // Conv2 输出通道

// 两次 2x2 池化后空间尺寸：64 -> 32 -> 16
#define P1_H             ((IN_H)/2)
#define P1_W             ((IN_W)/2)
#define P2_H             ((P1_H)/2)
#define P2_W             ((P1_W)/2)

// 大型全连接层输出维度（令权重≈1GB）
#define FC1_OUT          (8192*8)   // 8192
// FC1 输入维度 = C2 * P2_H * P2_W
#define FC1_IN           (C2 * P2_H * P2_W)

// FC2（最后分类数，计算轻量）
#define FC2_OUT          1000

// 线程/Block 配置（仅 x 维）
#define BLOCK_SIZE_X     1024
#define GRID_SIZE_X      16

// device 端 malloc 堆
#define DEVICE_HEAP_BYTES (256ULL << 20) // 256MB
//================================================================//

//================ 抽样步长（控制 FC 计算量，降低耗时） ===============//
// 注意：FC1 实际权重会完整分配（保证显存≈1GB），但计算时仅对输入
// 向量每 SKIP_STEP 个元素抽样累加，避免耗时过久。
// 将它改小（更精确）或改大（更快）。
#define FC1_SKIP_STEP     64
//==================================================================//

// 简单 xorshift PRNG（device）
__device__ inline uint32_t xorshift32(uint32_t &state) {
    uint32_t x = state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    state = x;
    return x;
}

// 1x1 “卷积”+ ReLU：y[n, h, w, Cout] = ReLU( sum_c x[n,h,w,c]*W[c,Cout] + b[Cout] )
__device__ void conv1x1_relu(
    const float* __restrict__ x,    // [B, H, W, Cin]
    const float* __restrict__ Ww,   // [Cin, Cout]  <-- 由 W 改名为 Ww
    const float* __restrict__ b,    // [Cout]
    float* __restrict__ y,          // [B, H, W, Cout]
    int B, int H, int W, int Cin, int Cout,
    int gid, int gsz
) {
    const int total = B * H * W * Cout;
    for (int idx = gid; idx < total; idx += gsz) {
        int t = idx;
        int oc = t % Cout; t /= Cout;
        int w  = t % W;    t /= W;
        int h  = t % H;    t /= H;
        int n  = t;

        const float* xin = x + ((size_t)n*H*W + h*W + w)*Cin;
        const float* woc = Ww + (size_t)oc;   // <-- 这里也用 Ww
        float sum = b[oc];
        for (int c = 0; c < Cin; ++c) {
            sum += xin[c] * woc[(size_t)c * Cout];
        }
        y[idx] = sum > 0.f ? sum : 0.f;
    }
}

// 2x2 最大池化，stride=2
__device__ void maxpool2x2(
    const float* __restrict__ x,  // [B, H, W, C]
    float* __restrict__ y,        // [B, H/2, W/2, C]
    int B, int H, int W, int C,
    int gid, int gsz
) {
    const int outH = H / 2;
    const int outW = W / 2;
    const int total = B * outH * outW * C;
    for (int idx = gid; idx < total; idx += gsz) {
        int t = idx;
        int c  = t % C;     t /= C;
        int ow = t % outW;  t /= outW;
        int oh = t % outH;  t /= outH;
        int n  = t;

        int ih = oh * 2;
        int iw = ow * 2;

        const float* base = x + ((size_t)n*H*W + ih*W + iw)*C;
        float v00 = base[0*C + c];
        float v01 = base[1*C + c];
        float v10 = base[W*C + 0*C + c];
        float v11 = base[W*C + 1*C + c];
        float m1 = v00 > v01 ? v00 : v01;
        float m2 = v10 > v11 ? v10 : v11;
        float m  = m1 > m2 ? m1 : m2;
        y[idx] = m;
    }
}

// FC1 抽样累加（步长 FC1_SKIP_STEP）+ ReLU：
// out[n, o] = ReLU( sum_{i in [0..IN-1] step SKIP} in[n,i]*W[i,o] + b[o] )
__device__ void fc1_sampled(
    const float* __restrict__ x,   // [B, FC1_IN]
    const float* __restrict__ W,   // [FC1_IN, FC1_OUT]
    const float* __restrict__ b,   // [FC1_OUT]
    float* __restrict__ y,         // [B, FC1_OUT]
    int B, int IN, int OUT, int skip,
    int gid, int gsz
) {
    const int total = B * OUT;
    for (int idx = gid; idx < total; idx += gsz) {
        int o = idx % OUT;
        int n = idx / OUT;

        const float* xin = x + (size_t)n * IN;
        const float* woc = W + (size_t)o; // 列主访问
        float sum = b[o];
        for (int i = 0; i < IN; i += skip) {
            sum += xin[i] * woc[(size_t)i * OUT];
        }
        y[idx] = sum > 0.f ? sum : 0.f;
    }
}

// 简单 FC2（只做很小计算，避免时间爆炸）
__device__ void fc2_light(
    const float* __restrict__ x,   // [B, FC1_OUT]
    const float* __restrict__ W,   // [FC1_OUT, FC2_OUT]
    const float* __restrict__ b,   // [FC2_OUT]
    float* __restrict__ y,         // [B, FC2_OUT]
    int B, int IN, int OUT,
    int gid, int gsz
) {
    // 仅对每个样本的前若干输出做近似（抽样 IN 步长大）
    const int SKIP2 = 512;
    const int total = B * OUT;
    for (int idx = gid; idx < total; idx += gsz) {
        int o = idx % OUT;
        int n = idx / OUT;
        const float* xin = x + (size_t)n * IN;
        const float* woc = W + (size_t)o;
        float sum = b[o];
        for (int i = 0; i < IN; i += SKIP2) {
            sum += xin[i] * woc[(size_t)i * OUT];
        }
        y[idx] = sum;
    }
}

// 单 kernel：随机初始化 + 推理
__global__ void AlexNetInitAndInferKernel(
    // 持久显存（cudaMalloc）
    float* __restrict__ in,           // [B, IN_H, IN_W, IN_C]
    float* __restrict__ c1_w,         // [IN_C, C1]
    float* __restrict__ c1_b,         // [C1]
    float* __restrict__ c2_w,         // [C1, C2]
    float* __restrict__ c2_b,         // [C2]
    float* __restrict__ c1_out,       // [B, IN_H, IN_W, C1]
    float* __restrict__ p1_out,       // [B, P1_H, P1_W, C1]
    float* __restrict__ c2_out,       // [B, P1_H, P1_W, C2]
    float* __restrict__ p2_out,       // [B, P2_H, P2_W, C2]
    // FC 权重很大（~1GB）
    float* __restrict__ fc1_w,        // [FC1_IN, FC1_OUT]
    float* __restrict__ fc1_b,        // [FC1_OUT]
    float* __restrict__ fc1_out,      // [B, FC1_OUT]
    float* __restrict__ fc2_w,        // [FC1_OUT, FC2_OUT]
    float* __restrict__ fc2_b,        // [FC2_OUT]
    float* __restrict__ logits,        // [B, FC2_OUT]
    char* allocationAddress, char* allocationSize, char* allocationAddressPair, int* d_array, char* memoryAllocationSpace
) {
    // /*start one-waySync*/
    // ThreadPointersSizeStore store;
    // initializeStoreSecond(&store);

    // int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // //init to migrate the allocation Size
    // //by reading the allocation size
    // if(threadIdx.x % WARP_SIZE == 0)
    // {
    //     char* tmp = allocationSize + blockIdx.x * SYNCMALLOC_ALLOCSIZE_PAGE_4_BLOCK + threadIdx.x / WARP_SIZE * ALLOCATION_SIZE_4_COM;
    //     *((int*)tmp) = 0;
    // }
    // __syncthreads();
    // /*end one-waySync*/

    const int gid  = blockIdx.x * blockDim.x + threadIdx.x;
    const int gsz  = gridDim.x * blockDim.x;

    // 每线程动态内存（示例 scratch）
    // float* scratch1 = (float*)allocateSyncbyThr(sizeof(float) * 256, allocationAddress, allocationAddressPair, allocationSize, &store, memoryAllocationSpace);
    float* scratch = (float*)malloc(sizeof(float) * 256); // 小缓冲即可满足“动态分配”要求
    if (!scratch) return;

    // 简单 PRNG 种子
    uint32_t seed = 0x9e3779b9u ^ gid;

    // 1) 随机初始化：输入与各层权重
    // 输入
    for (size_t i = gid; i < (size_t)BATCH_SIZE*IN_H*IN_W*IN_C; i += gsz) {
        seed ^= (uint32_t)i;
        in[i] = (xorshift32(seed) & 0xFFFF) / 65535.0f * 0.01f;
    }
    // conv1
    for (int i = gid; i < IN_C*C1; i += gsz) {
        seed ^= (uint32_t)i;
        c1_w[i] = ((int)(xorshift32(seed)&0xFFFF) / 65535.0f - 0.5f) * 0.02f;
    }
    for (int i = gid; i < C1; i += gsz) c1_b[i] = 0.0f;

    // conv2
    for (int i = gid; i < C1*C2; i += gsz) {
        seed ^= (uint32_t)i;
        c2_w[i] = ((int)(xorshift32(seed)&0xFFFF) / 65535.0f - 0.5f) * 0.02f;
    }
    for (int i = gid; i < C2; i += gsz) c2_b[i] = 0.0f;

    // fc1（~1GB）
    for (size_t i = gid; i < (size_t)FC1_IN * FC1_OUT; i += gsz) {
        seed ^= (uint32_t)i;
        fc1_w[i] = ((int)(xorshift32(seed)&0xFFFF) / 65535.0f - 0.5f) * 0.02f;
    }
    for (int i = gid; i < FC1_OUT; i += gsz) fc1_b[i] = 0.0f;

    // fc2（较小）
    for (size_t i = gid; i < (size_t)FC1_OUT * FC2_OUT; i += gsz) {
        seed ^= (uint32_t)i;
        fc2_w[i] = ((int)(xorshift32(seed)&0xFFFF) / 65535.0f - 0.5f) * 0.02f;
    }
    for (int i = gid; i < FC2_OUT; i += gsz) fc2_b[i] = 0.0f;

    __syncthreads(); // 初始化后做一次同步（同 block 范围）；不同 block 靠全局内存一致性

    // 2) 前向：conv1 (1x1)+ReLU
    conv1x1_relu(in, c1_w, c1_b, c1_out, BATCH_SIZE, IN_H, IN_W, IN_C, C1, gid, gsz);

    // 3) pool1 2x2
    maxpool2x2(c1_out, p1_out, BATCH_SIZE, IN_H, IN_W, C1, gid, gsz);

    // 4) conv2 (1x1)+ReLU
    conv1x1_relu(p1_out, c2_w, c2_b, c2_out, BATCH_SIZE, P1_H, P1_W, C1, C2, gid, gsz);

    // 5) pool2 2x2
    maxpool2x2(c2_out, p2_out, BATCH_SIZE, P1_H, P1_W, C2, gid, gsz);

    // 6) flatten 到 [B, FC1_IN] 的视角：直接把 p2_out 视为线性向量
    //    抽样 FC1 前向，避免超长计算时间
    fc1_sampled((const float*)p2_out, fc1_w, fc1_b, fc1_out,
                BATCH_SIZE, FC1_IN, FC1_OUT, FC1_SKIP_STEP, gid, gsz);

    // 7) 轻量 FC2
    fc2_light(fc1_out, fc2_w, fc2_b, logits, BATCH_SIZE, FC1_OUT, FC2_OUT, gid, gsz);

    free(scratch);
}

static inline void checkCuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s : %s\n", msg, cudaGetErrorString(e));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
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
    
    // 为 device 端 malloc 提前分配堆
    checkCuda(cudaDeviceSetLimit(cudaLimitMallocHeapSize, DEVICE_HEAP_BYTES),
              "cudaDeviceSetLimit(cudaLimitMallocHeapSize)");

    // 计算各持久缓冲的显存开销
    size_t in_bytes   = (size_t)BATCH_SIZE * IN_H * IN_W * IN_C * sizeof(float);
    size_t c1_w_bytes = (size_t)IN_C * C1 * sizeof(float);
    size_t c1_b_bytes = (size_t)C1 * sizeof(float);
    size_t c2_w_bytes = (size_t)C1 * C2 * sizeof(float);
    size_t c2_b_bytes = (size_t)C2 * sizeof(float);

    size_t c1_out_bytes = (size_t)BATCH_SIZE * IN_H  * IN_W  * C1 * sizeof(float);
    size_t p1_out_bytes = (size_t)BATCH_SIZE * P1_H  * P1_W  * C1 * sizeof(float);
    size_t c2_out_bytes = (size_t)BATCH_SIZE * P1_H  * P1_W  * C2 * sizeof(float);
    size_t p2_out_bytes = (size_t)BATCH_SIZE * P2_H  * P2_W  * C2 * sizeof(float);

    size_t fc1_w_bytes  = (size_t)FC1_IN * (size_t)FC1_OUT * sizeof(float); // 主要大头（~1GB）
    size_t fc1_b_bytes  = (size_t)FC1_OUT * sizeof(float);
    size_t fc1_out_bytes= (size_t)BATCH_SIZE * (size_t)FC1_OUT * sizeof(float);

    size_t fc2_w_bytes  = (size_t)FC1_OUT * (size_t)FC2_OUT * sizeof(float);
    size_t fc2_b_bytes  = (size_t)FC2_OUT * sizeof(float);
    size_t logits_bytes = (size_t)BATCH_SIZE * (size_t)FC2_OUT * sizeof(float);

    const size_t threads_total = (size_t)BLOCK_SIZE_X * (size_t)GRID_SIZE_X;
    size_t dyn_peak_bytes = threads_total * 256 * sizeof(float); // per-thread scratch

    auto MB = [](double b){ return b / (1024.0*1024.0); };
    auto GiB = [](double b){ return b / (1024.0*1024.0*1024.0); };

    // 打印内存分解（便于验证 ~1GB）
    size_t persistent_bytes =
        in_bytes + c1_w_bytes + c1_b_bytes + c2_w_bytes + c2_b_bytes +
        c1_out_bytes + p1_out_bytes + c2_out_bytes + p2_out_bytes +
        fc1_w_bytes + fc1_b_bytes + fc1_out_bytes +
        fc2_w_bytes + fc2_b_bytes + logits_bytes;

    size_t total_peak_bytes = persistent_bytes + dyn_peak_bytes;

    printf("==== Memory breakdown ====\n");
    printf("Input                : %.2f MB\n", MB((double)in_bytes));
    printf("Conv1 W/B            : %.2f / %.2f MB\n", MB((double)c1_w_bytes), MB((double)c1_b_bytes));
    printf("Conv2 W/B            : %.2f / %.2f MB\n", MB((double)c2_w_bytes), MB((double)c2_b_bytes));
    printf("c1_out / p1_out      : %.2f / %.2f MB\n", MB((double)c1_out_bytes), MB((double)p1_out_bytes));
    printf("c2_out / p2_out      : %.2f / %.2f MB\n", MB((double)c2_out_bytes), MB((double)p2_out_bytes));
    printf("FC1 W/B/out          : %.2f / %.2f / %.2f MB\n",
           MB((double)fc1_w_bytes), MB((double)fc1_b_bytes), MB((double)fc1_out_bytes));
    printf("FC2 W/B / logits     : %.2f / %.2f / %.2f MB\n",
           MB((double)fc2_w_bytes), MB((double)fc2_b_bytes), MB((double)logits_bytes));
    printf("Dynamic peak (malloc per thread): %.2f MB (threads=%zu)\n",
           MB((double)dyn_peak_bytes), threads_total);
    printf("PERSISTENT total     : %.2f MB (%.3f GiB)\n",
           MB((double)persistent_bytes), GiB((double)persistent_bytes));
    printf("TOTAL peak estimate  : %.2f MB (%.3f GiB)\n",
           MB((double)total_peak_bytes), GiB((double)total_peak_bytes));
    printf("Device heap limit    : %.2f MB\n", MB((double)DEVICE_HEAP_BYTES));
    printf("==========================\n");

    // 分配持久显存（全部用 cudaMalloc）
    float *d_in=nullptr, *d_c1w=nullptr, *d_c1b=nullptr, *d_c2w=nullptr, *d_c2b=nullptr;
    float *d_c1o=nullptr, *d_p1o=nullptr, *d_c2o=nullptr, *d_p2o=nullptr;
    float *d_fc1w=nullptr, *d_fc1b=nullptr, *d_fc1o=nullptr, *d_fc2w=nullptr, *d_fc2b=nullptr, *d_logits=nullptr;

    auto alloc = [&](void** p, size_t sz, const char* name){
        checkCuda(cudaMalloc(p, sz), name);
        // 置零一次，避免未初始化数值导致 NaN（可选）
        checkCuda(cudaMemset(*p, 0, sz), "memset");
    };

    alloc((void**)&d_in,   in_bytes,   "malloc in");
    alloc((void**)&d_c1w,  c1_w_bytes, "malloc c1_w");
    alloc((void**)&d_c1b,  c1_b_bytes, "malloc c1_b");
    alloc((void**)&d_c2w,  c2_w_bytes, "malloc c2_w");
    alloc((void**)&d_c2b,  c2_b_bytes, "malloc c2_b");

    alloc((void**)&d_c1o,  c1_out_bytes, "malloc c1_out");
    alloc((void**)&d_p1o,  p1_out_bytes, "malloc p1_out");
    alloc((void**)&d_c2o,  c2_out_bytes, "malloc c2_out");
    alloc((void**)&d_p2o,  p2_out_bytes, "malloc p2_out");

    alloc((void**)&d_fc1w, fc1_w_bytes, "malloc fc1_w");
    alloc((void**)&d_fc1b, fc1_b_bytes, "malloc fc1_b");
    alloc((void**)&d_fc1o, fc1_out_bytes,"malloc fc1_out");

    alloc((void**)&d_fc2w, fc2_w_bytes, "malloc fc2_w");
    alloc((void**)&d_fc2b, fc2_b_bytes, "malloc fc2_b");
    alloc((void**)&d_logits, logits_bytes, "malloc logits");

    // 计时并发 kernel
    cudaEvent_t evStart, evStop;
    checkCuda(cudaEventCreate(&evStart), "event create start");
    checkCuda(cudaEventCreate(&evStop),  "event create stop");

    dim3 block(BLOCK_SIZE_X);
    dim3 grid(GRID_SIZE_X);

    checkCuda(cudaEventRecord(evStart), "record start");
    AlexNetInitAndInferKernel<<<grid, block>>>(
        d_in, d_c1w, d_c1b, d_c2w, d_c2b, d_c1o, d_p1o, d_c2o, d_p2o,
        d_fc1w, d_fc1b, d_fc1o, d_fc2w, d_fc2b, d_logits, allocationAddress, allocationSize, allocationAddressPair, d_array, memoryAllocationSpace
    );
    checkCuda(cudaEventRecord(evStop), "record stop");
    checkCuda(cudaEventSynchronize(evStop), "sync stop");

    float ms = 0.f;
    checkCuda(cudaEventElapsedTime(&ms, evStart, evStop), "elapsed time");
    printf("Kernel time: %.3f ms\n", ms);

    std::ofstream log("kernel_time.log", std::ios::app);  // append
    if (log.is_open()) {
        log << ms << " ";
        log.close();
    } else {
        fprintf(stderr, "Failed to open log file\n");
    }

    // 简单抽样读取一小段输出，防止编译器优化掉计算
    float host_sample[8];
    checkCuda(cudaMemcpy(host_sample, d_logits, sizeof(host_sample), cudaMemcpyDeviceToHost),
              "memcpy logits sample");
    printf("Logits sample[0..7]: ");
    for (int i = 0; i < 8; ++i) printf("%.6f ", host_sample[i]);
    printf("\n");

    // 释放
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);

    cudaFree(d_in);  cudaFree(d_c1w); cudaFree(d_c1b);
    cudaFree(d_c2w); cudaFree(d_c2b);
    cudaFree(d_c1o); cudaFree(d_p1o); cudaFree(d_c2o); cudaFree(d_p2o);
    cudaFree(d_fc1w); cudaFree(d_fc1b); cudaFree(d_fc1o);
    cudaFree(d_fc2w); cudaFree(d_fc2b); cudaFree(d_logits);

    return 0;
}