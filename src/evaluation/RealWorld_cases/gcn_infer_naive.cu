#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdint>

//=================== 可调宏：数据规模 / 网格线程 ===================//
// 目标：可以把这些数调大到“接近 1GB”的总占用（注意别超过显存）
#define NUM_NODES        (1<<18)   // 节点数，默认 262,144
#define FEAT_DIM         64        // 特征维度；调大到 256/512 可迅速增大内存
#define EDGES_PER_NODE   8         // 每节点的出边数（不含 self-loop）

// 内存占用粗估：features ≈ NUM_NODES*FEAT_DIM*4 bytes
// CSR: row_ptr ≈ (NUM_NODES+1)*4; col_idx ≈ NUM_NODES*EDGES_PER_NODE*4
// out 与 features 同规模；还有每线程的临时 malloc（FEAT_DIM*4）

// 网格线程配置
#define BLOCK_SIZE_X     1024
#define GRID_SIZE_X      16

// 为 device 端 malloc 预留堆空间（可按需调大）
#define DEVICE_HEAP_BYTES (256ULL << 20) // 256 MB
//=================================================================//

// 简单 xorshift 伪随机（device）
__device__ inline uint32_t xorshift32(uint32_t &state) {
    uint32_t x = state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    state = x;
    return x;
}

// 单 kernel：随机初始化 + 一次 GCN 聚合（均值）
__global__ void GCNInitAndInferKernel(
    float* __restrict__ features,   // [N, F]
    int*   __restrict__ row_ptr,    // [N+1] CSR
    int*   __restrict__ col_idx,    // [N*EPN]
    float* __restrict__ out,        // [N, F]
    int    N,
    int    F,
    int    epn
) {
    const int gid  = blockIdx.x * blockDim.x + threadIdx.x;
    const int gsz  = gridDim.x * blockDim.x;

    // 每线程的动态内存（示例：作为累加器）
    float* acc = (float*)malloc(sizeof(float) * F);
    if (!acc) {
        // 内存不足时直接返回（实际工程可使用更健壮的降级）
        return;
    }

    // 1) 初始化：features、CSR(row_ptr/col_idx)
    //   让每个线程分担一部分节点，避免冲突：stride 循环
    for (int v = gid; v < N; v += gsz) {
        // 特征随机初始化
        // 用 thread + node 混合作为种子
        uint32_t rng = 0x9e3779b9u ^ (uint32_t)gid ^ (uint32_t)v;
        for (int j = 0; j < F; ++j) {
            float r = (xorshift32(rng) & 0xFFFF) / 65535.0f; // [0,1]
            features[(size_t)v * F + j] = r * 0.01f;         // 小范围随机
        }

        // CSR 行指针：固定出度 epn
        row_ptr[v] = v * epn;

        // 邻接：简单构造，邻居为 (v + k*prime) % N，避免严重集中
        const int base = row_ptr[v];
        const int prime = 7919; // 任意质数
        for (int k = 0; k < epn; ++k) {
            int nb = (v + (k + 1) * prime) % N;
            col_idx[base + k] = nb;
        }
    }

    // 最后一项 row_ptr[N] 由最后几个线程顺带写；这里让 gid==0 的线程来收尾，避免越界写
    if (gid == 0) {
        row_ptr[N] = N * epn;
    }

    // 2) 推理：一次均值聚合（含 self-loop）
    // out[v] = mean( features[v] 和 features[neighbors(v)] )
    for (int v = gid; v < N; v += gsz) {
        // 累加器清零
        for (int j = 0; j < F; ++j) acc[j] = 0.0f;

        // 自身
        for (int j = 0; j < F; ++j) {
            acc[j] += features[(size_t)v * F + j];
        }

        // 邻居
        const int beg = row_ptr[v];
        const int end = row_ptr[v + 1];
        const int deg = (end - beg) + 1; // +1 是 self-loop

        for (int e = beg; e < end; ++e) {
            int nb = col_idx[e];
            // 累加邻居特征
            const float* nbf = features + (size_t)nb * F;
            for (int j = 0; j < F; ++j) {
                acc[j] += nbf[j];
            }
        }

        // 均值
        const float inv_deg = 1.0f / (float)deg;
        for (int j = 0; j < F; ++j) {
            out[(size_t)v * F + j] = acc[j] * inv_deg;
        }
    }

    free(acc);
}

static inline void checkCuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s : %s\n", msg, cudaGetErrorString(e));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    // 为 device 端 malloc 开堆
    checkCuda(cudaDeviceSetLimit(cudaLimitMallocHeapSize, DEVICE_HEAP_BYTES),
              "set device malloc heap size");

    const int    N   = NUM_NODES;
    const int    F   = FEAT_DIM;
    const int    EPN = EDGES_PER_NODE;

    printf("Config: N=%d, F=%d, EPN=%d, BLOCK=%d, GRID=%d\n",
           N, F, EPN, BLOCK_SIZE_X, GRID_SIZE_X);

    size_t feats_bytes = (size_t)N * F * sizeof(float);
    size_t out_bytes   = (size_t)N * F * sizeof(float);
    size_t row_bytes   = (size_t)(N + 1) * sizeof(int);
    size_t col_bytes   = (size_t)N * EPN * sizeof(int);

    printf("Approx memory: features=%.2f MB, out=%.2f MB, CSR(row)=%.2f MB, CSR(col)=%.2f MB\n",
           feats_bytes / (1024.0*1024.0), out_bytes / (1024.0*1024.0),
           row_bytes / (1024.0*1024.0),   col_bytes / (1024.0*1024.0));

    // 统一内存或显存。这里用 cudaMallocManaged 便于调试（也可以改成 cudaMalloc）
    float* d_features = nullptr;
    float* d_out      = nullptr;
    int*   d_row_ptr  = nullptr;
    int*   d_col_idx  = nullptr;

    checkCuda(cudaMallocManaged(&d_features, feats_bytes), "alloc features");
    checkCuda(cudaMallocManaged(&d_out,      out_bytes),   "alloc out");
    checkCuda(cudaMallocManaged(&d_row_ptr,  row_bytes),   "alloc row_ptr");
    checkCuda(cudaMallocManaged(&d_col_idx,  col_bytes),   "alloc col_idx");

    // 量测 kernel 时间
    cudaEvent_t evStart, evStop;
    checkCuda(cudaEventCreate(&evStart), "event create start");
    checkCuda(cudaEventCreate(&evStop),  "event create stop");

    dim3 block(BLOCK_SIZE_X);
    dim3 grid(GRID_SIZE_X);

    checkCuda(cudaEventRecord(evStart), "record start");
    GCNInitAndInferKernel<<<grid, block>>>(d_features, d_row_ptr, d_col_idx, d_out, N, F, EPN);
    checkCuda(cudaEventRecord(evStop), "record stop");
    checkCuda(cudaEventSynchronize(evStop), "sync stop");

    float ms = 0.f;
    checkCuda(cudaEventElapsedTime(&ms, evStart, evStop), "elapsed time");
    printf("Kernel time: %.3f ms\n", ms);

    // 结果（抽样）检查（避免优化器去掉计算）
    // 随机打印一个节点前 4 维
    int sample = (N > 0 ? (N/2) : 0);
    printf("Sample node %d out[0..3]: ", sample);
    for (int j = 0; j < min(4, F); ++j) {
        printf("%.6f ", d_out[(size_t)sample * F + j]);
    }
    printf("\n");

    // 释放
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    cudaFree(d_features);
    cudaFree(d_out);
    cudaFree(d_row_ptr);
    cudaFree(d_col_idx);

    return 0;
}