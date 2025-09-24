#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>

#include <unistd.h>
#include "MMUOnCPU.hpp"
#include <fstream>

#include <time.h>


//nvcc -O2 -arch=sm_70 -rdc=true bptree_one_kernel.cu MMUOnCPU.cu -lpthread -o gcn_infer
// ===================== 可调宏（规模/网格/堆） =====================
// 目标约 ~1GB：叶子(keys+vals)为大头，其它为指针/索引
#define N_KEYS            (96u * 1024u * 1024u*8)   // 全局 key 数（约 96M）
#define LEAF_KEYS         128                     // 叶子每节点容量
#define FANOUT            64                      // 内部节点扇出（每节点最多 64 个孩子）
#define N_QUERIES         (8u * 1024u * 1024u)    // 批量查询数（约 8M）

#define BLOCK_SIZE_X      1024
#define GRID_SIZE_X       16

// 每线程动态内存（字节）
#define THREAD_SCRATCH_BYTES 512

// device 端 malloc 堆大小
#define DEVICE_HEAP_BYTES    (256ULL << 20) // 256 MB
// ================================================================

// 安全检查
static inline void ck(cudaError_t e, const char* msg){
    if (e != cudaSuccess){ fprintf(stderr, "CUDA Error: %s : %s\n", msg, cudaGetErrorString(e)); std::exit(1); }
}

// 简单 xorshift32（device）
__device__ inline uint32_t xorshift32(uint32_t &s){
    uint32_t x = s; x ^= x<<13; x ^= x>>17; x ^= x<<5; s = x; return x;
}

// 计算 ceil_div
__host__ __device__ inline uint32_t ceil_div_u32(uint32_t a, uint32_t b){
    return (a + b - 1u) / b;
}

// --------------------- 单 kernel：初始化 + 查询 ---------------------
__global__ void BPTreeInitAndQueryKernel(
    // 叶子层
    int*  leaf_keys,         // [L * LEAF_KEYS]
    int*  leaf_vals,         // [L * LEAF_KEYS]
    int*  leaf_counts,       // [L]
    int*  leaf_next,         // [L]
    // 内部层（自顶向下：level 0 是根）
    int** lvl_keys,          // [n_levels]，每个是 [nodes[level]*(FANOUT-1)]
    int** lvl_child,         // [n_levels]，每个是 [nodes[level]*FANOUT]（孩子指向下层节点编号）
    int*  lvl_nodes,         // [n_levels]，每层节点数
    int   n_levels,          // 层数（>=1，含根；叶子层不在此数组）
    // 元信息
    uint32_t N,              // N_KEYS
    uint32_t L,              // 叶子节点数
    // 查询
    int*  query_keys,        // [N_QUERIES]（kernel 内随机写入）
    int*  query_results,      // [N_QUERIES]（返回值或 -1）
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

    // 每线程动态内存：小 scratch
    float* scratch1 = (float*)allocateSyncbyThr(THREAD_SCRATCH_BYTES, allocationAddress, allocationAddressPair, allocationSize, &store, memoryAllocationSpace);
    void* scratch = malloc(THREAD_SCRATCH_BYTES);
    if (!scratch) return;

    // -------------------- 1) 初始化叶子层 --------------------
    // 生成规则：让每个叶子块内 key 单调递增，块间按固定步长递增
    // 这样既“随机”又可预测，便于用公式生成上层分割键
    const uint32_t KEY_STEP = 10;          // 叶子内 key 之间的步长
    const uint32_t BASE_BIAS = 7;          // 叶子间的基数偏移，打散分布

    // 每线程 stride 填充 leaf 数组
    for (uint32_t leaf = gid; leaf < L; leaf += gsz){
        // 本叶子起始全局 key（保证全局有序）
        uint64_t leaf_base = (uint64_t)leaf * (uint64_t)LEAF_KEYS * (uint64_t)KEY_STEP + BASE_BIAS;

        // 计算此叶子实际 key 数（最后一个叶子可能不满）
        uint32_t total_before = leaf * LEAF_KEYS;
        uint32_t remain = (N > total_before) ? (N - total_before) : 0u;
        uint32_t cnt = (remain >= LEAF_KEYS) ? LEAF_KEYS : remain;

        leaf_counts[leaf] = (int)cnt;
        leaf_next[leaf]   = (leaf + 1u < L) ? (int)(leaf + 1u) : -1;

        int* kptr = leaf_keys + (size_t)leaf * LEAF_KEYS;
        int* vptr = leaf_vals + (size_t)leaf * LEAF_KEYS;

        for (uint32_t i = 0; i < LEAF_KEYS; ++i){
            if (i < cnt){
                uint64_t k = leaf_base + (uint64_t)i * KEY_STEP;
                kptr[i] = (int)k;
                vptr[i] = (int)k;  // value = key（示例）
            }else{
                kptr[i] = 0x7fffffff; // 填充无效大值
                vptr[i] = -1;
            }
        }
    }

    // -------------------- 2) 初始化内部层 --------------------
    // 由于不能网格级同步，这里用“公式法”构造每层分割键和孩子索引：
    // level 从 0(根) 到 n_levels-1，下一层要么是内部层要么是叶子层
    // 定义：对于 level l，有 nodes = lvl_nodes[l]，其孩子数为 FANOUT，
    //       第 j 个孩子（全局孩子序号）对应的叶子范围可通过 (subtree_span) 推导。
    // 我们令每个内部节点的分割键 = 其“下一孩子的最小 key - epsilon”，用 leaf 的 KEY_STEP/BASE_BIAS 公式可得最小 key。
    for (int l = 0; l < n_levels; ++l){
        const int nodes = lvl_nodes[l];
        int* K = lvl_keys[l];
        int* C = lvl_child[l];

        // 本层子树覆盖的“叶子跨度”：从本层到叶层一共 (n_levels - l) 层 FANOUT
        // 但为了不做大范围幂运算，我们按“逐层累计”地推（这里给出直接公式的近似）
        // 我们维护每层的“底层单位跨度”：叶子粒度
        // 这里用简单按层倍增：span_children = FANOUT^(n_levels-l-1)
        // 注意：若 n_levels 很小（几层），此计算是安全的。
        // 由于没有 device 端 powi，这里用循环算幂。
        uint32_t span_to_leaf = 1u;
        for (int t = l + 1; t < n_levels; ++t) span_to_leaf *= FANOUT;

        // 如果下一层就是叶子层，则孩子索引指向叶子编号；否则指向下一内部层的节点编号（按连续编号）
        bool child_is_leaf = (l == n_levels - 1);

        for (int node = gid; node < nodes; node += gsz){
            // 本节点覆盖的“叶子块”起点（以叶子编号为单位）
            uint32_t first_leaf_idx = (uint32_t)node * span_to_leaf * FANOUT;

            // 写孩子索引
            for (int f = 0; f < FANOUT; ++f){
                if (child_is_leaf){
                    // 指向叶子编号（可能越过 L，查询时会夹紧）
                    uint32_t leaf_idx = first_leaf_idx + (uint32_t)f * span_to_leaf;
                    C[node * FANOUT + f] = (int)leaf_idx;
                }else{
                    // 指向下一内部层的节点编号（按连续编号）
                    uint32_t child_node = (uint32_t)node * FANOUT + (uint32_t)f;
                    C[node * FANOUT + f] = (int)child_node;
                }
            }

            // 写分割键（FANOUT-1 个）
            // 令第 t 个分割键对应“孩子 t+1 的最小 key - 1”
            for (int sep = 0; sep < FANOUT - 1; ++sep){
                uint32_t child_leaf_idx = first_leaf_idx + (uint32_t)(sep + 1) * span_to_leaf;
                // 该孩子覆盖的叶子组中最小叶子 = child_leaf_idx
                // 其最小 key = leaf_base(child_leaf_idx) + 0*KEY_STEP + BASE_BIAS
                // leaf_base = idx * LEAF_KEYS * KEY_STEP + BASE_BIAS
                uint64_t min_key = (uint64_t)child_leaf_idx * (uint64_t)LEAF_KEYS * (uint64_t)KEY_STEP + BASE_BIAS;
                // 分割键取 min_key - 1，保证 < 分割键 の走左，>= 走右（或等价）
                int sep_key = (min_key > 0 ? (int)(min_key - 1) : 0);
                K[node * (FANOUT - 1) + sep] = sep_key;
            }
        }
        __syncthreads(); // block 内同步（不是网格同步）
    }

    // -------------------- 3) 生成查询并搜索 --------------------
    // 生成随机查询 key（落在全局 key 空间内）
    for (uint32_t i = gid; i < N_QUERIES; i += gsz){
        uint32_t seed = 0x9e3779b9u ^ (i + gid * 17u);
        uint32_t r = xorshift32(seed);
        // 生成一个目标 key，分布在可能的 key 空间附近（对齐 KEY_STEP）
        uint64_t approx_rank = (uint64_t)r % (uint64_t)N;
        uint64_t leaf = approx_rank / LEAF_KEYS;
        if (leaf >= L) leaf = L - 1;
        uint64_t offset = approx_rank % LEAF_KEYS;
        uint64_t qk = leaf * (uint64_t)LEAF_KEYS * (uint64_t)KEY_STEP + BASE_BIAS + offset * KEY_STEP;
        query_keys[i] = (int)qk;
    }

    // 搜索：从根到叶，最后在叶子二分搜索
    auto choose_child = [&](const int* K, int nsep, int key)->int{
        // 线性选择：找到第一个分割键 >= key 的位置（或末尾）
        // 即 classic B+tree：sep0,sep1,...；key<=sep0 走 child0；sep0<key<=sep1 走 child1 ...
        int pos = 0;
        while (pos < nsep && key > K[pos]) ++pos;
        return pos; // child index [0..nsep]
    };

    for (uint32_t i = gid; i < N_QUERIES; i += gsz){
        int key = query_keys[i];

        // 自根至叶
        int node_idx = 0; // 每层的“节点线性编号”
        for (int l = 0; l < n_levels; ++l){
            int nodes = lvl_nodes[l];
            const int* K = lvl_keys[l];
            const int* C = lvl_child[l];

            // 安全夹紧（防止越界）
            if (node_idx < 0) node_idx = 0;
            if (node_idx >= nodes) node_idx = nodes - 1;

            const int* Knode = K + node_idx * (FANOUT - 1);
            int child_slot = choose_child(Knode, FANOUT - 1, key);

            const int* Cnode = C + node_idx * FANOUT;
            node_idx = Cnode[child_slot];
        }

        // 到叶：node_idx 目前解释为“叶子编号”，夹紧
        if (node_idx < 0) node_idx = 0;
        if (node_idx >= (int)L) node_idx = (int)L - 1;

        const int* keys = leaf_keys + (size_t)node_idx * LEAF_KEYS;
        const int* vals = leaf_vals + (size_t)node_idx * LEAF_KEYS;
        int cnt = leaf_counts[node_idx];

        // 叶内二分
        int lo = 0, hi = cnt - 1, found = -1;
        while (lo <= hi){
            int mid = (lo + hi) >> 1;
            int mk = keys[mid];
            if (mk == key){ found = vals[mid]; break; }
            if (mk < key) lo = mid + 1; else hi = mid - 1;
        }
        query_results[i] = (found >= 0 ? found : -1);
    }

    free(scratch);
}
// ------------------------------------------------------------------

// 计算内部层节点数（从叶子往上）
static void compute_levels(uint32_t leaves, std::vector<uint32_t>& nodes_per_level){
    nodes_per_level.clear();
    // 自底向上：先算“父层”节点数，直到 1（根）
    uint32_t n = leaves;
    while (n > 1u){
        n = ceil_div_u32(n, FANOUT);
        nodes_per_level.push_back(n);
    }
    if (nodes_per_level.empty()){
        nodes_per_level.push_back(1u); // 至少一个根
    }
    // 现在 nodes_per_level[0] 是最靠近叶子的内部层，反转使 level0 为根
    std::reverse(nodes_per_level.begin(), nodes_per_level.end());
}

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

    // -------- 计算层级/数组尺寸 --------
    const uint32_t L = ceil_div_u32(N_KEYS, LEAF_KEYS); // 叶子数量

    // 计算内部各层节点数（自根到靠近叶子的顺序）
    std::vector<uint32_t> host_lvl_nodes;
    compute_levels(L, host_lvl_nodes);
    const int n_levels = (int)host_lvl_nodes.size(); // >=1

    // 统计持久显存分解
    auto MB = [](double b){ return b / (1024.0*1024.0); };
    auto GiB = [](double b){ return b / (1024.0*1024.0*1024.0); };

    size_t leaf_keys_bytes  = (size_t)L * LEAF_KEYS * sizeof(int);
    size_t leaf_vals_bytes  = (size_t)L * LEAF_KEYS * sizeof(int);
    size_t leaf_cnt_bytes   = (size_t)L * sizeof(int);
    size_t leaf_next_bytes  = (size_t)L * sizeof(int);

    size_t intl_keys_bytes_total  = 0;
    size_t intl_child_bytes_total = 0;
    for (uint32_t n : host_lvl_nodes){
        intl_keys_bytes_total  += (size_t)n * (FANOUT - 1) * sizeof(int);
        intl_child_bytes_total += (size_t)n * FANOUT       * sizeof(int);
    }

    size_t query_bytes = (size_t)N_QUERIES * sizeof(int);
    size_t result_bytes = (size_t)N_QUERIES * sizeof(int);

    // 设备端指针数组（每层一个 keys/child 指针）
    size_t ptr_arrays_bytes = sizeof(int*) * n_levels * 2 + sizeof(int) * n_levels;

    // 线程动态内存峰值估算
    const size_t threads_total = (size_t)BLOCK_SIZE_X * (size_t)GRID_SIZE_X;
    size_t dyn_peak_bytes = threads_total * THREAD_SCRATCH_BYTES;

    size_t persistent_bytes =
        leaf_keys_bytes + leaf_vals_bytes + leaf_cnt_bytes + leaf_next_bytes +
        intl_keys_bytes_total + intl_child_bytes_total +
        query_bytes + result_bytes +
        ptr_arrays_bytes;

    size_t total_peak_bytes = persistent_bytes + dyn_peak_bytes;

    printf("==== Memory breakdown (estimate) ====\n");
    printf("N_KEYS=%u, LEAF_KEYS=%u, FANOUT=%u, L(leaf)=%u, n_levels=%d\n",
           N_KEYS, LEAF_KEYS, FANOUT, L, n_levels);
    printf("Leaf keys/vals : %.2f / %.2f MB\n", MB((double)leaf_keys_bytes), MB((double)leaf_vals_bytes));
    printf("Leaf count/next: %.2f / %.2f MB\n", MB((double)leaf_cnt_bytes),  MB((double)leaf_next_bytes));
    printf("Internal keys  : %.2f MB\n", MB((double)intl_keys_bytes_total));
    printf("Internal child : %.2f MB\n", MB((double)intl_child_bytes_total));
    printf("Queries/results: %.2f / %.2f MB\n", MB((double)query_bytes), MB((double)result_bytes));
    printf("Ptr arrays     : %.2f MB\n", MB((double)ptr_arrays_bytes));
    printf("Dynamic peak   : %.2f MB (threads=%zu, per-thread=%dB)\n",
           MB((double)dyn_peak_bytes), threads_total, THREAD_SCRATCH_BYTES);
    printf("PERSISTENT     : %.2f MB (%.3f GiB)\n",
           MB((double)persistent_bytes), GiB((double)persistent_bytes));
    printf("TOTAL peak     : %.2f MB (%.3f GiB)\n",
           MB((double)total_peak_bytes), GiB((double)total_peak_bytes));
    printf("Device heap    : %.2f MB\n", MB((double)DEVICE_HEAP_BYTES));
    printf("=====================================\n");

    // -------- 分配持久显存（全部 cudaMalloc） --------
    int *d_leaf_keys=nullptr, *d_leaf_vals=nullptr, *d_leaf_counts=nullptr, *d_leaf_next=nullptr;
    ck(cudaMalloc(&d_leaf_keys,  leaf_keys_bytes), "malloc leaf_keys");
    ck(cudaMalloc(&d_leaf_vals,  leaf_vals_bytes), "malloc leaf_vals");
    ck(cudaMalloc(&d_leaf_counts,leaf_cnt_bytes),  "malloc leaf_counts");
    ck(cudaMalloc(&d_leaf_next,  leaf_next_bytes), "malloc leaf_next");
    ck(cudaMemset(d_leaf_counts, 0, leaf_cnt_bytes), "memset leaf_counts");
    ck(cudaMemset(d_leaf_next,   0xff, leaf_next_bytes), "memset leaf_next"); // -1

    // 每层内部 keys/child 数组
    std::vector<int*> h_lvl_keys(n_levels, nullptr);
    std::vector<int*> h_lvl_child(n_levels, nullptr);
    for (int l = 0; l < n_levels; ++l){
        uint32_t n = host_lvl_nodes[l];
        size_t kb = (size_t)n * (FANOUT - 1) * sizeof(int);
        size_t cb = (size_t)n * FANOUT       * sizeof(int);
        ck(cudaMalloc(&h_lvl_keys[l],  kb), "malloc lvl_keys");
        ck(cudaMalloc(&h_lvl_child[l], cb), "malloc lvl_child");
        ck(cudaMemset(h_lvl_keys[l],  0, kb), "memset lvl_keys");
        ck(cudaMemset(h_lvl_child[l], 0, cb), "memset lvl_child");
    }

    // 将“每层指针数组”和“每层节点数”下发到 device
    int** d_lvl_keys = nullptr;
    int** d_lvl_child = nullptr;
    int*  d_lvl_nodes = nullptr;
    ck(cudaMalloc(&d_lvl_keys,  sizeof(int*) * n_levels), "malloc d_lvl_keys");
    ck(cudaMalloc(&d_lvl_child, sizeof(int*) * n_levels), "malloc d_lvl_child");
    ck(cudaMalloc(&d_lvl_nodes, sizeof(int)   * n_levels), "malloc d_lvl_nodes");
    ck(cudaMemcpy(d_lvl_keys,  h_lvl_keys.data(),  sizeof(int*) * n_levels, cudaMemcpyHostToDevice), "cpy d_lvl_keys");
    ck(cudaMemcpy(d_lvl_child, h_lvl_child.data(), sizeof(int*) * n_levels, cudaMemcpyHostToDevice), "cpy d_lvl_child");
    // host_lvl_nodes 是 u32，这里转成 int
    std::vector<int> h_nodes_i(n_levels, 0);
    for (int i = 0; i < n_levels; ++i) h_nodes_i[i] = (int)host_lvl_nodes[i];
    ck(cudaMemcpy(d_lvl_nodes, h_nodes_i.data(), sizeof(int) * n_levels, cudaMemcpyHostToDevice), "cpy d_lvl_nodes");

    // 查询/结果
    int *d_queries=nullptr, *d_results=nullptr;
    ck(cudaMalloc(&d_queries, query_bytes), "malloc queries");
    ck(cudaMalloc(&d_results, result_bytes), "malloc results");

    // -------- 计时并发 kernel --------
    cudaEvent_t evS, evT;
    ck(cudaEventCreate(&evS), "evS");
    ck(cudaEventCreate(&evT), "evT");

    dim3 block(BLOCK_SIZE_X);
    dim3 grid (GRID_SIZE_X);

    ck(cudaEventRecord(evS), "record S");
    BPTreeInitAndQueryKernel<<<grid, block>>>(
        d_leaf_keys, d_leaf_vals, d_leaf_counts, d_leaf_next,
        d_lvl_keys, d_lvl_child, d_lvl_nodes, n_levels,
        N_KEYS, L,
        d_queries, d_results, allocationAddress, allocationSize, allocationAddressPair, d_array, memoryAllocationSpace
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

    // 抽样读回结果，防止编译器优化
    int sample[8];
    ck(cudaMemcpy(sample, d_results, sizeof(sample), cudaMemcpyDeviceToHost), "cpy sample");
    printf("Results sample: ");
    for (int i = 0; i < 8; ++i) printf("%d ", sample[i]);
    printf("\n");

    // -------- 释放 --------
    cudaEventDestroy(evS); cudaEventDestroy(evT);

    cudaFree(d_leaf_keys);  cudaFree(d_leaf_vals);
    cudaFree(d_leaf_counts);cudaFree(d_leaf_next);

    for (int l = 0; l < n_levels; ++l){
        cudaFree(h_lvl_keys[l]);
        cudaFree(h_lvl_child[l]);
    }
    cudaFree(d_lvl_keys); cudaFree(d_lvl_child); cudaFree(d_lvl_nodes);

    cudaFree(d_queries); cudaFree(d_results);
    return 0;
}