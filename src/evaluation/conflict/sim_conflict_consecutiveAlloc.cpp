// g++ -O2 -std=c++17 sim_conflict.cpp -lpthread -o sim_conflict
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

struct Config {
    int  num_threads        = 8;         // 线程数
    int  total_requests     = 100000;     // 总请求数（全局分摊到各线程）
    double req_min_mb       = 0.5;       // 每个请求最小大小 (MB)
    double req_max_mb       = 1.0;       // 每个请求最大大小 (MB)
    double private_mem_gb   = 1.0;       // 每线程私有内存 (GB)
    double borrow_block_mb  = 1.0;       // 向全局借用的块大小 (MB)
    bool jitter_us_on_borrow= true;      // 借用时随机微睡眠，增加并发概率
};

int main() {
    Config cfg;

    // 基本单位换算
    const uint64_t MB = 1024ULL * 1024ULL;
    const uint64_t GB = 1024ULL * MB;

    // 全局统计
    std::atomic<uint64_t> global_borrow_events{0};  // 借用尝试次数（事件数）
    std::atomic<uint64_t> global_conflicts{0};      // 借用时锁竞争次数
    std::atomic<uint64_t> global_borrowed_mb{0};    // 借用成功的总MB

    // 全局“借用”锁（模拟全局内存管理的串行临界区）
    std::mutex global_borrow_mutex;

    // 将总请求平均分给各线程（最后一个线程多余的全拿）
    int per_thread = cfg.total_requests / cfg.num_threads;
    int last_extra = cfg.total_requests - per_thread * (cfg.num_threads - 1);

    auto worker = [&](int tid, int my_requests) {
        // 线程私有内存预算（MB）
        double private_budget_mb = cfg.private_mem_gb * 1024.0;

        // 线程随机数引擎
        std::random_device rd;
        std::mt19937_64 gen(rd() ^ (uint64_t(std::hash<std::thread::id>{}(std::this_thread::get_id()))));
        std::uniform_real_distribution<double> req_sz(cfg.req_min_mb, cfg.req_max_mb);
        std::uniform_int_distribution<int> jitter(0, 80); // 0~80 微秒

        for (int i = 0; i < my_requests; ++i) {
            double sz_mb = req_sz(gen);

            // 尝试从私有内存分配
            if (private_budget_mb >= sz_mb) {
                private_budget_mb -= sz_mb;
                continue;
            }

            // 私有不足，需向 global 以 1MB 粒度借用 ceil(sz/1MB) 块
            uint64_t need_blocks = (uint64_t)std::ceil(sz_mb / cfg.borrow_block_mb);
            uint64_t need_mb = need_blocks * (uint64_t)cfg.borrow_block_mb;

            // 统计一次“借用事件”
            global_borrow_events.fetch_add(1, std::memory_order_relaxed);

            // 增加一点随机微睡眠，制造重叠
            if (cfg.jitter_us_on_borrow) {
                std::this_thread::sleep_for(std::chrono::microseconds(jitter(gen)));
            }

            // 记录是否发生锁竞争
            bool conflicted = false;
            if (!global_borrow_mutex.try_lock()) {
                conflicted = true;
                // 等待进入临界区
                global_borrow_mutex.lock();
            }
            // —— 临界区：模拟从全局池借用 need_mb ——
            global_borrowed_mb.fetch_add(need_mb, std::memory_order_relaxed);
            // 释放锁
            global_borrow_mutex.unlock();

            if (conflicted) {
                global_conflicts.fetch_add(1, std::memory_order_relaxed);
            }

            // 借到的内存视作满足本次请求（本模型不做归还，专注测冲突概率）
        }
    };

    std::vector<std::thread> ths;
    ths.reserve(cfg.num_threads);
    for (int t = 0; t < cfg.num_threads; ++t) {
        int my = (t == cfg.num_threads - 1) ? last_extra : per_thread;
        ths.emplace_back(worker, t, my);
    }
    for (auto &th : ths) th.join();

    uint64_t events   = global_borrow_events.load();
    uint64_t conflicts= global_conflicts.load();
    uint64_t borrowed = global_borrowed_mb.load();

    // 冲突“概率”定义为：有并发竞争的借用事件 / 所有借用事件
    // 注：并非所有请求都会借用（很多被私有 1GB 吃掉了）
    double conflict_prob = (events == 0) ? 0.0 : (double)conflicts / (double)events;

    std::cout << "==== Simulation Result ====\n";
    std::cout << "Threads                 : " << cfg.num_threads << "\n";
    std::cout << "Total requests          : " << cfg.total_requests << "\n";
    std::cout << "Per-request size (MB)   : [" << cfg.req_min_mb << ", " << cfg.req_max_mb << "]\n";
    std::cout << "Private memory / thread : " << cfg.private_mem_gb << " GB\n";
    std::cout << "Borrow block size       : " << cfg.borrow_block_mb << " MB\n";
    std::cout << "Borrow events           : " << events << "\n";
    std::cout << "Conflict events         : " << conflicts << "\n";
    std::cout << "Total borrowed (MB)     : " << borrowed << "\n";
    std::cout << "Conflict probability    : " << conflict_prob << "\n";
    return 0;
}