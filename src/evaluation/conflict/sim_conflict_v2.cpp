// sim_conflict_v2.cpp
// g++ -O2 -std=c++17 sim_conflict_v2.cpp -lpthread -o sim_conflict_v2 -lpthread
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#define f 0.98

struct Config {
    int     num_threads        = 8;
    int     total_requests     = 100000;    // 100K
    double  req_min_mb         = 0.5;
    double  req_max_mb         = 2.0;
    double  private_mem_gb     = 1.0;       // per thread
    double  borrow_block_mb    = 1.0;       // global borrow/return granularity
    double  free_prob          = 0.10;      // 10% free requests
    bool    jitter_us_on_sync  = true;      // add small jitter to increase overlap
};

struct AllocRecord {
    double size_mb;
    // 简化：不区分分配来自私有/借用，只统计“使用量”
};

int main() {
    Config cfg;

    // 基本单位
    const uint64_t MB = 1024ULL * 1024ULL;

    // 全局统计
    std::atomic<uint64_t> global_borrow_events{0};
    std::atomic<uint64_t> global_borrow_conflicts{0};
    std::atomic<uint64_t> global_return_events{0};
    std::atomic<uint64_t> global_return_conflicts{0};
    std::atomic<uint64_t> global_borrowed_mb{0};
    std::atomic<uint64_t> global_returned_mb{0};

    // 全局借用互斥锁（模拟全局内存管理的临界区）
    std::mutex global_mutex;

    // 将总请求分摊给各线程
    int per_thread = cfg.total_requests / cfg.num_threads;
    int last_extra = cfg.total_requests - per_thread * (cfg.num_threads - 1);

    auto worker = [&](int tid, int my_requests) {
        // 线程私有容量（MB）
        const double private_cap_mb = cfg.private_mem_gb * 1024.0;
        // 当前线程状态
        double used_mb = 0.0;          // 已使用（所有分配总和）
        double borrowed_cap_mb = 0.0;  // 已借用的“容量”（可被归还）

        std::vector<AllocRecord> live; 
        live.reserve(my_requests);

        // 随机数
        std::random_device rd;
        std::mt19937_64 gen(rd() ^ (uint64_t(std::hash<std::thread::id>{}(std::this_thread::get_id()))));
        std::uniform_real_distribution<double> req_sz(cfg.req_min_mb, cfg.req_max_mb);
        std::bernoulli_distribution do_free(cfg.free_prob);
        std::uniform_int_distribution<int> jitter(0, 80); // 0~80 微秒
        std::uniform_int_distribution<size_t> pick_idx;   // 动态重置范围

        auto total_cap_mb = [&]() { return private_cap_mb + borrowed_cap_mb; };
        auto utilization  = [&]() { 
            double cap = total_cap_mb();
            return cap > 0 ? (used_mb / cap) : 1.0; 
        };

        // 向全局借用（以1MB粒度）
        auto borrow_from_global = [&](uint64_t blocks) {
            if (blocks == 0) return;
            global_borrow_events.fetch_add(1, std::memory_order_relaxed);
            if (cfg.jitter_us_on_sync) {
                std::this_thread::sleep_for(std::chrono::microseconds(jitter(gen)));
            }
            bool conflicted = false;
            if (!global_mutex.try_lock()) { conflicted = true; global_mutex.lock(); }
            // 临界区：借用 blocks * borrow_block_mb
            uint64_t mb = blocks * (uint64_t)cfg.borrow_block_mb;
            borrowed_cap_mb += (double)mb;
            global_borrowed_mb.fetch_add(mb, std::memory_order_relaxed);
            global_mutex.unlock();
            if (conflicted) global_borrow_conflicts.fetch_add(1, std::memory_order_relaxed);
        };

        // 将多余的借用容量归还给全局（以1MB粒度）
        auto return_to_global = [&](uint64_t blocks) {
            if (blocks == 0) return;
            global_return_events.fetch_add(1, std::memory_order_relaxed);
            if (cfg.jitter_us_on_sync) {
                std::this_thread::sleep_for(std::chrono::microseconds(jitter(gen)));
            }
            bool conflicted = false;
            if (!global_mutex.try_lock()) { conflicted = true; global_mutex.lock(); }
            uint64_t mb = blocks * (uint64_t)cfg.borrow_block_mb;
            // 实际可归还不超过已借用容量
            double can_return = std::min<double>(mb, borrowed_cap_mb);
            borrowed_cap_mb -= can_return;
            global_returned_mb.fetch_add((uint64_t)std::llround(can_return), std::memory_order_relaxed);
            global_mutex.unlock();
            if (conflicted) global_return_conflicts.fetch_add(1, std::memory_order_relaxed);
        };

        for (int i = 0; i < my_requests; ++i) {
            bool do_release = do_free(gen) && !live.empty();
            if (do_release) {
                // 随机释放一个已分配块
                std::uniform_int_distribution<size_t> pick(0, live.size() - 1);
                size_t idx = pick(gen);
                used_mb -= live[idx].size_mb;
                // 移除记录
                live[idx] = live.back();
                live.pop_back();

                // 按要求：仅在“完成一次借用之后”才检查并归还。
                // 因此这里释放后不触发归还逻辑（保持题意）。
                continue;
            }

            // 分配路径
            double sz = req_sz(gen);

            // 1) 先看私有是否足够装下新增使用量（不改变容量）
            double free_cap_mb = total_cap_mb() - used_mb;
            if (free_cap_mb + 1e-9 < sz) {
                // 不够：需要借用
                double deficit = sz - free_cap_mb;
                // 按块上取整
                uint64_t need_blocks = (uint64_t)std::ceil(deficit / cfg.borrow_block_mb);
                borrow_from_global(need_blocks);
                // 借用完成 → 立刻检查利用率；若 < 90%，归还一部分
                double util = utilization();
                if (util < f) {
                    // 目标总容量 = used / f
                    double target_total_cap = used_mb / f;
                    double target_borrow = std::max(0.0, target_total_cap - private_cap_mb);
                    // 向下取到块边界（保持利用率≥90% 需谨慎，这里保守用向上取整后再比对）
                    uint64_t target_blocks = (uint64_t)std::ceil(target_borrow / cfg.borrow_block_mb);
                    double current_blocks  = borrowed_cap_mb / cfg.borrow_block_mb;
                    if (current_blocks > target_blocks) {
                        uint64_t return_blocks = (uint64_t)std::floor(current_blocks - target_blocks);
                        if (return_blocks > 0) {
                            return_to_global(return_blocks);
                        }
                    }
                }
            }

            // 到这里一定有足够容量
            used_mb += sz;
            live.push_back(AllocRecord{sz});
        }
    };

    std::vector<std::thread> ths;
    ths.reserve(cfg.num_threads);
    for (int t = 0; t < cfg.num_threads; ++t) {
        int my = (t == cfg.num_threads - 1) ? last_extra : per_thread;
        ths.emplace_back(worker, t, my);
    }
    for (auto &th : ths) th.join();

    // 汇总
    uint64_t be = global_borrow_events.load();
    uint64_t bc = global_borrow_conflicts.load();
    uint64_t re = global_return_events.load();
    uint64_t rc = global_return_conflicts.load();

    double borrow_conflict_prob = (be == 0) ? 0.0 : double(bc) / double(be);
    double return_conflict_prob = (re == 0) ? 0.0 : double(rc) / double(re);

    std::cout << "==== Simulation (100K requests, 10% frees) ====\n";
    std::cout << "Threads                    : " << cfg.num_threads << "\n";
    std::cout << "Per-request size (MB)      : [" << cfg.req_min_mb << ", " << cfg.req_max_mb << "]\n";
    std::cout << "Private memory / thread    : " << cfg.private_mem_gb << " GB\n";
    std::cout << "Borrow/Return block (MB)   : " << cfg.borrow_block_mb << "\n";
    std::cout << "Free probability           : " << cfg.free_prob << "\n";
    std::cout << "Borrow events              : " << be << "\n";
    std::cout << "Borrow conflicts           : " << bc << "\n";
    std::cout << "Borrow conflict probability: " << borrow_conflict_prob << "\n";
    std::cout << "Return events              : " << re << "\n";
    std::cout << "Return conflicts           : " << rc << "\n";
    std::cout << "Return conflict probability: " << return_conflict_prob << "\n";
    std::cout << "Total borrowed (MB)        : " << global_borrowed_mb.load() << "\n";
    std::cout << "Total returned (MB)        : " << global_returned_mb.load() << "\n";
    return 0;
}