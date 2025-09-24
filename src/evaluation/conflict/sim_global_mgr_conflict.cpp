// sim_global_mgr_conflict.cpp
// g++ -O2 -std=c++17 sim_global_mgr_conflict.cpp -lpthread -o sim_global_mgr_conflict

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

// ---------- 可调宏 ----------
#define NUM_THREADS        8
#define TOTAL_REQUESTS     200000      // 总请求数（全局分配到各线程）
#define FREE_PROB          0.10        // 10% 为释放请求，其余为分配
#define REQ_MIN_MB         0.5
#define REQ_MAX_MB         2.0
#define THREAD_QUOTA_GB    1.0         // 每线程配额：1GB
#define JITTER_US_MAX      80          // 借助随机微睡眠增加并发（0~JITTER_US_MAX us）
// ----------------------------

struct GlobalManager {
    // 线程配额（MB）
    const double thread_quota_mb = THREAD_QUOTA_GB * 1024.0;

    // 全局锁 + 每线程已用 MB（在锁保护下访问）
    std::mutex mtx;
    std::unordered_map<int, double> used_mb_per_thread;

    // 统计：访问全局管理器的总事件数、冲突事件数（alloc+free）
    std::atomic<uint64_t> events{0};
    std::atomic<uint64_t> conflicts{0};

    // 分配：如果该线程的 used + size <= quota 则成功；否则失败
    bool allocate(int tid, double size_mb, bool &had_conflict) {
        events.fetch_add(1, std::memory_order_relaxed);
        had_conflict = false;
        if (!mtx.try_lock()) { had_conflict = true; mtx.lock(); }
        bool ok = false;
        double &used = used_mb_per_thread[tid];
        if (used + size_mb <= thread_quota_mb + 1e-9) {
            used += size_mb;
            ok = true;
        }
        mtx.unlock();
        if (had_conflict) conflicts.fetch_add(1, std::memory_order_relaxed);
        return ok;
    }

    // 释放：不超过该线程当前使用量
    void free_mem(int tid, double size_mb, bool &had_conflict) {
        events.fetch_add(1, std::memory_order_relaxed);
        had_conflict = false;
        if (!mtx.try_lock()) { had_conflict = true; mtx.lock(); }
        double &used = used_mb_per_thread[tid];
        if (size_mb > used) size_mb = used; // 防御
        used -= size_mb;
        mtx.unlock();
        if (had_conflict) conflicts.fetch_add(1, std::memory_order_relaxed);
    }
};

int main() {
    GlobalManager mgr;

    // 把总请求尽量平均分到各线程
    int per_thread = TOTAL_REQUESTS / NUM_THREADS;
    int last_extra = TOTAL_REQUESTS - per_thread * (NUM_THREADS - 1);

    auto worker = [&](int tid, int my_requests) {
        // 保存该线程“活跃分配”的列表（释放时随机挑一个归还）
        std::vector<double> live;
        live.reserve(my_requests);

        // 随机器
        std::random_device rd;
        uint64_t seed = (rd() ^ (uint64_t)std::hash<int>{}(tid)
                         ^ (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count());
        std::mt19937_64 gen(seed);
        std::uniform_real_distribution<double> req_sz(REQ_MIN_MB, REQ_MAX_MB);
        std::bernoulli_distribution do_free(FREE_PROB);
        std::uniform_int_distribution<int> jitter(0, JITTER_US_MAX);

        for (int i = 0; i < my_requests; ++i) {
            // 为了制造更真实的重叠，给每次操作加个微小抖动
            int us = jitter(gen);
            if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));

            bool had_conflict = false;

            // 10% 概率释放（若无可释放，则转为分配）
            bool release_now = do_free(gen) && !live.empty();

            if (release_now) {
                // 随机选择一个已分配块
                std::uniform_int_distribution<size_t> pick(0, live.size() - 1);
                size_t idx = pick(gen);
                double size_mb = live[idx];

                mgr.free_mem(tid, size_mb, had_conflict);

                // 从活跃集合里移除
                live[idx] = live.back();
                live.pop_back();
            } else {
                // 分配（总是走全局管理器）
                double size_mb = req_sz(gen);
                bool ok = mgr.allocate(tid, size_mb, had_conflict);
                if (ok) {
                    live.push_back(size_mb);
                } else {
                    // 分配失败（超过该线程 1GB 配额）：此处直接忽略/统计即可
                    // 仍算发生了一次“访问管理器”的事件，并记录了可能的锁冲突
                }
            }
        }

        // （可选）线程退出前释放剩余 live（如果希望清空）
        // for (double sz : live) { bool c=false; mgr.free_mem(tid, sz, c); }
    };

    std::vector<std::thread> ths;
    ths.reserve(NUM_THREADS);
    for (int t = 0; t < NUM_THREADS; ++t) {
        int my = (t == NUM_THREADS - 1) ? last_extra : per_thread;
        ths.emplace_back(worker, t, my);
    }
    for (auto &th : ths) th.join();

    uint64_t events = mgr.events.load();
    uint64_t conflicts = mgr.conflicts.load();
    double conflict_prob = (events == 0) ? 0.0 : double(conflicts) / double(events);

    std::cout << "==== Global Manager Conflict Simulation ====\n";
    std::cout << "Threads                  : " << NUM_THREADS << "\n";
    std::cout << "Total requests           : " << TOTAL_REQUESTS << "\n";
    std::cout << "Per-request size (MB)    : [" << REQ_MIN_MB << ", " << REQ_MAX_MB << "]\n";
    std::cout << "Free probability         : " << FREE_PROB << "\n";
    std::cout << "Per-thread quota         : " << THREAD_QUOTA_GB << " GB\n";
    std::cout << "Manager access events    : " << events << "\n";
    std::cout << "Manager conflict events  : " << conflicts << "\n";
    std::cout << "Conflict probability     : " << conflict_prob << "\n";
    return 0;
}