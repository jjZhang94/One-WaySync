// sim_two_phases_compact.cpp
// g++ -O2 -std=c++17 sim_two_phases_compact.cpp -lpthread -o sim_two_phases_compact
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

// ================== 宏定义 ==================
#define UTIL_THRESHOLD   0.999   // 利用率阈值：借用完成后若低于该值，则归还部分借用
#define FREE_PROB_PHASEA 0.10   // 阶段 A free 概率
#define FREE_PROB_PHASEB 0.80   // 阶段 B free 概率
// ============================================

struct Config {
    int     num_threads              = 8;
    int     total_requests_per_phase = 100000; // 每个阶段 100K
    double  req_min_mb               = 0.5;
    double  req_max_mb               = 2.0;
    double  private_mem_gb           = 1.0;    // per thread
    double  borrow_block_mb          = 1.0;    // global borrow/return granularity
    bool    jitter_us_on_sync        = true;   // 小抖动增强重叠
};

struct PhaseStats {
    std::atomic<uint64_t> borrow_events{0};
    std::atomic<uint64_t> borrow_conflicts{0};
    std::atomic<uint64_t> return_events{0};
    std::atomic<uint64_t> return_conflicts{0};
    std::atomic<uint64_t> borrowed_mb{0};
    std::atomic<uint64_t> returned_mb{0};
};

struct ThreadState {
    double private_cap_mb   = 0.0;   // 固定：每线程私有容量 = 1GB
    double used_mb          = 0.0;   // 已用
    double borrowed_cap_mb  = 0.0;   // 当前借用容量（可归还）

    std::vector<double> live;        // 活动分配记录（只记录大小）

    // 随机
    std::mt19937_64 gen;
    std::uniform_int_distribution<int> jitter{0,80}; // 微睡眠
};

struct CompactMetrics {
    // 每线程
    double util             = 1.0;   // used / (private+borrowed)
    double borrow_compact   = 1.0;   // min_borrow_needed / borrowed_cap (borrowed_cap>0)
    double borrow_overhead  = 0.0;   // borrowed_cap - min_borrow_needed
    double slack_mb         = 0.0;   // total_cap - used
    double used_mb          = 0.0;
    double borrowed_cap_mb  = 0.0;
};

int main() {
    Config cfg;
    std::mutex global_mutex;     // 模拟 global memory manager

    PhaseStats phase_stats[2];

    // 初始化每线程状态（跨阶段沿用）
    std::vector<ThreadState> tstates(cfg.num_threads);
    for (int t = 0; t < cfg.num_threads; ++t) {
        auto &st = tstates[t];
        st.private_cap_mb = cfg.private_mem_gb * 1024.0;
        st.used_mb = 0.0;
        st.borrowed_cap_mb = 0.0;
        st.live.reserve(cfg.total_requests_per_phase / cfg.num_threads + 2048);
        std::random_device rd;
        uint64_t seed = (rd() ^ (uint64_t)std::hash<int>{}(t)
                        ^ (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count());
        st.gen.seed(seed);
    }

    auto run_phase = [&](int phase_idx, double free_prob) {
        // 将总请求分摊给各线程
        int per_thread = cfg.total_requests_per_phase / cfg.num_threads;
        int last_extra = cfg.total_requests_per_phase - per_thread * (cfg.num_threads - 1);

        auto worker = [&](int tid, int my_requests) {
            auto &st = tstates[tid];

            std::uniform_real_distribution<double> req_sz(cfg.req_min_mb, cfg.req_max_mb);
            std::bernoulli_distribution do_free(free_prob);

            auto total_cap_mb = [&]() { return st.private_cap_mb + st.borrowed_cap_mb; };
            auto utilization  = [&]() {
                double cap = total_cap_mb();
                return cap > 0 ? (st.used_mb / cap) : 1.0;
            };

            auto borrow_from_global = [&](uint64_t blocks) {
                if (blocks == 0) return;
                phase_stats[phase_idx].borrow_events.fetch_add(1, std::memory_order_relaxed);
                if (cfg.jitter_us_on_sync)
                    std::this_thread::sleep_for(std::chrono::microseconds(st.jitter(st.gen)));
                bool conflicted = false;
                if (!global_mutex.try_lock()) { conflicted = true; global_mutex.lock(); }
                uint64_t mb = blocks * (uint64_t)cfg.borrow_block_mb;
                st.borrowed_cap_mb += (double)mb;
                phase_stats[phase_idx].borrowed_mb.fetch_add(mb, std::memory_order_relaxed);
                global_mutex.unlock();
                if (conflicted)
                    phase_stats[phase_idx].borrow_conflicts.fetch_add(1, std::memory_order_relaxed);
            };

            auto return_to_global = [&](uint64_t blocks) {
                if (blocks == 0) return;
                phase_stats[phase_idx].return_events.fetch_add(1, std::memory_order_relaxed);
                if (cfg.jitter_us_on_sync)
                    std::this_thread::sleep_for(std::chrono::microseconds(st.jitter(st.gen)));
                bool conflicted = false;
                if (!global_mutex.try_lock()) { conflicted = true; global_mutex.lock(); }
                uint64_t mb = blocks * (uint64_t)cfg.borrow_block_mb;
                double can_return = std::min<double>(mb, st.borrowed_cap_mb);
                st.borrowed_cap_mb -= can_return;
                phase_stats[phase_idx].returned_mb.fetch_add((uint64_t)std::llround(can_return), std::memory_order_relaxed);
                global_mutex.unlock();
                if (conflicted)
                    phase_stats[phase_idx].return_conflicts.fetch_add(1, std::memory_order_relaxed);
            };

            for (int i = 0; i < my_requests; ++i) {
                bool do_release_now = do_free(st.gen) && !st.live.empty();
                if (do_release_now) {
                    std::uniform_int_distribution<size_t> pick(0, st.live.size() - 1);
                    size_t idx = pick(st.gen);
                    st.used_mb -= st.live[idx];
                    st.live[idx] = st.live.back();
                    st.live.pop_back();
                    // 注意：释放后不触发归还检查（仅“借用完成后”才检查），保持题意。
                    continue;
                }

                // 分配
                double sz = req_sz(st.gen);

                // 先看是否有足够可用容量
                double free_cap = (st.private_cap_mb + st.borrowed_cap_mb) - st.used_mb;
                if (free_cap + 1e-9 < sz) {
                    // 不够，需借用（按块上取整）
                    double deficit = sz - free_cap;
                    uint64_t need_blocks = (uint64_t)std::ceil(deficit / cfg.borrow_block_mb);
                    borrow_from_global(need_blocks);

                    // 借用完成 → 若利用率 < 阈值，则归还部分借用
                    double util = utilization();
                    if (util < UTIL_THRESHOLD) {
                        double target_total_cap = st.used_mb / UTIL_THRESHOLD;
                        double target_borrow = std::max(0.0, target_total_cap - st.private_cap_mb);
                        uint64_t target_blocks = (uint64_t)std::ceil(target_borrow / cfg.borrow_block_mb);
                        double current_blocks_d = st.borrowed_cap_mb / cfg.borrow_block_mb;
                        uint64_t current_blocks = (uint64_t)std::floor(current_blocks_d + 1e-9);
                        if (current_blocks > target_blocks) {
                            uint64_t return_blocks = current_blocks - target_blocks;
                            if (return_blocks > 0) return_to_global(return_blocks);
                        }
                    }
                }

                // 真正占用
                st.used_mb += sz;
                st.live.push_back(sz);
            }
        };

        std::vector<std::thread> ths;
        ths.reserve(cfg.num_threads);
        for (int t = 0; t < cfg.num_threads; ++t) {
            int my = (t == cfg.num_threads - 1) ? last_extra : per_thread;
            ths.emplace_back(worker, t, my);
        }
        for (auto &th : ths) th.join();
    };

    auto print_phase_stats = [&](int idx, const char* name){
        auto &ps = phase_stats[idx];
        uint64_t be = ps.borrow_events.load();
        uint64_t bc = ps.borrow_conflicts.load();
        uint64_t re = ps.return_events.load();
        uint64_t rc = ps.return_conflicts.load();
        double borrow_conflict_prob = (be == 0) ? 0.0 : double(bc)/double(be);
        double return_conflict_prob = (re == 0) ? 0.0 : double(rc)/double(re);

        std::cout << "==== " << name << " (events) ====\n";
        std::cout << "Borrow events              : " << be << "\n";
        std::cout << "Borrow conflicts           : " << bc << "\n";
        std::cout << "Borrow conflict probability: " << borrow_conflict_prob << "\n";
        std::cout << "Return events              : " << re << "\n";
        std::cout << "Return conflicts           : " << rc << "\n";
        std::cout << "Return conflict probability: " << return_conflict_prob << "\n";
        std::cout << "Total borrowed (MB)        : " << ps.borrowed_mb.load() << "\n";
        std::cout << "Total returned (MB)        : " << ps.returned_mb.load() << "\n";
    };

    auto evaluate_compactness = [&](const char* name){
        std::vector<CompactMetrics> cm(cfg.num_threads);
        for (int t = 0; t < cfg.num_threads; ++t) {
            const auto &st = tstates[t];
            double total_cap = st.private_cap_mb + st.borrowed_cap_mb;
            double util = (total_cap > 0) ? (st.used_mb / total_cap) : 1.0;

            double min_borrow_needed = std::max(0.0, st.used_mb - st.private_cap_mb);
            double borrow_compact = 1.0;
            double overhead = 0.0;
            if (st.borrowed_cap_mb > 1e-9) {
                borrow_compact = std::min(1.0, std::max(0.0, min_borrow_needed / st.borrowed_cap_mb));
                overhead = st.borrowed_cap_mb - min_borrow_needed;
                if (overhead < 0) overhead = 0;
            }
            double slack = total_cap - st.used_mb;

            cm[t] = {util, borrow_compact, overhead, slack, st.used_mb, st.borrowed_cap_mb};
        }

        // 汇总
        auto avg = [&](auto proj){
            double s = 0.0;
            for (auto &x : cm) s += proj(x);
            return s / cm.size();
        };
        auto mn = [&](auto proj){
            double v = proj(cm[0]);
            for (auto &x : cm) v = std::min(v, proj(x));
            return v;
        };
        auto mx = [&](auto proj){
            double v = proj(cm[0]);
            for (auto &x : cm) v = std::max(v, proj(x));
            return v;
        };

        std::cout << "\n==== " << name << " (per-thread compactness) ====\n";
        std::cout << std::fixed << std::setprecision(4);
        for (int t = 0; t < cfg.num_threads; ++t) {
            std::cout << "T" << t
                      << " util="            << cm[t].util
                      << " borrow_compact="  << cm[t].borrow_compact
                      << " overheadMB="      << cm[t].borrow_overhead
                      << " slackMB="         << cm[t].slack_mb
                      << " usedMB="          << cm[t].used_mb
                      << " borrowedMB="      << cm[t].borrowed_cap_mb
                      << "\n";
        }
        std::cout << "---- summary (avg/min/max) ----\n";
        std::cout << "util            avg=" << avg([](auto&x){return x.util;})
                  << " min=" << mn([](auto&x){return x.util;})
                  << " max=" << mx([](auto&x){return x.util;}) << "\n";
        std::cout << "borrow_compact  avg=" << avg([](auto&x){return x.borrow_compact;})
                  << " min=" << mn([](auto&x){return x.borrow_compact;})
                  << " max=" << mx([](auto&x){return x.borrow_compact;}) << "\n";
        std::cout << "overheadMB      avg=" << avg([](auto&x){return x.borrow_overhead;})
                  << " min=" << mn([](auto&x){return x.borrow_overhead;})
                  << " max=" << mx([](auto&x){return x.borrow_overhead;}) << "\n";
        std::cout << "slackMB         avg=" << avg([](auto&x){return x.slack_mb;})
                  << " min=" << mn([](auto&x){return x.slack_mb;})
                  << " max=" << mx([](auto&x){return x.slack_mb;}) << "\n";
    };

    // 基本配置打印
    std::cout << "Threads                 : " << cfg.num_threads << "\n";
    std::cout << "Per-request size (MB)   : [" << cfg.req_min_mb << ", " << cfg.req_max_mb << "]\n";
    std::cout << "Private memory/thread   : " << cfg.private_mem_gb << " GB\n";
    std::cout << "Borrow/Return block (MB): " << cfg.borrow_block_mb << "\n";
    std::cout << "UTIL_THRESHOLD          : " << UTIL_THRESHOLD << "\n\n";

    // 阶段 A：10% 释放
    run_phase(/*phase_idx=*/0, /*free_prob=*/FREE_PROB_PHASEA);
    print_phase_stats(0, "Phase A (free_prob=10%)");
    evaluate_compactness("Phase A compactness");

    // 阶段 B：60% 释放
    run_phase(/*phase_idx=*/1, /*free_prob=*/FREE_PROB_PHASEB);
    std::cout << "\n";
    print_phase_stats(1, "Phase B (free_prob=60%)");
    evaluate_compactness("Phase B compactness");

    return 0;
}