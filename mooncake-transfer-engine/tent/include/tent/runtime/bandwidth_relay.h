#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

namespace mooncake::tent {

// All byte counts are physical READ payload, after merging. No page, model,
// layer or application timing information participates in the split.
struct BandwidthLoad {
    uint64_t direct_bytes{0};
    uint64_t relay_bytes{0};
    uint64_t relay_slots{0};
    uint64_t ingress_bytes{0};
    double ingress_bytes_per_sec{0};
};

struct BandwidthSplit {
    // Index by physical owner. A partial amount is a contiguous prefix.
    std::vector<uint64_t> via;
    uint64_t bytes{0};
    double target_bytes{0};
    double direct_queue_us{0};
    double relay_queue_us{0};
    double ingress_queue_us{0};
    double bias_us{0};
    double direct_us{0};
    double best_us{0};
    double predicted_skew_us{0};  // Without the learned correction.
    bool limited{false};
    bool observe{false};
};

// A normalized intersection of two path service curves. One pair is
// calibrated for a drained destination, the other for sustained demand.
struct BandwidthAllocation {
    struct Line {
        double share{0};
        uint64_t offset_bytes{0};
        double target(uint64_t bytes) const;
    };
    Line isolated;
    Line pipelined;
    double target(uint64_t bytes, const BandwidthLoad& load) const;
};

struct BandwidthProfile {
    using Clock = std::chrono::steady_clock;

    double direct_us_per_mib{0};
    double shared_us_per_mib{0};
    double relay_us_per_mib{0};
    double startup_us{0};
    double common_us_per_mib{0};
    double feedback_weight{0};
    double max_bias_us{0};
    uint64_t feedback_ttl_us{0};
    uint64_t split_alignment{0};
    bool use_backlog{true};
    bool use_ingress{true};
    std::optional<double> fixed_fraction;
    std::optional<BandwidthAllocation> allocation;

    // A policy can be sampled without enabling per-owner logging.
    struct Counters {
        std::atomic<uint64_t> groups{0};
        std::atomic<uint64_t> eligible_bytes{0};
        std::atomic<uint64_t> planned_bytes{0};
        std::atomic<uint64_t> admitted_bytes{0};
        std::atomic<uint64_t> completed_bytes{0};
        std::atomic<uint64_t> failed_bytes{0};
        std::atomic<uint64_t> unavailable_groups{0};
        std::atomic<uint64_t> limited_groups{0};
        std::atomic<uint64_t> feedback_samples{0};

        // Updated only when staging/relay_metrics is enabled.
        std::atomic<uint64_t> queued_reads{0};
        std::atomic<uint64_t> active_reads{0};
        std::atomic<uint64_t> peak_active_reads{0};
        std::atomic<uint64_t> started_reads{0};
        std::atomic<uint64_t> queue_wait_ns{0};
        std::atomic<uint64_t> active_ns{0};
        std::atomic<uint64_t> first_hop_ns{0};
        std::atomic<uint64_t> second_hop_ns{0};
    } counters;

    bool valid() const;
    BandwidthSplit split(const std::vector<uint64_t>& lengths, size_t chunk,
                         uint64_t byte_limit, uint64_t slot_limit,
                         const BandwidthLoad& load,
                         Clock::time_point now = Clock::now()) const;
    void observe(double skew_us, double predicted_skew_us,
                 Clock::time_point now);

   private:
    bool fresh(Clock::time_point now) const;
    mutable std::mutex mutex_;
    double bias_us_{0};
    Clock::time_point last_update_{};
};

}  // namespace mooncake::tent
