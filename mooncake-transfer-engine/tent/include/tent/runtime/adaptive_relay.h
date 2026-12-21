#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#include "tent/runtime/bandwidth_relay.h"

namespace mooncake::tent {

struct RelayLoad {
    std::atomic<uint64_t> direct_bytes{0};
    std::mutex mutex;
    uint64_t relay_bytes{0};
    uint64_t relay_slots{0};
};

struct RelayQueueProfile {
    using Clock = std::chrono::steady_clock;

    uint64_t page_bytes{0};
    std::vector<size_t> initial_reads;
    double direct_us{0};
    double shared_us{0};
    double relay_us{0};
    bool adjust{false};

    double slope() const { return direct_us - shared_us + relay_us; }

    double recentShift(size_t pages, Clock::time_point now) const {
        std::lock_guard<std::mutex> lock(mutex);
        return fresh(pages, now) ? shift : 0.0;
    }

    void observe(size_t pages, size_t count, double skew_us,
                 Clock::time_point now) {
        const double residual = static_cast<double>(count) -
                                initial_reads[pages] + skew_us / slope();
        std::lock_guard<std::mutex> lock(mutex);
        if (now < last_update) return;
        const double previous = fresh(pages, now) ? shift : 0.0;
        shift = 0.75 * previous + 0.25 * std::clamp(residual, -8.0, 8.0);
        last_pages = pages;
        last_update = now;
    }

   private:
    bool fresh(size_t pages, Clock::time_point now) const {
        return pages == last_pages && now >= last_update &&
               now - last_update <= std::chrono::milliseconds(10);
    }

    mutable std::mutex mutex;
    size_t last_pages{0};
    Clock::time_point last_update{};
    double shift{0};
};

struct RelayObservation {
    using Clock = RelayQueueProfile::Clock;
    std::shared_ptr<RelayQueueProfile> profile;
    size_t pages{0};
    size_t planned{0};
    size_t completed{0};
    size_t relayed{0};
    Clock::time_point direct_end{};
    Clock::time_point relay_end{};
    std::shared_ptr<BandwidthProfile> bandwidth;
    double predicted_skew_us{0};
    bool split_owner{false};

    void complete(bool via_donor, Clock::time_point now) {
        // The proxy records both legs of an isolated split owner before
        // publishing COMPLETED. All other observations use the poll clock.
        if (split_owner) {
            if (!via_donor || direct_end == Clock::time_point{} ||
                relay_end == Clock::time_point{})
                return;
            ++relayed;
        } else if (via_donor) {
            relay_end = now;
            ++relayed;
        } else {
            direct_end = now;
        }
        if (++completed != pages || relayed != planned) return;
        const double skew_us =
            std::chrono::duration<double, std::micro>(direct_end - relay_end)
                .count();
        if (bandwidth)
            bandwidth->observe(skew_us, predicted_skew_us, now);
        else
            profile->observe(pages, relayed, skew_us, now);
    }
};

struct AdaptiveRelayPolicy {
    double direct_bandwidth_bytes_per_sec{0};
    double relay_bandwidth_bytes_per_sec{0};
    uint64_t startup_latency_us{0};
    uint64_t margin_us{0};
    uint64_t max_inflight_bytes{0};
    uint64_t max_inflight_slots{0};
    std::shared_ptr<RelayLoad> destination;
    std::shared_ptr<RelayLoad> donor;
    std::shared_ptr<RelayQueueProfile> queue_profile;
    std::shared_ptr<BandwidthProfile> bandwidth;

    struct Plan {
        size_t count{0};
        uint64_t total_bytes{0};
        uint64_t relay_bytes{0};
        double direct_us{0};
        double best_us{0};
        bool limited{false};
        size_t initial_count{0};
        size_t requested_count{0};
        uint64_t available_count{0};
        double direct_queue_us{0};
        double relay_queue_us{0};
        double feedback_reads{0};
        std::shared_ptr<RelayObservation> observation;
        BandwidthSplit split;
        uint64_t viaBytes(size_t index, uint64_t length) const {
            if (!split.via.empty()) return split.via[index];
            return index < count ? length : 0;
        }
    };

    Plan plan(const std::vector<uint64_t>& lengths, size_t chunk_size,
              uint64_t ingress_bytes = 0, double ingress_rate = 0) const {
        Plan result;
        if (!destination || !donor || !chunk_size) return result;
        for (auto length : lengths) {
            if (length >
                std::numeric_limits<uint64_t>::max() - result.total_bytes)
                return {};
            result.total_bytes += length;
        }
        if (bandwidth) {
            BandwidthLoad load;
            load.direct_bytes =
                destination->direct_bytes.load(std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lock(donor->mutex);
                load.relay_bytes = donor->relay_bytes;
                load.relay_slots = donor->relay_slots;
            }
            load.ingress_bytes = ingress_bytes;
            load.ingress_bytes_per_sec = ingress_rate;
            result.split =
                bandwidth->split(lengths, chunk_size, max_inflight_bytes,
                                 max_inflight_slots, load);
            const auto& split = result.split;
            result.direct_us = split.direct_us;
            result.best_us = split.best_us;
            result.limited = split.limited;
            result.relay_bytes = split.bytes;
            bool partial = false;
            for (size_t i = 0; i < split.via.size(); ++i) {
                if (!split.via[i]) continue;
                ++result.count;
                partial |= split.via[i] != lengths[i];
            }
            // Do not mix child-completion clocks and parent polling clocks.
            if (split.observe && (!partial || lengths.size() == 1)) {
                result.observation = std::make_shared<RelayObservation>();
                result.observation->pages = lengths.size();
                result.observation->planned = result.count;
                result.observation->bandwidth = bandwidth;
                result.observation->predicted_skew_us = split.predicted_skew_us;
                result.observation->split_owner = partial;
            }
            return result;
        }
        if (queue_profile) {
            planFromProfile(lengths, chunk_size, result);
            return result;
        }
        if (!(direct_bandwidth_bytes_per_sec > 0) ||
            !(relay_bandwidth_bytes_per_sec > 0))
            return result;
        const double direct =
            destination->direct_bytes.load(std::memory_order_relaxed);
        const double direct_us = 1e6 / direct_bandwidth_bytes_per_sec;
        const double relay_us = 1e6 / relay_bandwidth_bytes_per_sec;
        result.direct_us = (direct + result.total_bytes) * direct_us;
        result.best_us = result.direct_us;
        uint64_t bytes = 0;
        uint64_t slots = 0;
        std::lock_guard<std::mutex> lock(donor->mutex);
        for (size_t index = 0; index < lengths.size(); ++index) {
            bytes += lengths[index];
            slots += lengths[index] > chunk_size ? 2 : 1;
            if (!fits(bytes, slots)) {
                result.limited = true;
                break;
            }
            const double finish = std::max(
                bytes == result.total_bytes
                    ? 0.0
                    : (direct + (result.total_bytes - bytes)) * direct_us,
                startup_latency_us + (donor->relay_bytes + bytes) * relay_us);
            if (finish < result.best_us) {
                result.best_us = finish;
                result.count = index + 1;
                result.relay_bytes = bytes;
            }
        }
        if (result.best_us + margin_us >= result.direct_us) {
            result.count = 0;
            result.relay_bytes = 0;
        }
        return result;
    }

    bool reserve(uint64_t bytes, uint64_t slots) const {
        std::lock_guard<std::mutex> lock(donor->mutex);
        if (!fits(bytes, slots)) return false;
        donor->relay_bytes += bytes;
        donor->relay_slots += slots;
        return true;
    }

    void release(uint64_t bytes, uint64_t slots) const {
        std::lock_guard<std::mutex> lock(donor->mutex);
        donor->relay_bytes -= bytes;
        donor->relay_slots -= slots;
    }

   private:
    void planFromProfile(const std::vector<uint64_t>& lengths,
                         size_t chunk_size, Plan& result) const {
        const auto& profile = *queue_profile;
        const auto pages = lengths.size();
        const auto page = profile.page_bytes;
        if (!page || page > chunk_size ||
            pages >= profile.initial_reads.size() ||
            !std::all_of(lengths.begin(), lengths.end(),
                         [page](uint64_t length) { return length == page; }))
            return;
        result.initial_count = profile.initial_reads[pages];
        uint64_t donor_bytes, donor_slots;
        {
            std::lock_guard<std::mutex> lock(donor->mutex);
            donor_bytes = donor->relay_bytes;
            donor_slots = donor->relay_slots;
        }
        if (donor_bytes < max_inflight_bytes &&
            donor_slots < max_inflight_slots) {
            result.available_count =
                std::min<uint64_t>((max_inflight_bytes - donor_bytes) / page,
                                   max_inflight_slots - donor_slots);
        }
        const auto direct_bytes =
            destination->direct_bytes.load(std::memory_order_relaxed);
        result.direct_queue_us = direct_bytes * profile.direct_us / page;
        result.relay_queue_us = donor_bytes * profile.relay_us / page;
        if (!result.initial_count || result.initial_count >= pages) return;
        double target = result.initial_count;
        const bool drained = !direct_bytes && !donor_bytes;
        if (profile.adjust) {
            if (drained) {
                result.feedback_reads =
                    profile.recentShift(pages, RelayQueueProfile::Clock::now());
                target += result.feedback_reads;
            } else {
                target += (result.direct_queue_us - result.relay_queue_us) /
                          profile.slope();
            }
        }
        result.requested_count = static_cast<size_t>(std::ceil(
            std::clamp(target, 0.0, static_cast<double>(pages - 1)) - 0.5));
        result.count =
            std::min<uint64_t>(result.requested_count, result.available_count);
        result.limited = result.count < result.requested_count;
        result.relay_bytes = result.count * page;
        if (profile.adjust && drained && result.count && !result.limited) {
            result.observation = std::make_shared<RelayObservation>();
            result.observation->profile = queue_profile;
            result.observation->pages = pages;
            result.observation->planned = result.count;
        }
    }

    bool fits(uint64_t bytes, uint64_t slots) const {
        return bytes <= max_inflight_bytes &&
               donor->relay_bytes <= max_inflight_bytes - bytes &&
               slots <= max_inflight_slots &&
               donor->relay_slots <= max_inflight_slots - slots;
    }
};

}  // namespace mooncake::tent
