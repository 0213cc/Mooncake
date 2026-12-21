#include "tent/runtime/bandwidth_relay.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

namespace mooncake::tent {

double BandwidthAllocation::Line::target(uint64_t bytes) const {
    return std::max(0.0, share * bytes - offset_bytes);
}

double BandwidthAllocation::target(uint64_t bytes,
                                   const BandwidthLoad& load) const {
    if (!bytes) return 0;
    // The same relay bytes can already be charged on the ingress NIC.
    // Only the two disjoint destination paths enter this estimate.
    const double queued =
        static_cast<double>(load.direct_bytes) + load.relay_bytes;
    const double weight = std::min(1.0, queued / bytes);
    return (1 - weight) * isolated.target(bytes) +
           weight * pipelined.target(bytes);
}

bool BandwidthProfile::valid() const {
    if (!split_alignment || (split_alignment & (split_alignment - 1)))
        return false;
    if (allocation) {
        const auto share = [](double x) { return x >= 0 && x <= 1; };
        return share(allocation->isolated.share) &&
               share(allocation->pipelined.share) && !fixed_fraction &&
               !feedback_weight && use_ingress && use_backlog;
    }
    const auto bounded = [](double value) {
        // Leave room for the sum of a full queue, the new payload and bias.
        constexpr double limit = std::numeric_limits<double>::max() /
                                 (8.0 * static_cast<double>(UINT64_MAX));
        return value >= 0 && value <= limit;
    };
    return bounded(direct_us_per_mib) && bounded(shared_us_per_mib) &&
           direct_us_per_mib > shared_us_per_mib && bounded(relay_us_per_mib) &&
           relay_us_per_mib > 0 && bounded(common_us_per_mib) &&
           bounded(startup_us) && bounded(max_bias_us) &&
           feedback_weight >= 0 && feedback_weight <= 1 &&
           (!feedback_weight || (feedback_ttl_us && max_bias_us)) &&
           (!fixed_fraction || (*fixed_fraction >= 0 && *fixed_fraction <= 1));
}

bool BandwidthProfile::fresh(Clock::time_point now) const {
    return now >= last_update_ &&
           std::chrono::duration<double, std::micro>(now - last_update_)
                   .count() <= feedback_ttl_us;
}

void BandwidthProfile::observe(double skew_us, double predicted_skew_us,
                               Clock::time_point now) {
    if (!feedback_weight || fixed_fraction ||
        !std::isfinite(skew_us - predicted_skew_us))
        return;
    // Estimate a residual, not an integral of last round's selected split.
    const double sample =
        std::clamp(skew_us - predicted_skew_us, -max_bias_us, max_bias_us);
    std::lock_guard<std::mutex> lock(mutex_);
    if (now < last_update_) return;
    bias_us_ = (fresh(now) ? (1 - feedback_weight) * bias_us_ : 0) +
               feedback_weight * sample;
    counters.feedback_samples.fetch_add(1, std::memory_order_relaxed);
    last_update_ = now;
}

BandwidthSplit BandwidthProfile::split(const std::vector<uint64_t>& lengths,
                                       size_t chunk, uint64_t byte_limit,
                                       uint64_t slot_limit,
                                       const BandwidthLoad& load,
                                       Clock::time_point now) const {
    BandwidthSplit result;
    if (!chunk || !valid()) return result;
    uint64_t total = 0;
    for (auto length : lengths) {
        if (!length || length > std::numeric_limits<uint64_t>::max() - total)
            return {};
        total += length;
    }
    if (!total) return result;

    constexpr double mib = 1048576.0;
    const double d = direct_us_per_mib / mib;
    const double saved = (direct_us_per_mib - shared_us_per_mib) / mib;
    const double r = relay_us_per_mib / mib;
    const double n = !allocation && use_ingress &&
                             std::isfinite(load.ingress_bytes_per_sec) &&
                             load.ingress_bytes_per_sec >= 1
                         ? 1e6 / load.ingress_bytes_per_sec
                         : 0;
    if (use_backlog && !allocation) {
        result.direct_queue_us = d * load.direct_bytes;
        result.relay_queue_us = r * load.relay_bytes;
        result.ingress_queue_us = n * load.ingress_bytes;
    }
    const bool drained = !load.direct_bytes && !load.relay_bytes &&
                         (!use_ingress || !load.ingress_bytes);
    if (!fixed_fraction && feedback_weight) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (fresh(now)) result.bias_us = bias_us_;
    }
    // Busy donor: new chunks join an existing pipeline. Both the first
    // hop and the end-to-end relay service see the same bytes. Take max,
    // never sum their outstanding service times.
    const double h = use_backlog && load.relay_bytes ? 0 : startup_us;
    const double direct = result.direct_queue_us + total * d;
    const double floor = total * common_us_per_mib / mib;
    const double direct_bias = std::max(0.0, result.bias_us);
    const double via_bias = std::max(0.0, -result.bias_us);
    auto relayTime = [&](double x) {
        return h + std::max(result.relay_queue_us + r * x,
                            result.ingress_queue_us + n * x);
    };
    auto cost = [&](uint64_t x) {
        return std::max({floor, direct + direct_bias - saved * x,
                         x ? via_bias + relayTime(x) : 0.0});
    };
    result.direct_us = result.best_us = cost(0);
    // Intersect the decreasing line with each increasing bound. When
    // a shared cut is tight, choose the left edge of the optimal plateau.
    const double headroom = direct + result.bias_us - h;
    double target;
    if (allocation) {
        target = allocation->target(total, load);
    } else if (fixed_fraction) {
        target = *fixed_fraction * total;
    } else {
        target = std::min((headroom - result.relay_queue_us) / (saved + r),
                          (direct + direct_bias - floor) / saved);
        if (n > 0)
            target = std::min(
                target, (headroom - result.ingress_queue_us) / (saved + n));
    }
    result.target_bytes = std::clamp(target, 0.0, static_cast<double>(total));
    if (!(result.target_bytes > 0)) return result;
    const uint64_t capacity =
        byte_limit - std::min(byte_limit, load.relay_bytes);
    const uint64_t slots = slot_limit - std::min(slot_limit, load.relay_slots);
    result.limited = result.target_bytes > capacity || !slots;
    if (!capacity || !slots) return result;

    // Compare the neighbours of the intersection with all-direct.
    // Equal-sized small owners are exact. For mixed sizes use
    // decreasing length, skipping owners that do not fit. Consider one
    // aligned partial large READ at the boundary. Never split a small READ.
    std::vector<size_t> order(lengths.size());
    std::iota(order.begin(), order.end(), 0);
    if (!std::is_sorted(lengths.begin(), lengths.end(), std::greater<>()))
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return lengths[a] > lengths[b];
        });

    size_t used = 0, best_prefix = 0, best_index = 0;
    uint64_t bytes = 0, used_slots = 0, best_tail = 0;
    const double goal =
        std::min(result.target_bytes, static_cast<double>(capacity));
    auto score = [&](uint64_t x) {
        return fixed_fraction || allocation ? std::abs(result.target_bytes - x)
                                            : cost(x);
    };
    double best_score = score(0);
    for (size_t i = 0; i < order.size() && bytes < goal; ++i) {
        if (used_slots == slots) {
            result.limited = true;
            break;
        }
        const size_t index = order[i];
        const uint64_t length = lengths[index];
        const uint64_t available = std::min<uint64_t>(
            capacity - bytes, slots - used_slots == 1 ? chunk : length);
        auto consider = [&](uint64_t tail) {
            if (!tail || tail > available || tail > length) return;
            const auto x = bytes + tail;
            const auto value = score(x);
            if (value < best_score ||
                (value == best_score && x < result.bytes)) {
                best_score = value;
                result.bytes = x;
                best_prefix = used;
                best_index = index;
                best_tail = tail;
            }
        };
        consider(length);
        if (length <= available && bytes + length <= goal) {
            bytes += length;
            used_slots += length > chunk ? 2 : 1;
            order[used++] = index;
            continue;
        }
        if (length > chunk && length > split_alignment) {
            const uint64_t bound =
                std::min(available, length - split_alignment);
            const uint64_t units = bound / split_alignment;
            const double wanted = (goal - bytes) / split_alignment;
            const auto k =
                wanted >= units ? units : static_cast<uint64_t>(wanted);
            consider(k * split_alignment);
            if (k < units) consider((k + 1) * split_alignment);
        }
        // A single remaining slot caps a large owner's prefix even if
        // the desired amount is far smaller than the whole owner.
        if (length > available && goal - bytes > available)
            result.limited = true;
    }
    if (!result.bytes) return result;
    result.via.resize(lengths.size());
    for (size_t i = 0; i < best_prefix; ++i)
        result.via[order[i]] = lengths[order[i]];
    result.via[best_index] = best_tail;
    if (allocation) return result;
    result.best_us = cost(result.bytes);
    result.predicted_skew_us =
        direct - saved * result.bytes - relayTime(result.bytes);
    result.observe = !fixed_fraction && feedback_weight && drained &&
                     !result.limited && result.bytes < total;
    return result;
}

}  // namespace mooncake::tent
