#pragma once

// The Store owns the parent scatter operation, callbacks and segment leases.
// Each child batch has its own TENT handle and a named routing policy.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <thread>
#include <vector>

#include "tent/common/types.h"

namespace mooncake::fixed_refill {

constexpr size_t kRead = 512 * 1024;
constexpr size_t kPerPage = 8;
constexpr size_t kPagesPerBatch = 6;
constexpr size_t kWidth = kPagesPerBatch * kPerPage;
enum Path : size_t { Relay, Direct };
enum class Mode { Joined, Independent };

inline const char* policy_name(Path path) {
    return path == Relay ? "kv-relay" : "kv-direct";
}

struct Plan {
    std::vector<tent::Request> part[2];
};

inline bool valid_reads(const std::vector<tent::Request>& reads,
                        size_t limit = 32) {
    if (reads.empty() || reads.size() > limit * kPerPage ||
        reads.size() % kPerPage)
        return false;
    std::vector<uintptr_t> destinations;
    destinations.reserve(reads.size());
    for (const auto& r : reads) {
        if (r.opcode != tent::Request::READ || r.length != kRead || !r.source ||
            r.target_id != reads.front().target_id || r.policy_name ||
            r.transport_hint != tent::UNSPEC)
            return false;
        destinations.push_back(reinterpret_cast<uintptr_t>(r.source));
    }
    std::sort(destinations.begin(), destinations.end());
    for (size_t i = 1; i < destinations.size(); ++i)
        if (destinations[i] - destinations[i - 1] < kRead) return false;
    return true;
}

// Match the fixed profile by assigning the first 3/8 of each batch in
// remote address order to the relay. Store interleaves K and V fragments.
inline bool plan(const std::vector<tent::Request>& reads,
                 std::vector<Plan>& out) {
    if (!out.empty() || !valid_reads(reads)) return false;
    out.resize((reads.size() + kWidth - 1) / kWidth);
    for (size_t first = 0; first < reads.size(); first += kWidth) {
        auto& parts = out[first / kWidth].part;
        size_t count = std::min(kWidth, reads.size() - first);
        size_t via = count * 3 / 8;
        parts[Relay].reserve(via);
        parts[Direct].reserve(count - via);
        std::array<size_t, kWidth> order;
        std::iota(order.begin(), order.begin() + count, first);
        std::sort(order.begin(), order.begin() + count,
                  [&](size_t a, size_t b) {
                      return reads[a].target_offset < reads[b].target_offset;
                  });
        for (size_t i = 0; i < count; ++i) {
            const auto& r = reads[order[i]];
            if (i &&
                r.target_offset - reads[order[i - 1]].target_offset < kRead)
                return false;
            const Path path = i < via ? Relay : Direct;
            auto& part = parts[path];
            part.push_back(r);
            part.back().policy_name = policy_name(path);
        }
    }
    return true;
}

struct Lane {
    tent::BatchID id{};
    size_t next{};
    uint64_t pending{};
    bool rejected{};
};

struct Counters {
    size_t posts[2]{};
    size_t bytes[2]{};
};

inline bool terminal(tent::TransferStatusEnum state) {
    return state == tent::COMPLETED || state == tent::FAILED ||
           state == tent::TIMEOUT || state == tent::CANCELED;
}

struct FixedSchedule {
    std::vector<Plan> batches;
    void choose(const Lane (&)[2]) {}
    const auto* take(Path p, size_t index) const {
        return index == batches.size() ? nullptr : &batches[index].part[p];
    }
};

// One owning thread per parent. Poll both lanes even on failure. No return,
// retry, slot reuse or segment close while a device may still be writing.
// As in waitUntilTerminal(), an indeterminate status is NOT a completion.
// Exceptions after submission must never unwind through a live destination.
template <class Engine, class Schedule>
bool drive(Engine& engine, Schedule& work, Mode mode, Counters& stats,
           std::chrono::seconds timeout) noexcept {
    Lane lanes[2];
    bool failed = false;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
        if (std::chrono::steady_clock::now() >= deadline) failed = true;
        // F1 posts a pair after both lanes drain. F2 and the whole-page
        // policies refill each free lane independently.
        const bool both_idle = !lanes[0].id && !lanes[1].id;
        if (!failed && (both_idle || mode == Mode::Independent)) {
            work.choose(lanes);
            for (Path p : {Relay, Direct}) {
                auto& lane = lanes[p];
                if (failed || lane.id) continue;
                const auto* next = work.take(p, lane.next);
                if (!next) continue;
                const auto& part = *next;
                if (part.empty() || part.size() >= 64) {
                    failed = true;
                    break;
                }
                lane.id = engine.allocateBatch(part.size());
                if (!lane.id) {
                    failed = true;
                    break;
                }
                lane.pending = (uint64_t{1} << part.size()) - 1;
                lane.rejected = !engine.submitTransfer(lane.id, part).ok();
                if (lane.rejected) failed = true;
                ++lane.next;
                ++stats.posts[p];
            }
        }
        if (!lanes[0].id && !lanes[1].id) break;
        bool retired = false;
        for (Path p : {Relay, Direct}) {
            auto& lane = lanes[p];
            if (!lane.id) continue;
            if (lane.rejected) {
                // A rejected submit may have published no tasks. Progress
                // whatever TENT actually owns, not an assumed task count.
                tent::TransferStatus all{tent::PENDING, 0};
                if (!engine.progressBatch(lane.id, all).ok() ||
                    !terminal(all.s))
                    continue;
            } else {
                for (uint64_t live = lane.pending; live; live &= live - 1) {
                    const auto i = std::countr_zero(live);
                    tent::TransferStatus status{tent::PENDING, 0};
                    if (!engine.getTransferStatus(lane.id, i, status).ok()) {
                        failed = true;
                        continue;
                    }

                    if (status.s == tent::PENDING || status.s == tent::INITIAL)
                        continue;
                    if (!terminal(status.s)) {
                        failed = true;
                        continue;
                    }
                    if (status.s != tent::COMPLETED ||
                        status.transferred_bytes != kRead)
                        failed = true;
                    else
                        stats.bytes[p] += status.transferred_bytes;
                    lane.pending &= ~(uint64_t{1} << i);
                }
                if (lane.pending) continue;
            }
            if (!engine.freeBatch(lane.id).ok()) failed = true;
            lane.id = 0;
            retired = true;
        }
        if (!retired && (lanes[0].id || lanes[1].id))
            std::this_thread::sleep_for(std::chrono::microseconds{10});
    }
    return !failed;
}

template <class Engine>
bool execute(Engine& engine, const std::vector<tent::Request>& requests,
             Mode mode, Counters& stats,
             std::chrono::seconds timeout = std::chrono::seconds{60}) noexcept {
    FixedSchedule work;
    return plan(requests, work.batches) &&
           drive(engine, work, mode, stats, timeout) &&
           stats.posts[Direct] == work.batches.size() &&
           stats.posts[Relay] == work.batches.size() &&
           stats.bytes[Relay] == requests.size() * kRead * 3 / 8 &&
           stats.bytes[Direct] == requests.size() * kRead * 5 / 8;
}

}  // namespace mooncake::fixed_refill
