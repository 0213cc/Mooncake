#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mooncake::tent {

// One NIC, shared by many GPU routes. The local DeviceSelector already
// accounts for its own inflight bytes. Only mirror those into a shared
// counter when multiple engines explicitly opt in.
struct alignas(64) RelayRail {
    std::atomic<uint64_t> pending{0};
    std::atomic<uint64_t> inflight{0};

    uint64_t backlog(uint64_t allocated) const {
        const auto queued = pending.load(std::memory_order_relaxed);
        return allocated + std::min(queued, UINT64_MAX - allocated);
    }
};

struct RelayIngress {
    std::shared_ptr<RelayRail> rail;
    uint64_t bytes{0};
    double bytes_per_sec{0};
};

// Owned by a staging task. Pending means admitted, but not yet handed
// to RDMA. Return unissued chunks on any early exit, including shutdown.
class RelayReservation {
   public:
    RelayReservation(std::shared_ptr<RelayRail> rail, uint64_t bytes)
        : rail_(std::move(rail)), remaining_(bytes) {
        rail_->pending.fetch_add(bytes, std::memory_order_relaxed);
    }
    RelayReservation(const RelayReservation&) = delete;
    RelayReservation& operator=(const RelayReservation&) = delete;
    ~RelayReservation() { handoff(remaining_); }
    void handoff(uint64_t bytes) {
        rail_->pending.fetch_sub(bytes, std::memory_order_relaxed);
        remaining_ -= bytes;
    }

   private:
    std::shared_ptr<RelayRail> rail_;
    uint64_t remaining_;
};

// Open once during initialization. A fresh private file per run avoids
// inheriting stale credits after a crashed participant. Never truncate or
// unlink an existing mapping. Ordering is checked before sharing counters.
std::shared_ptr<RelayRail> mapRelayRails(const std::string& path,
                                         const std::vector<std::string>& names);

}  // namespace mooncake::tent
