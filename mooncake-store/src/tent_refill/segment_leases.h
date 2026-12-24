#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

// Concurrent Store scatter operations can refer to the same TENT handle.
// Close it only after the last overlapping operation releases its lease.
// Key the handle by engine as well as by name, and reopen after each burst.
namespace mooncake::fixed_refill {
template <class Engine, class Id>
class SegmentLeases {
    using Key = std::pair<std::shared_ptr<Engine>, std::string>;
    using Status = decltype(std::declval<Engine&>().closeSegment(Id{}));
    struct Entry {
        Id id{};
        size_t users = 0;
    };
    std::mutex mutex_;
    std::map<Key, Entry> live_;

   public:
    Status acquire(const std::shared_ptr<Engine>& engine, Id& id,
                   const std::string& name) {
        std::lock_guard guard(mutex_);
        auto [it, first] = live_.try_emplace(Key{engine, name});
        Entry& entry = it->second;
        if (first) {
            auto status = engine->openSegment(entry.id, name);
            if (!status.ok()) {
                live_.erase(it);
                return status;
            }
        }
        id = entry.id;
        ++entry.users;
        return Status::OK();
    }

    Status release(const std::shared_ptr<Engine>& engine,
                   const std::string& name, Id id, bool final_attempt = false) {
        std::lock_guard guard(mutex_);
        auto it = live_.find({engine, name});
        if (it == live_.end() || it->second.id != id)
            return Status::InvalidArgument("Unmatched Store segment release");
        if (it->second.users > 1) {
            --it->second.users;
            return Status::OK();
        }
        // Keep the lease across close retries. Drop the engine reference
        // when the last owner is destroyed even if the final close failed.
        auto status = engine->closeSegment(id);
        if (status.ok() || final_attempt) live_.erase(it);
        return status;
    }
};
}  // namespace mooncake::fixed_refill
