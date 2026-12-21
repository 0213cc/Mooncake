// Copyright 2024 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef PROXY_MANAGER_H_
#define PROXY_MANAGER_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "tent/common/types.h"
#include "tent/common/status.h"

#include "tent/runtime/adaptive_relay.h"
#include "tent/runtime/transport.h"

// Beta version -- use with own risk

namespace mooncake {
namespace tent {
class TransferEngineImpl;
class TaskInfo;
struct StageBufferCache;
struct GpuReadRelay;
struct AdaptiveRelayPolicy;
namespace internal {
class RemoteStageOperation;
}

struct StagingTask {
    TaskInfo* native{nullptr};
    BatchID batch{0};
    std::vector<std::string> params;
    // Count the claim at admission. Bandwidth READs only get exclusive
    // DMA addresses at dequeue, one block or two for a long prefix.
    std::array<uint64_t, 2> relay_slots{};
    size_t relay_slot_count{0};
    std::optional<size_t> relay_shard;
    std::chrono::steady_clock::time_point enqueued{};
    bool flush_relay{false};
    uint64_t relay_bytes{0};
    uint64_t direct_mask{~0ULL};
    uint64_t direct_pending{0};
    std::shared_ptr<RelayReservation> ingress;
    std::shared_ptr<const AdaptiveRelayPolicy> adaptive{};
};

class ProxyManager {
    friend class ProxyManagerTestPeer;
    struct StageBuffers {
        void* chunks;
        std::atomic_flag* bitmap;
        uint64_t local_stage_buffer = 0;
        uint64_t remote_stage_buffer = 0;
    };

   public:
    static constexpr size_t kShards = 8;
    static constexpr size_t kChunkSize = 4 * 1024 * 1024;
    static constexpr size_t kChunkCount = 64;
    explicit ProxyManager(TransferEngineImpl* impl,
                          size_t chunk_size = kChunkSize,
                          size_t chunk_count = kChunkCount,
                          size_t relay_depth = 1, bool relay_metrics = false);

    ~ProxyManager();

    size_t relayDepth() const { return relay_depth_; }
    size_t chunkCount() const { return chunk_count_; }
    bool relayMetrics() const { return relay_metrics_; }

    Status deconstruct();

    Status submit(TaskInfo* task, BatchID batch,
                  const std::vector<std::string>& params);

    bool trySubmitGpuReadRelay(TaskInfo* task, BatchID batch,
                               const GpuReadRelay& relay, uint64_t via_bytes);

    AdaptiveRelayPolicy::Plan planGpuReadRelay(
        const GpuReadRelay& relay, const std::vector<uint64_t>& lengths) const;

    Status getStatus(TaskInfo* task, TransferStatus& task_status);

    Status pinStageBuffer(const std::string& location, uint64_t& addr,
                          bool reclaim = true);

    Status unpinStageBuffer(uint64_t addr);

   private:
    struct Transfer;
    void runner(size_t id);
    void enqueue(StagingTask task);

    bool borrowRelaySlots(StagingTask& task, uint64_t& registration_addr);
    void returnRelaySlots(const StagingTask& task);
    void assignRelaySlots(StagingTask& task);

    Status startTransfer(Transfer& transfer);
    Status advanceTransfer(Transfer& transfer, bool& progressed);
    bool drainTransfer(Transfer& transfer);
    void deferTransfer(Transfer& transfer);
    void finishTransfer(StagingTask& task, bool success);
    void retireTransfer(Transfer& transfer);
    void discardQueued(StagingTask& task);

    Status transferSync(StagingTask& task, StageBufferCache* cache);

    RelayIngress relayIngress(const GpuReadRelay& relay) const;

    Status allocateStageBuffers(const std::string& location);

    Status freeStageBuffers(const std::string& location);

    BatchID submitCrossStage(const Request& request,
                             uint64_t local_stage_buffer,
                             uint64_t remote_stage_buffer,
                             uint64_t chunk_length,
                             const TaskInfo* relay = nullptr);

    BatchID submitLocalStage(const Request& request,
                             uint64_t local_stage_buffer, uint64_t chunk_length,
                             uint64_t offset, const TaskInfo* relay = nullptr);

    Status waitCrossStage(const Request& request, uint64_t local_stage_buffer,
                          uint64_t remote_stage_buffer, uint64_t chunk_length);

    Status waitLocalStage(const Request& request, uint64_t local_stage_buffer,
                          uint64_t chunk_length, uint64_t offset);

    Status waitRemoteStage(const std::string& server_addr,
                           const Request& request, uint64_t remote_stage_buffer,
                           uint64_t chunk_length, uint64_t offset);

    void submitRemoteStage(
        const std::string& server_addr, const Request& request,
        uint64_t remote_stage_buffer, uint64_t chunk_length, uint64_t offset,
        std::shared_ptr<internal::RemoteStageOperation>& operation);

    void flushPendingCleanups(bool unpin_remote_buffers = true);

   private:
    struct PendingBufferCleanup {
        // A relay parent remains pending until the last child drains.
        std::optional<StagingTask> relay;
        std::vector<uint64_t> local_addrs;
        std::vector<std::pair<std::string, uint64_t>> remote_addrs;
        std::vector<BatchID> batches;
        std::vector<std::shared_ptr<internal::RemoteStageOperation>>
            remote_operations;
    };

    const size_t chunk_size_;
    const size_t chunk_count_;
    const size_t relay_depth_;
    const bool relay_metrics_;
    TransferEngineImpl* impl_;
    // How long deconstruct() waits for in-flight staging batches to reach a
    // terminal state before handing the survivors to the engine for deferred
    // teardown. Read from "staging/shutdown_drain_timeout_ms" so a regression
    // test can exercise the timeout path without the 30s default.
    const std::chrono::milliseconds shutdown_drain_timeout_;
    // Guards the map, not the chunk bitmaps in it: those are atomic_flags and
    // stay lock-free under a shared lock. Exclusive only to insert or erase an
    // entry, at most once per location. Reached by the kShards staging workers
    // via StageBufferCache and by the RPC thread via Pin/Unpin.
    mutable std::shared_mutex stage_buffers_mutex_;
    std::unordered_map<std::string, StageBuffers> stage_buffers_;
    std::vector<PendingBufferCleanup> pending_cleanups_;
    std::mutex pending_cleanups_mu_;
    std::atomic<bool> has_pending_cleanups_{false};
    std::atomic<bool> running_;
    struct RelaySlots {
        // Pinned chunks, including the ones checked out to active READs.
        // All chunks belong to the same registered arena for this location.
        uint64_t sample{0};  // Only for checking arena registration.
        size_t pinned{0};
        size_t users{0};
        size_t large_users{0};
        std::vector<uint64_t> available;

        size_t required(size_t depth) const {
            return std::min(users, depth) + std::min(large_users, depth);
        }
    };
    struct WorkerShard {
        std::thread thread;
        std::mutex mu;
        std::condition_variable cv;
        std::queue<StagingTask> queue;
        // Protected by mu, including the free list for each location.
        std::unordered_map<std::string, RelaySlots> relay_buffers;
    };
    std::atomic<size_t> next_relay_shard_{0};
    WorkerShard shards_[kShards];
};
}  // namespace tent
}  // namespace mooncake

#endif  // PROXY_MANAGER_H_
