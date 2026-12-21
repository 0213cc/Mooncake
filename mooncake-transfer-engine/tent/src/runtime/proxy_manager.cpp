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

#include "tent/runtime/proxy_manager.h"
#include "tent/runtime/transfer_engine_impl.h"
#include "remote_stage_operation.h"
#ifdef USE_CUDA
#include "tent/platform/cuda_utils.h"
#include "tent/transport/nvlink/nvlink_transport.h"
#endif
#include <algorithm>
#include <array>
#include <cstring>
#include <list>
#include <numeric>
#include <sstream>
#include <mutex>

namespace mooncake {
namespace tent {
ProxyManager::ProxyManager(TransferEngineImpl* impl, size_t chunk_size,
                           size_t chunk_count, size_t relay_depth,
                           bool relay_metrics)
    : chunk_size_(chunk_size),
      chunk_count_(chunk_count),
      relay_depth_(relay_depth),
      relay_metrics_(relay_metrics),
      impl_(impl),
      shutdown_drain_timeout_(std::chrono::milliseconds(
          impl->conf_->get("staging/shutdown_drain_timeout_ms", 30000L))) {
    running_ = true;
    for (size_t i = 0; i < kShards; ++i) {
        shards_[i].thread = std::thread(&ProxyManager::runner, this, i);
    }
}

ProxyManager::~ProxyManager() { deconstruct(); }

void ProxyManager::flushPendingCleanups(bool unpin_remote_buffers) {
    if (!has_pending_cleanups_.load(std::memory_order_relaxed)) return;
    std::vector<BatchID> batches_to_release;
    std::vector<StagingTask> relays_to_finish;
    std::vector<uint64_t> local_addrs_to_unpin;
    std::vector<std::pair<std::string, uint64_t>> remote_addrs_to_unpin;
    {
        std::lock_guard<std::mutex> lk(pending_cleanups_mu_);
        if (pending_cleanups_.empty()) {
            has_pending_cleanups_.store(false, std::memory_order_relaxed);
            return;
        }
        for (auto it = pending_cleanups_.begin();
             it != pending_cleanups_.end();) {
            for (auto batch_it = it->batches.begin();
                 batch_it != it->batches.end();) {
                TransferStatus status;
                auto poll_status = impl_->progressBatch(*batch_it, status);
                if (!poll_status.ok()) {
                    LOG_EVERY_N(WARNING, 100)
                        << "Failed to poll deferred staging batch: "
                        << poll_status;
                    ++batch_it;
                    continue;
                }
                if (status.s == PENDING) {
                    ++batch_it;
                    continue;
                }
                batches_to_release.push_back(*batch_it);
                batch_it = it->batches.erase(batch_it);
            }

            internal::pollRemoteOperations(it->remote_operations);
            if (it->batches.empty()) {
                if (it->relay) {
                    relays_to_finish.push_back(std::move(*it->relay));
                    it->relay.reset();
                }
                local_addrs_to_unpin.insert(local_addrs_to_unpin.end(),
                                            it->local_addrs.begin(),
                                            it->local_addrs.end());
                it->local_addrs.clear();
                if (it->remote_operations.empty() && unpin_remote_buffers) {
                    remote_addrs_to_unpin.insert(remote_addrs_to_unpin.end(),
                                                 it->remote_addrs.begin(),
                                                 it->remote_addrs.end());
                    it->remote_addrs.clear();
                }
            }

            if (it->local_addrs.empty() && it->remote_addrs.empty() &&
                it->batches.empty() && it->remote_operations.empty()) {
                it = pending_cleanups_.erase(it);
                continue;
            }
            ++it;
        }
        if (pending_cleanups_.empty()) {
            has_pending_cleanups_.store(false, std::memory_order_relaxed);
        }
    }

    for (auto batch : batches_to_release) impl_->freeBatch(batch);
    for (auto addr : local_addrs_to_unpin) unpinStageBuffer(addr);
    for (auto& task : relays_to_finish) finishTransfer(task, false);
    for (auto& [server, addr] : remote_addrs_to_unpin) {
        ControlClient::unpinStageBuffer(server, addr);
    }
}

Status ProxyManager::deconstruct() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        return Status::OK();
    }
    for (size_t i = 0; i < kShards; ++i) {
        {
            // Pair with the waiter's predicate check so shutdown cannot
            // notify between that check and entering the condition wait.
            std::lock_guard<std::mutex> lk(shards_[i].mu);
            shards_[i].cv.notify_all();
        }
        if (shards_[i].thread.joinable()) shards_[i].thread.join();
    }

    // No worker can start a queued task after the joins. These parents
    // have no children, so all their reservations can be refunded now.
    for (auto& shard : shards_) {
        std::queue<StagingTask> queued;
        {
            std::lock_guard<std::mutex> lk(shard.mu);
            queued.swap(shard.queue);
        }
        while (!queued.empty()) {
            discardQueued(queued.front());
            queued.pop();
        }
    }

    auto has_pending_batches = [this]() {
        std::lock_guard<std::mutex> lk(pending_cleanups_mu_);
        return std::any_of(
            pending_cleanups_.begin(), pending_cleanups_.end(),
            [](const PendingBufferCleanup& p) { return !p.batches.empty(); });
    };

    flushPendingCleanups(false);
    const auto drain_deadline =
        std::chrono::steady_clock::now() + shutdown_drain_timeout_;
    while (has_pending_batches()) {
        if (std::chrono::steady_clock::now() >= drain_deadline) {
            LOG(WARNING) << "Timed out waiting for in-flight staging batches "
                            "to reach a terminal state during shutdown; "
                            "leaving the remaining cleanups pinned";
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        flushPendingCleanups(false);
    }

    flushPendingCleanups(false);
    std::vector<PendingBufferCleanup> remaining;
    std::vector<BatchID> deferred_batches;
    std::vector<uint64_t> deferred_local_addrs;
    {
        std::lock_guard<std::mutex> lk(pending_cleanups_mu_);
        remaining = std::move(pending_cleanups_);
        pending_cleanups_.clear();
        has_pending_cleanups_.store(false, std::memory_order_relaxed);
    }
    for (auto& pending : remaining) {
        if (!pending.batches.empty()) {
            // The drain deadline above makes non-terminal batches reachable
            // here. A transport worker may still complete these batches and
            // their slices target the local stage buffers pinned in
            // local_addrs, so keep the remote pins held (the deferred unpin
            // path below assumes the batches already drained) and collect
            // both so they outlive the transports (see below).
            LOG(WARNING) << "Leaving " << pending.remote_addrs.size()
                         << " remote stage buffers pinned because "
                         << pending.remote_operations.size()
                         << " remote staging requests and "
                         << pending.batches.size()
                         << " staging batches have not reached a confirmed "
                            "terminal state";
            deferred_batches.insert(deferred_batches.end(),
                                    pending.batches.begin(),
                                    pending.batches.end());
            deferred_local_addrs.insert(deferred_local_addrs.end(),
                                        pending.local_addrs.begin(),
                                        pending.local_addrs.end());
            continue;
        }
        size_t deferred_remote_buffers = 0;
        for (auto& operation : pending.remote_operations) {
            if (!operation) continue;
            operation->abandonForCleanup();
            ++deferred_remote_buffers;
        }
        if (deferred_remote_buffers != 0) {
            LOG(WARNING)
                << "Deferring cleanup of " << deferred_remote_buffers
                << " remote stage buffers until their staging requests "
                   "reach a terminal state";
        }
        for (auto& [server, addr] : pending.remote_addrs) {
            const bool owned_by_pending_operation = std::any_of(
                pending.remote_operations.begin(),
                pending.remote_operations.end(), [&](const auto& operation) {
                    return operation &&
                           operation->ownsRemoteBuffer(server, addr);
                });
            if (!owned_by_pending_operation) {
                ControlClient::unpinStageBuffer(server, addr);
            }
        }
    }
    // Undrained batches and the stage buffer arenas they write into must not
    // be freed here: the engine releases (or intentionally abandons) them
    // only after the transports have quiesced. Everything else is freed as
    // before.
    TransferEngineImpl::DeferredStageTeardown deferred;
    deferred.batches = std::move(deferred_batches);
    std::unique_lock<std::shared_mutex> guard(stage_buffers_mutex_);
    for (auto entry : stage_buffers_) {
        const auto base = reinterpret_cast<uint64_t>(entry.second.chunks);
        const auto end = base + chunk_size_ * chunk_count_;
        const bool referenced_by_undrained_batch = std::any_of(
            deferred_local_addrs.begin(), deferred_local_addrs.end(),
            [&](uint64_t addr) { return addr >= base && addr < end; });
        if (referenced_by_undrained_batch) {
            deferred.stage_buffers.push_back(
                {entry.first, entry.second.chunks, entry.second.bitmap});
            continue;
        }
        impl_->unregisterLocalMemory(entry.second.chunks);
        impl_->freeLocalMemory(entry.second.chunks);
        delete[] entry.second.bitmap;
    }
    stage_buffers_.clear();
    if (!deferred.empty()) {
        LOG(WARNING) << "Handing " << deferred.batches.size()
                     << " undrained staging batches and "
                     << deferred.stage_buffers.size()
                     << " local stage buffer arenas to the engine for "
                        "deferred teardown";
        impl_->adoptDeferredStageTeardown(std::move(deferred));
    }
    return Status::OK();
}

BatchID ProxyManager::submitCrossStage(const Request& request,
                                       uint64_t local_stage_buffer,
                                       uint64_t remote_stage_buffer,
                                       uint64_t chunk_length,
                                       const TaskInfo* relay) {
    Request inter_stage;
    inter_stage.opcode = request.opcode;
    inter_stage.source = (void*)local_stage_buffer;
    inter_stage.length = chunk_length;
    inter_stage.target_id = request.target_id;
    inter_stage.target_offset = remote_stage_buffer;
    if (relay) {
        inter_stage.priority = request.priority;
        inter_stage.deadline_ns = request.deadline_ns;
        inter_stage.intent_type = IntentType::STAGING_INTERNAL;
        inter_stage.transport_hint = RDMA;
    }
    auto batch = impl_->allocateBatch(1);
    auto status = impl_->submitStagingTransfer(batch, {inter_stage}, relay);
    if (!status.ok()) {
        LOG(WARNING) << "failed to submit cross-stage transfer: "
                     << status.ToString();
        if (batch) impl_->freeBatch(batch);
        return 0;
    }
    return batch;
}

BatchID ProxyManager::submitLocalStage(const Request& request,
                                       uint64_t local_stage_buffer,
                                       uint64_t chunk_length, uint64_t offset,
                                       const TaskInfo* relay) {
    Request local_stage;
    local_stage.opcode = request.opcode;
    local_stage.source = (uint8_t*)request.source + offset;
    local_stage.length = chunk_length;
    local_stage.target_id = LOCAL_SEGMENT_ID;
    local_stage.target_offset = local_stage_buffer;
    if (relay) {
        local_stage.priority = request.priority;
        local_stage.deadline_ns = request.deadline_ns;
        local_stage.intent_type = IntentType::STAGING_INTERNAL;
        local_stage.transport_hint = NVLINK;
    }
    auto batch = impl_->allocateBatch(1);
    auto status = impl_->submitStagingTransfer(batch, {local_stage}, relay);
    if (!status.ok()) {
        LOG(WARNING) << "failed to submit local-stage transfer: "
                     << status.ToString();
        if (batch) impl_->freeBatch(batch);
        return 0;
    }
    return batch;
}

Status ProxyManager::waitLocalStage(const Request& request,
                                    uint64_t local_stage_buffer,
                                    uint64_t chunk_length, uint64_t offset) {
    auto batch =
        submitLocalStage(request, local_stage_buffer, chunk_length, offset);
    if (!batch) return Status::TooManyRequests("submit local stage failed");
    return impl_->waitTransferCompletion(batch);
}

Status ProxyManager::waitRemoteStage(const std::string& server_addr,
                                     const Request& request,
                                     uint64_t remote_stage_buffer,
                                     uint64_t chunk_length, uint64_t offset) {
    Request remote_stage;
    remote_stage.opcode = request.opcode;
    remote_stage.source = (void*)remote_stage_buffer;
    remote_stage.length = chunk_length;
    remote_stage.target_id = LOCAL_SEGMENT_ID;
    remote_stage.target_offset = request.target_offset + offset;
    return ControlClient::delegate(server_addr, remote_stage);
}

void ProxyManager::submitRemoteStage(
    const std::string& server_addr, const Request& request,
    uint64_t remote_stage_buffer, uint64_t chunk_length, uint64_t offset,
    std::shared_ptr<internal::RemoteStageOperation>& operation) {
    Request remote_stage;
    remote_stage.opcode = request.opcode;
    remote_stage.source = (void*)remote_stage_buffer;
    remote_stage.length = chunk_length;
    remote_stage.target_id = LOCAL_SEGMENT_ID;
    remote_stage.target_offset = request.target_offset + offset;
    operation = std::make_shared<internal::RemoteStageOperation>(
        server_addr, remote_stage_buffer, [server_addr, remote_stage_buffer] {
            ControlClient::unpinStageBufferAsync(
                server_addr, remote_stage_buffer,
                [server_addr, remote_stage_buffer](Status status) {
                    if (!status.ok()) {
                        LOG(WARNING)
                            << "Failed to unpin deferred remote stage buffer "
                            << remote_stage_buffer << " on " << server_addr
                            << ": " << status;
                    }
                });
        });
    ControlClient::delegateAsync(
        server_addr, remote_stage, [operation](Status status, bool confirmed) {
            operation->complete(std::move(status), confirmed);
        });
}

Status ProxyManager::waitCrossStage(const Request& request,
                                    uint64_t local_stage_buffer,
                                    uint64_t remote_stage_buffer,
                                    uint64_t chunk_length) {
    auto batch = submitCrossStage(request, local_stage_buffer,
                                  remote_stage_buffer, chunk_length);
    if (!batch) return Status::TooManyRequests("submit cross stage failed");
    return impl_->waitTransferCompletion(batch);
}

Status ProxyManager::submit(TaskInfo* task, BatchID batch,
                            const std::vector<std::string>& params) {
    StagingTask staging_task;
    staging_task.native = task;
    staging_task.batch = batch;
    staging_task.params = params;
    enqueue(std::move(staging_task));
    return Status::OK();
}

RelayIngress ProxyManager::relayIngress(const GpuReadRelay& relay) const {
    auto& rdma = impl_->transport_list_[RDMA];
    if (!rdma || !relay.ingress_device_mask) return {};
    return rdma->relayIngress(*relay.ingress_device_mask, relay.via);
}

AdaptiveRelayPolicy::Plan ProxyManager::planGpuReadRelay(
    const GpuReadRelay& relay, const std::vector<uint64_t>& lengths) const {
    if (relay.adaptive->bandwidth) {
        auto& counters = relay.adaptive->bandwidth->counters;
        counters.groups.fetch_add(1, std::memory_order_relaxed);
        const auto ingress = relayIngress(relay);
        if (!ingress.rail) {
            uint64_t bytes = 0;
            for (auto length : lengths) bytes += length;
            counters.eligible_bytes.fetch_add(bytes, std::memory_order_relaxed);
            counters.unavailable_groups.fetch_add(1, std::memory_order_relaxed);
            VLOG(1) << "Bandwidth GPU read: unavailable ingress, direct";
            return {};
        }
        auto plan = relay.adaptive->plan(lengths, chunk_size_, ingress.bytes,
                                         ingress.bytes_per_sec);
        const auto& split = plan.split;
        counters.eligible_bytes.fetch_add(plan.total_bytes,
                                          std::memory_order_relaxed);
        counters.planned_bytes.fetch_add(split.bytes,
                                         std::memory_order_relaxed);
        if (split.limited)
            counters.limited_groups.fetch_add(1, std::memory_order_relaxed);
        VLOG(1) << "Bandwidth GPU read: destination=" << relay.destination
                << ", via=" << relay.via << ", reads=" << lengths.size()
                << ", bytes=" << plan.total_bytes
                << ", target_bytes=" << split.target_bytes
                << ", planned_bytes=" << split.bytes
                << ", direct_queue_us=" << split.direct_queue_us
                << ", relay_queue_us=" << split.relay_queue_us
                << ", ingress_queue_us=" << split.ingress_queue_us
                << ", ingress_bps=" << ingress.bytes_per_sec
                << ", bias_us=" << split.bias_us
                << ", direct_us=" << split.direct_us
                << ", best_us=" << split.best_us
                << ", limited=" << split.limited;
        return plan;
    }
    const auto plan = relay.adaptive->plan(lengths, chunk_size_);
    if (relay.adaptive->queue_profile) {
        VLOG(1) << "Queue GPU read: destination=" << relay.destination
                << ", reads=" << lengths.size()
                << ", bytes=" << plan.total_bytes
                << ", base=" << plan.initial_count << ", planned=" << plan.count
                << ", requested=" << plan.requested_count
                << ", available=" << plan.available_count
                << ", direct_queue_us=" << plan.direct_queue_us
                << ", relay_queue_us=" << plan.relay_queue_us
                << ", feedback_reads=" << plan.feedback_reads
                << ", limited=" << plan.limited;
        return plan;
    }
    VLOG(1) << "Adaptive GPU read: destination=" << relay.destination
            << ", bytes=" << plan.total_bytes
            << ", relay_bytes=" << plan.relay_bytes
            << ", direct_us=" << plan.direct_us << ", best_us=" << plan.best_us
            << ", limited=" << plan.limited;
    return plan;
}

// Reserve enough registered storage for ANY set of up to D active READs.
// A small READ needs one block, a large one needs a second for pipelining.
// Extra queued claims cost no blocks. Do not tie a queued READ to a lane:
// whichever READ finishes first can make room for the head of the queue.
bool ProxyManager::borrowRelaySlots(StagingTask& task,
                                    uint64_t& registration_addr) {
    const auto id =
        next_relay_shard_.fetch_add(1, std::memory_order_relaxed) % kShards;
    auto& shard = shards_[id];
    const auto& location = task.params[1];
    const bool large = task.relay_bytes > chunk_size_;
    std::lock_guard<std::mutex> lock(shard.mu);
    auto& slots = shard.relay_buffers[location];
    const auto previous = slots.pinned;
    ++slots.users;
    if (large) ++slots.large_users;
    while (slots.pinned < slots.required(relay_depth_)) {
        uint64_t addr = 0;
        if (!pinStageBuffer(location, addr, false).ok()) {
            --slots.users;
            if (large) --slots.large_users;
            while (slots.pinned > previous) {
                unpinStageBuffer(slots.available.back());
                slots.available.pop_back();
                --slots.pinned;
            }
            if (!slots.users) shard.relay_buffers.erase(location);
            return false;
        }
        if (!slots.pinned) slots.sample = addr;
        ++slots.pinned;
        slots.available.push_back(addr);
    }
    task.relay_shard = id;
    task.relay_slot_count = large ? 2 : 1;
    registration_addr = slots.sample;
    return true;
}

// Called with the shard lock held while filling a free execution slot.
void ProxyManager::assignRelaySlots(StagingTask& task) {
    auto& pool = shards_[*task.relay_shard].relay_buffers.at(task.params[1]);
    for (size_t i = 0; i < task.relay_slot_count; ++i) {
        task.relay_slots[i] = pool.available.back();
        pool.available.pop_back();
    }
}

void ProxyManager::returnRelaySlots(const StagingTask& task) {
    if (!task.relay_shard) {
        for (size_t i = 0; i < task.relay_slot_count; ++i)
            unpinStageBuffer(task.relay_slots[i]);
        return;
    }
    auto& shard = shards_[*task.relay_shard];
    std::lock_guard<std::mutex> lock(shard.mu);
    auto it = shard.relay_buffers.find(task.params[1]);
    auto& slots = it->second;
    // A rejected or queued claim has no checked-out addresses to return.
    for (size_t i = 0; i < task.relay_slot_count; ++i)
        if (task.relay_slots[i]) slots.available.push_back(task.relay_slots[i]);
    --slots.users;
    if (task.relay_slot_count > 1) --slots.large_users;
    while (slots.pinned > slots.required(relay_depth_)) {
        unpinStageBuffer(slots.available.back());
        slots.available.pop_back();
        --slots.pinned;
    }
    if (!slots.users) shard.relay_buffers.erase(it);
}

bool ProxyManager::trySubmitGpuReadRelay(TaskInfo* task, BatchID batch,
                                         const GpuReadRelay& relay,
                                         uint64_t via_bytes) {
#ifdef USE_CUDA
    const auto destination = relay.destination;
    const auto via = relay.via;
    const auto& request = task->request;
    if (request.opcode != Request::READ || !request.length ||
        getCudaDeviceForPtr(request.source) != destination)
        return false;
    if (!relay.adaptive) via_bytes = request.length;
    const bool bandwidth = relay.adaptive && relay.adaptive->bandwidth;
    if (!via_bytes || via_bytes > request.length ||
        (!bandwidth && via_bytes != request.length))
        return false;
    const auto ingress = bandwidth ? relayIngress(relay) : RelayIngress{};
    if (bandwidth && !ingress.rail) return false;
    auto* nvlink =
        dynamic_cast<NVLinkTransport*>(impl_->transport_list_[NVLINK].get());
    if (!nvlink) return false;
    auto flush = nvlink->relayNeedsFlush(destination, via);
    if (!flush.has_value()) return false;
    const std::string location = "cuda:" + std::to_string(via);
    StagingTask staged;
    staged.native = task;
    staged.batch = batch;
    staged.params = {"", location, ""};
    staged.relay_bytes = via_bytes;
    uint64_t registration_addr = 0;
    if (bandwidth) {
        if (!borrowRelaySlots(staged, registration_addr)) return false;
    } else {
        uint64_t addr = 0;
        if (!pinStageBuffer(location, addr, false).ok()) return false;
        registration_addr = addr;
        staged.relay_slots[staged.relay_slot_count++] = addr;
        if (via_bytes > chunk_size_ &&
            pinStageBuffer(location, addr, false).ok())
            staged.relay_slots[staged.relay_slot_count++] = addr;
    }
    auto desc = impl_->metadata_->segmentManager().getLocal();
    auto buffer =
        desc ? desc->findBuffer(registration_addr, chunk_size_) : nullptr;
    auto* target =
        desc ? desc->findBuffer(reinterpret_cast<uint64_t>(request.source),
                                request.length)
             : nullptr;
    const auto carries = [](const BufferDesc* region, TransportType type) {
        return region &&
               std::find(region->transports.begin(), region->transports.end(),
                         type) != region->transports.end();
    };
    // The local NVLink copy only needs a known destination, not an IPC
    // export. A direct suffix additionally needs RDMA registration there.
    if (!carries(buffer, RDMA) || !carries(buffer, NVLINK) || !target ||
        (via_bytes < request.length && !carries(target, RDMA))) {
        returnRelaySlots(staged);
        return false;
    }
    if (relay.adaptive) {
        if (!relay.adaptive->reserve(via_bytes, staged.relay_slot_count)) {
            returnRelaySlots(staged);
            VLOG(1) << "Adaptive GPU read: donor quota exhausted";
            return false;
        }
        staged.adaptive = relay.adaptive;
    }
    if (bandwidth)
        relay.adaptive->bandwidth->counters.admitted_bytes.fetch_add(
            via_bytes, std::memory_order_relaxed);
    staged.direct_mask = task->device_mask;
    staged.direct_pending = request.length - via_bytes;
    if (staged.direct_pending)
        staged.adaptive->destination->direct_bytes.fetch_add(
            staged.direct_pending, std::memory_order_relaxed);
    if (bandwidth && relay.adaptive->bandwidth->use_ingress)
        staged.ingress =
            std::make_shared<RelayReservation>(ingress.rail, via_bytes);
    staged.flush_relay = *flush;
    if (relay.ingress_device_mask)
        task->device_mask = *relay.ingress_device_mask;
    task->staging = true;
    VLOG(1) << "GPU read relay: RDMA -> " << location
            << " -> NVLink -> cuda:" << destination << ", bytes=" << via_bytes
            << ", direct_suffix=" << staged.direct_pending;
    enqueue(std::move(staged));
    return true;
#else
    return false;
#endif
}

void ProxyManager::enqueue(StagingTask staging_task) {
    staging_task.native->staging_status.store(PENDING,
                                              std::memory_order_relaxed);
    static std::atomic<size_t> next_queue_index(0);
    thread_local const size_t submitter_shard =
        next_queue_index.fetch_add(1) % kShards;
    size_t id = submitter_shard;
    if (staging_task.relay_shard)
        id = *staging_task.relay_shard;
    else if (staging_task.relay_slot_count)
        id =
            next_relay_shard_.fetch_add(1, std::memory_order_relaxed) % kShards;
    {
        std::lock_guard<std::mutex> lk(shards_[id].mu);
        if (relay_metrics_ && staging_task.adaptive &&
            staging_task.adaptive->bandwidth) {
            staging_task.enqueued = std::chrono::steady_clock::now();
            staging_task.adaptive->bandwidth->counters.queued_reads.fetch_add(
                1, std::memory_order_relaxed);
        }
        shards_[id].queue.push(std::move(staging_task));
    }
    shards_[id].cv.notify_one();
}

Status ProxyManager::getStatus(TaskInfo* task, TransferStatus& task_status) {
    if (!task || !task->staging) return Status::InvalidArgument("Invalid task");
    task_status.s = task->staging_status.load(std::memory_order_acquire);
    task_status.transferred_bytes =
        task_status.s == COMPLETED ? task->request.length : 0;
    return Status::OK();
}

struct StageBufferCache {
    StageBufferCache(ProxyManager& mgr) : mgr(mgr) {}

    uint64_t allocateLocal(const std::string& location, int idx = 0) {
        auto key = location + "-" + std::to_string(idx);
        if (local_stage_buffers.count(key)) {
            return local_stage_buffers[key];
        }
        uint64_t addr = 0;
        auto status = mgr.pinStageBuffer(location, addr);
        if (!status.ok()) {
            LOG(ERROR) << "Failed to pin local stage buffer: " << status
                       << ", location " << location;
            return 0;
        }
        local_stage_buffers[key] = addr;
        return addr;
    }

    uint64_t allocateRemote(const std::string& server_addr,
                            const std::string& location, int idx = 0) {
        auto key = location + "-" + std::to_string(idx);
        if (remote_stage_buffers[server_addr].count(key)) {
            return remote_stage_buffers[server_addr][key];
        }
        uint64_t addr = 0;
        auto status =
            ControlClient::pinStageBuffer(server_addr, location, addr);
        if (!status.ok()) {
            LOG(ERROR) << "Failed to pin remote stage buffer: " << status
                       << ", location " << location;
            return 0;
        }
        remote_stage_buffers[server_addr][key] = addr;
        return addr;
    }

    void reset() {
        for (auto& entry : local_stage_buffers) {
            mgr.unpinStageBuffer(entry.second);
        }
        local_stage_buffers.clear();
        for (auto& server_entry : remote_stage_buffers) {
            for (auto& entry : server_entry.second) {
                ControlClient::unpinStageBuffer(server_entry.first,
                                                entry.second);
            }
        }
        remote_stage_buffers.clear();
    }

    std::unordered_map<std::string, uint64_t> local_stage_buffers;
    std::unordered_map<std::string, std::unordered_map<std::string, uint64_t>>
        remote_stage_buffers;
    ProxyManager& mgr;
};

// All mutable progress state lives with one physical owner. Only the shard
// thread advances it, including the drain after a failed child.
struct ProxyManager::Transfer {
    using Clock = std::chrono::steady_clock;
    enum class StageState {
        DIRECT,
        PRE,
        CROSS,
        POST,
        INFLIGHT,
        FINISH,
        FAILED,
        INFLIGHT_REMOTE
    };

    struct Chunk {
        size_t offset;
        size_t length;
        uint64_t local_buf;
        uint64_t remote_buf;
        StageState prev_state;
        StageState state;
        BatchID batch;
        size_t slot{0};
        Clock::time_point issued{};
    };

    Transfer(ProxyManager& manager, StagingTask&& staged)
        : task(std::move(staged)), cache(manager) {
        if (task.enqueued == Clock::time_point{}) return;
        counters = &task.adaptive->bandwidth->counters;
        started = Clock::now();
        counters->queued_reads.fetch_sub(1, std::memory_order_relaxed);
        counters->started_reads.fetch_add(1, std::memory_order_relaxed);
        counters->queue_wait_ns.fetch_add(nanos(started - task.enqueued),
                                          std::memory_order_relaxed);
        const auto active =
            counters->active_reads.fetch_add(1, std::memory_order_relaxed) + 1;
        auto peak = counters->peak_active_reads.load(std::memory_order_relaxed);
        while (peak < active &&
               !counters->peak_active_reads.compare_exchange_weak(
                   peak, active, std::memory_order_relaxed)) {
        }
    }

    static uint64_t nanos(Clock::duration elapsed) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed)
            .count();
    }

    void endMetrics() {
        if (!counters) return;
        counters->active_ns.fetch_add(nanos(Clock::now() - started),
                                      std::memory_order_relaxed);
        counters->active_reads.fetch_sub(1, std::memory_order_relaxed);
    }

    StagingTask task;
    StageBufferCache cache;
    static constexpr size_t kMaxBuffers = 16;
    // Indices stay stable for the lifetime of a transfer. Compact pending
    // indices in place each sweep, with no allocations in the poll loop.
    std::vector<size_t> pending;
    std::vector<Chunk> chunks;
    std::array<bool, kMaxBuffers> local_locked{}, remote_locked{};
    std::vector<internal::RemoteStageOperationPtr> remote_operations;
    bool failed{false};
    BandwidthProfile::Counters* counters{nullptr};
    Clock::time_point started{};
};

void ProxyManager::runner(size_t id) {
    auto& shard = shards_[id];
    std::list<Transfer> active;
    uint64_t idle_sweeps = 0;
    while (running_.load(std::memory_order_acquire)) {
        bool progressed = false;
        // Preserve FIFO and single-owner semantics for ordinary staging.
        // Never hold the queue lock across a transport call or poll.
        while (active.size() < relay_depth_) {
            {
                std::unique_lock<std::mutex> lk(shard.mu);
                if (active.empty()) {
                    shard.cv.wait(
                        lk, [&] { return !running_ || !shard.queue.empty(); });
                }
                if (!running_ || shard.queue.empty()) break;
                auto& next = shard.queue.front();
                if (!active.empty() && (!next.relay_slot_count ||
                                        !active.front().task.relay_slot_count))
                    break;
                if (next.relay_shard) assignRelaySlots(next);
                active.emplace_back(*this, std::move(next));
                shard.queue.pop();
            }
            progressed = true;
            auto& transfer = active.back();
            transfer.failed = !startTransfer(transfer).ok();
        }

        // One bounded pass per owner. Blocked copies, even on an error
        // path, cannot stop a different owner from making progress.
        for (auto it = active.begin(); it != active.end();) {
            auto& transfer = *it;
            if (!running_) break;
            if (!transfer.failed && !advanceTransfer(transfer, progressed).ok())
                transfer.failed = true;
            if (transfer.failed ? !drainTransfer(transfer)
                                : !transfer.pending.empty()) {
                ++it;
                continue;
            }
            retireTransfer(transfer);
            it = active.erase(it);
            progressed = true;
        }
        if (progressed) {
            idle_sweeps = 0;
        } else if (!active.empty() && running_) {
            const auto delay = nextPollDelay(idle_sweeps++);
            if (!delay.count()) {
                std::this_thread::yield();
            } else if (active.size() < relay_depth_ &&
                       active.front().task.relay_slot_count) {
                // A slow child must not delay newly arriving work when this
                // worker has free capacity. Keep the normal poll deadline.
                std::unique_lock<std::mutex> lk(shard.mu);
                shard.cv.wait_for(lk, delay, [&] {
                    return !running_ || (!shard.queue.empty() &&
                                         shard.queue.front().relay_slot_count);
                });
            } else {
                std::this_thread::sleep_for(delay);
            }
        }
    }

    // Stop submissions first. Never recycle an active READ's addresses
    // while its children may still be touching them.
    for (auto& transfer : active) {
        if (!drainTransfer(transfer)) {
            deferTransfer(transfer);
            continue;
        }
        transfer.failed = true;
        retireTransfer(transfer);
    }
}

void ProxyManager::retireTransfer(Transfer& transfer) {
    if (transfer.task.relay_shard) returnRelaySlots(transfer.task);
    transfer.cache.reset();
    transfer.endMetrics();
    finishTransfer(transfer.task, !transfer.failed);
}

void ProxyManager::discardQueued(StagingTask& task) {
    if (task.relay_slot_count) returnRelaySlots(task);
    if (task.enqueued != std::chrono::steady_clock::time_point{})
        task.adaptive->bandwidth->counters.queued_reads.fetch_sub(
            1, std::memory_order_relaxed);
    finishTransfer(task, false);
}

void ProxyManager::finishTransfer(StagingTask& task, bool success) {
    task.ingress.reset();
    if (task.adaptive && task.adaptive->bandwidth) {
        auto& c = task.adaptive->bandwidth->counters;
        auto& terminal = success ? c.completed_bytes : c.failed_bytes;
        terminal.fetch_add(task.relay_bytes, std::memory_order_relaxed);
    }
    if (task.direct_pending)
        task.adaptive->destination->direct_bytes.fetch_sub(
            task.direct_pending, std::memory_order_relaxed);
    if (task.adaptive)
        task.adaptive->release(task.relay_bytes, task.relay_slot_count);
    task.native->staging_status.store(success ? COMPLETED : FAILED,
                                      std::memory_order_release);
    impl_->notifyBatchMaybeReady(task.batch);
}

// Until terminal, the child remains owned here and is never put onto the
// engine's free list. All remaining children are polled once per sweep.
bool ProxyManager::drainTransfer(Transfer& transfer) {
    bool drained = true;
    for (auto& chunk : transfer.chunks) {
        if (!chunk.batch) continue;
        TransferStatus status;
        auto polled = impl_->progressBatch(chunk.batch, status);
        if (!polled.ok() || status.s == PENDING) {
            if (!polled.ok()) {
                LOG_EVERY_N(WARNING, 100)
                    << "Failed to drain staging copy: " << polled;
            }
            drained = false;
            continue;
        }
        impl_->freeBatch(chunk.batch);
        chunk.batch = 0;
    }
    return internal::pollRemoteOperations(transfer.remote_operations) &&
           drained;
}

void ProxyManager::deferTransfer(Transfer& transfer) {
    PendingBufferCleanup pending;
    if (transfer.task.relay_shard)
        pending.local_addrs.assign(
            transfer.task.relay_slots.begin(),
            transfer.task.relay_slots.begin() + transfer.task.relay_slot_count);
    for (const auto& entry : transfer.cache.local_stage_buffers)
        pending.local_addrs.push_back(entry.second);
    for (const auto& server : transfer.cache.remote_stage_buffers)
        for (const auto& entry : server.second)
            pending.remote_addrs.emplace_back(server.first, entry.second);
    for (const auto& chunk : transfer.chunks)
        if (chunk.batch) pending.batches.push_back(chunk.batch);
    pending.remote_operations = std::move(transfer.remote_operations);
    // No successor will reuse this pool. Keep the actual DMA addresses
    // above until teardown, and only publish a failure after a safe drain.
    if (transfer.task.relay_slot_count) {
        transfer.task.ingress.reset();
        transfer.endMetrics();
        pending.relay.emplace(std::move(transfer.task));
    }
    std::lock_guard<std::mutex> lk(pending_cleanups_mu_);
    pending_cleanups_.push_back(std::move(pending));
    has_pending_cleanups_.store(true, std::memory_order_relaxed);
}

Status ProxyManager::startTransfer(Transfer& transfer) {
    using StageState = Transfer::StageState;
    auto& task = transfer.task;
    auto* cache = &transfer.cache;
    auto& chunks = transfer.chunks;
    auto& request = task.native->request;
    const auto& server_addr = task.params[0];
    bool local_staging = !task.params[1].empty();
    bool remote_staging = !task.params[2].empty();
    const auto* relay = task.relay_slot_count ? task.native : nullptr;
    const size_t kStageBuffers =
        relay ? task.relay_slot_count
              : std::min(chunk_count_, Transfer::kMaxBuffers);
    std::array<uint64_t, Transfer::kMaxBuffers> local_stage_buffer,
        remote_stage_buffer;
    if (local_staging) {
        for (size_t i = 0; i < kStageBuffers; ++i) {
            if (relay) {
                local_stage_buffer[i] = task.relay_slots[i];
                if (!task.relay_shard)
                    cache->local_stage_buffers.emplace(std::to_string(i),
                                                       task.relay_slots[i]);
                continue;
            }
            local_stage_buffer[i] =
                cache->allocateLocal(task.params[1], static_cast<int>(i));
            if (local_stage_buffer[i] == 0)
                return Status::InternalError(
                    "Failed to pin local stage buffer");
        }
    }
    if (remote_staging) {
        for (size_t i = 0; i < kStageBuffers; ++i) {
            remote_stage_buffer[i] = cache->allocateRemote(
                server_addr, task.params[2], static_cast<int>(i));
            if (remote_stage_buffer[i] == 0)
                return Status::InternalError(
                    "Failed to pin remote stage buffer");
        }
    }

    const size_t staged_bytes = relay ? task.relay_bytes : request.length;
    chunks.reserve(staged_bytes / chunk_size_ +
                   (staged_bytes % chunk_size_ != 0) +
                   (staged_bytes < request.length));
    for (size_t offset = 0; offset < staged_bytes; offset += chunk_size_) {
        const auto slot = chunks.size() % kStageBuffers;
        Transfer::Chunk chunk{offset,
                              std::min(chunk_size_, staged_bytes - offset),
                              local_staging ? local_stage_buffer[slot]
                                            : (uint64_t)request.source + offset,
                              remote_staging ? remote_stage_buffer[slot]
                                             : request.target_offset + offset,
                              StageState::PRE,
                              StageState::PRE,
                              0,
                              slot};
        chunks.push_back(chunk);
    }

    // Keep both legs under the original physical owner's completion,
    // cleanup and failure semantics. No additional public task or alias.
    const bool partial = staged_bytes < request.length;
    if (partial) {
        chunks.push_back(
            {staged_bytes, request.length - staged_bytes,
             reinterpret_cast<uint64_t>(request.source) + staged_bytes,
             request.target_offset + staged_bytes, StageState::DIRECT,
             StageState::DIRECT, 0});
    }
    transfer.pending.resize(chunks.size());
    std::iota(transfer.pending.begin(), transfer.pending.end(), size_t{0});
    if (remote_staging) transfer.remote_operations.resize(chunks.size());
    return Status::OK();
}

Status ProxyManager::advanceTransfer(Transfer& transfer, bool& progressed) {
    using StageState = Transfer::StageState;
    auto& task = transfer.task;
    const auto& request = task.native->request;
    const auto& server_addr = task.params[0];
    const bool local_staging = !task.params[1].empty();
    const bool remote_staging = !task.params[2].empty();
    const auto* relay = task.relay_slot_count ? task.native : nullptr;
    const bool partial = relay && task.relay_bytes < request.length;
    auto& chunks = transfer.chunks;
    auto& local_locked = transfer.local_locked;
    auto& remote_locked = transfer.remote_locked;
    auto& remote_operations = transfer.remote_operations;
    size_t remaining = 0;
    for (const auto id : transfer.pending) {
        if (!running_.load(std::memory_order_acquire))
            return Status::InternalError("Proxy manager is shutting down");
        auto& chunk = chunks[id];
        const auto state_before = chunk.state;
        switch (chunk.state) {
            case StageState::DIRECT: {
                TaskInfo direct;
                direct.device_mask = task.direct_mask;
                direct.qp_pool = relay->qp_pool;
                chunk.batch =
                    submitCrossStage(request, chunk.local_buf, chunk.remote_buf,
                                     chunk.length, &direct);
                chunk.state =
                    chunk.batch ? StageState::INFLIGHT : StageState::FAILED;
                break;
            }
            case StageState::PRE: {
                if (request.opcode == Request::WRITE && local_staging) {
                    if (local_locked[chunk.slot]) {
                        break;
                    }
                    local_locked[chunk.slot] = true;
                    chunk.batch = submitLocalStage(request, chunk.local_buf,
                                                   chunk.length, chunk.offset);
                    if (!chunk.batch) {
                        chunk.state = StageState::FAILED;
                        break;
                    }
                    chunk.prev_state = chunk.state;
                    chunk.state = StageState::INFLIGHT;
                } else if (request.opcode == Request::READ && remote_staging) {
                    if (remote_locked[chunk.slot]) {
                        break;
                    }
                    remote_locked[chunk.slot] = true;
                    submitRemoteStage(server_addr, request, chunk.remote_buf,
                                      chunk.length, chunk.offset,
                                      remote_operations[id]);
                    chunk.prev_state = chunk.state;
                    chunk.state = StageState::INFLIGHT_REMOTE;
                } else {
                    chunk.state = StageState::CROSS;
                }
                break;
            }

            case StageState::CROSS: {
                if (request.opcode == Request::READ && local_staging) {
                    if (local_locked[chunk.slot]) {
                        break;
                    }
                    local_locked[chunk.slot] = true;
                }
                if (request.opcode == Request::WRITE && remote_staging) {
                    if (remote_locked[chunk.slot]) {
                        break;
                    }
                    remote_locked[chunk.slot] = true;
                }
                // Pending describes only unissued proxy work. From here
                // RDMA owns the charge, even if it reroutes a failed slice.
                if (task.ingress) task.ingress->handoff(chunk.length);
                if (transfer.counters) chunk.issued = Transfer::Clock::now();
                chunk.batch =
                    submitCrossStage(request, chunk.local_buf, chunk.remote_buf,
                                     chunk.length, relay);
                if (!chunk.batch) {
                    chunk.state = StageState::FAILED;
                    break;
                }
                chunk.prev_state = chunk.state;
                chunk.state = StageState::INFLIGHT;
                break;
            }

            case StageState::POST: {
                if (request.opcode == Request::WRITE && remote_staging) {
                    submitRemoteStage(server_addr, request, chunk.remote_buf,
                                      chunk.length, chunk.offset,
                                      remote_operations[id]);
                    chunk.prev_state = chunk.state;
                    chunk.state = StageState::INFLIGHT_REMOTE;
                } else if (request.opcode == Request::READ && local_staging) {
                    if (transfer.counters)
                        chunk.issued = Transfer::Clock::now();
#ifdef USE_CUDA
                    if (task.flush_relay &&
                        !NVLinkTransport::flushRelayWrites(chunk.local_buf)
                             .ok()) {
                        chunk.state = StageState::FAILED;
                        break;
                    }
#endif
                    chunk.batch =
                        submitLocalStage(request, chunk.local_buf, chunk.length,
                                         chunk.offset, relay);
                    if (!chunk.batch) {
                        chunk.state = StageState::FAILED;
                        break;
                    }
                    chunk.prev_state = chunk.state;
                    chunk.state = StageState::INFLIGHT;
                } else {
                    // No staging needed, mark as finished
                    chunk.state = StageState::FINISH;
                }
                break;
            }

            case StageState::INFLIGHT: {
                TransferStatus xfer_status;
                auto status = impl_->progressBatch(chunk.batch, xfer_status);
                if (!status.ok()) return status;
                if (xfer_status.s == PENDING) {
                    break;
                }
                if (transfer.counters &&
                    chunk.prev_state != StageState::DIRECT) {
                    auto& counter = chunk.prev_state == StageState::CROSS
                                        ? transfer.counters->first_hop_ns
                                        : transfer.counters->second_hop_ns;
                    counter.fetch_add(
                        Transfer::nanos(Transfer::Clock::now() - chunk.issued),
                        std::memory_order_relaxed);
                }
                if (xfer_status.s == COMPLETED) {
                    if (chunk.prev_state == StageState::DIRECT) {
                        task.adaptive->destination->direct_bytes.fetch_sub(
                            task.direct_pending, std::memory_order_relaxed);
                        task.direct_pending = 0;
                        if (relay->relay_observation)
                            relay->relay_observation->direct_end =
                                std::chrono::steady_clock::now();
                        chunk.state = StageState::FINISH;
                    } else if (chunk.prev_state == StageState::PRE)
                        chunk.state = StageState::CROSS;
                    else if (chunk.prev_state == StageState::CROSS) {
                        chunk.state = StageState::POST;
                        if (request.opcode == Request::WRITE && local_staging)
                            local_locked[chunk.slot] = false;
                        if (request.opcode == Request::READ && remote_staging)
                            remote_locked[chunk.slot] = false;
                    } else if (chunk.prev_state == StageState::POST) {
                        if (partial && relay->relay_observation)
                            relay->relay_observation->relay_end =
                                std::chrono::steady_clock::now();
                        chunk.state = StageState::FINISH;
                        if (request.opcode == Request::READ && local_staging)
                            local_locked[chunk.slot] = false;
                        if (request.opcode == Request::WRITE && remote_staging)
                            remote_locked[chunk.slot] = false;
                    }
                    impl_->freeBatch(chunk.batch);
                    chunk.batch = 0;
                } else if (xfer_status.s != PENDING) {
                    chunk.state = StageState::FAILED;
                    impl_->freeBatch(chunk.batch);
                    chunk.batch = 0;
                }
                break;
            }

            case StageState::FINISH:
            case StageState::FAILED:
                break;

            case StageState::INFLIGHT_REMOTE: {
                auto& operation = remote_operations[id];
                if (!operation) {
                    chunk.state = StageState::FAILED;
                    break;
                }
                auto result = operation->tryTakeResult();
                if (result) {
                    if (!result->confirmed) {
                        chunk.state = StageState::FAILED;
                        break;
                    }
                    operation.reset();
                    if (!result->status.ok()) {
                        chunk.state = StageState::FAILED;
                        break;
                    }
                    if (chunk.prev_state == StageState::PRE) {
                        chunk.state = StageState::CROSS;
                    } else if (chunk.prev_state == StageState::POST) {
                        chunk.state = StageState::FINISH;
                        if (request.opcode == Request::WRITE &&
                            remote_staging) {
                            remote_locked[chunk.slot] = false;
                        }
                    }
                }
                break;
            }
        }

        if (chunk.state != state_before) progressed = true;
        if (chunk.state == StageState::FAILED)
            return Status::InternalError("Proxy transfer failed");
        if (chunk.state != StageState::FINISH)
            transfer.pending[remaining++] = id;
    }
    transfer.pending.resize(remaining);
    return Status::OK();
}

Status ProxyManager::transferSync(StagingTask& task, StageBufferCache* cache) {
    auto& request = task.native->request;
    uint64_t local_stage_buffer = 0, remote_stage_buffer = 0;
    auto server_addr = task.params[0];
    bool local_staging = !task.params[1].empty();
    bool remote_staging = !task.params[2].empty();

    if (local_staging) {
        local_stage_buffer = cache->allocateLocal(task.params[1]);
        if (local_stage_buffer == 0)
            return Status::InternalError("Failed to pin local stage buffer");
    }
    if (remote_staging) {
        remote_stage_buffer =
            cache->allocateRemote(server_addr, task.params[2]);
        if (remote_stage_buffer == 0)
            return Status::InternalError("Failed to pin remote stage buffer");
    }

    for (size_t offset = 0; offset < request.length; offset += chunk_size_) {
        size_t chunk_length = std::min(chunk_size_, request.length - offset);

        if (!local_staging)
            local_stage_buffer = (uint64_t)request.source + offset;
        if (!remote_staging)
            remote_stage_buffer = request.target_offset + offset;

        if (request.opcode == Request::WRITE) {
            if (local_staging) {
                CHECK_STATUS(waitLocalStage(request, local_stage_buffer,
                                            chunk_length, offset));
            }

            CHECK_STATUS(waitCrossStage(request, local_stage_buffer,
                                        remote_stage_buffer, chunk_length));

            if (remote_staging) {
                CHECK_STATUS(waitRemoteStage(server_addr, request,
                                             remote_stage_buffer, chunk_length,
                                             offset));
            }

        } else {
            if (remote_staging) {
                CHECK_STATUS(waitRemoteStage(server_addr, request,
                                             remote_stage_buffer, chunk_length,
                                             offset));
            }

            CHECK_STATUS(waitCrossStage(request, local_stage_buffer,
                                        remote_stage_buffer, chunk_length));

            if (local_staging) {
                CHECK_STATUS(waitLocalStage(request, local_stage_buffer,
                                            chunk_length, offset));
            }
        }
    }

    return Status::OK();
}

Status ProxyManager::allocateStageBuffers(const std::string& location) {
    // Held across the slow allocate + register, which run once per location.
    // Racing instead would register the same hundreds of MB twice, then throw
    // one away.
    std::unique_lock<std::shared_mutex> guard(stage_buffers_mutex_);
    if (stage_buffers_.count(location)) return Status::OK();
    StageBuffers buf;
    auto total_size = chunk_size_ * chunk_count_;
    // The node owning this pool selects its local device-copy allocator.
    if (impl_->transport_list_[MLU]) {
        MemoryOptions options;
        options.location = location;
        options.type = MLU;
        options.internal = true;
        CHECK_STATUS(
            impl_->allocateLocalMemory(&buf.chunks, total_size, options));
    } else {
        CHECK_STATUS(impl_->allocateLocalMemory(&buf.chunks, total_size,
                                                location, true));
    }
    // Registration options determine visibility in getSegmentInfo().
    MemoryOptions options;
    options.internal = true;
    auto registered =
        impl_->registerLocalMemory({buf.chunks}, {total_size}, options);
    if (!registered.ok()) {
        // Registration may have succeeded locally before metadata publication
        // failed. Keep the allocation alive if its registrations cannot drain.
        auto removed = impl_->unregisterLocalMemory(buf.chunks, total_size);
        if (!removed.ok()) {
            LOG(WARNING) << "Retaining failed staging allocation " << buf.chunks
                         << " because registration rollback failed: "
                         << removed;
            return registered;
        }
        impl_->freeLocalMemory(buf.chunks);
        return registered;
    }
    buf.bitmap = new std::atomic_flag[chunk_count_];
    for (size_t i = 0; i < chunk_count_; ++i)
        buf.bitmap[i].clear(std::memory_order_relaxed);
    stage_buffers_[location] = std::move(buf);
    return Status::OK();
}

Status ProxyManager::freeStageBuffers(const std::string& location) {
    std::unique_lock<std::shared_mutex> guard(stage_buffers_mutex_);
    auto it = stage_buffers_.find(location);
    if (it == stage_buffers_.end())
        return Status::InvalidArgument("Stage buffer not allocated" LOC_MARK);
    impl_->unregisterLocalMemory(it->second.chunks);
    impl_->freeLocalMemory(it->second.chunks);
    delete[] it->second.bitmap;
    stage_buffers_.erase(it);
    return Status::OK();
}

Status ProxyManager::pinStageBuffer(const std::string& location, uint64_t& addr,
                                    bool reclaim) {
    {
        std::shared_lock<std::shared_mutex> guard(stage_buffers_mutex_);
        auto it = stage_buffers_.find(location);
        if (it == stage_buffers_.end()) {
            guard.unlock();
            CHECK_STATUS(allocateStageBuffers(location));
            guard.lock();
            it = stage_buffers_.find(location);
            if (it == stage_buffers_.end())
                return Status::InternalError(
                    "Stage buffer disappeared" LOC_MARK);
        }

        auto& buf = it->second;
        for (size_t i = 0; i < chunk_count_; ++i) {
            if (!buf.bitmap[i].test_and_set(std::memory_order_acquire)) {
                addr = reinterpret_cast<uint64_t>(
                    static_cast<char*>(buf.chunks) + i * chunk_size_);
                return Status::OK();
            }
        }
    }

    if (reclaim && has_pending_cleanups_.load(std::memory_order_relaxed)) {
        flushPendingCleanups();
        std::shared_lock<std::shared_mutex> guard(stage_buffers_mutex_);
        auto it = stage_buffers_.find(location);
        if (it != stage_buffers_.end()) {
            auto& buf = it->second;
            for (size_t i = 0; i < chunk_count_; ++i) {
                if (!buf.bitmap[i].test_and_set(std::memory_order_acquire)) {
                    addr = reinterpret_cast<uint64_t>(
                        static_cast<char*>(buf.chunks) + i * chunk_size_);
                    return Status::OK();
                }
            }
        }
    }

    return Status::TooManyRequests("No available stage buffer in " + location);
}

Status ProxyManager::unpinStageBuffer(uint64_t addr) {
    std::shared_lock<std::shared_mutex> guard(stage_buffers_mutex_);
    for (auto& [location, buf] : stage_buffers_) {
        auto base = reinterpret_cast<uint64_t>(buf.chunks);
        auto end = base + chunk_size_ * chunk_count_;
        if (addr >= base && addr < end) {
            size_t index = (addr - base) / chunk_size_;
            if (index >= chunk_count_)
                return Status::InvalidArgument("Invalid buffer index");
            buf.bitmap[index].clear(std::memory_order_release);
            return Status::OK();
        }
    }
    return Status::InvalidArgument("Address not found in any stage buffer");
}

}  // namespace tent
}  // namespace mooncake
