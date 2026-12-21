// Copyright 2026 KVCache.AI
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
//
// Regression test for PR #3526: ProxyManager::deconstruct() bounds its drain
// loop with a deadline, and a timed-out drain must not free resources the
// transport workers can still touch. With a transport whose transfers never
// leave PENDING, the destructor has to (a) return once the configured
// deadline expires instead of spinning forever, and (b) hand the undrained
// batches and their local stage buffer arenas to TransferEngineImpl for
// deferred teardown instead of releasing them while a worker could still
// write slice status into them. Runs on plain CPU; no RDMA device required.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "tent/common/config.h"
#include "tent/common/types.h"
#include "tent/runtime/segment.h"
#include "tent/runtime/proxy_manager.h"
#include "tent/runtime/transfer_engine_impl.h"
#include "tent/runtime/transport.h"

namespace mooncake {
namespace tent {

class ProxyManagerTestPeer {
   public:
    static bool borrow(ProxyManager& manager, StagingTask& task) {
        uint64_t addr = 0;
        return manager.borrowRelaySlots(task, addr) && addr;
    }
    static void giveBack(ProxyManager& manager, const StagingTask& task) {
        manager.returnRelaySlots(task);
    }
    static void enqueue(ProxyManager& manager, StagingTask task) {
        manager.enqueue(std::move(task));
    }
};

namespace {

// Minimal shape borrowed from progress_worker_test.cpp, reduced to the one
// behavior this test needs: every submitted task stays PENDING forever, so
// the shutdown drain loop can only leave through its deadline.
class NeverCompletingSubBatch : public Transport::SubBatch {
   public:
    size_t size() const override { return task_count; }
    size_t task_count = 0;
    int submission = 0;
    std::vector<Request> requests;
};

class NeverCompletingTransport : public Transport {
   public:
    NeverCompletingTransport() { caps.dram_to_dram = true; }

    std::atomic<int> submit_calls{0};
    bool fail_second = false;
    std::atomic<bool> complete_first{false};
    std::atomic<int> failed_polls{0};
    std::atomic<int> free_local_memory_calls{0};

    Status install(std::string& /*local_segment_name*/,
                   std::shared_ptr<ControlService> /*metadata*/,
                   std::shared_ptr<Topology> /*local_topology*/,
                   std::shared_ptr<Config> /*conf*/ = nullptr) override {
        return Status::OK();
    }

    Status allocateSubBatch(SubBatchRef& batch, size_t /*max_size*/) override {
        batch = new NeverCompletingSubBatch();
        return Status::OK();
    }

    Status freeSubBatch(SubBatchRef& batch) override {
        delete batch;
        batch = nullptr;
        return Status::OK();
    }

    Status submitTransferTasks(
        SubBatchRef batch, const std::vector<Request>& request_list) override {
        auto* fb = static_cast<NeverCompletingSubBatch*>(batch);
        fb->submission = ++submit_calls;
        for (const auto& req : request_list) {
            fb->requests.push_back(req);
            fb->task_count++;
        }
        return Status::OK();
    }

    Status getTransferStatus(SubBatchRef batch, int task_id,
                             TransferStatus& status) override {
        auto* fb = static_cast<NeverCompletingSubBatch*>(batch);
        if (task_id < 0 || task_id >= (int)fb->requests.size()) {
            return Status::InvalidArgument("bad task_id" LOC_MARK);
        }
        status.s = TransferStatusEnum::PENDING;
        status.transferred_bytes = 0;
        if (fail_second && fb->submission == 2) {
            ++failed_polls;
            status.s = FAILED;
        } else if (complete_first.load()) {
            const auto& request = fb->requests[task_id];
            std::memcpy(reinterpret_cast<void*>(request.target_offset),
                        request.source, request.length);
            status = {COMPLETED, request.length};
        }
        return Status::OK();
    }

    Status addMemoryBuffer(BufferDesc& desc,
                           const MemoryOptions& /*options*/) override {
        desc.transports.push_back(TCP);
        return Status::OK();
    }

    Status addMemoryBuffer(std::vector<BufferDesc>& desc_list,
                           const MemoryOptions& options) override {
        for (auto& d : desc_list) {
            auto s = addMemoryBuffer(d, options);
            if (!s.ok()) return s;
        }
        return Status::OK();
    }

    Status removeMemoryBuffer(BufferDesc& /*desc*/) override {
        return Status::OK();
    }

    Status allocateLocalMemory(void** addr, size_t size,
                               MemoryOptions& /*options*/) override {
        *addr = std::malloc(size);
        if (!*addr) return Status::InternalError("malloc failed" LOC_MARK);
        return Status::OK();
    }

    Status freeLocalMemory(void* addr, size_t /*size*/) override {
        ++free_local_memory_calls;
        std::free(addr);
        return Status::OK();
    }

    bool warmupMemory(void* /*addr*/, size_t /*length*/) override {
        return false;
    }

    const char* getName() const override { return "<never-completing>"; }
};

std::shared_ptr<Config> makeMinimalP2PConfig() {
    auto cfg = std::make_shared<Config>();
    cfg->set("metadata_type", "p2p");
    cfg->set("metadata_servers", "");
    cfg->set("rpc_server_hostname", "127.0.0.1");
    cfg->set("rpc_server_port", "0");
    cfg->set("log_level", "warning");
    cfg->set("merge_requests", false);

    cfg->set("transports/tcp/enable", false);
    cfg->set("transports/shm/enable", false);
    cfg->set("transports/rdma/enable", false);
    cfg->set("transports/io_uring/enable", false);
    cfg->set("transports/nvlink/enable", false);
    cfg->set("transports/mlu/enable", false);
    cfg->set("transports/mnnvl/enable", false);
    cfg->set("transports/gds/enable", false);
    cfg->set("transports/ascend_direct/enable", false);

    cfg->set("max_failover_attempts", 3);
    return cfg;
}

// Simulate DMA and device copies in host memory, including the staging
// agent, fixed child routes, slot reuse, and parent completion protocol.
class RelayCopyTransport : public NeverCompletingTransport {
   public:
    bool fail_copy{false};
    bool hold_suffix{false};
    std::atomic<bool> release_suffix{false};
    std::atomic<int> direct{0}, first_hops{0}, second_hops{0};
    std::atomic<bool> invalid_route{false};

    Status getTransferStatus(SubBatchRef batch, int task_id,
                             TransferStatus& status) override {
        auto* sub = static_cast<NeverCompletingSubBatch*>(batch);
        const auto& request = sub->requests.at(task_id);
        const bool post = request.transport_hint == NVLINK;
        const bool suffix = !post && sub->device_mask == 15;
        if (request.opcode != Request::READ ||
            request.intent_type != IntentType::STAGING_INTERNAL ||
            request.priority != PRIO_MEDIUM ||
            (!post && (sub->qp_pool != "relay-test" ||
                       (!suffix && sub->device_mask != 4))))
            invalid_route = true;
        if (suffix && hold_suffix && !release_suffix) {
            status = {PENDING, 0};
            return Status::OK();
        }
        if (post && fail_copy) {
            ++failed_polls;
            status = {FAILED, 0};
            return Status::OK();
        }
        std::memcpy(request.source,
                    reinterpret_cast<void*>(request.target_offset),
                    request.length);
        if (post)
            ++second_hops;
        else if (suffix)
            ++direct;
        else
            ++first_hops;
        status = {COMPLETED, request.length};
        return Status::OK();
    }
};

template <class Predicate>
bool waitForProxy(Predicate ready) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!ready() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    return ready();
}

TEST(ProxyRelayDepth, RejectsInvalidDepthAndInsufficientStorage) {
    for (const auto& value :
         json::array({0, -1, 1.25, true, "2", 9, UINT64_MAX})) {
        auto cfg = makeMinimalP2PConfig();
        cfg->set("staging/relay_depth", value);
        EXPECT_FALSE(TransferEngineImpl(cfg).available()) << value.dump();
    }
    for (const auto& value : json::array({0, -1, 31, 64.0, true, UINT64_MAX})) {
        auto cfg = makeMinimalP2PConfig();
        cfg->set("staging/relay_depth", 4);
        cfg->set("staging/chunk_count", value);
        EXPECT_FALSE(TransferEngineImpl(cfg).available()) << value.dump();
    }
    auto cfg = makeMinimalP2PConfig();
    cfg->set("staging/relay_depth", 16);
    cfg->set("staging/chunk_count", 128);
    cfg->set("staging/relay_metrics", true);
    EXPECT_TRUE(TransferEngineImpl(cfg).available());
    cfg->set("staging/relay_metrics", 1);
    EXPECT_FALSE(TransferEngineImpl(cfg).available());
}

TEST(ProxyRelayDepth, ReportsEffectiveExecutionSettingsPerBandwidthPolicy) {
    auto cfg = makeMinimalP2PConfig();
    json bandwidth = {{"version", 1},
                      {"direct_us_per_mib", 42.0},
                      {"shared_us_per_mib", 17.0},
                      {"relay_us_per_mib", 40.0},
                      {"startup_us", 209},
                      {"common_us_per_mib", 0},
                      {"feedback_weight", 0},
                      {"max_bias_us", 128},
                      {"feedback_ttl_us", 10000},
                      {"split_alignment", 65536},
                      {"use_backlog", true},
                      {"use_ingress", true}};
    json relay = {{"relay_enabled", true},
                  {"destination", 0},
                  {"via", 2},
                  {"ingress_nic", "mlx5_4"},
                  {"adaptive", {{"bandwidth", bandwidth}}}};
    json policy = {{"name", "bandwidth-test"},
                   {"segment_type", "memory"},
                   {"gpu_read_relay", relay}};
    cfg->set("policy", json::array({policy}));
    for (bool custom : {false, true}) {
        if (custom) {
            cfg->set("staging/relay_depth", 12);
            cfg->set("staging/chunk_count", 128);
            cfg->set("staging/relay_metrics", true);
        }
        TransferEngineImpl engine(cfg);
        ASSERT_TRUE(engine.available());
        const auto stats = engine.getRelayStats();
        ASSERT_EQ(stats.size(), 1u);
        const auto& rule = stats.front();
        EXPECT_EQ(rule.policy, "bandwidth-test");
        EXPECT_EQ(rule.proxy_workers, 8u);
        EXPECT_EQ(rule.relay_depth, custom ? 12u : 1u);
        EXPECT_EQ(rule.staging_chunks, custom ? 128u : 64u);
        EXPECT_EQ(rule.relay_metrics, custom);
        EXPECT_EQ(rule.started_reads, 0u);
        EXPECT_EQ(rule.active_reads, 0u);
        EXPECT_EQ(rule.queued_reads, 0u);
    }
}

// Hold all first hops, then only the first owner's second hop. Its shard
// must refill *another* free slot without waiting for that owner.
class GatedRelayTransport : public RelayCopyTransport {
   public:
    std::atomic<bool> release_first_hops{false};
    std::atomic<bool> release_held_post{false};
    std::atomic<bool> post_waiting{false};
    void* held_destination{nullptr};
    void* failed_destination{nullptr};

    Status getTransferStatus(SubBatchRef batch, int task_id,
                             TransferStatus& status) override {
        const auto& request =
            static_cast<NeverCompletingSubBatch*>(batch)->requests.at(task_id);
        if (request.transport_hint == RDMA && !release_first_hops) {
            status = {PENDING, 0};
            return Status::OK();
        }
        if (request.transport_hint == NVLINK) {
            if (request.source == held_destination && !release_held_post) {
                post_waiting = true;
                status = {PENDING, 0};
                return Status::OK();
            }
            if (request.source == failed_destination) {
                ++failed_polls;
                status = {FAILED, 0};
                return Status::OK();
            }
        }
        return RelayCopyTransport::getTransferStatus(batch, task_id, status);
    }
};

struct RelayTestBatch {
    static constexpr size_t kChunk = 64;
    static constexpr size_t kStride = 4 * kChunk + 7;
    std::vector<TaskInfo> owners;
    std::vector<uint8_t> source, destination;
    std::shared_ptr<AdaptiveRelayPolicy> policy =
        std::make_shared<AdaptiveRelayPolicy>();
    std::shared_ptr<RelayRail> rail = std::make_shared<RelayRail>();

    explicit RelayTestBatch(size_t count)
        : owners(count), source(count * kStride), destination(count * kStride) {
        policy->max_inflight_bytes = UINT64_MAX;
        policy->max_inflight_slots = UINT64_MAX;
        policy->destination = std::make_shared<RelayLoad>();
        policy->donor = std::make_shared<RelayLoad>();
        policy->bandwidth = std::make_shared<BandwidthProfile>();
    }

    void enqueue(ProxyManager& manager, size_t i, size_t len = kChunk,
                 size_t suffix = 0) {
        auto& owner = owners[i];
        auto offset = i * kStride;
        for (size_t j = 0; j < len + suffix; ++j)
            source[offset + j] = 1 + (i * 7 + j) % 251;
        owner.staging = true;
        owner.request.opcode = Request::READ;
        owner.request.priority = PRIO_MEDIUM;
        owner.request.target_id = LOCAL_SEGMENT_ID;
        owner.request.target_offset =
            reinterpret_cast<uint64_t>(source.data() + offset);
        owner.request.source = destination.data() + offset;
        owner.request.length = len + suffix;
        owner.device_mask = 4;
        owner.qp_pool = "relay-test";
        StagingTask staged;
        staged.native = &owner;
        staged.params = {"", kWildcardLocation, ""};
        staged.adaptive = policy;
        staged.relay_bytes = len;
        staged.direct_mask = 15;
        staged.direct_pending = suffix;
        staged.ingress = std::make_shared<RelayReservation>(rail, len);
        ASSERT_TRUE(ProxyManagerTestPeer::borrow(manager, staged));
        ASSERT_TRUE(policy->reserve(len, staged.relay_slot_count));
        policy->destination->direct_bytes.fetch_add(suffix);
        ProxyManagerTestPeer::enqueue(manager, std::move(staged));
    }

    bool done(size_t first = 0) const {
        for (size_t i = first; i < owners.size(); ++i)
            if (owners[i].staging_status.load() == PENDING) return false;
        return true;
    }

    void expectDrained() const {
        EXPECT_EQ(policy->donor->relay_bytes, 0u);
        EXPECT_EQ(policy->donor->relay_slots, 0u);
        EXPECT_EQ(policy->destination->direct_bytes.load(), 0u);
        EXPECT_EQ(rail->pending.load(), 0u);
        EXPECT_EQ(policy->bandwidth->counters.queued_reads.load(), 0u);
        EXPECT_EQ(policy->bandwidth->counters.active_reads.load(), 0u);
    }
};

TEST(ProxyRelayDepth, CountsBothHopsAndRefillsOutOfOrder) {
    auto cfg = makeMinimalP2PConfig();
    cfg->set("staging/shutdown_drain_timeout_ms", 30);
    auto engine = std::make_unique<TransferEngineImpl>(cfg);
    ASSERT_TRUE(engine->available());
    for (size_t depth : {1, 2, 3, 4, 8, 16}) {
        SCOPED_TRACE(depth);
        const size_t capacity = ProxyManager::kShards * depth;
        const size_t count = capacity + 2 * ProxyManager::kShards;
        RelayTestBatch batch(count);
        auto copy = std::make_shared<GatedRelayTransport>();
        copy->held_destination = batch.destination.data();
        engine->swapTransportForTest(RDMA, copy);
        engine->swapTransportForTest(NVLINK, copy);
        ProxyManager manager(engine.get(), RelayTestBatch::kChunk, capacity,
                             depth, true);
        const auto& c = batch.policy->bandwidth->counters;
        for (size_t i = 0; i < count; ++i)
            ASSERT_NO_FATAL_FAILURE(batch.enqueue(manager, i));

        ASSERT_TRUE(
            waitForProxy([&] { return copy->submit_calls >= int(capacity); }));
        EXPECT_EQ(copy->submit_calls.load(), int(capacity));
        EXPECT_EQ(c.queued_reads.load(), count - capacity);
        EXPECT_EQ(c.active_reads.load(), capacity);
        EXPECT_EQ(c.peak_active_reads.load(), capacity);
        EXPECT_EQ(batch.rail->pending.load(),
                  (count - capacity) * RelayTestBatch::kChunk);
        uint64_t addr = 0;
        EXPECT_FALSE(manager.pinStageBuffer(kWildcardLocation, addr).ok());
        copy->release_first_hops = true;
        ASSERT_TRUE(waitForProxy([&] { return copy->post_waiting.load(); }));
        if (depth > 1) {
            ASSERT_TRUE(waitForProxy([&] { return batch.done(1); }));
            EXPECT_EQ(c.active_reads.load(), 1u);
            EXPECT_EQ(c.queued_reads.load(), 0u);
            EXPECT_EQ(copy->second_hops.load(), int(count - 1));
        } else {
            EXPECT_EQ(batch.owners[ProxyManager::kShards].staging_status.load(),
                      PENDING);
        }
        EXPECT_EQ(batch.owners[0].staging_status.load(), PENDING);
        copy->release_held_post = true;
        ASSERT_TRUE(waitForProxy([&] { return batch.done(); }));
        for (const auto& owner : batch.owners)
            EXPECT_EQ(owner.staging_status.load(), COMPLETED);
        EXPECT_EQ(batch.destination, batch.source);
        EXPECT_FALSE(copy->invalid_route.load());
        EXPECT_EQ(c.peak_active_reads.load(), capacity);
        EXPECT_EQ(c.started_reads.load(), count);
        EXPECT_GT(c.queue_wait_ns.load(), 0u);
        EXPECT_GT(c.first_hop_ns.load(), 0u);
        EXPECT_GT(c.second_hop_ns.load(), 0u);
        EXPECT_GE(c.active_ns.load(),
                  c.first_hop_ns.load() + c.second_hop_ns.load());
        EXPECT_EQ(c.completed_bytes.load(), count * RelayTestBatch::kChunk);
        EXPECT_EQ(c.failed_bytes.load(), 0u);
        batch.expectDrained();
        std::vector<uint64_t> slots(capacity);
        for (auto& slot : slots)
            ASSERT_TRUE(manager.pinStageBuffer(kWildcardLocation, slot).ok());
        for (auto slot : slots)
            ASSERT_TRUE(manager.unpinStageBuffer(slot).ok());
        EXPECT_EQ(engine->aliveBatchCountForTest(), 0u);
    }
}

TEST(ProxyRelayDepth, FailedOwnerDrainsIndependentlyOfOtherReads) {
    auto cfg = makeMinimalP2PConfig();
    cfg->set("max_failover_attempts", 0);
    cfg->set("staging/shutdown_drain_timeout_ms", 30);
    auto engine = std::make_unique<TransferEngineImpl>(cfg);
    ASSERT_TRUE(engine->available());
    auto copy = std::make_shared<GatedRelayTransport>();
    constexpr size_t count = 24;
    RelayTestBatch batch(count);
    copy->failed_destination = batch.destination.data();
    copy->hold_suffix = true;
    engine->swapTransportForTest(RDMA, copy);
    engine->swapTransportForTest(NVLINK, copy);
    ProxyManager manager(engine.get(), RelayTestBatch::kChunk, 32, 2, true);
    for (size_t i = 0; i < count; ++i) {
        ASSERT_NO_FATAL_FAILURE(batch.enqueue(
            manager, i, i % 3 ? 64 : 3 * 64 + 7, i == 0 ? 37 : 0));
    }
    copy->release_first_hops = true;
    ASSERT_TRUE(waitForProxy(
        [&] { return copy->failed_polls.load() && batch.done(1); }));
    EXPECT_EQ(batch.owners[0].staging_status.load(), PENDING);
    EXPECT_EQ(batch.policy->destination->direct_bytes.load(), 37u);
    for (size_t i = 1; i < count; ++i)
        EXPECT_EQ(batch.owners[i].staging_status.load(), COMPLETED);
    copy->release_suffix = true;
    ASSERT_TRUE(waitForProxy([&] { return batch.done(); }));
    EXPECT_EQ(batch.owners[0].staging_status.load(), FAILED);
    EXPECT_EQ(batch.policy->bandwidth->counters.failed_bytes.load(),
              3 * 64 + 7);
    EXPECT_EQ(copy->direct.load(), 1);
    EXPECT_EQ(std::memcmp(batch.source.data() + RelayTestBatch::kStride,
                          batch.destination.data() + RelayTestBatch::kStride,
                          (count - 1) * RelayTestBatch::kStride),
              0);
    batch.expectDrained();
    EXPECT_EQ(engine->aliveBatchCountForTest(), 0u);
}

TEST(ProxyRelayDepth, StoppedWorkerFinishesParentsOnlyAfterChildrenDrain) {
    constexpr size_t capacity = ProxyManager::kShards * 2;
    constexpr size_t count = capacity + ProxyManager::kShards;
    RelayTestBatch batch(count);
    auto cfg = makeMinimalP2PConfig();
    cfg->set("staging/shutdown_drain_timeout_ms", 5000);
    auto engine = std::make_unique<TransferEngineImpl>(cfg);
    ASSERT_TRUE(engine->available());
    auto copy = std::make_shared<GatedRelayTransport>();
    engine->swapTransportForTest(RDMA, copy);
    engine->swapTransportForTest(NVLINK, copy);
    ProxyManager manager(engine.get(), RelayTestBatch::kChunk, capacity, 2,
                         true);
    for (size_t i = 0; i < count; ++i)
        ASSERT_NO_FATAL_FAILURE(batch.enqueue(manager, i));
    ASSERT_TRUE(
        waitForProxy([&] { return copy->submit_calls == int(capacity); }));

    // Every live READ has a first hop. Queued READs can be failed now,
    // while the active ones must remain pinned until we open the gate.
    std::thread shutdown([&] { EXPECT_TRUE(manager.deconstruct().ok()); });
    EXPECT_TRUE(waitForProxy([&] { return batch.done(capacity); }));
    for (size_t i = 0; i < count; ++i)
        EXPECT_EQ(batch.owners[i].staging_status.load(),
                  i < capacity ? PENDING : FAILED);
    EXPECT_EQ(copy->free_local_memory_calls.load(), 0);
    copy->release_first_hops = true;
    shutdown.join();

    for (const auto& owner : batch.owners)
        EXPECT_EQ(owner.staging_status.load(), FAILED);
    batch.expectDrained();
    const auto& c = batch.policy->bandwidth->counters;
    EXPECT_EQ(c.started_reads.load(), capacity);
    EXPECT_EQ(c.failed_bytes.load(), count * RelayTestBatch::kChunk);
    EXPECT_EQ(c.completed_bytes.load(), 0u);
    EXPECT_EQ(copy->second_hops.load(), 0);
    EXPECT_EQ(copy->free_local_memory_calls.load(), 1);
    EXPECT_EQ(engine->deferredStageTeardownBatchCountForTest(), 0u);
    EXPECT_EQ(engine->aliveBatchCountForTest(), 0u);
}

TEST(ProxyRelayDepth, FailedExpansionReturnsOnlyNewBlocks) {
    auto engine = std::make_unique<TransferEngineImpl>(makeMinimalP2PConfig());
    ASSERT_TRUE(engine->available());
    engine->swapTransportForTest(RDMA, std::make_shared<RelayCopyTransport>());
    constexpr size_t workers = ProxyManager::kShards;
    constexpr size_t chunk = RelayTestBatch::kChunk;
    ProxyManager manager(engine.get(), chunk, workers + 1, 2);
    std::vector<StagingTask> short_reads(workers);
    for (auto& task : short_reads) {
        task.params = {"", kWildcardLocation, ""};
        task.relay_bytes = chunk;
        ASSERT_TRUE(ProxyManagerTestPeer::borrow(manager, task));
    }
    // Each shard has one claim. A long READ would need two more blocks,
    // but the whole arena has just one free. Exercise partial rollback.
    StagingTask long_read;
    long_read.params = short_reads.front().params;
    long_read.relay_bytes = chunk + 1;
    for (size_t i = 0; i < workers; ++i)
        EXPECT_FALSE(ProxyManagerTestPeer::borrow(manager, long_read));
    uint64_t spare = 0, other = 0;
    ASSERT_TRUE(manager.pinStageBuffer(kWildcardLocation, spare).ok());
    EXPECT_FALSE(manager.pinStageBuffer(kWildcardLocation, other).ok());
    ASSERT_TRUE(manager.unpinStageBuffer(spare).ok());
    for (const auto& task : short_reads)
        ProxyManagerTestPeer::giveBack(manager, task);
    ASSERT_TRUE(ProxyManagerTestPeer::borrow(manager, long_read));
    ProxyManagerTestPeer::giveBack(manager, long_read);
    std::vector<uint64_t> slots(workers + 1);
    for (auto& slot : slots)
        ASSERT_TRUE(manager.pinStageBuffer(kWildcardLocation, slot).ok());
    for (auto slot : slots) ASSERT_TRUE(manager.unpinStageBuffer(slot).ok());
}

TEST(ProxyRelayDepth, ShutdownRefundsQueuedClaimsAndRetainsAllLiveDmas) {
    constexpr size_t capacity = ProxyManager::kShards * 2;
    constexpr size_t count = capacity + ProxyManager::kShards;
    RelayTestBatch batch(count);
    auto cfg = makeMinimalP2PConfig();
    cfg->set("staging/shutdown_drain_timeout_ms", 30);
    auto engine = std::make_unique<TransferEngineImpl>(cfg);
    ASSERT_TRUE(engine->available());
    auto copy = std::make_shared<GatedRelayTransport>();
    engine->swapTransportForTest(RDMA, copy);
    engine->swapTransportForTest(NVLINK, copy);
    auto manager = std::make_unique<ProxyManager>(
        engine.get(), RelayTestBatch::kChunk, capacity, 2, true);
    for (size_t i = 0; i < count; ++i)
        ASSERT_NO_FATAL_FAILURE(batch.enqueue(*manager, i));
    ASSERT_TRUE(
        waitForProxy([&] { return copy->submit_calls == int(capacity); }));
    manager.reset();
    for (size_t i = 0; i < count; ++i)
        EXPECT_EQ(batch.owners[i].staging_status.load(),
                  i < capacity ? PENDING : FAILED);
    EXPECT_EQ(engine->deferredStageTeardownBatchCountForTest(), capacity);
    EXPECT_EQ(engine->aliveBatchCountForTest(), 0u);
    EXPECT_EQ(copy->free_local_memory_calls.load(), 0);
    EXPECT_EQ(batch.rail->pending.load(), 0u);
    const auto& c = batch.policy->bandwidth->counters;
    EXPECT_EQ(c.queued_reads.load(), 0u);
    EXPECT_EQ(c.active_reads.load(), 0u);
    EXPECT_EQ(c.failed_bytes.load(),
              (count - capacity) * RelayTestBatch::kChunk);
    EXPECT_EQ(c.completed_bytes.load(), 0u);
    EXPECT_EQ(batch.policy->donor->relay_slots, capacity);
    EXPECT_EQ(batch.policy->donor->relay_bytes,
              capacity * RelayTestBatch::kChunk);
    engine.reset();
    EXPECT_EQ(copy->free_local_memory_calls.load(), 0);
}

void checkSplitRelay(bool fail_copy) {
    auto cfg = makeMinimalP2PConfig();
    auto engine = std::make_unique<TransferEngineImpl>(cfg);
    ASSERT_TRUE(engine->available());
    auto transport = std::make_shared<RelayCopyTransport>();
    transport->fail_copy = fail_copy;
    transport->hold_suffix = fail_copy;
    engine->swapTransportForTest(RDMA, transport);
    engine->swapTransportForTest(NVLINK, transport);
    constexpr size_t prefix = 3 * 64 + 11;
    constexpr size_t total = prefix + 113;
    constexpr size_t guard = 64;
    std::vector<uint8_t> source(total), destination(total + 2 * guard, 0x91);
    for (size_t i = 0; i < total; ++i) source[i] = (i * 13 + 9) % 251;
    auto policy = std::make_shared<AdaptiveRelayPolicy>();
    policy->max_inflight_bytes = total;
    policy->max_inflight_slots = 2;
    policy->destination = std::make_shared<RelayLoad>();
    policy->donor = std::make_shared<RelayLoad>();
    policy->bandwidth = std::make_shared<BandwidthProfile>();
    auto rail = std::make_shared<RelayRail>();
    TaskInfo task;
    task.staging = true;
    task.request.opcode = Request::READ;
    task.request.priority = PRIO_MEDIUM;
    task.request.target_id = LOCAL_SEGMENT_ID;
    task.request.target_offset = reinterpret_cast<uint64_t>(source.data());
    task.request.source = destination.data() + guard;
    task.request.length = total;
    task.device_mask = 4;
    task.qp_pool = "relay-test";
    task.relay_observation = std::make_shared<RelayObservation>();
    task.relay_observation->split_owner = true;
    auto manager = std::make_unique<ProxyManager>(engine.get(), 64, 2);
    StagingTask staged;
    staged.native = &task;
    staged.params = {"", kWildcardLocation, ""};
    staged.adaptive = policy;
    staged.relay_bytes = prefix;
    staged.direct_mask = 15;
    staged.direct_pending = total - prefix;
    staged.ingress = std::make_shared<RelayReservation>(rail, prefix);
    ASSERT_TRUE(ProxyManagerTestPeer::borrow(*manager, staged));
    ASSERT_EQ(staged.relay_slot_count, 2u);
    ASSERT_TRUE(policy->reserve(prefix, 2));
    policy->destination->direct_bytes = total - prefix;
    ProxyManagerTestPeer::enqueue(*manager, std::move(staged));
    auto wait_until = [](auto predicate) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!predicate() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        return predicate();
    };
    if (fail_copy) {
        EXPECT_TRUE(
            wait_until([&]() { return transport->failed_polls.load() > 0; }));
        EXPECT_EQ(task.staging_status.load(), PENDING);
        transport->release_suffix = true;
    }
    ASSERT_TRUE(
        wait_until([&]() { return task.staging_status.load() != PENDING; }));
    TransferStatus status;
    ASSERT_TRUE(manager->getStatus(&task, status).ok());
    EXPECT_EQ(status.s, fail_copy ? FAILED : COMPLETED);
    EXPECT_EQ(status.transferred_bytes, fail_copy ? 0u : total);
    EXPECT_EQ(transport->direct.load(), 1);
    EXPECT_FALSE(transport->invalid_route.load());
    if (!fail_copy) {
        EXPECT_EQ(transport->first_hops.load(), 4);
        EXPECT_EQ(transport->second_hops.load(), 4);
        EXPECT_EQ(std::memcmp(source.data(), destination.data() + guard, total),
                  0);
        EXPECT_NE(task.relay_observation->direct_end,
                  RelayObservation::Clock::time_point{});
        EXPECT_NE(task.relay_observation->relay_end,
                  RelayObservation::Clock::time_point{});
    }
    for (size_t i = 0; i < guard; ++i) {
        EXPECT_EQ(destination[i], 0x91);
        EXPECT_EQ(destination[total + guard + i], 0x91);
    }
    EXPECT_EQ(policy->donor->relay_bytes, 0u);
    EXPECT_EQ(policy->donor->relay_slots, 0u);
    EXPECT_EQ(policy->destination->direct_bytes.load(), 0u);
    EXPECT_EQ(rail->pending.load(), 0u);
    const auto& counters = policy->bandwidth->counters;
    EXPECT_EQ(counters.completed_bytes.load(), fail_copy ? 0u : prefix);
    EXPECT_EQ(counters.failed_bytes.load(), fail_copy ? prefix : 0u);
    uint64_t a = 0, b = 0;
    ASSERT_TRUE(manager->pinStageBuffer(kWildcardLocation, a).ok());
    ASSERT_TRUE(manager->pinStageBuffer(kWildcardLocation, b).ok());
    EXPECT_NE(a, b);
    EXPECT_TRUE(manager->unpinStageBuffer(a).ok());
    EXPECT_TRUE(manager->unpinStageBuffer(b).ok());
    manager.reset();
    EXPECT_EQ(engine->aliveBatchCountForTest(), 0u);
}

TEST(ProxyRelaySplit, CoversBothRangesAndReusesStagingSlots) {
    checkSplitRelay(false);
}

TEST(ProxyRelaySplit, FailedPostWaitsForDirectAndRefundsPendingBytes) {
    checkSplitRelay(true);
}

TEST(ProxyRelaySplit, DeepQueueReservesBlocksWithoutAssigningAddresses) {
    auto engine = std::make_unique<TransferEngineImpl>(makeMinimalP2PConfig());
    ASSERT_TRUE(engine->available());
    auto transport = std::make_shared<RelayCopyTransport>();
    engine->swapTransportForTest(RDMA, transport);
    engine->swapTransportForTest(NVLINK, transport);
    constexpr size_t count = 96 * 8;
    constexpr size_t chunk = 64;
    constexpr size_t stride = 3 * chunk + 7;
    std::vector<uint8_t> source(count * stride), target(count * stride, 0);
    std::vector<TaskInfo> owners(count);
    std::vector<StagingTask> staged(count);
    auto manager = std::make_unique<ProxyManager>(engine.get(), chunk, 16);
    // Hold all leases at once. Without sharing, the 17th small owner
    // would already have to fall back to direct.
    for (size_t i = 0; i < count; ++i) {
        const auto len = i < 8 || i % 3 ? chunk : stride;
        auto& owner = owners[i];
        owner.staging = true;
        owner.request.opcode = Request::READ;
        owner.request.priority = PRIO_MEDIUM;
        owner.request.target_id = LOCAL_SEGMENT_ID;
        owner.request.target_offset =
            reinterpret_cast<uint64_t>(source.data() + i * stride);
        owner.request.source = target.data() + i * stride;
        owner.request.length = len;
        owner.device_mask = 4;
        owner.qp_pool = "relay-test";
        for (size_t j = 0; j < len; ++j)
            source[i * stride + j] = 1 + (i * 7 + j) % 251;
        auto& task = staged[i];
        task.native = &owner;
        task.params = {"", kWildcardLocation, ""};
        task.relay_bytes = len;
        ASSERT_TRUE(ProxyManagerTestPeer::borrow(*manager, task));
        ASSERT_EQ(task.relay_slot_count, len > chunk ? 2u : 1u);
        ASSERT_EQ(task.relay_shard, i % ProxyManager::kShards);
        for (auto slot : task.relay_slots) ASSERT_EQ(slot, 0u);
    }
    uint64_t addr = 0;
    EXPECT_FALSE(manager->pinStageBuffer(kWildcardLocation, addr).ok());
    for (auto& task : staged)
        ProxyManagerTestPeer::enqueue(*manager, std::move(task));
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (auto& owner : owners) {
        while (owner.staging_status.load() == PENDING &&
               std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        ASSERT_EQ(owner.staging_status.load(), COMPLETED);
    }
    EXPECT_FALSE(transport->invalid_route.load());
    EXPECT_EQ(transport->direct.load(), 0);
    EXPECT_EQ(transport->first_hops.load(), transport->second_hops.load());
    EXPECT_EQ(target, source);
    std::vector<uint64_t> slots(16);
    for (auto& slot : slots)
        ASSERT_TRUE(manager->pinStageBuffer(kWildcardLocation, slot).ok());
    for (auto slot : slots) ASSERT_TRUE(manager->unpinStageBuffer(slot).ok());
}

TEST(ProxyRelaySplit, PhysicalExhaustionDoesNotLeakOrRecycleABusySlot) {
    auto engine = std::make_unique<TransferEngineImpl>(makeMinimalP2PConfig());
    ASSERT_TRUE(engine->available());
    engine->swapTransportForTest(RDMA, std::make_shared<RelayCopyTransport>());
    ProxyManager manager(engine.get(), 64, 1);
    StagingTask small;
    small.params = {"", kWildcardLocation, ""};
    small.relay_bytes = 64;
    StagingTask large;
    large.params = small.params;
    large.relay_bytes = 128;
    // One free physical slot cannot back a two-buffer pipeline.
    EXPECT_FALSE(ProxyManagerTestPeer::borrow(manager, large));
    ASSERT_TRUE(ProxyManagerTestPeer::borrow(manager, small));
    for (int i = 0; i < 8; ++i)
        EXPECT_FALSE(ProxyManagerTestPeer::borrow(manager, large));
    uint64_t addr = 0;
    EXPECT_FALSE(manager.pinStageBuffer(kWildcardLocation, addr).ok());
    ProxyManagerTestPeer::giveBack(manager, small);
    EXPECT_TRUE(manager.pinStageBuffer(kWildcardLocation, addr).ok());
    EXPECT_NE(addr, 0u);
    EXPECT_TRUE(manager.unpinStageBuffer(addr).ok());
}

TEST(ProxyShutdownTimeout, TimedOutDrainHandsResourcesToDeferredTeardown) {
    constexpr long kDrainTimeoutMs = 200;

    auto cfg = makeMinimalP2PConfig();
    cfg->set("staging/shutdown_drain_timeout_ms", kDrainTimeoutMs);
    auto engine = std::make_unique<TransferEngineImpl>(cfg);
    ASSERT_TRUE(engine->available());

    auto fake_tcp = std::make_shared<NeverCompletingTransport>();
    std::string seg = engine->getSegmentName();
    ASSERT_TRUE(fake_tcp->install(seg, nullptr, nullptr).ok());
    engine->swapTransportForTest(TCP, fake_tcp);

    constexpr size_t kBufferLength = 128;
    std::vector<uint8_t> source(kBufferLength, 0x91);
    std::vector<uint8_t> target(kBufferLength, 0x00);
    ASSERT_TRUE(engine->registerLocalMemory(source.data(), source.size()).ok());
    ASSERT_TRUE(engine->registerLocalMemory(target.data(), target.size()).ok());

    // 64-byte chunks over a 128-byte request: two chunks, each with its own
    // local-stage batch that will never leave PENDING.
    auto manager = std::make_unique<ProxyManager>(engine.get(), 64, 2);
    Request request;
    request.opcode = Request::WRITE;
    request.source = source.data();
    request.target_id = LOCAL_SEGMENT_ID;
    request.target_offset = reinterpret_cast<uint64_t>(target.data());
    request.length = kBufferLength;
    const std::vector<std::string> params = {"", kWildcardLocation, ""};

    TaskInfo task;
    task.request = request;
    task.staging = true;
    ASSERT_TRUE(manager->submit(&task, 0, params).ok());

    // Both chunk batches must be in flight before shutdown, otherwise the
    // drain loop has nothing to time out on.
    const auto submit_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (fake_tcp->submit_calls.load(std::memory_order_acquire) < 2 &&
           std::chrono::steady_clock::now() < submit_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GE(fake_tcp->submit_calls.load(std::memory_order_acquire), 2);

    // The destructor must come back once the configured deadline expires:
    // well past kDrainTimeoutMs, but nowhere near the 30s default (let alone
    // the unbounded wait this regression test guards against).
    const auto destroy_start = std::chrono::steady_clock::now();
    manager.reset();
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - destroy_start);
    EXPECT_GE(elapsed.count(), kDrainTimeoutMs / 2);
    EXPECT_LT(elapsed.count(), 10000);

    // The ownership-transfer path must have run: both undrained batches were
    // detached from the normal lifecycle and adopted by the engine, and the
    // stage buffer arena they write into was not freed through the transport.
    EXPECT_EQ(engine->deferredStageTeardownBatchCountForTest(), 2u);
    EXPECT_EQ(engine->aliveBatchCountForTest(), 0u);
    EXPECT_EQ(fake_tcp->free_local_memory_calls.load(std::memory_order_acquire),
              0);

    EXPECT_TRUE(
        engine->unregisterLocalMemory(source.data(), source.size()).ok());
    EXPECT_TRUE(
        engine->unregisterLocalMemory(target.data(), target.size()).ok());

    // Engine teardown abandons the deferred resources only after the
    // transports quiesce; the arena is intentionally leaked, never released
    // through a destroyed transport. ASan/LSan in CI verify there is no
    // double-free, use-after-free, or unreachable allocation on this path.
    engine.reset();
    EXPECT_EQ(fake_tcp->free_local_memory_calls.load(std::memory_order_acquire),
              0);
}

TEST(ProxyShutdownTimeout, FailedSiblingDoesNotPublishParentBeforeCopyDrains) {
    auto cfg = makeMinimalP2PConfig();
    cfg->set("max_failover_attempts", 0);
    cfg->set("staging/shutdown_drain_timeout_ms", 20L);
    auto engine = std::make_unique<TransferEngineImpl>(cfg);
    ASSERT_TRUE(engine->available());
    auto transport = std::make_shared<NeverCompletingTransport>();
    transport->fail_second = true;
    engine->swapTransportForTest(TCP, transport);
    std::vector<uint8_t> source(128, 0x91), target(128, 0);
    ASSERT_TRUE(engine->registerLocalMemory(source.data(), source.size()).ok());
    ASSERT_TRUE(engine->registerLocalMemory(target.data(), target.size()).ok());
    TaskInfo task;
    task.request.opcode = Request::WRITE;
    task.request.source = source.data();
    task.request.target_id = LOCAL_SEGMENT_ID;
    task.request.target_offset = reinterpret_cast<uint64_t>(target.data());
    task.request.length = source.size();
    task.staging = true;
    auto manager = std::make_unique<ProxyManager>(engine.get(), 64, 2);
    ASSERT_TRUE(manager->submit(&task, 0, {"", kWildcardLocation, ""}).ok());
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (transport->failed_polls.load() == 0 &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_GT(transport->failed_polls.load(), 0);
    // Give the cleanup path time to run while the first copy is held.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    TransferStatus status{};
    EXPECT_TRUE(manager->getStatus(&task, status).ok());
    EXPECT_EQ(status.s, PENDING);
    transport->complete_first = true;
    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (task.staging_status.load() == PENDING &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_EQ(task.staging_status.load(), FAILED);
    manager.reset();
    EXPECT_EQ(engine->aliveBatchCountForTest(), 0u);
    EXPECT_TRUE(engine->unregisterLocalMemory(source.data()).ok());
    EXPECT_TRUE(engine->unregisterLocalMemory(target.data()).ok());
}

}  // namespace
}  // namespace tent
}  // namespace mooncake
