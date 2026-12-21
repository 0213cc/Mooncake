#include "tent/runtime/adaptive_relay.h"
#include "tent/common/relay_rail.h"

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <numeric>
#include <random>

namespace mooncake::tent {
namespace {

constexpr uint64_t MiB = 1ULL << 20;
constexpr uint64_t chunk = 4 * MiB;
using Clock = BandwidthProfile::Clock;

AdaptiveRelayPolicy makePolicy() {
    AdaptiveRelayPolicy policy;
    policy.max_inflight_bytes = UINT64_MAX;
    policy.max_inflight_slots = UINT64_MAX;
    policy.destination = std::make_shared<RelayLoad>();
    policy.donor = std::make_shared<RelayLoad>();
    policy.bandwidth = std::make_shared<BandwidthProfile>();
    auto& p = *policy.bandwidth;
    p.direct_us_per_mib = 42.241997;
    p.shared_us_per_mib = 17.121089;
    p.relay_us_per_mib = 39.696539;
    p.startup_us = 208.92525;
    p.feedback_weight = 0.25;
    p.feedback_ttl_us = 10000;
    p.max_bias_us = 128;
    p.split_alignment = 65536;
    return policy;
}

TEST(BandwidthRelay, ColdStartUsesBytesWithoutAnActivationTable) {
    auto policy = makePolicy();
    auto plan = [&](size_t n) {
        return policy.plan(std::vector<uint64_t>(n, 589824), chunk);
    };
    EXPECT_EQ(plan(0).count, 0u);
    EXPECT_EQ(plan(8).count, 0u);
    EXPECT_EQ(plan(16).count, 5u);
    EXPECT_EQ(plan(32).count, 15u);
    EXPECT_EQ(plan(48).count, 25u);
    EXPECT_EQ(plan(64).count, 36u);
    EXPECT_EQ(plan(96).count, 57u);
    EXPECT_FALSE(plan(96).limited);
    policy.max_inflight_bytes = 18 * MiB;
    policy.max_inflight_slots = 32;
    EXPECT_EQ(plan(64).count, 32u);
    EXPECT_TRUE(plan(64).limited);
    EXPECT_EQ(policy.plan({UINT64_MAX, 1}, chunk).count, 0u);
    EXPECT_EQ(policy.plan({10 * MiB, 0}, chunk).count, 0u);
    EXPECT_EQ(policy.plan(std::vector<uint64_t>(144, MiB / 8), chunk).count,
              32u);
}

TEST(BandwidthRelay,
     AllocationTracksOutstandingPayloadWithoutCountingIngressTwice) {
    BandwidthProfile p;
    p.split_alignment = MiB / 16;
    p.allocation = BandwidthAllocation{{0.625, 2 * MiB}, {0.25, 0}};
    ASSERT_TRUE(p.valid());
    auto plan = [&](size_t n, const BandwidthLoad& load) {
        return p.split(std::vector<uint64_t>(n, MiB), chunk, UINT64_MAX,
                       UINT64_MAX, load);
    };
    // A drained batch gets x = max(0, 0.625*S - 2 MiB).
    EXPECT_EQ(plan(2, {}).bytes, 0u);
    EXPECT_EQ(plan(16, {}).bytes, 8 * MiB);
    BandwidthLoad load{};
    load.ingress_bytes = 1024 * MiB;
    load.ingress_bytes_per_sec = 1;
    EXPECT_EQ(plan(16, load).bytes, 8 * MiB);
    load.direct_bytes = 4 * MiB;
    load.relay_bytes = 4 * MiB;
    EXPECT_EQ(plan(16, load).bytes, 6 * MiB);
    load.direct_bytes = 12 * MiB;
    EXPECT_EQ(plan(16, load).bytes, 4 * MiB);
    load.direct_bytes = UINT64_MAX;
    const auto busy = plan(16, load);
    EXPECT_EQ(busy.bytes, 4 * MiB);
    EXPECT_FALSE(busy.observe);
    EXPECT_FALSE(busy.limited);
    // Nearest owner, ties go to less relay traffic. Explicit quotas
    // and aligned partial large owners still use the common allocator.
    EXPECT_EQ(plan(6, load).bytes, MiB);
    const auto split = p.split({16 * MiB}, chunk, 7 * MiB, UINT64_MAX, {});
    EXPECT_TRUE(split.limited);
    EXPECT_EQ(split.bytes, 7 * MiB);
    EXPECT_EQ(p.split({16 * MiB}, chunk, UINT64_MAX, 1, {}).bytes, chunk);
    p.allocation->isolated.share = 1.1;
    EXPECT_FALSE(p.valid());
    p.allocation->isolated.share = 1.0;
    p.fixed_fraction = 0.5;
    EXPECT_FALSE(p.valid());
}

TEST(BandwidthRelay, FullIntegerSweepSurvivesEightOutstandingBatches) {
    auto policy = makePolicy();
    constexpr uint64_t read = 576 * 1024;
    for (size_t n : {8, 16, 32, 48, 64, 96}) {
        const std::vector<uint64_t> lengths(n, read);
        for (size_t k = 0; k <= n; ++k) {
            policy.bandwidth->fixed_fraction = static_cast<double>(k) / n;
            for (size_t batch = 0; batch < 8; ++batch) {
                const auto plan = policy.plan(lengths, chunk, 32 * MiB, 12e9);
                ASSERT_EQ(plan.count, k);
                ASSERT_EQ(plan.relay_bytes, k * read);
                ASSERT_FALSE(plan.limited);
                ASSERT_TRUE(policy.reserve(k * read, k));
            }
            EXPECT_EQ(policy.donor->relay_bytes, 8 * k * read);
            EXPECT_EQ(policy.donor->relay_slots, 8 * k);
            for (size_t batch = 0; batch < 8; ++batch)
                policy.release(k * read, k);
        }
    }
}

TEST(BandwidthRelay, EnumeratedOptimumIncludesAllDirectAndBothQueueBounds) {
    auto policy = makePolicy();
    auto& p = *policy.bandwidth;
    p.direct_us_per_mib = 44;
    p.shared_us_per_mib = 13;
    p.relay_us_per_mib = 31;
    p.startup_us = 137;
    for (size_t count = 1; count <= 48; ++count) {
        for (uint64_t direct : {0, 8, 32}) {
            for (uint64_t via : {0, 3, 18}) {
                for (uint64_t ingress : {0, 4, 20}) {
                    for (double floor : {0, 33, 65}) {
                        p.common_us_per_mib = floor;
                        BandwidthLoad load{direct * MiB, via * MiB, via,
                                           ingress * MiB, MiB * 1e6 / 52};
                        auto plan = p.split(std::vector<uint64_t>(count, MiB),
                                            chunk, 18 * MiB, 32, load);
                        double best =
                            std::max((direct + count) * 44.0, count * floor);
                        size_t winner = 0;
                        for (size_t x = 1; x <= count && via + x <= 18; ++x) {
                            const double us = std::max(
                                {(direct + count - x) * 44.0 + x * 13.0,
                                 count * floor,
                                 (via ? 0 : 137) +
                                     std::max((via + x) * 31.0,
                                              (ingress + x) * 52.0)});
                            if (us < best) {
                                best = us;
                                winner = x;
                            }
                        }
                        ASSERT_EQ(plan.bytes, winner * MiB);
                        ASSERT_NEAR(plan.best_us, best, 1e-6);
                    }
                }
            }
        }
    }
}

TEST(BandwidthRelay, CommonCutAndNoDoubleCountingOfIngress) {
    auto policy = makePolicy();
    auto base = policy.plan(std::vector<uint64_t>(20, MiB), chunk);
    policy.bandwidth->common_us_per_mib = 50;
    auto capped = policy.plan(std::vector<uint64_t>(20, MiB), chunk);
    EXPECT_EQ(capped.count, 0u);
    policy.bandwidth->common_us_per_mib = 0;
    auto same = policy.plan(std::vector<uint64_t>(20, MiB), chunk, 0, 50e9);
    EXPECT_EQ(base.count, same.count);
    auto busy =
        policy.plan(std::vector<uint64_t>(20, MiB), chunk, 32 * MiB, 20e9);
    EXPECT_EQ(busy.count, 0u);
    policy.bandwidth->use_ingress = false;
    EXPECT_EQ(policy.plan(std::vector<uint64_t>(20, MiB), chunk, 32 * MiB, 20e9)
                  .count,
              base.count);
    policy.destination->direct_bytes = 16 * MiB;
    EXPECT_GT(policy.plan(std::vector<uint64_t>(20, MiB), chunk).count,
              base.count);
    policy.bandwidth->use_backlog = false;
    EXPECT_EQ(policy.plan(std::vector<uint64_t>(20, MiB), chunk).count,
              base.count);
}

TEST(BandwidthRelay, HandlesNonPrefixOwnersAndConservesPayload) {
    auto policy = makePolicy();
    policy.bandwidth->fixed_fraction = 0.5;
    const std::vector<uint64_t> lengths{MiB, 3 * MiB, 2 * MiB, 4 * MiB};
    const auto plan = policy.plan(lengths, chunk);
    EXPECT_EQ(plan.relay_bytes, 5 * MiB);
    EXPECT_EQ(plan.count, 2u);
    EXPECT_FALSE(plan.observation);
    EXPECT_EQ(plan.split.via, (std::vector<uint64_t>{MiB, 0, 0, 4 * MiB}));
    policy.bandwidth->fixed_fraction = 0;
    EXPECT_EQ(policy.plan(lengths, chunk).count, 0u);
    policy.bandwidth->fixed_fraction = 1;
    EXPECT_EQ(policy.plan(lengths, chunk).relay_bytes, 10 * MiB);
    policy.bandwidth->fixed_fraction = 0.5;
    EXPECT_EQ(policy.plan({MiB}, chunk).count, 0u);
    EXPECT_EQ(policy.plan({9 * MiB + 123}, chunk).relay_bytes, 9 * MiB / 2);
}

TEST(BandwidthRelay, LargeOwnerUsesAlignedPrefixAndExplicitSlotCaps) {
    auto policy = makePolicy();
    policy.max_inflight_bytes = 18 * MiB;
    policy.max_inflight_slots = 32;
    auto plan = policy.plan({27 * MiB + 123}, chunk);
    EXPECT_GT(plan.relay_bytes, 14 * MiB);
    EXPECT_LT(plan.relay_bytes, 15 * MiB);
    EXPECT_EQ(plan.relay_bytes % 65536, 0u);
    EXPECT_EQ(plan.viaBytes(0, plan.total_bytes), plan.relay_bytes);
    EXPECT_TRUE(policy.reserve(10 * MiB, 31));
    auto limited = policy.plan({27 * MiB + 123}, chunk);
    EXPECT_EQ(limited.relay_bytes, chunk);
    EXPECT_TRUE(limited.limited);
    EXPECT_FALSE(limited.observation);
    EXPECT_TRUE(policy.reserve(chunk, 1));
    EXPECT_EQ(policy.plan({27 * MiB}, chunk).relay_bytes, 0u);
    EXPECT_FALSE(policy.reserve(1, 1));
    policy.release(chunk, 1);
    policy.release(10 * MiB, 31);
    EXPECT_EQ(policy.plan({27 * MiB + 123}, chunk).relay_bytes,
              plan.relay_bytes);
    policy.max_inflight_bytes = 64 * MiB;
    policy.max_inflight_slots = 1;
    auto one = policy.plan({27 * MiB}, chunk);
    EXPECT_EQ(one.relay_bytes, chunk);
    EXPECT_TRUE(one.limited);
    EXPECT_FALSE(one.observation);
}

TEST(BandwidthRelay, ResidualHasCorrectSignBoundExpiryAndNoIntegralWindup) {
    auto policy = makePolicy();
    auto& p = *policy.bandwidth;
    const auto now = Clock::now();
    auto predict = [&](int us) {
        return p.split({27 * MiB}, chunk, 18 * MiB, 32, {},
                       now + std::chrono::microseconds(us));
    };
    auto base = predict(0);
    p.observe(10000, 0, now);
    EXPECT_DOUBLE_EQ(predict(1).bias_us, 32);
    EXPECT_GT(predict(1).bytes, base.bytes);
    p.observe(10, 10, now);
    EXPECT_DOUBLE_EQ(predict(1).bias_us, 24);
    p.observe(-10000, 0, now - std::chrono::microseconds(1));
    EXPECT_DOUBLE_EQ(predict(1).bias_us, 24);
    EXPECT_EQ(predict(10001).bytes, base.bytes);
    p.observe(-10000, 0, now + std::chrono::microseconds(10001));
    EXPECT_LT(predict(10002).bytes, base.bytes);
}

TEST(BandwidthRelay, FeedbackRequiresCleanAndCompleteGroup) {
    auto policy = makePolicy();
    policy.bandwidth->feedback_ttl_us = 10000000;
    const auto now = Clock::now();
    const std::vector<uint64_t> lengths(32, 589824);
    auto plan = policy.plan(lengths, chunk);
    ASSERT_TRUE(plan.observation);
    for (size_t i = 0; i < lengths.size(); ++i)
        plan.observation->complete(i + 1 < plan.count, now);
    EXPECT_EQ(policy.plan(lengths, chunk).split.bias_us, 0);
    plan = policy.plan(lengths, chunk);
    for (size_t i = 0; i < lengths.size(); ++i) {
        const bool via = plan.split.via[i];
        plan.observation->complete(
            via, via ? now - std::chrono::microseconds(200) : now);
    }
    EXPECT_GT(policy.plan(lengths, chunk).split.bias_us, 0);
    auto single = policy.plan({27 * MiB}, chunk);
    ASSERT_TRUE(single.observation);
    EXPECT_TRUE(single.observation->split_owner);
    single.observation->direct_end = now - std::chrono::microseconds(400);
    single.observation->relay_end = now;
    single.observation->complete(true, now);
    EXPECT_LT(policy.plan(lengths, chunk).split.bias_us, 0);
    policy.destination->direct_bytes = MiB;
    EXPECT_FALSE(policy.plan(lengths, chunk).observation);
}

TEST(BandwidthRelay, MixedLengthsRespectByteSlotAndAlignmentLimits) {
    auto policy = makePolicy();
    auto& p = *policy.bandwidth;
    std::mt19937_64 rng(20261217);
    for (size_t i = 0; i < 2500; ++i) {
        SCOPED_TRACE(i);
        std::vector<uint64_t> lengths(1 + rng() % 32);
        for (auto& len : lengths) len = 1 + rng() % (i % 2 ? 12 * MiB : chunk);
        const uint64_t byte_cap = 1 + rng() % (64 * MiB);
        const uint64_t slot_cap = 1 + rng() % 32;
        BandwidthLoad load{rng() % (16 * MiB), rng() % byte_cap,
                           rng() % slot_cap, rng() % (8 * MiB), 42e9};
        if (i % 3 == 0)
            p.fixed_fraction = (rng() % 101) / 100.0;
        else
            p.fixed_fraction.reset();
        auto plan = p.split(lengths, chunk, byte_cap, slot_cap, load);
        ASSERT_TRUE(plan.via.empty() || plan.via.size() == lengths.size());
        uint64_t bytes = 0, slots = 0, partial = 0;
        for (size_t j = 0; j < plan.via.size(); ++j) {
            const auto via = plan.via[j];
            if (!via) continue;
            ASSERT_LE(via, lengths[j]);
            if (via != lengths[j]) {
                ++partial;
                ASSERT_GT(lengths[j], chunk);
                ASSERT_EQ(via % p.split_alignment, 0u);
            }
            bytes += via;
            slots += via > chunk ? 2 : 1;
        }
        ASSERT_LE(partial, 1u);
        ASSERT_EQ(bytes, plan.bytes);
        ASSERT_LE(bytes + load.relay_bytes, byte_cap);
        ASSERT_LE(slots + load.relay_slots, slot_cap);
        if (!p.fixed_fraction) ASSERT_LE(plan.best_us, plan.direct_us);
    }
}

TEST(BandwidthRelay, PeerProcessSeesPendingAndReturnsInflight) {
    char path[] = "/tmp/tent-rail-test-XXXXXX";
    int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    close(fd);
    auto parent = mapRelayRails(path, {"mlx5_4"});
    auto peer = mapRelayRails(path, {"mlx5_4"});
    unlink(path);
    ASSERT_TRUE(parent && peer);
    RelayReservation pending(parent, 3 * MiB);
    const auto pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        if (peer->backlog(0) != 3 * MiB) _exit(1);
        peer->inflight.fetch_add(2 * MiB, std::memory_order_relaxed);
        _exit(0);
    }
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
    EXPECT_EQ(parent->backlog(parent->inflight.load()), 5 * MiB);
    pending.handoff(3 * MiB);
    EXPECT_EQ(parent->backlog(parent->inflight.load()), 2 * MiB);
}

TEST(BandwidthRelay, FileMappingChecksPermissionsAndNicOrder) {
    char path[] = "/tmp/tent-rail-test-XXXXXX";
    int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    close(fd);
    auto one = mapRelayRails(path, {"mlx5_4", "mlx5_5"});
    auto two = mapRelayRails(path, {"mlx5_4", "mlx5_5"});
    EXPECT_FALSE(mapRelayRails(path, {"mlx5_5", "mlx5_4"}));
    EXPECT_EQ(chmod(path, 0644), 0);
    EXPECT_FALSE(mapRelayRails(path, {"mlx5_4", "mlx5_5"}));
    unlink(path);
    ASSERT_TRUE(one && two);
    {
        RelayReservation pending(one, 4 * MiB);
        EXPECT_EQ(two->backlog(2 * MiB), 6 * MiB);
        pending.handoff(MiB);
        EXPECT_EQ(two->backlog(3 * MiB), 6 * MiB);
    }
    EXPECT_EQ(two->backlog(0), 0u);
}

}  // namespace
}  // namespace mooncake::tent
