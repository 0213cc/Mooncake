#pragma once

#include <bitset>
#include <string_view>

#include "fixed_refill.h"

namespace mooncake::fixed_refill::page_tail {

// One worker slice of the 288-page receive pool. Each remote object stores
// all K layers followed by all V layers. A range read loads four layer pairs.
constexpr size_t kLimit = 72;
constexpr size_t kLayers = 48;
constexpr size_t kLayersPerRead = kPerPage / 2;
constexpr size_t kObjectBytes = 2 * kLayers * kRead;
constexpr size_t kRelayPages = 2;
constexpr size_t kDirectPages = kPagesPerBatch - kRelayPages;

enum class Policy { RelayTail, DirectTail, FirstFree };

inline bool parse(std::string_view name, Policy& policy) {
    if (name == "P375")
        policy = Policy::RelayTail;
    else if (name == "P3125")
        policy = Policy::DirectTail;
    else if (name == "Pdyn")
        policy = Policy::FirstFree;
    else
        return false;
    return true;
}

// The native range builder emits one range per fragment. Validate the original
// page identity and all eight K/V offsets BEFORE sorting any READ by address.
template <class Ranges, class Fragments>
bool valid_layout(const Ranges& ranges, const Fragments& fragments,
                  const std::vector<size_t>& indexes,
                  const std::vector<tent::Request>& reads, size_t pages) {
    if (pages < 1 || pages > kLimit) return false;
    const auto count = pages * kPerPage;
    if (ranges.size() != count || fragments.size() != count ||
        indexes.size() != count || reads.size() != count ||
        !valid_reads(reads, pages))
        return false;
    std::vector<uint64_t> bases(pages);
    uint64_t first_layer = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& range = ranges[i];
        if (indexes[i] != i || fragments[i].first != i || fragments[i].second ||
            range.remote_size != kObjectBytes ||
            range.remote_offsets.size() != 1 || range.lengths.size() != 1 ||
            range.lengths[0] != kRead || range.local_offsets.size() != 1 ||
            range.local_offsets[0] != 0 ||
            range.local_buffer != reads[i].source ||
            range.remote_base_offset > UINT64_MAX - kObjectBytes)
            return false;
        const size_t j = i % kPerPage;
        const uint64_t off = range.remote_offsets[0];
        if (i == 0) first_layer = off / kRead;
        if (j == 0) bases[i / kPerPage] = range.remote_base_offset;
        if (first_layer > kLayers - kLayersPerRead ||
            first_layer % kLayersPerRead ||
            off != (first_layer + j / 2 + kLayers * (j % 2)) * kRead ||
            range.remote_base_offset != bases[i / kPerPage] ||
            reads[i].target_offset != range.remote_base_offset + off)
            return false;
    }
    std::sort(bases.begin(), bases.end());
    for (size_t i = 1; i < pages; ++i)
        if (bases[i] - bases[i - 1] < kObjectBytes) return false;
    return true;
}

struct Schedule {
    struct Batch {
        size_t first{};
        size_t count{};
    };

    Policy policy;
    const std::vector<tent::Request>& reads;
    const size_t pages;
    const size_t cycles;
    size_t cursor;
    // A lane keeps its submitted descriptors alive until freeBatch.
    std::array<std::vector<tent::Request>, 2> parts;
    std::bitset<kLimit> claimed[2];
    size_t posts[2]{};
    Batch reservation[2]{};
    bool valid{true};

    Schedule(Policy rule, const std::vector<tent::Request>& input)
        : policy(rule),
          reads(input),
          pages(input.size() / kPerPage),
          cycles(pages / kPagesPerBatch),
          cursor(kPagesPerBatch * cycles) {
        parts[Relay].reserve(kRelayPages * kPerPage);
        parts[Direct].reserve(kDirectPages * kPerPage);
    }

    void choose(const Lane (&lanes)[2]) {
        if (cursor == pages) return;
        if (cycles == 0) {
            // Round one third to whole relay pages for a short range.
            const size_t via = (pages + 1) / 3;
            reservation[Relay] = {0, via};
            reservation[Direct] = {via, pages - via};
            cursor = pages;
            return;
        }
        // Both lanes have been polled. Each may claim up to two unassigned
        // pages after finishing its own full batches. Direct wins a tie.
        for (Path p : {Direct, Relay}) {
            if (cursor == pages || lanes[p].id || lanes[p].next < cycles)
                continue;
            if ((policy == Policy::RelayTail && p != Relay) ||
                (policy == Policy::DirectTail && p != Direct))
                continue;
            const size_t count = std::min(kRelayPages, pages - cursor);
            reservation[p] = {cursor, count};
            cursor += count;
        }
    }

    const std::vector<tent::Request>* take(Path p, size_t index) {
        Batch next;
        if (index < cycles) {
            next.first =
                kPagesPerBatch * index + (p == Direct ? kRelayPages : 0);
            next.count = p == Direct ? kDirectPages : kRelayPages;
        } else {
            next = reservation[p];
            if (!next.count) return nullptr;
            reservation[p] = {};
        }
        const size_t end = next.first + next.count;
        if (end > pages) {
            valid = false;
            return nullptr;
        }
        for (size_t i = next.first; i < end; ++i) {
            if (claimed[Relay][i] || claimed[Direct][i]) {
                valid = false;
                return nullptr;
            }
            claimed[p].set(i);
        }
        ++posts[p];
        auto& part = parts[p];
        part.clear();
        for (size_t i = next.first * kPerPage; i < end * kPerPage; ++i) {
            part.push_back(reads[i]);
            part.back().policy_name = policy_name(p);
        }
        std::sort(part.begin(), part.end(), [](const auto& a, const auto& b) {
            return a.target_offset < b.target_offset;
        });
        return &part;
    }

    bool complete(const Counters& stats) const {
        if (!valid || cursor != pages ||
            (claimed[Relay] | claimed[Direct]).count() != pages)
            return false;
        for (Path p : {Relay, Direct})
            if (stats.posts[p] != posts[p] ||
                stats.bytes[p] != claimed[p].count() * kPerPage * kRead)
                return false;
        return true;
    }
};

template <class Engine, class Ranges, class Fragments>
bool execute(Engine& engine, const Ranges& ranges, const Fragments& fragments,
             const std::vector<size_t>& indexes,
             const std::vector<tent::Request>& reads, Policy policy,
             Counters& stats,
             std::chrono::seconds timeout = std::chrono::seconds{60}) {
    // The fixed tail policies describe 12/32 and 10/32 relay pages.
    const size_t pages = reads.size() / kPerPage;
    if ((policy != Policy::FirstFree && pages != 32) ||
        !valid_layout(ranges, fragments, indexes, reads, pages))
        return false;
    Schedule work(policy, reads);
    return drive(engine, work, Mode::Independent, stats, timeout) &&
           work.complete(stats);
}

}  // namespace mooncake::fixed_refill::page_tail
