// Copyright 2026 KVCache.AI
// SPDX-License-Identifier: Apache-2.0
//
// P2P TENT bandwidth benchmark. One holder serves both independent readers.
// Private run directories contain live endpoint information. Only the
// de-identified per-reader results need to be retained after a run.
#include "bandwidth_io.h"

namespace {
struct Reader {
    int rank;
    fs::path run;
    Json plan;
    uint64_t n, length, w, stride, seed, batch_bytes;
    std::vector<Slot> slots;
    std::vector<uint64_t> offsets;
    size_t index{0};
    uint8_t* target{};
    SegmentID peer{};
    uint64_t base{};
    TransferEngine& engine;
    bool contiguous;
    uint64_t logical;

    Reader(int id, const fs::path& path, const Json& source, TransferEngine& te)
        : rank(id),
          run(path),
          plan(readJson(run / "plan.json")),
          n(plan.at("n")),
          length(plan.at("length")),
          w(plan.at("w")),
          stride(length + 2 * guard),
          seed(plan.at("seed")),
          batch_bytes(n * length),
          engine(te),
          contiguous(plan.value("merge", false)),
          logical(n) {
        require(n && n <= 4096 && length && length <= GiB && w && w <= 512 &&
                    batch_bytes <= GiB && w * batch_bytes <= 8 * GiB,
                "invalid read shape");
        if (contiguous) {
            n = 1;
            stride = batch_bytes + 2 * guard;
        }
        auto size = source.at("size").get<uint64_t>();
        base = source.at("address");
        // Disjoint rank halves and non-adjacent offsets inside each half.
        const auto spacing =
            ((contiguous ? batch_bytes : length) + line - 1) / line * line +
            line;
        auto available = (size / 2) / spacing;
        require(available >= w * n, "source too small");
        offsets.resize(std::min<uint64_t>(available, 1u << 20));
        for (size_t i = 0; i < offsets.size(); ++i)
            offsets[i] = base + rank * (size / 2) + i * spacing;
        std::mt19937_64 rng(seed + rank);
        std::shuffle(offsets.begin(), offsets.end(), rng);

        check(
            engine.openSegment(peer, source.at("endpoint").get<std::string>()));
        check(cudaSetDevice(rank));
        check(cudaMalloc(&target, w * n * stride));
        check(engine.registerLocalMemory(target, w * n * stride));
        slots.resize(w);
        for (size_t j = 0; j < w; ++j) configure(j, logical);
    }

    void configure(size_t j, size_t count) {
        auto& requests = slots[j].requests;
        requests.resize(count);
        for (size_t i = 0; i < count; ++i) {
            auto& r = requests[i];
            r.opcode = Request::READ;
            r.target_id = peer;
            r.source = target + j * n * stride + guard +
                       (contiguous ? length : stride) * i;
            r.length = length;
        }
    }

    void submit(Slot& slot) {
        const size_t count = slot.requests.size();
        for (size_t i = 0; i < count; ++i) {
            slot.requests[i].target_offset =
                offsets[index] + (contiguous ? i * length : 0);
            if (!contiguous || i + 1 == count)
                if (++index == offsets.size()) index = 0;
        }
        slot.submitted = monotonicNs();
        slot.batch = engine.allocateBatch(count);
        if (!slot.batch) throw std::runtime_error("allocateBatch failed");
        check(engine.submitTransfer(slot.batch, slot.requests));
    }

    void prepare(int value) {
        index = 0;
        check(cudaMemset(target, value, w * n * stride));
        check(cudaDeviceSynchronize());
    }

    // Check every byte in every final slot once drained, outside timing.
    void verify(int value) const {
        std::vector<uint8_t> actual(n * stride);
        for (size_t j = 0; j < w; ++j) {
            check(cudaMemcpy(actual.data(), target + j * n * stride,
                             actual.size(), cudaMemcpyDeviceToHost));
            const size_t used = contiguous ? 1 : slots[j].requests.size();
            for (size_t i = 0; i < n; ++i) {
                auto* p = actual.data() + i * stride;
                for (size_t b = 0; b < guard; ++b)
                    require(p[b] == value && p[stride - 1 - b] == value,
                            "guard mismatch");
                if (i >= used) continue;
                const auto word =
                    (slots[j].requests[i].target_offset - base) / 8;
                for (size_t b = 0; b < stride - 2 * guard; b += 8) {
                    auto expected = pattern(word + b / 8);
                    if (std::memcmp(
                            p + guard + b, &expected,
                            std::min<uint64_t>(8, stride - 2 * guard - b)))
                        throw std::runtime_error(
                            "bad payload in slot " + std::to_string(j) +
                            " read " + std::to_string(i) + " offset " +
                            std::to_string(b));
                }
            }
        }
    }

    uint64_t barrier(const std::string& phase) {
        writeJson(run / (phase + std::to_string(rank) + ".ready"),
                  {{"ns", monotonicNs()}});
        auto gate = run / (phase + ".json");
        const auto deadline = Clock::now() + 120s;
        while (!fs::exists(gate)) {
            require(Clock::now() < deadline, "reader barrier timed out");
            std::this_thread::sleep_for(1ms);
        }
        auto start = readJson(gate).at("ns").get<uint64_t>();
        require(monotonicNs() < start, "missed barrier");
        return start;
    }

    Results loop(uint64_t t0, uint64_t duration_ns, bool validate,
                 bool record) {
        Results r;
        r.t0 = t0;
        if (record) {
            r.latencies.reserve(1u << 20);
            r.bins.resize(duration_ns / 100000000 + 2);
        }
        r.before = snapshot(engine);
        const uint64_t stop = t0 + duration_ns;
        if (t0 > monotonicNs() + 2000000)
            std::this_thread::sleep_until(
                Clock::time_point(std::chrono::nanoseconds(t0 - 1000000)));
        auto cpu = cpuSeconds();
        while (monotonicNs() < t0) {
        }
        r.start = monotonicNs();
        for (auto& slot : slots) submit(slot);
        size_t live = w;
        while (live) {
            for (auto& slot : slots) {
                if (!slot.batch) continue;
                TransferStatus status{PENDING, 0};
                check(engine.progressBatch(slot.batch, status));
                ++r.calls;
                if (status.s == PENDING) {
                    if (!(r.calls % 1024) &&
                        monotonicNs() > slot.submitted + 15000000000ull)
                        throw std::runtime_error("batch timed out");
                    continue;
                }
                const auto completed = monotonicNs();
                if (status.s != COMPLETED ||
                    status.transferred_bytes != batch_bytes)
                    throw std::runtime_error(
                        "incomplete batch, status " + std::to_string(status.s) +
                        " bytes " + std::to_string(status.transferred_bytes));
                if (validate) {
                    for (size_t i = 0; i < logical; ++i) {
                        check(engine.getTransferStatus(slot.batch, i, status));
                        require(status.s == COMPLETED &&
                                    status.transferred_bytes == length,
                                "incorrect logical completion");
                    }
                }
                r.end = completed;
                if (record) {
                    r.latencies.push_back(completed - slot.submitted);
                    const auto bin = (completed - t0) / 100000000;
                    if (bin < r.bins.size()) ++r.bins[bin];
                }
                ++r.batches;
                check(engine.freeBatch(slot.batch));
                slot.batch = 0;
                if (monotonicNs() < stop)
                    submit(slot);
                else
                    --live;
            }
        }
        r.cpu = cpuSeconds() - cpu;
        r.bytes = r.batches * batch_bytes;
        r.after = snapshot(engine);
        return r;
    }

    // Keep the same engine, QPs and live transfers across workload changes.
    // Only the final boundary drains. The sampling loop runs on the submitter
    // and never changes the engine's split or its iteration depth.
    Results switching(uint64_t t0, Json& timeline,
                      std::vector<uint64_t>& submissions) {
        const auto& trace = plan.at("switch");
        const auto shapes =
            trace.at("pattern").get<std::vector<std::pair<size_t, size_t>>>();
        const size_t offset = rank ? trace.at("shift").get<size_t>() : 0;
        constexpr uint64_t tick = 100000000;
        const uint64_t step = trace.at("step_s").get<uint64_t>() * 10 * tick;
        const auto duration = plan.at("measure_ns").get<uint64_t>();
        require(!contiguous && shapes.size() == 6 && step &&
                    step <= 30 * 10 * tick && duration &&
                    duration % (step * shapes.size()) == 0,
                "invalid trace");
        for (const auto& [count, depth] : shapes)
            require(count && count <= n && depth && depth <= w, "bad step");
        Results r;
        r.t0 = t0;
        r.before = snapshot(engine);
        r.latencies.reserve(1u << 20);
        submissions.resize(shapes.size());
        uint64_t live = 0, issued = 0, next = tick;
        std::this_thread::sleep_until(
            Clock::time_point(std::chrono::nanoseconds(t0 - 1000000)));
        auto cpu = cpuSeconds();
        while (monotonicNs() < t0) {
        }
        r.start = monotonicNs();
        while (true) {
            const auto elapsed = monotonicNs() - t0;
            if (next < duration && elapsed >= next) {
                require(elapsed < next + tick, "missed trace sample");
                const auto s = engine.getRelayStats();
                timeline.push_back(
                    {elapsed, issued,
                     s.empty() ? 0
                               : s.front().planned_bytes -
                                     r.before.at("planned").get<uint64_t>(),
                     s.empty() ? 0
                               : s.front().admitted_bytes -
                                     r.before.at("admitted").get<uint64_t>(),
                     r.bytes});
                next += tick;
            }
            if (elapsed >= duration && !live) break;
            const auto phase = (elapsed / step + offset) % shapes.size();
            const auto [count, depth] = shapes[phase];
            for (size_t j = 0; j < w; ++j) {
                auto& slot = slots[j];
                if (slot.batch) {
                    TransferStatus status{PENDING, 0};
                    check(engine.progressBatch(slot.batch, status));
                    ++r.calls;
                    if (status.s == PENDING) {
                        if (!(r.calls % 1024))
                            require(
                                monotonicNs() < slot.submitted + 15000000000ull,
                                "trace batch timed out");
                        continue;
                    }
                    const uint64_t size = slot.requests.size() * length;
                    require(status.s == COMPLETED &&
                                status.transferred_bytes == size,
                            "incomplete trace batch");
                    r.end = monotonicNs();
                    r.latencies.push_back(r.end - slot.submitted);
                    ++r.batches;
                    r.bytes += size;
                    check(engine.freeBatch(slot.batch));
                    slot.batch = 0;
                    --live;
                }
                if (elapsed < duration && live < depth) {
                    if (slot.requests.size() != count) configure(j, count);
                    submit(slot);
                    ++live;
                    ++submissions[phase];
                    issued += count * length;
                }
            }
        }
        r.cpu = cpuSeconds() - cpu;
        r.after = snapshot(engine);
        require(next == duration && r.bytes == issued, "incomplete trace");
        const auto diff = [&](const char* key) -> uint64_t {
            return r.after.empty() ? 0
                                   : r.after.at(key).get<uint64_t>() -
                                         r.before.at(key).get<uint64_t>();
        };
        timeline.push_back(
            {r.end - t0, issued, diff("planned"), diff("admitted"), r.bytes});
        return r;
    }

    void runAll() {
        prepare(0x6d);
        auto initial = loop(monotonicNs(), 0, true, false);
        verify(0x6d);
        writeJson(run / ("preflight" + std::to_string(rank) + ".json"),
                  {{"before", initial.before},
                   {"after", initial.after},
                   {"bytes", initial.bytes},
                   {"batches", initial.batches},
                   {"topology", Json::parse(engine.getLocalTopologyString())}});
        auto warm = plan.at("warm_ns").get<uint64_t>();
        if (warm) loop(barrier("warm"), warm, false, false);
        prepare(0xb7);
        auto t0 = barrier("measure");
        Json timeline = Json::array();
        std::vector<uint64_t> submissions;
        auto r = plan.contains("switch")
                     ? switching(t0, timeline, submissions)
                     : loop(t0, plan.at("measure_ns"), false, true);
        writeJson(run / ("done" + std::to_string(rank) + ".ready"),
                  {{"ns", r.end}});
        verify(0xb7);
        std::sort(r.latencies.begin(), r.latencies.end());
        auto pct = [&](size_t p) {
            return r.latencies.at((r.latencies.size() * p + 99) / 100 - 1);
        };
        Json out = {
            {"rank", rank},      {"t0", r.t0},           {"start", r.start},
            {"end", r.end},      {"batches", r.batches}, {"bytes", r.bytes},
            {"polls", r.calls},  {"cpu_s", r.cpu},       {"before", r.before},
            {"after", r.after},  {"p50_ns", pct(50)},    {"p95_ns", pct(95)},
            {"p99_ns", pct(99)}, {"bins_100ms", r.bins}, {"verified", true}};
        if (!timeline.empty()) {
            out["trace"] = std::move(timeline);
            out["shape_batches"] = std::move(submissions);
            out.erase("bins_100ms");
        }
        check(engine.unregisterLocalMemory(target, w * n * stride));
        check(cudaFree(target));
        check(engine.closeSegment(peer));
        writeJson(run / ("rank" + std::to_string(rank) + ".json"), out);
    }
};

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 5 && std::string(argv[1]) == "holder") {
            holder(argv[2], argv[3], std::stoul(argv[4]));
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "read") {
            const int rank = std::stoi(argv[3]);
            require(rank == 0 || rank == 1, "rank must be 0 or 1");
            const fs::path dir(argv[2]);
            check(cudaSetDevice(rank));
            TransferEngine engine(
                (dir / ("config" + std::to_string(rank) + ".json")).string());
            require(engine.available(), "reader engine unavailable");
            Reader(rank, dir, readJson(argv[4]), engine).runAll();
            return 0;
        }
        throw std::runtime_error(
            "expected holder CONFIG DIR GiB or read DIR RANK SOURCE_JSON");
    } catch (const std::exception& e) {
        std::cerr << "bandwidth benchmark failed: " << e.what() << std::endl;
        return 1;
    }
}
