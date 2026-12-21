// Copyright 2026 KVCache.AI
// SPDX-License-Identifier: Apache-2.0
//
// Diagnostic companion to bandwidth_bench. Every flow has W independent slots
// in a single process. Keep this loop separate from the measured ratio scan.
#include "bandwidth_io.h"

namespace {
constexpr uint64_t chunk = 4 << 20;

struct Piece {
    Request request{};
    BatchID batch{};
};

struct Window {
    std::vector<Request> requests;
    std::vector<Piece> pieces;
    uint64_t submitted{};
    BatchID batch{};
    size_t next{}, live{};
    uint8_t* dst{};
    uint8_t* src{};
};

struct Flow {
    std::string name;
    TransferEngine& engine;
    uint64_t count, length, stride, bytes, size, base;
    int device;
    uint8_t* target{};
    uint8_t* local{};
    std::vector<Window> slots;
    std::vector<uint64_t> offsets;
    size_t cursor{};
    Results result;
    uint64_t inflight{};

    Flow(TransferEngine& te, const Json& plan, const Json& source,
         SegmentID peer, const std::string& path, int rank, size_t flow,
         size_t flows)
        : name(path),
          engine(te),
          count(plan.at("n")),
          length(plan.at("length")),
          stride(length + 2 * guard),
          bytes(count * length),
          size(count * stride * plan.at("w").get<uint64_t>()),
          base(source.at("address")),
          device(rank + (path == "L" ? 2 : 0)) {
        size_t depth = plan.at("w");
        require(depth && depth <= 128 && count && count <= 128 && length &&
                    length <= GiB && bytes <= GiB && size <= 4 * GiB,
                "invalid diagnostic shape");
        check(cudaSetDevice(device));
        check(cudaMalloc(&target, size));
        check(engine.registerLocalMemory(target, size));
        if (path == "V") {
            require(count == 1 && flows == 1,
                    "V requires a single contiguous transfer");
            check(cudaSetDevice(rank + 2));
            check(cudaMalloc(&local, depth * length));
            std::vector<uint64_t> input((depth * length + 7) / 8);
            for (size_t i = 0; i < input.size(); i++) input[i] = pattern(i);
            check(cudaMemcpy(local, input.data(), depth * length,
                             cudaMemcpyHostToDevice));
            check(engine.registerLocalMemory(local, depth * length));
            check(cudaSetDevice(device));
        } else {
            const uint64_t half = source.at("size").get<uint64_t>() / 2;
            const auto spacing = (length + line - 1) / line * line + line;
            const auto available = half / spacing / flows;
            require(available >= depth * count, "insufficient source memory");
            offsets.resize(std::min<uint64_t>(available, 1u << 20));
            for (size_t i = 0; i < offsets.size(); ++i)
                offsets[i] = base + rank * half + (flow + i * flows) * spacing;
            std::mt19937_64 rng(plan.at("seed").get<uint64_t>() + rank);
            std::shuffle(offsets.begin(), offsets.end(), rng);
        }
        slots.resize(depth);
        for (size_t j = 0; j < depth; ++j) {
            auto& slot = slots[j];
            slot.dst = target + j * count * stride;
            if (local) {
                slot.src = local + j * length;
                slot.pieces.resize(2);
            } else {
                slot.requests.resize(count);
                for (size_t i = 0; i < count; ++i) {
                    auto& r = slot.requests[i];
                    r.opcode = Request::READ;
                    r.target_id = peer;
                    r.source = slot.dst + i * stride + guard;
                    r.length = length;
                    r.policy_name = path;
                }
            }
        }
    }

    void reset(int value) {
        check(cudaSetDevice(device));
        check(cudaMemset(target, value, size));
        check(cudaDeviceSynchronize());
        result = Results{};
        result.latencies.reserve(1u << 20);
        cursor = 0;
        inflight = 0;
    }

    void verify(int value) {
        check(cudaSetDevice(device));
        std::vector<uint8_t> actual(count * stride);
        for (size_t j = 0; j < slots.size(); ++j) {
            auto& s = slots[j];
            check(cudaMemcpy(actual.data(), s.dst, actual.size(),
                             cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < count; ++i) {
                auto* p = actual.data() + i * stride;
                for (size_t b = 0; b < guard; ++b)
                    require(p[b] == value && p[stride - b - 1] == value,
                            "diagnostic guard");
                auto word =
                    (local ? j * length : s.requests[i].target_offset - base) /
                    8;
                for (size_t b = 0; b < length; b += 8) {
                    auto expected = pattern(word + b / 8);
                    if (std::memcmp(p + guard + b, &expected,
                                    std::min<uint64_t>(8, length - b)))
                        throw std::runtime_error("diagnostic data " + name);
                }
            }
        }
    }

    void close() {
        check(cudaSetDevice(device));
        check(engine.unregisterLocalMemory(target, size));
        check(cudaFree(target));
        if (local) {
            check(cudaSetDevice(device + 2));
            check(engine.unregisterLocalMemory(local, slots.size() * length));
            check(cudaFree(local));
        }
    }

    void fill(Window& s, Piece& part) {
        if (s.next == length) return;
        auto& r = part.request;
        r.opcode = Request::READ;
        r.source = s.dst + guard + s.next;
        r.target_id = LOCAL_SEGMENT_ID;
        r.target_offset = reinterpret_cast<uint64_t>(s.src + s.next);
        r.length = std::min<uint64_t>(length - s.next, chunk);
        r.policy_name = name;
        part.batch = engine.allocateBatch(1);
        if (!part.batch) throw std::runtime_error("allocate NVLink batch");
        check(engine.submitTransfer(part.batch, {r}));
        s.next += r.length;
        ++s.live;
    }

    void submit(Window& s) {
        s.submitted = monotonicNs();
        if (local) {
            s.next = 0;
            for (auto& part : s.pieces) fill(s, part);
        } else {
            for (auto& request : s.requests) {
                request.target_offset = offsets[cursor];
                if (++cursor == offsets.size()) cursor = 0;
            }
            s.batch = engine.allocateBatch(count);
            if (!s.batch) throw std::runtime_error("allocate remote batch");
            check(engine.submitTransfer(s.batch, s.requests));
        }
        ++inflight;
    }

    bool done(BatchID& batch, uint64_t expected) {
        TransferStatus status{PENDING, 0};
        check(engine.progressBatch(batch, status));
        ++result.calls;
        if (status.s == PENDING) return false;
        if (status.s != COMPLETED || status.transferred_bytes != expected)
            throw std::runtime_error("invalid completion " + name);
        check(engine.freeBatch(batch));
        batch = 0;
        return true;
    }

    void progress(Window& s, uint64_t stop) {
        if (!s.live && !s.batch) return;
        if (!(result.calls % 1024) &&
            monotonicNs() > s.submitted + 15000000000ull)
            throw std::runtime_error("diagnostic timeout");
        if (local) {
            for (auto& part : s.pieces)
                if (part.batch && done(part.batch, part.request.length)) {
                    --s.live;
                    fill(s, part);
                }
            if (s.live) return;
        } else if (!done(s.batch, bytes))
            return;
        result.end = monotonicNs();
        result.latencies.push_back(result.end - s.submitted);
        ++result.batches;
        result.bytes += bytes;
        --inflight;
        if (monotonicNs() < stop) submit(s);
    }
};

uint64_t gate(const fs::path& dir, const std::string& phase, int rank) {
    writeJson(dir / (phase + std::to_string(rank) + ".ready"),
              {{"ns", monotonicNs()}});
    const auto deadline = Clock::now() + 120s;
    auto path = dir / (phase + ".json");
    while (!fs::exists(path)) {
        require(Clock::now() < deadline, "diagnostic gate timeout");
        std::this_thread::sleep_for(1ms);
    }
    auto ns = readJson(path).at("ns").get<uint64_t>();
    require(monotonicNs() < ns, "late diagnostic gate");
    return ns;
}

void run(int rank, const fs::path& dir, const Json& source) {
    check(cudaSetDevice(rank));
    auto id = std::to_string(rank);
    auto plan = readJson(dir / "plan.json");
    TransferEngine engine((dir / ("config" + id + ".json")).string());
    require(engine.available(), "diagnostic engine unavailable");
    auto paths = plan.at("flows").get<std::vector<std::string>>();
    require(!paths.empty() && paths.size() <= 2, "invalid number of flows");
    SegmentID peer = LOCAL_SEGMENT_ID;
    if (paths.front() != "V")
        check(
            engine.openSegment(peer, source.at("endpoint").get<std::string>()));
    std::vector<Flow> flows;
    flows.reserve(paths.size());
    for (size_t i = 0; i < paths.size(); ++i)
        flows.emplace_back(engine, plan, source, peer, paths[i], rank, i,
                           paths.size());

    auto loop = [&](const std::string& phase, uint64_t duration, int value) {
        for (auto& f : flows) f.reset(value);
        check(cudaSetDevice(rank));
        auto before = snapshot(engine);
        auto t0 = phase.empty() ? monotonicNs() : gate(dir, phase, rank);
        if (t0 > monotonicNs() + 2000000)
            std::this_thread::sleep_until(
                Clock::time_point(std::chrono::nanoseconds(t0 - 1000000)));
        double cpu = cpuSeconds();
        while (monotonicNs() < t0) {
        }
        auto start = monotonicNs();
        size_t w = flows.front().slots.size();
        for (size_t i = 0; i < w; ++i)
            for (auto& f : flows) f.submit(f.slots[i]);
        bool live = true;
        while (live) {
            live = false;
            for (size_t i = 0; i < w; ++i)
                for (auto& f : flows) {
                    f.progress(f.slots[i], t0 + duration);
                    live |= f.inflight != 0;
                }
        }
        cpu = cpuSeconds() - cpu;
        auto after = snapshot(engine);
        uint64_t bytes = 0, batches = 0, end = 0, calls = 0;
        std::vector<uint64_t> all;
        Json info = Json::array();
        for (auto& f : flows) {
            auto& r = f.result;
            end = std::max(end, r.end);
            bytes += r.bytes;
            batches += r.batches;
            calls += r.calls;
            info.push_back({{"path", f.name},
                            {"bytes", r.bytes},
                            {"batches", r.batches},
                            {"end", r.end}});
            all.insert(all.end(), r.latencies.begin(), r.latencies.end());
        }
        if (phase == "measure")
            writeJson(dir / ("done" + id + ".ready"), {{"ns", end}});
        if (phase != "warm")
            for (auto& f : flows) f.verify(value);
        std::sort(all.begin(), all.end());
        auto pct = [&](size_t p) {
            return all.at((all.size() * p + 99) / 100 - 1);
        };
        return Json{{"rank", rank},       {"t0", t0},
                    {"start", start},     {"end", end},
                    {"cpu_s", cpu},       {"bytes", bytes},
                    {"batches", batches}, {"polls", calls},
                    {"flows", info},      {"before", before},
                    {"after", after},     {"verified", phase != "warm"},
                    {"p50_ns", pct(50)},  {"p95_ns", pct(95)},
                    {"p99_ns", pct(99)}};
    };
    writeJson(dir / ("preflight" + id + ".json"), loop("", 0, 0x6d));
    if (plan.at("warm_ns") != 0) loop("warm", plan.at("warm_ns"), 0x43);
    auto result = loop("measure", plan.at("measure_ns"), 0xb7);
    for (auto& f : flows) f.close();
    if (peer != LOCAL_SEGMENT_ID) check(engine.closeSegment(peer));
    writeJson(dir / ("rank" + id + ".json"), result);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 5 && std::string(argv[1]) == "read",
                "expected read DIR RANK SOURCE_JSON");
        int rank = std::stoi(argv[3]);
        require(rank == 0 || rank == 1, "invalid rank");
        run(rank, argv[2], readJson(argv[4]));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "diagnostic failed: " << e.what() << '\n';
        return 1;
    }
}
