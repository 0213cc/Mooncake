// Copyright 2026 KVCache.AI
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cuda_runtime.h>
#include <tent/thirdparty/nlohmann/json.h>
#include <tent/transfer_engine.h>
#include <sys/mman.h>
#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace mooncake::tent;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
using namespace std::chrono_literals;

namespace {
constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t guard = 64;
constexpr uint64_t line = 4096;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void check(const Status& status) {
    if (!status.ok()) throw std::runtime_error(status.ToString());
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

uint64_t monotonicNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               Clock::now().time_since_epoch())
        .count();
}

Json readJson(const fs::path& path) {
    std::ifstream in(path);
    require(in.good(), "cannot read " + path.string());
    return Json::parse(in);
}

void writeJson(const fs::path& path, const Json& value) {
    const auto tmp = path.string() + ".tmp";
    std::ofstream file(tmp);
    file << value.dump() << '\n';
    file.close();
    require(file.good(), "cannot write " + tmp);
    fs::rename(tmp, path);
}

// A different, reproducible 64-bit word at every source offset. No pointer
// or process-dependent values enter the payload.
uint64_t pattern(uint64_t word) {
    word = (word + 0x9e3779b97f4a7c15ull) * 0xbf58476d1ce4e5b9ull;
    return (word ^ (word >> 31)) * 0x94d049bb133111ebull;
}

[[maybe_unused]] void holder(const std::string& config, const fs::path& dir,
                             unsigned gib) {
    require(gib >= 8 && gib <= 112 && gib % 2 == 0,
            "holder needs an even number of GiB in [8,112]");
    const auto size = gib * GiB;
    auto* data =
        static_cast<uint64_t*>(mmap(nullptr, size, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    require(data != MAP_FAILED, "holder mmap failed");
    std::vector<std::thread> init;
    for (size_t part = 0; part < 8; ++part)
        init.emplace_back([=] {
            for (size_t i = part * size / 64; i < (part + 1) * size / 64; ++i)
                data[i] = pattern(i);
        });
    for (auto& t : init) t.join();
    TransferEngine engine(config);
    require(engine.available(), "holder engine unavailable");
    check(engine.registerLocalMemory(data, size));
    writeJson(dir / "source.json",
              {{"endpoint", engine.getSegmentName()},
               {"address", reinterpret_cast<uint64_t>(data)},
               {"size", size}});
    writeJson(dir / "topology.json",
              Json::parse(engine.getLocalTopologyString()));
    auto end = Clock::now() + 20h;
    while (Clock::now() < end && !fs::exists(dir / "stop"))
        std::this_thread::sleep_for(200ms);
    check(engine.unregisterLocalMemory(data, size));
    require(munmap(data, size) == 0, "holder munmap failed");
    writeJson(dir / "stopped.json", {{"released", size}});
}

Json snapshot(TransferEngine& engine) {
    const auto stats = engine.getRelayStats();
    if (stats.empty()) return Json::object();
    require(stats.size() == 1, "expected a single relay rule");
    const auto& s = stats.front();
    return {{"workers", s.proxy_workers},
            {"depth", s.relay_depth},
            {"chunks", s.staging_chunks},
            {"metrics", s.relay_metrics},
            {"queued", s.queued_reads},
            {"active", s.active_reads},
            {"peak", s.peak_active_reads},
            {"groups", s.groups},
            {"eligible", s.eligible_bytes},
            {"planned", s.planned_bytes},
            {"admitted", s.admitted_bytes},
            {"completed", s.completed_bytes},
            {"failed", s.failed_bytes},
            {"limited", s.limited_groups},
            {"unavailable", s.unavailable_groups},
            {"feedback", s.feedback_samples},
            {"started", s.started_reads},
            {"wait_ns", s.queue_wait_ns},
            {"active_ns", s.active_ns},
            {"rdma_ns", s.first_hop_ns},
            {"nvlink_ns", s.second_hop_ns}};
}

struct Slot {
    std::vector<Request> requests;
    BatchID batch{0};
    uint64_t submitted{0};
};

struct Results {
    uint64_t t0{}, start{}, end{}, batches{}, bytes{}, calls{};
    std::vector<uint64_t> latencies;
    std::vector<uint64_t> bins;
    double cpu{};
    Json before, after;
};

double cpuSeconds() {
    rusage r{};
    getrusage(RUSAGE_SELF, &r);
    auto seconds = [](timeval t) { return t.tv_sec + 1e-6 * t.tv_usec; };
    return seconds(r.ru_utime) + seconds(r.ru_stime);
}

}  // namespace
