#include <cuda_runtime.h>
#include <tent/thirdparty/nlohmann/json.h>
#include <tent/transfer_engine.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace mooncake::tent;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

void check(const Status& status) {
    if (!status.ok()) throw std::runtime_error(status.ToString());
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct Lane {
    size_t size;
    uint64_t address;
    void* buffer = nullptr;
    std::string direct;
};

void readOnce(TransferEngine& engine, SegmentID peer, const Lane& lane,
              const std::string& policy) {
    Request request{};
    request.opcode = Request::READ;
    request.source = static_cast<uint8_t*>(lane.buffer) + 64;
    request.target_id = peer;
    request.target_offset = lane.address;
    request.length = lane.size;
    request.policy_name = policy;
    auto batch = engine.allocateBatch(1);
    if (!batch) throw std::runtime_error("allocateBatch failed");
    check(engine.submitTransfer(batch, {request}));
    TransferStatus status{};
    auto deadline = Clock::now() + std::chrono::seconds(10);
    do {
        check(engine.progressBatch(batch, status));
        if (Clock::now() >= deadline)
            throw std::runtime_error("read timed out");
    } while (status.s == PENDING);
    if (status.s != COMPLETED || status.transferred_bytes != lane.size)
        throw std::runtime_error("incomplete read");
    check(engine.freeBatch(batch));
}

void verify(const Lane& lane) {
    std::vector<uint8_t> data(lane.size + 128);
    check(cudaMemcpy(data.data(), lane.buffer, data.size(),
                     cudaMemcpyDeviceToHost));
    for (size_t offset = 0; offset < data.size(); ++offset) {
        int expected = offset < 64 || offset >= lane.size + 64
                           ? 0xbf
                           : (((offset - 64) % 251) * 37 + lane.size) % 251;
        if (data[offset] != expected)
            throw std::runtime_error("GPU0 payload or guard mismatch");
    }
}

struct Samples {
    uint64_t bytes = 0, relayed = 0, operations = 0, sampled = 0;
    std::array<uint64_t, 1024> histogram{};
};

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) return 2;
    try {
        Json objects;
        std::ifstream(argv[1]) >> objects;
        std::string profile = argv[2];
        int requested = std::stoi(argv[3]);
        double seconds = std::stod(argv[4]);
        std::string stop = argv[5];
        const bool prime_relay = argc == 7;
        if (prime_relay &&
            (std::string(argv[6]) != "prime-relay" || requested != 0))
            return 2;
        if ((profile != "burst" && profile != "paced") || requested < 0 ||
            requested > 100 || seconds <= 0)
            return 2;
        TransferEngine engine;
        if (!engine.available()) throw std::runtime_error("TENT unavailable");
        SegmentID peer;
        check(engine.openSegment(
            peer, objects.at(0).at("endpoint").get<std::string>()));
        check(cudaSetDevice(0));
        std::array<Lane, 4> lanes{};
        for (size_t index = 0; index < lanes.size(); ++index) {
            auto& lane = lanes[index];
            auto& object = objects.at(index % 2);
            lane.size = object.at("size").get<size_t>();
            lane.address = object.at("address").get<uint64_t>();
            lane.direct = index % 2 ? "direct5" : "direct4";
            check(cudaMalloc(&lane.buffer, lane.size + 128));
            check(cudaMemset(lane.buffer, 0xbf, lane.size + 128));
            check(cudaDeviceSynchronize());
            check(engine.registerLocalMemory(lane.buffer, lane.size + 128));
            readOnce(engine, peer, lane,
                     (requested || prime_relay) && index % 2 ? "relay5"
                                                             : lane.direct);
            verify(lane);
        }
        std::atomic<bool> running{true};
        std::atomic<int> ready{0};
        std::array<Samples, 4> samples{};
        std::vector<std::thread> workers;
        std::atomic<uint64_t> tick_bytes{0}, tick_relayed{0};
        const auto start = Clock::now() + std::chrono::milliseconds(100);
        const auto end = start + std::chrono::duration_cast<Clock::duration>(
                                     std::chrono::duration<double>(seconds));
        for (size_t index = 0; index < lanes.size(); ++index) {
            workers.emplace_back([&, index] {
                check(cudaSetDevice(0));
                auto& lane = lanes[index];
                auto& sample = samples[index];
                int credit = index == 3 ? 50 : 0;
                auto release = start;
                ++ready;
                std::this_thread::sleep_until(start);
                while (running.load(std::memory_order_relaxed) &&
                       Clock::now() < end) {
                    if (profile == "paced") {
                        std::this_thread::sleep_until(release);
                        if (Clock::now() >= end) break;
                        auto service = static_cast<int64_t>(1e9 * lane.size /
                                                            (1ULL << 30));
                        release = std::max(release, Clock::now()) +
                                  std::chrono::nanoseconds(service);
                    }
                    bool relay = false;
                    if (index % 2) {
                        credit += requested;
                        if (credit >= 100) {
                            credit -= 100;
                            relay = true;
                        }
                    }
                    auto before = Clock::now();
                    readOnce(engine, peer, lane,
                             relay ? "relay5" : lane.direct);
                    auto latency =
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            Clock::now() - before)
                            .count();
                    ++sample.operations;
                    if ((sample.operations & 7) == 1) {
                        ++sample.histogram[std::min<size_t>(1023, latency / 4)];
                        ++sample.sampled;
                    }
                    sample.bytes += lane.size;
                    tick_bytes.fetch_add(lane.size, std::memory_order_relaxed);
                    if (relay) {
                        sample.relayed += lane.size;
                        tick_relayed.fetch_add(lane.size,
                                               std::memory_order_relaxed);
                    }
                }
            });
        }
        while (ready.load() != 4) std::this_thread::yield();
        std::this_thread::sleep_until(start);
        std::cout << "BEGIN "
                  << std::chrono::duration<double>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count()
                  << std::endl;
        Json trace = Json::array();
        while (Clock::now() < end && !std::ifstream(stop).good()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            std::vector<NicLoadStats> stats;
            check(engine.getNicLoadStats(stats));
            Json backlog = Json::object();
            for (const auto& nic : stats)
                backlog[nic.device_name] = nic.inflight_bytes;
            trace.push_back(
                {{"s",
                  std::chrono::duration<double>(Clock::now() - start).count()},
                 {"bytes", tick_bytes.load()},
                 {"relay_bytes", tick_relayed.load()},
                 {"inflight", backlog}});
        }
        running = false;
        for (auto& worker : workers) worker.join();
        auto elapsed =
            std::chrono::duration<double>(std::min(Clock::now(), end) - start)
                .count();
        std::cout << "END" << std::endl;
        Json output = {{"seconds", elapsed},
                       {"profile", profile},
                       {"fraction", requested},
                       {"trace", trace},
                       {"lanes", Json::array()}};
        for (size_t index = 0; index < lanes.size(); ++index) {
            auto& lane = lanes[index];
            verify(lane);
            auto& sample = samples[index];
            output["lanes"].push_back({{"bytes", sample.bytes},
                                       {"relay_bytes", sample.relayed},
                                       {"ops", sample.operations},
                                       {"samples", sample.sampled},
                                       {"hist_us4", sample.histogram}});
            check(engine.unregisterLocalMemory(lane.buffer));
            check(cudaFree(lane.buffer));
        }
        check(engine.closeSegment(peer));
        std::cout << output.dump() << std::endl;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
