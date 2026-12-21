#include "tent/common/relay_rail.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <new>

namespace mooncake::tent {
namespace {

constexpr size_t kRails = 64;
struct RailMap {
    uint64_t version{0};
    char names[kRails][64]{};
    RelayRail rails[kRails];
};
static_assert(std::atomic<uint64_t>::is_always_lock_free);

struct File {
    int fd;
    ~File() {
        if (fd < 0) return;
        // On Linux the mapping keeps the open file description alive
        // after close(). Only serialize initialization, never the entire
        // lifetime of the shared counters or a second rank can deadlock.
        flock(fd, LOCK_UN);
        close(fd);
    }
};

}  // namespace

std::shared_ptr<RelayRail> mapRelayRails(
    const std::string& path, const std::vector<std::string>& names) {
    if (path.empty() || names.empty() || names.size() > kRails) return {};
    char expected[kRails][64]{};
    for (size_t i = 0; i < names.size(); ++i) {
        if (names[i].size() >= sizeof(expected[i])) return {};
        std::memcpy(expected[i], names[i].data(), names[i].size());
    }
    File file{
        open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600)};
    if (file.fd < 0 || flock(file.fd, LOCK_EX)) return {};
    struct stat st{};
    if (fstat(file.fd, &st) || !S_ISREG(st.st_mode) || st.st_nlink != 1 ||
        st.st_uid != geteuid() || (st.st_mode & 0077))
        return {};
    if (st.st_size == 0) {
        if (ftruncate(file.fd, sizeof(RailMap))) return {};
    } else if (st.st_size != sizeof(RailMap)) {
        return {};
    }
    void* addr = mmap(nullptr, sizeof(RailMap), PROT_READ | PROT_WRITE,
                      MAP_SHARED, file.fd, 0);
    if (addr == MAP_FAILED) return {};
    auto map = std::shared_ptr<RailMap>(
        static_cast<RailMap*>(addr),
        [](RailMap* data) { munmap(data, sizeof(RailMap)); });
    constexpr uint64_t version = 0x54454e54524c5901ULL;
    if (st.st_size == 0) {
        new (addr) RailMap{};
        std::memcpy(map->names, expected, sizeof(expected));
        map->version = version;
    } else if (map->version != version ||
               std::memcmp(map->names, expected, sizeof(expected))) {
        return {};
    }
    return std::shared_ptr<RelayRail>(map, map->rails);
}

}  // namespace mooncake::tent
