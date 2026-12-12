// Actual bare-metal filesystem with sparse RAM sectors; no host device I/O.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>

using Sector = std::array<unsigned char, 512>;
static std::unordered_map<uint32_t, Sector> medium;
static uint32_t physicalSectors = 0;
static size_t probes = 0, reads = 0, writes = 0, syncs = 0;
static uint32_t highestWrite = 0;
static std::string messages;

extern "C" void *bm_alloc(size_t bytes) { return std::malloc(bytes ? bytes : 1); }
extern "C" void bm_print(const char *text) { messages += text; }
extern "C" uint32_t bm_disk_sectors() {
    ++probes;
    return physicalSectors;
}
extern "C" bool bm_disk_sector(uint32_t lba, void *bytes, bool write) {
    assert(lba < physicalSectors);
    if (write) {
        ++writes;
        if (lba > highestWrite)
            highestWrite = lba;
        std::memcpy(medium[lba].data(), bytes, 512);
    } else {
        ++reads;
        auto found = medium.find(lba);
        if (found == medium.end())
            std::memset(bytes, 0, 512);
        else
            std::memcpy(bytes, found->second.data(), 512);
    }
    return true;
}
extern "C" bool bm_disk_sync() {
    ++syncs;
    return true;
}

#define BM_FS_PORTABLE_DISK 1
#define BM_DISK_LABEL "test RAM disk"
#define BM_APPLICATION_PATH "/mimir/mimir"
#include "../../examples/arcade/baremetal/runtime/fs.cpp"

static void coldBoot() {
    // Keep only the external medium across simulated boots.
    bm_fs_initialize();
    diskSectors = slotSectors = diskGeneration = 0;
    activeSlot = 1;
    diskPresent = volatileOnly = false;
    probes = reads = writes = syncs = 0;
    highestWrite = 0;
    messages.clear();
    bm_fs_mount_disk();
}

static long call(long number, long a = 0, long b = 0, long c = 0, long d = 0) {
    return bm_fs_call(number, a, b, c, d, 0, 0);
}

static void writeFixture(const char *text) {
    const long fd = call(2, (long)"/arcade/profile.bin", 64 | 2 | 512, 0644);
    assert(fd >= 3);
    const size_t size = std::strlen(text);
    assert(call(1, fd, (long)text, size) == long(size));
    assert(call(3, fd) == 0);
}

static std::string readFixture() {
    const long fd = call(2, (long)"/arcade/profile.bin", 0);
    assert(fd >= 3);
    char content[128]{};
    long count = call(0, fd, (long)content, sizeof(content));
    assert(count >= 0);
    assert(call(3, fd) == 0);
    return std::string(content, size_t(count));
}

static void initializeMarker(uint32_t capacity) {
    Sector marker{};
    const char magic[24] = "MIMIR_ARCADE_VOLUME_V1";
    const uint32_t version = 1;
    std::memcpy(marker.data(), magic, sizeof(magic));
    std::memcpy(marker.data() + 24, &version, 4);
    std::memcpy(marker.data() + 28, &capacity, 4);
    medium[SnapshotBaseLba - 1] = marker;
}

int main() {
    const uint32_t imageCapacity = SnapshotBaseLba + 8192;
    physicalSectors = imageCapacity;
    initializeMarker(imageCapacity);
    coldBoot();
#if !BM_ENABLE_DISK
    assert(bm_fs_volatile());
    assert(!diskPresent && diskSectors == 0);
    assert(probes == 0 && reads == 0 && writes == 0 && syncs == 0);
    writeFixture("RAM-only configuration");
    assert(bm_fs_flush() == 0);
    assert(readFixture() == "RAM-only configuration");
    assert(probes == 0 && reads == 0 && writes == 0 && syncs == 0);
    std::puts("MIMIR_DISK_PROFILE_DISABLED_OK no_probe no_read no_write volatile_save");
#else
    assert(diskPresent && !bm_fs_volatile());
    assert(diskSectors == imageCapacity);
    const uint32_t originalSlotSize = slotSectors;
    assert(originalSlotSize == 4096);
    assert(probes == 1 && writes == 0);
    writeFixture("first generation");
    assert(bm_fs_flush() == 0);
    assert(activeSlot == 0 && diskGeneration == 1);
    writeFixture("second generation: latest checkpoint");
    assert(bm_fs_flush() == 0);
    assert(activeSlot == 1 && diskGeneration == 2);

    // Cloning onto a bigger disk must retain the original second-slot offset.
    physicalSectors = imageCapacity + 100000;
    Sector sentinel{};
    sentinel.fill(0x6d);
    medium[imageCapacity] = sentinel;
    coldBoot();
    assert(diskPresent && diskSectors == imageCapacity);
    assert(slotSectors == originalSlotSize);
    assert(activeSlot == 1 && diskGeneration == 2);
    assert(readFixture() == "second generation: latest checkpoint");
    assert(messages.find("restored persistent checkpoint volume") != std::string::npos);
    assert(writes == 0);
    Sector boundary{};
    const size_t previousReads = reads;
    assert(!sector(imageCapacity, boundary.data(), false));
    assert(reads == previousReads); // Rejected before calling the driver.
    writeFixture("third generation after cloning onto a larger disk");
    assert(bm_fs_flush() == 0);
    assert(highestWrite < imageCapacity);
    assert(medium[imageCapacity] == sentinel);
    coldBoot();
    assert(diskPresent && diskSectors == imageCapacity);
    assert(readFixture() == "third generation after cloning onto a larger disk");
    assert(diskGeneration == 3 && activeSlot == 0);
    std::puts("MIMIR_DISK_PROFILE_CLONE_OK original_slots latest_restart marker_capacity_bounds");

    // A blank, unrelated medium is never formatted or authorized for writes.
    medium.clear();
    coldBoot();
    assert(!diskPresent && !bm_fs_volatile());
    assert(messages.find("unknown test RAM disk disk") != std::string::npos);
    writeFixture("must remain in RAM");
    assert(bm_fs_flush() == -19);
    assert(writes == 0 && syncs == 0 && medium.empty());

    initializeMarker(physicalSectors + 1);
    coldBoot();
    assert(!diskPresent && !bm_fs_volatile());
    writeFixture("invalid capacity");
    assert(bm_fs_flush() == -19);
    assert(writes == 0 && syncs == 0);
    std::puts("MIMIR_DISK_PROFILE_UNKNOWN_OK no_format no_write oversized_marker_refused");
#endif
}
