// Host-only check of the actual freestanding filesystem implementation.
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static size_t allocated = 0;
extern "C" void *bm_alloc(size_t bytes) {
    allocated += bytes;
    return std::malloc(bytes ? bytes : 1);
}
extern "C" void bm_print(const char *message) { std::fputs(message, stderr); }
#include "../runtime/fs.cpp"

static long invoke(long number, long a = 0, long b = 0, long c = 0, long d = 0) {
    return bm_fs_call(number, a, b, c, d, 0, 0);
}

int main() {
    bm_fs_initialize();
    char data[65536];
    std::memset(data, 83, sizeof(data));
    size_t warmed = 0;
    for (int generation = 0; generation < 10000; ++generation) {
        const long fd = invoke(2, (long)"/tmp/checkpoint.writing", 64 | 2, 0644);
        assert(fd >= 3);
        assert(invoke(1, fd, (long)data, sizeof(data)) == sizeof(data));
        assert(invoke(82, (long)"/tmp/checkpoint.writing", (long)"/tmp/checkpoint.bin") == 0);
        assert(invoke(3, fd) == 0);
        assert(invoke(87, (long)"/tmp/checkpoint.bin") == 0);
        if (generation == 3)
            warmed = allocated;
    }
    assert(allocated == warmed);

    // Directory cookies must stay stable while remove_all deletes earlier
    // entries between getdents64 batches. Live-entry ordinals skip children.
    assert(invoke(83, (long)"/tmp/many", 0755) == 0);
    for (int i = 0; i < 100; ++i) {
        char path[64];
        std::snprintf(path, sizeof(path), "/tmp/many/file%d", i);
        const long child = invoke(2, (long)path, 64 | 2, 0644);
        assert(child >= 3);
        assert(invoke(3, child) == 0);
    }
    const long dir = invoke(2, (long)"/tmp/many", 65536);
    size_t removed = 0;
    for (;;) {
        char entries[80];
        const long count = invoke(217, dir, (long)entries, sizeof(entries));
        assert(count >= 0);
        if (!count)
            break;
        for (long position = 0; position < count;) {
            uint16_t record = 0;
            std::memcpy(&record, entries + position + 16, 2);
            const char *name = entries + position + 19;
            if (std::strcmp(name, ".") && std::strcmp(name, "..")) {
                assert(invoke(263, dir, (long)name, 0) == 0);
                ++removed;
            }
            assert(record > 0);
            position += record;
        }
    }
    assert(removed == 100);
    assert(invoke(3, dir) == 0);
    assert(invoke(84, (long)"/tmp/many") == 0);

    // An unlinked open file retains its bytes until the last descriptor closes.
    const long fd = invoke(2, (long)"/tmp/unlinked", 64 | 2, 0644);
    assert(invoke(1, fd, (long)data, 100) == 100);
    assert(invoke(87, (long)"/tmp/unlinked") == 0);
    char received[100];
    assert(invoke(8, fd, 0, 0) == 0);
    assert(invoke(0, fd, (long)received, 100) == 100);
    assert(std::memcmp(data, received, 100) == 0);
    // A successful fsync must never claim persistence without a storage device.
    assert(invoke(74, fd) == 0); // /tmp is a nonpersistent tmpfs.
    assert(invoke(3, fd) == 0);
    const long large = invoke(2, (long)"/arcade/large", 64 | 2, 0644);
    assert(invoke(1, large, (long)data, sizeof(data)) == sizeof(data));
    assert(invoke(74, large) == -19);
    diskPresent = true;
    slotSectors = 2; // Payload can fit only 512 bytes, so no ATA I/O is attempted.
    assert(invoke(74, large) == -28);
    assert(dirty); // Failed durability keeps the pending state available to retry.
    // A failed durable latest.json publication restores both old marker and
    // candidate path in RAM, while leaving the previous on-disk generation.
    bm_fs_seed("/arcade/latest.json", "previous", 8);
    bm_fs_seed("/arcade/ready.writing", "candidate", 9);
    assert(invoke(82, (long)"/arcade/ready.writing", (long)"/arcade/latest.json") == -28);
    long previous = invoke(2, (long)"/arcade/latest.json", 0);
    char marker[16]{};
    assert(invoke(0, previous, (long)marker, sizeof(marker)) == 8);
    assert(std::memcmp(marker, "previous", 8) == 0);
    assert(invoke(3, previous) == 0);
    previous = invoke(2, (long)"/arcade/ready.writing", 0);
    assert(invoke(0, previous, (long)marker, sizeof(marker)) == 9);
    assert(std::memcmp(marker, "candidate", 9) == 0);
    assert(invoke(3, previous) == 0);
    diskPresent = false;
    // A genuinely absent disk is an explicit volatile filesystem. Checkpoint
    // publication remains usable in RAM; an unknown attached disk stays refused.
    volatileOnly = true;
    assert(bm_fs_volatile());
    assert(bm_fs_flush() == 0);
    const long temporary = invoke(2, (long)"/arcade/ram.writing", 64 | 2, 0644);
    assert(temporary >= 3);
    assert(invoke(1, temporary, (long)"ram-only", 8) == 8);
    assert(invoke(3, temporary) == 0);
    assert(invoke(82, (long)"/arcade/ram.writing", (long)"/arcade/latest.json") == 0);
    volatileOnly = false;
    assert(bm_fs_flush() == -19);
    assert(invoke(82, (long)"/arcade/ready.writing", (long)"/arcade/latest.json") == -19);
    assert(invoke(3, large) == 0);
    std::printf(
        "BAREMETAL_FS_MEMORY_OK 10000_generations allocated=%zu unlink_open_file_readable fsync_errors\n",
        allocated);
}
