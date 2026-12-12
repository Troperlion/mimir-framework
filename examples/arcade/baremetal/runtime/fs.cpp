// A small Linux x86_64 filesystem ABI for the Arcade bare-metal runtime.
// This code has no libc, allocator, threads or host filesystem dependency.
#include <stdint.h>
#include <stddef.h>
#ifndef BM_ENABLE_DISK
#define BM_ENABLE_DISK 1
#endif
#ifndef BM_APPLICATION_PATH
#define BM_APPLICATION_PATH "/arcade/mimir_arcade"
#endif

extern "C" void *bm_alloc(size_t);
extern "C" void bm_print(const char *);
extern "C" long bm_fs_flush();
#ifdef BM_FS_PORTABLE_DISK
extern "C" uint32_t bm_disk_sectors();
extern "C" bool bm_disk_sector(uint32_t, void *, bool);
extern "C" bool bm_disk_sync();
#ifndef BM_DISK_LABEL
#if defined(BM_BOARD_RPI3) || defined(BM_BOARD_RPI4)
#define BM_DISK_LABEL "SDHCI"
#else
#define BM_DISK_LABEL "virtio-mmio"
#endif
#endif
#else
#ifndef BM_DISK_LABEL
#define BM_DISK_LABEL "IDE"
#endif
#endif

namespace {
constexpr size_t MaxNodes = 8192, MaxFds = 512, PathMax = 1024;
constexpr long ENoEnt = -2, EBadF = -9, EAccess = -13, EExist = -17, ENotDir = -20, EIsDir = -21,
               EInvalid = -22, ENoSpace = -28, ERange = -34, ENameTooLong = -36, ENotEmpty = -39,
               ENoSys = -38;
struct Node {
    char *path;
    unsigned char *data;
    size_t size, capacity;
    uint32_t mode, refs;
    bool live;
};
struct Descriptor {
    int node;
    uint32_t flags;
    uint64_t position;
    bool live;
};
Node nodes[MaxNodes];
Descriptor descriptors[MaxFds];
char currentDirectory[PathMax] = "/";
uint64_t randomState = 0xbadc0ffee1234567ULL;
// A private reusable arena over the runtime's physical allocator. Filesystem
// allocations are reclaimed on overwrite, rename and unlink; sorted free
// blocks coalesce so repeated checkpoint generations do not consume the heap.
struct alignas(16) FreeBlock {
    size_t bytes;
    FreeBlock *next;
};
FreeBlock *freeBlocks = nullptr;
void *fs_alloc(size_t bytes) {
    bytes = (bytes + 15) & ~size_t(15);
    FreeBlock **link = &freeBlocks;
    while (*link) {
        FreeBlock *block = *link;
        if (block->bytes >= bytes) {
            *link = block->next;
            if (block->bytes >= bytes + sizeof(FreeBlock) + 64) {
                auto *rest = (FreeBlock *)((unsigned char *)(block + 1) + bytes);
                rest->bytes = block->bytes - bytes - sizeof(FreeBlock);
                rest->next = *link;
                *link = rest;
                block->bytes = bytes;
            }
            block->next = nullptr;
            return block + 1;
        }
        link = &block->next;
    }
    auto *block = (FreeBlock *)bm_alloc(bytes + sizeof(FreeBlock));
    if (!block)
        return nullptr;
    block->bytes = bytes;
    block->next = nullptr;
    return block + 1;
}
void fs_free(void *memory) {
    if (!memory)
        return;
    auto *block = (FreeBlock *)memory - 1;
    FreeBlock **link = &freeBlocks;
    while (*link && (uintptr_t)*link < (uintptr_t)block)
        link = &(*link)->next;
    block->next = *link;
    *link = block;
    for (FreeBlock *current = freeBlocks; current && current->next;) {
        if ((unsigned char *)(current + 1) + current->bytes == (unsigned char *)current->next) {
            current->bytes += sizeof(FreeBlock) + current->next->bytes;
            current->next = current->next->next;
        } else
            current = current->next;
    }
}
void reclaim(int index) {
    auto &node = nodes[index];
    if (node.live || node.refs)
        return;
    fs_free(node.path);
    fs_free(node.data);
    node = {};
}
void closeDescriptor(int fd) {
    if (fd < 0 || fd >= int(MaxFds) || !descriptors[fd].live)
        return;
    int index = descriptors[fd].node;
    descriptors[fd].live = false;
    if (nodes[index].refs)
        --nodes[index].refs;
    reclaim(index);
}

bool dirty = false, diskPresent = false, volatileOnly = false;
constexpr uint32_t SnapshotBaseLba = 131072; // Keep boot/kernel/payload sectors untouched.
uint32_t diskSectors = 0, slotSectors = 0, diskGeneration = 0, activeSlot = 1;

size_t length(const char *s) {
    size_t n = 0;
    if (s)
        while (s[n])
            ++n;
    return n;
}
bool equal(const char *a, const char *b) {
    if (!a || !b)
        return false;
    while (*a && *a == *b) {
        ++a;
        ++b;
    }
    return *a == *b;
}
void copy(void *d, const void *s, size_t n) {
    auto *a = (unsigned char *)d;
    auto *b = (const unsigned char *)s;
    for (size_t i = 0; i < n; ++i)
        a[i] = b[i];
}
void zero(void *p, size_t n) {
    auto *a = (unsigned char *)p;
    for (size_t i = 0; i < n; ++i)
        a[i] = 0;
}
bool prefix(const char *path, const char *base) {
    size_t n = length(base);
    for (size_t i = 0; i < n; ++i)
        if (path[i] != base[i])
            return false;
    return path[n] == 0 || path[n] == '/' || n == 1;
}
bool directory(int i) { return i >= 0 && (nodes[i].mode & 0170000) == 0040000; }
bool persistent(const Node &node) { return !prefix(node.path, "/tmp"); }
int find(const char *path) {
    for (size_t i = 0; i < MaxNodes; ++i)
        if (nodes[i].live && equal(nodes[i].path, path))
            return int(i);
    return -1;
}
long normalize(const char *path, int at, char *result) {
    if (!path)
        return -14;
    if (!*path)
        return ENoEnt;
    char joined[PathMax * 2];
    size_t n = 0;
    if (path[0] != '/') {
        const char *base = currentDirectory;
        if (at != -100) {
            if (at < 0 || at >= int(MaxFds) || !descriptors[at].live)
                return EBadF;
            int node = descriptors[at].node;
            if (!directory(node))
                return ENotDir;
            base = nodes[node].path;
        }
        size_t z = length(base);
        if (z >= PathMax)
            return ENameTooLong;
        copy(joined, base, z);
        n = z;
        if (n == 0 || joined[n - 1] != '/')
            joined[n++] = '/';
    }
    size_t input = length(path);
    if (n + input >= sizeof(joined))
        return ENameTooLong;
    copy(joined + n, path, input + 1);
    size_t offsets[PathMax / 2];
    size_t depth = 0, out = 1;
    result[0] = '/';
    const char *p = joined;
    while (*p) {
        while (*p == '/')
            ++p;
        if (!*p)
            break;
        const char *start = p;
        while (*p && *p != '/')
            ++p;
        size_t z = size_t(p - start);
        if (z == 1 && start[0] == '.')
            continue;
        if (z == 2 && start[0] == '.' && start[1] == '.') {
            if (depth)
                out = offsets[--depth];
            continue;
        }
        if (out + z + 1 >= PathMax || depth >= PathMax / 2)
            return ENameTooLong;
        offsets[depth++] = out;
        if (out > 1)
            result[out++] = '/';
        copy(result + out, start, z);
        out += z;
    }
    result[out] = 0;
    return 0;
}
long parent(const char *path) {
    char temp[PathMax];
    size_t n = length(path);
    if (n == 1)
        return 0;
    copy(temp, path, n + 1);
    while (n && temp[n - 1] != '/')
        --n;
    if (n > 1)
        --n;
    temp[n] = 0;
    int p = find(temp);
    if (p < 0)
        return ENoEnt;
    return directory(p) ? p : ENotDir;
}
int create(const char *path, uint32_t mode) {
    for (size_t i = 0; i < MaxNodes; ++i)
        if (!nodes[i].live && !nodes[i].refs) {
            reclaim(i);
            size_t n = length(path);
            char *owned = (char *)fs_alloc(n + 1);
            if (!owned)
                return -1;
            copy(owned, path, n + 1);
            nodes[i] = {owned, nullptr, 0, 0, mode, 0, true};
            dirty = true;
            return int(i);
        }
    return -1;
}
long grow(Node &node, size_t capacity) {
    if (capacity <= node.capacity)
        return 0;
    size_t wanted = node.capacity ? node.capacity : 256;
    while (wanted < capacity) {
        if (wanted > size_t(-1) / 2)
            return ENoSpace;
        wanted *= 2;
    }
    auto *next = (unsigned char *)fs_alloc(wanted);
    if (!next)
        return ENoSpace;
    if (node.size)
        copy(next, node.data, node.size);
    fs_free(node.data);
    node.data = next;
    node.capacity = wanted;
    return 0;
}
bool emptyDirectory(int i) {
    for (size_t j = 0; j < MaxNodes; ++j)
        if (nodes[j].live && int(j) != i && prefix(nodes[j].path, nodes[i].path))
            return false;
    return true;
}
long openFile(const char *input, int at, unsigned flags, unsigned mode) {
    char path[PathMax];
    long err = normalize(input, at, path);
    if (err)
        return err;
    int node = find(path);
    if (node < 0) {
        if (!(flags & 64))
            return ENoEnt;
        err = parent(path);
        if (err < 0)
            return err;
        node = create(path, 0100000 | (mode & 0777));
        if (node < 0)
            return ENoSpace;
    } else if ((flags & 64) && (flags & 128))
        return EExist;
    if ((flags & 65536) && !directory(node))
        return ENotDir;
    if (directory(node) && (flags & 3))
        return EIsDir;
    if ((flags & 512) && !directory(node)) {
        nodes[node].size = 0;
        dirty = true;
    }
    for (size_t i = 3; i < MaxFds; ++i)
        if (!descriptors[i].live) {
            descriptors[i] = {node, flags, 0, true};
            ++nodes[node].refs;
            return long(i);
        }
    return -24;
}
long readFile(int fd, void *buffer, size_t count, uint64_t offset, bool position) {
    if (fd < 0 || fd >= int(MaxFds) || !descriptors[fd].live)
        return EBadF;
    auto &d = descriptors[fd];
    if ((d.flags & 3) == 1)
        return EBadF;
    auto &node = nodes[d.node];
    if (directory(d.node))
        return EIsDir;
    if (equal(node.path, "/dev/zero")) {
        zero(buffer, count);
        return count;
    }
    if (equal(node.path, "/dev/urandom") || equal(node.path, "/dev/random")) {
        auto *p = (unsigned char *)buffer;
        for (size_t i = 0; i < count; ++i) {
            randomState ^= randomState << 13;
            randomState ^= randomState >> 7;
            randomState ^= randomState << 17;
            p[i] = randomState;
        }
        return count;
    }
    if (offset >= node.size)
        return 0;
    size_t n = count;
    if (n > node.size - offset)
        n = node.size - offset;
    copy(buffer, node.data + offset, n);
    if (position)
        d.position = offset + n;
    return n;
}
long writeFile(int fd, const void *buffer, size_t count, uint64_t offset, bool position) {
    if (fd < 0 || fd >= int(MaxFds) || !descriptors[fd].live)
        return EBadF;
    auto &d = descriptors[fd];
    if (!(d.flags & 3))
        return EBadF;
    auto &node = nodes[d.node];
    if (directory(d.node))
        return EIsDir;
    if (equal(node.path, "/dev/null") || equal(node.path, "/dev/zero"))
        return count;
    if ((d.flags & 1024) && position)
        offset = node.size;
    if (offset > size_t(-1) - count)
        return -27;
    long e = grow(node, offset + count);
    if (e)
        return e;
    if (offset > node.size)
        zero(node.data + node.size, offset - node.size);
    copy(node.data + offset, buffer, count);
    if (offset + count > node.size)
        node.size = offset + count;
    if (position)
        d.position = offset + count;
    dirty = true;
    return count;
}
struct Stat {
    uint64_t dev, ino, nlink;
    uint32_t mode, uid, gid, pad;
    uint64_t rdev;
    int64_t size, blksize, blocks;
    int64_t atime, atimeNs, mtime, mtimeNs, ctime, ctimeNs, unused[3];
};
void fillStat(int i, void *destination) {
    Stat s{};
    s.dev = 1;
    s.ino = i + 1;
    s.nlink = directory(i) ? 2 : 1;
    s.mode = nodes[i].mode;
    s.size = nodes[i].size;
    s.blksize = 4096;
    s.blocks = (s.size + 511) / 512;
    s.atime = s.mtime = s.ctime = 1800000000;
    copy(destination, &s, sizeof(s));
}
long statPath(const char *input, int at, void *out, bool empty = false) {
    char path[PathMax];
    if (empty && input && !*input) {
        if (at < 0 || at >= int(MaxFds) || !descriptors[at].live)
            return EBadF;
        fillStat(descriptors[at].node, out);
        return 0;
    }
    long e = normalize(input, at, path);
    if (e)
        return e;
    int n = find(path);
    if (n < 0)
        return ENoEnt;
    fillStat(n, out);
    return 0;
}
long mkdirPath(const char *input, int at, unsigned mode) {
    char path[PathMax];
    long e = normalize(input, at, path);
    if (e)
        return e;
    if (find(path) >= 0)
        return EExist;
    e = parent(path);
    if (e < 0)
        return e;
    return create(path, 0040000 | (mode & 0777)) < 0 ? ENoSpace : 0;
}
long removePath(const char *input, int at, bool dir) {
    char path[PathMax];
    long e = normalize(input, at, path);
    if (e)
        return e;
    int n = find(path);
    if (n < 0)
        return ENoEnt;
    if (equal(path, "/"))
        return -16;
    if (dir && !directory(n))
        return ENotDir;
    if (!dir && directory(n))
        return EIsDir;
    if (dir && !emptyDirectory(n))
        return ENotEmpty;
    nodes[n].live = false;
    reclaim(n);
    dirty = true;
    return 0;
}
long renamePath(const char *oldInput, int oldAt, const char *newInput, int newAt, unsigned flags) {
    char from[PathMax], to[PathMax];
    long e = normalize(oldInput, oldAt, from);
    if (e)
        return e;
    e = normalize(newInput, newAt, to);
    if (e)
        return e;
    int n = find(from);
    if (n < 0)
        return ENoEnt;
    if (equal(from, to))
        return 0;
    if (equal(from, "/") || equal(to, "/"))
        return -16;
    if (flags & ~1u)
        return EInvalid;
    e = parent(to);
    if (e < 0)
        return e;
    int existing = find(to);
    if (existing >= 0) {
        if (flags & 1)
            return EExist;
        if (directory(existing) != directory(n))
            return directory(existing) ? EIsDir : ENotDir;
        if (directory(existing) && !emptyDirectory(existing))
            return ENotEmpty;
    }
    if (directory(n) && prefix(to, from))
        return EInvalid;
    size_t oldLen = length(from), newLen = length(to);
    for (size_t i = 0; i < MaxNodes; ++i)
        if (nodes[i].live && prefix(nodes[i].path, from)) {
            size_t len = length(nodes[i].path);
            if (newLen + len - oldLen >= PathMax)
                return ENameTooLong;
        }
    if (existing >= 0) {
        nodes[existing].live = false;
        reclaim(existing);
    }
    for (size_t i = 0; i < MaxNodes; ++i)
        if (nodes[i].live && prefix(nodes[i].path, from)) {
            size_t len = length(nodes[i].path);
            char *next = (char *)fs_alloc(newLen + len - oldLen + 1);
            if (!next)
                return ENoSpace;
            copy(next, to, newLen);
            copy(next + newLen, nodes[i].path + oldLen, len - oldLen + 1);
            fs_free(nodes[i].path);
            nodes[i].path = next;
        }
    dirty = true;
    return 0;
}
// latest.json is the native checkpoint publication marker. Persist the full
// generation before reporting its atomic rename successful, so power loss does
// not discard an otherwise published checkpoint. Retain the replaced inode
// until persistence succeeds; restore the RAM namespace if the commit fails.
long publishRename(const char *oldInput, int oldAt, const char *newInput, int newAt,
                   unsigned flags) {
    char from[PathMax], to[PathMax];
    long error = normalize(oldInput, oldAt, from);
    if (error)
        return error;
    error = normalize(newInput, newAt, to);
    if (error)
        return error;
    const char *marker = "/latest.json";
    const size_t pathLength = length(to), markerLength = length(marker);
    if (prefix(to, "/tmp") || pathLength < markerLength ||
        !equal(to + pathLength - markerLength, marker))
        return renamePath(oldInput, oldAt, newInput, newAt, flags);
    const int replaced = find(to);
    if (replaced >= 0)
        ++nodes[replaced].refs;
    error = renamePath(oldInput, oldAt, newInput, newAt, flags);
    if (!error) {
        error = bm_fs_flush();
        if (error) {
            // No new disk generation was committed; restore the prior marker.
            if (!equal(from, to))
                renamePath(to, -100, from, -100, 0);
            if (replaced >= 0)
                nodes[replaced].live = true;
        }
    }
    if (replaced >= 0) {
        --nodes[replaced].refs;
        reclaim(replaced);
    }
    return error;
}
long directoryEntries(int fd, void *buffer, size_t size) {
    if (fd < 0 || fd >= int(MaxFds) || !descriptors[fd].live)
        return EBadF;
    auto &d = descriptors[fd];
    if (!directory(d.node))
        return ENotDir;
    size_t used = 0;
    uint64_t ordinal = 0;
    const char *base = nodes[d.node].path;
    size_t baseLen = length(base);
    for (size_t item = 0; item < MaxNodes + 2; ++item) {
        const char *name = nullptr;
        int n = d.node;
        if (item == 0)
            name = ".";
        else if (item == 1)
            name = "..";
        else {
            n = int(item - 2);
            if (!nodes[n].live || n == d.node || !prefix(nodes[n].path, base))
                continue;
            name = nodes[n].path + baseLen;
            if (baseLen > 1) {
                if (*name != '/')
                    continue;
                ++name;
            }
            if (!*name)
                continue;
            bool nested = false;
            for (const char *p = name; *p; ++p)
                if (*p == '/')
                    nested = true;
            if (nested)
                continue;
        }
        ordinal = item + 1;
        if (ordinal <= d.position)
            continue;
        size_t nameLen = length(name);
        uint16_t record = uint16_t((19 + nameLen + 1 + 7) & ~size_t(7));
        if (record > size - used) {
            if (!used)
                return EInvalid;
            break;
        }
        auto *p = (unsigned char *)buffer + used;
        zero(p, record);
        uint64_t ino = n + 1;
        copy(p, &ino, 8);
        copy(p + 8, &ordinal, 8);
        copy(p + 16, &record, 2);
        p[18] = directory(n) ? 4 : 8;
        copy(p + 19, name, nameLen + 1);
        used += record;
        d.position = ordinal;
    }
    return used;
}

#ifdef BM_FS_PORTABLE_DISK
uint32_t probe_disk() { return bm_disk_sectors(); }
bool sector(uint32_t lba, void *bytes, bool write) {
    return lba < diskSectors && bm_disk_sector(lba, bytes, write);
}
bool disk_sync() { return bm_disk_sync(); }
#else
inline void out8(uint16_t port, uint8_t v) { asm volatile("outb %0,%1" ::"a"(v), "Nd"(port)); }
inline uint8_t in8(uint16_t port) {
    uint8_t v;
    asm volatile("inb %1,%0" : "=a"(v) : "Nd"(port));
    return v;
}
inline uint16_t in16(uint16_t port) {
    uint16_t v;
    asm volatile("inw %1,%0" : "=a"(v) : "Nd"(port));
    return v;
}
inline void out16(uint16_t port, uint16_t v) { asm volatile("outw %0,%1" ::"a"(v), "Nd"(port)); }
bool waitAta(bool data) {
    for (unsigned i = 0; i < 1000000; ++i) {
        uint8_t s = in8(0x1f7);
        if (s == 0xff || s == 0)
            return false;
        if (s & 1)
            return false;
        if (!(s & 0x80) && (!data || (s & 8)))
            return true;
    }
    return false;
}
bool sector(uint32_t lba, void *bytes, bool write) {
    if (lba >= diskSectors)
        return false;
    if (!waitAta(false))
        return false;
    out8(0x1f6, 0xe0 | ((lba >> 24) & 15));
    out8(0x1f2, 1);
    out8(0x1f3, lba);
    out8(0x1f4, lba >> 8);
    out8(0x1f5, lba >> 16);
    out8(0x1f7, write ? 0x30 : 0x20);
    if (!waitAta(true))
        return false;
    auto *p = (unsigned char *)bytes;
    for (unsigned i = 0; i < 256; ++i) {
        if (write)
            out16(0x1f0, uint16_t(p[i * 2]) | (uint16_t(p[i * 2 + 1]) << 8));
        else {
            uint16_t v = in16(0x1f0);
            p[i * 2] = v;
            p[i * 2 + 1] = v >> 8;
        }
    }
    for (unsigned i = 0; i < 4; ++i)
        (void)in8(0x3f6);
    return waitAta(false);
}
uint32_t probe_disk() {
    out8(0x1f6, 0xa0);
    out8(0x1f2, 0);
    out8(0x1f3, 0);
    out8(0x1f4, 0);
    out8(0x1f5, 0);
    out8(0x1f7, 0xec);
    if (!waitAta(true))
        return 0;
    uint16_t id[256];
    for (unsigned i = 0; i < 256; ++i)
        id[i] = in16(0x1f0);
    return uint32_t(id[60]) | (uint32_t(id[61]) << 16);
}
bool disk_sync() {
    out8(0x1f7, 0xe7);
    return waitAta(false);
}
#endif
uint32_t hashByte(uint32_t hash, unsigned char byte) { return (hash ^ byte) * 16777619u; }
struct SnapshotHeader {
    char magic[8];
    uint32_t version, generation, count, checksum;
    uint64_t bytes;
};
struct Stream {
    uint32_t lba;
    size_t offset = 0;
    unsigned char buffer[512];
    bool ok = true;
    bool writing;
    uint32_t hash = 2166136261u;
    uint64_t bytes = 0;
    explicit Stream(uint32_t start, bool write) : lba(start), writing(write) {
        zero(buffer, 512);
        if (!write)
            ok = sector(lba, buffer, false);
    }
    void transfer(void *data, size_t n) {
        auto *p = (unsigned char *)data;
        for (size_t i = 0; i < n; ++i) {
            if (offset == 512) {
                if (writing) {
                    if (!sector(lba, buffer, true))
                        ok = false;
                    zero(buffer, 512);
                }
                ++lba;
                offset = 0;
                if (!writing && !sector(lba, buffer, false))
                    ok = false;
            }
            if (writing)
                buffer[offset] = p[i];
            else
                p[i] = buffer[offset];
            hash = hashByte(hash, buffer[offset]);
            ++offset;
            ++bytes;
        }
    }
    void finish() {
        if (writing && offset && !sector(lba, buffer, true))
            ok = false;
    }
};
const char snapshotMagic[8] = {'M', 'M', 'A', 'R', 'C', 'F', 'S', '1'};
bool readHeader(unsigned slot, SnapshotHeader &h) {
    unsigned char raw[512];
    if (!sector(SnapshotBaseLba + slot * slotSectors, raw, false))
        return false;
    copy(&h, raw, sizeof(h));
    for (unsigned i = 0; i < 8; ++i)
        if (h.magic[i] != snapshotMagic[i])
            return false;
    return h.version == 1 && h.count <= MaxNodes && h.bytes <= uint64_t(slotSectors - 1) * 512;
}
bool verifySnapshot(unsigned slot, const SnapshotHeader &h) {
    Stream s(SnapshotBaseLba + 1 + slot * slotSectors, false);
    unsigned char scratch[512];
    uint64_t left = h.bytes;
    while (left) {
        size_t n = left > 512 ? 512 : size_t(left);
        s.transfer(scratch, n);
        left -= n;
    }
    return s.ok && s.hash == h.checksum;
}
void seedOne(const char *path, const void *data, size_t size, uint32_t mode) {
    int n = find(path);
    if (n < 0)
        n = create(path, mode);
    if (n < 0)
        return;
    nodes[n].mode = mode;
    if (!(mode & 0040000)) {
        if (grow(nodes[n], size))
            return;
        if (size)
            copy(nodes[n].data, data, size);
        nodes[n].size = size;
    }
}
}

extern "C" void bm_fs_initialize() {
    for (size_t i = 0; i < MaxNodes; ++i) {
        nodes[i].live = false;
        nodes[i].refs = 0;
        reclaim(i);
    }
    for (size_t i = 0; i < MaxFds; ++i)
        descriptors[i].live = false;
    create("/", 0040755);
    const char *dirs[] = {"/tmp", "/arcade", "/arcade/assets", "/arcade/artifacts",
                          "/dev", "/proc",   "/proc/self",     "/sys",
                          "/etc", "/usr",    "/usr/share",     "/usr/share/fonts"};
    for (const char *p : dirs)
        create(p, 0040755);
    create("/dev/null", 0020666);
    create("/dev/zero", 0020666);
    create("/dev/random", 0020666);
    create("/dev/urandom", 0020666);
    dirty = false;
}
extern "C" void bm_fs_seed(const char *input, const void *data, size_t size) {
    char path[PathMax];
    if (normalize(input, -100, path))
        return;
    char parentPath[PathMax];
    copy(parentPath, path, length(path) + 1);
    for (char *p = parentPath + 1; *p; ++p)
        if (*p == '/') {
            *p = 0;
            if (find(parentPath) < 0)
                create(parentPath, 0040755);
            *p = '/';
        }
    seedOne(path, data, size, 0100644);
    dirty = false;
}
extern "C" void bm_fs_mount_disk() {
    diskSectors = BM_ENABLE_DISK ? probe_disk() : 0;
    diskPresent = false;
    volatileOnly = diskSectors == 0;
    if (volatileOnly) {
        bm_print("[baremetal/fs] no compatible disk: temporary RAM saves only\n");
        return;
    }
    if (diskSectors < SnapshotBaseLba + 2049)
        return;
    slotSectors = (diskSectors - SnapshotBaseLba) / 2;
    if (slotSectors > 196608)
        slotSectors = 196608;
    diskPresent = false;
    // Only builder-initialized Arcade volumes or an existing valid snapshot
    // authorize writes. Booting an EFI application must never autoformat the
    // PC's unrelated primary IDE disk, even when its reserved region is blank.
    unsigned char marker[512]{};
    const char expectedMagic[24] = "MIMIR_ARCADE_VOLUME_V1";
    bool initialized = sector(SnapshotBaseLba - 1, marker, false);
    for (size_t i = 0; i < 24 && initialized; ++i)
        if (marker[i] != (unsigned char)expectedMagic[i])
            initialized = false;
    uint32_t version = 0, capacity = 0;
    copy(&version, marker + 24, 4);
    copy(&capacity, marker + 28, 4);
    initialized = initialized && version == 1 && capacity >= SnapshotBaseLba + 2049 &&
                  capacity <= diskSectors;
    if (initialized) {
        diskSectors = capacity;
        slotSectors = (diskSectors - SnapshotBaseLba) / 2;
        if (slotSectors > 196608)
            slotSectors = 196608;
    }
    SnapshotHeader a{}, b{};
    bool va = readHeader(0, a) && verifySnapshot(0, a),
         vb = readHeader(1, b) && verifySnapshot(1, b);
    if (!initialized && !va && !vb) {
        bm_print("[baremetal/fs] unknown " BM_DISK_LABEL " disk: refusing persistent writes\n");
        return;
    }
    diskPresent = true;
    if (!va && !vb) {
        bm_print("[baremetal/fs] " BM_DISK_LABEL " storage: initialized empty checkpoint volume\n");
        return;
    }
    unsigned selected = vb && (!va || b.generation > a.generation) ? 1 : 0;
    const auto &h = selected ? b : a;
    Stream stream(SnapshotBaseLba + 1 + selected * slotSectors, false);
    for (uint32_t i = 0; i < h.count && stream.ok; ++i) {
        uint16_t plen = 0;
        uint32_t mode = 0;
        uint64_t size = 0;
        stream.transfer(&plen, 2);
        stream.transfer(&mode, 4);
        stream.transfer(&size, 8);
        if (!plen || plen >= PathMax || size > h.bytes || stream.bytes + plen + size > h.bytes) {
            stream.ok = false;
            break;
        }
        char path[PathMax];
        stream.transfer(path, plen);
        path[plen] = 0;
        int node = find(path);
        if (node < 0)
            node = create(path, mode);
        if (node < 0 || grow(nodes[node], size)) {
            stream.ok = false;
            break;
        }
        nodes[node].mode = mode;
        nodes[node].size = size;
        if (size)
            stream.transfer(nodes[node].data, size);
    }
    if (stream.ok) {
        activeSlot = selected;
        diskGeneration = h.generation;
        dirty = false;
        bm_print("[baremetal/fs] restored persistent checkpoint volume\n");
    } else
        bm_print("[baremetal/fs] invalid snapshot record; volume not fully restored\n");
}
extern "C" long bm_fs_flush() {
    if (!diskPresent)
        return volatileOnly ? 0 : -19;
    if (!dirty)
        return 0;
    uint64_t bytes = 0;
    uint32_t count = 0;
    for (size_t i = 0; i < MaxNodes; ++i)
        if (nodes[i].live && persistent(nodes[i])) {
            bytes += 14 + length(nodes[i].path) + nodes[i].size;
            ++count;
        }
    if (bytes > uint64_t(slotSectors - 1) * 512) {
        bm_print("[baremetal/fs] checkpoint volume full; previous generation retained\n");
        return ENoSpace;
    }
    unsigned next = activeSlot ^ 1;
    unsigned char blank[512]{};
    if (!sector(SnapshotBaseLba + next * slotSectors, blank, true))
        return -5;
    Stream stream(SnapshotBaseLba + 1 + next * slotSectors, true);
    for (size_t i = 0; i < MaxNodes; ++i)
        if (nodes[i].live && persistent(nodes[i])) {
            uint16_t plen = length(nodes[i].path);
            stream.transfer(&plen, 2);
            stream.transfer(&nodes[i].mode, 4);
            uint64_t size = nodes[i].size;
            stream.transfer(&size, 8);
            stream.transfer(nodes[i].path, plen);
            if (size)
                stream.transfer(nodes[i].data, size);
        }
    stream.finish();
    if (!stream.ok) {
        bm_print("[baremetal/fs] " BM_DISK_LABEL " write failed; previous generation retained\n");
        return -5;
    }
    SnapshotHeader h{};
    copy(h.magic, snapshotMagic, 8);
    h.version = 1;
    h.generation = diskGeneration + 1;
    h.count = count;
    h.checksum = stream.hash;
    h.bytes = bytes;
    copy(blank, &h, sizeof(h));
    if (!sector(SnapshotBaseLba + next * slotSectors, blank, true))
        return -5;
    if (!disk_sync())
        return -5;
    diskGeneration = h.generation;
    activeSlot = next;
    dirty = false;
    return 0;
}
extern "C" bool bm_fs_volatile() { return volatileOnly; }

extern "C" long bm_fs_call(long number, long a, long b, long c, long d, long e, long f) {
    (void)f;
    switch (number) {
    case 0:
        return readFile(a, (void *)b, c, (a >= 0 && a < long(MaxFds)) ? descriptors[a].position : 0,
                        true);
    case 1:
        return writeFile(a, (const void *)b, c,
                         (a >= 0 && a < long(MaxFds)) ? descriptors[a].position : 0, true);
    case 2:
        return openFile((const char *)a, -100, b, c);
    case 3:
        if (a < 3)
            return 0;
        if (a < 0 || a >= long(MaxFds) || !descriptors[a].live)
            return EBadF;
        closeDescriptor(a);
        return 0;
    case 4:
    case 6:
        return statPath((const char *)a, -100, (void *)b);
    case 5:
        if (a >= 0 && a < 3) {
            Stat st{};
            st.ino = a + 1;
            st.nlink = 1;
            st.mode = 0020666;
            st.blksize = 4096;
            copy((void *)b, &st, sizeof(st));
            return 0;
        }
        if (a < 0 || a >= long(MaxFds) || !descriptors[a].live)
            return EBadF;
        fillStat(descriptors[a].node, (void *)b);
        return 0;
    case 8: {
        if (a < 0 || a >= long(MaxFds) || !descriptors[a].live)
            return EBadF;
        auto &fd = descriptors[a];
        int64_t value = b;
        if (c == 1)
            value += fd.position;
        else if (c == 2)
            value += nodes[fd.node].size;
        else if (c != 0)
            return EInvalid;
        if (value < 0)
            return EInvalid;
        fd.position = value;
        return value;
    }
    case 17:
        return readFile(a, (void *)b, c, d, false);
    case 18:
        return writeFile(a, (const void *)b, c, d, false);
    case 19:
    case 20: {
        struct Vec {
            void *base;
            size_t len;
        };
        auto *v = (Vec *)b;
        long total = 0;
        for (long i = 0; i < c; ++i) {
            long r = bm_fs_call(number == 19 ? 0 : 1, a, (long)v[i].base, v[i].len, 0, 0, 0);
            if (r < 0)
                return total ? total : r;
            total += r;
            if (size_t(r) < v[i].len)
                break;
        }
        return total;
    }
    case 21:
    case 269:
    case 439: {
        char path[PathMax];
        long err = normalize((const char *)(number == 21 ? a : b), number == 21 ? -100 : a, path);
        if (err)
            return err;
        return find(path) < 0 ? ENoEnt : 0;
    }
    case 32:
    case 33:
    case 292: {
        if (a < 0 || a >= long(MaxFds) || !descriptors[a].live)
            return EBadF;
        long target = b;
        if (number == 32) {
            for (target = 3; target < long(MaxFds) && descriptors[target].live; ++target) {
            }
        }
        if (target < 0 || target >= long(MaxFds))
            return EBadF;
        if (target == a)
            return target;
        closeDescriptor(target);
        descriptors[target] = descriptors[a];
        ++nodes[descriptors[a].node].refs;
        return target;
    }
    case 72: {
        if (a < 0 || a >= long(MaxFds) || !descriptors[a].live)
            return EBadF;
        if (b == 1)
            return descriptors[a].flags & 524288 ? 1 : 0;
        if (b == 2) {
            if (c & 1)
                descriptors[a].flags |= 524288;
            else
                descriptors[a].flags &= ~524288u;
            return 0;
        }
        if (b == 3)
            return descriptors[a].flags;
        if (b == 4) {
            descriptors[a].flags = (descriptors[a].flags & ~1024u) | (uint32_t(c) & 1024u);
            return 0;
        }
        if (b == 0 || b == 1030) {
            long i = c < 3 ? 3 : c;
            for (; i < long(MaxFds); ++i)
                if (!descriptors[i].live) {
                    descriptors[i] = descriptors[a];
                    ++nodes[descriptors[a].node].refs;
                    if (b == 1030)
                        descriptors[i].flags |= 524288;
                    return i;
                }
            return -24;
        }
        return EInvalid;
    }
    case 73:
        return 0;
    case 74:
    case 75:
    case 306:
        if (a < 0 || a >= long(MaxFds) || !descriptors[a].live)
            return EBadF;
        if (!persistent(nodes[descriptors[a].node]))
            return 0;
        return bm_fs_flush();
    case 162:
        return bm_fs_flush();
    case 76:
    case 77: {
        int n = -1;
        if (number == 76) {
            char path[PathMax];
            long err = normalize((const char *)a, -100, path);
            if (err)
                return err;
            n = find(path);
            if (n < 0)
                return ENoEnt;
        } else {
            if (a < 0 || a >= long(MaxFds) || !descriptors[a].live)
                return EBadF;
            n = descriptors[a].node;
        }
        if (directory(n))
            return EIsDir;
        if (b < 0)
            return EInvalid;
        long err = grow(nodes[n], b);
        if (err)
            return err;
        if (size_t(b) > nodes[n].size)
            zero(nodes[n].data + nodes[n].size, b - nodes[n].size);
        nodes[n].size = b;
        dirty = true;
        return 0;
    }
    case 79: {
        size_t n = length(currentDirectory) + 1;
        if (size_t(b) < n)
            return ERange;
        copy((void *)a, currentDirectory, n);
        return n;
    }
    case 80:
    case 81: {
        char path[PathMax];
        if (number == 80) {
            long err = normalize((const char *)a, -100, path);
            if (err)
                return err;
            int n = find(path);
            if (n < 0)
                return ENoEnt;
            if (!directory(n))
                return ENotDir;
        } else {
            if (a < 0 || a >= long(MaxFds) || !descriptors[a].live)
                return EBadF;
            int n = descriptors[a].node;
            if (!directory(n))
                return ENotDir;
            copy(path, nodes[n].path, length(nodes[n].path) + 1);
        }
        copy(currentDirectory, path, length(path) + 1);
        return 0;
    }
    case 82:
        return publishRename((const char *)a, -100, (const char *)b, -100, 0);
    case 83:
        return mkdirPath((const char *)a, -100, b);
    case 84:
        return removePath((const char *)a, -100, true);
    case 87:
        return removePath((const char *)a, -100, false);
    case 89:
    case 267: {
        const char *input = (const char *)(number == 89 ? a : b);
        char *out = (char *)(number == 89 ? b : c);
        size_t max = number == 89 ? c : d;
        char path[PathMax];
        long err = normalize(input, number == 89 ? -100 : a, path);
        if (err)
            return err;
        if (equal(path, "/proc/self/exe")) {
            const char *name = BM_APPLICATION_PATH;
            size_t n = length(name);
            if (n > max)
                n = max;
            copy(out, name, n);
            return n;
        }
        return find(path) < 0 ? ENoEnt : EInvalid;
    }
    case 90:
    case 91:
    case 92:
    case 93:
    case 94:
    case 260:
    case 268:
    case 280:
        return 0;
    case 95:
        return 0022;
    case 137:
    case 138: { // struct statfs: enough capacity for checkpoint preflight.
        auto *p = (uint64_t *)b;
        zero(p, 120);
        p[0] = 0x858458f6;
        p[1] = 4096;
        p[2] = 131072;
        p[3] = p[4] = 65536;
        p[5] = MaxNodes;
        p[6] = MaxNodes / 2;
        p[8] = 255;
        p[9] = 4096;
        return 0;
    }
    case 217:
        return directoryEntries(a, (void *)b, c);
    case 257:
        return openFile((const char *)b, a, c, d);
    case 258:
        return mkdirPath((const char *)b, a, c);
    case 262:
        return statPath((const char *)b, a, (void *)c, d & 0x1000);
    case 263:
        return removePath((const char *)b, a, c & 0x200);
    case 264:
        return publishRename((const char *)b, a, (const char *)d, c, 0);
    case 316:
        return publishRename((const char *)b, a, (const char *)d, c, e);
    case 332: {
        char path[PathMax];
        long err = normalize((const char *)b, a, path);
        if (err)
            return err;
        int n = find(path);
        if (n < 0)
            return ENoEnt;
        auto *p = (unsigned char *)e;
        zero(p, 256);
        uint32_t mask = 0x7ff;
        copy(p, &mask, 4);
        uint32_t blksize = 4096;
        copy(p + 4, &blksize, 4);
        uint32_t links = directory(n) ? 2 : 1;
        copy(p + 16, &links, 4);
        uint16_t mode = nodes[n].mode;
        copy(p + 28, &mode, 2);
        uint64_t ino = n + 1;
        copy(p + 32, &ino, 8);
        uint64_t size = nodes[n].size;
        copy(p + 40, &size, 8);
        uint64_t blocks = (size + 511) / 512;
        copy(p + 48, &blocks, 8);
        return 0;
    }
    default:
        return ENoSys;
    }
}
