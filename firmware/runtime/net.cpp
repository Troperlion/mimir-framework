// Native polled 82540EM driver and bounded IPv4 console stack. Register layout:
// Intel 8254x Software Developer's Manual, sections 3 and 13.
#include "net.hpp"

#ifndef BM_NET_IPV4
#define BM_NET_IPV4 0x0a00020fu
#endif
#ifndef BM_NET_UDP_PORT
#define BM_NET_UDP_PORT 7777
#endif

extern "C" void *memcpy(void *, const void *, size_t);
extern "C" void *memset(void *, int, size_t);

namespace {
constexpr uint32_t Address = BM_NET_IPV4;
constexpr uint16_t Port = BM_NET_UDP_PORT;
constexpr size_t FrameLimit = 1514, InputCapacity = 4096;
uint8_t mac[6];
bool ready = false, peerSet = false, polling = false, writing = false;
uint8_t peerMac[6];
uint32_t peerIp = 0;
uint16_t peerPort = 0, packetId = 0;
uint8_t input[InputCapacity];
size_t inputRead = 0, inputWrite = 0, inputCount = 0;
uint32_t receivedPackets = 0, sentPackets = 0, droppedPackets = 0;

uint16_t be16(const uint8_t *p) { return uint16_t(p[0]) << 8 | p[1]; }
uint32_t be32(const uint8_t *p) { return uint32_t(be16(p)) << 16 | be16(p + 2); }
void put16(uint8_t *p, uint16_t value) {
    p[0] = value >> 8;
    p[1] = value;
}
void put32(uint8_t *p, uint32_t value) {
    put16(p, value >> 16);
    put16(p + 2, value);
}
bool same(const uint8_t *a, const uint8_t *b, size_t size) {
    for (size_t i = 0; i < size; ++i)
        if (a[i] != b[i])
            return false;
    return true;
}
uint32_t sumBytes(const uint8_t *p, size_t size, uint32_t sum = 0) {
    while (size >= 2) {
        sum += be16(p);
        p += 2;
        size -= 2;
    }
    if (size)
        sum += uint16_t(*p) << 8;
    return sum;
}
uint16_t finishSum(uint32_t sum) {
    while (sum >> 16)
        sum = (sum & 0xffffu) + (sum >> 16);
    return uint16_t(~sum);
}
uint16_t checksum(const uint8_t *p, size_t size) { return finishSum(sumBytes(p, size)); }
uint16_t udpChecksum(uint32_t source, uint32_t destination, const uint8_t *p, size_t size) {
    uint32_t sum = (source >> 16) + (source & 0xffff) + (destination >> 16) +
                   (destination & 0xffff) + 17 + size;
    return finishSum(sumBytes(p, size, sum));
}

#ifdef BM_NET_TEST
uint8_t lastTx[FrameLimit];
size_t lastTxSize = 0;
bool transmit(const uint8_t *frame, size_t size) {
    if (!ready || size > FrameLimit)
        return false;
    memcpy(lastTx, frame, size);
    lastTxSize = size;
    ++sentPackets;
    return true;
}
#else
constexpr unsigned RingSize = 16, BufferSize = 2048;
struct __attribute__((packed)) ReceiveDescriptor {
    uint64_t address;
    uint16_t length, checksum;
    uint8_t status, errors;
    uint16_t special;
};
struct __attribute__((packed)) TransmitDescriptor {
    uint64_t address;
    uint16_t length;
    uint8_t checksumOffset, command, status, checksumStart;
    uint16_t special;
};
static_assert(sizeof(ReceiveDescriptor) == 16 && sizeof(TransmitDescriptor) == 16,
              "e1000 descriptors");
alignas(128) volatile ReceiveDescriptor rx[RingSize];
alignas(128) volatile TransmitDescriptor tx[RingSize];
alignas(16) uint8_t rxBuffers[RingSize][BufferSize], txBuffers[RingSize][BufferSize];
uintptr_t registers = 0;
unsigned receiveIndex = 0, transmitIndex = 0;
void fence() { asm volatile("mfence" ::: "memory"); }
uint32_t mmio(unsigned offset) {
    return *reinterpret_cast<volatile uint32_t *>(registers + offset);
}
void mmio(unsigned offset, uint32_t value) {
    *reinterpret_cast<volatile uint32_t *>(registers + offset) = value;
    (void)mmio(8); // Complete posted PCI writes.
}
void out32(uint16_t port, uint32_t value) { asm volatile("outl %0,%1" ::"a"(value), "Nd"(port)); }
uint32_t in32(uint16_t port) {
    uint32_t v;
    asm volatile("inl %1,%0" : "=a"(v) : "Nd"(port));
    return v;
}
uint32_t pci(unsigned bus, unsigned slot, unsigned function, unsigned offset) {
    out32(0xcf8, 0x80000000u | bus << 16 | slot << 11 | function << 8 | (offset & 0xfcu));
    return in32(0xcfc);
}
void pciWrite(unsigned bus, unsigned slot, unsigned function, unsigned offset, uint32_t value) {
    out32(0xcf8, 0x80000000u | bus << 16 | slot << 11 | function << 8 | (offset & 0xfcu));
    out32(0xcfc, value);
}
bool uncacheMmio(uintptr_t address) {
    // The PC boot runtime identity maps four GiB with 2 MiB pages. Explicitly
    // mark the NIC's page uncached rather than relying on firmware MTRRs.
    // Default x86 PAT index 3 (PCD|PWT) is UC; this runtime does not replace PAT.
    uintptr_t root;
    asm volatile("mov %%cr3,%0" : "=r"(root));
    constexpr uint64_t PageAddress = 0x000ffffffffff000ull;
    auto *pml4 = reinterpret_cast<volatile uint64_t *>(root & PageAddress);
    uint64_t first = pml4[(address >> 39) & 511];
    if (!(first & 1))
        return false;
    auto *pdpt = reinterpret_cast<volatile uint64_t *>(first & PageAddress);
    auto &second = pdpt[(address >> 30) & 511];
    if (!(second & 1) || (second & 0x80))
        return false;
    auto *directory = reinterpret_cast<volatile uint64_t *>(second & PageAddress);
    auto &entry = directory[(address >> 21) & 511];
    if (!(entry & 1) || !(entry & 0x80))
        return false;
    entry |= 0x18;
    asm volatile("invlpg (%0)" ::"r"(address) : "memory");
    return true;
}
bool initializeDriver() {
    unsigned foundBus = 0, foundSlot = 0, foundFunction = 0;
    bool found = false;
    for (unsigned bus = 0; bus < 256 && !found; ++bus)
        for (unsigned slot = 0; slot < 32 && !found; ++slot) {
            if ((pci(bus, slot, 0, 0) & 0xffff) == 0xffff)
                continue;
            unsigned functions = (pci(bus, slot, 0, 12) & 0x00800000u) ? 8 : 1;
            for (unsigned function = 0; function < functions; ++function)
                if (pci(bus, slot, function, 0) == 0x100e8086u) {
                    foundBus = bus;
                    foundSlot = slot;
                    foundFunction = function;
                    found = true;
                    break;
                }
        }
    if (!found)
        return false;
    uint32_t bar = pci(foundBus, foundSlot, foundFunction, 0x10);
    // The PC runtime maps the first 4 GiB; refuse I/O BARs and high MMIO BARs.
    if ((bar & 1) || !(bar & ~15u) ||
        ((bar & 6) == 4 && pci(foundBus, foundSlot, foundFunction, 0x14)))
        return false;
    registers = bar & ~15u;
    if (registers > 0xffff0000u)
        return false;
    if (!uncacheMmio(registers) || !uncacheMmio(registers + 0xffff))
        return false;
    uint32_t command = pci(foundBus, foundSlot, foundFunction, 4);
    pciWrite(foundBus, foundSlot, foundFunction, 4, (command & 0xffffu) | 6u);
    mmio(0xd8, 0xffffffffu); // IMC: polling, no interrupts.
    mmio(0x100, 0);
    mmio(0x400, 0);
    mmio(0, mmio(0) | (1u << 26));
    unsigned wait = 1000000;
    while ((mmio(0) & (1u << 26)) && --wait)
        asm volatile("pause");
    if (!wait)
        return false;
    mmio(0xd8, 0xffffffffu);
    (void)mmio(0xc0);
    mmio(0, mmio(0) | (1u << 6)); // CTRL.SLU.
    uint32_t low = mmio(0x5400), high = mmio(0x5404);
    for (unsigned i = 0; i < 4; ++i)
        mac[i] = low >> (i * 8);
    mac[4] = high;
    mac[5] = high >> 8;
    if (!(high & 0x80000000u) || (mac[0] & 1))
        return false;
    bool any = false;
    for (unsigned i = 0; i < 6; ++i)
        any = any || mac[i] != 0;
    if (!any)
        return false;
    for (unsigned i = 0; i < 128; ++i)
        mmio(0x5200 + i * 4, 0); // multicast table
    uintptr_t rxAddress = reinterpret_cast<uintptr_t>(rx),
              txAddress = reinterpret_cast<uintptr_t>(tx);
    if (rxAddress >> 32 || txAddress >> 32 || reinterpret_cast<uintptr_t>(txBuffers) >> 32 ||
        reinterpret_cast<uintptr_t>(rxBuffers) >> 32)
        return false;
    for (unsigned i = 0; i < RingSize; ++i) {
        rx[i].address = reinterpret_cast<uintptr_t>(rxBuffers[i]);
        rx[i].length = rx[i].checksum = rx[i].special = 0;
        rx[i].status = rx[i].errors = 0;
        tx[i].address = reinterpret_cast<uintptr_t>(txBuffers[i]);
        tx[i].length = tx[i].special = 0;
        tx[i].checksumOffset = tx[i].command = tx[i].checksumStart = 0;
        tx[i].status = 1;
    }
    receiveIndex = transmitIndex = 0;
    fence();
    mmio(0x2800, rxAddress);
    mmio(0x2804, 0);
    mmio(0x2808, sizeof(rx));
    mmio(0x2810, 0);
    mmio(0x2818, RingSize - 1);
    mmio(0x2820, 0);
    mmio(0x3800, txAddress);
    mmio(0x3804, 0);
    mmio(0x3808, sizeof(tx));
    mmio(0x3810, 0);
    mmio(0x3818, 0);
    mmio(0x3820, 0);
    mmio(0x410, 10 | (8 << 10) | (6 << 20));
    mmio(0x400, (1u << 1) | (1u << 3) | (0x10u << 4) | (0x40u << 12));
    mmio(0x100, (1u << 1) | (1u << 15) | (1u << 26));
    return true;
}
bool transmit(const uint8_t *frame, size_t size) {
    if (!ready || size > FrameLimit)
        return false;
    auto &descriptor = tx[transmitIndex];
    unsigned wait = 1000000;
    while (!(descriptor.status & 1) && --wait)
        asm volatile("pause");
    if (!wait)
        return false;
    memcpy(txBuffers[transmitIndex], frame, size);
    if (size < 60)
        memset(txBuffers[transmitIndex] + size, 0, 60 - size);
    descriptor.length = size < 60 ? 60 : size;
    descriptor.command = 0x0b; // EOP, IFCS, RS.
    descriptor.status = 0;
    fence();
    transmitIndex = (transmitIndex + 1) % RingSize;
    mmio(0x3818, transmitIndex);
    ++sentPackets;
    return true;
}
#endif

size_t ipHeader(uint8_t *frame, const uint8_t destinationMac[6], uint32_t destinationIp,
                uint8_t protocol, size_t payloadSize) {
    memcpy(frame, destinationMac, 6);
    memcpy(frame + 6, mac, 6);
    put16(frame + 12, 0x0800);
    uint8_t *p = frame + 14;
    memset(p, 0, 20);
    p[0] = 0x45;
    put16(p + 2, 20 + payloadSize);
    put16(p + 4, ++packetId);
    put16(p + 6, 0x4000);
    p[8] = 64;
    p[9] = protocol;
    put32(p + 12, Address);
    put32(p + 16, destinationIp);
    put16(p + 10, checksum(p, 20));
    return 34;
}
void udpReply(const uint8_t destinationMac[6], uint32_t destinationIp, uint16_t destinationPort,
              const uint8_t *bytes, size_t size) {
    if (size > FrameLimit - 42)
        return;
    uint8_t frame[FrameLimit];
    size_t off = ipHeader(frame, destinationMac, destinationIp, 17, size + 8);
    uint8_t *udp = frame + off;
    put16(udp, Port);
    put16(udp + 2, destinationPort);
    put16(udp + 4, size + 8);
    put16(udp + 6, 0);
    memcpy(udp + 8, bytes, size);
    uint16_t sum = udpChecksum(Address, destinationIp, udp, size + 8);
    put16(udp + 6, sum ? sum : 0xffff);
    (void)transmit(frame, off + size + 8);
}
size_t textLength(const char *p) {
    size_t n = 0;
    while (p[n])
        ++n;
    return n;
}
void replyText(const uint8_t destinationMac[6], uint32_t destinationIp, uint16_t destinationPort,
               const char *text) {
    udpReply(destinationMac, destinationIp, destinationPort,
             reinterpret_cast<const uint8_t *>(text), textLength(text));
}
bool equalText(const uint8_t *bytes, size_t size, const char *text) {
    return size == textLength(text) && same(bytes, reinterpret_cast<const uint8_t *>(text), size);
}
bool isPeer(const uint8_t *sourceMac, uint32_t sourceIp, uint16_t sourcePort) {
    return peerSet && sourceIp == peerIp && sourcePort == peerPort && same(sourceMac, peerMac, 6);
}
void udpCommand(const uint8_t *sourceMac, uint32_t sourceIp, uint16_t sourcePort,
                const uint8_t *bytes, size_t size) {
    const size_t originalSize = size;
    while (size && (bytes[size - 1] == '\n' || bytes[size - 1] == '\r'))
        --size;
    if (equalText(bytes, size, "help")) {
        replyText(sourceMac, sourceIp, sourcePort,
                  "Mimir UDP console: help status ping attach detach input TEXT\n");
    } else if (equalText(bytes, size, "ping")) {
        replyText(sourceMac, sourceIp, sourcePort, "pong\n");
    } else if (equalText(bytes, size, "status")) {
        replyText(sourceMac, sourceIp, sourcePort,
                  "Mimir bare metal e1000 IPv4/ARP/ICMP/UDP; no TCP/TLS/auth; polling\n");
    } else if (equalText(bytes, size, "attach")) {
        if (peerSet && !isPeer(sourceMac, sourceIp, sourcePort)) {
            replyText(sourceMac, sourceIp, sourcePort, "ERR console busy\n");
            return;
        }
        memcpy(peerMac, sourceMac, 6);
        peerIp = sourceIp;
        peerPort = sourcePort;
        peerSet = true;
        replyText(sourceMac, sourceIp, sourcePort,
                  "OK attached; input TEXT forwards stdin; detach releases console\n");
    } else if (equalText(bytes, size, "detach")) {
        if (!isPeer(sourceMac, sourceIp, sourcePort)) {
            replyText(sourceMac, sourceIp, sourcePort, "ERR not attached\n");
            return;
        }
        peerSet = false;
        inputRead = inputWrite = inputCount = 0;
        replyText(sourceMac, sourceIp, sourcePort, "OK detached\n");
    } else if (originalSize >= 6 && same(bytes, reinterpret_cast<const uint8_t *>("input "), 6)) {
        if (!isPeer(sourceMac, sourceIp, sourcePort)) {
            replyText(sourceMac, sourceIp, sourcePort, "ERR not attached\n");
            return;
        }
        size_t count = originalSize - 6;
        if (count > InputCapacity - inputCount) {
            replyText(sourceMac, sourceIp, sourcePort, "ERR input buffer full\n");
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            input[inputWrite] = bytes[6 + i];
            inputWrite = (inputWrite + 1) % InputCapacity;
        }
        inputCount += count;
        replyText(sourceMac, sourceIp, sourcePort, "OK input queued\n");
    } else {
        replyText(sourceMac, sourceIp, sourcePort, "ERR unknown command; help\n");
    }
}
void receiveFrame(const uint8_t *frame, size_t size) {
    ++receivedPackets;
    if (size < 14 || size > FrameLimit || (frame[6] & 1)) {
        ++droppedPackets;
        return;
    }
    const uint8_t broadcast[6] = {255, 255, 255, 255, 255, 255};
    if (!same(frame, mac, 6) && !same(frame, broadcast, 6))
        return;
    uint16_t type = be16(frame + 12);
    if (type == 0x0806) {
        if (size < 42 || be16(frame + 14) != 1 || be16(frame + 16) != 0x0800 || frame[18] != 6 ||
            frame[19] != 4 || be16(frame + 20) != 1 || be32(frame + 38) != Address ||
            !same(frame + 6, frame + 22, 6))
            return;
        uint8_t reply[42];
        memcpy(reply, frame + 6, 6);
        memcpy(reply + 6, mac, 6);
        put16(reply + 12, 0x0806);
        memcpy(reply + 14, frame + 14, 8);
        put16(reply + 20, 2);
        memcpy(reply + 22, mac, 6);
        put32(reply + 28, Address);
        memcpy(reply + 32, frame + 22, 6);
        memcpy(reply + 38, frame + 28, 4);
        (void)transmit(reply, sizeof(reply));
        return;
    }
    if (type != 0x0800 || size < 34)
        return;
    const uint8_t *ip = frame + 14;
    const size_t headerSize = size_t(ip[0] & 15) * 4;
    if ((ip[0] >> 4) != 4 || headerSize < 20 || headerSize > size - 14)
        return;
    size_t total = be16(ip + 2);
    if (total < headerSize || total > size - 14 || (be16(ip + 6) & 0x3fffu) || !ip[8] ||
        checksum(ip, headerSize) || be32(ip + 16) != Address) {
        ++droppedPackets;
        return;
    }
    uint32_t sourceIp = be32(ip + 12);
    if (!sourceIp || sourceIp == 0xffffffffu || (sourceIp >> 28) == 14)
        return;
    const uint8_t *data = ip + headerSize;
    size_t dataSize = total - headerSize;
    if (ip[9] == 1) {
        if (dataSize < 8 || data[0] != 8 || data[1] || checksum(data, dataSize))
            return;
        uint8_t reply[FrameLimit];
        size_t off = ipHeader(reply, frame + 6, sourceIp, 1, dataSize);
        memcpy(reply + off, data, dataSize);
        reply[off] = 0;
        put16(reply + off + 2, 0);
        put16(reply + off + 2, checksum(reply + off, dataSize));
        (void)transmit(reply, off + dataSize);
    } else if (ip[9] == 17) {
        if (dataSize < 8 || be16(data + 2) != Port || be16(data + 4) != dataSize || !be16(data))
            return;
        if (be16(data + 6) && udpChecksum(sourceIp, Address, data, dataSize))
            return;
        udpCommand(frame + 6, sourceIp, be16(data), data + 8, dataSize - 8);
    }
}
void resetProtocol() {
    peerSet = polling = writing = false;
    peerIp = 0;
    peerPort = packetId = 0;
    inputRead = inputWrite = inputCount = 0;
    receivedPackets = sentPackets = droppedPackets = 0;
}
}

extern "C" bool bm_net_init() {
    if (ready)
        return true;
    resetProtocol();
#ifdef BM_NET_TEST
    return false;
#else
    ready = initializeDriver();
    return ready;
#endif
}
extern "C" bool bm_net_ready() { return ready; }
extern "C" void bm_net_poll() {
    if (!ready || polling)
        return;
    polling = true;
#ifndef BM_NET_TEST
    // Bound work per invocation so an incoming flood cannot starve the model.
    for (unsigned count = 0; count < RingSize; ++count) {
        auto &descriptor = rx[receiveIndex];
        if (!(descriptor.status & 1))
            break;
        fence();
        if ((descriptor.status & 2) && !descriptor.errors && descriptor.length <= FrameLimit)
            receiveFrame(rxBuffers[receiveIndex], descriptor.length);
        else
            ++droppedPackets;
        descriptor.status = 0;
        fence();
        mmio(0x2818, receiveIndex);
        receiveIndex = (receiveIndex + 1) % RingSize;
    }
#endif
    polling = false;
}
extern "C" long bm_net_read(void *bytes, size_t count) {
    if (!count)
        return 0;
    bm_net_poll();
    if (!inputCount)
        return -11;
    auto *destination = static_cast<uint8_t *>(bytes);
    size_t read = 0;
    while (read < count && inputCount) {
        destination[read++] = input[inputRead];
        inputRead = (inputRead + 1) % InputCapacity;
        --inputCount;
    }
    return read;
}
extern "C" void bm_net_write(const char *bytes, size_t count) {
    if (!ready || writing)
        return;
    writing = true;
    bm_net_poll();
    if (peerSet)
        while (count) {
            size_t chunk = count > 1024 ? 1024 : count;
            udpReply(peerMac, peerIp, peerPort, reinterpret_cast<const uint8_t *>(bytes), chunk);
            bytes += chunk;
            count -= chunk;
        }
    writing = false;
}

#ifdef BM_NET_TEST
extern "C" void bm_net_test_reset(const uint8_t address[6]) {
    memcpy(mac, address, 6);
    ready = true;
    resetProtocol();
    lastTxSize = 0;
}
extern "C" void bm_net_test_receive(const void *frame, size_t count) {
    receiveFrame(static_cast<const uint8_t *>(frame), count);
}
extern "C" size_t bm_net_test_take_tx(void *frame, size_t capacity) {
    if (!lastTxSize || capacity < lastTxSize)
        return 0;
    size_t count = lastTxSize;
    memcpy(frame, lastTx, count);
    lastTxSize = 0;
    return count;
}
#endif
