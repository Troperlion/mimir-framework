#pragma once
#include <stddef.h>
#include <stdint.h>

// Polling-only PC driver: Intel 82540EM (8086:100e), IPv4/ARP/ICMP and a
// deliberately small UDP console. No DHCP, TCP, Wi-Fi or authentication.
// Enable only on a trusted isolated network. Console input requires attach.
extern "C" bool bm_net_init();
extern "C" bool bm_net_ready();
extern "C" void bm_net_poll();
extern "C" long bm_net_read(void *bytes, size_t count); // -11 when empty
extern "C" void bm_net_write(const char *bytes, size_t count);

#ifdef BM_NET_TEST
extern "C" void bm_net_test_reset(const uint8_t mac[6]);
extern "C" void bm_net_test_receive(const void *frame, size_t count);
extern "C" size_t bm_net_test_take_tx(void *frame, size_t capacity);
#endif
