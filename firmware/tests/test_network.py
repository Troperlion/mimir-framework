#!/usr/bin/env python3
"""Exercise the actual native packet parser without root or physical traffic."""
import ctypes
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
LOCAL_MAC = bytes.fromhex('525400123456')
HOST_MAC = bytes.fromhex('020000000001')
LOCAL_IP = bytes((10, 0, 2, 15))
HOST_IP = bytes((10, 0, 2, 2))


def checksum(data):
    data += b'\0' * (len(data) % 2)
    total = sum(struct.unpack('!' + 'H' * (len(data) // 2), data))
    while total >> 16:
        total = (total & 0xffff) + (total >> 16)
    return (~total) & 0xffff


def ethernet(kind, payload, source=HOST_MAC, destination=LOCAL_MAC):
    return destination + source + struct.pack('!H', kind) + payload


def ipv4(protocol, payload, flags=0x4000, source=HOST_IP, destination=LOCAL_IP):
    header = bytearray(struct.pack('!BBHHHBBH4s4s', 0x45, 0, 20 + len(payload), 12,
                                   flags, 64, protocol, 0, source, destination))
    struct.pack_into('!H', header, 10, checksum(header))
    return bytes(header) + payload


def udp(payload, source_port=23000, destination_port=7777, checked=True, source=HOST_IP):
    packet = bytearray(struct.pack('!HHHH', source_port, destination_port, 8 + len(payload), 0) + payload)
    if checked:
        pseudo = source + LOCAL_IP + struct.pack('!BBH', 0, 17, len(packet))
        struct.pack_into('!H', packet, 6, checksum(pseudo + packet) or 0xffff)
    return bytes(packet)


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which('g++'):
            raise unittest.SkipTest('g++ required for the native parser')
        cls.temporary = tempfile.TemporaryDirectory(prefix='mimir-network-parser-')
        cls.addClassCleanup(cls.temporary.cleanup)
        library = Path(cls.temporary.name) / 'net.so'
        subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-DBM_NET_TEST', '-fPIC', '-shared', str(HERE.parent / 'runtime/net.cpp'),
                        '-o', str(library)], check=True, capture_output=True, text=True)
        cls.lib = ctypes.CDLL(str(library))
        cls.lib.bm_net_test_reset.argtypes = [ctypes.c_void_p]
        cls.lib.bm_net_test_receive.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        cls.lib.bm_net_test_take_tx.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        cls.lib.bm_net_test_take_tx.restype = ctypes.c_size_t
        cls.lib.bm_net_read.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        cls.lib.bm_net_read.restype = ctypes.c_long
        cls.lib.bm_net_write.argtypes = [ctypes.c_char_p, ctypes.c_size_t]

    def setUp(self):
        self.lib.bm_net_test_reset(LOCAL_MAC)

    def take_tx(self):
        buffer = ctypes.create_string_buffer(1600)
        size = self.lib.bm_net_test_take_tx(buffer, len(buffer))
        return buffer.raw[:size]

    def receive(self, frame):
        self.lib.bm_net_test_receive(frame, len(frame))
        return self.take_tx()

    def request(self, text, mac=HOST_MAC, source_port=23000):
        return self.receive(ethernet(0x0800, ipv4(17, udp(text, source_port=source_port)), source=mac))

    def udp_payload(self, reply):
        self.assertGreaterEqual(len(reply), 42)
        self.assertEqual(reply[:6], HOST_MAC)
        self.assertEqual(reply[6:12], LOCAL_MAC)
        self.assertEqual(checksum(reply[14:34]), 0)
        self.assertEqual(reply[23], 17)
        length = struct.unpack_from('!H', reply, 38)[0]
        self.assertEqual(len(reply), 34 + length)
        pseudo = LOCAL_IP + HOST_IP + struct.pack('!BBH', 0, 17, length)
        self.assertEqual(checksum(pseudo + reply[34:]), 0)
        return reply[42:]

    def test_arp_reply_has_real_guest_mac_and_ipv4(self):
        arp = struct.pack('!HHBBH6s4s6s4s', 1, 0x0800, 6, 4, 1, HOST_MAC,
                          HOST_IP, b'\0' * 6, LOCAL_IP)
        reply = self.receive(ethernet(0x0806, arp, destination=b'\xff' * 6))
        self.assertEqual(reply[:12], HOST_MAC + LOCAL_MAC)
        self.assertEqual(reply[20:22], b'\0\2')
        self.assertEqual(reply[22:32], LOCAL_MAC + LOCAL_IP)
        self.assertEqual(reply[32:42], HOST_MAC + HOST_IP)
        self.assertFalse(self.receive(ethernet(0x0806, arp[:-1])))
        altered = bytearray(arp)
        altered[10] ^= 1
        self.assertFalse(self.receive(ethernet(0x0806, bytes(altered))))

    def test_icmp_echo_reuses_payload_and_checksums(self):
        message = bytearray(struct.pack('!BBHHH', 8, 0, 0, 17, 5) + b'odd payload!x')
        struct.pack_into('!H', message, 2, checksum(message))
        reply = self.receive(ethernet(0x0800, ipv4(1, message)))
        self.assertEqual(reply[:12], HOST_MAC + LOCAL_MAC)
        self.assertEqual(checksum(reply[14:34]), 0)
        self.assertEqual(reply[34], 0)
        self.assertEqual(checksum(reply[34:]), 0)
        self.assertEqual(reply[38:], message[4:])
        message[-1] ^= 1
        self.assertFalse(self.receive(ethernet(0x0800, ipv4(1, message))))

    def test_udp_management_and_explicit_console_attachment(self):
        self.assertEqual(self.udp_payload(self.request(b'ping\n')), b'pong\n')
        self.assertIn(b'no TCP/TLS/auth', self.udp_payload(self.request(b'status')))
        self.assertIn(b'help status', self.udp_payload(self.request(b'help')))
        self.assertIn(b'not attached', self.udp_payload(self.request(b'input run\n')))
        self.assertIn(b'OK attached', self.udp_payload(self.request(b'attach')))
        self.assertIn(b'OK input queued', self.udp_payload(self.request(b'input hello\n')))
        buffer = ctypes.create_string_buffer(128)
        count = self.lib.bm_net_read(buffer, len(buffer))
        self.assertEqual(buffer.raw[:count], b'hello\n')
        self.assertEqual(self.lib.bm_net_read(buffer, len(buffer)), -11)
        self.lib.bm_net_write(b'actual stdout\n', 14)
        self.assertEqual(self.udp_payload(self.take_tx()), b'actual stdout\n')
        self.assertIn(b'OK detached', self.udp_payload(self.request(b'detach')))
        self.lib.bm_net_write(b'no peer', 7)
        self.assertFalse(self.take_tx())

    def test_console_peer_cannot_be_replaced_or_spoofed_by_other_endpoint(self):
        self.request(b'attach')
        self.assertIn(b'console busy', self.udp_payload(self.request(b'attach', source_port=23001)))
        self.assertIn(b'not attached', self.udp_payload(self.request(b'input intrude\n', source_port=23001)))
        self.assertIn(b'not attached', self.udp_payload(self.request(b'detach', source_port=23001)))
        buffer = ctypes.create_string_buffer(16)
        self.assertEqual(self.lib.bm_net_read(buffer, len(buffer)), -11)
        self.assertIn(b'OK input queued', self.udp_payload(self.request(b'input owner\n')))
        count = self.lib.bm_net_read(buffer, len(buffer))
        self.assertEqual(buffer.raw[:count], b'owner\n')

    def test_bad_lengths_checksums_destination_and_fragments_are_silent(self):
        good = ethernet(0x0800, ipv4(17, udp(b'ping')))
        requests = [good[:index] for index in range(len(good))]
        corrupted = bytearray(good); corrupted[24] ^= 1; requests.append(corrupted)
        corrupted = bytearray(good); corrupted[-1] ^= 1; requests.append(corrupted)
        requests += [ethernet(0x0800, ipv4(17, udp(b'ping'), flags=0x2000)),
                     ethernet(0x0800, ipv4(17, udp(b'ping'), flags=1)),
                     ethernet(0x0800, ipv4(17, udp(b'ping'), destination=HOST_IP)),
                     ethernet(0x0800, ipv4(17, udp(b'ping', destination_port=7778))),
                     ethernet(0x0800, ipv4(17, udp(b'ping')), source=b'\xff' * 6),
                     ethernet(0x0800, ipv4(17, udp(b'ping')), destination=HOST_MAC),
                     b'x' * 1600]
        for request in requests:
            with self.subTest(length=len(request)):
                self.assertFalse(self.receive(bytes(request)))

    def test_ring_overflow_is_rejected_without_partial_input_and_recovers(self):
        self.request(b'attach')
        chunk = b'x' * 1200
        for _ in range(3):
            self.assertIn(b'OK input', self.udp_payload(self.request(b'input ' + chunk)))
        self.assertIn(b'buffer full', self.udp_payload(self.request(b'input ' + chunk)))
        buffer = ctypes.create_string_buffer(4096)
        count = self.lib.bm_net_read(buffer, len(buffer))
        self.assertEqual(count, 3600)
        self.assertEqual(buffer.raw[:count], b'x' * 3600)
        self.assertIn(b'OK input', self.udp_payload(self.request(b'input after\n')))
        count = self.lib.bm_net_read(buffer, len(buffer))
        self.assertEqual(buffer.raw[:count], b'after\n')

    def test_ipv4_udp_zero_checksum_is_supported(self):
        reply = self.receive(ethernet(0x0800, ipv4(17, udp(b'ping', checked=False))))
        self.assertEqual(self.udp_payload(reply), b'pong\n')


if __name__ == '__main__':
    unittest.main()
