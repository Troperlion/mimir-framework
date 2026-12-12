#!/usr/bin/env python3
"""Boot the real e1000 driver; inject Ethernet only through a private socketpair.

QEMU has no user/tap networking and cannot reach any physical network. Its
socket backend carries length-prefixed raw Ethernet frames to this process.
"""
import importlib.util
import os
from pathlib import Path
import select
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('mimir_test_network_packets', HERE / 'test_network.py')
packets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packets)


class NetworkDriverTests(unittest.TestCase):
    @unittest.skipUnless(all(shutil.which(name) for name in ('g++', 'ld', 'objcopy', 'nm', 'nasm', 'qemu-system-x86_64')),
                         'C++/binutils/NASM/QEMU required')
    def test_native_e1000_dma_arp_icmp_and_console(self):
        # Some execution sandboxes forbid even getsockopt on private Unix
        # sockets. Distinguish that environmental restriction from a driver
        # failure; the same test runs normally with local IPC permission.
        check_socket, check_peer = socket.socketpair()
        with check_socket, check_peer:
            try:
                check_socket.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE)
            except PermissionError:
                self.skipTest('Sandbox blocks Unix socket inspection; rerun with local IPC permission')
        with tempfile.TemporaryDirectory(prefix='mimir-native-e1000-') as name:
            out = Path(name)
            bare = ROOT / 'examples/arcade/baremetal'
            objects = []
            for source in (bare / 'runtime/boot.S', HERE / 'network_driver.cpp', HERE.parent / 'runtime/net.cpp'):
                obj = out / (source.stem + '.o')
                subprocess.run(['g++', '-c', str(source), '-o', str(obj), '-m64', '-ffreestanding',
                                '-fno-builtin', '-fno-exceptions', '-fno-rtti', '-fno-stack-protector',
                                '-fno-pie', '-mno-red-zone', '-mgeneral-regs-only', '-mcmodel=small',
                                '-O2', '-std=c++17'], check=True, capture_output=True, text=True)
                objects.append(obj)
            kernel, flat = out / 'net.elf', out / 'net.bin'
            subprocess.run(['ld', '-nostdlib', '-z', 'max-page-size=0x1000', '-T',
                            str(bare / 'runtime/kernel.ld'), '-o', str(kernel), *map(str, objects)],
                           check=True, capture_output=True, text=True)
            subprocess.run(['objcopy', '-O', 'binary', str(kernel), str(flat)], check=True)
            symbols = subprocess.check_output(['nm', '-n', str(kernel)], text=True)
            entry = next(int(line.split()[0], 16) for line in symbols.splitlines() if line.split()[-1] == '_start')
            binary = flat.read_bytes()
            (out / 'layout.inc').write_text(
                f'%define KERNEL_ENTRY 0x{entry:x}\n%define KERNEL_SECTORS {(len(binary)+511)//512}\n'
                '%define APP_SECTORS 0\n%define APP_SIZE 0\n%define ASSET_SECTORS 0\n'
                '%define ASSET_SIZE 0\n%define BOOT_ARG_SIZE 1\n%define BOOT_ARG_BYTES 0\n')
            boot, stage = out / 'boot.bin', out / 'stage.bin'
            subprocess.run(['nasm', '-f', 'bin', str(bare / 'boot/bios.asm'), '-o', str(boot)], check=True)
            subprocess.run(['nasm', '-f', 'bin', '-I', str(out) + '/', str(bare / 'boot/bios_stage2.asm'),
                            '-o', str(stage)], check=True)
            image = out / 'net.img'
            image.write_bytes(boot.read_bytes() + stage.read_bytes() + binary + b'\0' * (-len(binary) % 512))
            log = out / 'serial.log'
            host, guest = socket.socketpair()
            self.addCleanup(host.close)
            self.addCleanup(guest.close)
            command = ['qemu-system-x86_64', '-m', '128', '-cpu', 'qemu64', '-no-reboot', '-display', 'none',
                       '-serial', 'file:' + str(log), '-device', 'isa-debug-exit,iobase=0xf4,iosize=0x04',
                       '-drive', f'file={image},format=raw,if=ide,index=0',
                       '-netdev', f'socket,id=mimir,fd={guest.fileno()}',
                       '-device', 'e1000,netdev=mimir,mac=52:54:00:12:34:56']
            process = subprocess.Popen(command, pass_fds=(guest.fileno(),), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            guest.close()
            pending = bytearray()

            def receive_frame(timeout=5):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    if len(pending) >= 4:
                        size = struct.unpack_from('!I', pending)[0]
                        self.assertLessEqual(size, 65536)
                        if len(pending) >= 4 + size:
                            frame = bytes(pending[4:4+size]); del pending[:4+size]; return frame
                    if process.poll() is not None:
                        self.fail('QEMU stopped: ' + (log.read_text() if log.exists() else '') + process.stderr.read().decode())
                    if select.select([host], [], [], .05)[0]:
                        chunk = host.recv(65536)
                        if not chunk: self.fail('QEMU network socket closed')
                        pending.extend(chunk)
                self.fail('e1000 reply timeout: ' + (log.read_text() if log.exists() else 'no serial'))

            def send_frame(frame):
                host.sendall(struct.pack('!I', len(frame)) + frame)

            def udp_request(text):
                send_frame(packets.ethernet(0x0800, packets.ipv4(17, packets.udp(text))))
                return receive_frame()

            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    output = log.read_text() if log.exists() else ''
                    if 'NATIVE_E1000_READY' in output: break
                    if process.poll() is not None: self.fail(output + process.stderr.read().decode())
                    time.sleep(.025)
                else:
                    self.fail('Driver initialization timeout: ' + output)
                # Reset link establishment settles asynchronously in QEMU.
                time.sleep(.6)
                arp = struct.pack('!HHBBH6s4s6s4s', 1, 0x0800, 6, 4, 1, packets.HOST_MAC,
                                  packets.HOST_IP, b'\0' * 6, packets.LOCAL_IP)
                send_frame(packets.ethernet(0x0806, arp, destination=b'\xff' * 6))
                reply = receive_frame()
                self.assertEqual(reply[20:22], b'\0\2')
                self.assertEqual(reply[22:32], packets.LOCAL_MAC + packets.LOCAL_IP)
                echo = bytearray(struct.pack('!BBHHH', 8, 0, 0, 31, 2) + b'native DMA proof')
                struct.pack_into('!H', echo, 2, packets.checksum(echo))
                send_frame(packets.ethernet(0x0800, packets.ipv4(1, echo)))
                reply = receive_frame()
                self.assertEqual(reply[34], 0)
                self.assertEqual(reply[38:34 + len(echo)], echo[4:])
                self.assertEqual(packets.checksum(reply[34:34 + len(echo)]), 0)
                self.assertIn(b'pong\n', udp_request(b'ping'))
                self.assertIn(b'OK attached', udp_request(b'attach'))
                self.assertIn(b'OK input queued', udp_request(b'input driver-proof\n'))
                self.assertIn(b'driver-proof\n', receive_frame())
                udp_request(b'input exit\n')
                self.assertEqual(process.wait(timeout=5), 1)
                output = log.read_text()
                self.assertIn('NATIVE_E1000_STDIN_OK', output)
                self.assertIn('NATIVE_E1000_DRIVER_OK', output)
                print('MIMIR_NATIVE_E1000_QEMU_OK PCI DMA ARP ICMP UDP stdin stdout isolated_socketpair')
            finally:
                if process.poll() is None: process.kill(); process.wait(timeout=3)
                process.stdout.close(); process.stderr.close()


if __name__ == '__main__':
    unittest.main()
