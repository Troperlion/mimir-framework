#!/usr/bin/env python3
"""Exercise the real ten-game Arcade payload through QEMU PS/2 input.

Uses monitor pipes rather than network or UNIX sockets. The packaged BIOS image
and storage are copied into a temporary directory, so no user profiles change.
"""
import argparse
import binascii
import hashlib
import json
import os
import runpy
from pathlib import Path
import selectors
import shutil
import struct
import subprocess
import tempfile
import time
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def wait_for(condition, deadline, description, process=None):
    while time.monotonic() < deadline:
        result = condition()
        if result:
            return result
        if process is not None and process.poll() is not None:
            raise AssertionError(f'QEMU exited early ({process.returncode}) while waiting for {description}')
        time.sleep(0.1)
    raise TimeoutError(f'Timed out waiting for {description}')


def read_ppm(path):
    data = path.read_bytes()
    position = 0
    tokens = []
    while len(tokens) < 4:
        while data[position:position + 1].isspace():
            position += 1
        if data[position] == 35:
            position = data.index(b'\n', position) + 1
            continue
        start = position
        while position < len(data) and not data[position:position + 1].isspace():
            position += 1
        tokens.append(data[start:position])
    assert tokens[0] == b'P6' and tokens[3] == b'255', tokens
    # PPM has a single whitespace character between maxval and binary raster.
    position += 1
    width, height = int(tokens[1]), int(tokens[2])
    pixels = data[position:]
    assert len(pixels) == width * height * 3, (len(pixels), width, height)
    return width, height, pixels


def write_png(path, width, height, pixels):
    def chunk(kind, payload):
        return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', binascii.crc32(kind + payload))
    raw = b''.join(b'\0' + pixels[y * width * 3:(y + 1) * width * 3] for y in range(height))
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


class Monitor:
    def __init__(self, process):
        self.process = process
        self.selector = selectors.DefaultSelector()
        self.selector.register(process.stdout, selectors.EVENT_READ)
        self.buffer = bytearray()
        self.drain(0.5)

    def drain(self, duration):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            for key, _ in self.selector.select(min(0.05, max(0, deadline - time.monotonic()))):
                chunk = os.read(key.fd, 65536)
                if chunk:
                    self.buffer.extend(chunk)
                else:
                    return

    def command(self, value, delay=0.15):
        if self.process.poll() is not None:
            raise AssertionError(f'QEMU exited before monitor command {value!r}')
        self.process.stdin.write((value + '\n').encode())
        self.process.stdin.flush()
        self.drain(delay)

    def key(self, key):
        self.command(f'sendkey {key} 60', 0.18)

    def screenshot(self, path):
        path.unlink(missing_ok=True)
        self.command(f'screendump {path}', 0.3)
        wait_for(lambda: path.exists() and path.stat().st_size > 64, time.monotonic() + 4, 'screendump', self.process)
        return read_ppm(path)


def run_firmware(firmware, build, evidence, timeout, hold):
    evidence.mkdir(parents=True, exist_ok=True)
    for name in ['startup.ppm', 'selecting.ppm', 'mouse.ppm', 'mouse.png', 'report.json', 'serial.log', 'monitor.log'] + [f'f{i:02d}.{extension}' for i in range(1,11) for extension in ['ppm','png']]:
        (evidence / name).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'mimir-arcade-{firmware}-') as temporary:
        temporary = Path(temporary)
        serial = evidence / 'serial.log'
        command = ['qemu-system-x86_64', '-m', '2048', '-cpu', 'max', '-no-reboot', '-display', 'none',
                   '-serial', f'file:{serial}', '-monitor', 'stdio',
                   '-device', 'isa-debug-exit,iobase=0xf4,iosize=0x04']
        if firmware == 'bios':
            disk = temporary / 'bios.bin'
            shutil.copyfile(build / 'arcade-bios.bin', disk)
            command += ['-drive', f'file={disk},format=raw,if=ide,index=0']
        else:
            variables = temporary / 'OVMF_VARS.fd'
            shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd', variables)
            storage = temporary / 'storage.img'
            # Start with a blank profile for deterministic model evidence.
            with storage.open('wb') as stream:
                stream.truncate(256 * 1024 * 1024)
            # Preserve a blank profile while honoring the runtime's explicit
            # opt-in marker; never permit arbitrary primary-disk writes.
            runpy.run_path(str(HERE.parent / 'build.py'))['initialize_volume'](storage)
            command += ['-drive', 'if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd',
                        '-drive', f'if=pflash,format=raw,file={variables}',
                        '-drive', f'file=fat:{build / "efi"},format=raw,if=virtio,readonly=on',
                        '-drive', f'file={storage},format=raw,if=ide,index=0']
        print(f'{firmware}: booting native payload', flush=True)
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        monitor = Monitor(process)
        deadline = time.monotonic() + timeout
        try:
            wait_for(lambda: serial.exists() and b'BAREMETAL_PAYLOAD' in serial.read_bytes(), deadline, 'native ELF entry', process)
            # The payload may initialize the common model after its entry log.
            # Wait until the framebuffer contains an actual rich UI, not BIOS.
            def ready():
                width, height, pixels = monitor.screenshot(evidence / 'startup.ppm')
                colors = {pixels[i:i + 3] for i in range(0, len(pixels), 3)}
                return len(colors) > 100 and width >= 640 and height >= 480
            wait_for(ready, deadline, 'rendered Arcade UI', process)
            hashes = []
            for game in range(1, 11):
                monitor.key(f'f{game}')
                # TCG can spend seconds in genuine board reflection. Do not
                # mistake a queued key for an already rendered game switch.
                def selected():
                    width, height, pixels = monitor.screenshot(evidence / 'selecting.ppm')
                    scale = min(width / 1280, height / 820)
                    x = int((width - 1280 * scale) / 2 + (420 + (game - 1) * 82 + 5) * scale)
                    y = int((height - 820 * scale) / 2 + 41 * scale)
                    offset = (y * width + x) * 3
                    return pixels[offset:offset + 3] == bytes((25, 61, 70))
                wait_for(selected, deadline, f'F{game} highlighted game selector', process)
                # Exercise single-step on the action games and Reversi.
                # Opening chess/Go reflection is covered by native self-tests;
                # this smoke keeps their real view selection/pause bounded.
                if game >= 6:
                    monitor.key('s')
                    monitor.key('s')
                # Exercise pause/resume while keeping final state running.
                monitor.key('spc')
                monitor.key('spc')
                end = time.monotonic() + hold
                while time.monotonic() < end:
                    monitor.drain(0.1)
                    if process.poll() is not None:
                        raise AssertionError(f'QEMU exited during F{game}')
                width, height, pixels = monitor.screenshot(evidence / f'f{game:02d}.ppm')
                write_png(evidence / f'f{game:02d}.png', width, height, pixels)
                hashes.append(hashlib.sha256(pixels).hexdigest())
                print(f'{firmware}: F{game} rendered', flush=True)
            assert len(set(hashes)) == 10, 'Game selector did not produce ten distinct rendered views'
            # The runtime centers its PS/2 cursor at boot. Move that real
            # pointer onto the F1 selector and click it, proving mouse input
            # reaches the same game-selection path as keyboard events.
            scale = min(width / 1280, height / 820)
            target_x = int((width - 1280 * scale) / 2 + 460 * scale)
            target_y = int((height - 820 * scale) / 2 + 59 * scale)
            dx, dy = target_x - width // 2, target_y - height // 2
            steps = max(1, (max(abs(dx), abs(dy)) + 79) // 80)
            previous_x = previous_y = 0
            for index in range(1, steps + 1):
                current_x, current_y = round(dx * index / steps), round(dy * index / steps)
                monitor.command(f'mouse_move {current_x - previous_x} {current_y - previous_y}')
                previous_x, previous_y = current_x, current_y
            monitor.command('mouse_button 1')
            monitor.command('mouse_button 0')
            game = 1
            wait_for(selected, deadline, 'PS/2 mouse selecting F1', process)
            width, height, pixels = monitor.screenshot(evidence / 'mouse.ppm')
            write_png(evidence / 'mouse.png', width, height, pixels)
            monitor.key('esc')
            while process.poll() is None and time.monotonic() < deadline:
                monitor.drain(0.2)
            assert process.poll() == 1, (process.poll(), monitor.buffer[-2000:].decode(errors='replace'))
            text = serial.read_text(errors='replace')
            reports = [json.loads(line.split('ARCADE_PLAY_COMPLETE ', 1)[1]) for line in text.splitlines() if 'ARCADE_PLAY_COMPLETE ' in line]
            assert reports, text[-4000:]
            report = reports[-1]
            assert report['switches'] >= 10, report
            assert len(report['board_sessions']) == 4, 'All four board games must have been instantiated'
            common = report['shared_model']
            assert common['updates'] > 0 and common['optimizer_step'] == common['updates'], common
            assert common['fingerprint'] != common['initial_fingerprint'], 'No model weights changed'
            assert 'BAREMETAL_FAULT' not in text and 'BAREMETAL_EXIT 0' in text, text[-2000:]
            (evidence / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print(f'{firmware.upper()}_ARCADE_UI_OK ten_views switches={report["switches"]} updates={common["updates"]} exit=0', flush=True)
        finally:
            if process.poll() is None:
                monitor.command('info registers', 0.1)
            (evidence / 'monitor.log').write_bytes(monitor.buffer)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            monitor.selector.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build-arcade-baremetal')
    parser.add_argument('--firmware', choices=['bios', 'uefi', 'both'], default='both')
    parser.add_argument('--evidence-dir', type=Path, default=Path('/tmp/mimir-arcade-boot-graphics'))
    parser.add_argument('--skip-build', action='store_true', help='Use an already packaged interactive image without changing boot args')
    parser.add_argument('--skip-payload-build', action='store_true', help='Repackage an already built native payload')
    parser.add_argument('--timeout', type=float, default=240)
    parser.add_argument('--hold', type=float, default=1.5, help='Seconds to keep each real game active')
    args = parser.parse_args()
    build = args.build_dir.resolve()
    if not args.skip_build:
        command = ['python3', str(HERE.parent / 'build.py'), '--build-dir', str(build), '--build-only']
        if args.skip_payload_build:
            command.append('--skip-payload-build')
        subprocess.run(command, check=True)
    for firmware in ['bios', 'uefi'] if args.firmware == 'both' else [args.firmware]:
        run_firmware(firmware, build, args.evidence_dir.resolve() / firmware, args.timeout, args.hold)


if __name__ == '__main__':
    main()
