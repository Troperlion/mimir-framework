#!/usr/bin/env python3
"""Exercise real UEFI USB input without a PS/2 controller, then render Arcade.

The probe is a tiny freestanding ELF using the same platform syscalls as Arcade.
Only temporary image files are attached to QEMU; host devices and user profiles
are never opened. QMP uses stdin/stdout pipes rather than network/UNIX sockets.
"""
import argparse
import json
import os
from pathlib import Path
import re
import runpy
import selectors
import shutil
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EVENT = re.compile(r'INPUT_DIAG kind=(\d+) code=(\d+) x=(\d+) y=(\d+) value=(-?\d+)')
READY = re.compile(r'INPUT_DIAG READY width=(\d+) height=(\d+)')
KEYS = [('a', 0x1e), ('m', 0x32), ('s', 0x1f), ('r', 0x13), ('f', 0x21), ('tab', 0x0f),
        ('spc', 0x39), ('f1', 0x3b), ('f6', 0x40), ('f10', 0x44),
        ('left', 0x14b), ('up', 0x148)]

PROBE = r'''
// SPDX-License-Identifier: GPL-2.0-only
#include <stdint.h>
#include <stddef.h>
struct Framebuffer {
    uint64_t address;
    uint32_t width, height, pitch, bpp;
    uint8_t red, green, blue, reserved;
    uint32_t version;
};
struct Event {
    uint32_t kind, code;
    int32_t x, y, value;
    uint32_t reserved;
};
static_assert(sizeof(Framebuffer) == 32);
static_assert(offsetof(Framebuffer, width) == 8 && offsetof(Framebuffer, height) == 12);
static_assert(offsetof(Framebuffer, pitch) == 16 && offsetof(Framebuffer, bpp) == 20);
static_assert(offsetof(Framebuffer, version) == 28);
static_assert(sizeof(Event) == 24);
static long call(long number, long a = 0, long b = 0, long c = 0) {
    long result;
    asm volatile("syscall" : "=a"(result)
                 : "a"(number), "D"(a), "S"(b), "d"(c)
                 : "rcx", "r11", "memory");
    return result;
}
static void text(const char *s) {
    size_t n = 0;
    while (s[n]) ++n;
    call(1, 1, (long)s, n);
}
static void number(int64_t value) {
    char digits[24]; unsigned size = 0;
    if (value < 0) { text("-"); value = -value; }
    do { digits[size++] = char('0' + value % 10); value /= 10; } while (value);
    while (size) call(1, 1, (long)&digits[--size], 1);
}
[[noreturn]] static void leave(long status) {
    call(60, status);
    for (;;) {}
}
extern "C" void _start() {
    Framebuffer fb{};
    const long fb_status = call(0x4d00, (long)&fb);
    text("INPUT_DIAG FB result="); number(fb_status);
    text(" address="); number(int64_t(fb.address));
    text(" width="); number(fb.width); text(" height="); number(fb.height);
    text(" pitch="); number(fb.pitch); text(" bpp="); number(fb.bpp);
    text(" version="); number(fb.version); text("\n");
    if (fb_status || !fb.address || fb.bpp != 32) {
        text("INPUT_DIAG FRAMEBUFFER_FAILED\n"); leave(10);
    }
    text("INPUT_DIAG READY width="); number(fb.width);
    text(" height="); number(fb.height); text("\n");
    bool held[512]{}, released[512]{};
    bool chord = false, moved = false, left = false, right = false, complete = false;
    int32_t last_x = int32_t(fb.width / 2), last_y = int32_t(fb.height / 2);
    const uint32_t required[] = {0x1e, 0x32, 0x1f, 0x13, 0x21, 0x0f, 0x39,
                                 0x3b, 0x40, 0x44, 0x14b, 0x148};
    for (;;) {
        Event ev{};
        long result = call(0x4d01, (long)&ev);
        if (result < 0) { text("INPUT_DIAG POLL_FAILED\n"); leave(11); }
        if (!result) continue;
        text("INPUT_DIAG kind="); number(ev.kind); text(" code="); number(ev.code);
        text(" x="); number(ev.x); text(" y="); number(ev.y);
        text(" value="); number(ev.value); text("\n");
        if (ev.kind == 1 || ev.kind == 2) {
            if (ev.code >= 512) { text("INPUT_DIAG INVALID_KEY\n"); leave(12); }
            if (ev.kind == 1) held[ev.code] = true;
            else { released[ev.code] = held[ev.code]; held[ev.code] = false; }
            if (held[0x2a] && held[0x1f]) chord = true;
            if (ev.code == 1 && ev.kind == 1) {
                text(complete ? "INPUT_DIAG EXIT_OK\n" : "INPUT_DIAG EARLY_EXIT\n");
                leave(complete ? 0 : 13);
            }
        }
        if (ev.kind >= 3 && ev.kind <= 5) {
            if (ev.x < 0 || ev.y < 0 || uint32_t(ev.x) >= fb.width || uint32_t(ev.y) >= fb.height) {
                text("INPUT_DIAG POINTER_OUT_OF_BOUNDS\n"); leave(14);
            }
            if (ev.kind == 3 && (ev.x != last_x || ev.y != last_y)) moved = true;
            if (ev.kind == 5 && ev.code == 0) left = true;
            if (ev.kind == 5 && ev.code == 1) right = true;
            last_x = ev.x; last_y = ev.y;
        }
        bool keys_done = true;
        for (auto key : required) keys_done = keys_done && released[key];
        if (!complete && keys_done && chord && moved && left && right) {
            complete = true;
            text("INPUT_DIAG USB_INPUT_OK real_key_release=1 chord=1 pointer=1 buttons=1\n");
        }
    }
}
'''


class Qmp:
    """One QMP connection on QEMU's standard input/output, with bounded reads."""
    def __init__(self, process, log):
        self.process, self.log = process, log
        self.selector = selectors.DefaultSelector()
        self.selector.register(process.stdout, selectors.EVENT_READ)
        self.buffer = bytearray()
        self.sequence = 0
        greeting = self.message(time.monotonic() + 10)
        if 'QMP' not in greeting:
            raise RuntimeError(f'QMP greeting missing: {greeting}')
        self.execute('qmp_capabilities')

    def message(self, deadline):
        while True:
            if b'\n' in self.buffer:
                line, _, self.buffer = self.buffer.partition(b'\n')
                if line.strip():
                    result = json.loads(line)
                    self.log.write(json.dumps(result) + '\n')
                    self.log.flush()
                    return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Timed out waiting for QMP response')
            for key, _ in self.selector.select(min(0.1, remaining)):
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    raise RuntimeError(f'QMP closed (QEMU exit={self.process.poll()})')
                self.buffer.extend(chunk)

    def execute(self, command, arguments=None):
        self.sequence += 1
        request = {'execute': command, 'id': self.sequence}
        if arguments is not None:
            request['arguments'] = arguments
        self.log.write('SEND ' + json.dumps(request) + '\n')
        self.log.flush()
        self.process.stdin.write((json.dumps(request) + '\n').encode())
        self.process.stdin.flush()
        deadline = time.monotonic() + 10
        while True:
            result = self.message(deadline)
            if result.get('id') == self.sequence:
                if 'error' in result:
                    raise RuntimeError(f'QMP {command}: {result["error"]}')
                return result.get('return')

    def input(self, events):
        self.execute('input-send-event', {'events': events})

    def key(self, qcode, down):
        self.input([{'type': 'key', 'data': {
            'down': down, 'key': {'type': 'qcode', 'data': qcode}}}])

    def tap(self, qcode):
        self.key(qcode, True)
        time.sleep(0.15)
        self.key(qcode, False)

    def button(self, button, down):
        self.input([{'type': 'btn', 'data': {'down': down, 'button': button}}])

    def move(self, absolute, x, y):
        kind = 'abs' if absolute else 'rel'
        self.input([{'type': kind, 'data': {'axis': 'x', 'value': x}},
                    {'type': kind, 'data': {'axis': 'y', 'value': y}}])

    def screenshot(self, path):
        self.execute('screendump', {'filename': str(path)})

    def close(self):
        self.selector.close()


def wait_for(predicate, deadline, description, process):
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        serial = getattr(process, 'usb_serial_log', None)
        if serial:
            text = serial_text(serial)
            fatal = ('BAREMETAL_FAULT', 'arena_reservation_failed',
                     'UEFI_RESERVE fixed_app_failed', 'UEFI_RESERVE dynamic_failed',
                     'INPUT_DIAG FRAMEBUFFER_FAILED', 'INPUT_DIAG POLL_FAILED',
                     'INPUT_DIAG INVALID_KEY', 'INPUT_DIAG POINTER_OUT_OF_BOUNDS')
            if any(marker in text for marker in fatal):
                raise RuntimeError(f'Runtime failed while waiting for {description}:\n{text[-4000:]}')
        if process.poll() is not None:
            raise RuntimeError(f'QEMU exited ({process.returncode}) while waiting for {description}')
        time.sleep(0.04)
    raise TimeoutError(f'Timed out waiting for {description}')


def serial_text(path):
    return path.read_text(errors='replace') if path.exists() else ''


def events(path):
    return [tuple(map(int, match.groups())) for match in EVENT.finditer(serial_text(path))]


def build_probe(build, directory):
    source = directory / 'probe.cpp'
    source.write_text(PROBE)
    payload = directory / 'input-probe.elf'
    subprocess.run(['g++', '-std=c++17', '-O2', '-ffreestanding', '-fno-builtin',
                    '-fno-exceptions', '-fno-rtti', '-fno-stack-protector', '-fno-pie',
                    '-mgeneral-regs-only', '-nostdlib', '-static', '-no-pie',
                    '-Wl,-Ttext-segment=0x2000000', '-Wl,-e,_start',
                    str(source), '-o', str(payload)], check=True)
    cfg = directory / 'grub.cfg'
    cfg.write_text('set timeout=0\n'
                   'set gfxmode=1920x1080x32,1600x900x32,1280x1024x32,1280x800x32,1024x768x32,auto\n'
                   'set gfxpayload=keep\ninsmod all_video\nterminal_output gfxterm\n'
                   'multiboot2 (memdisk)/boot/kernel.bin arcade-input-probe\n'
                   'module2 (memdisk)/boot/probe.elf app\n'
                   'module2 (memdisk)/boot/assets.img fs\nboot\n')
    efi = directory / 'efi/EFI/BOOT/BOOTX64.EFI'
    efi.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['grub-mkstandalone', '-O', 'x86_64-efi', '-o', str(efi),
                    '--modules=multiboot2 all_video gfxterm normal',
                    f'boot/grub/grub.cfg={cfg}', f'boot/kernel.bin={build / "arcade-loader.bin"}',
                    f'boot/probe.elf={payload}', f'boot/assets.img={build / "assets.img"}'], check=True)
    return directory / 'efi'


def start_qemu(efi, directory, variant, *, ps2=False):
    variables = directory / 'OVMF_VARS.fd'
    shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd', variables)
    serial = directory / 'serial.log'
    serial.write_text('')
    command = ['qemu-system-x86_64', '-machine', f'q35,i8042={"on" if ps2 else "off"},usb=off',
               '-m', '2048', '-cpu', 'max', '-display', 'none', '-nic', 'none',
               '-no-reboot', '-monitor', 'none', '-qmp', 'stdio',
               '-serial', f'file:{serial}',
               '-device', 'isa-debug-exit,iobase=0xf4,iosize=0x04',
               '-drive', 'if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd',
               '-drive', f'if=pflash,format=raw,file={variables}',
               '-device', 'qemu-xhci,id=xhci',
               '-drive', f'if=none,id=boot,format=raw,readonly=on,file=fat:{efi}',
               '-device', 'usb-storage,drive=boot,bus=xhci.0,port=1,bootindex=1']
    if variant == 'hub':
        command += ['-device', 'usb-hub,bus=xhci.0,port=2',
                    '-device', 'usb-kbd,id=usb_keyboard,bus=xhci.0,port=2.1',
                    '-device', 'usb-mouse,bus=xhci.0,port=2.2']
    else:
        command += ['-device', 'usb-kbd,id=usb_keyboard,bus=xhci.0,port=2',
                    '-device', f'usb-{"tablet" if variant == "tablet" else "mouse"},bus=xhci.0,port=3']
    (directory / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
    error = (directory / 'qemu-stderr.log').open('wb')
    log = (directory / 'qmp.log').open('w')
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error)
    process.usb_serial_log = serial
    try:
        qmp = Qmp(process, log)
    except Exception:
        process.terminate()
        process.wait(timeout=5)
        error.close()
        log.close()
        raise
    return process, qmp, serial, error, log


def finish_qemu(process, qmp, error, log):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    qmp.close()
    error.close()
    log.close()


def failure_evidence(process, qmp, directory):
    if process.poll() is not None:
        return
    try:
        qmp.screenshot(directory / 'failure.ppm')
        registers = qmp.execute('human-monitor-command', {'command-line': 'info registers'})
        (directory / 'failure-registers.txt').write_text(registers)
    except (OSError, RuntimeError, TimeoutError):
        # Keep the original assertion/timeout and the already saved serial log.
        pass


def check_probe(efi, directory, variant, timeout, min_width, layout, require_tablet):
    directory.mkdir(parents=True, exist_ok=True)
    process, qmp, serial, error, log = start_qemu(efi, directory, variant)
    deadline = time.monotonic() + timeout
    try:
        match = wait_for(lambda: READY.search(serial_text(serial)), deadline,
                         'UEFI USB probe readiness', process)
        width, height = map(int, match.groups())
        assert width >= min_width and height >= 720, (width, height)
        assert 'EFI_INPUT_READY' in serial_text(serial), serial_text(serial)[-2000:]
        firmware_log = serial_text(serial)
        if (variant == 'tablet' and 'BAREMETAL_USB generic_pointer_ready' not in firmware_log and
                re.search(r'BAREMETAL_EFI absolute_pointers=0(?:\r?\n|$)', firmware_log)):
            reason = 'Neither a raw USB pointer nor EFI_ABSOLUTE_POINTER_PROTOCOL is available for the tablet'
            if require_tablet:
                raise RuntimeError(reason)
            report = {'variant': variant, 'supported': False, 'reason': reason,
                      'width': width, 'height': height, 'ps2_controller': False}
            (directory / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print(f'UEFI_USB_INPUT_UNSUPPORTED tablet: {reason}', flush=True)
            return report
        for qcode, code in KEYS:
            if layout == 'fr':
                qcode = {'a': 'q', 'm': 'semicolon'}.get(qcode, qcode)
            start = len(events(serial))
            qmp.key(qcode, True)
            wait_for(lambda: any(e[:2] == (1, code) for e in events(serial)[start:]),
                     deadline, f'{qcode} USB key-down', process)
            # A held key must not acquire a synthetic key-up between reports.
            time.sleep(0.16)
            assert not any(e[:2] == (2, code) for e in events(serial)[start:]), qcode
            qmp.key(qcode, False)
            wait_for(lambda: any(e[:2] == (2, code) for e in events(serial)[start:]),
                     deadline, f'{qcode} USB key-up', process)
        chord_start = len(events(serial))
        qmp.key('shift', True)
        qmp.key('s', True)
        wait_for(lambda: all(any(e[:2] == (1, code) for e in events(serial)[chord_start:])
                            for code in (0x2a, 0x1f)),
                 deadline, 'simultaneous USB Shift+S', process)
        time.sleep(0.16)
        assert not any(e[0] == 2 and e[1] in (0x2a, 0x1f)
                       for e in events(serial)[chord_start:]), 'Held chord was released early'
        qmp.key('s', False)
        qmp.key('shift', False)
        wait_for(lambda: any(e[:2] == (2, 0x2a) for e in events(serial)),
                 deadline, 'USB modifier release', process)
        pointer_start = len(events(serial))
        absolute = variant == 'tablet'
        qmp.move(absolute, 24576 if absolute else 60, 8192 if absolute else 35)
        moved = wait_for(lambda: [e for e in events(serial)[pointer_start:] if e[0] == 3],
                         deadline, f'{variant} USB pointer movement', process)
        if absolute:
            expected = (round(24576 * (width - 1) / 32767), round(8192 * (height - 1) / 32767))
            wait_for(lambda: any(abs(e[2] - expected[0]) <= 8 and abs(e[3] - expected[1]) <= 8
                     for e in events(serial)[pointer_start:] if e[0] == 3),
                     deadline, 'absolute USB pointer coordinates', process)
        buttons = [('left', 0), ('right', 1)]
        if not absolute:
            buttons.append(('middle', 2))
        for button, code in buttons:
            start = len(events(serial))
            qmp.button(button, True)
            wait_for(lambda: any(e[:2] == (4, code) for e in events(serial)[start:]),
                     deadline, f'USB {button} button-down', process)
            qmp.button(button, False)
            wait_for(lambda: any(e[:2] == (5, code) for e in events(serial)[start:]),
                     deadline, f'USB {button} button-up', process)
        position = None
        for ev in events(serial)[pointer_start:]:
            if ev[0] == 3:
                position = ev[2:4]
            elif ev[0] in (4, 5):
                assert ev[2:4] == position, ('Click position differs from pointer', ev, position)
        wait_for(lambda: 'INPUT_DIAG USB_INPUT_OK' in serial_text(serial),
                 deadline, 'complete USB input state checks', process)
        qmp.key('esc', True)
        process.wait(timeout=max(1, deadline - time.monotonic()))
        text = serial_text(serial)
        assert process.returncode == 1 and 'INPUT_DIAG EXIT_OK' in text, text[-3000:]
        assert 'BAREMETAL_FAULT' not in text and 'BAREMETAL_EXIT 0x0000000000000000' in text, text[-3000:]
        report = {'variant': variant, 'supported': True, 'keyboard_layout': layout,
                  'width': width, 'height': height, 'ps2_controller': False,
                  'usb_key_press_release': True, 'held_key': True, 'chord': True,
                  'mouse_buttons': len(buttons), 'pointer_events': len(moved), 'clean_exit': True}
        (directory / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'UEFI_USB_INPUT_OK {variant} {width}x{height} press_release=1 held=1 chord=1 pointer=1 buttons=1', flush=True)
        return report
    except Exception:
        failure_evidence(process, qmp, directory)
        raise
    finally:
        finish_qemu(process, qmp, error, log)


def check_arcade(build, directory, timeout, min_width):
    directory.mkdir(parents=True, exist_ok=True)
    helpers = runpy.run_path(str(HERE / 'boot_graphics.py'))
    process, qmp, serial, error, log = start_qemu(build / 'efi', directory, 'mouse')
    deadline = time.monotonic() + timeout
    try:
        wait_for(lambda: 'BAREMETAL_PAYLOAD' in serial_text(serial), deadline,
                 'real Arcade ELF entry', process)
        def capture(name):
            ppm = directory / f'{name}.ppm'
            qmp.screenshot(ppm)
            return helpers['read_ppm'](ppm)
        def ready():
            width, height, pixels = capture('startup')
            return (width, height, pixels) if len({pixels[i:i + 3] for i in range(0, len(pixels), 3)}) > 100 else None
        width, height, pixels = wait_for(ready, deadline, 'real Arcade UI', process)
        assert width >= min_width and height >= 720, (width, height)
        helpers['write_png'](directory / 'startup.png', width, height, pixels)
        qmp.tap('f6')
        def snake_selected():
            width, height, pixels = capture('snake')
            scale = min(width / 1280, height / 820)
            x = int((width - 1280 * scale) / 2 + (420 + 5 * 82 + 5) * scale)
            y = int((height - 820 * scale) / 2 + 41 * scale)
            offset = (y * width + x) * 3
            return (width, height, pixels) if pixels[offset:offset + 3] == bytes((25, 61, 70)) else None
        width, height, pixels = wait_for(snake_selected, deadline, 'F6 Snake selected by USB keyboard', process)
        helpers['write_png'](directory / 'snake.png', width, height, pixels)
        qmp.key('esc', True)
        process.wait(timeout=max(1, deadline - time.monotonic()))
        text = serial_text(serial)
        assert process.returncode == 1 and 'ARCADE_PLAY_COMPLETE ' in text, text[-4000:]
        assert 'BAREMETAL_FAULT' not in text and 'BAREMETAL_EXIT 0x0000000000000000' in text, text[-3000:]
        report = {'real_arcade': True, 'width': width, 'height': height, 'ps2_controller': False,
                  'usb_f6_selected_snake': True, 'clean_exit': True}
        (directory / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'UEFI_USB_ARCADE_UI_OK {width}x{height} usb_f6=1 exit=0', flush=True)
        return report
    except Exception:
        failure_evidence(process, qmp, directory)
        raise
    finally:
        finish_qemu(process, qmp, error, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build-arcade-baremetal')
    parser.add_argument('--evidence-dir', type=Path, default=Path('/tmp/mimir-arcade-uefi-usb'))
    parser.add_argument('--timeout', type=float, default=180, help='Per-boot timeout in seconds')
    parser.add_argument('--min-width', type=int, default=1280)
    parser.add_argument('--variants', choices=['mouse', 'tablet', 'hub'], nargs='+', default=['mouse', 'tablet', 'hub'])
    parser.add_argument('--require-tablet', action='store_true',
                        help='Fail if neither raw USB nor the firmware supports the tablet')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--probe-only', action='store_true')
    mode.add_argument('--ui-only', action='store_true')
    options = parser.parse_args()
    build = options.build_dir.resolve()
    for name in ['arcade-loader.bin', 'assets.img', 'efi/EFI/BOOT/BOOTX64.EFI']:
        if not (build / name).is_file():
            parser.error(f'Build an interactive image first; missing {build / name}')
    for command in ['qemu-system-x86_64', 'g++', 'grub-mkstandalone']:
        if shutil.which(command) is None:
            parser.error(f'Missing prerequisite: {command}')
    evidence = options.evidence_dir.resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((build / 'manifest.json').read_text())
    layout = manifest.get('keyboard_layout', 'us')
    if layout not in ('us', 'fr'):
        parser.error(f'Unsupported image keyboard layout: {layout}')
    reports = []
    if not options.ui_only:
        with tempfile.TemporaryDirectory(prefix='mimir-arcade-usb-probe-') as name:
            efi = build_probe(build, Path(name))
            for variant in options.variants:
                reports.append(check_probe(efi, evidence / variant, variant, options.timeout,
                                           options.min_width, layout, options.require_tablet))
    if not options.probe_only:
        reports.append(check_arcade(build, evidence / 'arcade', options.timeout, options.min_width))
    (evidence / 'report.json').write_text(json.dumps(reports, indent=2) + '\n')
    unsupported = sum(report.get('supported') is False for report in reports)
    print(f'UEFI_USB_SUITE_OK unsupported={unsupported} evidence={evidence}', flush=True)


if __name__ == '__main__':
    main()
