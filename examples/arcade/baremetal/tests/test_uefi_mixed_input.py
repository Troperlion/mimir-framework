#!/usr/bin/env python3
"""Check internal i8042 and USB keyboards together using only a QEMU guest."""
import argparse
import json
from pathlib import Path
import runpy
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build-arcade-baremetal')
    parser.add_argument('--evidence-dir', type=Path,
                        default=ROOT / 'build-arcade-baremetal/mixed-input-evidence')
    parser.add_argument('--timeout', type=float, default=90)
    options = parser.parse_args()
    build = options.build_dir.resolve()
    evidence = options.evidence_dir.resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    helpers = runpy.run_path(str(HERE / 'test_uefi_usb.py'))
    # Keep the same syscall ABI, compiler, GRUB packaging and QMP transport.
    builder = helpers['build_probe']
    original = builder.__globals__['PROBE']
    builder.__globals__['PROBE'] = original.partition('extern "C" void _start()')[0] + r'''
extern "C" void _start() {
    text("MIXED_INPUT_READY\n");
    for (;;) {
        Event ev{};
        const long result = call(0x4d01, (long)&ev);
        if (result < 0) { text("INPUT_DIAG POLL_FAILED\n"); leave(10); }
        if (!result) continue;
        text("INPUT_DIAG kind="); number(ev.kind); text(" code="); number(ev.code);
        text(" x="); number(ev.x); text(" y="); number(ev.y);
        text(" value="); number(ev.value); text("\n");
        if (ev.kind == 1 && ev.code == 1) {
            text("MIXED_INPUT_EXIT_OK\n"); leave(0);
        }
    }
}
'''
    try:
        with tempfile.TemporaryDirectory(prefix='mimir-mixed-input-') as name:
            efi = builder(build, Path(name))
            run(helpers, efi, evidence, options.timeout)
    finally:
        builder.__globals__['PROBE'] = original


def run(helpers, efi, evidence, timeout):
    process, qmp, serial, error, log = helpers['start_qemu'](
        efi, evidence, 'mouse', ps2=True)
    deadline = time.monotonic() + timeout
    wait = helpers['wait_for']

    def keys():
        return [(kind, code) for kind, code, _, _, _ in helpers['events'](serial)
                if kind in (1, 2)]

    def expected(sequence, description):
        wait(lambda: keys() == sequence, deadline, description, process)

    def stable(sequence, duration=0.25):
        until = time.monotonic() + duration
        while time.monotonic() < until:
            assert keys() == sequence, ('Premature or duplicate key event', keys(), sequence)
            assert process.poll() is None
            time.sleep(0.02)

    def internal(code, down):
        # i8042 command D2 inserts a keyboard byte into the guest controller's
        # output buffer. This bypasses QEMU's active USB input handler and never
        # accesses the host's I/O ports or physical keyboard.
        for port, value in ((0x64, 0xd2), (0x60, code | (0 if down else 0x80))):
            result = qmp.execute('human-monitor-command', {
                'command-line': f'o /b {port:#x} {value:#x}'})
            assert result == '', result

    try:
        wait(lambda: 'MIXED_INPUT_READY' in helpers['serial_text'](serial),
             deadline, 'mixed input probe startup', process)
        text = helpers['serial_text'](serial)
        assert 'BAREMETAL_EFI usb_keyboards=1' in text, text[-2000:]
        # Internal key remains held across a USB press and release of that key.
        internal(0x1f, True)
        sequence = [(1, 0x1f)]
        expected(sequence, 'internal keyboard with USB keyboard present')
        qmp.key('s', True)
        stable(sequence)
        qmp.key('s', False)
        stable(sequence)
        internal(0x1f, False)
        sequence += [(2, 0x1f)]
        expected(sequence, 'last internal release')
        # The reverse release order must retain the internal hold too.
        qmp.key('s', True)
        sequence += [(1, 0x1f)]
        expected(sequence, 'USB keyboard independently usable')
        internal(0x1f, True)
        stable(sequence)
        qmp.key('s', False)
        stable(sequence)
        internal(0x1f, False)
        sequence += [(2, 0x1f)]
        expected(sequence, 'mixed keyboard final release')
        # Removing a composite receiver must not release an internal key.
        internal(0x1f, True)
        sequence += [(1, 0x1f)]
        expected(sequence, 'internal key before USB unplug')
        qmp.key('s', True)
        stable(sequence)
        qmp.execute('device_del', {'id': 'usb_keyboard'})
        stable(sequence, 1.5)
        internal(0x1f, False)
        sequence += [(2, 0x1f)]
        expected(sequence, 'internal keyboard survives USB unplug')
        internal(1, True)
        process.wait(timeout=max(1, deadline - time.monotonic()))
        text = helpers['serial_text'](serial)
        assert process.returncode == 1 and 'MIXED_INPUT_EXIT_OK' in text, text[-3000:]
        assert 'BAREMETAL_EXIT 0x0000000000000000' in text and 'BAREMETAL_FAULT' not in text
        report = {'internal_i8042_with_usb_keyboard': True,
                  'shared_key_no_duplicate_press': True,
                  'release_waits_for_last_source': True,
                  'internal_key_survives_usb_unplug': True,
                  'clean_exit': True, 'physical_device_opened': False}
        (evidence / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print('UEFI_MIXED_INPUT_OK internal_usb shared_hold unplug exit=0', flush=True)
    except Exception:
        helpers['failure_evidence'](process, qmp, evidence)
        raise
    finally:
        helpers['finish_qemu'](process, qmp, error, log)


if __name__ == '__main__':
    main()
