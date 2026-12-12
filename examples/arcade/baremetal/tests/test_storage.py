#!/usr/bin/env python3
"""Verify native x86_64 filesystem calls, RAM reuse and on-disk reboot recovery.

Only files below --build-dir/storage-probe are created. No physical block
 device, host mount or root permission is used. Requires g++, nasm, QEMU,
 grub-mkstandalone and, for the UEFI checks, OVMF.
"""
import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
import hashlib

HERE = Path(__file__).resolve().parent
BAREMETAL = HERE.parent
STORAGE_LBA = 131072
MAX_SLOT_SECTORS = 196608


def run(command, **kwargs):
    print('+', ' '.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def qemu_command(work, name, firmware, image):
    log = work / (name + '.log')
    command = [shutil.which('qemu-system-x86_64') or 'qemu-system-x86_64',
               '-m', '2048', '-cpu', 'qemu64', '-no-reboot', '-display', 'none',
               '-serial', 'file:' + str(log), '-device',
               'isa-debug-exit,iobase=0xf4,iosize=0x04']
    if firmware == 'uefi':
        code = Path('/usr/share/OVMF/OVMF_CODE_4M.fd')
        variables = work / 'OVMF_VARS.fd'
        if not variables.exists():
            shutil.copyfile(code.with_name('OVMF_VARS_4M.fd'), variables)
        command += ['-drive', f'if=pflash,format=raw,readonly=on,file={code}',
                    '-drive', f'if=pflash,format=raw,file={variables}',
                    '-drive', f'file=fat:{work / "efi"},format=raw,if=virtio,readonly=on']
    command += ['-drive', f'file={image},format=raw,if=ide,index=0']
    return command, log


def qemu(work, name, firmware, image):
    command, log = qemu_command(work, name, firmware, image)
    print('+', ' '.join(command), flush=True)
    result = subprocess.run(command, timeout=60, capture_output=True, text=True)
    output = log.read_text(errors='replace') if log.exists() else ''
    if result.returncode != 1 or 'BAREMETAL_EXIT 0x0000000000000000' not in output:
        raise AssertionError(f'{name}: QEMU status {result.returncode}\n{result.stderr}\n{output}')
    return output


def corrupt_latest_checkpoint(image):
    """Damage the *saved file data* of the most recent committed generation.

    The previous slot remains byte-for-byte unchanged. Recovery must therefore
    select it to pass the next probe's exact 32768-byte comparison.
    """
    with image.open('r+b') as stream:
        generations = []
        slot_sectors = min(MAX_SLOT_SECTORS, (image.stat().st_size // 512 - STORAGE_LBA) // 2)
        for slot in (0, 1):
            lba = STORAGE_LBA + slot * slot_sectors
            stream.seek(lba * 512)
            magic, version, generation, count, checksum, size = struct.unpack('<8sIIIIQ', stream.read(32))
            if magic == b'MMARCFS1' and version == 1:
                generations.append((generation, lba, count, size))
        assert len(generations) == 2, 'Expected two committed storage generations'
        generation, lba, count, size = max(generations)
        payload_start = (lba + 1) * 512
        stream.seek(payload_start)
        payload = stream.read(size)
        position = 0
        for _ in range(count):
            path_size, mode, data_size = struct.unpack_from('<HIQ', payload, position)
            position += 14
            path = payload[position:position + path_size]
            position += path_size
            if path == b'/arcade/persistence.txt':
                assert data_size == 32768
                stream.seek(payload_start + position + 111)
                stream.write(bytes([payload[position + 111] ^ 0x80]))
                print(f'Corrupted latest generation {generation} in {image.name}', flush=True)
                return
            position += data_size
    raise AssertionError('Saved persistence fixture missing from latest generation')


def check_firmware(work, firmware):
    image = work / ('arcade-bios.bin' if firmware == 'bios' else 'arcade-storage.img')
    first = qemu(work, firmware + '-first', firmware, image)
    assert 'BAREMETAL_PERSISTENCE_FIRST_BOOT_OK bytes=32768' in first, first
    second = qemu(work, firmware + '-restart', firmware, image)
    assert 'restored persistent checkpoint volume' in second, second
    assert 'BAREMETAL_PERSISTENCE_RESTART_OK bytes=32768' in second, second
    corrupt_latest_checkpoint(image)
    recovered = qemu(work, firmware + '-recover', firmware, image)
    assert 'restored persistent checkpoint volume' in recovered, recovered
    assert 'BAREMETAL_PERSISTENCE_RESTART_OK bytes=32768' in recovered, recovered
    print(f'BAREMETAL_STORAGE_{firmware.upper()}_OK restart exact_data corrupt_latest_recovery', flush=True)


def check_powercut(work, firmware):
    image = work / ('arcade-bios.bin' if firmware == 'bios' else 'arcade-storage.img')
    command, log = qemu_command(work, firmware + '-powercut', firmware, image)
    print('+', ' '.join(command), flush=True)
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            output = log.read_text(errors='replace') if log.exists() else ''
            if 'BAREMETAL_POWERCUT_READY' in output:
                assert 'BAREMETAL_EXIT' not in output
                # SIGKILL prevents all normal runtime shutdown / exit flushing.
                process.kill()
                process.wait(timeout=10)
                break
            if process.poll() is not None:
                raise AssertionError(f'Powercut probe exited before ready: {output}')
            time.sleep(.025)
        else:
            raise AssertionError('Powercut probe never published its latest.json')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        process.stderr.close()
    restarted = qemu(work, firmware + '-after-powercut', firmware, image)
    assert 'BAREMETAL_POWERCUT_RESTART_OK bytes=32768' in restarted, restarted
    print(f'BAREMETAL_POWERCUT_{firmware.upper()}_OK latest_json_atomic_rename no_exit_no_fsync', flush=True)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.digest()


def check_unknown_disk(work):
    # This file models an unrelated IDE disk. It has no Arcade authorization
    # marker or existing valid snapshot and must remain byte-for-byte unchanged.
    image = work / 'unknown-disk.img'
    with image.open('wb') as stream:
        stream.truncate(256 * 1024 * 1024)
    before = file_hash(image)
    command, log = qemu_command(work, 'unknown-disk-refusal', 'uefi', image)
    result = subprocess.run(command, timeout=60, capture_output=True, text=True)
    output = log.read_text(errors='replace') if log.exists() else ''
    assert 'unknown IDE disk: refusing persistent writes' in output, output
    assert result.returncode != 1, 'Unknown disk must not report a durable checkpoint'
    assert file_hash(image) == before, 'Unknown IDE disk was modified'
    print('BAREMETAL_UNKNOWN_DISK_OK unchanged_sha256 persistence_refused', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path,
                        default=Path(tempfile.mkdtemp(prefix='mimir-baremetal-storage-')))
    parser.add_argument('--firmware', choices=('bios', 'uefi', 'both'), default='both')
    options = parser.parse_args()
    work = options.build_dir.resolve() / 'storage-probe'
    # Never overwrite an existing probe volume: preserve it for inspection.
    work.mkdir(parents=True, exist_ok=False)
    native = work / 'native/bin'
    native.mkdir(parents=True)
    compiler = os.environ.get('CXX', 'g++')
    run([compiler, '-std=c++17', '-O2', HERE / 'fs_test.cpp', '-o', work / 'fs_test'])
    run([work / 'fs_test'])
    run([compiler, '-std=c++17', '-O2', '-static', HERE / 'persistence_probe.cpp',
         '-o', native / 'mimir_arcade'])
    run(['python3', BAREMETAL / 'build.py', '--build-dir', work,
         '--skip-payload-build', '--build-only'])
    firmwares = ('bios', 'uefi') if options.firmware == 'both' else (options.firmware,)
    for firmware in firmwares:
        check_firmware(work, firmware)
    # Separate owned images ensure the powercut probe starts without a saved
    # marker and never touches the earlier snapshots retained for inspection.
    powercut = work / 'powercut'
    (powercut / 'native/bin').mkdir(parents=True)
    shutil.copyfile(native / 'mimir_arcade', powercut / 'native/bin/mimir_arcade')
    run(['python3', BAREMETAL / 'build.py', '--build-dir', powercut,
         '--skip-payload-build', '--build-only', '--', '--powercut'])
    for firmware in firmwares:
        check_powercut(powercut, firmware)
    if 'uefi' in firmwares:
        check_unknown_disk(powercut)
    print(f'BAREMETAL_STORAGE_TEST_OK artifacts={work}', flush=True)


if __name__ == '__main__':
    main()
