#!/usr/bin/env python3
"""Review or explicitly write a raw firmware disk image to an external disk.

No device is opened for writing unless --write and --confirm-device are both
provided. This tool accepts whole-disk images, not EFI executables or kernels.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys


class DeploymentError(RuntimeError):
    pass


def _truth(value):
    return value in (True, 1, '1', 'true')


def _nodes(device):
    yield device
    for child in device.get('children', []):
        yield from _nodes(child)


def _validate_tree(device, image_bytes):
    if device.get('type') != 'disk':
        raise DeploymentError('Choose an entire external disk, not a partition or logical volume')
    # HOTPLUG alone also describes internal SATA/SAS bays. It cannot establish
    # that erasing a nonremovable disk is the requested external deployment.
    if not (_truth(device.get('rm')) or device.get('tran') in ('usb', 'ieee1394', 'firewire')):
        raise DeploymentError('Refusing an internal disk: target must be removable or USB/FireWire')
    if _truth(device.get('ro')):
        raise DeploymentError('Target disk is read-only')
    try:
        capacity = int(device['size'])
    except (KeyError, TypeError, ValueError) as error:
        raise DeploymentError('Cannot determine target disk capacity') from error
    if capacity < image_bytes:
        raise DeploymentError('The selected disk is smaller than the image')
    identities = []
    for node in _nodes(device):
        if any(node.get('mountpoints') or []) or node.get('mountpoint'):
            raise DeploymentError('Disk or one of its partitions is mounted; unmount it first')
        if node.get('type') not in ('disk', 'part'):
            raise DeploymentError('Disk is in use by a logical volume, RAID or encrypted mapping')
        identity = node.get('maj:min', '')
        if not isinstance(identity, str) or len(identity.split(':')) != 2 or not all(
                part.isdigit() for part in identity.split(':')):
            raise DeploymentError('Cannot determine disk device identity')
        identities.append(identity)
    return capacity, identities


def _check_live_use(identities):
    for identity in identities:
        holders = Path('/sys/dev/block') / identity / 'holders'
        if not holders.is_dir():
            raise DeploymentError('Cannot inspect active users of disk device ' + identity)
        if any(holders.iterdir()):
            raise DeploymentError('Disk is in use by a device mapper, RAID or another block device')
    mountinfo = Path('/proc/self/mountinfo').read_text()
    if any(line.split()[2] in identities for line in mountinfo.splitlines() if len(line.split()) >= 3):
        raise DeploymentError('Disk or a partition is mounted')
    for line in Path('/proc/swaps').read_text().splitlines()[1:]:
        swap_path = line.split()[0]
        try:
            info = os.stat(swap_path)
        except OSError as error:
            raise DeploymentError('Cannot inspect an active swap device') from error
        if stat.S_ISBLK(info.st_mode) and f'{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}' in identities:
            raise DeploymentError('Disk contains active swap')


def inspect_target(image, device):
    """Return a JSON-serializable review after read-only Linux device checks."""
    if not sys.platform.startswith('linux'):
        raise DeploymentError('External disk writing currently requires Linux')
    image = Path(image).resolve(strict=True)
    image_info = image.stat()
    if not stat.S_ISREG(image_info.st_mode) or image_info.st_size <= 0:
        raise DeploymentError('Image must be a nonempty regular file')
    if image_info.st_size % 512:
        raise DeploymentError('Raw disk image size must be a multiple of 512 bytes')
    requested = str(device)
    if not Path(requested).is_absolute():
        raise DeploymentError('Device path must be absolute')
    target = Path(requested).resolve(strict=True)
    if not target.is_relative_to('/dev'):
        raise DeploymentError('Target must be a block device under /dev')
    info = target.stat()
    if not stat.S_ISBLK(info.st_mode):
        raise DeploymentError('Target must be a block device; regular files are never overwritten')
    result = subprocess.run(['lsblk', '--json', '--bytes', '--paths', '--output',
                             'PATH,TYPE,SIZE,RM,HOTPLUG,TRAN,RO,MOUNTPOINTS,MAJ:MIN',
                             '--', str(target)], check=True, capture_output=True, text=True)
    try:
        devices = json.loads(result.stdout)['blockdevices']
        if len(devices) != 1 or devices[0]['path'] != str(target):
            raise ValueError('unexpected disk inventory')
        capacity, identities = _validate_tree(devices[0], image_info.st_size)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise DeploymentError('Cannot reliably inspect selected disk with lsblk') from error
    identity = f'{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}'
    if identities[0] != identity:
        raise DeploymentError('Disk identity changed while inspecting target')
    _check_live_use(identities)
    return {'image': str(image), 'image_bytes': image_info.st_size,
            'requested_device': requested, 'device': str(target),
            'device_identity': identity, 'capacity_bytes': capacity,
            'transport': devices[0].get('tran'), 'action': 'review',
            'erases_existing_data': True}


def write_image(image, device, confirmation):
    """Write only with exact explicit consent, exclusive open and revalidation."""
    if confirmation != str(device):
        raise DeploymentError('Confirmation must exactly match the selected device path')
    review = inspect_target(image, device)
    source = os.open(review['image'], os.O_RDONLY | os.O_NOFOLLOW)
    target = None
    try:
        source_info = os.fstat(source)
        if not stat.S_ISREG(source_info.st_mode) or source_info.st_size != review['image_bytes']:
            raise DeploymentError('Image changed after review')
        # Exclusive opening of a Linux block device refuses disks in use,
        # including mounts outside the current mount namespace.
        target = os.open(review['device'], os.O_RDWR | os.O_EXCL | os.O_NOFOLLOW)
        opened = os.fstat(target)
        identity = f'{os.major(opened.st_rdev)}:{os.minor(opened.st_rdev)}'
        if not stat.S_ISBLK(opened.st_mode) or identity != review['device_identity']:
            raise DeploymentError('Opened target does not match the reviewed block device')
        capacity = struct.unpack('Q', fcntl.ioctl(target, 0x80081272, bytes(8)))[0]  # BLKGETSIZE64
        if capacity != review['capacity_bytes']:
            raise DeploymentError('Disk capacity changed after review')
        if inspect_target(image, device) != review:
            raise DeploymentError('Image or device changed after review')
        digest = hashlib.sha256()
        copied = 0
        while copied < source_info.st_size:
            chunk = os.read(source, min(4 * 1024 * 1024, source_info.st_size - copied))
            if not chunk:
                raise DeploymentError('Image was truncated during writing')
            digest.update(chunk)
            remaining = memoryview(chunk)
            while remaining:
                count = os.write(target, remaining)
                if count <= 0:
                    raise DeploymentError('Device stopped accepting image data')
                remaining = remaining[count:]
            copied += len(chunk)
        end_info = os.fstat(source)
        if (end_info.st_size, end_info.st_mtime_ns, end_info.st_ctime_ns) != (
                source_info.st_size, source_info.st_mtime_ns, source_info.st_ctime_ns):
            raise DeploymentError('Source image changed during writing')
        os.fsync(target)
        os.lseek(target, 0, os.SEEK_SET)
        written = hashlib.sha256()
        remaining_bytes = copied
        while remaining_bytes:
            chunk = os.read(target, min(4 * 1024 * 1024, remaining_bytes))
            if not chunk:
                raise DeploymentError('Could not read back the written image')
            written.update(chunk)
            remaining_bytes -= len(chunk)
        if written.digest() != digest.digest():
            raise DeploymentError('Device read-back verification failed')
        return dict(review, action='written', bytes_written=copied, sha256=digest.hexdigest(), verified=True)
    finally:
        if target is not None:
            os.close(target)
        os.close(source)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path, help='Complete raw disk image')
    parser.add_argument('--device', required=True, help='External whole disk, e.g. /dev/disk/by-id/usb-…')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Review only (default)')
    mode.add_argument('--write', action='store_true', help='Erase the selected disk and write the image')
    parser.add_argument('--confirm-device', help='Exact device path, required with --write')
    options = parser.parse_args(argv)
    try:
        if options.write:
            if options.confirm_device != options.device:
                raise DeploymentError('--write requires --confirm-device matching --device exactly')
            print(json.dumps(inspect_target(options.image, options.device), indent=2), flush=True)
            result = write_image(options.image, options.device, options.confirm_device)
        else:
            result = inspect_target(options.image, options.device)
        print(json.dumps(result, indent=2))
    except (OSError, DeploymentError, subprocess.SubprocessError) as error:
        parser.exit(1, 'Deployment refused: ' + str(error) + '\n')


if __name__ == '__main__':
    main()
