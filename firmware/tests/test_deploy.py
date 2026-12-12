#!/usr/bin/env python3
"""Exercise disk deployment refusal and verification without physical writes."""
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deploy


def disk():
    return {'path': '/dev/test-disk', 'type': 'disk', 'size': 4096,
            'rm': False, 'hotplug': True, 'tran': 'usb', 'ro': False,
            'mountpoints': [None], 'maj:min': '8:32', 'children': [
                {'path': '/dev/test-disk1', 'type': 'part', 'maj:min': '8:33',
                 'mountpoints': [None]}]}


class DeploymentTests(unittest.TestCase):
    def test_external_disk_and_partitions_are_identified(self):
        self.assertEqual(deploy._validate_tree(disk(), 1024), (4096, ['8:32', '8:33']))

    def test_refuse_internal_partition_mounted_readonly_and_small(self):
        variants = [dict(type='part'), dict(rm=False, hotplug=False, tran='sata'),
                    dict(rm=False, hotplug=True, tran='sata'),
                    dict(ro=True), dict(size=512), dict(mountpoints=['/']),
                    dict(children=[{'type': 'part', 'mountpoints': ['/media/usb'], 'maj:min': '8:33'}]),
                    dict(children=[{'type': 'crypt', 'mountpoints': [None], 'maj:min': '253:0'}]),
                    dict(children=[{'type': 'part', 'mountpoints': ['[SWAP]'], 'maj:min': '8:33'}]),
                    dict(children=[{'type': 'part', 'maj:min': None}])]
        for update in variants:
            with self.subTest(update=update), self.assertRaises(deploy.DeploymentError):
                deploy._validate_tree(dict(disk(), **update), 1024)

    def test_wrong_confirmation_never_opens_target(self):
        with patch.object(deploy.os, 'open') as opener, self.assertRaises(deploy.DeploymentError):
            deploy.write_image('missing.img', '/dev/test-disk', '/dev/other')
        opener.assert_not_called()

    def test_default_mode_is_review(self):
        with patch.object(deploy, 'inspect_target', return_value={'action': 'review'}) as inspect, \
                patch.object(deploy, 'write_image') as writer, patch('sys.stdout', io.StringIO()):
            deploy.main(['--image', 'image.img', '--device', '/dev/test-disk'])
        inspect.assert_called_once()
        writer.assert_not_called()

    def test_write_cli_requires_confirmation_before_inspection(self):
        with patch.object(deploy, 'inspect_target') as inspect, \
                patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit) as failure:
            deploy.main(['--image', 'image.img', '--device', '/dev/test-disk', '--write'])
        self.assertEqual(failure.exception.code, 1)
        inspect.assert_not_called()

    def test_device_holders_mount_and_swap_are_rechecked(self):
        cases = [('holder', '', 'Filename Type Size Used Priority\n'),
                 ('mount', '10 1 8:33 / /media/disk rw - vfat /dev/test-disk1 rw\n',
                  'Filename Type Size Used Priority\n'),
                 ('swap', '', 'Filename Type Size Used Priority\n/dev/test-disk1 partition 1 0 -2\n')]
        for reason, mounts, swaps in cases:
            with self.subTest(reason=reason):
                def content(path, *args, **kwargs):
                    return mounts if str(path) == '/proc/self/mountinfo' else swaps
                with patch.object(Path, 'is_dir', return_value=True), \
                        patch.object(Path, 'iterdir', return_value=iter(['dm-0'] if reason == 'holder' else [])), \
                        patch.object(Path, 'read_text', content), \
                        patch.object(deploy.os, 'stat', return_value=SimpleNamespace(
                            st_mode=stat.S_IFBLK, st_rdev=os.makedev(8, 33))), \
                        self.assertRaises(deploy.DeploymentError):
                    deploy._check_live_use(['8:32', '8:33'])

    def test_regular_file_target_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as name:
            image = Path(name) / 'image.img'
            image.write_bytes(bytes(1024))
            victim = Path(name) / 'victim.img'
            victim.write_bytes(b'preserve me')
            with self.assertRaises(deploy.DeploymentError):
                deploy.inspect_target(image, victim)
            self.assertEqual(victim.read_bytes(), b'preserve me')

    def test_inspection_is_readonly_and_checks_actual_identity(self):
        original_resolve, original_stat = Path.resolve, Path.stat
        def resolve(path, *args, **kwargs):
            return path if str(path) == '/dev/test-disk' else original_resolve(path, *args, **kwargs)
        def info(path, *args, **kwargs):
            if str(path) == '/dev/test-disk':
                return SimpleNamespace(st_mode=stat.S_IFBLK, st_rdev=os.makedev(8, 32))
            return original_stat(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as name:
            image = Path(name) / 'image.img'
            image.write_bytes(bytes(1024))
            output = SimpleNamespace(stdout=json.dumps({'blockdevices': [disk()]}))
            with patch.object(Path, 'resolve', resolve), patch.object(Path, 'stat', info), \
                    patch.object(deploy.subprocess, 'run', return_value=output), \
                    patch.object(deploy, '_check_live_use') as live, patch.object(deploy.os, 'open') as opener:
                result = deploy.inspect_target(image, '/dev/test-disk')
            self.assertEqual(result['action'], 'review')
            self.assertEqual(result['device_identity'], '8:32')
            live.assert_called_once_with(['8:32', '8:33'])
            opener.assert_not_called()

    def test_write_uses_exclusive_open_and_readback(self):
        review = {'image': '/tmp/image.img', 'device': '/dev/test-disk',
                  'image_bytes': 1024, 'device_identity': '8:32', 'capacity_bytes': 4096}
        source = SimpleNamespace(st_mode=stat.S_IFREG, st_size=1024, st_mtime_ns=1, st_ctime_ns=1)
        target = SimpleNamespace(st_mode=stat.S_IFBLK, st_rdev=os.makedev(8, 32))
        data = bytes(range(256)) * 4
        with patch.object(deploy, 'inspect_target', return_value=review), \
                patch.object(deploy.os, 'open', side_effect=[41, 42]) as opener, \
                patch.object(deploy.os, 'fstat', side_effect=[source, target, source]), \
                patch.object(deploy.fcntl, 'ioctl', return_value=struct.pack('Q', 4096)), \
                patch.object(deploy.os, 'read', side_effect=[data, data]), \
                patch.object(deploy.os, 'write', return_value=1024) as writer, \
                patch.object(deploy.os, 'fsync') as sync, patch.object(deploy.os, 'lseek'), \
                patch.object(deploy.os, 'close'):
            result = deploy.write_image('/tmp/image.img', '/dev/test-disk', '/dev/test-disk')
        self.assertTrue(opener.call_args_list[1].args[1] & os.O_EXCL)
        self.assertTrue(opener.call_args_list[1].args[1] & os.O_NOFOLLOW)
        writer.assert_called_once()
        sync.assert_called_once_with(42)
        self.assertEqual(result['sha256'], hashlib.sha256(data).hexdigest())
        self.assertTrue(result['verified'])


if __name__ == '__main__':
    unittest.main()
