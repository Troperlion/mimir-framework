#!/usr/bin/env python3
"""Validate actual ELF archives and profile linkage, without executing a GPU."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from drivers import validate_archives
from hardware import load_profile, resolve_profile


@unittest.skipUnless(all(shutil.which(name) for name in ('g++', 'ar', 'nm', 'readelf')), 'Native compiler/binutils required')
class DriverArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='mimir native driver archive ')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def archive(self, name='provider', symbol='mimir_baremetal_cuda_runtime_v1', machine=None, thin=False, source_text=None):
        # This fixture proves the ELF/symbol/link contract only. The structural
        # factory returns null and is never executed or claimed as a GPU.
        source = self.directory / (name + '.cpp')
        source.write_text(source_text or ('extern "C" void *' + symbol + '() { return nullptr; }\n'))
        obj = self.directory / (name + '.o')
        subprocess.run(['g++', '-std=c++17', '-ffreestanding', '-fno-exceptions', '-fno-rtti',
                        '-c', str(source), '-o', str(obj)], check=True, capture_output=True, text=True)
        if machine is not None:
            contents = bytearray(obj.read_bytes())
            struct.pack_into('<H', contents, 18, machine)
            obj.write_bytes(contents)
        archive = self.directory / (name + '.a')
        subprocess.run(['ar', 'rcT' if thin else 'rcs', str(archive), str(obj)], check=True, capture_output=True, text=True)
        return archive

    def test_strong_factory_archive_enables_static_provider_without_host_sdk(self):
        archive = self.archive()
        records = validate_archives('cuda', [str(archive)], 'x86_64')
        self.assertEqual(records, [{'path': str(archive), 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}])
        symbols = subprocess.check_output(['nm', '-g', '--defined-only', str(archive)], text=True)
        self.assertIn(' T mimir_baremetal_cuda_runtime_v1', symbols)
        profile = resolve_profile({'gpu': 'nvidia', 'gpu_apis': ['cuda'], 'gpu_libraries': {'cuda': [str(archive)]}},
                                  'x86_64', 'pc')
        self.assertEqual(profile['driver_archives']['cuda'], records)
        self.assertIn('-DMIMIR_BAREMETAL_DRIVER_CUDA_LIBRARIES=' + str(archive), profile['cmake_args'])
        self.assertIn('-DENABLE_CUDA=OFF', profile['cmake_args'])
        self.assertIn('BM_DRIVER_CUDA=1', profile['runtime_defines'])
        for api in ('VULKAN', 'OPENCL', 'ROCM'):
            self.assertIn('BM_DRIVER_' + api + '=0', profile['runtime_defines'])
        self.assertEqual(profile['capabilities']['gpu_apis'], ['cuda'])
        path = self.directory / 'hardware.json'
        profile['driver_archives'] = {'cuda': [{'path': '/injected.a', 'sha256': 'wrong'}]}
        profile['cmake_args'] = ['-DCMAKE_CXX_FLAGS=injected']
        path.write_text(json.dumps(profile))
        reloaded = load_profile(path, 'x86_64', 'pc')
        self.assertEqual(reloaded['driver_archives']['cuda'], records)
        self.assertNotIn('-DCMAKE_CXX_FLAGS=injected', reloaded['cmake_args'])

    def test_missing_factory_wrong_machine_thin_and_relative_archives_are_rejected(self):
        missing = self.archive('missing', symbol='some_other_export')
        wrong_machine = self.archive('arm-header', machine=183)
        thin = self.archive('thin', thin=True)
        regular = self.archive('regular')
        invalid = self.directory / 'not-an-archive.a'; invalid.write_text('not a static archive')
        for archive, message in ((missing, 'exporter'), (wrong_machine, 'Architecture incompatible'),
                                 (thin, 'pas une archive thin'), (invalid, 'Archive .a standard')):
            with self.subTest(archive=archive.name), self.assertRaisesRegex(ValueError, message):
                validate_archives('cuda', [str(archive)], 'x86_64')
        with self.assertRaisesRegex(ValueError, 'absolue'):
            validate_archives('cuda', [regular.name], 'x86_64')
        with self.assertRaisesRegex(ValueError, 'absolue'):
            validate_archives('cuda', [str(self.directory / 'absent.a')], 'x86_64')
        for values in ([], 'provider.a', [False]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, 'au moins une archive'):
                validate_archives('cuda', values, 'x86_64')

    def test_dependency_archives_and_api_factory_must_match(self):
        provider = self.archive('cuda')
        dependency = self.archive('dependency', symbol='hardware_io_dependency')
        self.assertEqual(len(validate_archives('cuda', [str(provider), str(dependency)], 'x86_64')), 2)
        with self.assertRaisesRegex(ValueError, 'mimir_baremetal_vulkan_runtime_v1'):
            validate_archives('vulkan', [str(provider)], 'x86_64')
        with self.assertRaisesRegex(ValueError, 'bibliothèques statiques'):
            resolve_profile({'gpu_libraries': {'cuda': [str(provider)]}}, 'x86_64', 'pc')

    def test_static_network_archive_requires_complete_abi_and_preserves_validated_paths(self):
        # Implements the exact net.hpp C ABI as a structurally valid but
        # deliberately unavailable fixture; none of these functions is run.
        text = '''
#include <stddef.h>
extern "C" bool bm_net_init() { return false; }
extern "C" bool bm_net_ready() { return false; }
extern "C" void bm_net_poll() {}
extern "C" long bm_net_read(void *, size_t) { return -11; }
extern "C" void bm_net_write(const char *, size_t) {}
'''
        archive = self.archive('network', source_text=text)
        names = ['bm_net_init', 'bm_net_ready', 'bm_net_poll', 'bm_net_read', 'bm_net_write']
        records = validate_archives('network', [str(archive)], 'x86_64', required_symbols=names)
        self.assertEqual(records, [{'path': str(archive), 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}])
        profile = resolve_profile({'network': 'ethernet', 'network_driver': 'static',
                                   'network_libraries': [str(archive)], 'network_ip': '192.168.10.8'}, 'x86_64', 'pc')
        self.assertEqual(profile['driver_archives']['network'], records)
        self.assertEqual(profile['runtime_libraries'], [str(archive)])
        self.assertTrue(profile['capabilities']['network'])
        self.assertEqual(profile['capabilities']['network_protocols'], ['developer_static'])
        self.assertIn('BM_ENABLE_NETWORK=1', profile['runtime_defines'])
        self.assertIn('BM_NET_IPV4=0xc0a80a08', profile['runtime_defines'])
        self.assertFalse(any('net.cpp' in argument for argument in profile['cmake_args']))
        path = self.directory / 'network-profile.json'
        profile['runtime_libraries'] = ['/injected-network.a']
        path.write_text(json.dumps(profile))
        reloaded = load_profile(path, 'x86_64', 'pc')
        self.assertEqual(reloaded['runtime_libraries'], [str(archive)])
        self.assertEqual(reloaded['driver_archives']['network'], records)
        missing = self.archive('network-missing', source_text=text.replace('extern "C" void bm_net_write(const char *, size_t) {}', ''))
        with self.assertRaisesRegex(ValueError, 'bm_net_write'):
            validate_archives('network', [str(missing)], 'x86_64', required_symbols=names)
        with self.assertRaisesRegex(ValueError, 'network_driver=static'):
            resolve_profile({'network_libraries': [str(archive)]}, 'x86_64', 'pc')

    def test_weak_factory_definition_is_rejected(self):
        weak = self.archive('weak', source_text='extern "C" __attribute__((weak)) void *mimir_baremetal_cuda_runtime_v1() { return nullptr; }\n')
        with self.assertRaisesRegex(ValueError, 'symbole fort mimir_baremetal_cuda_runtime_v1'):
            validate_archives('cuda', [str(weak)], 'x86_64')


if __name__ == '__main__':
    unittest.main()
