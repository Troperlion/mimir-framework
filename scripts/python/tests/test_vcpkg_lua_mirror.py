import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('lua_mirror',ROOT/'scripts/python/ci/prepare_vcpkg_lua_mirror.py')
mirror=importlib.util.module_from_spec(spec);spec.loader.exec_module(mirror)


class LuaMirrorTest(unittest.TestCase):
    def test_overlay_keeps_hash_version_and_build_files(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)/'vcpkg';source=root/'ports/lua';source.mkdir(parents=True)
            port=f'vcpkg_download_distfile(ARCHIVE\n URLS "{mirror.ORIGIN}"\n SHA512 '+('ab'*64)+'\n)\n'
            (source/'portfile.cmake').write_text(port)
            (source/'vcpkg.json').write_text('{"name":"lua","version":"5.5.1"}')
            (source/'patch.diff').write_text('unchanged patch')
            target=mirror.prepare(root,Path(work)/'overlay')
            result=(target/'portfile.cmake').read_text()
            self.assertLess(result.index(mirror.MIRROR),result.index(mirror.ORIGIN))
            self.assertIn('SHA512 '+('ab'*64),result)
            self.assertEqual((source/'portfile.cmake').read_text(),port)
            for name in ['vcpkg.json','patch.diff']:
                self.assertEqual((target/name).read_bytes(),(source/name).read_bytes())

    def test_unexpected_or_unverified_download_is_rejected(self):
        for port in ['URLS "https://example.com/unknown"',f'URLS "{mirror.ORIGIN}"']:
            with self.subTest(port=port),tempfile.TemporaryDirectory() as work:
                root=Path(work);source=root/'ports/lua';source.mkdir(parents=True)
                (source/'portfile.cmake').write_text(port)
                with self.assertRaises(ValueError):mirror.prepare(root,root/'overlay')


if __name__=='__main__':unittest.main()
