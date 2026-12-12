"""Project-local IDE configuration: preservation, repeatability and CLI isolation."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('ide_config', ROOT / 'scripts/python/tools/configure_ide_workspace.py')
IDE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(IDE)


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='mimir IDE ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ['ide/lua/mimir-api.lua', 'ide/javascript/mimir.d.ts', 'ide/rust/Cargo.toml',
                     'ide/csharp/Mimir.csproj','ide/csharp/MimirApi.g.cs','ide/rest/openapi.json','ide/rest/mimir.http']:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('')

    def configure(self, targets='all', build='build with spaces'):
        with contextlib.redirect_stdout(io.StringIO()):
            IDE.configure(self.root, self.root / build, IDE.editors(targets))

    def read(self, name):
        return IDE.Node((self.root / name).read_text()).tree['value']

    def test_merge_comments_custom_settings_and_repeatability(self):
        vscode = self.root / '.vscode'
        vscode.mkdir()
        original = '{\n // personal settings\n "editor.fontSize": 19,\n "Lua.workspace.library": ["personal",],\n}\n'
        (vscode / 'settings.json').write_text(original)
        (vscode / 'tasks.json').write_text('{"version":"2.0.0","tasks":[{"label":"custom","command":"keep"}]}')
        self.configure()
        settings = self.read('.vscode/settings.json')
        self.assertEqual(settings['editor.fontSize'], 19)
        self.assertEqual(settings['Lua.workspace.library'], ['personal', '${workspaceFolder}/ide/lua'])
        self.assertIn('// personal settings', (vscode / 'settings.json').read_text())
        tasks = self.read('.vscode/tasks.json')['tasks']
        self.assertEqual(tasks[0]['command'], 'keep')
        self.assertEqual(len(tasks), 7)
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.configure()
        after = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before, after)

    def test_managed_build_updates_and_user_override_survives(self):
        self.configure('vscode')
        self.configure('vscode', 'other build')
        settings = self.read('.vscode/settings.json')
        key = 'C_Cpp.default.compileCommands'
        self.assertEqual(settings[key], str(self.root / 'other build/compile_commands.json'))
        settings[key] = '/personal/compile_commands.json'
        (self.root / '.vscode/settings.json').write_text(json.dumps(settings))
        self.configure('vscode', 'third build')
        self.assertEqual(self.read('.vscode/settings.json')[key], '/personal/compile_commands.json')
        self.assertIn('third build', (self.root / '.clangd').read_text())

    def test_prettier_presets_supply_cpp_formatting_and_extension(self):
        for name in ['settings.json','extensions.json']:
            target=self.root/'ide/vscode'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((ROOT/'ide/vscode'/name).read_bytes())
        self.configure('vscode')
        settings=self.read('.vscode/settings.json')
        self.assertEqual(settings['prettier.prettierPath'],'./node_modules/prettier')
        for language in ['c','cpp']:
            self.assertEqual(settings['['+language+']']['editor.defaultFormatter'],'esbenp.prettier-vscode')
            self.assertTrue(settings['['+language+']']['editor.formatOnSave'])
        self.assertIn('esbenp.prettier-vscode',self.read('.vscode/extensions.json')['recommendations'])

    def test_personal_cpp_formatter_settings_are_preserved(self):
        vscode=self.root/'.vscode';vscode.mkdir()
        personal='''{
  // Keep the user's formatter and local installation.
  "prettier.prettierPath": "./custom_modules/prettier",
  "[cpp]": {"editor.defaultFormatter": "personal.cpp", "editor.formatOnSave": false}
}
'''
        (vscode/'settings.json').write_text(personal)
        (vscode/'extensions.json').write_text('{"recommendations":["personal.extension"]}')
        self.configure('vscode')
        settings=self.read('.vscode/settings.json')
        self.assertEqual(settings['prettier.prettierPath'],'./custom_modules/prettier')
        self.assertEqual(settings['[cpp]']['editor.defaultFormatter'],'personal.cpp')
        self.assertFalse(settings['[cpp]']['editor.formatOnSave'])
        self.assertEqual(settings['[c]']['editor.defaultFormatter'],'esbenp.prettier-vscode')
        self.assertTrue(settings['[c]']['editor.formatOnSave'])
        self.assertIn('// Keep the user', (vscode/'settings.json').read_text())
        self.assertIn('personal.extension',self.read('.vscode/extensions.json')['recommendations'])
        before={p.relative_to(self.root):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.configure('vscode')
        self.assertEqual(before,{p.relative_to(self.root):p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_invalid_json_does_not_partially_write(self):
        path = self.root / '.vscode/settings.json'
        path.parent.mkdir()
        path.write_text('{broken')
        before = sorted(str(p) for p in self.root.rglob('*'))
        with self.assertRaises((ValueError, IndexError)):
            self.configure('vscode')
        self.assertEqual(before, sorted(str(p) for p in self.root.rglob('*')))
        self.assertEqual(path.read_text(), '{broken')

    def test_jetbrains_module_dependencies_and_comments(self):
        module = self.root / '.idea/existing.iml'
        module.parent.mkdir()
        module.write_text('<module><!-- personal --><component name="NewModuleRootManager"><orderEntry type="sourceFolder" /></component></module>')
        self.configure('clion')
        tree = ET.parse(module)
        self.assertEqual([e.get('name') for e in tree.findall('./component/orderEntry') if e.get('type') == 'library'], ['Mimir Lua', 'Mimir JavaScript'])
        self.assertIn('<!-- personal -->', module.read_text())
        cfg = ET.parse(self.root / '.idea/runConfigurations/Mimir_Build.xml')
        self.assertEqual(cfg.find('./configuration/option[@name="SCRIPT_OPTIONS"]').get('value'), 'build')
        self.assertFalse((self.root / '.vscode').exists())

    def test_ide_only_skips_compiler_and_dependency_tools(self):
        scripts = self.root / 'scripts/python/tools'
        scripts.mkdir(parents=True)
        (scripts / 'configure_ide_workspace.py').write_bytes((ROOT / 'scripts/python/tools/configure_ide_workspace.py').read_bytes())
        result = subprocess.run(['bash', str(ROOT / 'config.sh'), '--ide-only', '--ide', 'vscode,jetbrain', '--build-dir', str(self.root / 'my build')], env={**os.environ, 'WORKROOT': str(self.root)}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        state = self.read('.mimir/ide/workspace.json')
        self.assertEqual(state['build_dir'], str(self.root / 'my build'))
        self.assertFalse((self.root / 'my build').exists())
        result = subprocess.run(['bash', str(ROOT / 'config.sh'), '--ide-only', '--ide', 'unknown'], env={**os.environ, 'WORKROOT': str(self.root)}, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)

    def test_jsonc_inline_and_empty_containers(self):
        for source in ['{}', '{ /*keep*/ }', '{"x":1 /*keep*/}', '{"x":1, /*keep*/}', '{"items": [ /*keep*/ ]}']:
            patched = IDE.patch_jsonc(source, {'items': ['new'], 'y': True}, {})
            self.assertEqual(IDE.Node(patched).tree['value']['items'], ['new'])
            if 'keep' in source:
                self.assertIn('keep', patched)
            self.assertEqual(patched, IDE.patch_jsonc(patched, {'items': ['new'], 'y': True}, {}))


if __name__ == '__main__':
    unittest.main()
