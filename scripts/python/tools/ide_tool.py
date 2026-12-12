#!/usr/bin/env python3
"""Shared, explicitly invoked framework tools for IDE tasks and run configurations."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[3]


def run(*args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)


def package_mpk():
    folder = ROOT / 'ide/vscode-mpk'
    pkg = json.loads((folder / 'package.json').read_text())
    manifest = ET.Element('PackageManifest', {'Version': '2.0.0', 'xmlns': 'http://schemas.microsoft.com/developer/vsx-schema/2011'})
    meta = ET.SubElement(manifest, 'Metadata')
    ET.SubElement(meta, 'Identity', {'Language': 'fr-FR', 'Id': pkg['name'], 'Version': pkg['version'], 'Publisher': pkg['publisher']})
    ET.SubElement(meta, 'DisplayName').text = pkg['displayName']
    ET.SubElement(meta, 'Description').text = pkg['description']
    props = ET.SubElement(meta, 'Properties')
    for key, value in {'Engine': pkg['engines']['vscode'], 'ExecutesCode': 'true', 'ExtensionKind': 'workspace'}.items():
        ET.SubElement(props, 'Property', {'Id': 'Microsoft.VisualStudio.Code.' + key, 'Value': value})
    install = ET.SubElement(manifest, 'Installation')
    ET.SubElement(install, 'InstallationTarget', {'Id': 'Microsoft.VisualStudio.Code'})
    ET.SubElement(manifest, 'Dependencies')
    assets = ET.SubElement(manifest, 'Assets')
    for typ, name in [('Microsoft.VisualStudio.Code.Manifest', 'package.json'), ('Microsoft.VisualStudio.Services.Content.Details', 'README.md'), ('Microsoft.VisualStudio.Services.Content.License', 'LICENSE')]:
        ET.SubElement(assets, 'Asset', {'Type': typ, 'Path': 'extension/' + name, 'Addressable': 'true'})
    content = ET.Element('Types', {'xmlns': 'http://schemas.openxmlformats.org/package/2006/content-types'})
    for ext, mime in {'json': 'application/json', 'js': 'text/javascript', 'md': 'text/markdown', 'xml': 'text/xml', 'vsixmanifest': 'text/xml'}.items():
        ET.SubElement(content, 'Default', {'Extension': ext, 'ContentType': mime})
    ET.SubElement(content, 'Override', {'PartName': '/extension/LICENSE', 'ContentType': 'text/plain'})
    ET.SubElement(content, 'Override', {'PartName': '/extension/COPYRIGHT', 'ContentType': 'text/plain'})
    output = folder / 'dist' / f"{pkg['name']}-{pkg['version']}.vsix"
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('extension.vsixmanifest', ET.tostring(manifest, encoding='utf-8', xml_declaration=True))
        archive.writestr('[Content_Types].xml', ET.tostring(content, encoding='utf-8', xml_declaration=True))
        archive.write(ROOT / 'LICENSE', 'extension/LICENSE')
        archive.write(ROOT / 'COPYRIGHT', 'extension/COPYRIGHT')
        for file in sorted(folder.rglob('*')):
            if file.is_file() and not any(part in {'dist', 'node_modules', '.git', '__pycache__'} for part in file.relative_to(folder).parts) and file.suffix not in {'.vsix', '.py'}:
                archive.write(file, 'extension/' + file.relative_to(folder).as_posix())
    print(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'check-api', 'generate-api', 'package-vscode', 'install-vscode', 'annotor'])
    args = parser.parse_args()
    try:
        state = ROOT / '.mimir/ide/workspace.json'
        build = Path(json.loads(state.read_text())['build_dir']) if state.exists() else ROOT / 'build'
        if args.action == 'build':
            run('cmake', '--build', build, '--parallel')
        elif args.action in {'check-api', 'generate-api'}:
            candidates = []
            cache = build / 'CMakeCache.txt'
            if cache.exists():
                for line in cache.read_text().splitlines():
                    if line.startswith('MIMIR_RUNTIME_OUTPUT_DIRECTORY:'):
                        directory = Path(line.split('=', 1)[1])
                        candidates.append(directory if directory.is_absolute() else build / directory)
            candidates += [build / 'bin', build / 'bin/Release', build / 'bin/Debug', ROOT / 'bin']
            binary = next((p / name for p in candidates for name in ['mimir', 'mimir.exe'] if (p / name).is_file()), None)
            if binary is None:
                raise ValueError('Binaire mimir absent ; compiler le framework avant de générer ou vérifier les stubs.')
            command = [sys.executable, ROOT / 'scripts/python/tools/generate_ide_helpers.py', '--binary', binary]
            if args.action == 'check-api':
                command.append('--check')
            run(*command)
        elif args.action in {'package-vscode', 'install-vscode'}:
            run(sys.executable, ROOT / 'ide/vscode-annotor/build_vsix.py')
            packages = [package_mpk()]
            annotor = ROOT / 'ide/vscode-annotor'
            pkg = json.loads((annotor / 'package.json').read_text())
            packages.append(annotor / 'dist' / f"{pkg['name']}-{pkg['version']}.vsix")
            if args.action == 'install-vscode':
                code = shutil.which('code') or shutil.which('codium')
                if not code:
                    raise ValueError('Commande code/codium absente ; installer les VSIX locaux depuis le menu Extensions.')
                for package in packages:
                    run(code, '--install-extension', package, '--force')
        else:
            print('Annotor : http://127.0.0.1:8080', flush=True)
            run('php', '-S', '127.0.0.1:8080', '-t', ROOT / 'annotator')
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, '[IDE] ' + str(error) + '\n')


if __name__ == '__main__':
    main()
