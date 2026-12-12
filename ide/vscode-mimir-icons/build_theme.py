#!/usr/bin/env python3
"""Build an offline VSIX overlay from the locally installed Material icon theme.

Never edits an installed extension or the user's editor settings.
"""
import argparse
import copy
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import zipfile

HERE = Path(__file__).resolve().parent
VERSION = '1.0.2'
FOLDERS = {
    'mimir': ['mimir', 'tensor-2'],
    'architectures': ['_archi', 'architectures'],
    'models': ['models', 'mimir-model-hub'],
    'datasets': ['dataset', 'datasets', 'corpus'],
    'tokenizer': ['tokenizer', 'tokenizers'],
    'checkpoint': ['checkpoint', 'checkpoints'],
    'spill': ['.mimir-spill', 'spill'],
    'training': ['training', 'train', 'pretraining'],
    'inference': ['inferences', 'inference'],
    'validation': ['validation', 'evaluation'],
    'exports': ['exports'],
    'runtimes': ['runtimes', 'cpu', 'cuda', 'rocm', 'vulkan', 'opencl', 'fpga'],
    'viz': ['viz'],
    'snapshots': ['snapshots'],
    'rawfolder': ['rawfolder', 'raw_folder', 'raw-folder', 'final'],
}
FILE_NAMES = {
    'architecture': ['architecture.mpk', 'architecture.json'],
    'compiled': ['architecture.mpk.bin'],
    'index': ['dataset.index.json'],
    'tokenizer': ['tokenizer.json', 'tokenizer.model', 'tokenizer_config.json',
                  'original-tokenizer.model', 'original-tokenizer.json', 'original-tokenizer_config.json'],
    'bpe': ['merges.txt', 'bpe_merges.json'],
    'checkpoint': ['checkpoint.safetensors', 'model.safetensors'],
    'weights': ['weights.safetensors'],
    'buffer': ['tokenizer-preparation.buffer', 'tokenizer-preparation.buffer.counts'],
    'mimir': ['mimir', 'run_mimir.sh', 'mimir-api.lua'],
    'model': ['causallmmodel.cpp', 'causallmmodel.hpp'],
    'validation': ['validation_report.json'],
    'viz': ['vizwindow.cpp', 'asyncmonitor.hpp'],
    'rawfolder': ['manifest.json'],
}
EXTENSIONS = {'mpk': 'architecture', 'mpk.bin': 'compiled', 'safetensors': 'weights',
              'mimir': 'mimir', 'bpe': 'bpe', 'buffer': 'buffer',
              'buffer.counts': 'buffer', 'counts.merge0': 'buffer', 'counts.merge1': 'buffer'}
EXTENSIONS.update({'debug.json':'debugjson',
                   'rawfolder':'rawfolder', 'raw_folder':'rawfolder', 'raw-folder':'rawfolder'})
SCRIPT_PATTERNS = {'train*.*':'training', 'generate*.*':'inference'}


def matching_script_icon(name):
    name=name.lower()
    # DebugJSON wins over a script prefix (train_model.debug.json).
    if name.endswith('.debug.json'):
        return None
    for pattern,icon in SCRIPT_PATTERNS.items():
        if fnmatch.fnmatchcase(name,pattern):
            return icon
    return None


def discover_scripts(roots):
    skipped={'.git','.venv','venv','node_modules','__pycache__','dist','build','build-colab',
             'bin','checkpoint','checkpoints','dataset','datasets','exports','snapshots',
             'outputs','.mimir-spill','.archives'}
    matches={}
    for root in roots:
        for _,children,files in os.walk(root,followlinks=False):
            children[:]=sorted(child for child in children if child.lower() not in skipped)
            for name in files:
                icon=matching_script_icon(name)
                if icon:
                    matches[name.lower()]=icon
    return dict(sorted(matches.items()))


def installed_base():
    # This user's actual theme first, then the official current extension.
    for name in ('rafapaulin.try-material-icon-theme', 'pkief.material-icon-theme'):
        matches = sorted((Path.home()/'.vscode/extensions').glob(name+'-*'), key=lambda p:p.stat().st_mtime, reverse=True)
        if matches:
            return matches[0]
    raise SystemExit('No installed Material theme. Pass --base-extension /path/to/extension')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-extension', type=Path)
    parser.add_argument('--rawfolder-root', type=Path, action='append',
                        help='Checkpoint root to inspect for RawFolder names (repeatable; default: project checkpoint/checkpoints/exports/snapshots)')
    parser.add_argument('--script-root',type=Path,action='append',
                        help='Source tree for train*.* / generate*.* names (repeatable; default: project root)')
    args = parser.parse_args()
    base = (args.base_extension or installed_base()).resolve()
    package = json.loads((base/'package.json').read_text())
    themes = package['contributes']['iconThemes']
    theme_entry = next((t for t in themes if t['id']=='material-icon-theme'), themes[0])
    base_theme = (base/theme_entry['path']).resolve()
    theme = copy.deepcopy(json.loads(base_theme.read_text()))
    rawfolder_names=set(FOLDERS['rawfolder'])
    roots=args.rawfolder_root or [HERE.parents[1]/name for name in ('checkpoint','checkpoints','exports','snapshots')]
    detected=set()
    for root in roots:
        root=root.resolve()
        if not root.is_dir():
            continue
        for directory,children,files in os.walk(root,followlinks=False):
            directory=Path(directory)
            manifest_path=directory/'manifest.json'
            if 'manifest.json' in files:
                try:
                    if manifest_path.stat().st_size<=2*1024*1024:
                        data=json.loads(manifest_path.read_text())
                        if data.get('format')=='mimir_raw_checkpoint':
                            detected.add(directory.name.lower())
                            children[:]=[]  # Never descend into weight tensor files.
                except (OSError, ValueError, AttributeError):
                    pass
            if len(directory.relative_to(root).parts)>=4:
                children[:]=[]
    rawfolder_names.update(detected)
    script_names=discover_scripts(args.script_root or [HERE.parents[1]])
    dist = HERE/'dist'
    work = dist/'extension'
    if work.exists():
        shutil.rmtree(work)
    (work/'icons/material').mkdir(parents=True)
    (work/'icons/mimir').mkdir()
    # Copy every source icon referenced by the base, keeping mappings for C++,
    # Python, Lua, Git, etc. Relative paths never point outside the VSIX.
    copied = {}
    for definition in theme['iconDefinitions'].values():
        if 'iconPath' not in definition:
            raise SystemExit('Font-based themes are not supported by this SVG pack builder')
        source = (base_theme.parent/definition['iconPath']).resolve()
        if not source.is_relative_to(base):
            raise SystemExit(f'Base icon escapes extension: {source}')
        if source not in copied:
            name = hashlib.sha256(str(source.relative_to(base)).encode()).hexdigest()[:12]+source.suffix
            shutil.copy2(source, work/'icons/material'/name)
            copied[source] = './icons/material/'+name
        definition['iconPath'] = copied[source]
    for source in sorted((HERE/'icons').glob('*.svg')):
        ET.parse(source)
        shutil.copy2(source,work/'icons/mimir'/source.name)
        theme['iconDefinitions']['mimir-'+source.stem]={'iconPath':'./icons/mimir/'+source.name}
    for mode in (theme, theme.setdefault('light',{}), theme.setdefault('highContrast',{})):
        for category, names in FOLDERS.items():
            if category=='rawfolder':
                names=sorted(rawfolder_names)
            for name in names:
                mode.setdefault('folderNames',{})[name]='mimir-folder-'+category
                mode.setdefault('folderNamesExpanded',{})[name]='mimir-folder-'+category+'-open'
        for name in ('tensor-2','mimir','mímir'):
            mode.setdefault('rootFolderNames',{})[name]='mimir-folder-mimir'
            mode.setdefault('rootFolderNamesExpanded',{})[name]='mimir-folder-mimir-open'
        for glyph, names in FILE_NAMES.items():
            for name in names:
                mode.setdefault('fileNames',{})[name]='mimir-file-'+glyph
        for extension,glyph in EXTENSIONS.items():
            mode.setdefault('fileExtensions',{})[extension]='mimir-file-'+glyph
        for name,glyph in script_names.items():
            mode.setdefault('fileNames',{})[name]='mimir-file-'+glyph
    theme['hidesExplorerArrows']=False
    manifest = {
        'name':'mimir-material-icons','displayName':"Mímir · Try's Material Icons",
        'description':'Mímir explorer icons with the existing Material icon associations preserved.',
        'version':VERSION,'publisher':'mimir-local','engines':{'vscode':'^1.70.0'},
        'categories':['Themes'],'license':'GPL-2.0-only',
        'contributes':{'iconThemes':[{'id':'mimir-material-icons','label':"Mímir · Try's Material Icons",
                                     'path':'./mimir-icon-theme.json'}]},
    }
    (work/'package.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (work/'mimir-icon-theme.json').write_text(json.dumps(theme,ensure_ascii=False,indent=2)+'\n')
    license_file = next((p for p in base.iterdir() if p.name.lower() in ('license','license.md','license.txt')),None)
    if not license_file:
        raise SystemExit('The base theme license must be present before bundling its SVGs')
    shutil.copy2(license_file,work/'LICENSE.material.txt')
    shutil.copy2(HERE.parents[1]/'LICENSE',work/'LICENSE.mimir.txt')
    shutil.copy2(HERE.parents[1]/'COPYRIGHT',work/'COPYRIGHT.mimir.txt')
    shutil.copy2(HERE/'README.md',work/'README.md')
    origin={'base':package['publisher']+'.'+package['name'],'version':package['version'],
            'original_mimir_svgs':len(list((HERE/'icons').glob('*.svg'))),'preserved_base_icons':len(copied),
            'detected_rawfolder_names':sorted(detected),
            'script_patterns':SCRIPT_PATTERNS,'detected_script_names':script_names}
    (work/'NOTICE.json').write_text(json.dumps(origin,indent=2)+'\n')
    # Validate every association and every packaged path before making the VSIX.
    definitions=theme['iconDefinitions']
    for section in (theme,theme['light'],theme['highContrast']):
        for field in ('fileNames','fileExtensions','folderNames','folderNamesExpanded','rootFolderNames','rootFolderNamesExpanded','languageIds'):
            for reference in section.get(field,{}).values():
                assert reference in definitions,(field,reference)
    for definition in definitions.values():
        assert (work/definition['iconPath']).is_file(),definition
    xml = f'''<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">
<Metadata><Identity Language="en-US" Id="mimir-material-icons" Version="{VERSION}" Publisher="mimir-local"/>
<DisplayName>Mímir Material Icons</DisplayName><Description xml:space="preserve">Mímir SVG explorer icons, based on the locally installed Material theme.</Description>
<Tags>mimir,material,icons</Tags><Categories>Themes</Categories><GalleryFlags>Public</GalleryFlags>
<Properties><Property Id="Microsoft.VisualStudio.Code.Engine" Value="^1.70.0"/>
<Property Id="Microsoft.VisualStudio.Code.ExtensionDependencies" Value=""/>
<Property Id="Microsoft.VisualStudio.Code.ExtensionPack" Value=""/>
<Property Id="Microsoft.VisualStudio.Code.LocalizedLanguages" Value=""/>
<Property Id="Microsoft.VisualStudio.Code.ExecutesCode" Value="false"/></Properties></Metadata>
<Installation><InstallationTarget Id="Microsoft.VisualStudio.Code"/></Installation><Dependencies/>
<Assets><Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>
<Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true"/>
<Asset Type="Microsoft.VisualStudio.Services.Content.License" Path="extension/LICENSE.mimir.txt" Addressable="true"/></Assets>
</PackageManifest>'''
    content_types='''<?xml version="1.0" encoding="utf-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="json" ContentType="application/json"/><Default Extension="svg" ContentType="image/svg+xml"/><Default Extension="txt" ContentType="text/plain"/><Default Extension="md" ContentType="text/markdown"/><Default Extension="vsixmanifest" ContentType="text/xml"/></Types>'''
    output=dist/f'mimir-material-icons-{VERSION}.vsix'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('extension.vsixmanifest',xml)
        archive.writestr('[Content_Types].xml',content_types)
        for path in sorted(work.rglob('*')):
            if path.is_file():
                archive.write(path,'extension/'+str(path.relative_to(work)))
    print(json.dumps(origin,indent=2))
    print(output)


if __name__=='__main__':
    main()
