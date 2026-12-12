#!/usr/bin/env python3
"""Use Lua's official PUC-Rio mirror without changing vcpkg's archive hash."""
import argparse
from pathlib import Path
import re
import shutil

ORIGIN='https://www.lua.org/ftp/lua-${VERSION}.tar.gz'
MIRROR='https://www.tecgraf.puc-rio.br/lua/mirror/ftp/lua-${VERSION}.tar.gz'


def prepare(root: Path, overlay: Path) -> Path:
    source=root/'ports/lua'
    original=(source/'portfile.cmake').read_text(encoding='utf-8')
    anchor=f'URLS "{ORIGIN}"'
    if original.count(anchor)!=1:
        raise ValueError('Unexpected Lua port download declaration; review the upstream port')
    checksum=re.search(r'\bSHA512\s+([a-fA-F0-9]{128})\b',original)
    if checksum is None:
        raise ValueError('Lua port has no explicit SHA-512; refusing to alter its downloads')
    patched=original.replace(anchor,f'URLS\n    "{MIRROR}"\n    "{ORIGIN}"',1)
    assert re.search(r'\bSHA512\s+([a-fA-F0-9]{128})\b',patched).group(1)==checksum.group(1)
    target=overlay/'lua'
    if target.resolve()==source.resolve():
        raise ValueError('Overlay must be separate from the original vcpkg port')
    shutil.copytree(source,target,dirs_exist_ok=True)
    (target/'portfile.cmake').write_text(patched,encoding='utf-8')
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vcpkg-root',type=Path,required=True)
    parser.add_argument('--overlay',type=Path,required=True)
    args=parser.parse_args()
    print('Lua mirror overlay:',prepare(args.vcpkg_root,args.overlay))
