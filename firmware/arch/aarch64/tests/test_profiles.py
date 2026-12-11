#!/usr/bin/env python3
"""Exercise the full native Mimir firmware, including a real target restart.

Requires existing firmware/build.py artifacts. This runs the actual embedded
CLI/Lua/registered causal_lm, never a stand-in implementation.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'firmware'))
from x86 import initialize_volume

PROFILES={
    'virt':('aarch64',None,None),
    'rpi3':('rpi3','raspi3b','kernel8.img'),
    'rpi3-512':('rpi3','raspi3ap','kernel8.img'),
    'rpi4':('rpi4','raspi4b','kernel8.img'),
}

def check(profile,artifacts,results,timeout):
    directory,machine,raw=PROFILES[profile]
    source=artifacts/directory
    manifest=json.loads((source/'manifest.json').read_text())
    results.mkdir(parents=True,exist_ok=False)
    elf=results/'firmware.elf'
    shutil.copy2(source/'mimir-firmware.elf',elf)
    binary=elf
    if raw:
        binary=results/raw
        shutil.copy2(source/'boot'/raw,binary)
    storage=results/'storage.img'
    with storage.open('wb')as stream:stream.truncate(256*1024*1024)
    initialize_volume(storage)
    for number in (1,2):
        kernel=elf if number==1 else binary
        command=[str(kernel)if item==manifest['artifacts']['firmware'] else item.replace(manifest['artifacts']['storage'],str(storage)) for item in manifest['qemu']]
        if machine:command[command.index('-machine')+1]=machine
        log=results/f'boot{number}.log'
        with log.open('w')as stream:
            process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
        text=log.read_text(errors='replace')
        marker='MIMIR_FIRMWARE_TRAINING_OK'if number==1 else'MIMIR_FIRMWARE_RESTART_OK'
        if process.returncode or marker not in text or 'MIMIR_FIRMWARE_SMOKE_OK'not in text or 'MIMIR_FIRMWARE_EXIT 0x0000000000000000'not in text:
            raise AssertionError(f'{profile} boot{number} failed: exit={process.returncode}\n{text[-12000:]}')
        if 'unsupported'in text or 'FIRMWARE_FAULT'in text:
            raise AssertionError(f'{profile}: runtime diagnostic in {log}')
    print(f'{profile.upper()}_NATIVE_MIMIR_OK causal_lm real_gradients AdamW checkpoint_restart raw_boot={bool(raw)}',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-root',type=Path,default=ROOT/'build-firmware')
    parser.add_argument('--profile',action='append',choices=PROFILES)
    parser.add_argument('--keep-dir',type=Path)
    parser.add_argument('--timeout',type=int,default=180)
    options=parser.parse_args()
    profiles=options.profile or list(PROFILES)
    def run(out):
        for profile in profiles:check(profile,options.build_root.resolve(),out/profile,options.timeout)
    if options.keep_dir:
        run(options.keep_dir.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix='mimir-aarch64-native-')as directory:run(Path(directory))

if __name__=='__main__':main()
