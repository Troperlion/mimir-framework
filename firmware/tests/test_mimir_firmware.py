#!/usr/bin/env python3
"""Run the real registered Mimir model and checkpoint across two firmware boots."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'firmware'))
from x86 import ensure_volume,qemu_command

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--build-root',type=Path,default=ROOT/'build-firmware')
parser.add_argument('--profiles',nargs='+',default=['x86_64','aarch64','riscv64','rpi3','rpi4'])
parser.add_argument('--timeout',type=int,default=180)
parser.add_argument('--keep-dir',type=Path)
opt=parser.parse_args()

def check(profile,work):
 manifest_path=opt.build_root.resolve()/profile/'manifest.json'
 manifest=json.loads(manifest_path.read_text())
 if not manifest['qemu']:raise RuntimeError('No validated QEMU profile: '+profile)
 modes=('bios','uefi') if profile=='x86_64' else ('native',)
 for mode in modes:
  out=work/profile/mode;out.mkdir(parents=True,exist_ok=True)
  artifacts=dict(manifest['artifacts'])
  storage=out/'mimir-storage.img';ensure_volume(storage)
  if mode=='bios':
   # Copy only the boot/payload reservation; checkpoints start empty in this
   # isolated volume. Never modify the user's original firmware or profiles.
   disk=out/'mimir-bios.bin'
   with Path(artifacts['bios']).open('rb') as src,disk.open('wb') as dst:
    left=64*1024*1024
    while left:
     chunk=src.read(min(left,1024*1024))
     if not chunk:break
     dst.write(chunk);left-=len(chunk)
    dst.truncate(256*1024*1024)
   artifacts['bios']=str(disk)
  artifacts['storage']=str(storage)
  for boot in (1,2):
   log=out/f'boot{boot}.log'
   if profile=='x86_64':cmd=qemu_command(artifacts,mode,serial='file:'+str(log))
   else:
    cmd=list(manifest['qemu'])
    serial=cmd.index('-serial')+1;cmd[serial]='file:'+str(log)
    original=manifest['artifacts']['storage']
    cmd=[part.replace(original,str(storage)) if isinstance(part,str) else part for part in cmd]
   result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=opt.timeout)
   output=log.read_text(errors='replace')
   required='MIMIR_FIRMWARE_TRAINING_OK' if boot==1 else 'MIMIR_FIRMWARE_RESTART_OK'
   expected_code=1 if profile=='x86_64' else 0
   assert result.returncode==expected_code,(profile,mode,boot,result.returncode,result.stdout.decode(errors='replace'),output[-3000:])
   assert required in output and 'MIMIR_FIRMWARE_SMOKE_OK' in output,(profile,mode,boot,output[-5000:])
   assert 'unsupported syscall' not in output and 'unsupported native syscall' not in output,output
  print(f'MIMIR_FIRMWARE_{profile.upper()}_{mode.upper()}_OK native_model gradients AdamW exact_resume durable_restart',flush=True)

if opt.keep_dir:
 work=opt.keep_dir.resolve();work.mkdir(parents=True,exist_ok=True)
 for profile in opt.profiles:check(profile,work)
else:
 with tempfile.TemporaryDirectory(prefix='mimir-firmware-model-') as name:
  for profile in opt.profiles:check(profile,Path(name))
print('MIMIR_MULTIPLATFORM_FRAMEWORK_OK',flush=True)
