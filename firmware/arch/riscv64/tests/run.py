#!/usr/bin/env python3
"""Exercise the RV64 user/machine trap and FP/vector preservation on QEMU."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

arch=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--prefix',default='riscv64-linux-gnu-')
args=p.parse_args()
compiler=args.prefix+'g++';linker=args.prefix+'ld'
if not shutil.which(compiler) or not shutil.which(linker):
    p.error('RV64 cross compiler/binutils missing; pass --prefix /path/riscv64-linux-gnu-')
if not shutil.which('qemu-system-riscv64'):
    p.error('qemu-system-riscv64 is required')
with tempfile.TemporaryDirectory(prefix='mimir-rv64-context-') as name:
    out=Path(name);objects=[]
    for src in (arch/'boot.S',arch/'platform.cpp',arch/'tests/context.cpp'):
        obj=out/(src.name+'.o');objects.append(obj)
        subprocess.run([compiler,'-c','-march=rv64gc','-mabi=lp64d','-mcmodel=medany',
            '-msmall-data-limit=0','-ffreestanding','-fno-exceptions','-fno-rtti',
            '-fno-stack-protector','-fno-pie','-fno-builtin','-fno-tree-vectorize',
            '-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(obj)],check=True)
    kernel=out/'context.elf'
    subprocess.run([linker,'--no-relax','-T',str(arch/'linker.ld'),'-o',str(kernel),*map(str,objects)],check=True)
    r=subprocess.run(['qemu-system-riscv64','-machine','virt','-cpu','max','-m','2048',
        '-bios','none','-kernel',str(kernel),'-nographic','-monitor','none','-no-reboot'],
        capture_output=True,text=True,timeout=30)
    print(r.stdout,end='')
    if r.returncode or 'RV64_USER_ECALL_OK' not in r.stdout or 'FAULT' in r.stdout:
        raise RuntimeError(f'RV64 context regression failed ({r.returncode}): {r.stderr}')
    print('RV64_CONTEXT_OK user_ecall floating_point vector_state')
