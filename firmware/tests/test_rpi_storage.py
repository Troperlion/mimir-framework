#!/usr/bin/env python3
"""Run native libc checkpoint/reboot tests on Raspberry Pi SDHCI controllers."""
import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'firmware'))
from x86 import initialize_volume


def run(command,environment):
    print('+',' '.join(map(str,command)),flush=True)
    subprocess.run(list(map(str,command)),env=environment,check=True)


def check(board,cross,work,environment,timeout):
    macro,machine=('RPI3','raspi3b') if board=='rpi3' else ('RPI4','raspi4b')
    out=work/board;out.mkdir()
    compiler=cross/'usr/bin/aarch64-linux-gnu-g++'
    linker=cross/'usr/bin/aarch64-linux-gnu-ld'
    payload=out/'probe.elf'
    run([compiler,f'--sysroot={cross}','-static','-fno-pie','-no-pie','-O2',
         '-Wl,-Ttext-segment=0x02000000',ROOT/'firmware/tests/storage_probe.cpp',
         '-o',payload],environment)
    path=b'/mimir/.keep';archive=out/'assets.img'
    archive.write_bytes(struct.pack('<II',len(path),0)+path)
    embed=out/'embed.S'
    embed.write_text(f'.section .mimir_payload,"a"\n.incbin "{payload}"\n.section .mimir_archive,"a"\n.incbin "{archive}"\n.section .note.GNU-stack,"",%progbits\n')
    sources=[ROOT/'firmware/arch/aarch64/boot.S',ROOT/'firmware/arch/aarch64/platform.cpp',
             ROOT/'firmware/runtime/common.cpp',ROOT/'firmware/runtime/fs.cpp',
             ROOT/'firmware/runtime/rpi_sd.cpp',embed]
    objects=[]
    for source in sources:
        obj=out/(source.stem+'.o')
        run([compiler,'-std=c++17','-O2','-ffreestanding','-fno-builtin','-fno-pie',
             '-fno-exceptions','-fno-rtti','-fno-stack-protector',
             '-DBM_ARCH_AARCH64',f'-DBM_BOARD_{macro}','-mgeneral-regs-only',
             '-c',source,'-o',obj],environment)
        objects.append(obj)
    kernel=out/'firmware.elf'
    run([linker,'--defsym','BM_FIRMWARE_LOAD=0x80000','--defsym',
         'BM_APPLICATION_LOAD=0x02000000','-nostdlib','-T',
         ROOT/'firmware/arch/aarch64/kernel.ld','-o',kernel,*objects],environment)
    # Sparse image files exercise both CSDv1 byte addressing and CSDv2 SDHC
    # sector addressing without allocating gigabytes of host disk storage.
    for kind,capacity in [('sdsc',256*1024*1024),('sdhc',8*1024*1024*1024)]:
        disk=out/(kind+'.img')
        with disk.open('wb') as stream:stream.truncate(capacity)
        initialize_volume(disk)
        for boot in (1,2):
            log=out/f'{kind}-{boot}.serial.log'
            result=subprocess.run(['qemu-system-aarch64','-M',machine,'-kernel',str(kernel),
                '-display','none','-serial',f'file:{log}','-monitor','none',
                '-semihosting-config','enable=on,target=native','-no-reboot',
                '-drive',f'if=sd,file={disk},format=raw'],env=environment,timeout=timeout)
            text=log.read_text(errors='replace')
            marker='MIMIR_FIRMWARE_STORAGE_FIRST_OK' if boot==1 else 'MIMIR_FIRMWARE_STORAGE_RESTART_OK'
            addressing=' SDHC\n' if kind=='sdhc' else ' SDSC\n'
            if result.returncode or marker not in text or addressing not in text or 'MIMIR_FIRMWARE_FAULT' in text or 'unsupported native syscall' in text:
                raise RuntimeError(f'{board} {kind} boot{boot} failed ({result.returncode}):\n{text}')
            print(f'{board} {kind} boot={boot} exact_checkpoint_io=OK',flush=True)
    print(board.upper()+'_SDHCI_STORAGE_TEST_OK sdsc sdhc atomic_latest exact_reboot',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cross-root',type=Path,default=Path('/'))
    parser.add_argument('--board',choices=['rpi3','rpi4','both'],default='both')
    parser.add_argument('--keep-dir',type=Path)
    parser.add_argument('--timeout',type=int,default=60)
    options=parser.parse_args()
    if not shutil.which('qemu-system-aarch64'):parser.error('qemu-system-aarch64 is required')
    cross=options.cross_root.resolve()
    if not (cross/'usr/bin/aarch64-linux-gnu-g++').exists():parser.error('AArch64 cross compiler missing under --cross-root')
    environment=dict(os.environ)
    library=str(cross/'usr/lib/x86_64-linux-gnu')
    if environment.get('LD_LIBRARY_PATH'):library+=':'+environment['LD_LIBRARY_PATH']
    environment['LD_LIBRARY_PATH']=library
    boards=['rpi3','rpi4'] if options.board=='both' else [options.board]
    if options.keep_dir:
        options.keep_dir.mkdir(parents=True,exist_ok=True)
        work=Path(tempfile.mkdtemp(prefix='rpi-sd-',dir=options.keep_dir))
        for board in boards:check(board,cross,work,environment,options.timeout)
        print('Evidence:',work)
    else:
        with tempfile.TemporaryDirectory(prefix='mimir-rpi-sd-') as name:
            for board in boards:check(board,cross,Path(name),environment,options.timeout)
    print('MIMIR_RPI_SDHCI_STORAGE_TEST_OK')


if __name__=='__main__':main()
