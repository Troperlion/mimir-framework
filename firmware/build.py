#!/usr/bin/env python3
"""Build the real native Mimir CLI and a standalone board firmware."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile
import urllib.request
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCES={
 'lua-5.3.6.tar.gz':('https://www.lua.org/ftp/lua-5.3.6.tar.gz','fc5fd69bb8736323f026672b1b7235da613d7177e72558893a0bdcd320466d60'),
 'sqlite-amalgamation-3500400.zip':('https://www.sqlite.org/2025/sqlite-amalgamation-3500400.zip','1d3049dd0f830a025a53105fc79fd2ab9431aea99e137809d064d8ee8356b032'),
}
PROFILES={
 'x86_64':dict(triple='',board='pc',machine=62),
 'aarch64':dict(triple='aarch64-linux-gnu',board='virt',machine=183,base='0x41000000',macro='BM_ARCH_AARCH64',qemu='qemu-system-aarch64'),
 'riscv64':dict(triple='riscv64-linux-gnu',board='virt',machine=243,base='0x82000000',macro='BM_ARCH_RISCV64',qemu='qemu-system-riscv64'),
}

def run(cmd,env=None,cwd=None):
 print('+',' '.join(map(str,cmd)),flush=True)
 subprocess.run(list(map(str,cmd)),check=True,env=env,cwd=cwd)

def compiler(opt,profile,suffix):
 name=(profile['triple']+'-' if profile['triple'] else '')+suffix
 if opt.toolchain_root:
  candidate=opt.toolchain_root/'usr/bin'/name
  if candidate.exists():return str(candidate)
 candidate=shutil.which(name)
 if not candidate:raise RuntimeError('Missing cross tool: '+name+' (use --toolchain-root or install the cross toolchain)')
 return candidate

def dependencies(opt,profile,out,env):
 if profile['triple']=='':return None
 prefix=out/'deps';include=prefix/'include';lib=prefix/'lib'
 include.mkdir(parents=True,exist_ok=True);lib.mkdir(exist_ok=True)
 sources=opt.sources_dir.resolve();sources.mkdir(parents=True,exist_ok=True)
 for name,(url,digest) in SOURCES.items():
  path=sources/name
  if not path.exists():
   if not opt.fetch_deps:raise RuntimeError(f'Missing {path}; use --fetch-deps to download the pinned dependency sources')
   urllib.request.urlretrieve(url,path)
  if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise RuntimeError('Source checksum mismatch: '+str(path))
 lua=out/'sources/lua-5.3.6';sqlite=out/'sources/sqlite-amalgamation-3500400'
 if not lua.exists():
  lua.parent.mkdir(parents=True,exist_ok=True)
  with tarfile.open(sources/'lua-5.3.6.tar.gz') as archive:archive.extractall(lua.parent,filter='data')
 if not sqlite.exists():
  with zipfile.ZipFile(sources/'sqlite-amalgamation-3500400.zip') as archive:archive.extractall(lua.parent)
 cc=compiler(opt,profile,'gcc');ar=compiler(opt,profile,'ar')
 flags=['-O2','-fPIC']
 if opt.toolchain_root:flags+=['--sysroot='+str(opt.toolchain_root)]
 if profile['triple'].startswith('riscv'):flags+=['-mcmodel=medany','-march=rv64gc','-mabi=lp64d']
 def compile_one(source,extra):
  obj=prefix/(source.stem+'.o')
  if not obj.exists() or obj.stat().st_mtime<source.stat().st_mtime:
   run([cc,*flags,*extra,'-c',source,'-o',obj],env)
  return obj
 if not (lib/'liblua5.3.a').exists():
  lua_sources=[p for p in (lua/'src').glob('*.c') if p.name not in ('lua.c','luac.c')]
  with ThreadPoolExecutor(max_workers=opt.jobs) as pool:objects=list(pool.map(lambda p:compile_one(p,['-DLUA_USE_POSIX']),lua_sources))
  run([ar,'rcs',lib/'liblua5.3.a',*objects],env)
 for name in ('lua.h','luaconf.h','lauxlib.h','lualib.h','lua.hpp'):shutil.copy2(lua/'src'/name,include/name)
 if not (lib/'libsqlite3.a').exists():
  obj=compile_one(sqlite/'sqlite3.c',['-DSQLITE_THREADSAFE=0','-DSQLITE_OMIT_LOAD_EXTENSION','-DSQLITE_MAX_MMAP_SIZE=0'])
  run([ar,'rcs',lib/'libsqlite3.a',obj],env)
 for name in ('sqlite3.h','sqlite3ext.h'):shutil.copy2(sqlite/name,include/name)
 return prefix

def _native_payload(opt,profile,out,env):
 cache=ROOT/'build-firmware/aarch64' if opt.board.startswith('rpi') else out
 native=cache/'native'
 if opt.payload:
  return opt.payload.resolve()
 deps=dependencies(opt,profile,cache,env)
 flags=['-DMIMIR_BUILD_CLI=ON','-DBUILD_MIMIR_STATIC=ON','-DMIMIR_BUILD_FIRMWARE=OFF',
 '-DMIMIR_VIZ_BACKEND=NONE','-DENABLE_SFML=OFF','-DENABLE_OPENMP=OFF','-DENABLE_MPI=OFF',
 '-DENABLE_FFMPEG=OFF','-DENABLE_LZ4=OFF','-DENABLE_AMP=OFF',
 '-DENABLE_VULKAN=OFF','-DENABLE_OPENCL=OFF','-DENABLE_CUDA=OFF','-DENABLE_ROCM=OFF',
 '-DMIMIR_AUTO_DETECT_GPU_BACKENDS=OFF','-DENABLE_SCRIPTING_JS=OFF','-DENABLE_SCRIPTING_RUST=OFF',
 '-DENABLE_SCRIPTING_CSHARP=OFF','-DMIMIR_ENABLE_TESTS=OFF','-DMIMIR_PORTABLE_BUILD=ON',
 '-DCMAKE_BUILD_TYPE=Release','-DMIMIR_RUNTIME_OUTPUT_DIRECTORY='+str(native/'bin')]
 if deps:
  toolchain=out/'toolchain.cmake'
  toolchain.write_text('\n'.join([
   'set(CMAKE_SYSTEM_NAME Linux)',f'set(CMAKE_SYSTEM_PROCESSOR {opt.arch})',
   f'set(CMAKE_C_COMPILER "{compiler(opt,profile,"gcc")}")',f'set(CMAKE_CXX_COMPILER "{compiler(opt,profile,"g++")}")',
   'set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)',
   f'set(CMAKE_SYSROOT "{opt.toolchain_root}")' if opt.toolchain_root else '',
   'set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)','set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY BOTH)',
   'set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE BOTH)','set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)','']))
  flags += ['-DCMAKE_TOOLCHAIN_FILE='+str(toolchain),'-DLUA_INCLUDE_DIR='+str(deps/'include'),
    '-DLUA_LIBRARY='+str(deps/'lib/liblua5.3.a'),'-DLUA_MATH_LIBRARY='+subprocess.check_output([compiler(opt,profile,'gcc'),'-print-file-name=libm.a'],env=env,text=True).strip(),'-DLUA_STATIC_LIBRARY='+str(deps/'lib/liblua5.3.a'),
    '-DSQLite3_INCLUDE_DIR='+str(deps/'include'),'-DSQLite3_LIBRARY='+str(deps/'lib/libsqlite3.a'),
    '-DSQLite3_STATIC_LIBRARY='+str(deps/'lib/libsqlite3.a'),
    '-DCMAKE_EXE_LINKER_FLAGS=-Wl,-Ttext-segment='+profile['base']]
  if opt.arch=='riscv64':flags+=['-DMIMIR_STATIC_PIE=ON','-DCMAKE_CXX_FLAGS=-fPIC -mcmodel=medany -march=rv64gc -mabi=lp64d']
 run(['cmake','-S',ROOT,'-B',native,*flags],env)
 run(['cmake','--build',native,'--target','mimir_static','--parallel',opt.jobs],env)
 frozen=out/'mimir.elf'
 shutil.copy2(native/'bin/mimir_static',frozen)
 return frozen

def native_payload(opt,profile,out,env):
 if opt.payload:return opt.payload.resolve()
 cache=ROOT/'build-firmware/aarch64' if opt.board.startswith('rpi') else out
 cache.mkdir(parents=True,exist_ok=True)
 # Different Pi BSPs share relocatable core objects, but the final link address
 # is board-specific. Freeze each output while holding the cache lock.
 with (cache/'.native-build.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  return _native_payload(opt,profile,out,env)

def archive_files(opt,out):
 args=opt.args[1:] if opt.args[:1]==['--'] else opt.args
 if not args:args=['--lua','/firmware/smoke.lua']
 files={'/mimir/.keep':b'', '/firmware/cmdline':' '.join(args).encode(), '/firmware/smoke.lua':(HERE/'examples/smoke.lua').read_bytes()}
 if opt.board=='rpi5':files['/firmware/smoke.lua']=files['/firmware/smoke.lua'].replace(b'/mimir/checkpoint',b'/tmp/mimir/checkpoint').replace(b'durable_checkpoint',b'volatile_checkpoint')
 # Explicit file embedding only: never recursively scan a dataset or directory.
 for item in opt.embed:
  source,separator,target=item.partition('=')
  if not separator or not target.startswith('/'):raise ValueError('--embed expects HOST_FILE=/absolute/guest/path')
  path=Path(source)
  if not path.is_file():raise ValueError('Embed source must be a file: '+source)
  files[target]=path.read_bytes()
 archive=out/'assets.img'
 with archive.open('wb') as stream:
  for path,data in files.items():
   encoded=path.encode();stream.write(struct.pack('<II',len(encoded),len(data))+encoded+data)
 return archive,args

def cross_firmware(opt,profile,out,payload,archive,env):
 cxx=compiler(opt,profile,'g++');ld=compiler(opt,profile,'ld');objcopy=compiler(opt,profile,'objcopy')
 flags=['-ffreestanding','-fno-builtin','-fno-exceptions','-fno-rtti','-fno-stack-protector','-fno-pie','-fno-tree-vectorize','-O2','-std=c++17','-D'+profile['macro'],'-I'+str(HERE/'runtime')]
 if opt.arch=='aarch64':flags+=['-mgeneral-regs-only']
 else:flags+=['-mcmodel=medany','-march=rv64gc','-mabi=lp64d','-msmall-data-limit=0','-mstrict-align']
 if opt.board.startswith('rpi'):flags+=['-DBM_BOARD_'+opt.board.upper()]
 objects=[]
 disk_source='rpi_sd.cpp' if opt.board in ('rpi3','rpi4') else 'no_disk.cpp' if opt.board=='rpi5' else 'virtio.cpp'
 for source in [HERE/'arch'/opt.arch/'boot.S',HERE/'arch'/opt.arch/'platform.cpp',HERE/'runtime/common.cpp',HERE/'runtime/fs.cpp',HERE/'runtime'/disk_source]:
  obj=out/(source.stem+'.o');run([cxx,*flags,'-c',source,'-o',obj],env);objects.append(obj)
 # GNU .incbin keeps the large embedded native program out of C++ compilation.
 embed=out/'embed.S'
 embed.write_text(f'.section .mimir_payload,"a"\n.incbin "{payload}"\n.section .mimir_archive,"a"\n.incbin "{archive}"\n.section .note.GNU-stack,"",%progbits\n')
 obj=out/'embed.o';run([cxx,*flags,'-c',embed,'-o',obj],env);objects.append(obj)
 firmware=out/'mimir-firmware.elf'
 layout_flags=['--defsym=BM_FIRMWARE_LOAD=0x80000','--defsym=BM_APPLICATION_LOAD=0x02000000'] if opt.board.startswith('rpi') else []
 run([ld,'-nostdlib','--no-relax',*layout_flags,'-T',HERE/'arch'/opt.arch/('kernel.ld' if opt.arch=='aarch64' else 'linker.ld'),'-o',firmware,*objects],env)
 binary=out/'mimir-firmware.bin';run([objcopy,'-O','binary',firmware,binary],env)
 from x86 import initialize_volume
 disk=out/'mimir-storage.img'
 if disk.is_symlink() or (disk.exists() and not disk.is_file()):raise RuntimeError('Refusing nonregular storage image')
 if not disk.exists():
  with disk.open('wb') as f:f.truncate(256*1024*1024)
 initialize_volume(disk)
 if opt.board.startswith('rpi'):
  boot=out/'boot';boot.mkdir(exist_ok=True)
  name='kernel_2712.img' if opt.board=='rpi5' else 'kernel8.img'
  shutil.copy2(binary,boot/name)
  (boot/'config.txt').write_text('arm_64bit=1\nkernel='+name+'\nkernel_address=0x80000\ngpu_mem=16\nenable_uart=1\ninit_uart_clock=48000000\ndtoverlay=disable-bt\n')
 attrs=subprocess.check_output([compiler(opt,profile,'readelf'),'-A',str(payload)],env=env,text=True)
 return {'firmware':str(firmware),'binary':str(binary),'storage':str(disk),'payload_elf_attributes':attrs}

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--arch',choices=list(PROFILES),default='x86_64')
 ap.add_argument('--build-dir',type=Path)
 ap.add_argument('--device',help='Device identifier from boards.json')
 ap.add_argument('--list-devices',action='store_true')
 ap.add_argument('--board',choices=['pc','virt','rpi3','rpi4','rpi5'],help='Board support package; Pi families are ARM64 only')
 ap.add_argument('--toolchain-root',type=Path)
 ap.add_argument('--sources-dir',type=Path,default=ROOT/'build-firmware/sources')
 ap.add_argument('--fetch-deps',action='store_true')
 ap.add_argument('--payload',type=Path,help='Package an existing static native Mimir ELF')
 ap.add_argument('--jobs',type=int,default=int(os.environ.get('MIMIR_BUILD_JOBS','2')))
 ap.add_argument('--build-only',action='store_true')
 ap.add_argument('--firmware',choices=['bios','uefi'],default='bios',help='x86 boot protocol')
 ap.add_argument('--embed',action='append',default=[],metavar='FILE=/guest/path')
 ap.add_argument('args',nargs=argparse.REMAINDER)
 opt=ap.parse_args()
 catalog=json.loads((HERE/'boards.json').read_text())['devices']
 if opt.list_devices:
  print(json.dumps(catalog,indent=2));return
 device=None
 if opt.device:
  if opt.device not in catalog:ap.error('Unknown device; use --list-devices')
  device=catalog[opt.device]
  if 'board' not in device:ap.error(device.get('reason','No native firmware profile for this device'))
  if device['arch']!=opt.arch:ap.error('Device requires --arch '+device['arch'])
  if opt.board and opt.board!=device['board']:ap.error('--device and --board conflict')
  opt.board=device['board']
 if opt.jobs<1:ap.error('--jobs must be positive')
 if opt.toolchain_root:opt.toolchain_root=opt.toolchain_root.resolve()
 opt.board=opt.board or ('pc' if opt.arch=='x86_64' else 'virt')
 if opt.board.startswith('rpi') and opt.arch!='aarch64':ap.error('Raspberry Pi profiles require --arch aarch64')
 if opt.arch=='x86_64' and opt.board!='pc':ap.error('x86_64 requires --board pc')
 if opt.arch!='x86_64' and opt.board=='pc':ap.error('pc requires --arch x86_64')
 profile=dict(PROFILES[opt.arch]);profile['board']=opt.board
 if opt.board.startswith('rpi'):profile['base']='0x02000000'
 out=(opt.build_dir or ROOT/'build-firmware'/(opt.board if opt.board.startswith('rpi') else opt.arch)).resolve();out.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ)
 if opt.toolchain_root:
  env['LD_LIBRARY_PATH']=str(opt.toolchain_root/'usr/lib/x86_64-linux-gnu')+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
  env['PATH']=str(opt.toolchain_root/'usr/bin')+':'+env.get('PATH','')
 original=native_payload(opt,profile,out,env).resolve()
 payload=out/'mimir.elf'
 if original!=payload:shutil.copy2(original,payload)
 elf_header=payload.read_bytes()[:64]
 if len(elf_header)<64 or elf_header[:6]!=b'\x7fELF\x02\x01' or struct.unpack_from('<H',elf_header,18)[0]!=profile['machine'] or struct.unpack_from('<H',elf_header,16)[0]!=2:
  ap.error('Payload must be a matching little-endian ELF64')
 inspect=compiler(opt,profile,'readelf') if profile['triple'] else shutil.which('readelf')
 dynamic=subprocess.check_output([inspect,'-d',str(payload)],env=env,text=True)
 segments=subprocess.check_output([inspect,'-l',str(payload)],env=env,text=True)
 if '(NEEDED)' in dynamic or 'INTERP' in segments:ap.error('Firmware requires a fully static ELF: dynamic dependencies detected')
 archive,args=archive_files(opt,out)
 if opt.arch=='x86_64':
  from x86 import build_x86,qemu_command
  artifacts=build_x86(out,payload,archive,args,ROOT)
  qemu=qemu_command(artifacts,opt.firmware)
 else:
  artifacts=cross_firmware(opt,profile,out,payload,archive,env)
  qemu=[profile['qemu'],'-machine','virt','-cpu','cortex-a72' if opt.arch=='aarch64' else 'max','-m','2048','-smp','1','-display','none','-serial','stdio','-monitor','none','-no-reboot']
  if opt.board.startswith('rpi'):
   qemu=[profile['qemu'],'-machine','raspi3b' if opt.board=='rpi3' else 'raspi4b','-display','none','-serial','stdio','-monitor','none','-no-reboot','-semihosting-config','enable=on,target=native']
  if opt.arch=='riscv64':qemu+=['-bios','none']
  qemu+=['-kernel',artifacts['firmware']]
  if opt.board in ('rpi3','rpi4'):qemu+=['-drive',f'file={artifacts["storage"]},format=raw,if=sd']
  elif opt.board=='virt':qemu+=['-drive',f'file={artifacts["storage"]},format=raw,if=none,id=mimir','-device','virtio-blk-device,drive=mimir']
  if opt.arch=='aarch64':qemu+=['-semihosting-config','enable=on,target=native']
 manifest={'architecture':opt.arch,'board':profile['board'],'validation':('compile_only' if opt.board=='rpi5' else 'qemu_reference'),'minimum_ram_mib':(512 if opt.board.startswith('rpi') else 2048),'payload':str(payload),'command':args,'artifacts':artifacts,'device':opt.device,'device_validation':device,'persistent_storage':opt.board!='rpi5','qemu':(None if opt.board=='rpi5' else list(map(str,qemu)))}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(manifest,indent=2),flush=True)
 if not opt.build_only:
  if opt.board=='rpi5':ap.error('Pi 5 has no QEMU machine; use --build-only. Physical boot is not validated.')
  status=subprocess.run(qemu,env=env).returncode
  if status not in ((0,1) if opt.arch=='x86_64' else (0,)):raise SystemExit(status or 1)

if __name__=='__main__':main()
