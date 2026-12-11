#!/usr/bin/env python3
"""Prepare target-OS CMake arguments without producing a bare-metal image."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from build import PROFILES, ROOT, compiler, dependencies

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--arch',required=True,choices=('x86_64','aarch64','riscv64'))
parser.add_argument('--build-dir',required=True,type=Path)
parser.add_argument('--toolchain-root',type=Path)
parser.add_argument('--sources-dir',type=Path,default=ROOT/'build-firmware/sources')
parser.add_argument('--fetch-deps',action='store_true')
parser.add_argument('--jobs',type=int,default=int(os.environ.get('MIMIR_BUILD_JOBS','2')))
parser.add_argument('--output',required=True,type=Path)
opt=parser.parse_args()
if opt.jobs<1:parser.error('--jobs must be positive')
opt.board='virt'
if opt.toolchain_root:opt.toolchain_root=opt.toolchain_root.resolve()
env=dict(os.environ)
if opt.toolchain_root:
 env['LD_LIBRARY_PATH']=str(opt.toolchain_root/'usr/lib/x86_64-linux-gnu')+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
 env['PATH']=str(opt.toolchain_root/'usr/bin')+':'+env.get('PATH','')
profile=dict(PROFILES[opt.arch])
if opt.arch=='x86_64':profile['triple']='x86_64-linux-gnu'
# Resolve the compiler before downloading or building dependencies.
cc=compiler(opt,profile,'gcc');cxx=compiler(opt,profile,'g++')
out=opt.build_dir.resolve();out.mkdir(parents=True,exist_ok=True)
prefix=dependencies(opt,profile,out/'cross',env)
toolchain=out/'mimir-native-toolchain.cmake'
def quoted(value):return str(value).replace('\\','/').replace('"','\\"')
lines=['set(CMAKE_SYSTEM_NAME Linux)',f'set(CMAKE_SYSTEM_PROCESSOR {opt.arch})',
 f'set(CMAKE_C_COMPILER "{quoted(cc)}")',f'set(CMAKE_CXX_COMPILER "{quoted(cxx)}")',
 'set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)',
 'set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)',
 'set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY BOTH)',
 'set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE BOTH)',
 'set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)']
if opt.toolchain_root:lines.append(f'set(CMAKE_SYSROOT "{quoted(opt.toolchain_root)}")')
toolchain.write_text('\n'.join(lines)+'\n')
math=subprocess.check_output([cc,'-print-file-name=libm.a'],env=env,text=True).strip()
args=['-DCMAKE_TOOLCHAIN_FILE='+str(toolchain),'-DCMAKE_SYSTEM_PROCESSOR='+opt.arch,
 '-DLUA_INCLUDE_DIR='+str(prefix/'include'),'-DLUA_LIBRARY='+str(prefix/'lib/liblua5.3.a'),
 '-DLUA_STATIC_LIBRARY='+str(prefix/'lib/liblua5.3.a'),'-DLUA_MATH_LIBRARY='+math,
 '-DSQLite3_INCLUDE_DIR='+str(prefix/'include'),'-DSQLite3_LIBRARY='+str(prefix/'lib/libsqlite3.a'),
 '-DSQLite3_STATIC_LIBRARY='+str(prefix/'lib/libsqlite3.a'),'-DMIMIR_BUILD_FIRMWARE=OFF',
 '-DMIMIR_PORTABLE_BUILD=ON']
opt.output.write_text(json.dumps({'cmake_args':args,'environment':{key:env[key] for key in ('PATH','LD_LIBRARY_PATH') if key in env}},indent=2)+'\n')
print('Native Linux target prepared: '+opt.arch,flush=True)
