#!/usr/bin/env python3
"""Check Linux ABI buffer boundaries and allocator reuse without privileged CPU instructions."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[4]
kernel = root / 'examples/arcade/baremetal/runtime/kernel.cpp'
source = r'''
#include "KERNEL_PATH"
extern "C" {
uint64_t bm_gdt[7]={};
void* bm_exception_stubs[32]={};
void bm_syscall_entry(){}
void bm_enter_user(uint64_t,uint64_t){}
long bm_fs_call(long,long,long,long,long,long,long){return -38;}
void bm_fs_initialize(){}
void bm_fs_seed(const char*,const void*,size_t){}
void bm_fs_mount_disk(){}
long bm_fs_flush(){return 0;}
bool bm_fs_volatile(){return false;}
uint64_t bm_efi_live=0;
bool bm_efi_prepare(uint32_t,uint32_t){return false;}
void bm_efi_input_poll(){}
bool bm_efi_has_keyboard(){return false;}
bool bm_efi_ps2_owned(){return true;}
bool bm_efi_framebuffer(void*){return false;}
uintptr_t bm_efi_allocate(size_t,uintptr_t){return 0;}
bool bm_efi_relocate_module(uint32_t*,uint32_t*){return false;}
}
#if BM_ENABLE_CONSOLE
namespace bm_console {
size_t readline(const Io&,char*,size_t,bool){return 0;}
bool boot_menu(const Io&,char*,size_t,const char*){return true;}
}
#endif
struct Guard {uint64_t before;unsigned char object[112];uint64_t after;};
struct Usage {uint64_t before;unsigned char object[144];uint64_t after;};
int main(){
 unsigned char bytes[160],copyBytes[160];for(size_t n=0;n<128;++n){memset(bytes,0x55,sizeof bytes);memset(bytes+3,0xaa,n);if(bytes[2]!=0x55||bytes[n+3]!=0x55)return 20;memset(copyBytes,0xcc,sizeof copyBytes);memcpy(copyBytes+5,bytes+3,n);if(copyBytes[4]!=0xcc||copyBytes[n+5]!=0xcc)return 21;for(size_t j=0;j<n;++j)if(copyBytes[j+5]!=0xaa)return 22;}
 Guard s{0x12345678,{},0x87654321};SysFrame call{};call.n=99;call.a=(long)s.object;
 if(bm_syscall(&call)!=0||s.before!=0x12345678||s.after!=0x87654321)return 1;
 if(*(uint64_t*)(s.object+32)!=2ull*1024*1024*1024||*(uint32_t*)(s.object+104)!=1)return 2;
 Usage u{0x12345678,{},0x87654321};call.n=98;call.a=0;call.b=(long)u.object;
 if(bm_syscall(&call)!=0||u.before!=0x12345678||u.after!=0x87654321)return 3;
 unsigned char affinity[16];for(auto& b:affinity)b=0x9a;call.n=204;call.b=8;call.c=(long)affinity;
 if(bm_syscall(&call)!=8||affinity[0]!=1||affinity[8]!=0x9a)return 4;
 for(unsigned i=0;i<10000;++i){auto p=map_allocate(4*1024*1024,0,false);if(p!=MapStart)return 5;if(map_release(p,4*1024*1024))return 6;}
 auto p=map_allocate(4096,0,false),q=map_allocate(8192,0,false);
 if(p!=MapStart||q!=p+4096)return 7;map_release(q,8192);map_release(p,4096);
 if(map_allocate(MapEnd-MapStart,0,false)!=MapStart)return 8;
 if(map_allocate(4096,0,false))return 9;
 if(map_release(MapStart,MapEnd-MapStart))return 10;
 if(map_allocate(4096,MapStart+8192,true)!=MapStart+8192)return 11;
 bm_input_key(0x10,true);bm_input_key(0x10,false);
 const unsigned expected_a=BM_KEYBOARD_FR?0x1e:0x10;
 if(event_queue[0].kind!=1||event_queue[0].code!=expected_a||event_queue[1].kind!=2||event_queue[1].code!=expected_a)return 23;
 framebuffer.width=1920;framebuffer.height=1080;
 bm_input_absolute(500,250,1000,1000,1);
 if(mouse_x!=959||mouse_y!=269||mouse_buttons!=1)return 24;
 bm_input_mouse(10000,-10000,0);
 if(mouse_x!=1919||mouse_y!=0||mouse_buttons!=0)return 25;
 unsigned edge=event_write;
 bm_input_key(0x1f,true);ps2_key(0x1f,true);bm_input_key(0x1f,false);
 if(event_write!=edge+1||event_queue[edge].kind!=1||event_queue[edge].code!=0x1f)return 26;
 ps2_key(0x1f,false);
 if(event_write!=edge+2||event_queue[edge+1].kind!=2)return 27;
 edge=event_write;
 ps2_key(0x13,true);bm_input_key(0x13,true);ps2_key(0x13,false);
 if(event_write!=edge+1)return 28;
 bm_input_key(0x13,false);if(event_write!=edge+2||event_queue[edge+1].kind!=2)return 29;
 edge=event_write;bm_input_key(0x1f,true);bm_input_key(0x1f,true);ps2_key(0x1f,false);
 if(event_write!=edge+1)return 30;bm_input_key(0x1f,false);
 bm_input_key(512,true);ps2_key(512,false);if(event_write!=edge+2)return 31;
 edge=event_write;ps2_key(0x10,true);bm_input_key(0x10,true);ps2_key(0x10,false);
 if(event_write!=edge+1||event_queue[edge].code!=expected_a)return 32;
 bm_input_key(0x10,false);if(event_queue[edge+1].kind!=2)return 33;
#if BM_ENABLE_CONSOLE
 keyboard_read=keyboard_write=0;
 bm_input_key(0x2a,true);ps2_key(0x2a,true);bm_input_key(0x2a,false);
 ps2_key(0x1f,true);bm_input_key(0x1f,true);ps2_key(0x1f,false);
 if(keyboard_write!=1||keyboard_bytes[0]!='S'||!keyboard_left_shift)return 34;
 bm_input_key(0x1f,false);ps2_key(0x2a,false);
 if(keyboard_left_shift||keyboard_write!=1)return 35;
#endif
 edge=event_write;bm_input_mouse(0,0,1);ps2_pointer(0,0,1);bm_input_mouse(0,0,0);
 if(event_write!=edge+1||mouse_buttons!=1)return 36;
 ps2_pointer(0,0,0);if(event_write!=edge+2||event_queue[edge+1].kind!=5||mouse_buttons)return 37;
 ps2_pointer(0,0,2);bm_input_absolute(500,500,1000,1000,1);
 if(mouse_buttons!=3)return 38;
 bm_input_mouse(0,0,0);if(mouse_buttons!=2)return 39;
 ps2_pointer(0,0,0);if(mouse_buttons)return 40;
 return 0;
}
'''.replace('KERNEL_PATH', str(kernel))
with tempfile.TemporaryDirectory(prefix='mimir-baremetal-abi-') as name:
    directory = Path(name)
    code = directory / 'probe.cpp'
    executable = directory / 'probe'
    code.write_text(source)
    for layout in (0,1):
        for console in (0,1):
            subprocess.run(['g++', '-std=c++17', '-O2', '-fno-builtin', '-fno-pie',
                            '-no-pie', '-mgeneral-regs-only', f'-DBM_KEYBOARD_FR={layout}',
                            f'-DBM_ENABLE_CONSOLE={console}', str(code), '-o', str(executable)], check=True)
            subprocess.run([str(executable)], check=True)
print('BAREMETAL_RUNTIME_ABI_OK sysinfo112 rusage144 affinity_bounds copy_bounds mmap_reuse_10000 mixed_input_US_FR_console')
