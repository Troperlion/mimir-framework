#!/usr/bin/env python3
"""Exercise the actual USB HID decoder with synthetic reports and no privileges."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[4]
SOURCE = r'''
#include <cassert>
#include <cstdio>
#include <utility>
#include <vector>
#include "UEFI_INPUT_SOURCE"
extern "C" { char __bss_end[1]{}; }
std::vector<std::pair<unsigned,bool>> keys;
extern "C" void bm_print(const char*){}
extern "C" void bm_input_key(uint32_t key,bool down){keys.emplace_back(key,down);}
extern "C" void bm_input_mouse(int,int,unsigned){}
extern "C" void bm_input_absolute(unsigned,unsigned,unsigned,unsigned,unsigned){}
extern "C" uint64_t bm_efi_invoke(uint64_t(*function)(void*),void *context){return function(context);}
extern "C" bool bm_efi_reserve_arenas(uint32_t){return false;}
void report(bm_uefi::KeyboardState &s,uint8_t mods,uint8_t a=0,uint8_t b=0){
 uint8_t bytes[]{mods,0,a,b,0,0,0,0};bm_uefi::keyboard_report(s,bytes,sizeof bytes);
}
int main(){
 bm_uefi::KeyboardState a,b;
 report(a,0,4);assert(keys.back()==std::make_pair(0x1eu,true));
 report(a,0,4);assert(keys.size()==1);
 report(b,0,4);report(a,0);assert(keys.size()==1);
 report(b,0);assert(keys.size()==2&&!keys.back().second);
 keys.clear();report(a,1,21,22);
 assert(keys.size()==3&&keys[0]==std::make_pair(0x1du,true));
 assert(keys[1]==std::make_pair(0x13u,true)&&keys[2]==std::make_pair(0x1fu,true));
 report(a,1,21);assert(keys.back()==std::make_pair(0x1fu,false));report(a,0);
 assert(keys[keys.size()-2]==std::make_pair(0x13u,false)&&keys.back()==std::make_pair(0x1du,false));
 for(uint8_t key=58;key<=67;++key){report(a,0,key);assert(keys.back()==std::make_pair(unsigned(0x3b+key-58),true));report(a,0);}
 report(a,0,80);assert(keys.back()==std::make_pair(0x14bu,true));report(a,0);
 report(a,0x40);assert(keys.back()==std::make_pair(0x138u,true));report(a,0);
 keys.clear();report(a,0,4);report(a,0,1);assert(keys.size()==1);report(a,0);assert(keys.size()==2);
 keys.clear();report(a,0,4,4);report(a,0);assert(keys.size()==2);
 UsbDevice device{};device.kind=1;uint8_t bytes[]{0,0,22,0,0,0,0,0};
 usb_report(bytes,8,&device,0);assert(keys.back()==std::make_pair(0x1fu,true));
 usb_report(nullptr,0,&device,0x100);assert(keys.back()==std::make_pair(0x1fu,false));
 bm_uefi::MouseReport parsed;uint8_t mouse[]{2,0xfe,3};
 assert(bm_uefi::mouse_report(mouse,3,parsed)&&parsed.dx==-2&&parsed.dy==3&&parsed.buttons==2);
 assert(!bm_uefi::mouse_report(mouse,2,parsed));
 int64_t rem=0;assert(relative_axis(1,8,rem)==0&&relative_axis(1,8,rem)==1);
 unsigned value,range;assert(absolute_axis(600,100,1100,value,range)&&value==500&&range==1000);
 assert(!absolute_axis(1,1,1,value,range));
 assert(absolute_axis(~uint64_t(0),0,~uint64_t(0),value,range)&&value==range);
 usb[1].buttons=2;relative_count=1;relative[0].buttons=1;assert(buttons()==3);
 usb[1].buttons=0;assert(buttons()==1);
 std::puts("BAREMETAL_UEFI_INPUT_OK HID_press_release_chords modifiers rollover multi_device pointer_aggregation");
}
'''
with tempfile.TemporaryDirectory(prefix="mimir-uefi-input-") as temporary:
    code = Path(temporary) / "probe.cpp"
    code.write_text(SOURCE.replace("UEFI_INPUT_SOURCE", str(ROOT / "examples/arcade/baremetal/runtime/uefi_input.cpp")))
    executable = Path(temporary) / "probe"
    subprocess.run(["g++", "-std=c++17", "-O2", "-fno-pie", "-no-pie", "-Wall", "-Wextra",
                    str(code), "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True)
