#!/usr/bin/env python3
"""Compile and exercise the real freestanding pointer descriptor/report parser."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[4]
SOURCE = r'''
#include <cassert>
#include <cstdio>
#include <vector>
#include "hid_pointer.hpp"
using namespace bm_hid;

// USB report descriptors use standard HID item encodings. This first fixture
// describes the QEMU USB tablet wire format: buttons, 16-bit absolute X/Y, wheel.
const uint8_t tablet[]{
 0x05,0x01,0x09,0x01,0xa1,0x01,0x09,0x01,0xa1,0x00,
 0x05,0x09,0x19,0x01,0x29,0x03,0x15,0x00,0x25,0x01,
 0x95,0x03,0x75,0x01,0x81,0x02,0x95,0x01,0x75,0x05,0x81,0x01,
 0x05,0x01,0x09,0x30,0x09,0x31,0x15,0x00,0x26,0xff,0x7f,
 0x35,0x00,0x46,0xff,0x7f,0x75,0x10,0x95,0x02,0x81,0x02,
 0x05,0x01,0x09,0x38,0x15,0x81,0x25,0x7f,0x75,0x08,0x95,0x01,0x81,0x06,
 0xc0,0xc0
};
const uint8_t mouse[]{
 0x05,0x01,0x09,0x02,0xa1,0x01,0x09,0x01,0xa1,0x00,
 0x05,0x09,0x19,0x01,0x29,0x03,0x15,0x00,0x25,0x01,
 0x95,0x03,0x75,0x01,0x81,0x02,0x95,0x01,0x75,0x05,0x81,0x01,
 0x05,0x01,0x09,0x30,0x09,0x31,0x15,0x81,0x25,0x7f,
 0x75,0x08,0x95,0x02,0x81,0x06,0xc0,0xc0
};
const uint8_t signed_absolute[]{
 0x05,0x01,0x09,0x02,0xa1,0x01,0x09,0x30,0x09,0x31,
 0x15,0xf6,0x25,0x0a,0x75,0x08,0x95,0x02,0x81,0x02,0xc0
};
const uint8_t packed_mouse[]{
 0x05,0x01,0x09,0x02,0xa1,0x01,
 0x05,0x09,0x19,0x01,0x29,0x03,0x15,0x00,0x25,0x01,
 0x95,0x03,0x75,0x01,0x81,0x02,
 0x05,0x01,0x09,0x30,0x09,0x31,0x16,0x01,0xf8,0x26,0xff,0x07,
 0x75,0x0c,0x95,0x02,0x81,0x06,0xc0
};
const uint8_t unsigned32[]{
 0x05,0x01,0x09,0x01,0xa1,0x01,
 0x0b,0x30,0x00,0x01,0x00,0x0b,0x31,0x00,0x01,0x00,
 0x15,0x00,0x27,0xff,0xff,0xff,0xff,0x75,0x20,0x95,0x02,0x81,0x02,0xc0
};
void rejected(const std::vector<uint8_t>& descriptor){
 PointerLayout layout;layout.report_bytes=99;
 assert(!parse_pointer_descriptor(descriptor.data(),descriptor.size(),layout));
 assert(layout.report_bytes==0&&!layout.x.present);
}
int main(){
 PointerLayout layout;PointerReport result;
 assert(parse_pointer_descriptor(tablet,sizeof tablet,layout));
 assert(layout.absolute&&layout.report_bytes==6&&!layout.has_report_id);
 assert(layout.x.bit_offset==8&&layout.y.bit_offset==24);
 const uint8_t report[]{5,0x00,0x60,0x00,0x20,0xff};
 assert(decode_pointer_report(layout,report,sizeof report,result));
 assert(result.absolute&&result.x==24576&&result.y==8192);
 assert(result.max_x==32767&&result.max_y==32767&&result.buttons==5);
 for(size_t n=0;n<sizeof report;++n){
  result.buttons=99;assert(!decode_pointer_report(layout,report,n,result));assert(result.buttons==99);
 }
 uint8_t invalid[]{0,0xff,0xff,0,0,0};
 assert(!decode_pointer_report(layout,invalid,sizeof invalid,result)&&result.buttons==99);
 assert(!decode_pointer_report(layout,nullptr,6,result));
 uint8_t oversized[MaxReportBytes+1]{};
 assert(!decode_pointer_report(layout,oversized,sizeof oversized,result));

 assert(parse_pointer_descriptor(mouse,sizeof mouse,layout));
 const uint8_t motion[]{3,0xfe,0x07};
 assert(decode_pointer_report(layout,motion,sizeof motion,result));
 assert(!result.absolute&&result.dx==-2&&result.dy==7&&result.buttons==3);
 const uint8_t minimum[]{0,0x81,0x7f};
 assert(decode_pointer_report(layout,minimum,3,result)&&result.dx==-127&&result.dy==127);
 const uint8_t outside_range[]{0,0x80,0};
 assert(!decode_pointer_report(layout,outside_range,3,result));

 assert(parse_pointer_descriptor(packed_mouse,sizeof packed_mouse,layout));
 const uint32_t packed=3u|(0xffeu<<3)|(7u<<15);
 const uint8_t packed_bytes[]{uint8_t(packed),uint8_t(packed>>8),uint8_t(packed>>16),uint8_t(packed>>24)};
 assert(decode_pointer_report(layout,packed_bytes,4,result));
 assert(result.dx==-2&&result.dy==7&&result.buttons==3&&layout.report_bytes==4);

 assert(parse_pointer_descriptor(signed_absolute,sizeof signed_absolute,layout));
 const uint8_t signed_bytes[]{0xfb,5};
 assert(decode_pointer_report(layout,signed_bytes,2,result));
 assert(result.absolute&&result.x==5&&result.y==15&&result.max_x==20&&result.max_y==20);
 assert(parse_pointer_descriptor(unsigned32,sizeof unsigned32,layout));
 const uint8_t wide[]{0xff,0xff,0xff,0xff,0,0,0,0x80};
 assert(decode_pointer_report(layout,wide,8,result));
 assert(result.x==0xffffffffu&&result.y==0x80000000u&&result.max_x==0xffffffffu);

 std::vector<uint8_t> identified{tablet,tablet+sizeof tablet};
 identified.insert(identified.begin()+6,{0x85,7});
 assert(parse_pointer_descriptor(identified.data(),identified.size(),layout));
 assert(layout.has_report_id&&layout.report_id==7&&layout.report_bytes==7);
 const uint8_t named[]{7,5,0,0x60,0,0x20,0};
 assert(decode_pointer_report(layout,named,7,result)&&result.x==24576&&result.buttons==5);
 const uint8_t other[]{8,5,0,0x60,0,0x20,0};
 result.buttons=99;assert(!decode_pointer_report(layout,other,7,result)&&result.buttons==99);

 std::vector<uint8_t> prefixed{
  0x05,1,0x09,6,0xa1,1,0x85,3,0x75,8,0x95,8,0x81,1,0xc0};
 prefixed.insert(prefixed.end(),identified.begin(),identified.end());
 assert(parse_pointer_descriptor(prefixed.data(),prefixed.size(),layout));
 assert(layout.report_id==7&&layout.report_bytes==7);
 assert(decode_pointer_report(layout,named,7,result)&&result.y==8192);

 std::vector<uint8_t> pushed{mouse,mouse+sizeof mouse};
 pushed.insert(pushed.begin()+26,0xa4);pushed.insert(pushed.begin()+33,0xb4);
 assert(parse_pointer_descriptor(pushed.data(),pushed.size(),layout));
 assert(decode_pointer_report(layout,motion,3,result)&&result.dx==-2);

 rejected({});rejected({0x27,1,2});rejected({0xfe,1,0,0});rejected({0xc0});rejected({0xb4});
 rejected({0xa4,0xa4,0xa4,0xa4,0xa4});rejected({0x85,0});
 rejected({0x05,1,0x09,1,0xa1,1,0x75,8,0x95,0,0x81,2,0xc0});
 rejected({0x05,1,0x09,1,0xa1,1,0x75,0,0x95,2,0x81,2,0xc0});
 rejected({0x97,0xff,0xff,0xff,0xff});
 rejected(std::vector<uint8_t>(MaxDescriptorBytes+1));
 std::vector<uint8_t> truncated{tablet,tablet+sizeof tablet-1};rejected(truncated);
 std::vector<uint8_t> array{mouse,mouse+sizeof mouse};array[25]=0;rejected(array);
 std::vector<uint8_t> backwards{mouse,mouse+sizeof mouse};backwards[15]=0;rejected(backwards);
 std::vector<uint8_t> joystick{mouse,mouse+sizeof mouse};joystick[3]=4;joystick[7]=4;
 rejected(joystick);
 std::puts("BAREMETAL_HID_POINTER_OK tablet relative packed signed unsigned32 report_id bounds invalid_reports");
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix='mimir-hid-pointer-') as name:
        root = Path(name)
        source = root / 'probe.cpp'
        source.write_text(SOURCE)
        executable = root / 'probe'
        include = ROOT / 'examples/arcade/baremetal/runtime'
        subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-I', str(include), str(source), '-o', str(executable)], check=True)
        subprocess.run([str(executable)], check=True)
        # A separate freestanding compilation catches accidental dependencies
        # on hosted headers and verifies the kernel's general-registers mode.
        subprocess.run(['g++', '-std=c++17', '-O2', '-ffreestanding', '-fno-exceptions',
                        '-fno-rtti', '-fno-builtin', '-mgeneral-regs-only', '-Wall', '-Wextra',
                        '-Werror', '-I', str(include), '-x', 'c++', '-c', '-o', str(root / 'freestanding.o'), '-'],
                       input='#include "hid_pointer.hpp"\n'
                             'bool parse(const uint8_t *p,size_t n,bm_hid::PointerLayout& l)'
                             '{return bm_hid::parse_pointer_descriptor(p,n,l);}\n'
                             'bool decode(const bm_hid::PointerLayout& l,const uint8_t *p,size_t n,bm_hid::PointerReport& r)'
                             '{return bm_hid::decode_pointer_report(l,p,n,r);}\n',
                       text=True, check=True)


if __name__ == '__main__':
    main()
