#include <stdint.h>
#include <stddef.h>
#ifndef BM_APPLICATION_PATH
#define BM_APPLICATION_PATH "/arcade/mimir_arcade"
#endif
#ifndef BM_HOME_ENV
#define BM_HOME_ENV "HOME=/arcade"
#endif
#ifndef BM_IDENTITY_ENV
#define BM_IDENTITY_ENV "MIMIR_ARCADE_BAREMETAL=1"
#endif
#ifndef BM_OS_NAME
#define BM_OS_NAME "ArcadeBareMetal"
#endif
#ifndef BM_HOST_NAME
#define BM_HOST_NAME "arcade"
#endif
extern "C" void bm_syscall_entry();
extern "C" void bm_enter_user(uint64_t,uint64_t);
extern "C" long bm_fs_call(long,long,long,long,long,long,long);
extern "C" void bm_fs_initialize();
extern "C" void bm_fs_seed(const char*,const void*,size_t);
extern "C" void bm_fs_mount_disk();
extern "C" long bm_fs_flush();
static inline void out8(uint16_t p,uint8_t v){asm volatile("outb %0,%1"::"a"(v),"Nd"(p));}
static inline uint8_t in8(uint16_t p){uint8_t v;asm volatile("inb %1,%0":"=a"(v):"Nd"(p));return v;}
extern "C" void *memcpy(void* d,const void* s,size_t n){void* result=d;size_t words=n/8,tail=n%8;asm volatile("rep movsq":"+D"(d),"+S"(s),"+c"(words)::"memory");asm volatile("rep movsb":"+D"(d),"+S"(s),"+c"(tail)::"memory");return result;}
extern "C" void *memmove(void* d,const void* s,size_t n){auto a=(uint8_t*)d;auto b=(const uint8_t*)s;if(a<b)return memcpy(d,s,n);for(size_t i=n;i;--i)a[i-1]=b[i-1];return d;}
extern "C" void *memset(void* d,int c,size_t n){void* result=d;size_t words=n/8,tail=n%8;uint64_t value=uint64_t((uint8_t)c)*0x0101010101010101ull;asm volatile("rep stosq":"+D"(d),"+c"(words):"a"(value):"memory");asm volatile("rep stosb":"+D"(d),"+c"(tail):"a"((uint8_t)c):"memory");return result;}
extern "C" size_t strlen(const char* s){size_t n=0;while(s[n])++n;return n;}
extern "C" int memcmp(const void* a,const void* b,size_t n){auto x=(const uint8_t*)a,y=(const uint8_t*)b;for(size_t i=0;i<n;++i)if(x[i]!=y[i])return x[i]-y[i];return 0;}
static void serial_init(){out8(0x3f9,0);out8(0x3fb,0x80);out8(0x3f8,1);out8(0x3f9,0);out8(0x3fb,3);out8(0x3fa,0xc7);out8(0x3fc,0xb);}
static void serial_char(char c){while(!(in8(0x3fd)&0x20)){}out8(0x3f8,(uint8_t)c);}
extern "C" void bm_print(const char* s){for(;*s;++s)serial_char(*s);}
static void hex(uint64_t n){const char* h="0123456789abcdef";bm_print("0x");for(int i=60;i>=0;i-=4)serial_char(h[(n>>i)&15]);}
[[noreturn]] static void stop(int code){long storage=bm_fs_flush();if(storage<0&&storage!=-19){bm_print("BAREMETAL_STORAGE_FLUSH_FAILED ");hex((uint64_t)storage);bm_print("\n");if(code==0)code=74;}bm_print("\nBAREMETAL_EXIT ");hex((uint64_t)code);bm_print("\n");out8(0xf4,(uint8_t)code);for(;;)asm volatile("cli; hlt");}
static void msr(uint32_t n,uint64_t v){asm volatile("wrmsr"::"c"(n),"a"((uint32_t)v),"d"((uint32_t)(v>>32)));}
static uint64_t ticks(){uint32_t a,d;asm volatile("rdtsc":"=a"(a),"=d"(d));return ((uint64_t)d<<32)|a;}
extern "C" uint64_t bm_gdt[];
extern "C" void* bm_exception_stubs[];
struct __attribute__((packed)) Tss {uint32_t unused;uint64_t rsp0,rsp1,rsp2,unused1,ist[7],unused2;uint16_t unused3,iomap;};
static Tss tss;
static uint8_t fault_stack[32768] __attribute__((aligned(16)));
struct __attribute__((packed)) IdtEntry {uint16_t lo,cs;uint8_t ist,flags;uint16_t mid;uint32_t hi,zero;};
static IdtEntry idt[256];
static void exception_init(){tss.rsp0=(uintptr_t)(fault_stack+sizeof fault_stack);tss.iomap=sizeof(Tss);uint64_t base=(uintptr_t)&tss;bm_gdt[5]=uint64_t(sizeof(Tss)-1)|((base&0xffffff)<<16)|(0x89ull<<40)|((base&0xff000000)<<32);bm_gdt[6]=base>>32;uint16_t selector=0x28;asm volatile("ltr %0"::"r"(selector));for(unsigned i=0;i<32;++i){uint64_t p=(uintptr_t)bm_exception_stubs[i];idt[i]={(uint16_t)p,8,0,0x8e,(uint16_t)(p>>16),(uint32_t)(p>>32),0};}struct __attribute__((packed)){uint16_t limit;uint64_t address;} descriptor{sizeof idt-1,(uintptr_t)idt};asm volatile("lidt %0"::"m"(descriptor));}
extern "C" [[noreturn]] void bm_fault(uint64_t* f){bm_print("\nBAREMETAL_FAULT vector=");hex(f[0]);bm_print(" error=");hex(f[1]);bm_print(" rip=");hex(f[2]);uintptr_t cr2;asm volatile("mov %%cr2,%0":"=r"(cr2));bm_print(" cr2=");hex(cr2);bm_print(" rsp=");hex(f[5]);bm_print("\n");if(f[5]>=0x1f000000&&f[5]<0x1f800000){auto p=(const uint64_t*)f[5];for(unsigned i=0;i<256;++i)if(p[i]>=0x400000&&p[i]<0xe00000){hex(p[i]);bm_print(" ");}bm_print("\n");}out8(0xf4,127);for(;;)asm volatile("cli;hlt");}
static uint64_t tsc_hz=2400000000ull,tsc_start=0;
static void cpuid(uint32_t n,uint32_t& a,uint32_t& b,uint32_t& c,uint32_t& d){asm volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(n),"c"(0));}
static uint64_t now_ns(){const auto t=ticks()-tsc_start;return (t/tsc_hz)*1000000000ull+(t%tsc_hz)*1000000000ull/tsc_hz;}
static uintptr_t alloc_next=0x60000000;
extern "C" void* bm_alloc(size_t n){n=(n+15)&~size_t(15);if(n>0x10000000 || alloc_next+n>0x70000000)return nullptr;void* p=(void*)alloc_next;alloc_next+=n;memset(p,0,n);return p;}
struct FramebufferInfo {uint64_t address;uint32_t width,height,pitch,bpp;uint8_t red_position,green_position,blue_position,reserved;uint32_t abi_version;};
struct InputEvent {uint32_t kind,code;int32_t x,y,value;uint32_t reserved;};
static FramebufferInfo framebuffer{};
static int mouse_x=400,mouse_y=300;
static uint8_t mouse_packet[3],mouse_index=0,mouse_buttons=0;
static bool extended=false;
static constexpr unsigned EventCapacity=256;
static InputEvent event_queue[EventCapacity];static unsigned event_read=0,event_write=0;
static void event(uint32_t kind,uint32_t code,int x,int y,int value=0){unsigned next=(event_write+1)%EventCapacity;if(next==event_read)return;event_queue[event_write]={kind,code,x,y,value,0};event_write=next;}
static void ps2_wait_write(){for(unsigned i=0;i<1000000 && (in8(0x64)&2);++i){}}
static void ps2_command(uint8_t c){ps2_wait_write();out8(0x64,c);}
static void ps2_data(uint8_t d){ps2_wait_write();out8(0x60,d);}
static void ps2_init(){ps2_command(0xa8);ps2_command(0x20);for(unsigned i=0;i<1000000 && !(in8(0x64)&1);++i){}uint8_t config=in8(0x60);ps2_command(0x60);ps2_data((config|0x40)&~3);ps2_command(0xd4);ps2_data(0xf4);for(unsigned i=0;i<1000000 && !(in8(0x64)&1);++i){}if(in8(0x64)&1)(void)in8(0x60);}
static void input_poll(){for(unsigned count=0;count<64;++count){uint8_t status=in8(0x64);if(!(status&1))break;uint8_t v=in8(0x60);if(status&0x20){if(!mouse_index && !(v&8))continue;mouse_packet[mouse_index++]=v;if(mouse_index<3)continue;mouse_index=0;int dx=(int8_t)mouse_packet[1],dy=(int8_t)mouse_packet[2];if(mouse_packet[0]&0xc0)continue;mouse_x+=dx;mouse_y-=dy;if(mouse_x<0)mouse_x=0;if(mouse_y<0)mouse_y=0;if(mouse_x>=(int)framebuffer.width)mouse_x=framebuffer.width?framebuffer.width-1:0;if(mouse_y>=(int)framebuffer.height)mouse_y=framebuffer.height?framebuffer.height-1:0;if(dx||dy)event(3,0,mouse_x,mouse_y);uint8_t buttons=mouse_packet[0]&7;for(unsigned i=0;i<3;++i)if((buttons^mouse_buttons)&(1<<i))event((buttons&(1<<i))?4:5,i,mouse_x,mouse_y);mouse_buttons=buttons;
}else{if(v==0xe0){extended=true;continue;}if(v==0xe1){extended=false;continue;}const uint32_t key=(v&127)|(extended?0x100:0);extended=false;event((v&128)?2:1,key,mouse_x,mouse_y);}}}
struct ElfHeader {uint8_t ident[16];uint16_t type,machine;uint32_t version;uint64_t entry,phoff,shoff;uint32_t flags;uint16_t ehsize,phentsize,phnum,shentsize,shnum,shstrndx;};
struct ProgramHeader {uint32_t type,flags;uint64_t offset,vaddr,paddr,filesz,memsz,align;};
static uintptr_t app_brk=0x10000000;
static constexpr uintptr_t MapStart=0x40000000,MapEnd=0x5f000000;
static constexpr size_t MapPages=(MapEnd-MapStart)/4096;
static uint64_t map_bits[(MapPages+63)/64];
static bool mapped(size_t i){return (map_bits[i/64]>>(i%64))&1;}
static void map_mark(size_t first,size_t pages,bool used){for(size_t i=first;i<first+pages;++i){uint64_t bit=1ull<<(i%64);if(used)map_bits[i/64]|=bit;else map_bits[i/64]&=~bit;}}
static uintptr_t map_allocate(size_t size,uintptr_t hint,bool fixed){size_t pages=(size+4095)/4096;if(!pages||pages>MapPages)return 0;if(fixed){if(hint<MapStart||hint%4096||hint+pages*4096>MapEnd)return 0;map_mark((hint-MapStart)/4096,pages,true);return hint;}size_t run=0;for(size_t i=0;i<MapPages;++i){if(mapped(i)){run=0;continue;}if(++run==pages){size_t first=i+1-pages;map_mark(first,pages,true);return MapStart+first*4096;}}return 0;}
static long map_release(uintptr_t address,size_t size){if(address%4096||address<MapStart||address>MapEnd||size>MapEnd-address)return -22;map_mark((address-MapStart)/4096,(size+4095)/4096,false);return 0;}

static uint64_t random_state=0x51f3458abc03291bull;
static uint64_t random_value(){random_state^=random_state<<13;random_state^=random_state>>7;return random_state^=random_state<<17;}
struct Timespec {long sec,nsec;};
struct SysFrame{long n,a,b,c,d,e,f,flags,ip;};
extern "C" long bm_syscall(SysFrame* s){long n=s->n,a=s->a,b=s->b,c=s->c,d=s->d,e=s->e,f=s->f;
    switch(n){
    case 1:case 20: /* write/writev */
        if(a==1||a==2){if(n==1){for(long i=0;i<c;++i)serial_char(((const char*)b)[i]);return c;}struct Io{const char* p;size_t n;};long total=0;auto io=(const Io*)b;for(long j=0;j<c;++j)for(size_t i=0;i<io[j].n;++i){serial_char(io[j].p[i]);++total;}return total;}break;
    case 0:if(a==0)return 0;break;
    case 9:{size_t len=(b+4095)&~size_t(4095);uintptr_t ptr=map_allocate(len,a,d&0x10);if(!ptr)return -12;memset((void*)ptr,0,len);if(e>=0 && !(d&0x20)){long old=bm_fs_call(8,e,0,1,0,0,0);bm_fs_call(8,e,f,0,0,0,0);long r=bm_fs_call(0,e,ptr,b,0,0,0);if(old>=0)bm_fs_call(8,e,old,0,0,0,0);if(r<0)return r;}return ptr;}
    case 10:case 28:return 0; /* mprotect madvise */
    case 11:return map_release(a,b);
    case 12:if(!a)return app_brk;if((uintptr_t)a>=app_brk && a<0x1e000000){memset((void*)app_brk,0,a-app_brk);app_brk=a;}return app_brk;
    case 13:case 14:case 15:case 24:case 131:case 273:return 0; /* signals / yield / altstack / robust */
    case 16:return -25; /* ENOTTY */
    case 17:{long old=bm_fs_call(8,a,0,1,0,0,0);bm_fs_call(8,a,d,0,0,0,0);long r=bm_fs_call(0,a,b,c,0,0,0);if(old>=0)bm_fs_call(8,a,old,0,0,0,0);return r;}
    case 18:{long old=bm_fs_call(8,a,0,1,0,0,0);bm_fs_call(8,a,d,0,0,0,0);long r=bm_fs_call(1,a,b,c,0,0,0);if(old>=0)bm_fs_call(8,a,old,0,0,0,0);return r;}
    case 25:{if(c<=b){if(c<b)map_release(a+((c+4095)&~4095L),b-((c+4095)&~4095L));return a;}if(!(d&1))return -12;uintptr_t p=map_allocate(c,e,d&2);if(!p)return -12;memcpy((void*)p,(void*)a,b);memset((void*)(p+b),0,c-b);map_release(a,b);return p;}
    case 35:case 230:{const auto t=(const Timespec*)(n==35?a:c);uint64_t until=now_ns()+uint64_t(t->sec)*1000000000ull+t->nsec;if(n==230 && (b&1))until=uint64_t(t->sec)*1000000000ull+t->nsec;while(now_ns()<until)asm volatile("pause");return 0;}
    case 39:case 186:case 218:return 1; /* pid / tid / set_tid_address */
    case 60:case 231:stop((int)a);
    case 63:{char* p=(char*)a;memset(p,0,65*6);const char* fields[]={BM_OS_NAME,BM_HOST_NAME,"0.1","Mimir x86_64 runtime","x86_64","local"};for(unsigned i=0;i<6;++i)memcpy(p+65*i,fields[i],strlen(fields[i]));return 0;}
    case 201:{long value=1797000000+now_ns()/1000000000;if(a)*(long*)a=value;return value;}
    case 96:{uint64_t t=now_ns();long* tv=(long*)a;if(tv){tv[0]=1797000000+t/1000000000;tv[1]=(t%1000000000)/1000;}return 0;}
    case 97:case 302:{long* r=(long*)(n==97?b:d);long resource=n==97?a:b;if(r){long limit=resource==3?8*1024*1024:resource==7?512:resource==9?2L*1024*1024*1024:0x7fffffffffffffffL;r[0]=r[1]=limit;}return 0;}
    case 99:{uint64_t* p=(uint64_t*)a;memset(p,0,112);p[0]=now_ns()/1000000000;p[4]=2ull*1024*1024*1024;p[5]=1024ull*1024*1024;*(uint32_t*)((char*)p+104)=1;return 0;}
    case 98:{memset((void*)b,0,144);return 0;}
    case 100:case 102:case 104:case 107:case 108:case 110:return 0;
    case 158:if(a==0x1002){msr(0xc0000100,b);return 0;}if(a==0x1001){msr(0xc0000101,b);return 0;}return -22;
    case 202:return (b&127)==0?-11:0; /* single-thread futex wait returns EAGAIN */
    case 204:{if(b<8)return -22;memset((void*)c,0,b);*(uint64_t*)c=1;return 8;}
    case 228:{auto t=(Timespec*)b;uint64_t ns=now_ns();t->sec=ns/1000000000+(a==0?1797000000:0);t->nsec=ns%1000000000;return 0;}
    case 229:{auto t=(Timespec*)b;if(t){t->sec=0;t->nsec=1;}return 0;}
    case 234:return 0;
    case 309:if(a)*(unsigned*)a=0;if(b)*(unsigned*)b=0;return 0;
    case 318:{auto p=(uint8_t*)a;for(long i=0;i<b;++i)p[i]=(uint8_t)random_value();return b;}
    case 334:return -38; /* rseq */
    case 0x4d00:if(!framebuffer.address)return -19;memcpy((void*)a,&framebuffer,sizeof framebuffer);return 0;
    case 0x4d01:input_poll();if(event_read==event_write)return 0;memcpy((void*)a,&event_queue[event_read],sizeof(InputEvent));event_read=(event_read+1)%EventCapacity;return 1;
    case 0x4d03:return 0;
    }
    long r=bm_fs_call(n,a,b,c,d,e,f);if(r!=-38)return r;
    bm_print("[baremetal] unsupported syscall ");hex(n);bm_print("\n");return -38;
}
static char boot_command[4096];
static void seed_archive(const uint8_t* p,size_t len){while(len>=8){uint32_t pn=*(const uint32_t*)p,dn=*(const uint32_t*)(p+4);p+=8;len-=8;if(!pn||pn>=512||pn+uint64_t(dn)>len)break;char path[512];memcpy(path,p,pn);path[pn]=0;bm_fs_seed(path,p+pn,dn);p+=pn+dn;len-=pn+dn;}}
extern "C" void bm_main(uint32_t magic,uint32_t info){serial_init();exception_init();bm_print("MIMIR_BAREMETAL x86_64\n");if(magic!=0x36d76289){bm_print("Invalid multiboot2 boot contract\n");for(;;)asm volatile("hlt");}
    uint32_t a,b,c,d;cpuid(0,a,b,c,d);uint32_t max=a;
    cpuid(1,a,b,c,d);if((c&((1u<<26)|(1u<<28)))==((1u<<26)|(1u<<28))&&max>=0xd){cpuid(0xd,a,b,c,d);if((a&7)==7){uintptr_t cr4;asm volatile("mov %%cr4,%0":"=r"(cr4));cr4|=1u<<18;asm volatile("mov %0,%%cr4"::"r"(cr4));asm volatile("xsetbv"::"c"(0),"a"(7),"d"(0));bm_print("BAREMETAL_CPU avx_state=enabled\n");}}
    if(max>=0x15){cpuid(0x15,a,b,c,d);if(a&&b&&c)tsc_hz=uint64_t(c)*b/a;}if(max>=0x16){cpuid(0x16,a,b,c,d);if(a)tsc_hz=uint64_t(a)*1000000;}tsc_start=ticks();
    const uint8_t* payload=nullptr;size_t payload_len=0;const uint8_t* archive=nullptr;size_t archive_len=0;
    uint32_t total=*(uint32_t*)(uintptr_t)info;for(uint32_t off=8;off+8<=total;){auto p=(const uint8_t*)(uintptr_t)(info+off);uint32_t type=*(uint32_t*)p,size=*(uint32_t*)(p+4);if(size<8||off+size>total)break;if(type==1){size_t n=size-8;if(n>=sizeof boot_command)n=sizeof boot_command-1;memcpy(boot_command,p+8,n);boot_command[n]=0;}if(type==3){uint32_t start=*(uint32_t*)(p+8),end=*(uint32_t*)(p+12);if(!payload){payload=(const uint8_t*)(uintptr_t)start;payload_len=end-start;}else{archive=(const uint8_t*)(uintptr_t)start;archive_len=end-start;}}if(type==8&&size>=38&&p[29]==1){framebuffer.address=*(const uint64_t*)(p+8);framebuffer.pitch=*(const uint32_t*)(p+16);framebuffer.width=*(const uint32_t*)(p+20);framebuffer.height=*(const uint32_t*)(p+24);framebuffer.bpp=p[28];framebuffer.red_position=p[32];framebuffer.green_position=p[34];framebuffer.blue_position=p[36];framebuffer.abi_version=1;}off=(off+size+7)&~7u;if(!type)break;}
    mouse_x=framebuffer.width/2;mouse_y=framebuffer.height/2;bm_fs_initialize();if(archive)seed_archive(archive,archive_len);bm_fs_mount_disk();
    if(!payload||payload_len<sizeof(ElfHeader)||payload_len>0x10000000){bm_print("Missing ELF payload module\n");stop(125);}memmove((void*)0x20000000,payload,payload_len);payload=(const uint8_t*)0x20000000;auto eh=(const ElfHeader*)payload;if(memcmp(eh->ident,"\177ELF\2\1",6)||eh->machine!=62||eh->type!=2){bm_print("Expected static ELF64 ET_EXEC payload\n");stop(125);}if(eh->phoff+uint64_t(eh->phnum)*eh->phentsize>payload_len){bm_print("Invalid ELF program headers\n");stop(125);}uintptr_t high=0;uint64_t phdr=0;for(unsigned i=0;i<eh->phnum;++i){auto ph=(const ProgramHeader*)(payload+eh->phoff+i*eh->phentsize);if(ph->type==6)phdr=ph->vaddr;if(ph->type!=1)continue;if(ph->vaddr<0x400000||ph->vaddr+ph->memsz>0x1e000000||ph->offset+ph->filesz>payload_len||ph->filesz>ph->memsz){bm_print("ELF segment outside app arena\n");stop(125);}memcpy((void*)ph->vaddr,payload+ph->offset,ph->filesz);memset((void*)(ph->vaddr+ph->filesz),0,ph->memsz-ph->filesz);if(ph->vaddr+ph->memsz>high)high=ph->vaddr+ph->memsz;if(ph->offset==0&&!phdr)phdr=ph->vaddr+eh->phoff;}app_brk=(high+4095)&~uintptr_t(4095);
    /* Linux initial process stack, auxv, environment. No Linux kernel is used. */
    uintptr_t sp=0x1f800000;auto push_string=[&](const char* s)->uint64_t{size_t n=strlen(s)+1;sp-=n;memcpy((void*)sp,s,n);return sp;};uint64_t av[96];unsigned ac=0;av[ac++]=push_string(BM_APPLICATION_PATH);char* cursor=boot_command;while(*cursor&&ac<92){while(*cursor==' ')++cursor;if(!*cursor)break;char* start=cursor;while(*cursor&&*cursor!=' ')++cursor;if(*cursor)*cursor++=0;if(ac==1&&start[0]!='-')continue;av[ac++]=push_string(start);}if(ac==1)av[ac++]=push_string("--help");
    const char* env[]={BM_HOME_ENV,"TMPDIR=/tmp","OMP_NUM_THREADS=1","MIMIR_RUNTIME_AUTOTUNE=0","MIMIR_DISABLE_VULKAN=1","MIMIR_DISABLE_OPENCL=1","MIMIR_DISABLE_CUDA=1","MIMIR_DISABLE_ROCM=1","LC_ALL=C",BM_IDENTITY_ENV,nullptr};uint64_t ev[16];unsigned ec=0;while(env[ec]){ev[ec]=push_string(env[ec]);++ec;}sp-=16;uint64_t randp=sp;*(uint64_t*)sp=random_value();*(uint64_t*)(sp+8)=random_value();uint64_t platform=push_string("x86_64");sp&=~uintptr_t(15);
    cpuid(1,a,b,c,d);struct Aux{uint64_t type,value;};Aux aux[]={{3,phdr},{4,eh->phentsize},{5,eh->phnum},{6,4096},{7,0},{8,0},{9,eh->entry},{11,0},{12,0},{13,0},{14,0},{15,platform},{16,d},{17,100},{23,0},{25,randp},{26,0},{31,av[0]},{0,0}};const size_t auxn=sizeof aux/sizeof aux[0];size_t words=1+ac+1+ec+1+auxn*2;sp=(sp-words*8)&~uintptr_t(15);uint64_t* stack=(uint64_t*)sp;*stack++=ac;for(unsigned i=0;i<ac;++i)*stack++=av[i];*stack++=0;for(unsigned i=0;i<ec;++i)*stack++=ev[i];*stack++=0;for(auto q:aux){*stack++=q.type;*stack++=q.value;}
    msr(0xc0000081,(0x10ull<<48)|(0x8ull<<32));msr(0xc0000082,(uintptr_t)&bm_syscall_entry);msr(0xc0000084,0x600);out8(0x21,0xff);out8(0xa1,0xff);ps2_init();bm_print("BAREMETAL_PAYLOAD entry=");hex(eh->entry);bm_print(" framebuffer=");hex(framebuffer.address);bm_print("\n");bm_enter_user(eh->entry,sp);stop(126);
}
