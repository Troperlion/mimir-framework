BITS 16
ORG 0x8000
%include "layout.inc"
start:
    cli
    xor ax,ax
    mov ds,ax
    mov es,ax
    mov ss,ax
    mov sp,0x7c00
    mov [drive],dl
    in al,0x92
    or al,2
    and al,0xfe
    out 0x92,al
    sti
    ; Select the largest supported RGB mode up to 2560x1600. Rendering at
    ; the actual framebuffer resolution avoids scaling a 1024x768 screenshot.
    mov di,0x6000
    mov dword [di],0x32454256
    mov ax,0x4f00
    int 0x10
    cmp ax,0x4f
    jne no_video
    mov si,[0x600e]
    mov ax,[0x6010]
    mov [mode_seg],ax
mode_loop:
    mov ax,[mode_seg]
    mov fs,ax
    mov cx,[fs:si]
    add si,2
    cmp cx,0xffff
    je select_mode
    mov [candidate_mode],cx
    push si
    xor ax,ax
    mov es,ax
    mov di,0x6200
    mov ax,0x4f01
    int 0x10
    pop si
    cmp ax,0x4f
    jne mode_loop
    cmp word [0x6212],640
    jb mode_loop
    cmp word [0x6212],2560
    ja mode_loop
    cmp word [0x6214],480
    jb mode_loop
    cmp word [0x6214],1600
    ja mode_loop
    cmp byte [0x6219],32
    jne mode_loop
    cmp byte [0x621b],6
    jne mode_loop
    mov ax,[0x6200]
    and ax,0x81
    cmp ax,0x81
    jne mode_loop
    movzx eax,word [0x6212]
    movzx edx,word [0x6214]
    imul eax,edx
    cmp eax,[best_area]
    jbe mode_loop
    mov [best_area],eax
    mov ax,[candidate_mode]
    mov [mode],ax
    jmp mode_loop
select_mode:
    cmp word [mode],0
    je no_video
    xor ax,ax
    mov es,ax
    mov di,0x6200
    mov cx,[mode]
    mov ax,0x4f01
    int 0x10
    cmp ax,0x4f
    jne no_video
    mov bx,[mode]
    or bx,0x4000
    mov ax,0x4f02
    int 0x10
    cmp ax,0x4f
    jne no_video
    mov byte [video],1
no_video:
    mov dword [lba],17
    mov dword [remaining],KERNEL_SECTORS
    mov dword [destination],0x100000
    call load
    mov dword [remaining],APP_SECTORS
    mov dword [destination],0x2000000
    call load
    mov dword [remaining],ASSET_SECTORS
    mov dword [destination],0x4000000
    call load
    ; Build a Multiboot2 information block for the common kernel entry.
    xor ax,ax
    mov ds,ax
    mov es,ax
    mov di,0x5000
    xor eax,eax
    mov cx,1024
    rep stosd
    mov di,0x5008
    mov dword [di],1
    mov dword [di+4],8+BOOT_ARG_SIZE
    add di,8
    mov si,boot_args
    mov cx,BOOT_ARG_SIZE
    rep movsb
    add di,7
    and di,0xfff8
    mov dword [di],3
    mov dword [di+4],24
    mov dword [di+8],0x2000000
    mov dword [di+12],0x2000000+APP_SIZE
    mov dword [di+16],0x00707061
    add di,24
    mov dword [di],3
    mov dword [di+4],24
    mov dword [di+8],0x4000000
    mov dword [di+12],0x4000000+ASSET_SIZE
    mov dword [di+16],0x007366
    add di,24
    cmp byte [video],1
    jne no_frame_tag
    mov dword [di],8
    mov dword [di+4],38
    mov eax,[0x6228]
    mov [di+8],eax
    movzx eax,word [0x6210]
    mov [di+16],eax
    movzx eax,word [0x6212]
    mov [di+20],eax
    movzx eax,word [0x6214]
    mov [di+24],eax
    mov byte [di+28],32
    mov byte [di+29],1
    mov al,[0x6220]
    mov [di+32],al
    mov al,[0x621f]
    mov [di+33],al
    mov al,[0x6222]
    mov [di+34],al
    mov al,[0x6221]
    mov [di+35],al
    mov al,[0x6224]
    mov [di+36],al
    mov al,[0x6223]
    mov [di+37],al
    add di,40
no_frame_tag:
    mov dword [di],0
    mov dword [di+4],8
    add di,8
    movzx eax,di
    sub eax,0x5000
    mov [0x5000],eax
    cli
    lgdt [gdt_ptr]
    mov eax,cr0
    or eax,1
    mov cr0,eax
    jmp 0x08:protected_entry

; LBA BIOS reads through a low-memory bounce buffer, copied with unreal FS.
load:
    cmp dword [remaining],0
    je load_done
    mov eax,[remaining]
    cmp eax,127
    jbe .count
    mov eax,127
.count:
    mov [dap_count],ax
    mov si,dap
    mov dl,[drive]
    mov ah,0x42
    int 0x13
    jc disk_error
    cli
    lgdt [gdt_ptr]
    mov eax,cr0
    or eax,1
    mov cr0,eax
    ; Keep the 16-bit CS cache while enabling a flat data descriptor.
    ; Entering a 32-bit CS here leaves its D bit set on return to real mode.
unreal_pm:
    mov ax,0x10
    mov fs,ax
    mov eax,cr0
    and eax,0xfffffffe
    mov cr0,eax
    jmp 0:unreal_rm
BITS 16
unreal_rm:
    xor ax,ax
    mov ds,ax
    mov es,ax
    mov esi,0x10000
    mov edi,[destination]
    movzx ecx,word [dap_count]
    shl ecx,7
.copy:
    mov eax,[fs:esi]
    mov [fs:edi],eax
    add esi,4
    add edi,4
    dec ecx
    jnz .copy
    mov [destination],edi
    movzx eax,word [dap_count]
    sub [remaining],eax
    add [lba],eax
    sti
    jmp load
load_done:
    ret
disk_error:
    mov ax,0x0e45
    int 0x10
    cli
    hlt
    jmp disk_error
BITS 32
protected_entry:
    mov ax,0x10
    mov ds,ax
    mov es,ax
    mov ss,ax
    mov esp,0x7c00
    mov eax,0x36d76289
    mov ebx,0x5000
    jmp KERNEL_ENTRY
BITS 16
align 8
gdt: dq 0
    dq 0x00cf9a000000ffff
    dq 0x00cf92000000ffff
gdt_end:
gdt_ptr: dw gdt_end-gdt-1
    dd gdt
align 4
dap: db 16,0
dap_count: dw 0
    dw 0,0x1000
lba: dq 0
remaining: dd 0
destination: dd 0
drive: db 0
video: db 0
mode: dw 0
candidate_mode: dw 0
best_area: dd 0
mode_seg: dw 0
boot_args: db BOOT_ARG_BYTES
times 8192-($-$$) db 0
