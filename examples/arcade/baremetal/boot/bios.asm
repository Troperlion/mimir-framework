; BIOS PC loader. Stage one reads the fixed 16-sector second stage.
BITS 16
ORG 0x7c00
    jmp 0:start
start:
    cli
    xor ax,ax
    mov ds,ax
    mov es,ax
    mov ss,ax
    mov sp,0x7c00
    sti
    mov [drive],dl
    mov si,dap
    mov ah,0x42
    int 0x13
    jc failure
    mov dl,[drive]
    jmp 0:0x8000
failure:
    mov ax,0x0e45
    int 0x10
    cli
    hlt
    jmp failure
align 4
dap: db 16,0
    dw 16
    dw 0x8000,0
    dq 1
drive: db 0
times 510-($-$$) db 0
dw 0xaa55
