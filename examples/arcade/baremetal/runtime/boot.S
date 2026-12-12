.section .multiboot,"a"
.balign 8
mb2_header:
.long 0xe85250d6
.long 0
.long mb2_header_end - mb2_header
.long -(0xe85250d6 + (mb2_header_end - mb2_header))
/* Framebuffer request is optional: serial headless boot also works. */
.short 5, 1
.long 20
.long 0, 0, 32
.balign 8
/* Keep UEFI controller drivers alive for USB HID and laptop pointers. */
.short 7, 1
.long 8
.short 9, 1
.long 12
.long bm_start_efi64
.balign 8
.short 0, 0
.long 8
mb2_header_end:

.section .text.boot,"ax"
.code32
.global _start
_start:
    cli
    cld
    mov %eax, %edx
    mov %ebx, %ebp
    mov $__bss_start, %edi
    mov $__bss_end, %ecx
    sub %edi, %ecx
    xor %eax, %eax
    rep stosb
    mov %edx, boot_magic
    mov %ebp, boot_info
    mov $boot_stack_top, %esp
    /* Enable SSE before running native C++ or glibc. */
    mov %cr0, %eax
    and $0xfffffffb, %eax
    or $2, %eax
    mov %eax, %cr0
    mov %cr4, %eax
    or $0x620, %eax
    mov %eax, %cr4
    /* Identity map the first 4 GiB, including VGA framebuffer/MMIO. */
    mov $pml4, %eax
    or $7, %eax
    mov %eax, pml4
    mov $pdpt, %eax
    or $7, %eax
    mov %eax, pml4
    xor %ecx, %ecx
1:
    mov %ecx, %eax
    shl $12, %eax
    add $page_dirs, %eax
    or $7, %eax
    mov %eax, pdpt(,%ecx,8)
    inc %ecx
    cmp $4, %ecx
    jne 1b
    xor %ecx, %ecx
2:
    mov %ecx, %eax
    shl $21, %eax
    or $0x87, %eax
    mov %eax, page_dirs(,%ecx,8)
    inc %ecx
    cmp $2048, %ecx
    jne 2b
    mov $pml4, %eax
    mov %eax, %cr3
    mov $0xc0000080, %ecx
    rdmsr
    or $0x101, %eax /* Long mode + SYSCALL. */
    wrmsr
    mov %cr0, %eax
    or $0x80000001, %eax
    mov %eax, %cr0
    lgdt gdt_ptr
    ljmp $8, $bm_long_start
.code64
.global bm_long_start
bm_long_start:
    fninit
    ldmxcsr initial_mxcsr(%rip)
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    xor %eax, %eax
    mov %ax, %fs
    mov %ax, %gs
    mov $boot_stack_top, %rsp
    mov boot_magic(%rip), %edi
    mov boot_info(%rip), %esi
    call bm_main
3:  cli
    hlt
    jmp 3b

.global bm_enter_user
bm_enter_user:
    /* args entry=RDI, initial stack=RSI */
    pushq $0x1b
    push %rsi
    pushq $2
    pushq $0x23
    push %rdi
    xor %eax, %eax
    xor %edx, %edx /* glibc rtld_fini must be null. */
    iretq

.global bm_syscall_entry
bm_syscall_entry:
    mov %rsp, bm_user_rsp(%rip)
    mov $syscall_stack_top, %rsp
    push %rcx
    push %r11
    push %r9
    push %r8
    push %r10
    push %rdx
    push %rsi
    push %rdi
    push %rax
    sub $8, %rsp
    lea 8(%rsp), %rdi
    cld
    call bm_syscall
    mov %rax, 8(%rsp)
    add $8, %rsp
    pop %rax
    pop %rdi
    pop %rsi
    pop %rdx
    pop %r10
    pop %r8
    pop %r9
    pop %r11
    pop %rcx
    mov bm_user_rsp(%rip), %rsp
    sysretq

.section .rodata
.balign 4
initial_mxcsr: .long 0x1f80
.section .data
.balign 8
.global bm_gdt
bm_gdt:
gdt:
.quad 0
.quad 0x00af9a000000ffff
.quad 0x00af92000000ffff
.quad 0x00aff2000000ffff
.quad 0x00affa000000ffff
.quad 0,0 /* TSS descriptor initialized by kernel. */
gdt_end:
gdt_ptr:
.word gdt_end-gdt-1
.quad gdt

.section .bss
.balign 4096
.global pml4, pdpt, page_dirs
pml4: .skip 4096
pdpt: .skip 4096
page_dirs: .skip 16384
.balign 16
boot_stack: .skip 131072
.global boot_stack_top
boot_stack_top:
syscall_stack: .skip 131072
syscall_stack_top:
bm_user_rsp: .quad 0
.global boot_magic, boot_info
boot_magic: .long 0
boot_info: .long 0
.section .note.GNU-stack,"",@progbits

.section .text
.code64
.global bm_exc_0
bm_exc_0:
    pushq $0
    pushq $0
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_1
bm_exc_1:
    pushq $0
    pushq $1
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_2
bm_exc_2:
    pushq $0
    pushq $2
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_3
bm_exc_3:
    pushq $0
    pushq $3
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_4
bm_exc_4:
    pushq $0
    pushq $4
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_5
bm_exc_5:
    pushq $0
    pushq $5
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_6
bm_exc_6:
    pushq $0
    pushq $6
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_7
bm_exc_7:
    pushq $0
    pushq $7
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_8
bm_exc_8:
    pushq $8
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_9
bm_exc_9:
    pushq $0
    pushq $9
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_10
bm_exc_10:
    pushq $10
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_11
bm_exc_11:
    pushq $11
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_12
bm_exc_12:
    pushq $12
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_13
bm_exc_13:
    pushq $13
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_14
bm_exc_14:
    pushq $14
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_15
bm_exc_15:
    pushq $0
    pushq $15
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_16
bm_exc_16:
    pushq $0
    pushq $16
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_17
bm_exc_17:
    pushq $17
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_18
bm_exc_18:
    pushq $0
    pushq $18
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_19
bm_exc_19:
    pushq $0
    pushq $19
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_20
bm_exc_20:
    pushq $0
    pushq $20
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_21
bm_exc_21:
    pushq $21
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_22
bm_exc_22:
    pushq $0
    pushq $22
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_23
bm_exc_23:
    pushq $0
    pushq $23
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_24
bm_exc_24:
    pushq $0
    pushq $24
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_25
bm_exc_25:
    pushq $0
    pushq $25
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_26
bm_exc_26:
    pushq $0
    pushq $26
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_27
bm_exc_27:
    pushq $0
    pushq $27
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_28
bm_exc_28:
    pushq $0
    pushq $28
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_29
bm_exc_29:
    pushq $29
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_30
bm_exc_30:
    pushq $30
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt
.global bm_exc_31
bm_exc_31:
    pushq $0
    pushq $31
    mov %rsp,%rdi
    and $-16,%rsp
    call bm_fault
    cli
    hlt

.section .rodata
.global bm_exception_stubs
bm_exception_stubs:
.quad bm_exc_0
.quad bm_exc_1
.quad bm_exc_2
.quad bm_exc_3
.quad bm_exc_4
.quad bm_exc_5
.quad bm_exc_6
.quad bm_exc_7
.quad bm_exc_8
.quad bm_exc_9
.quad bm_exc_10
.quad bm_exc_11
.quad bm_exc_12
.quad bm_exc_13
.quad bm_exc_14
.quad bm_exc_15
.quad bm_exc_16
.quad bm_exc_17
.quad bm_exc_18
.quad bm_exc_19
.quad bm_exc_20
.quad bm_exc_21
.quad bm_exc_22
.quad bm_exc_23
.quad bm_exc_24
.quad bm_exc_25
.quad bm_exc_26
.quad bm_exc_27
.quad bm_exc_28
.quad bm_exc_29
.quad bm_exc_30
.quad bm_exc_31
