/* SPDX-License-Identifier: GPL-2.0-only */
/* Preserve the firmware CPU environment around input calls. */
.macro save_base id, dest
    mov $\id, %ecx
    rdmsr
    shl $32, %rdx
    or %rdx, %rax
    mov %rax, \dest(%rip)
.endm
.macro load_base id, src
    mov \src(%rip), %rax
    mov %rax, %rdx
    shr $32, %rdx
    mov $\id, %ecx
    wrmsr
.endm
.macro change_cs descriptor, target
    pushq $\descriptor
    lea \target(%rip), %rax
    push %rax
    lretq
.endm
.section .text.boot,"ax"
.code64
.global bm_start_efi64
bm_start_efi64:
    mov %eax, %r12d
    mov %ebx, %r13d
    cli
    cld
    lea __bss_start(%rip), %rdi
    lea __bss_end(%rip), %rcx
    sub %rdi, %rcx
    xor %eax, %eax
    rep stosb
    mov %r12d, boot_magic(%rip)
    mov %r13d, boot_info(%rip)
    sgdt fw_gdtr(%rip)
    sidt fw_idtr(%rip)
    mov %cr3, %rax
    mov %rax, fw_cr3(%rip)
    mov %cs, fw_cs(%rip)
    mov %ss, fw_ss(%rip)
    mov %ds, fw_ds(%rip)
    mov %es, fw_es(%rip)
    mov %fs, fw_fs(%rip)
    mov %gs, fw_gs(%rip)
    save_base 0xc0000100, fw_fsbase
    save_base 0xc0000101, fw_gsbase
    in $0x21, %al
    mov %al, fw_pic_master(%rip)
    in $0xa1, %al
    mov %al, fw_pic_slave(%rip)
    lea boot_stack_top(%rip), %rsp
    call bm_serial_early_init
    sti
    mov %r12d, %edi
    mov %r13d, %esi
    call bm_efi_prepare
    cli
    test %al, %al
    jnz 1f
0:  hlt
    jmp 0b
1:
    movq $1, bm_efi_live(%rip)
    lea pdpt(%rip), %rax
    or $7, %rax
    mov %rax, pml4(%rip)
    xor %ecx, %ecx
2:
    mov %ecx, %eax
    shl $12, %eax
    lea page_dirs(%rip), %rdx
    add %rdx, %rax
    or $7, %rax
    lea pdpt(%rip), %rdx
    mov %rax, (%rdx,%rcx,8)
    inc %ecx
    cmp $4, %ecx
    jne 2b
    xor %ecx, %ecx
3:
    mov %ecx, %eax
    shl $21, %eax
    or $0x87, %eax
    lea page_dirs(%rip), %rdx
    mov %rax, (%rdx,%rcx,8)
    inc %ecx
    cmp $2048, %ecx
    jne 3b
    mov %cr0, %rax
    and $-5, %rax
    or $2, %rax
    mov %rax, %cr0
    mov %cr4, %rax
    or $0x620, %rax
    mov %rax, %cr4
    lea pml4(%rip), %rax
    mov %rax, %cr3
    mov $0xc0000080, %ecx
    rdmsr
    or $1, %eax
    wrmsr
    lgdt runtime_gdtr(%rip)
    change_cs 8, bm_long_start

.section .text,"ax"
.global bm_efi_invoke
bm_efi_invoke:
    push %rbp
    push %rbx
    push %r12
    push %r13
    push %r14
    push %r15
    mov %rsp, native_rsp(%rip)
    mov %rdi, fw_function(%rip)
    mov %rsi, fw_argument(%rip)
    mov %cr3, %rax
    mov %rax, native_cr3(%rip)
    sgdt native_gdtr(%rip)
    sidt native_idtr(%rip)
    save_base 0xc0000100, native_fsbase
    save_base 0xc0000101, native_gsbase
    in $0x21, %al
    mov %al, native_pic_master(%rip)
    in $0xa1, %al
    mov %al, native_pic_slave(%rip)
    mov %cr4, %rax
    test $0x40000, %eax
    jz 4f
    xor %ecx, %ecx
    xgetbv
    and $7, %eax
    xor %edx, %edx
    mov %eax, saved_xmask(%rip)
    xsave64 saved_fpu(%rip)
    jmp 5f
4:
    movl $0, saved_xmask(%rip)
    fxsave64 saved_fpu(%rip)
5:
    mov fw_cr3(%rip), %rax
    mov %rax, %cr3
    lgdt fw_gdtr(%rip)
    lidt fw_idtr(%rip)
    movzwq fw_cs(%rip), %rax
    push %rax
    lea 6f(%rip), %rax
    push %rax
    lretq
6:
    mov fw_ss(%rip), %ax
    mov %ax, %ss
    mov fw_ds(%rip), %ax
    mov %ax, %ds
    mov fw_es(%rip), %ax
    mov %ax, %es
    mov fw_fs(%rip), %ax
    mov %ax, %fs
    mov fw_gs(%rip), %ax
    mov %ax, %gs
    load_base 0xc0000100, fw_fsbase
    load_base 0xc0000101, fw_gsbase
    mov fw_pic_master(%rip), %al
    out %al, $0x21
    mov fw_pic_slave(%rip), %al
    out %al, $0xa1
    lea firmware_stack_top(%rip), %rsp
    mov fw_argument(%rip), %rdi
    /* UEFI requires its default FP environment, regardless of app rounding. */
    fninit
    ldmxcsr firmware_mxcsr(%rip)
    sti
    call *fw_function(%rip)
    cli
    cld
    mov %rax, fw_result(%rip)
    mov native_rsp(%rip), %rsp
    mov native_cr3(%rip), %rax
    mov %rax, %cr3
    lgdt native_gdtr(%rip)
    lidt native_idtr(%rip)
    change_cs 8, 7f
7:
    mov $0x10, %ax
    mov %ax, %ss
    mov %ax, %ds
    mov %ax, %es
    xor %eax, %eax
    mov %ax, %fs
    mov %ax, %gs
    load_base 0xc0000100, native_fsbase
    load_base 0xc0000101, native_gsbase
    mov native_pic_master(%rip), %al
    out %al, $0x21
    mov native_pic_slave(%rip), %al
    out %al, $0xa1
    mov saved_xmask(%rip), %eax
    test %eax, %eax
    jz 8f
    xor %edx, %edx
    xrstor64 saved_fpu(%rip)
    jmp 9f
8:
    fxrstor64 saved_fpu(%rip)
9:
    mov fw_result(%rip), %rax
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbx
    pop %rbp
    ret

.section .data
.balign 8
firmware_mxcsr: .long 0x1f80
runtime_gdtr:
    .word 55
    .quad bm_gdt
.section .bss
.balign 16
.global bm_efi_live
bm_efi_live: .quad 0
fw_gdtr: .skip 10
fw_idtr: .skip 10
native_gdtr: .skip 10
native_idtr: .skip 10
fw_cs: .word 0
fw_ss: .word 0
fw_ds: .word 0
fw_es: .word 0
fw_fs: .word 0
fw_gs: .word 0
fw_cr3: .quad 0
fw_fsbase: .quad 0
fw_gsbase: .quad 0
fw_pic_master: .byte 0
fw_pic_slave: .byte 0
native_pic_master: .byte 0
native_pic_slave: .byte 0
.balign 8
native_rsp: .quad 0
native_cr3: .quad 0
native_fsbase: .quad 0
native_gsbase: .quad 0
fw_function: .quad 0
fw_argument: .quad 0
fw_result: .quad 0
saved_xmask: .long 0
.balign 64
saved_fpu: .skip 4096
.balign 16
firmware_stack: .skip 131072
firmware_stack_top:
.section .note.GNU-stack,"",@progbits
