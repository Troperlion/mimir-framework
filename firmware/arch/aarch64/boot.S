/* QEMU virt / AArch64: reset at EL1, EL2 or EL3, then the native ELF runs EL0. */
.section .text.boot,"ax"
.balign 16
.global _start
.type _start,%function
_start:
    msr daifset, #0xf
    mrs x1, mpidr_el1
    and x1, x1, #0xffffff
    cbnz x1, .Lsecondary
    adr x1, .Lel1
    mrs x2, CurrentEL
    cmp x2, #0xc
    b.ne .Lnot_el3
    mov x2, #0x501
    msr scr_el3, x2
    msr cptr_el3, xzr
    adr x1, .Lel2
    msr elr_el3, x1
    mov x2, #0x3c9
    msr spsr_el3, x2
    eret
.Lnot_el3:
    cmp x2, #0x8
    b.ne .Lel1
.Lel2:
    mov x1, #(1 << 31)
    msr hcr_el2, x1
    msr cptr_el2, xzr
    mov x1, #3
    msr cnthctl_el2, x1
    msr cntvoff_el2, xzr
    adr x1, .Lel1
    msr elr_el2, x1
    mov x1, #0x3c5
    msr spsr_el2, x1
    eret
.Lel1:
    msr spsel, #1
    adrp x1, __bss_start
    add x1, x1, :lo12:__bss_start
    adrp x2, __bss_end
    add x2, x2, :lo12:__bss_end
.Lzero:
    cmp x1, x2
    b.hs .Lzero_done
    str xzr, [x1], #8
    b .Lzero
.Lzero_done:
    adrp x1, bm_kernel_stack_top
    add x1, x1, :lo12:bm_kernel_stack_top
    mov sp, x1
    bl bm_aarch64_start
.Lsecondary:
    wfe
    b .Lsecondary
.size _start, .-_start

/* One 128-byte slot for each architected exception class. */
.section .vectors,"ax"
.balign 2048
.global bm_aarch64_vectors
bm_aarch64_vectors:
.macro VECTOR handler
    b \handler
    .balign 128
.endm
    VECTOR bm_aarch64_exception
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_exception
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_exception
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry
    VECTOR bm_aarch64_fault_entry

.section .text,"ax"
.balign 16
bm_aarch64_exception:
    sub sp, sp, #288
    stp x0, x1, [sp, #0]
    stp x2, x3, [sp, #16]
    stp x4, x5, [sp, #32]
    stp x6, x7, [sp, #48]
    stp x8, x9, [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    stp x16, x17, [sp, #128]
    stp x18, x19, [sp, #144]
    stp x20, x21, [sp, #160]
    stp x22, x23, [sp, #176]
    stp x24, x25, [sp, #192]
    stp x26, x27, [sp, #208]
    stp x28, x29, [sp, #224]
    str x30, [sp, #240]
    mrs x9, elr_el1
    mrs x10, spsr_el1
    stp x9, x10, [sp, #248]
    mrs x9, esr_el1
    lsr x10, x9, #26
    cmp x10, #0x15
    b.ne .Lsaved_fault
    mov x6, x5
    mov x5, x4
    mov x4, x3
    mov x3, x2
    mov x2, x1
    mov x1, x0
    mov x0, x8
    bl bm_syscall_native
    str x0, [sp, #0]
    ldp x9, x10, [sp, #248]
    msr elr_el1, x9
    msr spsr_el1, x10
    ldp x0, x1, [sp, #0]
    ldp x2, x3, [sp, #16]
    ldp x4, x5, [sp, #32]
    ldp x6, x7, [sp, #48]
    ldp x8, x9, [sp, #64]
    ldp x10, x11, [sp, #80]
    ldp x12, x13, [sp, #96]
    ldp x14, x15, [sp, #112]
    ldp x16, x17, [sp, #128]
    ldp x18, x19, [sp, #144]
    ldp x20, x21, [sp, #160]
    ldp x22, x23, [sp, #176]
    ldp x24, x25, [sp, #192]
    ldp x26, x27, [sp, #208]
    ldp x28, x29, [sp, #224]
    ldr x30, [sp, #240]
    add sp, sp, #288
    eret
.Lsaved_fault:
    mov x0, x9
    mrs x1, elr_el1
    mrs x2, far_el1
    bl bm_aarch64_fault
    b .Lsecondary

bm_aarch64_fault_entry:
    mrs x0, esr_el1
    mrs x1, elr_el1
    mrs x2, far_el1
    bl bm_aarch64_fault
    b .Lsecondary

.global bm_arch_enter
.type bm_arch_enter,%function
bm_arch_enter:
    /* x0 entry, x1 initial Linux ABI stack. */
    msr sp_el0, x1
    msr elr_el1, x0
    mov x2, #0x3c0 /* EL0t, asynchronous exceptions masked. */
    msr spsr_el1, x2
    mov x0, xzr
    mov x1, xzr /* glibc rtld_fini must be null (Linux ABI x0). */
    mov x2, xzr
    mov x3, xzr
    mov x4, xzr
    mov x5, xzr
    eret
.size bm_arch_enter, .-bm_arch_enter

.section .bss,"aw",%nobits
.balign 16
bm_kernel_stack: .skip 262144
.global bm_kernel_stack_top
bm_kernel_stack_top:
.section .note.GNU-stack,"",%progbits
