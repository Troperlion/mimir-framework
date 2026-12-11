/* QEMU virt RV64GC: boot directly in M-mode, no OpenSBI/Linux dependency. */
.section .text.boot,"ax",@progbits
.globl _start
.option push
.option norelax
_start:
    /* QEMU starts all harts; the runtime deliberately owns only hart zero. */
    csrr t0, mhartid
    bnez t0, .Lpark
    csrw mie, zero
    csrw satp, zero
    sfence.vma
    la gp, __global_pointer$
    la sp, bm_boot_stack_top
    la t0, __bss_start
    la t1, __bss_end
.Lzero:
    bgeu t0, t1, .Lzero_done
    sd zero, 0(t0)
    addi t0, t0, 8
    j .Lzero
.Lzero_done:
    /* Make F/D registers legal before entering code compiled with lp64d. */
    li t0, 0x6000
    csrs mstatus, t0
    fscsr zero
    /* RVV is optional in the board profile. Keep kernel code RV64GC-only:
     * then the vector register bank, vl, vtype and vcsr are never clobbered
     * by a syscall. Ubuntu's newer native libc baseline uses RVV itself. */
    csrr t0, misa
    li t1, 0x200000
    and t0, t0, t1
    beqz t0, .Lno_vector
    li t0, 0x600              /* mstatus.VS = Dirty. */
    csrs mstatus, t0
    csrw 0x008, zero         /* vstart */
    csrw 0x00f, zero         /* vcsr */
.Lno_vector:
    /* U-mode needs its ordinary counters and full physical RAM access. */
    li t0, 7
    csrw mcounteren, t0
    csrw scounteren, t0
    li t0, -1
    csrw pmpaddr0, t0
    li t0, 0x0f                 /* TOR, R/W/X, unlocked, covers all RAM. */
    csrw pmpcfg0, t0
    la t0, bm_trap_entry
    csrw mtvec, t0
    la t0, bm_trap_stack_top
    csrw mscratch, t0
    call bm_riscv_boot
.Lpark:
    wfi
    j .Lpark
.option pop

/* bm_arch_enter(entry, initial_sp). Initial Linux process registers are zero. */
.section .text,"ax",@progbits
.globl bm_arch_enter
.type bm_arch_enter,@function
bm_arch_enter:
    csrw mepc, a0
    mv sp, a1
    li t0, 0x21888            /* MPRV, MPP, MPIE and MIE must be clear. */
    csrc mstatus, t0
    mv ra, zero
    mv gp, zero
    mv tp, zero
    mv a0, zero
    mv a1, zero
    mv a2, zero
    mv a3, zero
    mv a4, zero
    mv a5, zero
    mv a6, zero
    mv a7, zero
    fence rw, rw
    fence.i
    mret
.size bm_arch_enter,.-bm_arch_enter

/*
 * Linux RV64 syscall ABI uses a7 and a0..a5. Save every GPR and FP register:
 * libc's ecall wrapper expects all registers except a0 to survive a syscall.
 * The M-mode handler is single threaded; interrupts remain disabled.
 */
.balign 16
.globl bm_trap_entry
.type bm_trap_entry,@function
bm_trap_entry:
    csrrw sp, mscratch, sp
    addi sp, sp, -544
    sd ra, 8(sp)
    sd gp, 24(sp)
    sd tp, 32(sp)
    sd t0, 40(sp)
    sd t1, 48(sp)
    sd t2, 56(sp)
    sd s0, 64(sp)
    sd s1, 72(sp)
    sd a0, 80(sp)
    sd a1, 88(sp)
    sd a2, 96(sp)
    sd a3, 104(sp)
    sd a4, 112(sp)
    sd a5, 120(sp)
    sd a6, 128(sp)
    sd a7, 136(sp)
    sd s2, 144(sp)
    sd s3, 152(sp)
    sd s4, 160(sp)
    sd s5, 168(sp)
    sd s6, 176(sp)
    sd s7, 184(sp)
    sd s8, 192(sp)
    sd s9, 200(sp)
    sd s10, 208(sp)
    sd s11, 216(sp)
    sd t3, 224(sp)
    sd t4, 232(sp)
    sd t5, 240(sp)
    sd t6, 248(sp)
    csrr t0, mscratch
    sd t0, 16(sp)
    fsd f0, 256(sp)
    fsd f1, 264(sp)
    fsd f2, 272(sp)
    fsd f3, 280(sp)
    fsd f4, 288(sp)
    fsd f5, 296(sp)
    fsd f6, 304(sp)
    fsd f7, 312(sp)
    fsd f8, 320(sp)
    fsd f9, 328(sp)
    fsd f10, 336(sp)
    fsd f11, 344(sp)
    fsd f12, 352(sp)
    fsd f13, 360(sp)
    fsd f14, 368(sp)
    fsd f15, 376(sp)
    fsd f16, 384(sp)
    fsd f17, 392(sp)
    fsd f18, 400(sp)
    fsd f19, 408(sp)
    fsd f20, 416(sp)
    fsd f21, 424(sp)
    fsd f22, 432(sp)
    fsd f23, 440(sp)
    fsd f24, 448(sp)
    fsd f25, 456(sp)
    fsd f26, 464(sp)
    fsd f27, 472(sp)
    fsd f28, 480(sp)
    fsd f29, 488(sp)
    fsd f30, 496(sp)
    fsd f31, 504(sp)
    frcsr t0
    sd t0, 512(sp)
    csrr t0, mepc
    sd t0, 520(sp)
    csrr t0, mstatus
    sd t0, 528(sp)
    .option push
    .option norelax
    la gp, __global_pointer$
    .option pop
    csrr t0, mcause
    li t1, 8
    bne t0, t1, .Lfault
    /* C argument order is syscall number, then the six native arguments. */
    ld a0, 136(sp)
    ld a1, 80(sp)
    ld a2, 88(sp)
    ld a3, 96(sp)
    ld a4, 104(sp)
    ld a5, 112(sp)
    ld a6, 120(sp)
    call bm_syscall_native
    sd a0, 80(sp)
    ld t0, 520(sp)
    addi t0, t0, 4             /* ecall is always a 32-bit instruction. */
    csrw mepc, t0
    ld t0, 528(sp)
    csrw mstatus, t0
    ld t0, 512(sp)
    fscsr t0
    fld f0, 256(sp)
    fld f1, 264(sp)
    fld f2, 272(sp)
    fld f3, 280(sp)
    fld f4, 288(sp)
    fld f5, 296(sp)
    fld f6, 304(sp)
    fld f7, 312(sp)
    fld f8, 320(sp)
    fld f9, 328(sp)
    fld f10, 336(sp)
    fld f11, 344(sp)
    fld f12, 352(sp)
    fld f13, 360(sp)
    fld f14, 368(sp)
    fld f15, 376(sp)
    fld f16, 384(sp)
    fld f17, 392(sp)
    fld f18, 400(sp)
    fld f19, 408(sp)
    fld f20, 416(sp)
    fld f21, 424(sp)
    fld f22, 432(sp)
    fld f23, 440(sp)
    fld f24, 448(sp)
    fld f25, 456(sp)
    fld f26, 464(sp)
    fld f27, 472(sp)
    fld f28, 480(sp)
    fld f29, 488(sp)
    fld f30, 496(sp)
    fld f31, 504(sp)
    ld t0, 16(sp)
    csrw mscratch, t0
    ld ra, 8(sp)
    ld gp, 24(sp)
    ld tp, 32(sp)
    ld t0, 40(sp)
    ld t1, 48(sp)
    ld t2, 56(sp)
    ld s0, 64(sp)
    ld s1, 72(sp)
    ld a0, 80(sp)
    ld a1, 88(sp)
    ld a2, 96(sp)
    ld a3, 104(sp)
    ld a4, 112(sp)
    ld a5, 120(sp)
    ld a6, 128(sp)
    ld a7, 136(sp)
    ld s2, 144(sp)
    ld s3, 152(sp)
    ld s4, 160(sp)
    ld s5, 168(sp)
    ld s6, 176(sp)
    ld s7, 184(sp)
    ld s8, 192(sp)
    ld s9, 200(sp)
    ld s10, 208(sp)
    ld s11, 216(sp)
    ld t3, 224(sp)
    ld t4, 232(sp)
    ld t5, 240(sp)
    ld t6, 248(sp)
    addi sp, sp, 544
    csrrw sp, mscratch, sp
    mret
.Lfault:
    csrr a0, mcause
    csrr a1, mepc
    csrr a2, mtval
    mv a3, sp
    call bm_riscv_fault
    j .Lpark
.size bm_trap_entry,.-bm_trap_entry

.section .bss,"aw",@nobits
.balign 16
bm_boot_stack: .skip 131072
bm_boot_stack_top:
bm_trap_stack: .skip 131072
bm_trap_stack_top:
.section .note.GNU-stack,"",@progbits
