/* SPDX-License-Identifier: GPL-2.0-only */
/* Freestanding ELF probe: verify caller state across live EFI USB polling.
 * No libc, host file access or peripheral writes. Failure stages are GPR (G),
 * vector registers (V), x87/MXCSR (F), and TLS bases (T).
 * Build at 32 MiB to avoid the low-memory firmware allocation area.
 */
.section .text
.global _start
_start:
    mov $158,%eax
    mov $0x1002,%edi
    lea fs_word(%rip),%rsi
    syscall
    mov $158,%eax
    mov $0x1001,%edi
    lea gs_word(%rip),%rsi
    syscall
    mov $1,%eax
    cpuid
    and $0x18000000,%ecx
    cmp $0x18000000,%ecx
    jne probe_loop
    xor %ecx,%ecx
    xgetbv
    and $7,%eax
    cmp $7,%eax
    jne probe_loop
    movb $1,avx_enabled(%rip)
probe_loop:
/* Keep polls farther apart than the runtime's two-millisecond limiter. */
    mov $228,%eax
    mov $1,%edi
    lea clock_sample(%rip),%rsi
    syscall
    mov clock_sample(%rip),%rax
    imul $0x3b9aca00,%rax
    add clock_sample+8(%rip),%rax
    add $3000000,%rax
    mov %rax,poll_deadline(%rip)
wait_for_poll:
    mov $228,%eax
    mov $1,%edi
    lea clock_sample(%rip),%rsi
    syscall
    mov clock_sample(%rip),%rax
    imul $0x3b9aca00,%rax
    add clock_sample+8(%rip),%rax
    cmp poll_deadline(%rip),%rax
    jb wait_for_poll
    fninit
    fldcw wanted_cw(%rip)
    fldpi
    fld1
    ldmxcsr wanted_csr(%rip)
    fxsave64 before_x87(%rip)
    cmpb $0,avx_enabled(%rip)
    je seed_sse
    vmovdqa expected_avx+0(%rip),%ymm0
    vmovdqa expected_avx+32(%rip),%ymm1
    vmovdqa expected_avx+64(%rip),%ymm2
    vmovdqa expected_avx+96(%rip),%ymm3
    vmovdqa expected_avx+128(%rip),%ymm4
    vmovdqa expected_avx+160(%rip),%ymm5
    vmovdqa expected_avx+192(%rip),%ymm6
    vmovdqa expected_avx+224(%rip),%ymm7
    vmovdqa expected_avx+256(%rip),%ymm8
    vmovdqa expected_avx+288(%rip),%ymm9
    vmovdqa expected_avx+320(%rip),%ymm10
    vmovdqa expected_avx+352(%rip),%ymm11
    vmovdqa expected_avx+384(%rip),%ymm12
    vmovdqa expected_avx+416(%rip),%ymm13
    vmovdqa expected_avx+448(%rip),%ymm14
    vmovdqa expected_avx+480(%rip),%ymm15
    jmp seed_gpr
seed_sse:
    movdqa expected_sse+0(%rip),%xmm0
    movdqa expected_sse+16(%rip),%xmm1
    movdqa expected_sse+32(%rip),%xmm2
    movdqa expected_sse+48(%rip),%xmm3
    movdqa expected_sse+64(%rip),%xmm4
    movdqa expected_sse+80(%rip),%xmm5
    movdqa expected_sse+96(%rip),%xmm6
    movdqa expected_sse+112(%rip),%xmm7
    movdqa expected_sse+128(%rip),%xmm8
    movdqa expected_sse+144(%rip),%xmm9
    movdqa expected_sse+160(%rip),%xmm10
    movdqa expected_sse+176(%rip),%xmm11
    movdqa expected_sse+192(%rip),%xmm12
    movdqa expected_sse+208(%rip),%xmm13
    movdqa expected_sse+224(%rip),%xmm14
    movdqa expected_sse+240(%rip),%xmm15
seed_gpr:
    movb $0x47,failure_stage(%rip)
    movabs $0x1234567800000000,%rbx
    movabs $0x1234567800000001,%rbp
    movabs $0x1234567800000002,%r12
    movabs $0x1234567800000003,%r13
    movabs $0x1234567800000004,%r14
    movabs $0x1234567800000005,%r15
    mov $0x4d01,%eax
    lea event_buffer(%rip),%rdi
    syscall
    cmp $1,%rax
    ja fail
    movabs $0x1234567800000000,%rax
    cmp %rax,%rbx
    jne fail
    movabs $0x1234567800000001,%rax
    cmp %rax,%rbp
    jne fail
    movabs $0x1234567800000002,%rax
    cmp %rax,%r12
    jne fail
    movabs $0x1234567800000003,%rax
    cmp %rax,%r13
    jne fail
    movabs $0x1234567800000004,%rax
    cmp %rax,%r14
    jne fail
    movabs $0x1234567800000005,%rax
    cmp %rax,%r15
    jne fail
    movb $0x56,failure_stage(%rip)
    cmpb $0,avx_enabled(%rip)
    je check_sse
    vmovdqa %ymm0,actual_vectors+0(%rip)
    vmovdqa %ymm1,actual_vectors+32(%rip)
    vmovdqa %ymm2,actual_vectors+64(%rip)
    vmovdqa %ymm3,actual_vectors+96(%rip)
    vmovdqa %ymm4,actual_vectors+128(%rip)
    vmovdqa %ymm5,actual_vectors+160(%rip)
    vmovdqa %ymm6,actual_vectors+192(%rip)
    vmovdqa %ymm7,actual_vectors+224(%rip)
    vmovdqa %ymm8,actual_vectors+256(%rip)
    vmovdqa %ymm9,actual_vectors+288(%rip)
    vmovdqa %ymm10,actual_vectors+320(%rip)
    vmovdqa %ymm11,actual_vectors+352(%rip)
    vmovdqa %ymm12,actual_vectors+384(%rip)
    vmovdqa %ymm13,actual_vectors+416(%rip)
    vmovdqa %ymm14,actual_vectors+448(%rip)
    vmovdqa %ymm15,actual_vectors+480(%rip)
    lea expected_avx(%rip),%rsi
    mov $64,%ecx
    jmp compare_vectors
check_sse:
    movdqa %xmm0,actual_vectors+0(%rip)
    movdqa %xmm1,actual_vectors+16(%rip)
    movdqa %xmm2,actual_vectors+32(%rip)
    movdqa %xmm3,actual_vectors+48(%rip)
    movdqa %xmm4,actual_vectors+64(%rip)
    movdqa %xmm5,actual_vectors+80(%rip)
    movdqa %xmm6,actual_vectors+96(%rip)
    movdqa %xmm7,actual_vectors+112(%rip)
    movdqa %xmm8,actual_vectors+128(%rip)
    movdqa %xmm9,actual_vectors+144(%rip)
    movdqa %xmm10,actual_vectors+160(%rip)
    movdqa %xmm11,actual_vectors+176(%rip)
    movdqa %xmm12,actual_vectors+192(%rip)
    movdqa %xmm13,actual_vectors+208(%rip)
    movdqa %xmm14,actual_vectors+224(%rip)
    movdqa %xmm15,actual_vectors+240(%rip)
    lea expected_sse(%rip),%rsi
    mov $32,%ecx
compare_vectors:
    lea actual_vectors(%rip),%rdi
    repe cmpsq
    jne fail
    movb $0x46,failure_stage(%rip)
    fxsave64 after_x87(%rip)
    movw before_x87+0(%rip),%ax
    cmpw %ax,after_x87+0(%rip)
    jne fail
    movw before_x87+2(%rip),%ax
    cmpw %ax,after_x87+2(%rip)
    jne fail
    movb before_x87+4(%rip),%al
    cmpb %al,after_x87+4(%rip)
    jne fail
    movq before_x87+32(%rip),%rax
    cmpq %rax,after_x87+32(%rip)
    jne fail
    movw before_x87+40(%rip),%ax
    cmpw %ax,after_x87+40(%rip)
    jne fail
    movq before_x87+48(%rip),%rax
    cmpq %rax,after_x87+48(%rip)
    jne fail
    movw before_x87+56(%rip),%ax
    cmpw %ax,after_x87+56(%rip)
    jne fail
    movl before_x87+24(%rip),%eax
    cmpl %eax,after_x87+24(%rip)
    jne fail
    movb $0x54,failure_stage(%rip)
    mov %fs:0,%rax
    movabs $0x6172636164654653,%rdx
    cmp %rax,%rdx
    jne fail
    mov %gs:0,%rax
    movabs $0x6172636164654753,%rdx
    cmp %rax,%rdx
    jne fail
    decl loops(%rip)
    jnz probe_loop
    mov $1,%eax
    mov $1,%edi
    cmpb $0,avx_enabled(%rip)
    je success_without_avx
    lea success_avx(%rip),%rsi
    mov $success_avx_end-success_avx,%edx
    jmp send_success
success_without_avx:
    lea success_sse(%rip),%rsi
    mov $success_sse_end-success_sse,%edx
send_success:
    syscall
    xor %edi,%edi
    mov $60,%eax
    syscall
fail:
    mov $1,%eax
    mov $1,%edi
    lea failure(%rip),%rsi
    mov $failure_end-failure,%edx
    syscall
    mov $1,%eax
    mov $1,%edi
    lea failure_stage(%rip),%rsi
    mov $2,%edx
    syscall
    mov $1,%edi
    mov $60,%eax
    syscall
1: jmp 1b
.section .rodata
success_avx: .ascii "UEFI_CONTEXT_OK xmm0_15 ymm0_15 x87 MXCSR FS GS GPR loops=128 avx=1\n"
success_avx_end:
success_sse: .ascii "UEFI_CONTEXT_OK xmm0_15 x87 MXCSR FS GS GPR loops=128 avx=0\n"
success_sse_end:
failure: .ascii "UEFI_CONTEXT_FAIL stage="
failure_end:
.balign 32
expected_sse:
.quad 0x1234000000000000,0x1234000000000001
.quad 0x1234000000000010,0x1234000000000011
.quad 0x1234000000000020,0x1234000000000021
.quad 0x1234000000000030,0x1234000000000031
.quad 0x1234000000000040,0x1234000000000041
.quad 0x1234000000000050,0x1234000000000051
.quad 0x1234000000000060,0x1234000000000061
.quad 0x1234000000000070,0x1234000000000071
.quad 0x1234000000000080,0x1234000000000081
.quad 0x1234000000000090,0x1234000000000091
.quad 0x12340000000000a0,0x12340000000000a1
.quad 0x12340000000000b0,0x12340000000000b1
.quad 0x12340000000000c0,0x12340000000000c1
.quad 0x12340000000000d0,0x12340000000000d1
.quad 0x12340000000000e0,0x12340000000000e1
.quad 0x12340000000000f0,0x12340000000000f1
.balign 32
expected_avx:
.quad 0x5678000000000000,0x5678000000000001,0x5678000000000002,0x5678000000000003
.quad 0x5678000000000010,0x5678000000000011,0x5678000000000012,0x5678000000000013
.quad 0x5678000000000020,0x5678000000000021,0x5678000000000022,0x5678000000000023
.quad 0x5678000000000030,0x5678000000000031,0x5678000000000032,0x5678000000000033
.quad 0x5678000000000040,0x5678000000000041,0x5678000000000042,0x5678000000000043
.quad 0x5678000000000050,0x5678000000000051,0x5678000000000052,0x5678000000000053
.quad 0x5678000000000060,0x5678000000000061,0x5678000000000062,0x5678000000000063
.quad 0x5678000000000070,0x5678000000000071,0x5678000000000072,0x5678000000000073
.quad 0x5678000000000080,0x5678000000000081,0x5678000000000082,0x5678000000000083
.quad 0x5678000000000090,0x5678000000000091,0x5678000000000092,0x5678000000000093
.quad 0x56780000000000a0,0x56780000000000a1,0x56780000000000a2,0x56780000000000a3
.quad 0x56780000000000b0,0x56780000000000b1,0x56780000000000b2,0x56780000000000b3
.quad 0x56780000000000c0,0x56780000000000c1,0x56780000000000c2,0x56780000000000c3
.quad 0x56780000000000d0,0x56780000000000d1,0x56780000000000d2,0x56780000000000d3
.quad 0x56780000000000e0,0x56780000000000e1,0x56780000000000e2,0x56780000000000e3
.quad 0x56780000000000f0,0x56780000000000f1,0x56780000000000f2,0x56780000000000f3
.balign 8
fs_word: .quad 0x6172636164654653
gs_word: .quad 0x6172636164654753
wanted_csr: .long 0x3f80
wanted_cw: .word 0x077f
.section .data
loops: .long 128
avx_enabled: .byte 0
failure_stage: .ascii "?\n"
.section .bss
.balign 64
before_x87: .skip 512
after_x87: .skip 512
actual_vectors: .skip 512
event_buffer: .skip 32
.balign 8
clock_sample: .skip 16
poll_deadline: .skip 8
.section .note.GNU-stack,"",@progbits
