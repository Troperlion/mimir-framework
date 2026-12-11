# RISC-V 64-bit platform

The reference machine is QEMU `virt`, booted directly with `-bios none`,
2 GiB of RAM and `-cpu max`. Firmware starts in machine mode at `0x80000000`
and runs the statically linked native Mímir payload in user mode. No Linux,
OpenSBI or other runtime firmware is required for this reference boot path.

The platform supplies NS16550A UART, the 10 MHz CLINT counter, PMP setup,
user/machine traps, floating-point initialization and the SiFive test finisher.
The shared runtime supplies the ELF loader, native libc syscall ABI, memory
management and filesystem. The linker keeps all mutable firmware state below
`0x82000000` and embeds the payload/archive after that state; the common loader
copies the input ELF before placing its loadable segments.

Firmware code must be compiled with `-march=rv64gc -mabi=lp64d`,
`-mcmodel=medany -msmall-data-limit=0 -fno-tree-vectorize`. Trap entry saves
all integer and floating-point registers and `fcsr`. When the processor has
RVV, machine startup enables it; the firmware never executes vector data
instructions, so the vector registers and control state survive system calls
without being touched. Dynamic `bm_arch_hwcap()` reports the supported ISA
letters to the native libc.

The payload's actual ISA requirement also depends on the cross toolchain.
The tested Ubuntu 26 cross libc uses vector instructions even in its generic
memory functions and declares a broad modern ISA in `Tag_RISCV_arch`.
Consequently that build is tested on QEMU `max`, not a plain RV64GC CPU.
Use a matching libc/libstdc++ baseline when targeting another processor.
The high-address static payload uses PIC code, `-static-pie` and
`-Wl,-Ttext-segment=0x82000000`; this avoids medlow relocations in `crtbeginT`.

Focused architecture regression:

```sh
python3 firmware/arch/riscv64/tests/run.py --prefix riscv64-linux-gnu-
```

This test crosses a real user-mode `ecall` and verifies floating-point and
vector state preservation in QEMU. It is an architecture test, separate from
the full Mímir inference/training/checkpoint tests.
