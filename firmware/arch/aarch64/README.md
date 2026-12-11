# AArch64 firmware platform

The supported board profile is QEMU `virt`, AArch64 ARMv8-A, 2 GiB RAM and the
PL011 UART at `0x09000000`. The default reference CPU is `cortex-a72`.

`boot.S` accepts entry at EL1, EL2 or EL3, masks interrupts, clears firmware
BSS, initializes a private kernel stack, installs synchronous exception
vectors and runs the static native executable at EL0. Linux AArch64 SVC
arguments are forwarded to the shared firmware syscall boundary. TLS uses
`TPIDR_EL0`, and FP/Advanced SIMD state remains intact across syscalls because
the firmware runtime is compiled with `-mgeneral-regs-only`.

The MMU maps UART and virtio MMIO as Device memory and RAM as normal WBWA
memory. The first 16 MiB of RAM are supervisor-only. The payload is linked at
`0x41000000`; the firmware starts at `0x40080000`. Kernel state precedes the
embedded ELF/archive so the shared loader can copy a large ELF to its scratch
arena before loading its application segments. The shared loader invokes
`bm_arch_sync_code` for executable segments to perform the required D/I cache
maintenance before entering EL0.

QEMU direct boot uses `-kernel firmware.elf`, with no `-bios` option. On this
QEMU machine `-bios none` is interpreted as a literal ROM filename. Enable
semihosting for automated exit status:

```sh
qemu-system-aarch64 -machine virt -cpu cortex-a72 -m 2048 \
  -kernel firmware.elf -display none -serial stdio -monitor none \
  -semihosting-config enable=on,target=native
```

`tests/runtime_probe.cpp` is a real static glibc/C++ integration probe. It
checks target TLS, FMA, exact file round-trips, the target 128-byte stat ABI,
directory deletion during iteration, reusable mmap, the monotonic timer and
SIMD preservation across an SVC call. It complements the native Mímir tests;
it is not a replacement model or inference implementation.

## Raspberry Pi 3 and 4

Compile this platform with `BM_BOARD_RPI3` or `BM_BOARD_RPI4` and use the
Raspberry Pi memory layout in the shared runtime. Link the kernel with
`--defsym=BM_FIRMWARE_LOAD=0x80000` and
`--defsym=BM_APPLICATION_LOAD=0x02000000`, then export its flat binary as
`kernel8.img`. The native ELF is linked at 32 MiB. The profile uses at most
1 GiB RAM and reserves the Pi 3 peripheral window starting at `0x3f000000` as
Device memory. Pi 4 peripherals are mapped at `0xfe000000`.

The platform explicitly configures GPIO 14/15 as ALT0, disables their pulls,
and initializes UART0 at 115200 baud using the 48 MHz UART clock. On the
FAT boot partition use an explicit address rather than relying on a firmware
version's default:

```ini
arm_64bit=1
kernel=kernel8.img
kernel_address=0x80000
enable_uart=1
init_uart_clock=48000000
dtoverlay=disable-bt
```

This is a UART firmware profile. It does not initialize HDMI, USB or networking.
The Raspberry Pi boot firmware files are separate from `kernel8.img` and must
already be available on the card. QEMU profiles are `raspi3b` and `raspi4b`.
The architecture boot, target libc/C++, TLS, floating point, filesystem ABI,
clock and syscalls have been exercised with those machines; physical-board
validation is a separate boundary.

References: [official boot configuration](https://www.raspberrypi.com/documentation/computers/config_txt.html),
[legacy bare-metal load address and UART clock](https://www.raspberrypi.com/documentation/computers/legacy_config_txt.html),
[BCM2835 peripheral register manual](https://datasheets.raspberrypi.com/bcm2835/bcm2835-peripherals.pdf),
[BCM2711 peripheral register manual](https://datasheets.raspberrypi.com/bcm2711/bcm2711-peripherals.pdf).

## BCM2712 / Raspberry Pi 5 family

`BM_BOARD_RPI5` is a compile/link profile for BCM2712 (Pi 5, Pi 500/500+ and
Compute Module 5). It maps the dedicated SoC debug UART10 at `0x107d001000`
in the upper 39-bit virtual-address window. It does not assume RP1 PCIe,
RP1 GPIO, USB, Ethernet or HDMI initialization. The UART clock/divisor comes
from the official BCM2712 device tree (9.216 MHz, divisor 5 for 115200 baud).
Boot through the dedicated debug connector with the board firmware's UART
initialization enabled. The native firmware is exported as `kernel_2712.img`
using the same explicit `kernel_address=0x80000` and AArch64 application layout.

This profile is compiled, not boot-validated: the available QEMU board models
stop at `raspi4b`, and no physical BCM2712 board is connected. The low 24 MPIDR
affinity bits are checked at reset, including Aff1, so its secondary cores do
not all clear primary BSS. See the [official serial-console map](https://www.raspberrypi.com/documentation/computers/configuration.html)
and [official BCM2712 device tree](https://github.com/raspberrypi/linux/blob/rpi-6.18.y/arch/arm64/boot/dts/broadcom/bcm2712.dtsi).

The runtime supports the AArch64-capable families. ARM1176 Pi 1/Zero/Zero W,
the original Cortex-A7 Pi 2 revision and Cortex-M Pico boards cannot execute
this ELF64 firmware. They require a separate 32-bit port and toolchain.

## Reproduce the full-model validation

After building `aarch64`, `rpi3` and `rpi4` artifacts with `firmware/build.py`:

```sh
python3 firmware/arch/aarch64/tests/test_profiles.py
```

This runs fresh, isolated marked disks on QEMU virt, Pi 3B, the 512 MiB Pi 3A+
profile and Pi 4B. Each target executes the real Mímir CLI and Lua API,
constructs the registered 28-layer `causal_lm`, checks forward/backward and
AdamW parameter changes, verifies optimizer continuation after reload, then
reboots and checks the exact persisted output. The Pi second boot uses the
actual generated raw `kernel8.img`. No physical disk is attached. Logs from
the validated runs are in `build-firmware/validation/arm-platforms/`.
