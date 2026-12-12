# Standalone graphical boot regression

Run against the actual native Arcade payload and standalone runtime:

```sh
python3 examples/arcade/baremetal/tests/boot_graphics.py --skip-payload-build
```

If the interactive BIOS and UEFI images are already packaged, use
`--skip-build`. `--firmware bios` or `--firmware uefi` selects one mode; the
default tests both. QEMU, OVMF, the native build dependencies and the boot-image
tools used by `../build.py` must be installed. QEMU runs the `max` x86_64 CPU
model with 2 GiB RAM. No installed guest OS is involved.

The test uses monitor stdin/stdout pipes and a serial log, so it does not
require network access, UNIX sockets, a host desktop or a graphical QEMU
window. It copies the BIOS disk before running it and creates isolated UEFI
storage/variables. Existing user profiles are not used by the guest tests.

It verifies:

- actual rendered views for F1 through F10, waiting for each selected button;
- PS/2 keyboard events, pause/resume and single-step in the action games and
  Reversi;
- real PS/2 mouse movement and clicking the F1 selector;
- four initialized board sessions, nonzero native Adam updates, changed model
  weights and a clean exit using Escape.

Opening chess and Go reflection can be expensive in QEMU TCG. The smoke checks
those views and pause controls; the native Arcade self-test covers their full
rules, gradients and resume behavior separately. `--timeout 900` increases the
per-firmware budget on slower emulated CPUs without changing game behavior.

Evidence is saved under `/tmp/mimir-arcade-boot-graphics/{bios,uefi}` by default:
serial and monitor logs, the final JSON report, and lossless PPM/PNG screenshots
of every game and the mouse selection. `--evidence-dir` changes this location.

## UEFI USB input without PS/2

Build the interactive UEFI image with the EFI64 runtime that keeps firmware
boot services available, then run:

```sh
python3 examples/arcade/baremetal/tests/test_uefi_usb.py \
  --build-dir build-arcade-baremetal \
  --evidence-dir build-arcade-baremetal/usb-input-evidence
```

The test disables the emulated PS/2 controller (`q35,i8042=off,usb=off`) and
attaches an xHCI controller, USB boot media, a USB keyboard, and a USB mouse.
It also tests a USB tablet with absolute coordinates and devices behind a USB
hub. No physical peripheral is attached to the guest.

A small freestanding ELF reads the real runtime platform syscalls and records
`INPUT_DIAG` events. QMP key-down/key-up commands verify held keys, simultaneous
Shift+S, function keys, arrows and the S/R/F/Tab/Space game controls. Mouse
checks cover movement, three buttons, press/release, bounds and click positions.
The tablet checks compare absolute pointer coordinates with the framebuffer
and exercise two buttons. Input can come from the descriptor-based HID path
or the firmware's Absolute Pointer protocol; a firmware protocol instance
alone does not demonstrate that a particular physical touchpad works.
The probe exits successfully only after receiving the complete expected input
sequence; firmware readiness alone does not pass the test.

A final boot uses the actual Arcade payload, captures its UI, selects Snake
with the USB keyboard and exits cleanly. The default minimum framebuffer is
1280 pixels wide. Automatic GOP selection prefers the active monitor's EDID
native mode, then the best supported RGB mode up to 2560×1600; the build's
`--video-mode` preference can override that choice. Logs, command lines,
JSON reports and PNG/PPM captures remain in the evidence directory.

`--probe-only` and `--ui-only` select one part. `--variants mouse tablet hub`
selects probe configurations, `--timeout` sets the per-boot budget, and
`--min-width` changes the minimum framebuffer width expected in this emulated
environment. These checks cover QEMU USB devices and firmware protocols;
physical laptop touchpads still require a test on the target firmware.

The probe is linked at 32 MiB like the bare-metal Arcade payload, avoiding
firmware-owned low memory. It reads `keyboard_layout` from `manifest.json` and
checks both A and M with the corresponding US or French AZERTY physical keys.
If neither the descriptor-based USB path nor the firmware's absolute-pointer
protocol supports the tablet, that case is reported as
`UEFI_USB_INPUT_UNSUPPORTED`, not as a successful input test. `--require-tablet`
makes the missing capability a test failure.

The bounded HID pointer descriptor/report parser also has a host-only check:

```sh
python3 examples/arcade/baremetal/tests/test_hid_pointer.py
```

It exercises the actual header used by the runtime with relative and absolute
reports, report IDs, non-byte-aligned fields, signed coordinate ranges and
malformed/truncated input. A separate freestanding compilation checks that the
parser does not require a hosted C++ runtime. It does not open USB devices.

## Internal and USB keyboards together

```sh
python3 examples/arcade/baremetal/tests/test_uefi_mixed_input.py \
  --build-dir build-arcade-baremetal \
  --evidence-dir build-arcade-baremetal/mixed-input-evidence
```

This boots with both an i8042 controller and a USB keyboard. Guest-only i8042
output-buffer commands inject internal keyboard scancodes while QMP supplies
USB reports. The test checks shared held keys in both release orders and
unplugs the USB keyboard while an internal key remains pressed. It requires
one press and one final release, followed by a clean internal-keyboard exit.
It never accesses physical host I/O ports or keyboards.

## CPU context across firmware polling

```sh
python3 examples/arcade/baremetal/tests/test_uefi_context.py \
  --build-dir build-arcade-baremetal \
  --evidence-dir build-arcade-baremetal/uefi-context-evidence --timeout 60
```

This packages `uefi_context_probe.S` as a freestanding ELF at 32 MiB and boots
the same xHCI machine with PS/2 disabled. Before each of 128 polls, the probe
waits 3 ms, exceeding the runtime's 2 ms firmware-poll limiter, then seeds
XMM0–15, YMM0–15, x87, MXCSR, FS/GS and the nonvolatile general registers.
The runner injects USB keyboard activity and requires all sentinels to survive,
`UEFI_CONTEXT_OK … loops=128 avx=1` and guest exit status zero. QEMU returns
one because `isa-debug-exit` encodes that successful guest status.

`--prepare-only` compiles and packages without starting QEMU. Serial/QMP logs,
the runtime/probe hashes and the JSON report remain in the evidence directory.
Only regular temporary images are used; no physical USB device is opened.

The current QEMU validation passed mouse, hub and tablet input with the French
AZERTY layout, the actual Arcade UI at 2560×1600 with a clean Escape exit,
the 128-poll context probe and all ten BIOS views. Physical touchpad support
still depends on the target firmware. Without a compatible IDE save volume,
Arcade runs with temporary RAM saves and displays that limitation in its UI;
an unknown disk remains protected against automatic initialization.
