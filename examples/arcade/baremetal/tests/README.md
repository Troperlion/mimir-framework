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
