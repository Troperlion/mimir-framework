#!/usr/bin/env python3
"""Verify the shared iCESugar-Pro GPIO map and its generated LPF constraints."""
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[3]
MAP = ROOT / "src/runtimes/fpga/FpgaGpioPinMap.def"
RUNTIME = ROOT / "fpga/icesugar-pro/mimir_runtime"
ENTRY = re.compile(r'^MIMIR_FPGA_GPIO_PIN\("(P[2-6])", "([A-T][0-9]{1,2})"\)$')


pins = []
for line in MAP.read_text().splitlines():
    match = ENTRY.fullmatch(line)
    assert match, f"invalid pin map row: {line}"
    pins.append(match.groups())

assert len(pins) == 98
assert len(set(pins)) == len(pins)
assert len({site for _, site in pins}) == len(pins)
assert {connector for connector, _ in pins} == {"P2", "P3", "P4", "P5", "P6"}
assert pins[0] == ("P2", "F2")
assert pins[-1] == ("P6", "F13")

with tempfile.TemporaryDirectory(prefix="mimir-fpga-gpio-map-") as tmp:
    output = Path(tmp) / "runtime.lpf"
    subprocess.run(
        [
            "python3",
            str(RUNTIME / "generate_gpio_pinmap.py"),
            "--map",
            str(MAP),
            "--base-lpf",
            str(RUNTIME / "icesugar_pro.lpf"),
            "--output",
            str(output),
        ],
        check=True,
    )
    constraints = output.read_text().splitlines()
    gpio_locates = [line for line in constraints if line.startswith('LOCATE COMP "gpio[')]
    gpio_iobufs = [line for line in constraints if line.startswith('IOBUF PORT "gpio[')]
    assert len(gpio_locates) == len(pins)
    assert len(gpio_iobufs) == len(pins)
    for index, (_, site) in enumerate(pins):
        assert gpio_locates[index] == f'LOCATE COMP "gpio[{index}]" SITE "{site}";'
        assert gpio_iobufs[index] == (
            f'IOBUF PORT "gpio[{index}]" IO_TYPE=LVCMOS33 DRIVE=4;'
        )

print("FPGA_GPIO_PINMAP_OK: 98 official signal pads, no power/NC pins")
