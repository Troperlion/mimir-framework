#!/usr/bin/env python3
"""Build the software renderer and check its actual RGBA PNG output."""
import binascii
import pathlib
import struct
import subprocess
import tempfile
import zlib

root = pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="mimir-software-graphics-") as temporary:
    temporary = pathlib.Path(temporary)
    binary = temporary / "software_graphics"
    screenshot = temporary / "render.png"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I" + str(root / "include"), str(root / "tests/software_graphics.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary), str(screenshot)], check=True)
    subprocess.run([str(binary), "--require-framebuffer"], check=True)
    png = screenshot.read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    position = 8
    compressed = bytearray()
    while position < len(png):
        length, = struct.unpack_from(">I", png, position)
        kind = png[position + 4:position + 8]
        payload = png[position + 8:position + 8 + length]
        checksum, = struct.unpack_from(">I", png, position + 8 + length)
        assert binascii.crc32(kind + payload) == checksum
        if kind == b"IHDR":
            width, height, depth, mode, _, _, _ = struct.unpack(">IIBBBBB", payload)
            assert (width, height, depth, mode) == (320, 200, 8, 6)
        if kind == b"IDAT":
            compressed += payload
        position += length + 12
    rgba = zlib.decompress(compressed)
    assert len(rgba) == 200 * (320 * 4 + 1)
    def pixel(x, y):
        offset = y * (320 * 4 + 1) + 1 + x * 4
        return tuple(rgba[offset:offset + 4])
    assert pixel(40, 20) == (50, 220, 180, 255)
    assert pixel(225, 45) == (230, 100, 80, 255)
    assert pixel(155, 40) == (90, 120, 240, 255)
    assert pixel(319, 199) == (12, 16, 24, 255)
    print("PNG_DECODE_OK checksums dimensions decoded_RGBA_pixels")
