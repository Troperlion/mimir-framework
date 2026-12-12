#!/usr/bin/env python3
"""Compile the supplied SVG into portable RGBA data, without runtime tools.

Only the build uses rsvg-convert. PNG decoding uses the Python standard library;
the generated fallback header also supports builds without an SVG renderer.
"""
import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import zlib


def decode_png(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("renderer did not produce PNG")
    offset, compressed = 8, bytearray()
    width = height = channels = 0
    while offset < len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        kind = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + length]
        if kind == b"IHDR":
            width, height, bits, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", body)
            if bits != 8 or color not in (2, 6) or compression or filtering or interlace:
                raise ValueError("expected a noninterlaced 8-bit RGB/RGBA PNG")
            channels = 4 if color == 6 else 3
        elif kind == b"IDAT":
            compressed.extend(body)
        elif kind == b"IEND":
            break
        offset += length + 12
    raw = zlib.decompress(compressed)
    stride = width * channels
    if not width or not height or len(raw) != (stride + 1) * height:
        raise ValueError("invalid PNG dimensions/data")
    pixels, previous = bytearray(), bytearray(stride)
    for row_index in range(height):
        begin = row_index * (stride + 1)
        kind = raw[begin]
        row = bytearray(raw[begin + 1:begin + 1 + stride])
        for index in range(stride):
            left = row[index - channels] if index >= channels else 0
            above = previous[index]
            upper_left = previous[index - channels] if index >= channels else 0
            if kind == 0:
                predictor = 0
            elif kind == 1:
                predictor = left
            elif kind == 2:
                predictor = above
            elif kind == 3:
                predictor = (left + above) // 2
            elif kind == 4:
                value = left + above - upper_left
                distances = (abs(value - left), abs(value - above), abs(value - upper_left))
                predictor = (left, above, upper_left)[distances.index(min(distances))]
            else:
                raise ValueError("invalid PNG filter")
            row[index] = (row[index] + predictor) & 255
        previous = row
        if channels == 4:
            pixels.extend(row)
        else:
            for index in range(0, stride, 3):
                pixels.extend(row[index:index + 3] + b"\xff")
    return width, height, pixels


def render(renderer, source, size):
    png = subprocess.run([renderer, "--width", str(size), "--height", str(size), str(source)],
                         check=True, stdout=subprocess.PIPE).stdout
    width, height, pixels = decode_png(png)
    if (width, height) != (size, size):
        raise ValueError("renderer returned unexpected dimensions")
    return pixels


def runs(pixels):
    result = []
    for index in range(0, len(pixels), 4):
        rgba = int.from_bytes(pixels[index:index + 4], "big")
        if result and result[-1][1] == rgba:
            result[-1][0] += 1
        else:
            result.append([1, rgba])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--renderer", default="rsvg-convert")
    args = parser.parse_args()
    icon = render(args.renderer, args.svg, 256)
    terminal = render(args.renderer, args.svg, 12)
    digest = hashlib.sha256(args.svg.read_bytes()).hexdigest()
    lines = ["// Generated from assets/viz/mimir.svg by generate_viz_brand.py; do not edit.",
             "#pragma once", "#include <cstdint>", "namespace Mimir::Viz::BrandData {",
             f'inline constexpr const char* sourceHash = "{digest}";',
             "inline constexpr unsigned width = 256, height = 256;",
             "// Pairs of pixel count and unpremultiplied 0xRRGGBBAA.",
             "inline constexpr std::uint32_t runs[] = {"]
    encoded = runs(icon)
    for index in range(0, len(encoded), 4):
        lines.append("    " + " ".join(f"{count}u, 0x{rgba:08x}u," for count, rgba in encoded[index:index + 4]))
    lines.extend(["};", "inline constexpr unsigned terminalWidth = 12, terminalHeight = 12;",
                  "inline constexpr unsigned char terminalPixels[] = {"])
    for index in range(0, len(terminal), 24):
        lines.append("    " + ", ".join(str(value) for value in terminal[index:index + 24]) + ",")
    lines.extend(["};", "}", ""])
    output = "\n".join(lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists() or args.output.read_text() != output:
        args.output.write_text(output)


if __name__ == "__main__":
    main()
