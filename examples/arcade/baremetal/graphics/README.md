# Arcade software graphics

`include/SFML/Graphics.hpp` implements the SFML 3 operations used by the ten
Arcade views. It renders to a CPU RGBA surface and copies the result to the
framebuffer published by the standalone runtime. It does not use SFML, X11 or
OpenGL. Runtime input uses the common key-code and pointer-event interface;
the renderer does not depend on the physical keyboard or mouse transport.
The shared binary interface is in `include/arcade_platform_abi.hpp`.

The logical Arcade canvas remains 1280 × 820. Shapes and text are rasterized
directly at the framebuffer's native resolution using one proportional
coordinate transform; the finished image is never enlarged or shrunk with
nearest-neighbour sampling. Pointer coordinates use the exact inverse
transform, including letterbox margins. Captures contain the physical surface
resolution. On a framebuffer below 1280 × 820 the game necessarily occupies
fewer pixels; the bootloader should prefer the display's native mode.
The embedded font includes French accents, Unicode chess pieces and all
characters used by the Arcade source. `Font::openFromFile` accepts the existing
CLI font argument and selects this embedded font. Custom TrueType loading is
not implemented by this backend.

On Linux, unsupported platform syscalls return `ENOSYS`. The renderer then uses
an offscreen surface, so `--frames N --screenshot PATH.png` can validate the
actual game views without a desktop session. This fallback does not create a
host window or obtain host input. The bare-metal runtime supplies real input
and the display framebuffer. Screenshots are actual RGBA PNG files with a
self-contained stored-DEFLATE encoder.

Rebuild the embedded glyphs (the generator is a host tool, not a runtime
dependency):

```sh
c++ -std=c++17 -I/usr/include/freetype2 font/generate.cpp -lfreetype -o /tmp/arcade-font
/tmp/arcade-font /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf font/glyphs.hpp
npm run format:cpp -- examples/arcade/baremetal/graphics/font/glyphs.hpp
```

The generated glyph data is distributed under the font license in
`font/LICENSE.txt`. The generator fixes the source size at 48 pixels. Text is
drawn directly at its physical size with a box filter over grayscale glyph
coverage; a lazy summed-area cache keeps this filtering constant-time per
destination pixel. It preserves thin strokes and fractional positions without
magnifying a 16-pixel source bitmap. It embeds all Latin-1 glyphs plus
French ligatures, chess pieces and the punctuation used in the views.
