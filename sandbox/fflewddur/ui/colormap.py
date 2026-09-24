"""The spectrogram colour ramp.

Intensity drives luminosity *and* hue together: black at silence, then a very
dark navy for the faintest audible detail, climbing through blue, indigo and
rose to salmon at full scale.  Luminance rises monotonically along the ramp, so
the image still reads correctly if you desaturate it or print it in grey; the
hue rotation just makes neighbouring levels easier to tell apart than
brightness alone would.
"""

from __future__ import annotations

import numpy as np

#: (position, colour) control points, interpolated in sRGB.
SPECTRUM_STOPS: tuple[tuple[float, str], ...] = (
    (0.00, "#000000"),  # silence
    (0.10, "#0a1038"),  # faint — dark blue
    (0.28, "#1a3e94"),  # blue
    (0.48, "#4b52bd"),  # indigo
    (0.66, "#8a5aa8"),  # purple
    (0.82, "#c96a86"),  # rose
    (1.00, "#fa8072"),  # salmon — full scale
)

LUT_SIZE = 256


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def build_lut(stops=SPECTRUM_STOPS, size: int = LUT_SIZE) -> np.ndarray:
    """(size, 3) uint8 lookup table, one row per intensity step."""
    positions = np.array([stop for stop, _ in stops], dtype=np.float64)
    colors = np.array([_hex_to_rgb(color) for _, color in stops], dtype=np.float64)
    t = np.linspace(0.0, 1.0, size)
    channels = [np.interp(t, positions, colors[:, i]) for i in range(3)]
    return np.clip(np.stack(channels, axis=1), 0, 255).astype(np.uint8)


SPECTRUM_LUT = build_lut()


def pack_lut(lut: np.ndarray) -> np.ndarray:
    """The same table as native-endian 32-bit words, ready for cairo.

    Cairo reads RGB24 as native-endian words, so 0xFFRRGGBB lands in memory as
    B, G, R, unused on a little-endian machine and as the reverse on a
    big-endian one — which is what cairo wants in both cases.  Packing the
    colour into one word turns the conversion into a single gather.
    """
    channels = lut.astype(np.uint32)
    return (
        np.uint32(0xFF000000)
        | (channels[:, 0] << 16)
        | (channels[:, 1] << 8)
        | channels[:, 2]
    )


SPECTRUM_LUT_PACKED = pack_lut(SPECTRUM_LUT)


def intensity_to_cairo_rgb24(
    intensity: np.ndarray, lut: np.ndarray = SPECTRUM_LUT_PACKED
) -> np.ndarray:
    """Map intensities to a buffer cairo can wrap as FORMAT_RGB24.

    Takes floats in [0, 1], or the bytes the spectrogram cache stores, which
    are already LUT indices and skip the quantising step.  This runs on every
    pixel of every redraw, so it is one gather and no per-channel passes.
    """
    if intensity.dtype == np.uint8 and len(lut) == 256:
        index = intensity
    else:
        index = np.clip(
            intensity * (len(lut) - 1) + 0.5, 0, len(lut) - 1
        ).astype(np.uint8)
    # A gather from a strided index is much slower than from a packed one.
    words = lut[np.ascontiguousarray(index)]
    return words.view(np.uint8).reshape(index.shape + (4,))
