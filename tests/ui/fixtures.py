"""Material for the UI driver to work on.

Generated rather than committed: a sweep and a matching MIDI are a few lines
of arithmetic, and the audio is a megabyte.  Both are deterministic, so a
screenshot taken today can be compared with one from last month.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 44100
SECONDS = 6.0

#: The sweep's ends.  On a log frequency axis it draws a straight line, which
#: is the quickest way to see whether the spectrogram is right at a glance.
SWEEP_LOW = 50.0
SWEEP_HIGH = 10000.0

#: Steady tones in the right channel, an octave apart, plus a click a second.
TONES = (220.0, 440.0, 880.0)


def write_sample_wav(path: Path) -> Path:
    """Stereo: a sweep on the left, steady tones and clicks on the right."""
    t = np.arange(int(RATE * SECONDS)) / RATE

    rate_of_climb = math.log(SWEEP_HIGH / SWEEP_LOW) / SECONDS
    sweep = np.sin(
        2 * np.pi * SWEEP_LOW * (np.exp(rate_of_climb * t) - 1) / rate_of_climb
    ) * 0.7

    right = sum(np.sin(2 * np.pi * f * t) for f in TONES) * 0.22
    clicks = np.zeros_like(t)
    clicks[::RATE] = 0.9

    stereo = np.stack([sweep, right + clicks], axis=1).astype(np.float32)
    sf.write(str(path), stereo, RATE, subtype="PCM_16")
    return path


# ---------------------------------------------------------------- MIDI


def _variable_length(value: int) -> bytes:
    out = bytearray([value & 0x7F])
    value >>= 7
    while value:
        out.insert(0, 0x80 | (value & 0x7F))
        value >>= 7
    return bytes(out)


def _track(events) -> bytes:
    body = b"".join(_variable_length(delta) + raw for delta, raw in events)
    body += _variable_length(0) + b"\xff\x2f\x00"  # end of track
    return b"MTrk" + struct.pack(">I", len(body)) + body


def _midi_file(tracks, division: int = 480) -> bytes:
    header = struct.pack(">HHh", 1, len(tracks), division)
    return b"MThd" + struct.pack(">I", len(header)) + header + b"".join(tracks)


def _hz_to_midi(hz: float) -> int:
    return max(0, min(127, int(round(69 + 12 * math.log2(hz / 440.0)))))


def write_sample_mid(path: Path, division: int = 480) -> Path:
    """Notes tracking the sweep, plus the right channel's steady tones."""
    per_second = 2 * division  # 480 ticks a quarter note at 120 bpm
    events, last = [], 0
    for index in range(24):
        start, end = index * 0.25, (index + 1) * 0.25
        hz = SWEEP_LOW * (SWEEP_HIGH / SWEEP_LOW) ** (start / SECONDS)
        number = _hz_to_midi(hz)
        at, until = int(start * per_second), int(end * per_second)
        events.append((at - last, bytes([0x90, number, 100])))
        events.append((until - at, bytes([0x80, number, 0x40])))
        last = until

    held = [(0, bytes([0x91, _hz_to_midi(hz), 80])) for hz in TONES]
    held.append((int(SECONDS * per_second), bytes([0x81, _hz_to_midi(TONES[0]), 0x40])))
    held += [(0, bytes([0x81, _hz_to_midi(hz), 0x40])) for hz in TONES[1:]]

    path.write_bytes(_midi_file([_track(events), _track(held)], division))
    return path


def ensure(directory: Path) -> tuple[Path, Path]:
    """Make both files in `directory` if they are not there already."""
    directory.mkdir(parents=True, exist_ok=True)
    wav, mid = directory / "sample.wav", directory / "sample.mid"
    if not wav.exists():
        write_sample_wav(wav)
    if not mid.exists():
        write_sample_mid(mid)
    return wav, mid


if __name__ == "__main__":
    import sys

    where = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    for made in ensure(where):
        print(made)
