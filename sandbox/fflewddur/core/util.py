"""Small shared helpers."""

from __future__ import annotations

import math

import numpy as np


def format_time(frames: int, samplerate: int, precision: int = 3) -> str:
    """Format a frame position as h:mm:ss.mmm (hours omitted when zero)."""
    if samplerate <= 0:
        return "--"
    seconds = frames / samplerate
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    # Two integer digits, plus the point and the fraction when asked for one.
    width = 2 if precision == 0 else 3 + precision
    if hours:
        return f"{sign}{int(hours)}:{int(minutes):02d}:{secs:0{width}.{precision}f}"
    return f"{sign}{int(minutes)}:{secs:0{width}.{precision}f}"


def format_hz(frequency: float) -> str:
    """Format a frequency for a label: 440 Hz, 1.5 kHz, 3.36 kHz."""
    if frequency >= 1000:
        # Three significant figures: a dragged handle lands on values like
        # 3363.59, and the label has a few pixels to live in.
        return f"{float(f'{frequency / 1000:.3g}'):g} kHz"
    return f"{round(frequency):g} Hz"


#: Equal temperament, A4 = 440 Hz = MIDI 69.  C4 (middle C) is MIDI 60, which
#: is the octave numbering the labels use.
A4_HZ = 440.0
A4_MIDI = 69

#: Semitone within the octave -> name, for the seven naturals only.
WHITE_KEYS = {0: "C", 2: "D", 4: "E", 5: "F", 7: "G", 9: "A", 11: "B"}


def note_name(midi: int) -> str:
    """"A4" for MIDI 69.  Only meaningful for a white key."""
    return f"{WHITE_KEYS[midi % 12]}{midi // 12 - 1}"


def white_keys_between(low: float, high: float) -> list[tuple[float, str]]:
    """(frequency, name) for every natural note in [low, high], ascending."""
    if low <= 0 or high < low:
        return []
    first = int(math.floor(12 * math.log2(low / A4_HZ))) + A4_MIDI
    last = int(math.ceil(12 * math.log2(high / A4_HZ))) + A4_MIDI
    notes = []
    for midi in range(max(first, 0), last + 1):
        if midi % 12 not in WHITE_KEYS:
            continue
        frequency = A4_HZ * 2.0 ** ((midi - A4_MIDI) / 12.0)
        if low <= frequency <= high:
            notes.append((frequency, note_name(midi)))
    return notes


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def linear_to_db(linear: float, floor_db: float = -120.0) -> float:
    if linear <= 0:
        return floor_db
    return max(floor_db, float(20.0 * np.log10(linear)))


def clamp(value, low, high):
    return max(low, min(high, value))


def as_float_frames(samples: np.ndarray) -> np.ndarray:
    """Coerce an array into the canonical (frames, channels) float32 layout."""
    array = np.asarray(samples, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    elif array.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D audio, got shape {array.shape}")
    return np.ascontiguousarray(array)
