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
    # Round before splitting it up: 59.98 s at one decimal has to become
    # 1:00.0, not 0:60.0, and the seconds field alone cannot carry it.
    seconds = round(abs(seconds), precision)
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

#: Semitone within the octave -> name.  A black note has two of them and
#: nothing here knows the key, which is the one thing that would settle which
#: to use — so it is the reader's choice, and every function that names a note
#: takes a `flats` flag.  Sharps are the default only because something has to
#: be.  The naturals are spelled the same either way, so anything naming only
#: those (`white_keys_between`, the frequency axis) never has to ask.
SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

#: Which of those are the naturals — the white keys of a keyboard.
WHITE_KEYS = frozenset((0, 2, 4, 5, 7, 9, 11))


def note_name(midi: int, flats: bool = False) -> str:
    """"A4" for MIDI 69, "A#4" for 70 — or "Bb4" for 70 with `flats`."""
    names = FLAT_NAMES if flats else SHARP_NAMES
    return f"{names[midi % 12]}{midi // 12 - 1}"


def nearest_note(frequency: float, flats: bool = False) -> str:
    """Name of the closest equal-tempered semitone, or "" for silence."""
    if frequency <= 0:
        return ""
    return note_name(round(12 * math.log2(frequency / A4_HZ)) + A4_MIDI, flats)


def cents_off(frequency: float) -> float:
    """How far above (+) or below (-) the nearest semitone, in cents.

    Always within half a semitone of it, so the result is in [-50, 50].
    """
    if frequency <= 0:
        return 0.0
    semitones = 12 * math.log2(frequency / A4_HZ)
    return 100.0 * (semitones - round(semitones))


def describe_pitch(frequency: float, flats: bool = False) -> str:
    """The nearest note and how far off it is: "A#4 +12¢"."""
    name = nearest_note(frequency, flats)
    if not name:
        return ""
    cents = int(round(cents_off(frequency)))
    # A real minus sign, to match the dashes the rest of the UI uses, and so
    # it cannot be read as a hyphen in the note name.
    return f"{name} {'+' if cents >= 0 else '−'}{abs(cents)}¢"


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


def format_shift(semitones: float) -> str:
    """A transposition as musicians count it: "+2 st 40¢", "−13¢"."""
    cents = int(round(semitones * 100))
    sign = "+" if cents >= 0 else "−"
    whole, rest = divmod(abs(cents), 100)
    if whole and rest:
        return f"{sign}{whole} st {rest}¢"
    if whole:
        return f"{sign}{whole} st"
    return f"{sign}{rest}¢"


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
