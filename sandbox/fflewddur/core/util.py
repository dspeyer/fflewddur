"""Small shared helpers."""

from __future__ import annotations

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
    """Format a frequency for a label: 440 Hz, 1.5 kHz."""
    if frequency >= 1000:
        return f"{frequency / 1000:g} kHz"
    return f"{round(frequency):g} Hz"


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
