"""File loading and saving, via libsndfile (the `soundfile` package)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf

from .util import as_float_frames

#: Extensions offered in the open/save dialogs, most common first.
AUDIO_EXTENSIONS = (
    ".wav",
    ".flac",
    ".aiff",
    ".aif",
    ".ogg",
    ".opus",
    ".mp3",
    ".w64",
    ".caf",
    ".au",
)

#: Default libsndfile subtype per container, used when saving a new file.
DEFAULT_SUBTYPES = {
    ".wav": "PCM_24",
    ".w64": "PCM_24",
    ".aiff": "PCM_24",
    ".aif": "PCM_24",
    ".flac": "PCM_24",
    ".caf": "PCM_24",
    ".au": "PCM_16",
}


class AudioIOError(Exception):
    """Raised for anything the user needs to be told about a file."""


def load(path: os.PathLike | str) -> tuple[np.ndarray, int, str]:
    """Read a file into (frames, channels) float32.

    Returns the samples, the sample rate, and the libsndfile subtype so a
    later save can round-trip the bit depth.
    """
    path = Path(path)
    try:
        samples, samplerate = sf.read(str(path), dtype="float32", always_2d=True)
        with sf.SoundFile(str(path)) as handle:
            subtype = handle.subtype
    except Exception as exc:  # soundfile raises several unrelated types
        raise AudioIOError(f"Could not open {path.name}: {exc}") from exc
    return as_float_frames(samples), int(samplerate), subtype


def save(
    path: os.PathLike | str,
    samples: np.ndarray,
    samplerate: int,
    subtype: str | None = None,
) -> None:
    """Write (frames, channels) audio to `path`."""
    path = Path(path)
    samples = as_float_frames(samples)
    suffix = path.suffix.lower()
    if subtype is None:
        subtype = DEFAULT_SUBTYPES.get(suffix)
    if subtype is not None and not _subtype_is_valid(suffix, subtype):
        subtype = None  # let libsndfile choose the container default
    try:
        sf.write(str(path), samples, int(samplerate), subtype=subtype)
    except Exception as exc:
        raise AudioIOError(f"Could not save {path.name}: {exc}") from exc


def _subtype_is_valid(suffix: str, subtype: str) -> bool:
    fmt = suffix.lstrip(".").upper()
    if fmt == "AIF":
        fmt = "AIFF"
    try:
        return sf.check_format(fmt, subtype)
    except Exception:
        return False
