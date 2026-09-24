"""Placeholder effects.

Each effect is a pure function of (frames, channels) float32 audio and the
sample rate, returning a new array.  The document wraps the call in an undo
command, so nothing here needs to know about editing or the UI.

These are deliberately parameterless for now — real versions want a settings
dialog and a preview.  The registry below is what the Effects menu is built
from, so adding an entry here adds a menu item.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..core.util import db_to_linear

EffectFn = Callable[[np.ndarray, int], np.ndarray]


def gain(samples: np.ndarray, samplerate: int, db: float = 3.0) -> np.ndarray:
    return samples * np.float32(db_to_linear(db))


def normalize(samples: np.ndarray, samplerate: int, peak_db: float = -0.3) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 0.0:
        return samples
    return samples * np.float32(db_to_linear(peak_db) / peak)


def reverse(samples: np.ndarray, samplerate: int) -> np.ndarray:
    return samples[::-1].copy()


def invert(samples: np.ndarray, samplerate: int) -> np.ndarray:
    return -samples


def fade_in(samples: np.ndarray, samplerate: int) -> np.ndarray:
    ramp = np.linspace(0.0, 1.0, len(samples), dtype=np.float32)
    return samples * ramp[:, None]


def fade_out(samples: np.ndarray, samplerate: int) -> np.ndarray:
    ramp = np.linspace(1.0, 0.0, len(samples), dtype=np.float32)
    return samples * ramp[:, None]


def silence(samples: np.ndarray, samplerate: int) -> np.ndarray:
    return np.zeros_like(samples)


def remove_dc(samples: np.ndarray, samplerate: int) -> np.ndarray:
    if not samples.size:
        return samples
    return samples - samples.mean(axis=0, dtype=np.float32)


@dataclass(frozen=True)
class Effect:
    """One entry in the Effects menu."""

    id: str
    label: str
    fn: EffectFn
    #: Set once the effect grows parameters worth a dialog.
    has_settings: bool = False

    @property
    def action_name(self) -> str:
        return f"effect-{self.id}"


EFFECTS: tuple[Effect, ...] = (
    Effect("gain", "Gain +3 dB", gain),
    Effect("normalize", "Normalize", normalize),
    Effect("fade-in", "Fade In", fade_in),
    Effect("fade-out", "Fade Out", fade_out),
    Effect("reverse", "Reverse", reverse),
    Effect("invert", "Invert Phase", invert),
    Effect("remove-dc", "Remove DC Offset", remove_dc),
    Effect("silence", "Silence", silence),
)

EFFECTS_BY_ID = {effect.id: effect for effect in EFFECTS}
