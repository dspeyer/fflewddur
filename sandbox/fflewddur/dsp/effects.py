"""Placeholder effects.

Each effect is a pure function of (frames, channels) float32 audio and the
sample rate, returning a new array.  The document wraps the call in an undo
command, so nothing here needs to know about editing or the UI.

Most are deliberately parameterless; the ones that are not take keyword
arguments with usable defaults, so the caller can offer a dialog or not
bother.  The registry below is what the Modify menu is built from, so adding
an entry here adds a menu item.

Every effect returns the same number of frames it was given.  An echo would
rather ring on past the end, but growing the region would either overwrite
what follows or shift it in time, and neither is what "apply an effect to
this bit" means.  Select a little further than the sound to keep the tail.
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


#: Echo defaults: a delay you can hear as a distinct repeat rather than as a
#: room, and a ratio that dies away in a handful of them.
ECHO_SECONDS = 0.3
ECHO_RATIO = 0.4

#: Ratios at or above 1 never decay; stop short of that.
ECHO_MAX_RATIO = 0.95


def echo(
    samples: np.ndarray,
    samplerate: int,
    seconds: float = ECHO_SECONDS,
    ratio: float = ECHO_RATIO,
) -> np.ndarray:
    """Repeats at `seconds` apart, each `ratio` as loud as the one before.

    A feedback delay — each repeat feeds the next — so the repeats decay
    rather than there being exactly one.  The tail is cut off at the end of
    the region, as everything here is.
    """
    delay = int(round(max(seconds, 0.0) * samplerate))
    ratio = float(min(max(ratio, 0.0), ECHO_MAX_RATIO))
    if delay <= 0 or ratio <= 0.0 or samples.shape[0] <= delay:
        return samples.copy()

    out = samples.copy()
    # y[n] = x[n] + ratio * y[n - delay], a block at a time: everything in
    # one block depends only on the block before it.
    for start in range(delay, out.shape[0], delay):
        stop = min(start + delay, out.shape[0])
        out[start:stop] += np.float32(ratio) * out[start - delay : stop - delay]
    return out


def silence(samples: np.ndarray, samplerate: int) -> np.ndarray:
    return np.zeros_like(samples)


def remove_dc(samples: np.ndarray, samplerate: int) -> np.ndarray:
    if not samples.size:
        return samples
    return samples - samples.mean(axis=0, dtype=np.float32)


@dataclass(frozen=True)
class Effect:
    """One entry in the Modify menu."""

    id: str
    label: str
    fn: EffectFn
    #: Whether the caller should ask for parameters before applying.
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
    Effect("echo", "Echo", echo, has_settings=True),
    Effect("remove-dc", "Remove DC Offset", remove_dc),
    Effect("silence", "Silence", silence),
)

EFFECTS_BY_ID = {effect.id: effect for effect in EFFECTS}
