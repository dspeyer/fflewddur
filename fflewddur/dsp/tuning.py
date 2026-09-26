"""How far a recording sits from equal temperament.

Every partial in a well-played note lands near *some* semitone, so the
question is not which note is being played but which way they all lean.  Peaks
are measured, each is asked how many cents it is from its nearest semitone,
and the answers are averaged — around a circle, because +49 cents and
-49 cents are neighbours, not opposites, and a straight mean of those two
would report 0 when the truth is a half tone either way.

The length of the averaged vector doubles as a confidence: partials that
agree point the same way and give a long one; noise cancels out.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.util import A4_HZ, A4_MIDI, as_float_frames

#: Analysis window in seconds; long enough to resolve a semitone low down.
WINDOW_SECONDS = 0.19

#: Only partials in here are asked: below, the bins are too coarse to place a
#: pitch; above, inharmonicity and noise outvote the notes.
LOW_HZ = 55.0
HIGH_HZ = 4000.0

#: A peak must reach this fraction of its frame's loudest to be counted.
PEAK_FLOOR = 0.06

#: Below this agreement the answer means nothing and should not be applied.
CONFIDENT = 0.35


class TuningEstimate:
    """Where the audio sits relative to A=440 equal temperament."""

    def __init__(self, cents: float, confidence: float, partials: int):
        #: How sharp (+) or flat (-) the recording is, within half a semitone.
        self.cents = float(cents)
        #: 0 to 1: how much the partials agreed with each other.
        self.confidence = float(confidence)
        self.partials = int(partials)

    @property
    def is_confident(self) -> bool:
        return self.confidence >= CONFIDENT and self.partials >= 8

    def __repr__(self) -> str:
        return (
            f"TuningEstimate({self.cents:+.1f} cents, "
            f"confidence {self.confidence:.2f}, {self.partials} partials)"
        )


def estimate_offset(
    samples: np.ndarray, samplerate: int, max_frames: int = 120
) -> TuningEstimate:
    """Measure the tuning of `samples`; see :class:`TuningEstimate`."""
    samples = as_float_frames(samples)
    if samples.shape[0] == 0 or samplerate <= 0:
        return TuningEstimate(0.0, 0.0, 0)

    mono = samples.mean(axis=1)
    size = 1 << max(8, int(math.log2(max(WINDOW_SECONDS * samplerate, 256))))
    if mono.shape[0] < size:
        return TuningEstimate(0.0, 0.0, 0)

    hop = size // 2
    count = 1 + (mono.shape[0] - size) // hop
    # A long selection is sampled rather than chewed through entirely.
    stride = max(1, count // max_frames)
    window = np.hanning(size)
    freqs, weights = [], []

    for index in range(0, count, stride):
        start = index * hop
        spectrum = np.abs(np.fft.rfft(mono[start : start + size] * window))
        found = _peaks(spectrum, samplerate, size)
        if found is not None:
            freqs.append(found[0])
            weights.append(found[1])

    if not freqs:
        return TuningEstimate(0.0, 0.0, 0)
    frequency = np.concatenate(freqs)
    weight = np.concatenate(weights)
    if frequency.size == 0:
        return TuningEstimate(0.0, 0.0, 0)

    # Cents from the nearest semitone, as an angle on a 100-cent circle.
    semitones = 12.0 * np.log2(frequency / A4_HZ) + A4_MIDI
    cents = 100.0 * (semitones - np.round(semitones))
    angle = cents * (2.0 * np.pi / 100.0)
    vector = np.sum(weight * np.exp(1j * angle)) / np.sum(weight)

    mean_cents = np.angle(vector) * (100.0 / (2.0 * np.pi))
    return TuningEstimate(mean_cents, abs(vector), frequency.size)


def _peaks(spectrum: np.ndarray, samplerate: int, size: int):
    """Interpolated frequencies and magnitudes of a frame's spectral peaks."""
    if spectrum.size < 3:
        return None
    interior = spectrum[1:-1]
    taller = (interior > spectrum[:-2]) & (interior > spectrum[2:])
    loud = interior > max(float(interior.max()) * PEAK_FLOOR, 1e-9)
    index = np.nonzero(taller & loud)[0] + 1
    if index.size == 0:
        return None

    # Parabolic interpolation: the true peak rarely sits on a bin centre, and
    # a whole bin is worth tens of cents down where the notes are.
    left, centre, right = spectrum[index - 1], spectrum[index], spectrum[index + 1]
    denominator = left - 2.0 * centre + right
    offset = np.where(denominator != 0, 0.5 * (left - right) / denominator, 0.0)
    frequency = (index + np.clip(offset, -0.5, 0.5)) * samplerate / size

    keep = (frequency >= LOW_HZ) & (frequency <= HIGH_HZ)
    if not keep.any():
        return None
    return frequency[keep], centre[keep]
