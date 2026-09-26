"""Transposing audio without changing how long it lasts.

Pitch and time are the same knob in a recording: play it faster and it goes
up.  To move one without the other, the signal is first stretched in time by
the ratio wanted — a phase vocoder, which resynthesises from an STFT while
advancing each bin's phase by its own measured frequency — and then resampled
back to the original length, which moves the pitch and undoes the stretch.

That costs some smearing on transients: a drum hit stretched and squeezed
again is a little softer than it was.  The alternative, plain resampling, is
pristine but changes the duration, which would break any alignment the file
already has.  `pitch_shift` is the only thing that knows which way it is
done, so swapping that trade is a local change.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..core.util import as_float_frames

#: Analysis window.  Long enough to resolve a bass note, short enough that a
#: note change inside one window is rare.
WINDOW = 2048

#: Windows overlap four to one, the usual compromise between phase coherence
#: and the cost of the transform.
OVERLAP = 4

#: Shifts smaller than this are not worth the artefacts.
NEGLIGIBLE_CENTS = 0.5

try:
    from scipy.signal import resample_poly as _resample_poly
except ImportError:  # pragma: no cover - depends on the environment
    _resample_poly = None


def ratio_for(semitones: float) -> float:
    """Frequency multiplier for a shift in semitones."""
    return 2.0 ** (semitones / 12.0)


def pitch_shift(samples: np.ndarray, samplerate: int, semitones: float) -> np.ndarray:
    """Transpose by `semitones`, keeping the length and the sample rate.

    Positive is up.  Fractional values are fine — 0.25 is a quarter tone, and
    tuning corrections are usually a fraction of one.
    """
    samples = as_float_frames(samples)
    if samples.shape[0] == 0 or abs(semitones) * 100.0 < NEGLIGIBLE_CENTS:
        return samples.copy()

    ratio = ratio_for(semitones)
    frames = samples.shape[0]
    out = np.zeros_like(samples)
    for channel in range(samples.shape[1]):
        stretched = _time_stretch(samples[:, channel], ratio)
        shifted = _resample(stretched, ratio)
        keep = min(frames, shifted.shape[0])
        out[:keep, channel] = shifted[:keep]
    return out


# ----------------------------------------------------------------------
# The pieces
# ----------------------------------------------------------------------


def _time_stretch(signal: np.ndarray, factor: float) -> np.ndarray:
    """Make `signal` `factor` times longer, at the same pitch."""
    if factor == 1.0 or signal.shape[0] < WINDOW:
        return signal.copy()

    hop = WINDOW // OVERLAP
    window = np.hanning(WINDOW + 1)[:-1].astype(np.float32)
    spectra = _stft(signal, window, hop)
    if spectra.shape[1] < 2:
        return signal.copy()

    # Where in the analysis to read each output frame from: closer together
    # than one frame means the output lasts longer.
    steps = np.arange(0, spectra.shape[1] - 1, 1.0 / factor)
    magnitudes = np.abs(spectra)
    phases = np.angle(spectra)

    # Phase a bin would advance by in one hop if it sat exactly on its centre
    # frequency; the rest of the advance is what the signal actually did.
    expected = 2.0 * np.pi * hop * np.arange(spectra.shape[0]) / WINDOW
    accumulated = phases[:, 0].copy()

    out_spectra = np.empty((spectra.shape[0], len(steps)), np.complex128)
    for index, position in enumerate(steps):
        left = int(np.floor(position))
        blend = position - left
        magnitude = (1.0 - blend) * magnitudes[:, left] + blend * magnitudes[:, left + 1]
        out_spectra[:, index] = magnitude * np.exp(1j * accumulated)

        advance = phases[:, left + 1] - phases[:, left] - expected
        # Into (-pi, pi]: the true advance is the one nearest what was expected.
        advance -= 2.0 * np.pi * np.round(advance / (2.0 * np.pi))
        accumulated += expected + advance

    return _istft(out_spectra, window, hop)


def _stft(signal: np.ndarray, window: np.ndarray, hop: int) -> np.ndarray:
    padded = np.concatenate(
        [np.zeros(WINDOW // 2, np.float32), signal, np.zeros(WINDOW, np.float32)]
    )
    count = 1 + (padded.shape[0] - WINDOW) // hop
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::hop][:count]
    return np.fft.rfft(frames * window, axis=1).T


def _istft(spectra: np.ndarray, window: np.ndarray, hop: int) -> np.ndarray:
    frames = np.fft.irfft(spectra.T, n=WINDOW, axis=1) * window
    length = (frames.shape[0] - 1) * hop + WINDOW
    out = np.zeros(length, np.float64)
    weight = np.zeros(length, np.float64)
    for index in range(frames.shape[0]):
        at = index * hop
        out[at : at + WINDOW] += frames[index]
        weight[at : at + WINDOW] += window**2
    # Where the windows overlap they sum to more than one; divide it back out.
    out /= np.maximum(weight, 1e-8)
    return out[WINDOW // 2 :].astype(np.float32)


def _resample(signal: np.ndarray, speed: float) -> np.ndarray:
    """Play `signal` `speed` times faster, which also raises it by `speed`."""
    if speed == 1.0 or signal.shape[0] < 2:
        return signal.copy()

    if _resample_poly is not None:
        # A rational approximation good to a fraction of a cent, and
        # resample_poly brings its own anti-aliasing filter.
        fraction = Fraction(1.0 / speed).limit_denominator(2000)
        resampled = _resample_poly(signal, fraction.numerator, fraction.denominator)
        return np.asarray(resampled, np.float32)

    # Without scipy: linear interpolation, which will alias a little on the
    # way up.  Better than refusing to transpose.
    positions = np.arange(0.0, signal.shape[0] - 1, speed)
    return np.interp(positions, np.arange(signal.shape[0]), signal).astype(np.float32)
