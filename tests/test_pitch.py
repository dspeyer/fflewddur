"""Transposition tests.  `pytest`, or `python3 tests/test_pitch.py`.

A pitch shift that is off by a bit is worse than none at all, so these
measure the result rather than trusting it: the dominant frequency out, the
length out, and what happens to silence.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.core.util import cents_off, nearest_note
from fflewddur.dsp.pitch import pitch_shift, ratio_for

RATE = 22050


def tone(frequency, seconds=1.5, rate=RATE, amplitude=0.6, channels=1):
    t = np.arange(int(seconds * rate)) / rate
    wave = (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    return np.repeat(wave[:, None], channels, axis=1)


def dominant(samples, rate=RATE, channel=0):
    """Strongest frequency in the middle of a buffer, by parabolic peak."""
    signal = samples[:, channel]
    middle = signal[len(signal) // 4 : -len(signal) // 4 or None]
    windowed = middle * np.hanning(len(middle))
    spectrum = np.abs(np.fft.rfft(windowed))
    peak = int(np.argmax(spectrum[1:])) + 1
    # Interpolate between bins so the answer is finer than the bin spacing.
    a, b, c = spectrum[peak - 1], spectrum[peak], spectrum[peak + 1]
    offset = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) else 0.0
    return (peak + offset) * rate / len(windowed)


def test_a_tone_comes_out_at_the_right_pitch():
    for semitones in (12, 7, 1, -1, -5, -12):
        out = pitch_shift(tone(440.0), RATE, semitones)
        want = 440.0 * ratio_for(semitones)
        got = dominant(out)
        error_cents = 1200 * np.log2(got / want)
        assert abs(error_cents) < 12, (
            f"{semitones:+} semitones: wanted {want:.1f} Hz, got {got:.1f} "
            f"({error_cents:+.1f} cents out)"
        )


def test_fractional_shifts_land_where_they_should():
    """Tuning corrections are fractions of a semitone, so they matter most."""
    for cents in (-40, -13, 7, 31):
        out = pitch_shift(tone(440.0), RATE, cents / 100.0)
        got = dominant(out)
        error = 1200 * np.log2(got / (440.0 * ratio_for(cents / 100.0)))
        assert abs(error) < 8, f"{cents:+} cents: off by {error:+.1f} cents"


def test_the_length_never_changes():
    for semitones in (-12, -3, 0, 3, 12):
        source = tone(300.0, seconds=2.0)
        out = pitch_shift(source, RATE, semitones)
        assert out.shape == source.shape, semitones
        assert out.dtype == np.float32


def test_a_shift_of_nothing_is_left_alone():
    source = tone(440.0)
    assert np.array_equal(pitch_shift(source, RATE, 0.0), source)
    # Below half a cent there is nothing to hear and plenty to smear.
    assert np.array_equal(pitch_shift(source, RATE, 0.001), source)


def test_channels_are_shifted_independently():
    stereo = np.concatenate([tone(220.0), tone(660.0)], axis=1)
    out = pitch_shift(stereo, RATE, 12)
    assert abs(1200 * np.log2(dominant(out, channel=0) / 440.0)) < 15
    assert abs(1200 * np.log2(dominant(out, channel=1) / 1320.0)) < 15


def test_silence_stays_silent():
    quiet = np.zeros((RATE, 2), np.float32)
    out = pitch_shift(quiet, RATE, 5)
    assert np.all(np.abs(out) < 1e-6)


def test_it_does_not_get_much_louder_or_quieter():
    source = tone(440.0, amplitude=0.5)
    for semitones in (-7, 4):
        out = pitch_shift(source, RATE, semitones)
        middle = slice(len(source) // 4, -len(source) // 4)
        before = float(np.sqrt(np.mean(source[middle] ** 2)))
        after = float(np.sqrt(np.mean(out[middle] ** 2)))
        assert 0.6 < after / before < 1.6, f"{semitones:+}: {after / before:.2f}x"


def test_tiny_and_empty_buffers_do_not_explode():
    for frames in (0, 1, 17, 500):
        out = pitch_shift(np.zeros((frames, 1), np.float32), RATE, 3)
        assert out.shape == (frames, 1)
    assert pitch_shift(np.zeros((0, 2), np.float32), RATE, -2).shape == (0, 2)


def test_a_chord_keeps_its_intervals():
    """Everything moves by the same ratio, so the chord stays a chord."""
    base = tone(220.0) + tone(220.0 * ratio_for(4)) + tone(220.0 * ratio_for(7))
    out = pitch_shift(base, RATE, 3)
    spectrum = np.abs(np.fft.rfft(out[:, 0] * np.hanning(len(out))))
    freqs = np.fft.rfftfreq(len(out), 1 / RATE)
    peaks = []
    for want in (220.0, 220.0 * ratio_for(4), 220.0 * ratio_for(7)):
        target = want * ratio_for(3)
        near = (freqs > target * 0.97) & (freqs < target * 1.03)
        peaks.append(freqs[near][np.argmax(spectrum[near])])
    assert abs(1200 * np.log2(peaks[1] / peaks[0]) - 400) < 30, "major third held"
    assert abs(1200 * np.log2(peaks[2] / peaks[0]) - 700) < 30, "fifth held"


def test_the_readout_agrees_about_where_it_landed():
    """A shifted A4 should read as the note it was shifted to."""
    out = pitch_shift(tone(440.0), RATE, 3)  # A4 + 3 semitones = C5
    got = dominant(out)
    assert nearest_note(got) == "C5", f"{got:.1f} Hz read as {nearest_note(got)}"
    assert abs(cents_off(got)) < 12


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok   {name}")
            except Exception as exc:
                failures += 1
                print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print("all passed" if not failures else f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
