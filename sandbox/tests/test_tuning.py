"""Tuning estimation tests.  `pytest`, or `python3 tests/test_tuning.py`.

The estimate drives a transposition, so a wrong answer detunes a recording
that was fine.  These check the sign and size on material where the truth is
known, and that unmusical input is reported as unreliable rather than acted
on.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.dsp.pitch import pitch_shift, ratio_for
from fflewddur.dsp.tuning import estimate_offset

RATE = 22050


def tone(frequency, seconds=2.0, amplitude=0.5, rate=RATE, harmonics=1):
    t = np.arange(int(seconds * rate)) / rate
    wave = np.zeros_like(t)
    for n in range(1, harmonics + 1):
        wave += (amplitude / n) * np.sin(2 * np.pi * frequency * n * t)
    return wave.astype(np.float32)[:, None]


def detuned(cents, **kwargs):
    """An A major triad, the whole thing `cents` away from concert pitch."""
    shift = 2.0 ** (cents / 1200.0)
    return sum(
        tone(440.0 * ratio_for(step) * shift, harmonics=3, **kwargs)
        for step in (0, 4, 7)
    )


def test_music_in_tune_reads_as_in_tune():
    estimate = estimate_offset(detuned(0), RATE)
    assert estimate.is_confident, estimate
    assert abs(estimate.cents) < 3, estimate


def test_a_flat_recording_reads_flat():
    for cents in (-40, -25, -8):
        estimate = estimate_offset(detuned(cents), RATE)
        assert estimate.is_confident, estimate
        assert abs(estimate.cents - cents) < 5, f"wanted {cents}, got {estimate}"


def test_a_sharp_recording_reads_sharp():
    for cents in (6, 22, 43):
        estimate = estimate_offset(detuned(cents), RATE)
        assert estimate.is_confident, estimate
        assert abs(estimate.cents - cents) < 5, f"wanted {cents}, got {estimate}"


def test_the_answer_wraps_the_short_way_round():
    """+49 and -49 cents are neighbours; a plain mean of them would say 0."""
    estimate = estimate_offset(detuned(48), RATE)
    assert estimate.cents > 40, f"should read sharp, not flat: {estimate}"
    estimate = estimate_offset(detuned(-48), RATE)
    assert estimate.cents < -40, f"should read flat, not sharp: {estimate}"


def test_correcting_by_the_estimate_puts_it_in_tune():
    """The whole point: measure, transpose by minus that, measure again."""
    for cents in (-33, 17):
        audio = detuned(cents)
        first = estimate_offset(audio, RATE)
        fixed = pitch_shift(audio, RATE, -first.cents / 100.0)
        after = estimate_offset(fixed, RATE)
        assert abs(after.cents) < 5, (
            f"started {cents:+} cents out, measured {first.cents:+.1f}, "
            f"left {after.cents:+.1f}"
        )


def test_noise_is_not_confidently_anything():
    noise = np.random.default_rng(0).standard_normal((RATE * 2, 1)).astype(np.float32)
    assert not estimate_offset(noise * 0.2, RATE).is_confident


def test_silence_says_nothing():
    estimate = estimate_offset(np.zeros((RATE, 1), np.float32), RATE)
    assert not estimate.is_confident
    assert estimate.cents == 0.0 or abs(estimate.cents) < 50


def test_too_short_to_judge():
    for frames in (0, 1, 100):
        estimate = estimate_offset(np.zeros((frames, 1), np.float32), RATE)
        assert not estimate.is_confident
        assert estimate.partials == 0


def test_stereo_is_taken_together():
    left = tone(440.0 * 2 ** (0.20), harmonics=3)  # 20 cents is 2**(20/1200)
    stereo = np.concatenate([detuned(20), detuned(20)], axis=1)
    assert abs(estimate_offset(stereo, RATE).cents - 20) < 5
    assert left.shape[1] == 1


def test_the_estimate_prints_usefully():
    text = repr(estimate_offset(detuned(-20), RATE))
    assert "cents" in text and "confidence" in text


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
