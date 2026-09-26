"""Spectrogram analyzer tests.  `pytest`, or `python3 tests/test_spectrogram.py`."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.dsp.spectrogram import (
    DB_FLOOR,
    DecimationPyramid,
    SpectrogramAnalyzer,
    SpectrogramCache,
)

RATE = 44100


def approx(value, tolerance=1e-6):
    """Small stand-in for pytest.approx, so this file also runs standalone."""

    class _Approx:
        def __eq__(self, other):
            got, want = np.asarray(other, float), np.asarray(value, float)
            if got.shape != want.shape:
                return False
            return bool(
                np.all(np.abs(got - want) <= tolerance * np.maximum(1.0, np.abs(want)))
            )

        def __repr__(self):
            return f"approx({value})"

    return _Approx()


def tone(frequency, seconds=2.0, amplitude=1.0, rate=RATE, channels=1):
    t = np.arange(int(seconds * rate)) / rate
    wave = (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    return np.repeat(wave[:, None], channels, axis=1)


def analyze(samples, columns=64, rate=RATE):
    analyzer = SpectrogramAnalyzer(rate)
    pyramid = DecimationPyramid(samples)
    fpp = len(samples) / columns
    return analyzer, analyzer.analyze(pyramid, 0, 0, fpp, columns)


# ------------------------------------------------------------------ geometry


def test_rows_are_denser_inside_the_band_of_interest():
    analyzer = SpectrogramAnalyzer(RATE)
    scale = analyzer.scale
    low, high = analyzer.foi
    assert (low, high) == approx((125.0, 1000.0))

    def rows_per_octave(f0, f1):
        return (scale.row_of_frequency(f1) - scale.row_of_frequency(f0)) / np.log2(f1 / f0)

    assert rows_per_octave(low * 1.1, high / 1.1) == approx(96.0)  # 2x base
    assert rows_per_octave(30.0, 60.0) == approx(24.0)  # half, below
    assert rows_per_octave(2000.0, 4000.0) == approx(24.0)  # half, above

    assert analyzer.row_freqs[0] == analyzer.f_min
    assert analyzer.row_freqs[-1] <= RATE / 2
    assert np.all(np.diff(analyzer.row_freqs) > 0)
    # Three octaves at 96 plus about 7.1 at 24.
    assert 440 < analyzer.n_rows < 480


def test_row_edges_meet_between_rows():
    """Bands must tile the axis, including where the density changes."""
    scale = SpectrogramAnalyzer(RATE).scale
    assert len(scale.row_edges) == scale.n_rows + 1
    assert np.all(np.diff(scale.row_edges) > 0)
    # Each row sits inside its own band, and the bands touch.
    assert np.all(scale.row_edges[:-1] < scale.row_freqs)
    assert np.all(scale.row_freqs < scale.row_edges[1:])


def test_foi_can_be_moved_and_stays_sane():
    scale = SpectrogramAnalyzer(RATE).scale
    moved = scale.with_foi(2000.0, 8000.0)
    assert moved.foi == approx((2000.0, 8000.0))
    rows = (moved.row_of_frequency(6000.0) - moved.row_of_frequency(3000.0))
    assert rows == approx(96.0), "the new band got the dense rows"

    # Handles cannot cross, or sit on top of each other.
    squashed = scale.with_foi(1000.0, 100.0)
    assert squashed.foi[1] > squashed.foi[0]
    assert np.log2(squashed.foi[1] / squashed.foi[0]) == approx(0.25)

    # Nor escape the analysable range.
    clamped = scale.with_foi(0.001, 1e9)
    assert clamped.foi[0] >= scale.f_min
    assert clamped.foi[1] <= scale.f_max


def test_row_frequency_roundtrip():
    analyzer = SpectrogramAnalyzer(RATE)
    for frequency in (20.0, 55.0, 440.0, 1000.0, 15000.0):
        row = analyzer.row_of_frequency(frequency)
        assert abs(analyzer.frequency_of_row(row) - frequency) < 1e-6


# ------------------------------------------------------------------ analysis


def test_silence_is_zero():
    _, image = analyze(np.zeros((RATE, 1), np.float32))
    assert image.shape[1] == 64
    assert np.all(image == 0.0)


def test_tone_lands_on_the_right_row():
    # One per pyramid level, from sub-bass to the top octave.
    for frequency in (30.0, 60.0, 110.0, 440.0, 1000.0, 4186.0, 12000.0):
        analyzer, image = analyze(tone(frequency))
        peak_row = int(np.argmax(image[:, image.shape[1] // 2]))
        expected = analyzer.row_of_frequency(frequency)
        error_rows = abs(peak_row - expected)
        assert error_rows <= 2, (
            f"{frequency} Hz peaked at row {peak_row} "
            f"({analyzer.frequency_of_row(peak_row):.1f} Hz), expected "
            f"row {expected:.1f}; off by {error_rows:.1f} rows"
        )


def test_full_scale_tone_reads_near_0_dbfs():
    for frequency in (50.0, 440.0, 3000.0, 10000.0):
        _, image = analyze(tone(frequency, amplitude=1.0))
        peak = float(image.max())
        # 1.0 is 0 dBFS; allow Hann scalloping and decimator ripple.
        db = DB_FLOOR * (1.0 - peak)
        assert -4.0 < db <= 0.5, f"{frequency} Hz peaked at {db:.1f} dBFS"


def test_quiet_tone_reads_quiet():
    _, loud = analyze(tone(440.0, amplitude=1.0))
    _, quiet = analyze(tone(440.0, amplitude=0.001))  # -60 dBFS
    db_loud = DB_FLOOR * (1.0 - float(loud.max()))
    db_quiet = DB_FLOOR * (1.0 - float(quiet.max()))
    assert abs((db_loud - db_quiet) - 60.0) < 3.0, (db_loud, db_quiet)


def test_below_floor_is_black():
    _, image = analyze(tone(440.0, amplitude=1e-6))  # -120 dBFS, under the floor
    assert float(image.max()) == 0.0


def test_tone_is_narrow_in_frequency():
    """A pure tone must not smear across octaves — the point of the pyramid."""
    analyzer, image = analyze(tone(100.0))
    column = image[:, image.shape[1] // 2]
    loud_rows = np.nonzero(column > 0.85)[0]
    span_octaves = (loud_rows[-1] - loud_rows[0]) / analyzer.pixels_per_octave
    assert span_octaves < 0.25, f"100 Hz tone spread over {span_octaves:.2f} octaves"


def test_transient_survives_zoomed_out():
    """A click much narrower than a pixel column still has to show up."""
    samples = np.zeros((RATE * 10, 1), np.float32)
    samples[RATE * 5 : RATE * 5 + 64] = 1.0
    _, image = analyze(samples, columns=100)
    assert float(image.max()) > 0.5, "transient vanished between analysis frames"


def test_stereo_channels_are_independent():
    left = tone(440.0, channels=1)
    right = tone(3000.0, channels=1)
    samples = np.concatenate([left, right], axis=1)
    analyzer = SpectrogramAnalyzer(RATE)
    pyramid = DecimationPyramid(samples)
    fpp = len(samples) / 32
    image_l = analyzer.analyze(pyramid, 0, 0, fpp, 32)
    image_r = analyzer.analyze(pyramid, 1, 0, fpp, 32)
    row_l = int(np.argmax(image_l[:, 16]))
    row_r = int(np.argmax(image_r[:, 16]))
    assert abs(row_l - analyzer.row_of_frequency(440.0)) <= 2
    assert abs(row_r - analyzer.row_of_frequency(3000.0)) <= 2


def test_empty_and_degenerate_inputs():
    analyzer = SpectrogramAnalyzer(RATE)
    pyramid = DecimationPyramid(np.zeros((0, 1), np.float32))
    assert analyzer.analyze(pyramid, 0, 0, 100.0, 10).shape == (analyzer.n_rows, 10)
    assert analyzer.analyze(pyramid, 0, 0, 100.0, 0).shape == (analyzer.n_rows, 0)

    short = DecimationPyramid(np.ones((10, 1), np.float32))
    assert analyzer.analyze(short, 0, 0, 1.0, 5).shape == (analyzer.n_rows, 5)


def test_pyramid_halves_and_preserves_dc():
    samples = np.ones((10000, 2), np.float32) * 0.5
    pyramid = DecimationPyramid(samples)
    level, actual = pyramid.level(3)
    assert actual == 3
    assert level.shape[0] == 10000 // 8
    # Interior samples: unity DC gain, edges ramp up from the zero padding.
    assert np.allclose(level[10:-10], 0.5, atol=1e-5)


# --------------------------------------------------------------------- cache


def build_cache(samples, rate=RATE):
    analyzer = SpectrogramAnalyzer(rate)
    return analyzer, SpectrogramCache(analyzer, samples)


#: Within a window of either end the two paths place their windows
#: differently — the fixed cache grid cannot land exactly on the last sample —
#: so comparisons there are meaningless.  A quarter second covers the deepest
#: level's window at 44.1 kHz.
_EDGE_MARGIN = RATE // 4


def _interior(start, fpp, columns, n_frames):
    frames = start + np.arange(columns) * fpp
    return (frames >= _EDGE_MARGIN) & (frames < n_frames - _EDGE_MARGIN)


def test_cache_matches_direct_analysis_when_zoomed_in():
    """Below the cache's own hop, the stored columns are the ones wanted."""
    samples = tone(440.0, seconds=4.0) + tone(3000.0, seconds=4.0, amplitude=0.3)
    analyzer, cache = build_cache(samples)
    pyramid = DecimationPyramid(samples)
    columns = 200
    for fpp in (4.0, 40.0):
        for start in (1.5 * RATE, 2.5 * RATE):
            direct = analyzer.analyze(pyramid, 0, start, fpp, columns)
            cached = cache.columns(0, start, fpp, columns) / 255.0
            keep = _interior(start, fpp, columns, len(samples))
            assert keep.any(), "nothing left to compare"
            worst = np.abs(cached[:, keep] - direct[:, keep]).max()
            assert worst <= 0.01, f"fpp={fpp} start={start}: off by {worst:.3f}"


def test_cache_never_dims_a_zoomed_out_view():
    """Reducing stored columns must not lose energy that sampling would find.

    It is allowed — and expected — to find *more*: the direct path takes one
    window per pixel and misses whatever falls between, while the cache holds
    every window and keeps the loudest.

    The claim is about content, so it is checked where there is content: down
    in the leakage floor a couple of dB either way is just where the window
    happened to land.
    """
    samples = tone(440.0, seconds=4.0) + tone(3000.0, seconds=4.0, amplitude=0.3)
    analyzer, cache = build_cache(samples)
    pyramid = DecimationPyramid(samples)
    columns = 200
    brighter_anywhere = 0.0
    for fpp in (400.0, 882.0):
        for start in (0.0, 1.5 * RATE):
            direct = analyzer.analyze(pyramid, 0, start, fpp, columns)
            cached = cache.columns(0, start, fpp, columns) / 255.0
            keep = _interior(start, fpp, columns, len(samples))
            difference = cached[:, keep] - direct[:, keep]
            content = direct[:, keep] > 0.3
            deficit = difference[content].min()
            assert deficit >= -0.02, f"fpp={fpp} start={start}: dimmer by {-deficit:.3f}"
            brighter_anywhere = max(brighter_anywhere, difference.max())
    assert brighter_anywhere > 0.1, "cache found no energy the sampled path missed"


def test_cache_peaks_on_the_right_row():
    for frequency in (30.0, 110.0, 440.0, 4186.0, 12000.0):
        analyzer, cache = build_cache(tone(frequency))
        image = cache.columns(0, 0.0, RATE / 32.0, 64)
        peak_row = int(np.argmax(image[:, 32]))
        assert abs(peak_row - analyzer.row_of_frequency(frequency)) <= 2, frequency


def test_cache_keeps_transients_when_zoomed_out():
    samples = np.zeros((RATE * 10, 1), np.float32)
    samples[RATE * 5 : RATE * 5 + 64] = 1.0
    _, cache = build_cache(samples)
    image = cache.columns(0, 0.0, len(samples) / 100.0, 100)
    assert int(image.max()) > 127, "transient vanished between stored columns"


def test_cache_is_black_past_the_ends():
    _, cache = build_cache(tone(440.0, seconds=1.0))
    # A screenful twice as wide as the one-second file, starting before it.
    image = cache.columns(0, -RATE, RATE / 50.0, 100)
    assert np.all(image[:, :50] == 0), "audio drawn before the file starts"
    assert np.any(image[:, 50:] > 0), "the file itself went missing"
    past_end = cache.columns(0, RATE * 2, 100.0, 40)
    assert np.all(past_end == 0), "audio drawn past the end of the file"


def test_cache_stereo_channels_are_independent():
    samples = np.concatenate([tone(440.0), tone(3000.0)], axis=1)
    analyzer, cache = build_cache(samples)
    left = cache.columns(0, 0.0, RATE / 16.0, 32)
    right = cache.columns(1, 0.0, RATE / 16.0, 32)
    assert abs(int(np.argmax(left[:, 16])) - analyzer.row_of_frequency(440.0)) <= 2
    assert abs(int(np.argmax(right[:, 16])) - analyzer.row_of_frequency(3000.0)) <= 2


def test_cache_survives_degenerate_input():
    analyzer = SpectrogramAnalyzer(RATE)
    for samples in (np.zeros((0, 1), np.float32), np.ones((10, 1), np.float32)):
        cache = SpectrogramCache(analyzer, samples)
        assert cache.columns(0, 0.0, 100.0, 10).shape == (analyzer.n_rows, 10)
        assert cache.columns(0, 0.0, 100.0, 0).shape == (analyzer.n_rows, 0)


def test_cache_build_can_be_cancelled():
    calls = []
    analyzer = SpectrogramAnalyzer(RATE)
    cache = SpectrogramCache(
        analyzer,
        tone(440.0, seconds=2.0),
        progress=calls.append,
        cancelled=lambda: len(calls) >= 1,  # stop after the first band
    )
    assert not cache.complete
    assert calls, "progress was never reported"


def test_cache_coarsens_rather_than_growing_without_bound():
    """A file too long to cache at full resolution still gets cached."""
    analyzer = SpectrogramAnalyzer(RATE)
    samples = np.zeros((RATE * 30, 2), np.float32)
    small = SpectrogramCache(analyzer, samples)
    assert small.hop_scale == 1

    import fflewddur.dsp.spectrogram as mod

    original = mod.MAX_CACHE_BYTES
    mod.MAX_CACHE_BYTES = 200_000  # pretend the file is ~100x longer
    try:
        squeezed = SpectrogramCache(analyzer, samples)
    finally:
        mod.MAX_CACHE_BYTES = original
    assert squeezed.hop_scale > 1
    assert squeezed.nbytes <= 200_000
    assert squeezed.columns(0, 0.0, 1000.0, 50).shape == (analyzer.n_rows, 50)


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
