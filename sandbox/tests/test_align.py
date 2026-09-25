"""Auto-snap tests.  `pytest`, or `python3 tests/test_align.py`.

These build real audio and a real analysis cache, shift a matching overlay by
a known amount, and check the search puts it back.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.core.midi import MidiOverlay
from fflewddur.core.util import A4_HZ, A4_MIDI
from fflewddur.dsp.align import STEP_SECONDS, best_offset
from fflewddur.dsp.spectrogram import SpectrogramAnalyzer, SpectrogramCache

RATE = 22050  # plenty for these pitches, and quick to analyse


def midi_hz(number):
    return A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)


def performance(notes, seconds=6.0, rate=RATE, amplitude=0.5):
    """Audio holding exactly `notes`: (start, end, midi number)."""
    samples = np.zeros((int(seconds * rate), 1), np.float32)
    time = np.arange(len(samples)) / rate
    for start, end, number in notes:
        span = (time >= start) & (time < end)
        samples[span, 0] += amplitude * np.sin(
            2 * np.pi * midi_hz(number) * time[span]
        )
    return samples


def analysed(samples, rate=RATE):
    analyzer = SpectrogramAnalyzer(rate)
    return SpectrogramCache(analyzer, samples)


#: A little tune in the band of interest, where the rows are dense.
TUNE = [
    (0.5, 1.0, 60),
    (1.2, 1.7, 64),
    (2.0, 2.6, 67),
    (3.0, 3.4, 72),
    (3.8, 4.5, 65),
]


def snap(shift, selection=(0.4, 5.0), limit=0.5, played=None, written=None):
    """Play TUNE, hand the overlay a version shifted by `shift`, and search."""
    played = TUNE if played is None else played
    written = TUNE if written is None else written
    samples = performance(played)
    cache = analysed(samples)
    notes = np.array([(s - shift, e - shift, n) for s, e, n in written])
    overlay = MidiOverlay(notes)
    return best_offset(
        cache,
        overlay,
        RATE,
        int(selection[0] * RATE),
        int(selection[1] * RATE),
        0.0,
        limit,
    )


def test_a_late_overlay_is_pulled_back():
    for shift in (0.1, 0.25, -0.2, -0.35):
        found = snap(shift)
        assert found is not None
        assert abs(found.offset - shift) <= STEP_SECONDS * 1.5, (
            f"overlay was {shift:+.2f} s out; search said {found.offset:+.2f}"
        )


def test_an_aligned_overlay_is_left_alone():
    found = snap(0.0)
    assert abs(found.offset) <= STEP_SECONDS, found.offset
    assert not found.improved or abs(found.offset) <= STEP_SECONDS


def test_the_search_will_not_move_further_than_it_is_allowed():
    """A whole beat out, with only a quarter note of rope."""
    found = snap(1.5, limit=0.5)
    assert abs(found.offset) <= 0.5 + 1e-9, f"moved {found.offset:+.3f} s"


def test_only_the_selection_is_looked_at():
    """Notes outside the selection must not vote.

    The audio plays the tune twice: once in time with the written notes, and
    once a long way out.  Selecting only the second copy should find the
    second copy's offset.
    """
    late = [(s + 3.0, e + 3.0, n) for s, e, n in TUNE[:3]]
    early = [(s, e, n) for s, e, n in TUNE[:3]]
    # Room to spare at both ends: a selection edge cutting through a note
    # biases the fit, because these pitches are analysed with a window most
    # of a second wide.
    samples = performance(
        early + [(s + 0.3, e + 0.3, n) for s, e, n in late], seconds=7.0
    )
    cache = analysed(samples)
    overlay = MidiOverlay(np.array(early + late, dtype=float))

    # Over the first copy: already aligned.
    first = best_offset(cache, overlay, RATE, int(0.2 * RATE), int(2.9 * RATE), 0.0, 0.5)
    assert abs(first.offset) <= STEP_SECONDS * 1.5, first.offset

    # Over the second: out by 0.3 s.
    second = best_offset(
        cache, overlay, RATE, int(3.2 * RATE), int(6.4 * RATE), 0.0, 0.5
    )
    assert abs(second.offset - 0.3) <= STEP_SECONDS * 1.5, second.offset


def test_the_search_starts_from_where_the_overlay_already_is():
    """A drag that got it nearly right, then a snap to finish the job."""
    samples = performance(TUNE)
    cache = analysed(samples)
    notes = np.array([(s - 0.30, e - 0.30, n) for s, e, n in TUNE])
    overlay = MidiOverlay(notes)
    # Someone has already dragged it most of the way.
    found = best_offset(
        cache, overlay, RATE, int(0.4 * RATE), int(5.0 * RATE), 0.25, 0.1
    )
    assert abs(found.offset - 0.30) <= STEP_SECONDS * 1.5, found.offset


def test_silence_under_the_notes_counts_against_the_fit():
    """The score is inside minus outside, so covering nothing is punished."""
    samples = performance(TUNE)
    cache = analysed(samples)
    overlay = MidiOverlay(np.array(TUNE, dtype=float))
    found = best_offset(cache, overlay, RATE, int(0.4 * RATE), int(5.0 * RATE), 0.0, 0.5)
    assert found.score > found.baseline or abs(found.offset) <= STEP_SECONDS
    # Aligned, the notes cover real energy, so the score beats a wild offset.
    away = best_offset(
        cache, overlay, RATE, int(0.4 * RATE), int(5.0 * RATE), 0.45, 0.02
    )
    assert found.score > away.score


def test_nothing_to_work_with_gives_nothing_back():
    samples = performance(TUNE)
    cache = analysed(samples)
    overlay = MidiOverlay(np.array(TUNE, dtype=float))
    empty = MidiOverlay(np.zeros((0, 3)))
    assert best_offset(cache, empty, RATE, 0, RATE, 0.0, 0.5) is None
    assert best_offset(None, overlay, RATE, 0, RATE, 0.0, 0.5) is None
    assert best_offset(cache, None, RATE, 0, RATE, 0.0, 0.5) is None
    # An empty or backwards selection.
    assert best_offset(cache, overlay, RATE, RATE, RATE, 0.0, 0.5) is None
    assert best_offset(cache, overlay, RATE, 2 * RATE, RATE, 0.0, 0.5) is None
    # A selection too short to hold even one step.
    assert best_offset(cache, overlay, RATE, 0, 3, 0.0, 0.5) is None


def test_wrong_notes_do_not_stop_it_finding_the_right_time():
    """Half the overlay is nonsense; the rest should still carry the vote."""
    played = TUNE
    written = TUNE + [(0.6, 0.9, 40), (2.2, 2.5, 90)]  # never played
    found = snap(0.2, played=played, written=written)
    assert abs(found.offset - 0.2) <= STEP_SECONDS * 2, found.offset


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
