"""Lining a MIDI overlay up with what was actually played.

The score for a candidate offset is the energy the notes cover minus the
energy they miss, both taken inside the selection only.  Since the selection
holds a fixed amount of energy either way, that is the same ordering as "cover
as much as possible" — but it is worth writing out, because it says what the
number means: a note sitting over silence is not merely unhelpful, it counts
against the fit.

The energy comes from the spectrogram cache that is already built, so this
costs no FFTs; it is a shift-and-sum over an array of intensity bytes.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.util import A4_HZ, A4_MIDI

#: Time resolution of the search, in seconds.  Finer than anyone can hear a
#: misalignment, and it bounds how many shifts get scored.
STEP_SECONDS = 0.01

#: Most columns the search will score at once.  Past this the step grows, so
#: a five-minute selection is searched coarsely instead of slowly.
MAX_COLUMNS = 6000

#: Notes are scored over the band they are drawn in: an eighth of a tone
#: either side of the pitch, which is a quarter tone thick.
_QUARTER_TONE = 2.0 ** (1.0 / 48.0)


class Alignment:
    """What the search found."""

    def __init__(self, offset: float, score: float, baseline: float, searched: int):
        #: Seconds to shift the overlay by, absolute (not a delta).
        self.offset = float(offset)
        #: Best score, and the score the overlay had before.
        self.score = float(score)
        self.baseline = float(baseline)
        self.searched = int(searched)

    @property
    def improved(self) -> bool:
        return self.score > self.baseline


def best_offset(
    cache,
    overlay,
    samplerate: int,
    start_frame: int,
    end_frame: int,
    current_offset: float = 0.0,
    limit_seconds: float = 0.5,
    step_seconds: float = STEP_SECONDS,
) -> Alignment | None:
    """Best offset within `limit_seconds` of the current one, or None.

    None means there was nothing to work with: no notes, no selection, or an
    analysis that has not finished building.
    """
    if cache is None or overlay is None or not len(overlay):
        return None
    if end_frame <= start_frame or samplerate <= 0:
        return None

    # A long selection is searched on a coarser grid rather than slowly: the
    # work is columns x shifts, and nobody wants a button that thinks for a
    # minute.  Short selections — the normal case — keep the full resolution.
    span_seconds = (end_frame - start_frame) / samplerate
    step_seconds = max(step_seconds, span_seconds / MAX_COLUMNS)
    step_frames = max(1.0, step_seconds * samplerate)
    columns = int((end_frame - start_frame) / step_frames)
    shifts = int(round(limit_seconds / step_seconds))
    if columns < 1 or shifts < 1:
        return None

    # Intensity over the selection, summed across channels: one row per
    # analysis row, one column per step.
    energy = np.zeros((cache.analyzer.n_rows, columns), np.float64)
    for channel in range(cache.n_channels):
        energy += cache.columns(channel, start_frame, step_frames, columns)

    covered = _coverage(
        cache.analyzer,
        overlay,
        samplerate,
        start_frame,
        step_frames,
        columns,
        shifts,
        current_offset,
    )

    # Everything in the selection counts towards the total, but only rows a
    # note can reach are worth multiplying out on every single shift.
    total = energy.sum()
    reachable = np.any(covered, axis=1)
    if not reachable.any():
        return None
    energy = energy[reachable]
    weights = covered[reachable].astype(np.float64)

    best_index, best_score = 0, -np.inf
    baseline = None
    for index in range(2 * shifts + 1):
        window = weights[:, index : index + columns]
        inside = float(np.einsum("ij,ij->", energy, window))
        score = 2.0 * inside - total  # inside minus everything else
        if index == shifts:
            baseline = score
        if score > best_score:
            best_index, best_score = index, score

    # Index `shifts` is no shift at all; the notes move the other way to the
    # window, so a window taken from earlier columns means a later offset.
    offset = current_offset + (shifts - best_index) * step_seconds
    return Alignment(offset, best_score, baseline, 2 * shifts + 1)


def _coverage(
    analyzer,
    overlay,
    samplerate: int,
    start_frame: int,
    step_frames: float,
    columns: int,
    shifts: int,
    current_offset: float,
) -> np.ndarray:
    """Which cells the notes cover, over a window widened by the search range.

    Built once at the current offset; every candidate shift is a slice of it.
    """
    width = columns + 2 * shifts
    covered = np.zeros((analyzer.n_rows, width), bool)
    nyquist = samplerate / 2.0

    # Column c of this array is the time at selection column (c - shifts).
    origin = (start_frame - shifts * step_frames) / samplerate
    seconds_per_column = step_frames / samplerate

    notes = overlay.notes
    if not len(notes):
        return covered
    frequencies = A4_HZ * 2.0 ** ((notes[:, 2] - A4_MIDI) / 12.0)
    audible = (frequencies >= analyzer.f_min) & (frequencies <= nyquist)

    starts = (notes[:, 0] + current_offset - origin) / seconds_per_column
    ends = (notes[:, 1] + current_offset - origin) / seconds_per_column
    low_rows = analyzer.row_of_frequency(frequencies / _QUARTER_TONE)
    high_rows = analyzer.row_of_frequency(frequencies * _QUARTER_TONE)

    for index in np.nonzero(audible & (ends > 0) & (starts < width))[0]:
        c0 = max(0, int(math.floor(starts[index])))
        c1 = min(width, max(c0 + 1, int(math.ceil(ends[index]))))
        r0 = max(0, int(math.floor(low_rows[index])))
        r1 = min(analyzer.n_rows, max(r0 + 1, int(math.ceil(high_rows[index]))))
        if c1 > c0 and r1 > r0:
            covered[r0:r1, c0:c1] = True
    return covered
