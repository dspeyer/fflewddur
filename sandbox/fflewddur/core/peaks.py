"""Multi-resolution peak pyramid.

Drawing a waveform means answering "what is the min and max sample value in
each pixel column?".  Doing that against the raw buffer costs O(n) per redraw,
which stops being fun somewhere around a few minutes of audio.  Instead we
decimate the buffer by a fixed factor repeatedly, keeping per-block minima and
maxima, and answer queries from the coarsest level that still has at least one
block per pixel column.

The pyramid costs ~1/127 of the original buffer in extra memory (1/255 for the
mins plus the same for the maxes, summed over the levels).
"""

from __future__ import annotations

import numpy as np

#: Decimation factor between pyramid levels.
FACTOR = 256

#: Levels smaller than this are not worth keeping around.
MIN_LEVEL_BLOCKS = 2


class PeakPyramid:
    """Cached min/max envelopes of an audio buffer at several resolutions."""

    def __init__(self, samples: np.ndarray, factor: int = FACTOR):
        self.factor = factor
        self.n_frames, self.n_channels = samples.shape
        # levels[i] is (mins, maxs), each shaped (blocks, channels), where one
        # block covers factor ** (i + 1) frames of the source buffer.
        self.levels: list[tuple[np.ndarray, np.ndarray]] = []
        self._build(samples)

    def _build(self, samples: np.ndarray) -> None:
        mins = maxs = samples
        stride = 1
        while True:
            n = mins.shape[0] // self.factor
            if n < MIN_LEVEL_BLOCKS:
                break
            trim = n * self.factor
            mins = mins[:trim].reshape(n, self.factor, self.n_channels).min(axis=1)
            maxs = maxs[:trim].reshape(n, self.factor, self.n_channels).max(axis=1)
            stride *= self.factor
            self.levels.append((mins, maxs))

    def stride_of(self, level: int) -> int:
        """Frames of source audio covered by one block of `level`."""
        return self.factor ** (level + 1)

    def _pick_level(self, frames_per_column: float) -> int:
        """Coarsest level whose blocks still fit inside one pixel column."""
        chosen = -1  # -1 means "read the raw buffer"
        for level in range(len(self.levels)):
            if self.stride_of(level) <= frames_per_column:
                chosen = level
            else:
                break
        return chosen

    def envelope(
        self,
        samples: np.ndarray,
        start: int,
        end: int,
        columns: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Min/max per pixel column over frames [start, end).

        Returns two (columns, channels) arrays.  `samples` is passed in rather
        than retained so the pyramid never keeps the buffer alive on its own.
        """
        start = max(0, min(start, self.n_frames))
        end = max(start, min(end, self.n_frames))
        shape = (columns, self.n_channels)
        if columns <= 0 or end <= start:
            return np.zeros(shape, np.float32), np.zeros(shape, np.float32)

        frames_per_column = (end - start) / columns
        level = self._pick_level(frames_per_column)
        if level < 0:
            source_min = source_max = samples
            stride = 1
        else:
            source_min, source_max = self.levels[level]
            stride = self.stride_of(level)

        lo = start // stride
        hi = min(-(-end // stride), source_min.shape[0])  # ceil, clamped
        if hi <= lo:
            hi = min(lo + 1, source_min.shape[0])
        if hi <= lo:
            return np.zeros(shape, np.float32), np.zeros(shape, np.float32)

        # Column boundaries in units of blocks at the chosen level.  reduceat
        # treats a non-increasing pair of indices as "just take element i",
        # which is exactly the degradation we want if a column happens to be
        # narrower than one block.
        edges = np.linspace(lo, hi, columns + 1)[:-1].astype(np.intp)
        np.clip(edges, lo, hi - 1, out=edges)

        mins = np.minimum.reduceat(source_min[lo:hi], edges - lo, axis=0)
        maxs = np.maximum.reduceat(source_max[lo:hi], edges - lo, axis=0)
        return mins.astype(np.float32, copy=False), maxs.astype(np.float32, copy=False)
