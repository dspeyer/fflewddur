"""Log-frequency spectrogram analysis.

The display wants constant resolution *per octave* — 48 rows per octave, all
the way down.  A plain STFT can't do that: a row at 40 Hz is 0.6 Hz wide and
needs a window of well over a second, while a row at 15 kHz is 220 Hz wide and
wants a window of a few milliseconds.  One window size cannot be both.

So instead of varying the window, we vary the sample rate.  A decimation
pyramid halves the rate repeatedly, and every row is analysed at the level
where a fixed 1024-point FFT already resolves it:

    level k covers rows below ALIAS_MARGIN * nyquist_k

Dropping an octave in rate doubles an FFT's resolution in Hz, so one FFT size
tracks the constant-Q requirement across the whole range.  It is also far
cheaper: resolving 40 Hz directly costs a 16384-point FFT per pixel column
(~550 ms for a screenful), while the same resolution at level 5 costs a
1024-point FFT on a signal 32x shorter.

Everything here is pure numpy and knows nothing about GTK or documents.
"""

from __future__ import annotations

import math

import numpy as np

try:
    # Same single-precision result, several times faster, and the analysis is
    # all FFT.  Optional: without scipy this falls back to numpy and a full
    # rebuild just takes longer.
    from scipy.fft import rfft as _rfft
except ImportError:  # pragma: no cover - depends on the environment
    from numpy.fft import rfft as _rfft

#: FFT size used at every pyramid level.  See module docstring for why one
#: size suffices; 1024 keeps each row resolved with roughly 3x margin.
FFT_SIZE = 1024

#: Lowest frequency shown.
F_MIN = 20.0

#: Vertical scale.  The user-facing knob.
PIXELS_PER_OCTAVE = 48

#: Band of interest: the rows worth spending pixels on.  Most of what anyone
#: wants to see sits in a limited range, so it is analysed at twice the base
#: density and everything else at half, which costs no extra FFTs — only the
#: reduction into rows changes.
FOI_DEFAULT = (125.0, 1000.0)
FOI_INSIDE = 2.0
FOI_OUTSIDE = 0.5

#: Handles may not be dragged closer together than this, in octaves.
FOI_MIN_OCTAVES = 0.25

#: Displayed dynamic range, dB relative to a full-scale sine.
DB_FLOOR = -90.0
DB_CEILING = 0.0

#: A decimated level is only trusted below this fraction of its own Nyquist,
#: which keeps the decimator's imperfect stopband out of the visible rows.
ALIAS_MARGIN = 0.4

#: Deepest decimation (1/256 rate) — enough to resolve 20 Hz.
MAX_LEVELS = 8

#: Frames are never hopped by less than FFT_SIZE/this, so zooming in does not
#: multiply the number of FFTs: past a point the extra columns are redundant.
MIN_HOP_DIVISOR = 8

#: Frames per FFT batch, to bound peak memory when zoomed out.
FRAME_CHUNK = 1024

#: Cache time resolution: one analysed column per this many frames of each
#: level's decimated signal.  It is the finest hop the display ever asks for,
#: so a cache built at this rate can serve every zoom level by reduction.
CACHE_HOP = FFT_SIZE // MIN_HOP_DIVISOR

#: Ceiling on one document's cache, summed over channels and levels.  Beyond
#: it the grid is coarsened by powers of two rather than the allocation
#: growing without bound: an hour-long file trades some time resolution at
#: maximum zoom for staying in memory at all.
MAX_CACHE_BYTES = 192 << 20

#: Half-band-ish binomial decimator, (1 + z^-1)^5 normalised.  Only ~-45 dB
#: at the point where aliasing would first reach a *displayed* row, which is
#: what ALIAS_MARGIN buys us; it is six adds per output sample, no convolution.
_DECIMATE_KERNEL = np.array([1.0, 5.0, 10.0, 10.0, 5.0, 1.0], np.float32) / 32.0


def _decimate_by_two(samples: np.ndarray) -> np.ndarray:
    """Low-pass and drop every other frame of a (frames, channels) buffer.

    This runs over the whole document, so it is written to minimise passes:
    the kernel is symmetric, so mirrored taps are summed before being scaled,
    and the scaling is done in place.
    """
    n_out = samples.shape[0] // 2
    if n_out < 1:
        return samples[:0].copy()
    padded = np.zeros((2 * n_out + 5, samples.shape[1]), np.float32)
    take = min(samples.shape[0], padded.shape[0] - 2)
    padded[2 : 2 + take] = samples[:take]

    def tap(offset):
        return padded[offset : offset + 2 * n_out : 2]

    out = tap(0) + tap(5)  # coefficient 1
    middle = tap(1) + tap(4)
    middle *= 5.0
    out += middle
    middle = tap(2) + tap(3)
    middle *= 10.0
    out += middle
    out *= 1.0 / 32.0
    return out


class FrequencyScale:
    """Maps frequency to row, at a density that changes with the band.

    Rows are uniform per octave inside each of three segments — below the band
    of interest, inside it, above it — so the mapping is piecewise linear in
    log frequency and invertible in closed form.  Everything else in here works
    from `row_freqs` and `row_edges`, so nothing else needs to know the axis is
    not uniform.
    """

    def __init__(
        self,
        f_min: float,
        f_max: float,
        base: float = PIXELS_PER_OCTAVE,
        foi: tuple[float, float] = FOI_DEFAULT,
        inside: float = FOI_INSIDE,
        outside: float = FOI_OUTSIDE,
    ):
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.base = float(base)
        self.inside_density = self.base * float(inside)
        self.outside_density = self.base * float(outside)

        self.octaves = math.log2(self.f_max / self.f_min)
        # Clamp in frequency and keep those exact values: a round trip through
        # log2 would leave 1000 Hz reading as 999.9999999999998, and these are
        # compared against and put on screen.
        low = min(max(float(foi[0]), self.f_min), self.f_max)
        high = min(max(float(foi[1]), low), self.f_max)
        self.foi = (low, high)
        self._l1 = float(self._octave_of(low))
        self._l2 = float(self._octave_of(high))

        # Row index at each break point, so the inverse can pick its segment.
        self._r1 = self._l1 * self.outside_density
        self._r2 = self._r1 + (self._l2 - self._l1) * self.inside_density

        self.n_rows = max(1, int(math.floor(self.row_of_frequency(self.f_max))) + 1)
        self.row_freqs = self.frequency_of_row(np.arange(self.n_rows))
        #: Band edges: row r spans row_edges[r] to row_edges[r + 1].
        self.row_edges = self.frequency_of_row(np.arange(self.n_rows + 1) - 0.5)

    def _octave_of(self, frequency):
        return np.log2(np.maximum(frequency, 1e-9) / self.f_min)

    def _frequency_at_octave(self, octaves):
        return self.f_min * 2.0**octaves

    def row_of_frequency(self, frequency):
        """Row index, fractional; accepts a scalar or an array."""
        octaves = self._octave_of(frequency)
        below = octaves * self.outside_density
        within = self._r1 + (octaves - self._l1) * self.inside_density
        above = self._r2 + (octaves - self._l2) * self.outside_density
        row = np.where(octaves <= self._l1, below,
                       np.where(octaves <= self._l2, within, above))
        return row if np.ndim(row) else float(row)

    def frequency_of_row(self, row):
        """Inverse of :meth:`row_of_frequency`; accepts a scalar or an array."""
        row = np.asarray(row, dtype=np.float64)
        below = row / self.outside_density
        within = self._l1 + (row - self._r1) / self.inside_density
        above = self._l2 + (row - self._r2) / self.outside_density
        octaves = np.where(row <= self._r1, below,
                           np.where(row <= self._r2, within, above))
        frequency = self._frequency_at_octave(octaves)
        return frequency if frequency.ndim else float(frequency)

    def with_foi(self, low: float, high: float) -> "FrequencyScale":
        """The same scale over a different band, with the handles kept apart."""
        gap = 2.0**FOI_MIN_OCTAVES
        low = min(max(float(low), self.f_min), self.f_max / gap)
        high = min(max(float(high), low * gap), self.f_max)
        return FrequencyScale(
            self.f_min,
            self.f_max,
            self.base,
            (low, high),
            self.inside_density / self.base,
            self.outside_density / self.base,
        )


class DecimationPyramid:
    """Successively halved copies of a buffer, built on demand."""

    def __init__(self, samples: np.ndarray, max_levels: int = MAX_LEVELS):
        self._levels = [np.ascontiguousarray(samples, dtype=np.float32)]
        self._max_levels = max_levels

    def level(self, index: int) -> tuple[np.ndarray, int]:
        """Return (buffer, actual_level); shallower than asked if too short."""
        index = min(index, self._max_levels)
        while len(self._levels) <= index:
            previous = self._levels[-1]
            if previous.shape[0] < 2 * FFT_SIZE:
                break  # decimating further would leave nothing to analyse
            self._levels.append(_decimate_by_two(previous))
        actual = min(index, len(self._levels) - 1)
        return self._levels[actual], actual

    @property
    def depth(self) -> int:
        return len(self._levels)


class SpectrogramAnalyzer:
    """Turns a buffer into a (rows, columns) array of normalised intensities.

    Row 0 is the lowest frequency.  Output is 0.0 at or below DB_FLOOR and 1.0
    at DB_CEILING, which is the level of a full-scale sine.
    """

    def __init__(
        self,
        samplerate: int,
        pixels_per_octave: int = PIXELS_PER_OCTAVE,
        f_min: float = F_MIN,
        fft_size: int = FFT_SIZE,
        db_floor: float = DB_FLOOR,
        db_ceiling: float = DB_CEILING,
        foi: tuple[float, float] = FOI_DEFAULT,
    ):
        self.samplerate = int(samplerate)
        self.pixels_per_octave = int(pixels_per_octave)
        self.f_min = float(f_min)
        self.fft_size = int(fft_size)
        self.db_floor = float(db_floor)
        self.db_ceiling = float(db_ceiling)

        nyquist = self.samplerate / 2.0
        self.scale = FrequencyScale(
            self.f_min, nyquist, self.pixels_per_octave, foi
        )
        self.n_rows = self.scale.n_rows
        self.row_freqs = self.scale.row_freqs

        # Periodic Hann, and the power a full-scale sine puts in its peak bin.
        self._window = np.hanning(self.fft_size + 1)[:-1].astype(np.float32)
        self._ref_power = float((self._window.sum() / 2.0) ** 2)

        # Deepest level that still keeps each row clear of its own alias zone.
        with np.errstate(divide="ignore"):
            levels = np.floor(np.log2(ALIAS_MARGIN * nyquist / self.row_freqs))
        self._row_level = np.clip(levels, 0, MAX_LEVELS).astype(np.int32)
        self._row_gain = self._decimator_gain(self.row_freqs, self._row_level)

    def _decimator_gain(self, freqs: np.ndarray, levels: np.ndarray) -> np.ndarray:
        """Amplitude the decimator chain leaves at each row's frequency.

        The binomial kernel is (1 + z^-1)^5 / 32, so one stage has response
        cos^5(pi f / rate_in).  Rows analysed several levels down have been
        through several stages and come out a decibel or two light; dividing it
        back out keeps the displayed level honest at the bottom of the range.
        """
        gain = np.ones_like(freqs, dtype=np.float64)
        for stage in range(1, int(levels.max()) + 1):
            rate_in = self.samplerate / (2.0 ** (stage - 1))
            response = np.cos(np.pi * freqs / rate_in) ** 5
            gain = np.where(levels >= stage, gain * np.maximum(response, 1e-6), gain)
        return gain.astype(np.float32)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    @property
    def foi(self) -> tuple[float, float]:
        """The band drawn at the higher row density."""
        return self.scale.foi

    def row_of_frequency(self, frequency):
        if np.ndim(frequency) == 0 and frequency <= 0:
            return 0.0
        return self.scale.row_of_frequency(frequency)

    def frequency_of_row(self, row):
        return self.scale.frequency_of_row(row)

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def analyze(
        self,
        pyramid: DecimationPyramid,
        channel: int,
        start: float,
        frames_per_pixel: float,
        columns: int,
    ) -> np.ndarray:
        """Intensities in [0, 1], shaped (n_rows, columns), row 0 = lowest."""
        out = np.zeros((self.n_rows, columns), np.float32)
        if columns <= 0 or frames_per_pixel <= 0:
            return out

        for level in np.unique(self._row_level):
            rows = np.nonzero(self._row_level == level)[0]
            power = self._band_power(
                pyramid, channel, int(level), rows, start, frames_per_pixel, columns
            )
            if power is not None:
                out[rows] = power

        return out

    def _band_power(self, pyramid, channel, level, rows, start, fpp, columns):
        signal_all, actual = pyramid.level(level)
        if signal_all.shape[0] < 2 or channel >= signal_all.shape[1]:
            return None
        signal = signal_all[:, channel]

        scale = float(2**actual)
        rate = self.samplerate / scale
        start_level = start / scale
        fpp_level = max(fpp / scale, 1e-9)

        # Hop tracks the zoom, but never finer than the FFT can distinguish
        # and never coarser than the window, so no audio is skipped.
        hop = min(max(fpp_level, self.fft_size / MIN_HOP_DIVISOR), float(self.fft_size))
        n_frames = max(1, int(math.ceil(columns * fpp_level / hop)) + 1)

        edges = self._row_bin_edges(rows, rate)
        band = self._stft_rows(signal, start_level, hop, n_frames, edges)
        band /= (self._row_gain[rows] ** 2)[:, None]
        return self._to_columns(band, hop, fpp_level, columns)

    def _row_bin_edges(self, rows: np.ndarray, rate: float) -> np.ndarray:
        """FFT bin index at each row's lower edge, plus the top row's upper edge.

        Rows within a level are contiguous — level falls as frequency rises —
        so their band edges are a slice of the scale's precomputed ones, which
        stay correct where the row density changes.
        """
        boundaries = self.scale.row_edges[rows[0] : rows[-1] + 2]
        bins = np.round(boundaries * self.fft_size / rate).astype(np.intp)
        n_bins = self.fft_size // 2 + 1
        np.clip(bins, 0, n_bins - 1, out=bins)
        # reduceat needs non-decreasing starts; equal ones degrade to a single
        # bin, which is what a row narrower than the bin spacing deserves.
        return np.maximum.accumulate(bins)

    def _stft_rows(self, signal, start_level, hop, n_frames, edges) -> np.ndarray:
        """Per-row max power for each analysis frame, shaped (rows, frames)."""
        n_rows = len(edges) - 1
        result = np.zeros((n_rows, n_frames), np.float32)
        window = self._window
        size = self.fft_size
        top = int(edges[-1]) + 1
        views = self._uniform_windows(signal, start_level, hop, n_frames)
        offsets = None if views is not None else np.arange(size, dtype=np.int64)
        limit = signal.shape[0]

        for begin in range(0, n_frames, FRAME_CHUNK):
            stop = min(begin + FRAME_CHUNK, n_frames)
            if views is not None:
                frames = views[begin:stop] * window
            else:
                centres = start_level + np.arange(begin, stop) * hop
                starts = np.round(centres - size / 2.0).astype(np.int64)
                index = starts[:, None] + offsets[None, :]
                inside = (index >= 0) & (index < limit)
                np.clip(index, 0, max(limit - 1, 0), out=index)
                frames = signal[index] * inside
                frames *= window

            spectrum = _rfft(frames, axis=1)
            power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)
            reduced = np.maximum.reduceat(power[:, :top], edges[:-1], axis=1)
            result[:, begin:stop] = reduced.T

        return result

    def _uniform_windows(self, signal, start_level, hop, n_frames):
        """Overlapping windows as a strided view, or None if the grid is not regular.

        A whole-file pass hops by a fixed number of samples, so the windows are
        a stride away from each other and no per-sample index arithmetic is
        needed — which otherwise costs more than the FFT.  Zero padding at the
        ends stands in for the range check.
        """
        if hop < 1 or float(hop) != int(hop) or float(start_level) != int(start_level):
            return None
        hop = int(hop)
        size = self.fft_size
        first = int(start_level) - size // 2
        needed = first + (n_frames - 1) * hop + size

        pad_left = max(0, -first)
        pad_right = max(0, needed - signal.shape[0])
        padded = np.zeros(signal.shape[0] + pad_left + pad_right, np.float32)
        padded[pad_left : pad_left + signal.shape[0]] = signal
        if padded.shape[0] < size:
            return None

        windows = np.lib.stride_tricks.sliding_window_view(padded, size)
        return windows[first + pad_left :: hop][:n_frames]

    def _to_columns(self, band, hop, fpp_level, columns) -> np.ndarray:
        """Resample the frame axis onto pixel columns, then convert to [0, 1]."""
        n_frames = band.shape[1]
        positions = np.arange(columns) * fpp_level / hop
        if hop <= fpp_level:
            # Several frames per column: keep the loudest, so a transient
            # narrower than a pixel still shows up.
            starts = np.clip(np.floor(positions).astype(np.intp), 0, n_frames - 1)
            starts = np.maximum.accumulate(starts)
            power = np.maximum.reduceat(band, starts, axis=1)
        else:
            nearest = np.clip(
                np.round(positions + 0.5 * fpp_level / hop).astype(np.intp),
                0,
                n_frames - 1,
            )
            power = band[:, nearest]

        return self.to_intensity(power)

    def to_intensity(self, power: np.ndarray) -> np.ndarray:
        """Band power -> 0.0 at DB_FLOOR, 1.0 at DB_CEILING."""
        with np.errstate(divide="ignore"):
            db = 10.0 * np.log10(power / self._ref_power + 1e-20)
        intensity = (db - self.db_floor) / (self.db_ceiling - self.db_floor)
        return np.clip(intensity, 0.0, 1.0, out=intensity).astype(np.float32)

    def to_intensity_u8(self, power: np.ndarray) -> np.ndarray:
        """As :meth:`to_intensity`, quantised for storage and for the colour LUT.

        The dB map is monotonic, so a maximum over these bytes is the same
        column a maximum over the powers would have picked.  That is what lets
        the cache reduce stored intensities instead of re-reducing power.
        """
        scaled = self.to_intensity(power) * 255.0 + 0.5
        return np.clip(scaled, 0, 255).astype(np.uint8)


class _Band:
    """One pyramid level's analysed rows, for every channel.

    `data` is (channels, rows, columns) of intensity bytes, and column c holds
    the analysis window centred on frame `c * step` of the *original* signal.
    """

    __slots__ = ("rows", "data", "step")

    def __init__(self, rows: np.ndarray, data: np.ndarray, step: float):
        self.rows = rows
        self.data = data
        self.step = step


class SpectrogramCache:
    """The whole document, analysed once.

    Scrolling and zooming then cost an array reduction rather than an FFT:
    every column the display can ask for is already in here, at the finest
    time resolution the display can show, and coarser views are maxima over
    it.  Nothing recomputes until the audio changes.

    Building takes seconds on a long file, so callers are expected to do it
    off the main thread and pass `progress` / `cancelled` to report and to
    bail out when the result is already stale.
    """

    def __init__(
        self,
        analyzer: SpectrogramAnalyzer,
        samples: np.ndarray,
        revision: int = 0,
        progress=None,
        cancelled=None,
    ):
        self.analyzer = analyzer
        self.revision = revision
        self.n_frames = int(samples.shape[0])
        self.n_channels = max(1, int(samples.shape[1]))
        self.complete = False
        self._bands: list[_Band] = []

        levels = np.unique(analyzer._row_level)
        pyramid = DecimationPyramid(samples)
        self.hop_scale = self._pick_hop_scale(analyzer, pyramid, levels)

        steps = max(1, len(levels) * self.n_channels)
        done = 0
        for level in levels:
            signal_all, actual = pyramid.level(int(level))
            rows = np.nonzero(analyzer._row_level == level)[0]
            hop = CACHE_HOP * self.hop_scale
            n_columns = max(1, int(math.ceil(signal_all.shape[0] / hop)))
            rate = analyzer.samplerate / float(2**actual)
            edges = analyzer._row_bin_edges(rows, rate)
            gain = (analyzer._row_gain[rows] ** 2)[:, None]

            data = np.zeros((self.n_channels, len(rows), n_columns), np.uint8)
            for channel in range(self.n_channels):
                if cancelled is not None and cancelled():
                    return
                if channel < signal_all.shape[1] and signal_all.shape[0] >= 2:
                    band = analyzer._stft_rows(
                        signal_all[:, channel], 0.0, float(hop), n_columns, edges
                    )
                    band /= gain
                    data[channel] = analyzer.to_intensity_u8(band)
                done += 1
                if progress is not None:
                    progress(done / steps)

            self._bands.append(_Band(rows, data, hop * float(2**actual)))

        self.complete = True

    # ------------------------------------------------------------------
    # Sizing
    # ------------------------------------------------------------------

    def _pick_hop_scale(self, analyzer, pyramid, levels) -> int:
        """Smallest power-of-two coarsening that fits inside the budget."""
        scale = 1
        while scale < 1 << 10:
            total = 0
            for level in levels:
                signal_all, _ = pyramid.level(int(level))
                rows = int(np.count_nonzero(analyzer._row_level == level))
                columns = max(1, math.ceil(signal_all.shape[0] / (CACHE_HOP * scale)))
                total += rows * columns * self.n_channels
            if total <= MAX_CACHE_BYTES:
                return scale
            scale *= 2
        return scale

    @property
    def nbytes(self) -> int:
        return sum(band.data.nbytes for band in self._bands)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def columns(
        self, channel: int, start: float, frames_per_pixel: float, columns: int
    ) -> np.ndarray:
        """Intensity bytes shaped (n_rows, columns), row 0 = lowest frequency."""
        out = np.zeros((self.analyzer.n_rows, max(0, columns)), np.uint8)
        if columns <= 0 or frames_per_pixel <= 0 or not self._bands:
            return out

        for band in self._bands:
            source = band.data[min(channel, self.n_channels - 1)]
            n_columns = source.shape[1]
            positions = (start + np.arange(columns) * frames_per_pixel) / band.step
            if frames_per_pixel >= band.step:
                # Several stored columns per pixel: keep the loudest, so a
                # transient narrower than a pixel still shows up.
                starts = np.clip(np.floor(positions).astype(np.intp), 0, n_columns - 1)
                starts = np.maximum.accumulate(starts)
                out[band.rows] = np.maximum.reduceat(source, starts, axis=1)
            else:
                # Fewer than one stored column per pixel: nearest neighbour,
                # measured from the middle of the pixel as `analyze` does.
                centres = positions + 0.5 * frames_per_pixel / band.step
                nearest = np.clip(np.round(centres).astype(np.intp), 0, n_columns - 1)
                out[band.rows] = source[:, nearest]

        # Past either end of the file there is no audio, and the clamping
        # above would otherwise smear the first or last column across it.
        edges = start + np.arange(columns + 1) * frames_per_pixel
        outside = (edges[1:] <= 0) | (edges[:-1] >= self.n_frames)
        out[:, outside] = 0
        return out
