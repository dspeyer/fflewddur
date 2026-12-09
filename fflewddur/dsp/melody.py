"""Picking the tune out of the analysis.

In each slice of time one row inside the band of interest is taken to be the
note being played — which is why the band matters: point it at the register
the melody sits in and the accompaniment stops competing.  Anything too quiet
to be a note is dropped, what is left is rounded to the nearest named pitch,
and runs of the same pitch are joined into one note.

Not simply the loudest row, though.  A sung note often has more energy in its
second or third harmonic than in the fundamental, and reporting the loudest
row hears the overtone.  So each row is judged on its own level, plus how much
of its own harmonic series is present above it, minus how much it looks like
someone else's overtone — that is, whether there is something at half or a
third of its frequency that it could be a harmonic *of*.

The second half is what settles the usual case.  A root is backed by 2f, 3f,
4f; its octave is backed only by its own sparser series and, decisively, has
a plausible fundamental sitting underneath it.  Both adjustments are worth a
limited number of decibels, so they tip a close call without overruling a row
that is simply much louder.

Joined only while the sound is dying away, though.  A struck note decays, so
a run of slices that keeps getting quieter is one note held; a slice that
comes back louder is the same pitch being played again, and gets its own.

Reads the spectrogram cache, so it costs no new analysis.
"""

from __future__ import annotations

import functools

import numpy as np

from ..core.midi import MidiOverlay
from ..core.util import A4_HZ, A4_MIDI

#: One slice of time.  Fine enough to catch a quick note, coarse enough that
#: a single vibrato wobble does not split one note into three.
SLICE_SECONDS = 0.02

#: A slice needs a peak this far above silence to count as a note at all.
FLOOR_DB = -55.0

#: ...and this close to the loudest note found, so that a recording made
#: quietly is not read as silence and a noisy one is not read as a tune.
#: Relative rather than absolute, and not generous: a melodic note does not
#: sit thirty-odd decibels under its neighbours.  What does sit down there is
#: the window's smear across a gap between two notes, which is a peak, and
#: quiet, and nobody sang it.
RANGE_DB = 32.0

#: What tells a struck-again note from the one before it: the sound has to
#: have died away by DECAY_DB and then come back up by REATTACK_DB.  Both
#: halves are needed.  A note's own attack ramps up over several slices —
#: the analysis window is longer than a slice, so an onset is smeared across
#: them — and reading that rise as a re-strike chops every note into pieces.
DECAY_DB = 6.0
REATTACK_DB = 5.0

#: Detected notes are trimmed by half the analysis window at their own pitch.
#: A window centred anywhere within half of itself of a note contains some of
#: it, so a note reads as starting early and ending late by that much — a
#: third of a second down where melodies live.  Taking it off both ends puts
#: the note back where it was played, which matters when the whole point is
#: laying these against a MIDI part.
TRIM_TO_WINDOW = True

#: ...but never more than this much of the note itself, per end.  The window
#: only smears a note's edges outward as far as the smeared part still clears
#: the threshold, and for anything with a soft onset -- a voice, say -- that
#: is nowhere near a whole window.  Taking a window off regardless turned
#: every sung note into the shortest note allowed, which is what "long notes
#: detect as staccato" turned out to be.  Chosen by measurement: past about
#: a fifth the trim starts eating real duration faster than it removes smear,
#: and this is where a note's *length* comes out most nearly right.  Its
#: *start* is best around 0.2, but only by 20 ms, and length is what was
#: badly wrong.
TRIM_LIMIT = 0.1

#: How many harmonics above a candidate are looked for, and what their
#: presence is worth.  The bonus is deliberately finite: it is enough to lift
#: a fundamental over its own louder overtone, and not enough to promote a
#: quiet row that happens to have something sitting above it.
HARMONICS = 5
HARMONIC_BONUS_DB = 12.0

#: What it costs to look like an overtone: something at half or a third of a
#: row's frequency means the row may be that note's harmonic rather than a
#: note itself.  Bounded, like the bonus — a row loud enough still wins.
OVERTONE_PENALTY_DB = 15.0

#: How far down a harmonic can be and still count as present.  Deliberately
#: not RANGE_DB: that says how quiet a *note* may be, and using one number for
#: both means tightening the floor quietly weakens the evidence for every
#: fundamental, which is how an octave error gets in.
SUPPORT_RANGE_DB = 45.0

#: The pitch track is taken over this long before being read — most of a
#: vibrato cycle, which is enough, since the note's own centre below is what
#: has to survive the wobble rather than each slice.  A median rather than a
#: mean: it takes the wobble out, and unlike a mean it reproduces a real
#: change of note at exactly the slice it happened, so nothing is paid in
#: timing for it.  Two notes slurred together closer than half of this
#: cannot be told apart, which is what sets the limit on quick playing.
PITCH_SMOOTHING_SECONDS = 0.12

#: How far the pitch must move from where the note has been sitting to be a
#: different note.  Measured against the note's own centre rather than the
#: nearest name, which is the whole trick: a voice squarely on the line
#: between two names is always near its own centre and never settles on
#: either name, so anything keyed to the names alternates between them.
#: A real change of note moves a semitone or more, so this has room either
#: side.
PITCH_LATCH = 0.65

#: ...and how long it must stay moved.  Cheap insurance against a single
#: slice of nonsense at a note's edge; the centre above does the real work.
PITCH_HOLD_SECONDS = 0.04

#: Nothing shorter than this is reported.  Down where melodies live the
#: constant-Q window runs to hundreds of milliseconds, so a one-slice blip is
#: the analysis wobbling between neighbouring rows, not a note anybody played.
MIN_NOTE_SECONDS = 0.06


def detect_melody(
    cache,
    samplerate: int,
    start_frame: int,
    end_frame: int,
    slice_seconds: float = SLICE_SECONDS,
    floor_db: float = FLOOR_DB,
    range_db: float = RANGE_DB,
    reattack_db: float = REATTACK_DB,
    min_seconds: float = MIN_NOTE_SECONDS,
    pitch_smoothing_seconds: float = PITCH_SMOOTHING_SECONDS,
    pitch_hold_seconds: float = PITCH_HOLD_SECONDS,
) -> MidiOverlay:
    """The melody between two frames, as notes on a timeline.

    A `MidiOverlay` because that is what it is — starts, ends and pitches —
    not because any MIDI file was involved.
    """
    empty = MidiOverlay(np.zeros((0, 3)))
    if cache is None or samplerate <= 0 or end_frame <= start_frame:
        return empty

    analyzer = cache.analyzer
    step_frames = max(1.0, slice_seconds * samplerate)
    columns = int((end_frame - start_frame) / step_frames)
    if columns < 1:
        return empty

    rows = _band_rows(analyzer)
    if rows is None:
        return empty
    low_row, high_row = rows

    # The loudest channel speaks for the slice: a melody in either one counts.
    energy = None
    for channel in range(cache.n_channels):
        whole = cache.columns(channel, start_frame, step_frames, columns)
        energy = whole if energy is None else np.maximum(energy, whole)
    if energy is None or energy.size == 0:
        return empty

    # Harmonics are looked for across the whole spectrum, not just the band:
    # a note low in the band has its overtones above the top of it.
    levels = _to_db(analyzer, energy)
    band = levels[low_row:high_row]
    strength = _strength(levels, SUPPORT_RANGE_DB)
    score = (
        band
        + HARMONIC_BONUS_DB * _series_above(analyzer, strength, low_row, high_row)
        - OVERTONE_PENALTY_DB * _root_below(analyzer, strength, low_row, high_row)
    )

    # Only a row that is actually a peak can be the note.  Between two notes
    # the window holds the tail of one and the onset of the next, and the
    # best-scoring row can land on a skirt between them — a pitch nobody
    # sang.  A peak is the least that being a note requires.
    crest = _crests(band)
    score = np.where(crest, score, -np.inf)

    peak_row = np.argmax(score, axis=0)
    # Thresholding and joining use the row's real level.  The backing is for
    # deciding which row, not for making a quiet one seem loud.
    decibels = band[peak_row, np.arange(columns)]

    loud_enough = decibels >= max(floor_db, float(decibels.max()) - range_db)
    loud_enough &= crest[peak_row, np.arange(columns)]
    if not loud_enough.any():
        return empty

    # Kept as a continuous pitch rather than rounded here.  Rounding each
    # slice on its own is what turns one sung note into a stutter: see
    # `_settle`.
    frequency = analyzer.frequency_of_row(peak_row + low_row)
    semitones = 12.0 * np.log2(frequency / A4_HZ) + A4_MIDI

    seconds = step_frames / samplerate
    window = max(1, int(round(pitch_smoothing_seconds / seconds)))
    hold = max(1, int(round(pitch_hold_seconds / seconds)))
    labels, steady = _settle(semitones, loud_enough, window, hold)

    notes = _join(labels, decibels, loud_enough, reattack_db)
    origin = start_frame / samplerate
    least = max(1, int(round(min_seconds / seconds)))

    timed = []
    for first, last in notes:
        if last - first + 1 < least:
            continue
        number = _name_of(semitones[first : last + 1])
        begins = origin + first * seconds
        ends = origin + (last + 1) * seconds
        if TRIM_TO_WINDOW:
            begins, ends = _untangle(analyzer, samplerate, number, begins, ends)
        timed.append((begins, ends, number))
    return MidiOverlay(timed)


def _untangle(analyzer, samplerate, number, begins, ends, limit=None):
    """Take the analysis window's smear off both ends of a note.

    Bounded by `TRIM_LIMIT` of the note's own length, because the smear is
    only as wide as the part of it that clears the threshold.  A plucked
    string with a hard onset spreads nearly the whole window; a voice easing
    into a note spreads very little, and down in the bass the window is most
    of a second -- longer than the note.  Trimming blind took every sung
    note down to the minimum length.
    """
    frequency = A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)
    row = int(np.clip(round(analyzer.row_of_frequency(frequency)), 0, analyzer.n_rows - 1))
    half = 0.5 * analyzer.fft_size * (2.0 ** int(analyzer._row_level[row])) / samplerate
    take = min(half, (TRIM_LIMIT if limit is None else limit) * (ends - begins))
    return begins + take, ends - take


def _crests(band: np.ndarray) -> np.ndarray:
    """Which rows are local maxima down the frequency axis, per column."""
    crest = np.ones(band.shape, bool)
    crest[:-1] &= band[:-1] >= band[1:]
    crest[1:] &= band[1:] >= band[:-1]
    return crest


def _strength(levels: np.ndarray, range_db: float) -> np.ndarray:
    """Every level as a 0-to-1 reading of how strong it is in its own slice."""
    loudest = levels.max(axis=0, keepdims=True)
    return np.clip((levels - (loudest - range_db)) / range_db, 0.0, 1.0)


def _at_multiples(analyzer, strength, low_row, high_row, multiples):
    """Strength found at each multiple of every band row's frequency.

    Shaped (len(multiples), band rows, columns); rows whose multiple falls
    outside the analysed range come back as NaN so callers can ignore them.
    """
    frequency = analyzer.frequency_of_row(np.arange(low_row, high_row))
    found = np.full((len(multiples), len(frequency), strength.shape[1]), np.nan)
    for slot, multiple in enumerate(multiples):
        index = np.round(analyzer.row_of_frequency(frequency * multiple)).astype(np.intp)
        inside = (index >= 0) & (index < analyzer.n_rows)
        if inside.any():
            found[slot, inside] = strength[index[inside]]
    return found


def _series_above(analyzer, strength, low_row, high_row):
    """How present a row's own harmonics are, in [0, 1].

    Averaged rather than summed over the harmonics that fall inside the
    analysed range, so a low row is not favoured merely for having room for
    more of them.
    """
    found = _at_multiples(
        analyzer, strength, low_row, high_row, range(2, HARMONICS + 1)
    )
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(found, axis=0)
    return np.nan_to_num(mean)


def _root_below(analyzer, strength, low_row, high_row):
    """How much a row looks like the harmonic of something below it.

    The strongest candidate root wins: an octave down or a twelfth down is
    enough to make a row suspect, and it does not have to be both.
    """
    found = _at_multiples(analyzer, strength, low_row, high_row, (0.5, 1.0 / 3.0))
    with np.errstate(invalid="ignore"):
        best = np.nanmax(found, axis=0)
    return np.nan_to_num(best)


#: Sine tones are unforgiving: cut one off mid-cycle and the edge is a click
#: louder than the note.  A few milliseconds of ramp at each end fixes it.
RENDER_FADE_SECONDS = 0.008

#: One note's level, before the loudness correction below.  Low enough that
#: a few at once do not clip.
RENDER_AMPLITUDE = 0.30

#: How far the loudness correction is allowed to go, in dB.  Correcting in
#: full would want +20 dB at the bottom of the register, which would leave
#: no headroom for the rest of the tune; the partials take up the slack.
RENDER_MAX_BOOST_DB = 9.0
RENDER_MAX_CUT_DB = 6.0

#: Below this, the tone stops being a bare sine and grows overtones.
RENDER_PARTIAL_BELOW_HZ = 300.0

#: How many of them at the very bottom.
RENDER_PARTIALS = 5


def _a_weighting_db(frequency: float) -> float:
    """Roughly how much quieter than its amplitude a tone at this pitch sounds.

    The standard A curve.  It is only an approximation of one ear at one
    level, but it has the shape that matters here: steeply down below a few
    hundred Hz, flat through the middle.
    """
    f2 = float(frequency) ** 2
    numerator = 12194.0**2 * f2**2
    denominator = (
        (f2 + 20.6**2)
        * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2))
        * (f2 + 12194.0**2)
    )
    return 20.0 * np.log10(numerator / denominator) + 2.0


@functools.lru_cache(maxsize=256)
def _voice_shape(frequency: float) -> tuple[tuple[float, ...], float]:
    """Partial amplitudes for a note at `frequency`, and their joint peak.

    A sine is what was asked for and what the middle of the register gets.
    Down low the tone grows overtones instead, because a small speaker has no
    cone to move that air: 60 Hz out of a laptop is nothing at all, while the
    ear given 120 and 180 Hz supplies the 60 that is not there.  How much is
    a ramp, so no note is audibly a different instrument from its neighbour.
    """
    lean = float(np.clip(1.0 - frequency / RENDER_PARTIAL_BELOW_HZ, 0.0, 1.0))
    weights = [1.0] + [lean / k for k in range(2, RENDER_PARTIALS + 1)]

    # The peak of a sum of harmonics is not the sum of their amplitudes, and
    # a note may be shorter than its own period, so measure it over one.
    phases = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
    shape = sum(w * np.sin(p * phases) for p, w in enumerate(weights, start=1))
    return tuple(weights), float(np.abs(shape).max()) or 1.0


def _weighted_level_db(frequency: float) -> float:
    """How loud one note's waveform sounds, its overtones counted in."""
    weights, peak = _voice_shape(frequency)
    power = sum(
        (weight / peak) ** 2 * 10.0 ** (_a_weighting_db(frequency * partial) / 10.0)
        for partial, weight in enumerate(weights, start=1)
    )
    return 10.0 * np.log10(power / 2.0)


#: Middle of the register keeps the level it always had; the rest moves to it.
#: A4 is above the overtone ramp, so this is a plain sine's loudness.
_REFERENCE_DB = _weighted_level_db(A4_HZ)


def _loudness_gain(frequency: float) -> float:
    """Amplitude for a note at `frequency` to match A4's loudness.

    Measured off the waveform that will actually be played rather than off
    its fundamental, or the overtones down low would be counted twice and
    the bottom of the register would come out louder than the middle.
    """
    boost = _REFERENCE_DB - _weighted_level_db(frequency)
    boost = min(max(boost, -RENDER_MAX_CUT_DB), RENDER_MAX_BOOST_DB)
    return 10.0 ** (boost / 20.0)


def _voice(frequency: float, time: np.ndarray) -> np.ndarray:
    """One note's waveform, peaking at 1."""
    weights, peak = _voice_shape(frequency)
    wave = np.zeros_like(time)
    for partial, weight in enumerate(weights, start=1):
        if weight:
            wave += weight * np.sin(2.0 * np.pi * frequency * partial * time)
    return wave / peak


def render_melody(
    notes,
    samplerate: int,
    origin: int,
    frames: int,
    channels: int = 1,
    amplitude: float = RENDER_AMPLITUDE,
) -> np.ndarray:
    """The notes as sine tones, `frames` long, starting at document `origin`.

    Laid out on the document's own timeline, so it can be played against the
    audio it was found in and the playhead lands where the sound belongs.
    """
    out = np.zeros((max(0, int(frames)), max(1, int(channels))), np.float32)
    notes = np.asarray(notes, dtype=np.float64).reshape(-1, 3)
    if out.shape[0] == 0 or not len(notes) or samplerate <= 0:
        return out

    fade = max(1, int(RENDER_FADE_SECONDS * samplerate))
    for begins, ends, number in notes:
        first = int(round(begins * samplerate)) - origin
        last = int(round(ends * samplerate)) - origin
        first, last = max(first, 0), min(last, out.shape[0])
        if last - first < 2:
            continue

        # Phase runs off the document's clock, not the buffer's, so playing
        # a selection gives the same tone as playing the whole thing.
        time = (np.arange(first, last) + origin) / samplerate
        frequency = A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)
        tone = _loudness_gain(frequency) * _voice(frequency, time)
        ramp = min(fade, (last - first) // 2)
        if ramp:
            envelope = np.ones(last - first)
            envelope[:ramp] = np.linspace(0.0, 1.0, ramp)
            envelope[-ramp:] = np.linspace(1.0, 0.0, ramp)
            tone *= envelope
        out[first:last] += (amplitude * tone).astype(np.float32)[:, None]

    # Editing can stack more notes on one moment than detection ever would.
    return np.clip(out, -1.0, 1.0, out=out)


def merge_overlapping(notes: np.ndarray, index: int) -> np.ndarray:
    """Absorb into `notes[index]` anything at its pitch that it now overlaps.

    For correcting a melody by hand: the way to say "those two are really one
    note" is to drag them into each other.  Same pitch as well as same
    moment — two different pitches sharing a stretch of time are two things
    observed, not one note written twice, and merging them would have to
    throw one of the pitches away.

    The moved note takes the earliest start and latest end of everything it
    swallows, and merging cascades: pulled across three notes of its own
    pitch, it comes out as one.

    Touching exactly is not overlapping.  Detection hands back notes that
    abut, and those are two strikes of a note rather than one held.
    """
    notes = np.asarray(notes, dtype=np.float64).reshape(-1, 3)
    if not 0 <= index < len(notes):
        return notes

    begins, ends, number = notes[index]
    absorbed = np.zeros(len(notes), bool)
    absorbed[index] = True
    while True:
        # Pitches are whole semitones, so "within half of one" is the same
        # named pitch and survives any float untidiness.
        same_pitch = np.abs(notes[:, 2] - number) < 0.5
        overlapping = (
            (notes[:, 0] < ends) & (notes[:, 1] > begins) & same_pitch & ~absorbed
        )
        if not overlapping.any():
            break
        begins = min(begins, float(notes[overlapping, 0].min()))
        ends = max(ends, float(notes[overlapping, 1].max()))
        absorbed |= overlapping

    return np.concatenate([notes[~absorbed], [[begins, ends, number]]])


#: How far in from either end of a note the split is looked for.  A note's
#: own ends are its attack and its release, which are quiet for reasons that
#: have nothing to do with it having been played twice; a split found there
#: would leave a sliver and a note rather than two notes.
SPLIT_MARGIN = 0.1

#: How far either side of the note's own pitch is listened to, in cents.  Wide
#: enough for a voice's wobble, narrow enough to leave out the semitones
#: either side — their dips are not this note's business.
SPLIT_CENTS = 50.0

#: How finely the note is sampled looking for the dip.  Detection's own slice:
#: down where melodies live the analysis window runs to hundreds of
#: milliseconds, so a finer step resamples a smear rather than resolving it.
SPLIT_SLICE_SECONDS = SLICE_SECONDS

#: The gap left between the two halves, as a fraction of the note that was
#: split, taken evenly from either side of the split point.  Narrow enough
#: that it cannot reach either end: the split is at least `SPLIT_MARGIN` in,
#: which is more than half of this.
SPLIT_GAP = 1.0 / 16.0


def split_note(notes, index: int, cache=None, samplerate: int = 0) -> np.ndarray:
    """Break `notes[index]` in two, at the quietest moment inside it.

    For saying "that was really two notes".  Detection joins a run of one
    pitch unless the sound fades and comes back, so a pitch rearticulated
    without much of a dip — a tongued wind note, two syllables on one pitch —
    arrives as a single long note.  Where the division is, is a thing the
    recording knows and the pointer does not: there is a dip somewhere in the
    middle, and that is where the note should come apart.

    Looked for between `SPLIT_MARGIN` and 1 − `SPLIT_MARGIN` of the note's
    length, and only within `SPLIT_CENTS` of its own pitch, so that neither
    end's attack nor a neighbouring semitone decides where the note divides.

    With no analysis to read — still being built, or none at all — the note
    splits down the middle.  The gesture has to do something.

    Both halves keep the pitch, and they are parted by `SPLIT_GAP` of the
    original length, centred on the split: two notes rearticulated are two
    notes, and the silence between them was what gave the division away.
    """
    notes = np.asarray(notes, dtype=np.float64).reshape(-1, 3)
    if not 0 <= index < len(notes):
        return notes
    begins, ends, number = notes[index]
    if ends <= begins:
        return notes
    at = quietest_moment(cache, samplerate, begins, ends, number)
    inset = 0.5 * SPLIT_GAP * (ends - begins)
    return np.concatenate(
        [
            notes[:index],
            [[begins, at - inset, number], [at + inset, ends, number]],
            notes[index + 1 :],
        ]
    )


def quietest_moment(cache, samplerate, begins, ends, number) -> float:
    """When, within a note, its own pitch is faintest.  Its middle if unknown."""
    middle = 0.5 * (begins + ends)
    if cache is None or samplerate <= 0:
        return middle

    inset = SPLIT_MARGIN * (ends - begins)
    first, last = begins + inset, ends - inset
    step_frames = max(1.0, SPLIT_SLICE_SECONDS * samplerate)
    columns = int((last - first) * samplerate / step_frames)
    if columns < 2:
        return middle  # nothing to choose between

    rows = _cents_rows(cache.analyzer, number, SPLIT_CENTS)
    if rows is None:
        return middle  # the note is not in the analysed range at all
    low_row, high_row = rows

    start_frame = int(round(first * samplerate))
    levels = None
    for channel in range(cache.n_channels):
        whole = cache.columns(channel, start_frame, step_frames, columns)
        levels = whole if levels is None else np.maximum(levels, whole)
    if levels is None or levels.size == 0:
        return middle

    # The loudest row in the band speaks for the note: its energy sits in one
    # row or two, and averaging across the band would dilute it with whatever
    # lies beside it.  Left as the cache's intensity bytes rather than
    # converted to decibels — dB is a monotonic function of them, so the
    # quietest column is the same column either way.
    band = levels[low_row:high_row].max(axis=0)
    # Ties are not a corner case: the cache stores intensities as bytes, so a
    # steady note is commonly flat across the whole search, and a decayed one
    # sits on the floor for the rest of its length.  Among equally quiet
    # moments, the one nearest the middle — with nothing to choose between
    # them, halves of a size are the least surprising thing to hand back.
    # Times are the middles of their slices, that being the moment each
    # stands for.
    tied = np.flatnonzero(band == band.min())
    times = first + (tied + 0.5) * step_frames / samplerate
    return float(times[np.argmin(np.abs(times - middle))])


#: How far either side of a named pitch to look for where it was really sung.
#: A semitone: as far as either neighbour, which is where rounding to a key
#: will want to send it.
LEAN_CENTS = 100.0


def pitch_lean(cache, samplerate, begins, ends, number) -> float:
    """How far off its named pitch a note was sung, in semitones; NaN if unknown.

    Detection names a note by rounding, and the rounding throws away which
    way the singer leaned — which is just what deciding between the scale
    notes either side of it needs.  Measured afresh from the analysis: each
    slice's loudest row near the pitch, refined between rows, then averaged
    the way `_name_of` averages, over the slices near the middle.
    """
    if cache is None or samplerate <= 0:
        return float("nan")
    inset = SPLIT_MARGIN * (ends - begins)
    first, last = begins + inset, ends - inset
    step_frames = max(1.0, SLICE_SECONDS * samplerate)
    columns = int((last - first) * samplerate / step_frames)
    if columns < 1:
        return float("nan")

    analyzer = cache.analyzer
    rows = _cents_rows(analyzer, number, LEAN_CENTS)
    if rows is None or rows[1] - rows[0] < 3:
        return float("nan")
    low_row, high_row = rows

    start_frame = int(round(first * samplerate))
    levels = None
    for channel in range(cache.n_channels):
        whole = cache.columns(channel, start_frame, step_frames, columns)
        levels = whole if levels is None else np.maximum(levels, whole)
    if levels is None or levels.size == 0:
        return float("nan")

    band = _to_db(analyzer, levels[low_row:high_row].astype(np.float64))
    peak = np.argmax(band, axis=0)
    at = np.arange(band.shape[1])
    # A peak on the edge of the search is a neighbour's energy, not this
    # note's, and a quiet one is nothing at all.
    usable = (peak > 0) & (peak < len(band) - 1) & (band[peak, at] >= FLOOR_DB)
    if not usable.any():
        return float("nan")
    peak, at = peak[usable], at[usable]

    # Between rows by a parabola through the peak and its two neighbours:
    # outside the band of interest a row is half a semitone, coarser than
    # the lean being looked for.
    left, centre, right = band[peak - 1, at], band[peak, at], band[peak + 1, at]
    curve = left - 2.0 * centre + right
    shift = np.where(curve < 0, 0.5 * (left - right) / np.where(curve < 0, curve, 1.0), 0.0)
    frequency = analyzer.frequency_of_row(low_row + peak + np.clip(shift, -0.5, 0.5))
    semitones = 12.0 * np.log2(np.asarray(frequency) / A4_HZ) + A4_MIDI - number

    middle = float(np.median(semitones))
    near = semitones[np.abs(semitones - middle) <= PITCH_LATCH]
    return float(np.mean(near if len(near) else semitones))


def _cents_rows(analyzer, number: float, cents: float) -> tuple[int, int] | None:
    """The half-open row range within `cents` of a named pitch."""
    frequency = A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)
    centre = analyzer.row_of_frequency(frequency)
    if not 0 <= centre <= analyzer.n_rows - 1:
        return None
    low = analyzer.row_of_frequency(frequency * 2.0 ** (-cents / 1200.0))
    high = analyzer.row_of_frequency(frequency * 2.0 ** (cents / 1200.0))
    low_row = max(0, min(int(np.floor(low)), analyzer.n_rows - 1))
    high_row = max(low_row + 1, min(int(np.ceil(high)) + 1, analyzer.n_rows))
    return low_row, high_row


def _band_rows(analyzer) -> tuple[int, int] | None:
    """The half-open row range covering the band of interest."""
    low, high = analyzer.foi
    low_row = int(np.floor(analyzer.row_of_frequency(low)))
    high_row = int(np.ceil(analyzer.row_of_frequency(high))) + 1
    low_row = max(0, min(low_row, analyzer.n_rows - 1))
    high_row = max(low_row + 1, min(high_row, analyzer.n_rows))
    return (low_row, high_row) if high_row > low_row else None


def _to_db(analyzer, intensity: np.ndarray) -> np.ndarray:
    """Undo the byte scaling the cache stores intensities in."""
    span = analyzer.db_ceiling - analyzer.db_floor
    return analyzer.db_floor + (intensity / 255.0) * span


def _name_of(piece) -> float:
    """What to call a note, given the pitch of each of its slices.

    An average rather than a median, because vibrato does not spread the
    pitch evenly about its centre: a swing dwells at its extremes, so the
    track is two humps with a hollow between them, and a median lands on
    whichever hump won rather than in the middle where the note is.  The
    humps are not even the same size — constant-Q analyses the lower one
    through a longer window, which smears it and costs it slices.

    Averaged over the slices near the middle only, though.  The first and
    last slices of a note hold some of whatever came before and after, and
    an average is only as good as its outliers are few.
    """
    middle = float(np.median(piece))
    near = piece[np.abs(piece - middle) <= PITCH_LATCH]
    return float(np.round(np.mean(near if len(near) else piece)))


def _steady_pitch(semitones, loud_enough, window) -> np.ndarray:
    """The pitch track with the wobble taken out of it.

    A median over `window` slices, centred, and over sounding slices only so
    that silence between two notes does not drag either of them.
    """
    half = max(0, int(window) // 2)
    heard = np.where(loud_enough, np.asarray(semitones, dtype=float), np.nan)
    steady = np.array(semitones, dtype=float, copy=True)
    for index in range(len(steady)):
        if not loud_enough[index]:
            continue
        near = heard[max(index - half, 0) : index + half + 1]
        near = near[~np.isnan(near)]
        if len(near):
            steady[index] = float(np.median(near))
    return steady


def _settle(semitones, loud_enough, window, hold) -> tuple[np.ndarray, np.ndarray]:
    """Which note each slice belongs to, and what that note is called.

    Rounding every slice to a named pitch on its own is what breaks long
    sung notes into staccato.  A singer a little sharp of the note, with an
    ordinary semitone-wide vibrato, crosses the boundary between two names
    on every cycle, and one held note comes back as a stutter of two
    alternating ones — which is what it sounded like, slice by slice, and
    not at all what was sung.

    Two things stop that.  The track is smoothed first, so most of the wobble
    is gone before anything is rounded.  Then — the part that matters — a
    note is bounded by where it has *itself* been sitting rather than by the
    nearest name: the slices belong to it until the pitch leaves its running
    centre by more than `PITCH_LATCH` and stays away for `hold` slices.
    Nothing is rounded until the note is over, so a voice sitting squarely on
    the line between two names has no boundary to flicker across.

    A confirmed change is dated from the slice the pitch first moved, not
    from the slice it was believed, so waiting costs nothing in timing.
    """
    steady = _steady_pitch(semitones, loud_enough, window)
    labels = np.full(len(steady), -1, dtype=int)
    label = -1
    total = count = 0.0  # the run's centre so far
    since = None  # where the pitch first left it
    for index in range(len(steady)):
        if not loud_enough[index]:
            count, since = 0.0, None
            continue

        value = float(steady[index])
        if not count:
            label, total, count, since = label + 1, value, 1.0, None
        elif abs(value - total / count) > PITCH_LATCH:
            since = index if since is None else since
            if index - since + 1 >= hold:
                label += 1
                labels[since:index] = label  # it began when it first moved
                total, count = float(np.sum(steady[since : index + 1])), float(
                    index - since + 1
                )
                since = None
            else:
                total, count = total + value, count + 1
        else:
            total, count, since = total + value, count + 1, None
        labels[index] = label
    return labels, steady


def _join(labels, decibels, loud_enough, reattack_db) -> list[tuple[int, int]]:
    """Runs of one pitch, broken wherever one was struck again.

    Struck again means the sound faded and then came back: a rise on its own
    is just the attack, which the analysis spreads over several slices.
    """
    notes: list[tuple[int, int]] = []
    first = None
    loudest = quietest = 0.0
    for index in range(len(labels)):
        if not loud_enough[index]:
            first = None
            continue

        level = decibels[index]
        if first is not None and labels[index] == labels[index - 1]:
            faded = loudest - quietest >= DECAY_DB
            back = level > quietest + reattack_db
            if not (faded and back):
                notes[-1] = (first, index)
                if level > loudest:
                    # Still climbing its own attack: raise the high-water
                    # mark, and with it the floor the next fade is judged by.
                    loudest = quietest = level
                elif level < quietest:
                    quietest = level
                continue

        first = index
        loudest = quietest = level
        notes.append((index, index))
    return notes
