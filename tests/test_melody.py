"""Melody detection tests.  `pytest`, or `python3 tests/test_melody.py`.

Built from synthesised playing where the answer is known: this pitch, for
that long, at that moment.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.core.util import A4_HZ, A4_MIDI, note_name
from fflewddur.dsp.melody import (
    MIN_NOTE_SECONDS,
    SLICE_SECONDS,
    SPLIT_MARGIN,
    _a_weighting_db,
    detect_melody,
    merge_overlapping,
    pitch_lean,
    quietest_moment,
    render_melody,
    split_note,
)
from fflewddur.dsp.spectrogram import SpectrogramAnalyzer, SpectrogramCache

RATE = 22050

#: The band the melody is expected in; detection only looks inside it.
FOI = (200.0, 900.0)


def midi_hz(number):
    return A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)


def played(notes, seconds=4.0, rate=RATE, decay=6.0, amplitude=0.6):
    """Audio of `notes` — (start, end, midi) — each plucked and decaying."""
    samples = np.zeros((int(seconds * rate), 1), np.float32)
    time = np.arange(len(samples)) / rate
    for start, end, number in notes:
        span = (time >= start) & (time < end)
        envelope = np.exp(-decay * (time[span] - start))
        samples[span, 0] += amplitude * envelope * np.sin(
            2 * np.pi * midi_hz(number) * time[span]
        )
    return samples


def analysed(samples, rate=RATE, foi=FOI):
    analyzer = SpectrogramAnalyzer(rate, foi=foi)
    return SpectrogramCache(analyzer, samples)


def detect(samples, rate=RATE, foi=FOI, **kwargs):
    cache = analysed(samples, rate, foi=foi)
    return detect_melody(cache, rate, 0, len(samples), **kwargs)


def as_names(melody):
    return [note_name(int(round(n))) for _, _, n in melody.notes]


# ------------------------------------------------------------------- pitch


def test_a_tune_comes_back_as_the_notes_that_were_played():
    tune = [(0.2, 0.8, 69), (1.0, 1.6, 72), (1.8, 2.4, 76), (2.6, 3.4, 74)]
    melody = detect(played(tune))
    assert as_names(melody) == ["A4", "C5", "E5", "D5"], as_names(melody)

    for (start, end, _), (want_start, want_end, _) in zip(melody.notes, tune):
        assert abs(start - want_start) < 0.12, f"started at {start:.2f}, not {want_start}"
        assert end > start, "a note has to last"


def test_pitches_are_rounded_to_named_ones():
    """A note played 30 cents flat is still that note."""
    flat = midi_hz(69) * 2 ** (-30 / 1200)
    time = np.arange(int(2.0 * RATE)) / RATE
    samples = (0.6 * np.sin(2 * np.pi * flat * time)).astype(np.float32)[:, None]
    melody = detect(samples)
    assert as_names(melody)[0] == "A4", as_names(melody)
    assert all(float(n).is_integer() for _, _, n in melody.notes), "whole semitones"


def test_only_the_band_of_interest_is_listened_to():
    """A loud note outside the band must not drown out the quiet one in it."""
    time = np.arange(int(2.0 * RATE)) / RATE
    inside = 0.3 * np.sin(2 * np.pi * midi_hz(69) * time)       # A4, in band
    outside = 0.9 * np.sin(2 * np.pi * midi_hz(93) * time)      # A6, above it
    samples = (inside + outside).astype(np.float32)[:, None]
    assert as_names(detect(samples))[0] == "A4", as_names(detect(samples))


# -------------------------------------------------------------- note length


def test_a_long_note_keeps_its_length():
    """The bug behind "long sung notes detect as staccato".

    A note's ends are trimmed by the analysis window, which down in the bass
    is most of a second -- longer than the note.  Trimming blind took every
    sung note down to the shortest note allowed, whatever it really was.
    """
    for number in (41, 45, 48, 52):  # F2 up to E3, where a man sings
        voice = held(number, 0.5, 1.4, vib_cents=30, seconds=2.5)
        melody = detect(voice, foi=(62.0, 1000.0))
        assert len(melody), f"{note_name(number)} was not found at all"
        longest = max(b - a for a, b, _ in melody.notes)
        assert longest > 0.45, (
            f"{note_name(number)} sung for 0.9 s came back as "
            f"{longest:.2f} s, of {len(melody)} notes"
        )


def test_a_note_is_never_reported_as_the_minimum_just_for_being_low():
    """The old rule collapsed anything shorter than its own analysis window
    to exactly MIN_NOTE_SECONDS, which at these pitches was every note."""
    voice = held(45, 0.5, 1.1, vib_cents=30, seconds=2.0)  # A2, 0.6 s
    melody = detect(voice, foi=(62.0, 1000.0))
    floor = [n for n in melody.notes if n[1] - n[0] <= MIN_NOTE_SECONDS + 1e-6]
    assert not floor, f"{len(floor)} note(s) pinned at the minimum length"


def test_the_trim_still_puts_a_plucked_note_where_it_was_played():
    """What the trim is for, and it has to keep doing it."""
    tune = [(0.2, 0.8, 69), (1.0, 1.6, 72), (1.8, 2.4, 76), (2.6, 3.4, 74)]
    melody = detect(played(tune))
    for (start, end, _), (want_start, want_end, _) in zip(melody.notes, tune):
        assert abs(start - want_start) < 0.10, f"started at {start:.2f}"
        # A plucked note decays into the floor, so it is heard as somewhat
        # shorter than it was played; what it must not do is collapse.
        share = (end - start) / (want_end - want_start)
        assert 0.6 < share < 1.25, (
            f"lasted {end - start:.2f} of {want_end - want_start:.2f}"
        )


# ----------------------------------------------------------------- vibrato


def held(number, start, end, detune=0.0, vib_cents=45.0, vib_hz=5.5,
         seconds=4.0, rate=RATE, partials=(1.0, 0.7, 0.45, 0.3, 0.2)):
    """A note sung and held: attack, vibrato in pitch and loudness, release.

    `detune` is how far off the named pitch the singer sits, in cents.
    """
    time = np.arange(int(seconds * rate)) / rate
    samples = np.zeros((len(time), 1), np.float32)
    span = (time >= start) & (time < end)
    local = time[span] - start

    envelope = np.clip(local / 0.06, 0, 1) * np.clip((end - start - local) / 0.08, 0, 1)
    envelope *= 1 + 0.8 * np.exp(-local / 0.25)          # the attack overshoots
    envelope *= 10 ** (3 / 20 * np.sin(2 * np.pi * vib_hz * local) / 2)

    cents = detune + vib_cents * np.sin(2 * np.pi * vib_hz * local)
    phase = 2 * np.pi * midi_hz(number) * np.cumsum(2 ** (cents / 1200)) / rate
    for index, amplitude in enumerate(partials, start=1):
        samples[span, 0] += (amplitude * envelope * np.sin(index * phase)).astype(
            np.float32
        )
    return samples * 0.5


def test_a_held_note_is_one_note_however_it_wobbles():
    """Rounding each slice on its own turned a three-second note into
    twenty staccato ones: vibrato is routinely wide enough to cross the line
    between two names, and a singer does not sit exactly on a name."""
    for detune in (-20, 0, 20, 35, 50):
        for vib in (0, 30, 45, 60):
            melody = detect(held(64, 0.5, 3.5, detune=detune, vib_cents=vib))
            long_ones = [n for n in melody.notes if n[1] - n[0] > 2.5]
            assert len(long_ones) == 1, (
                f"{detune:+d}c off with {vib}c vibrato came back as "
                f"{len(melody)} notes, {len(long_ones)} of them whole"
            )


def test_it_holds_up_over_the_range_of_vibrato_rates():
    """Four to seven wobbles a second is the usual range for a voice."""
    for rate_hz in (4.0, 4.5, 5.5, 6.5, 7.5):
        melody = detect(held(64, 0.5, 3.5, detune=20, vib_cents=45, vib_hz=rate_hz))
        assert len(melody) == 1, f"{rate_hz} Hz vibrato gave {len(melody)} notes"


def test_a_note_is_named_for_where_it_sat_not_where_it_swung():
    """Vibrato dwells at its extremes, so the pitch track is two humps with
    a hollow between; the name has to come from the middle of them."""
    for detune in (-20, 0, 20):
        melody = detect(held(64, 0.5, 3.5, detune=detune, vib_cents=60))
        assert as_names(melody)[0] == "E4", (
            f"sang E4 {detune:+d}c with wide vibrato, heard {as_names(melody)}"
        )


def test_separate_notes_are_still_separate():
    """Ironing out the wobble must not iron two notes into one."""
    for step in (1, 4):  # a semitone apart, and a major third
        tune = []
        start = 0.4
        for index in range(6):
            tune.append((start, start + 0.2, 64 + step * (index % 2)))
            start += 0.2  # slurred: no silence between them at all
        samples = np.zeros((int(4.0 * RATE), 1), np.float32)
        for begins, ends, number in tune:
            samples += held(number, begins, ends, vib_cents=25)[: len(samples)]
        melody = detect(samples)
        assert len(melody) == 6, (
            f"six slurred notes {step} semitone(s) apart came back as "
            f"{len(melody)}: {as_names(melody)}"
        )


def test_a_note_that_swells_and_fades_is_not_two_notes():
    """Messa di voce: a held note taken up and back down again."""
    time = np.arange(int(4.0 * RATE)) / RATE
    samples = np.zeros((len(time), 1), np.float32)
    span = (time >= 0.5) & (time < 3.5)
    local = time[span] - 0.5
    shape = -10.0 + 20.0 * np.sin(np.pi * local / 3.0)  # 20 dB up, then down
    envelope = 10 ** (shape / 20) * np.clip(local / 0.06, 0, 1)
    envelope *= np.clip((3.0 - local) / 0.08, 0, 1)
    phase = 2 * np.pi * midi_hz(64) * time[span]
    for index, amplitude in enumerate((1.0, 0.7, 0.45, 0.3, 0.2), start=1):
        samples[span, 0] += (amplitude * envelope * np.sin(index * phase)).astype(
            np.float32
        )
    melody = detect(samples * 0.5)
    assert len(melody) == 1, f"a swell came back as {len(melody)}: {as_names(melody)}"


def test_the_wobble_is_ironed_out_without_moving_the_note():
    """The smoothing is a median, which reproduces a real change of pitch at
    the slice it happened.  A mean would drag every boundary later."""
    tune = [(0.3, 0.9, 69), (1.2, 1.8, 74)]
    samples = np.zeros((int(3.0 * RATE), 1), np.float32)
    for begins, ends, number in tune:
        samples += held(number, begins, ends, seconds=3.0)[: len(samples)]
    melody = detect(samples)
    assert len(melody) == 2, f"{as_names(melody)}"
    for (start, _, _), (want, _, _) in zip(melody.notes, tune):
        assert abs(start - want) < 0.12, f"started at {start:.2f}, not {want}"


# --------------------------------------------------------------- overtones


def sung(number, start, end, partials, seconds=4.0, rate=RATE, decay=0.4):
    """A voice-like note: `partials` gives the level of each harmonic."""
    samples = np.zeros((int(seconds * rate), 1), np.float32)
    time = np.arange(len(samples)) / rate
    span = (time >= start) & (time < end)
    envelope = np.exp(-decay * (time[span] - start))
    for index, amplitude in enumerate(partials, start=1):
        samples[span, 0] += amplitude * envelope * np.sin(
            2 * np.pi * midi_hz(number) * index * time[span]
        )
    return samples


def test_a_fundamental_wins_over_its_own_louder_overtone():
    """Singing puts more energy in the second harmonic than the first."""
    # A3 at a quarter the strength of its octave and twelfth above it.
    voice = sung(57, 0.3, 2.5, partials=[0.12, 0.5, 0.35, 0.18, 0.1])
    assert as_names(detect(voice)) [:1] == ["A3"], as_names(detect(voice))


def test_it_holds_up_across_the_register():
    for number in (55, 60, 64, 67):
        voice = sung(number, 0.3, 2.2, partials=[0.1, 0.45, 0.3, 0.15])
        names = as_names(detect(voice))
        assert names and names[0] == note_name(number), (
            f"sang {note_name(number)}, heard {names[:3]}"
        )


def test_how_far_the_preference_for_roots_reaches():
    """Bounded on purpose: roots are preferred, not simply always chosen."""
    def heard_with_gap(gap_db):
        first = 0.5 * 10 ** (-gap_db / 20)
        voice = sung(57, 0.3, 2.2, partials=[first, 0.5, 0.33, 0.18, 0.1])
        return (as_names(detect(voice)) or [""])[0]

    # A fundamental well under its own second harmonic is still the note.
    assert heard_with_gap(15) == "A3", heard_with_gap(15)
    # Far enough under and the loud partial is, honestly, what is there.
    assert heard_with_gap(24) == "A4", heard_with_gap(24)


def test_amplitude_still_decides_when_it_is_not_close():
    """The backing tips a close call; it does not overrule a much louder row."""
    quiet_root = sung(57, 0.3, 2.2, partials=[0.02, 0.02, 0.02, 0.02])
    loud_alone = played([(0.3, 2.2, 76)], decay=0.4, amplitude=0.9)
    names = as_names(detect(quiet_root + loud_alone))
    assert names and names[0] == "E5", f"expected the loud one, heard {names[:3]}"


def test_a_pure_tone_is_not_dragged_down_an_octave():
    """Nothing above it to be the harmonic of, so it stays where it is."""
    time = np.arange(int(2.0 * RATE)) / RATE
    pure = (0.6 * np.sin(2 * np.pi * midi_hz(69) * time)).astype(np.float32)[:, None]
    assert as_names(detect(pure))[:1] == ["A4"], as_names(detect(pure))


# ------------------------------------------------------------------ joining


def test_a_decaying_note_is_one_note_not_many_slices():
    # A gentle decay, so the whole note stays above the detection floor and
    # this is testing the joining rather than the threshold.
    melody = detect(played([(0.3, 2.5, 69)], decay=1.0))
    assert len(melody) == 1, f"{len(melody)} notes: {melody.notes}"
    start, end, _ = melody.notes[0]
    assert end - start > 1.4, f"only held for {end - start:.2f} s"


def test_a_note_is_reported_where_it_was_played():
    """The analysis window smears an onset; the smear is taken back off."""
    melody = detect(played([(1.0, 2.0, 69)], decay=1.0))
    assert len(melody) == 1, melody.notes
    start, end, _ = melody.notes[0]
    assert abs(start - 1.0) < 0.1, f"started at {start:.2f}, not 1.0"
    assert abs(end - 2.0) < 0.2, f"ended at {end:.2f}, not 2.0"


def test_the_same_note_struck_twice_is_two_notes():
    """Nothing separates them but the second attack being louder."""
    melody = detect(played([(0.3, 1.2, 69), (1.2, 2.1, 69)]))
    names = as_names(melody)
    assert names == ["A4", "A4"], names
    first, second = melody.notes
    assert second[0] > first[0] + 0.5, f"second attack at {second[0]:.2f}"


def test_a_rise_within_one_note_does_not_split_it():
    """Slices wobble; only a real re-attack should break the run."""
    quiet_swell = played([(0.3, 2.0, 69)], decay=0.05)  # nearly level
    assert len(detect(quiet_swell)) <= 2, detect(quiet_swell).notes


def test_a_change_of_pitch_always_starts_a_new_note():
    melody = detect(played([(0.3, 1.0, 69), (1.0, 1.7, 71)]))
    assert as_names(melody) == ["A4", "B4"], as_names(melody)


# ----------------------------------------------------------------- silence


def test_silence_yields_no_notes():
    assert len(detect(np.zeros((RATE * 2, 1), np.float32))) == 0


def test_something_far_too_quiet_is_not_a_note():
    time = np.arange(int(2.0 * RATE)) / RATE
    whisper = (1e-4 * np.sin(2 * np.pi * midi_hz(69) * time)).astype(np.float32)
    assert len(detect(whisper[:, None])) == 0


def test_a_quiet_recording_is_still_read_as_a_tune():
    """Everything 40 dB down: relative to itself, it is the same tune."""
    tune = [(0.2, 0.9, 69), (1.1, 1.8, 72)]
    loud = detect(played(tune))
    quiet = detect(played(tune, amplitude=0.006))
    assert as_names(quiet) == as_names(loud) == ["A4", "C5"], as_names(quiet)


def test_gaps_between_notes_are_not_bridged():
    melody = detect(played([(0.2, 0.6, 69), (2.0, 2.6, 69)]))
    assert len(melody) == 2, melody.notes
    assert melody.notes[1][0] - melody.notes[0][1] > 0.8, "the rest is kept"


# ----------------------------------------------------------------- splitting


def struck_twice(pitch=69, gap=(1.9, 2.05), span=(0.5, 2.5), rate=RATE, **kwargs):
    """One steady pitch, sounding either side of `gap` and not during it."""
    return played(
        [(span[0], gap[0], pitch), (gap[1], span[1], pitch)],
        rate=rate,
        decay=0.0,
        **kwargs,
    )


def split_at(halves):
    """Where a split happened: the middle of the gap it left."""
    return 0.5 * (halves[0][1] + halves[1][0])


def test_a_note_comes_apart_where_the_sound_dips():
    """One pitch played twice with no silence the detector would notice.

    The dip is deliberately off-centre: a split that merely fell back to the
    middle of the note would look right against a gap that straddled it.
    """
    cache = analysed(struck_twice())  # silent 1.9 - 2.05, in a note of 0.5 - 2.5
    halves = split_note(np.array([[0.5, 2.5, 69]], float), 0, cache, RATE)
    assert len(halves) == 2, halves
    at = split_at(halves)
    assert 1.85 < at < 2.1, f"split at {at:.2f} s, not in the gap at 1.9-2.05"
    assert abs(at - 1.5) > 0.2, "that is the middle of the note, not the dip"


def test_both_halves_keep_the_pitch_and_the_outer_ends():
    cache = analysed(struck_twice())
    first, second = split_note(np.array([[0.5, 2.5, 69]], float), 0, cache, RATE)
    assert first[0] == 0.5 and second[1] == 2.5, (first, second)
    assert first[2] == 69 and second[2] == 69, (first, second)


def test_a_gap_is_left_between_the_halves():
    """A sixteenth of the original note, half of it either side of the split."""
    halves = split_note(np.array([[0.0, 2.0, 60]], float), 0)
    gap = halves[1][0] - halves[0][1]
    assert abs(gap - 2.0 / 16.0) < 1e-9, f"gap of {gap}, not an eighth of a second"
    at = 1.0  # no analysis, so the split is the middle
    assert abs((halves[0][1] + halves[1][0]) / 2 - at) < 1e-9, halves


def test_the_gap_scales_with_the_note_it_came_from():
    for length in (0.4, 2.0, 9.0):
        halves = split_note(np.array([[1.0, 1.0 + length, 60]], float), 0)
        gap = halves[1][0] - halves[0][1]
        assert abs(gap - length / 16.0) < 1e-9, f"{length} s note: gap {gap}"


def test_the_halves_do_not_merge_back():
    halves = split_note(np.array([[0.0, 2.0, 60]], float), 0)
    assert len(merge_overlapping(halves, 0)) == 2, "it put itself back together"


def test_the_gap_never_eats_either_end_of_the_note():
    """The split is a tenth in at least, and the gap reaches half as far."""
    cache = analysed(played([(0.5, 2.5, 69)]))  # decaying: the search runs late
    for begins, ends in ((0.5, 2.5), (1.0, 1.3), (0.0, 6.0)):
        halves = split_note(
            np.array([[begins, ends, 69]], float), 0, cache, RATE
        )
        assert halves[0][0] == begins and halves[1][1] == ends, halves
        assert halves[0][1] > halves[0][0], f"first half vanished: {halves}"
        assert halves[1][1] > halves[1][0], f"second half vanished: {halves}"


def test_only_this_note_s_own_pitch_decides_where_it_divides():
    """A dip somewhere else in the spectrum is not this note's business."""
    samples = struck_twice(69, gap=(1.95, 2.05))
    samples += struck_twice(62, gap=(0.95, 1.05))
    at = quietest_moment(analysed(samples), RATE, 0.5, 2.5, 69)
    assert abs(at - 2.0) < 0.15, f"split at {at:.2f} s; the 62 dips at 1.0"


def test_the_split_stays_clear_of_the_note_s_own_ends():
    """A plucked note is quietest as it dies away, which is not a division.

    So the margin has real work to do here: the search wants the far end, and
    what it must not be allowed to return is the last tenth of the note.
    """
    cache = analysed(played([(0.5, 2.5, 69)]))  # decaying, so quietest at 2.5
    at = quietest_moment(cache, RATE, 0.5, 2.5, 69)
    inset = SPLIT_MARGIN * 2.0
    assert at > 1.8, f"{at:.2f} s: it did not follow the decay at all"
    assert 0.5 + inset <= at <= 2.5 - inset, f"{at:.2f} s is in the outer tenth"


def test_with_no_analysis_to_read_the_note_splits_down_the_middle():
    halves = split_note(np.array([[1.0, 3.0, 60]], float), 0)
    assert abs(split_at(halves) - 2.0) < 1e-9, halves
    assert list(halves[0]) == [1.0, 1.9375, 60], halves
    assert list(halves[1]) == [2.0625, 3.0, 60], halves


def test_a_note_too_short_to_search_splits_down_the_middle():
    cache = analysed(played([(0.5, 2.5, 69)]))
    at = quietest_moment(cache, RATE, 1.0, 1.02, 69)
    assert abs(at - 1.01) < 1e-9, at


def test_a_note_with_no_dip_in_it_splits_into_halves_of_a_size():
    """Steady audio ties everywhere, and the cache quantises to bytes.

    The tie-break has to be the middle: taking the first of the equals would
    put every split on a featureless note at the 10% mark.
    """
    steady = played([(0.5, 2.5, 69)], decay=0.0)
    at = quietest_moment(analysed(steady), RATE, 0.5, 2.5, 69)
    assert abs(at - 1.5) < 0.1, f"{at:.2f} s is not the middle of 0.5-2.5"


def test_a_pitch_outside_the_analysed_range_splits_down_the_middle():
    cache = analysed(played([(0.5, 2.5, 69)]))
    at = quietest_moment(cache, RATE, 0.5, 2.5, 0)  # 8 Hz, under f_min
    assert abs(at - 1.5) < 1e-9, at


def test_the_other_notes_are_left_exactly_where_they_were():
    notes = np.array([[0.0, 1.0, 60], [2.0, 4.0, 62], [5.0, 6.0, 64]], float)
    out = split_note(notes, 1)
    assert len(out) == 4, out
    assert list(out[0]) == [0.0, 1.0, 60], out
    assert list(out[3]) == [5.0, 6.0, 64], out
    assert list(out[1]) == [2.0, 2.9375, 62] and list(out[2]) == [3.0625, 4.0, 62], out


def test_there_is_nothing_to_split():
    assert len(split_note(np.zeros((0, 3)), 0)) == 0
    one = np.array([[0.0, 1.0, 60]], float)
    for index in (-1, 1, 7):
        assert len(split_note(one, index)) == 1, index
    flat = np.array([[1.0, 1.0, 60]], float)  # no length to divide
    assert len(split_note(flat, 0)) == 1, split_note(flat, 0)


# ------------------------------------------------------------------ merging


def test_notes_dragged_into_each_other_become_one():
    notes = [[0.0, 1.0, 60], [0.9, 2.0, 60]]
    merged = merge_overlapping(np.array(notes, float), 0)
    assert len(merged) == 1, merged
    assert list(merged[0]) == [0.0, 2.0, 60], merged[0]


def test_different_pitches_overlapping_are_left_alone():
    """Two pitches over one stretch of time are two things, not one note."""
    notes = np.array([[0.0, 1.0, 60], [0.5, 2.0, 67]], float)
    for index in (0, 1):
        merged = merge_overlapping(notes, index)
        assert len(merged) == 2, f"dragged {index}: {merged}"
        assert sorted(merged[:, 2].tolist()) == [60, 67], merged

    # One semitone apart is still a different pitch.
    close = np.array([[0.0, 1.0, 60], [0.5, 2.0, 61]], float)
    assert len(merge_overlapping(close, 0)) == 2, merge_overlapping(close, 0)


def test_the_note_that_was_moved_keeps_its_pitch():
    notes = np.array([[0.0, 1.0, 60], [0.5, 2.0, 60]], float)
    assert merge_overlapping(notes, 0)[0][2] == 60


def test_touching_exactly_is_not_overlapping():
    """Detection abuts two strikes of a note; they are not one held note."""
    notes = np.array([[0.0, 1.0, 60], [1.0, 2.0, 60]], float)
    assert len(merge_overlapping(notes, 0)) == 2, merge_overlapping(notes, 0)


def test_merging_carries_on_through_a_chain():
    notes = np.array(
        [[0.0, 0.5, 60], [0.4, 0.9, 60], [0.8, 1.3, 60], [3.0, 3.5, 60]], float
    )
    merged = merge_overlapping(notes, 0)
    assert len(merged) == 2, merged
    swallowed = merged[merged[:, 0] < 2.0][0]
    assert list(swallowed) == [0.0, 1.3, 60], swallowed
    assert list(merged[merged[:, 0] > 2.0][0]) == [3.0, 3.5, 60], "the far one is left"


def test_a_chain_stops_at_a_different_pitch():
    """Only its own pitch is swallowed, even in the middle of a run."""
    notes = np.array(
        [[0.0, 0.5, 60], [0.4, 0.9, 67], [0.8, 1.3, 60]], float
    )
    merged = merge_overlapping(notes, 0)
    assert len(merged) == 3, f"the alien pitch blocks the chain: {merged}"


def test_a_note_swallowed_whole_disappears_into_the_other():
    notes = np.array([[0.0, 3.0, 60], [1.0, 2.0, 60]], float)
    merged = merge_overlapping(notes, 0)
    assert len(merged) == 1 and list(merged[0]) == [0.0, 3.0, 60], merged


def test_notes_that_do_not_touch_are_left_alone():
    notes = np.array([[0.0, 1.0, 60], [2.0, 3.0, 62]], float)
    merged = merge_overlapping(notes, 0)
    assert len(merged) == 2
    assert sorted(merged[:, 2].tolist()) == [60, 62]


def test_merging_copes_with_nothing_to_do():
    assert len(merge_overlapping(np.zeros((0, 3)), 0)) == 0
    one = np.array([[0.0, 1.0, 60]], float)
    assert len(merge_overlapping(one, 0)) == 1
    for index in (-1, 5):
        assert len(merge_overlapping(one, index)) == 1, index


# ----------------------------------------------------------------- playing


def test_notes_are_rendered_as_sine_tones_at_their_pitch():
    notes = [(0.5, 1.5, 69)]  # A4, a second of it
    audio = render_melody(notes, RATE, 0, 2 * RATE, channels=1)
    assert audio.shape == (2 * RATE, 1) and audio.dtype == np.float32

    body = audio[int(0.7 * RATE) : int(1.3 * RATE), 0]
    spectrum = np.abs(np.fft.rfft(body * np.hanning(len(body))))
    peak = np.fft.rfftfreq(len(body), 1 / RATE)[np.argmax(spectrum)]
    assert abs(peak - 440.0) < 5, f"peaked at {peak:.1f} Hz, not 440"


def test_it_is_quiet_where_no_note_is_playing():
    audio = render_melody([(1.0, 1.5, 69)], RATE, 0, 2 * RATE)
    assert np.all(np.abs(audio[: int(0.9 * RATE)]) < 1e-6), "silent before"
    assert np.all(np.abs(audio[int(1.6 * RATE) :]) < 1e-6), "and after"
    assert np.max(np.abs(audio)) > 0.2, "but not silent during"


def test_notes_are_faded_in_and_out():
    """A sine cut off mid-cycle clicks louder than the note itself."""
    audio = render_melody([(0.5, 1.5, 69)], RATE, 0, 2 * RATE)[:, 0]
    edge = int(0.5 * RATE)
    assert abs(audio[edge]) < 0.02, f"starts from nothing: {audio[edge]:.3f}"
    assert abs(audio[int(1.5 * RATE) - 1]) < 0.02, "and ends at nothing"


def test_the_rendering_sits_on_the_document_clock():
    """Asked for a window part-way along, the note lands where it belongs."""
    origin = int(1.0 * RATE)
    audio = render_melody([(1.5, 2.0, 69)], RATE, origin, RATE)
    quiet = np.abs(audio[:, 0]) < 1e-6
    assert quiet[: int(0.4 * RATE)].all(), "nothing in the first half second"
    assert not quiet[int(0.6 * RATE) : int(0.9 * RATE)].all(), "sounding after that"


def test_rendering_copes_with_nothing():
    assert render_melody([], RATE, 0, RATE).shape == (RATE, 1)
    assert np.all(render_melody([], RATE, 0, RATE) == 0)
    assert render_melody([(0.0, 1.0, 69)], RATE, 0, 0).shape == (0, 1)
    # A note entirely outside the window asked for.
    away = render_melody([(9.0, 9.5, 69)], RATE, 0, RATE)
    assert np.all(away == 0)


def test_stereo_gets_the_same_in_both_channels():
    audio = render_melody([(0.0, 1.0, 69)], RATE, 0, RATE, channels=2)
    assert audio.shape == (RATE, 2)
    assert np.array_equal(audio[:, 0], audio[:, 1])


def test_two_notes_at_once_are_summed_without_blowing_up():
    audio = render_melody([(0.0, 1.0, 60), (0.0, 1.0, 67)], RATE, 0, RATE)
    assert np.max(np.abs(audio)) <= 1.0, f"peaked at {np.max(np.abs(audio)):.2f}"
    assert np.max(np.abs(audio)) > 0.3, "both are audible"


def _energy_at(spectrum, bins, frequency, span=4):
    """Energy around `frequency`.  A single bin rarely lands on a partial."""
    centre = int(np.argmin(np.abs(bins - frequency)))
    window = spectrum[max(centre - span, 0) : centre + span + 1]
    return float(np.sqrt((window**2).sum()))


def _spectrum_of(number, rate=RATE):
    audio = render_melody([(0.0, 1.0, number)], rate, 0, rate)[:, 0]
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    return spectrum, np.fft.rfftfreq(len(audio), 1 / rate)


def _loudness_db(audio, rate=RATE):
    """Roughly how loud this sounds, overtones and the ear's bias counted in."""
    windowed = audio * np.hanning(len(audio))
    spectrum = np.abs(np.fft.rfft(windowed))
    frequency = np.fft.rfftfreq(len(audio), 1 / rate)
    frequency[0] = 1e-9
    weight = 10.0 ** (np.array([_a_weighting_db(f) for f in frequency]) / 20.0)
    return 20.0 * np.log10(np.sqrt(((spectrum * weight) ** 2).sum()) / len(audio))


def test_the_tune_is_as_loud_down_here_as_up_there():
    """A bare sine at 150 Hz sounds far quieter than one at 440 at the same
    amplitude, which read as the low notes fading out."""
    levels = {
        number: _loudness_db(render_melody([(0.0, 1.0, number)], RATE, 0, RATE)[:, 0])
        for number in range(48, 94, 2)  # C3 up to A6
    }
    spread = max(levels.values()) - min(levels.values())
    assert spread < 1.5, f"uneven across the register: {spread:.1f} dB"


def test_the_bottom_octave_is_helped_as_far_as_headroom_allows():
    """Correcting 55 Hz in full wants +20 dB, which there is no room for.
    It should still be much closer than an uncorrected sine would be."""
    reference = _loudness_db(render_melody([(0.0, 1.0, 69)], RATE, 0, RATE)[:, 0])
    low = _loudness_db(render_melody([(0.0, 1.0, 33)], RATE, 0, RATE)[:, 0])
    shortfall = reference - low
    assert 0 < shortfall < 10, f"{shortfall:.1f} dB down; a plain sine is ~21"


def test_no_single_note_clips():
    for number in range(21, 109):  # the whole piano
        audio = render_melody([(0.0, 0.2, number)], RATE, 0, RATE // 4)
        peak = float(np.abs(audio).max())
        assert peak <= 1.0, f"midi {number} peaks at {peak:.2f}"


def test_low_notes_lean_on_their_overtones_and_middle_ones_do_not():
    """A laptop speaker cannot move 60 Hz of air; given 120 and 180 the ear
    supplies the fundamental itself."""

    def partials(number, count=3):
        spectrum, bins = _spectrum_of(number)
        frequency = 440.0 * 2.0 ** ((number - 69) / 12.0)
        return [
            _energy_at(spectrum, bins, frequency * k) for k in range(1, count + 1)
        ]

    first, second, third = partials(69)
    assert second < first / 100 and third < first / 100, "A4 is a plain sine"

    first, second, third = partials(36)  # C2, 65 Hz
    assert second > first / 4, "down low the second partial is really there"
    assert third > first / 8, "and the third"
    assert first > second, "but the fundamental still leads, so the pitch reads"


def test_the_overtones_come_in_gradually():
    """No note should be audibly a different instrument from its neighbour."""

    def second_partial(number):
        spectrum, bins = _spectrum_of(number)
        frequency = 440.0 * 2.0 ** ((number - 69) / 12.0)
        return _energy_at(spectrum, bins, 2 * frequency) / _energy_at(
            spectrum, bins, frequency
        )

    ratios = [second_partial(n) for n in range(30, 62)]
    assert all(a >= b - 1e-6 for a, b in zip(ratios, ratios[1:])), "rises going down"
    steps = [abs(a - b) for a, b in zip(ratios, ratios[1:])]
    assert max(steps) < 0.05, f"a jump of {max(steps):.2f} between neighbours"


def test_a_pile_of_notes_stays_inside_full_scale():
    """Detection is monophonic, but editing can stack notes as it likes."""
    notes = [(0.0, 1.0, pitch) for pitch in range(60, 73)]
    audio = render_melody(notes, RATE, 0, RATE)
    assert np.max(np.abs(audio)) <= 1.0, f"peaked at {np.max(np.abs(audio)):.2f}"


def test_a_tone_is_the_same_whether_or_not_the_window_starts_at_it():
    """Playing a selection must not re-phase the note it starts inside.

    Only past the ramps: a note cut off by the window gets its own fade in,
    which is the point of the fade.
    """
    whole = render_melody([(0.0, 2.0, 69)], RATE, 0, 2 * RATE)
    part = render_melody([(0.0, 2.0, 69)], RATE, RATE, RATE)
    margin = int(0.05 * RATE)
    assert np.allclose(whole[RATE + margin : -margin], part[margin:-margin],
                       atol=1e-6)


# ------------------------------------------------------------------- edges


def test_nothing_to_work_with_gives_nothing_back():
    cache = analysed(played([(0.2, 1.0, 69)]))
    for args in (
        (None, RATE, 0, RATE),            # no analysis yet
        (cache, RATE, 100, 100),          # empty range
        (cache, RATE, 500, 100),          # backwards
        (cache, 0, 0, RATE),              # nonsense rate
        (cache, RATE, 0, 3),              # too short for one slice
    ):
        assert len(detect_melody(*args)) == 0, args


def test_notes_come_out_in_order_and_within_the_range_asked_for():
    samples = played([(0.3, 1.0, 69), (1.2, 1.9, 72), (2.1, 2.8, 76)])
    cache = analysed(samples)
    first, last = int(1.0 * RATE), int(2.6 * RATE)
    melody = detect_melody(cache, RATE, first, last)
    starts = [n[0] for n in melody.notes]
    assert starts == sorted(starts)
    assert all(n[0] >= 1.0 - SLICE_SECONDS for n in melody.notes), melody.notes
    assert all(n[1] <= 2.6 + SLICE_SECONDS for n in melody.notes), melody.notes


def test_pitch_lean_says_which_way_a_note_was_sung():
    """What rounding to a key needs to break its ties: the sign, reliably."""
    for number, foi in ((69, FOI), (45, FOI)):  # inside the band, and below it
        for cents in (-30, -20, 20, 30):
            samples = played([(0.2, 1.4, number + cents / 100)], seconds=1.6, decay=1.0)
            lean = pitch_lean(analysed(samples, foi=foi), RATE, 0.2, 1.4, number)
            assert np.sign(lean) == np.sign(cents), (number, cents, lean)
            assert abs(lean * 100 - cents) < 15, (number, cents, lean)


def test_pitch_lean_of_nothing_is_unknown():
    silence = np.zeros((RATE, 1), np.float32)
    assert np.isnan(pitch_lean(analysed(silence), RATE, 0.1, 0.9, 69))
    assert np.isnan(pitch_lean(None, RATE, 0.1, 0.9, 69))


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
