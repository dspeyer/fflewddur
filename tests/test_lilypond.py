"""Turning detected notes into a score."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.core.keys import Key  # noqa: E402
from fflewddur.core.lilypond import (  # noqa: E402
    LEAST_REST,
    VERSION,
    beat_of,
    spell_duration,
    spell_pitch,
    to_lilypond,
)

TESTS = []


def music(score: str) -> str:
    """Just the notes.

    The header comments, and the word "treble", contain r's that a naive
    search for rests happily finds.
    """
    body = score.split("\\clef", 1)[1].split("\n  }", 1)[0]
    lines = body.splitlines()[1:]  # the rest of the \clef line goes too
    return "\n".join(
        line for line in lines if not line.strip().startswith("\\")
    )


def test(fn):
    TESTS.append(fn)
    return fn


# ------------------------------------------------------------------- beat


@test
def test_the_commonest_time_between_starts_becomes_the_quarter():
    notes = [(0.0, 0.4, 60), (0.5, 0.9, 62), (1.0, 1.4, 64), (2.0, 3.0, 65)]
    assert abs(beat_of(notes) - 0.5) < 0.01, beat_of(notes)


@test
def test_staccato_is_judged_by_where_notes_start_not_how_long_they_last():
    """Short notes a half-second apart are quarters at 120, not sixteenths."""
    notes = [(index * 0.5, index * 0.5 + 0.15, 60) for index in range(8)]
    assert abs(beat_of(notes) - 0.5) < 0.01, beat_of(notes)


@test
def test_intervals_that_are_merely_close_still_count_as_the_same():
    """Nobody sings four notes exactly a beat apart."""
    starts = [0.0, 0.46, 0.98, 1.46, 2.01, 3.0]
    notes = [(a, a + 0.3, 60) for a in starts]
    beat = beat_of(notes)
    assert 0.45 < beat < 0.56, f"{beat:.3f} is not the interval they mostly were"


@test
def test_a_few_held_notes_do_not_set_the_beat():
    """A tune of eighths with two long notes is a tune of eighths."""
    quick = [(index * 0.3, index * 0.3 + 0.25, 60) for index in range(8)]
    held = [(3.0, 4.2, 62), (4.5, 5.7, 64)]
    beat = beat_of(quick + held)
    assert abs(beat - 0.3) < 0.05, f"{beat:.3f}, not the 0.3 most of them are"


@test
def test_notes_out_of_order_are_measured_in_order():
    notes = [(1.0, 1.2, 64), (0.0, 0.2, 60), (1.5, 1.7, 65), (0.5, 0.7, 62)]
    assert abs(beat_of(notes) - 0.5) < 0.01, beat_of(notes)


@test
def test_one_note_is_measured_by_its_length():
    assert abs(beat_of([(1.0, 1.6, 60)]) - 0.6) < 1e-9


@test
def test_nothing_to_measure():
    assert beat_of([]) == 0.0
    assert beat_of([(1.0, 1.0, 60)]) == 0.0  # zero length


# --------------------------------------------------------------- duration


@test
def test_the_standard_note_values_are_spelled_as_themselves():
    for beats, want in (
        (4.0, "1"), (3.0, "2."), (2.0, "2"), (1.5, "4."), (1.0, "4"),
        (0.75, "8."), (0.5, "8"), (0.375, "16."), (0.25, "16"), (0.125, "32"),
    ):
        assert spell_duration(beats) == [want], f"{beats} -> {spell_duration(beats)}"


@test
def test_nothing_stranger_than_a_dot_is_used():
    """No triplets: every value is a power of two, or one and a half of one."""
    allowed = {"1", "2", "2.", "4", "4.", "8", "8.", "16", "16.", "32", "32."}
    for step in range(1, 400):
        for value in spell_duration(step * 0.02):
            assert value in allowed, f"{step * 0.02} gave {value}"


@test
def test_a_ragged_length_takes_the_nearest_value():
    assert spell_duration(0.97) == ["4"]
    assert spell_duration(1.1) == ["4"]
    assert spell_duration(1.4) == ["4."]
    assert spell_duration(1.9) == ["2"]


@test
def test_the_nearest_is_judged_by_ratio_not_by_difference():
    """An eighth out is a lot to a sixteenth and nothing to a whole note."""
    assert spell_duration(0.3) == ["16"], spell_duration(0.3)   # nearer 0.25
    assert spell_duration(3.9) == ["1"], spell_duration(3.9)    # nearer 4


@test
def test_longer_than_a_whole_note_is_tied_rather_than_shortened():
    assert spell_duration(5.0) == ["1", "4"]
    assert spell_duration(6.0) == ["1", "2"]
    assert spell_duration(8.0) == ["1", "1"]
    for beats in (5.0, 6.0, 7.5, 9.0):
        spelled = spell_duration(beats)
        total = sum({"1": 4.0, "2": 2.0, "2.": 3.0, "4": 1.0, "4.": 1.5,
                     "8": 0.5}[value] for value in spelled)
        # Rounded by ratio, like every other length, so the slack is a share
        # of the note rather than a fixed number of beats.
        assert 0.85 < total / beats < 1.15, f"{beats} spelled as {spelled}"


@test
def test_a_whisker_over_a_whole_note_is_still_a_whole_note():
    """Not a whole note tied to a thirty-second."""
    assert spell_duration(4.1) == ["1"]


@test
def test_nothing_at_all():
    assert spell_duration(0.0) == []
    assert spell_duration(-1.0) == []


# ------------------------------------------------------------------ pitch


@test
def test_middle_c_is_where_lilypond_puts_it():
    assert spell_pitch(60) == "c'", spell_pitch(60)
    assert spell_pitch(48) == "c"
    assert spell_pitch(36) == "c,"
    assert spell_pitch(72) == "c''"


@test
def test_the_black_keys_are_sharps():
    assert [spell_pitch(n) for n in range(60, 72)] == [
        "c'", "cis'", "d'", "dis'", "e'", "f'",
        "fis'", "g'", "gis'", "a'", "ais'", "b'",
    ]


@test
def test_the_black_keys_can_be_flats_instead():
    assert [spell_pitch(n, flats=True) for n in range(60, 72)] == [
        "c'", "des'", "d'", "ees'", "e'", "f'",
        "ges'", "g'", "aes'", "a'", "bes'", "b'",
    ]


@test
def test_the_score_is_spelled_the_way_it_was_asked_for():
    """Whatever the window is showing on screen, the export says the same."""
    notes = [(0.0, 0.5, 61), (0.5, 1.0, 63), (1.0, 1.5, 70)]
    sharp = music(to_lilypond(notes))
    flat = music(to_lilypond(notes, flats=True))
    assert "cis" in sharp and "des" not in sharp, sharp
    assert "des" in flat and "cis" not in flat, flat
    assert "bes" in flat and "ais" in sharp, (flat, sharp)


@test
def test_a_pitch_between_two_names_takes_the_nearer():
    assert spell_pitch(60.4) == "c'"
    assert spell_pitch(60.6) == "cis'"


# ------------------------------------------------------------------ score


@test
def test_a_plain_tune_comes_out_as_a_plain_tune():
    tune = [(0.0, 0.5, 60), (0.5, 1.0, 62), (1.0, 2.0, 64)]
    score = to_lilypond(tune)
    assert "c'4 d'4 e'2" in score, score
    assert f'\\version "{VERSION}"' in score
    assert "\\score {" in score and score.rstrip().endswith("}")


@test
def test_silence_between_notes_becomes_a_rest():
    # Three notes a half-second apart set the beat; the fourth comes a beat
    # late, and the beat it skipped is a quarter rest.
    tune = [(0.0, 0.5, 60), (0.5, 1.0, 62), (1.0, 1.5, 64), (2.0, 2.5, 65)]
    assert "r4" in music(to_lilypond(tune)), to_lilypond(tune)


@test
def test_a_gap_too_small_to_mean_anything_is_not_a_rest():
    """Detection trims each note's ends, so notes sung right up against one
    another arrive here slightly apart."""
    beat = 0.5
    gap = LEAST_REST * beat * 0.5
    tune = [(0.0, 0.5, 60), (0.5 + gap, 1.0 + gap, 62), (1.1, 1.6, 64)]
    assert "r" not in music(to_lilypond(tune)), to_lilypond(tune)


@test
def test_the_tempo_says_what_the_quarter_note_was():
    score = to_lilypond([(0.0, 0.5, 60), (0.5, 1.0, 62), (1.0, 1.5, 64)])
    assert "\\tempo 4 = 120" in score, score


@test
def test_a_low_voice_gets_a_bass_clef():
    low = [(index * 0.5, index * 0.5 + 0.5, 45) for index in range(4)]
    high = [(index * 0.5, index * 0.5 + 0.5, 72) for index in range(4)]
    assert "\\clef bass" in to_lilypond(low)
    assert "\\clef treble" in to_lilypond(high)


@test
def test_the_title_is_quoted_safely():
    score = to_lilypond([(0.0, 0.5, 60)], title='a "song" \\ thing')
    assert 'title = "a \\"song\\" \\\\ thing"' in score, score


@test
def test_a_given_beat_overrides_the_guess():
    tune = [(0.0, 0.5, 60), (0.5, 1.0, 62)]
    assert "c'8 d'8" in to_lilypond(tune, beat=1.0), to_lilypond(tune, beat=1.0)


@test
def test_it_asks_for_no_more_lilypond_than_it_needs():
    """Everything written here is 2.0-era but for the metronome mark, which
    is 2.16.  Claiming a later version only turns away older installs."""
    assert VERSION == "2.18.0", VERSION
    score = to_lilypond([(0.0, 0.5, 60), (1.0, 7.0, 62)], title="x")
    assert score.startswith(f'\\version "{VERSION}"'), score
    # If any of these grow a modern spelling, the claim above needs revisiting.
    for old in ("\\header", "\\score", "\\new Staff", "\\clef", "\\tempo",
                "\\layout", "\\midi"):
        assert old in score, f"{old} went missing"


@test
def test_an_empty_melody_still_gives_a_file():
    score = to_lilypond([])
    assert "\\score {" in score and "\\version" in score


@test
def test_notes_out_of_order_are_put_in_order():
    tune = [(1.0, 2.0, 64), (0.0, 1.0, 60)]
    score = to_lilypond(tune)
    assert score.index("c'") < score.index("e'"), score


@test
def test_a_tied_note_is_written_with_ties():
    score = to_lilypond([(0.0, 1.0, 60), (1.0, 7.0, 62)], beat=1.0)
    assert "d'1~ d'2" in score, score


# ------------------------------------------------------------ clipped dots


QUARTERS = [(0.0, 0.5, 60), (0.5, 1.0, 62), (1.0, 1.5, 64), (1.5, 2.0, 65)]


@test
def test_a_dotted_note_and_a_rest_a_third_its_length_are_one_longer_note():
    # A dotted quarter, an eighth's silence, then on the beat again.
    tune = QUARTERS + [(2.0, 2.75, 67), (3.0, 3.5, 65)]
    written = music(to_lilypond(tune, beat=0.5))
    assert "g'2 f'4" in written, written
    assert "4." not in written and "r" not in written, written


@test
def test_a_dotted_half_and_a_quarter_rest_are_a_whole_note():
    tune = QUARTERS + [(2.0, 3.5, 67), (4.0, 4.5, 65)]
    written = music(to_lilypond(tune, beat=0.5))
    assert "g'1 f'4" in written, written


@test
def test_a_tied_note_has_its_last_part_lengthened():
    tune = QUARTERS + [(2.0, 4.75, 67), (5.0, 5.5, 65)]
    written = music(to_lilypond(tune, beat=0.5))
    assert "g'1~ g'2 f'4" in written, written


@test
def test_a_dotted_note_keeps_a_rest_of_any_other_length():
    # A dotted quarter then a quarter rest: not a third, so both stay.
    tune = QUARTERS + [(2.0, 2.75, 67), (3.25, 3.75, 65)]
    written = music(to_lilypond(tune, beat=0.5))
    assert "g'4. r4 f'4" in written, written


@test
def test_a_plain_note_keeps_its_rest():
    tune = QUARTERS + [(2.0, 2.5, 67), (3.0, 3.5, 65)]
    written = music(to_lilypond(tune, beat=0.5))
    assert "g'4 r4 f'4" in written, written


# -------------------------------------------------------------------- key


@test
def test_a_key_puts_its_signature_on_the_staff():
    score = to_lilypond([(0, 0.5, 66)], key=Key.parse("F#", "minor"))
    assert "\\key fis \\minor" in score, score
    assert score.index("\\clef") < score.index("\\key"), "after the clef"
    assert "\\key" not in to_lilypond([(0, 0.5, 66)]), "and none without one"


@test
def test_a_key_spells_the_black_notes():
    f_major = Key.parse("F", "major")
    assert spell_pitch(70, flats=False, key=f_major) == "bes'"
    assert spell_pitch(63, flats=False, key=f_major) == "ees'", "a stray one, as a flat"
    assert spell_pitch(70, flats=True, key=Key.parse("B", "major")) == "ais'"


@test
def test_a_key_spells_past_the_white_notes_and_keeps_the_octave_right():
    # The seventh of C♯ major is B♯: sounds as C5, written in octave 4.
    assert spell_pitch(72, key=Key.parse("C#", "major")) == "bis'"
    # The fourth of G♭ major is C♭: sounds as B4, written in octave 5.
    assert spell_pitch(71, key=Key.parse("Gb", "major")) == "ces''"
    # And a double sharp: F𝄪 in G♯ major sounds as G.
    assert spell_pitch(67, key=Key.parse("G#", "major")) == "fisis'"


@test
def test_harmonic_minor_is_written_under_the_minor_signature():
    score = to_lilypond([(0, 0.5, 68)], key=Key.parse("A", "harmonic-minor"))
    assert "\\key a \\minor" in score
    assert "gis'" in music(score)


def main() -> int:
    failures = 0
    for fn in sorted(TESTS, key=lambda f: f.__name__):
        try:
            fn()
        except AssertionError as error:
            print(f"  FAIL {fn.__name__}: {error}")
            failures += 1
        else:
            print(f"  ok   {fn.__name__}")
    print("all passed" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
