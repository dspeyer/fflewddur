"""Keys: parsing a tonic, spelling a scale, and rounding notes into it."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fflewddur.core.keys import LEAN_TRUSTED, SCALES, Key, parse_tonic  # noqa: E402

TESTS = []

C4, CS4, D4, E4, F4, FS4, G4, A4, B4, C5 = 60, 61, 62, 64, 65, 66, 67, 69, 71, 72


def test(fn):
    TESTS.append(fn)
    return fn


def spelled(key: Key) -> str:
    text = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "x"}
    return " ".join(letter + text[alter] for letter, alter in key.scale_spelling())


# ------------------------------------------------------------------ tonic


@test
def test_a_tonic_may_be_typed_several_ways():
    for typed in ("F#", "f#", "f♯", " F # "):
        assert parse_tonic(typed) == ("F", 1), typed
    for typed in ("Bb", "bb", "B♭"):
        assert parse_tonic(typed) == ("B", -1), typed
    assert parse_tonic("c") == ("C", 0)


@test
def test_rubbish_is_not_a_tonic():
    for typed in ("", "H", "C##", "Cb#", "do", "12"):
        try:
            parse_tonic(typed)
        except ValueError:
            continue
        raise AssertionError(f"{typed!r} was taken for a tonic")


@test
def test_major_and_minor_are_offered_first():
    assert [scale.id for scale in SCALES[:2]] == ["major", "minor"]


# --------------------------------------------------------------- spelling


@test
def test_a_scale_uses_each_letter_once():
    assert spelled(Key.parse("C", "major")) == "C D E F G A B"
    assert spelled(Key.parse("F", "major")) == "F G A Bb C D E"
    assert spelled(Key.parse("G#", "major")) == "G# A# B# C# D# E# Fx"
    assert spelled(Key.parse("Eb", "minor")) == "Eb F Gb Ab Bb Cb Db"
    assert spelled(Key.parse("A", "harmonic-minor")) == "A B C D E F G#"


@test
def test_a_pentatonic_is_spelled_as_its_parent_with_two_left_out():
    assert spelled(Key.parse("F#", "minor-pentatonic")) == "F# A B C# E"
    assert spelled(Key.parse("Bb", "major-pentatonic")) == "Bb C D F G"


@test
def test_the_same_pitch_in_two_spellings_is_two_keys():
    sharp, flat = Key.parse("F#", "major"), Key.parse("Gb", "major")
    assert sharp.pitch_classes == flat.pitch_classes
    assert sharp != flat
    assert not sharp.prefers_flats and flat.prefers_flats


@test
def test_a_stray_black_note_takes_the_signatures_accidental():
    assert Key.parse("F", "major").spelling()[3] == ("E", -1)   # E♭, not D♯
    assert Key.parse("D", "major").spelling()[10] == ("A", 1)   # A♯, not B♭


@test
def test_a_stray_white_note_keeps_its_plain_name():
    assert Key.parse("G", "major").spelling()[5] == ("F", 0)    # F♮, not E♯
    assert Key.parse("F", "major").spelling()[11] == ("B", 0)   # B♮, not C♭


@test
def test_a_key_survives_being_stored():
    key = Key.parse("Db", "dorian")
    assert Key.from_dict(key.to_dict()) == key
    assert key.to_dict() == {"tonic": "Db", "scale": "dorian"}


# --------------------------------------------------------------- rounding


@test
def test_a_note_in_the_key_stays_where_it_is():
    key = Key.parse("C", "major")
    for number in (C4, D4, E4, F4, G4, A4, B4, C5):
        assert key.nearest_in_key(number, lean=0.4) == number


@test
def test_a_clear_winner_wins_whatever_the_lean():
    # In A minor pentatonic (A C D E G), B is one from C and two from A.
    key = Key.parse("A", "minor-pentatonic")
    assert key.nearest_in_key(B4, lean=-0.4) == C5


@test
def test_a_tie_goes_the_way_it_was_sung():
    key = Key.parse("C", "major")
    assert key.nearest_in_key(CS4, lean=-0.3) == C4
    assert key.nearest_in_key(CS4, lean=+0.3) == D4


@test
def test_a_lean_too_small_to_trust_is_no_lean():
    key = Key.parse("C", "major")
    slight = LEAN_TRUSTED / 2
    assert key.nearest_in_key(CS4, lean=slight, previous=C4) == C4
    assert key.nearest_in_key(CS4, lean=-slight, previous=E4) == D4


@test
def test_with_no_lean_a_tie_goes_toward_the_note_before():
    key = Key.parse("C", "major")
    assert key.nearest_in_key(CS4, previous=E4) == D4
    assert key.nearest_in_key(CS4, previous=G4 - 12) == C4
    assert key.nearest_in_key(CS4) == C4, "and with nothing at all, down"


@test
def test_rounding_a_tune_judges_each_note_against_the_one_before_as_rounded():
    key = Key.parse("C", "major")
    notes = [(0.0, 0.5, E4), (0.5, 1.0, FS4), (1.0, 1.5, CS4)]
    rounded = key.round_notes(notes, [math.nan] * 3)
    # F♯ is a tie between F and G; after E, F.  C♯ then ties between C and
    # D, and is judged from that F: D.
    assert [n for _, _, n in rounded] == [E4, F4, D4], rounded
    assert [(a, b) for a, b, _ in rounded] == [(a, b) for a, b, _ in notes]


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
