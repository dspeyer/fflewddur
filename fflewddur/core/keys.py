"""Keys: which pitches belong, how to spell them, and rounding into one.

A key here is a tonic and a scale.  It answers two questions the rest of the
program could not: which of the twelve semitones a tune is allowed, and which
of a black note's two names to write.  The second is what a key signature is
for, and the reason the sharps-or-flats switch elsewhere is only a fallback.

Spelling goes by letters, not by pitch class: the seventh degree of G♯ major
is F𝄪, not G, because a scale uses each letter once.  So every scale is spelled
through a seven-note parent — itself, for the diatonic ones; major or minor
for the pentatonics, which leave two of their parent's letters unused.

No GTK.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

#: The naturals, as semitones above C, in letter order from C.
LETTERS = "CDEFGAB"
NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

#: How each kind of accidental is written when a tonic is displayed.
ACCIDENTAL_TEXT = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "x"}


@dataclass(frozen=True)
class Scale:
    id: str
    label: str
    #: Semitones above the tonic.
    steps: tuple[int, ...]
    #: The seven-note scale this one is spelled through and whose signature
    #: it is written under — itself, when it has seven notes.
    parent: tuple[int, ...]
    #: The mode LilyPond's \key is given.  Harmonic and melodic minor are
    #: written under the plain minor signature, as they are on paper, with
    #: their raised degrees as accidentals.
    lilypond_mode: str


_MAJOR = (0, 2, 4, 5, 7, 9, 11)
_MINOR = (0, 2, 3, 5, 7, 8, 10)

#: In the order the dialog offers them: the two everybody wants first, then
#: minor's variants, the church modes, and the pentatonics.
SCALES: tuple[Scale, ...] = (
    Scale("major", "Major", _MAJOR, _MAJOR, "major"),
    Scale("minor", "Minor", _MINOR, _MINOR, "minor"),
    Scale("harmonic-minor", "Harmonic minor", (0, 2, 3, 5, 7, 8, 11), (0, 2, 3, 5, 7, 8, 11), "minor"),
    Scale("melodic-minor", "Melodic minor (ascending)", (0, 2, 3, 5, 7, 9, 11), (0, 2, 3, 5, 7, 9, 11), "minor"),
    Scale("dorian", "Dorian", (0, 2, 3, 5, 7, 9, 10), (0, 2, 3, 5, 7, 9, 10), "dorian"),
    Scale("phrygian", "Phrygian", (0, 1, 3, 5, 7, 8, 10), (0, 1, 3, 5, 7, 8, 10), "phrygian"),
    Scale("lydian", "Lydian", (0, 2, 4, 6, 7, 9, 11), (0, 2, 4, 6, 7, 9, 11), "lydian"),
    Scale("mixolydian", "Mixolydian", (0, 2, 4, 5, 7, 9, 10), (0, 2, 4, 5, 7, 9, 10), "mixolydian"),
    Scale("locrian", "Locrian", (0, 1, 3, 5, 6, 8, 10), (0, 1, 3, 5, 6, 8, 10), "locrian"),
    Scale("major-pentatonic", "Major pentatonic", (0, 2, 4, 7, 9), _MAJOR, "major"),
    Scale("minor-pentatonic", "Minor pentatonic", (0, 3, 5, 7, 10), _MINOR, "minor"),
)
SCALE_BY_ID = {scale.id: scale for scale in SCALES}

#: The modes LilyPond's \key understands, by the signature each one implies:
#: semitones above the tonic, used to tell a sharp key from a flat one.
_SIGNATURE_STEPS = {
    "major": _MAJOR,
    "minor": _MINOR,
    "dorian": SCALE_BY_ID["dorian"].steps,
    "phrygian": SCALE_BY_ID["phrygian"].steps,
    "lydian": SCALE_BY_ID["lydian"].steps,
    "mixolydian": SCALE_BY_ID["mixolydian"].steps,
    "locrian": SCALE_BY_ID["locrian"].steps,
}

#: A lean smaller than this, in semitones, is not trusted to pick a side: the
#: measurement is good to about this much, so anything less is as likely
#: the analysis as the singer.
LEAN_TRUSTED = 0.1

_TONIC = re.compile(r"^\s*([A-Ga-g])\s*(#|♯|b|♭)?\s*$")


def parse_tonic(text: str) -> tuple[str, int]:
    """("F", 1) for "F#", "f♯" or "f #"; ValueError for anything else.

    One accidental at most: nobody means to type a key of D double-flat, and
    a stray second character is likelier a typo than a request for one.
    """
    match = _TONIC.match(text)
    if match is None:
        raise ValueError(f"{text.strip()!r} is not a note name")
    letter = match.group(1).upper()
    alter = {None: 0, "#": 1, "♯": 1, "b": -1, "♭": -1}[match.group(2)]
    return letter, alter


@dataclass(frozen=True)
class Key:
    """A tonic, spelled — F♯ and G♭ are different keys on paper — and a scale."""

    letter: str
    alter: int
    scale_id: str

    @classmethod
    def parse(cls, tonic: str, scale_id: str) -> "Key":
        if scale_id not in SCALE_BY_ID:
            raise ValueError(f"no scale called {scale_id!r}")
        letter, alter = parse_tonic(tonic)
        return cls(letter, alter, scale_id)

    @property
    def scale(self) -> Scale:
        return SCALE_BY_ID[self.scale_id]

    @property
    def tonic(self) -> str:
        """The tonic as typed back to somebody: "F#", "Bb", "C"."""
        return self.letter + ACCIDENTAL_TEXT[self.alter]

    @property
    def tonic_class(self) -> int:
        return (NATURAL[self.letter] + self.alter) % 12

    def __str__(self) -> str:
        return f"{self.tonic} {self.scale.label.lower()}"

    @property
    def pitch_classes(self) -> frozenset[int]:
        return frozenset((self.tonic_class + step) % 12 for step in self.scale.steps)

    def contains(self, number: float) -> bool:
        return int(round(number)) % 12 in self.pitch_classes

    # -- spelling ------------------------------------------------------

    def scale_spelling(self) -> list[tuple[str, int]]:
        """The scale's own notes as (letter, alteration), tonic first."""
        spelled = _spell_seven(self.letter, self.tonic_class, self.scale.parent)
        wanted = set(self.scale.steps)
        return [note for step, note in zip(self.scale.parent, spelled) if step in wanted]

    @property
    def prefers_flats(self) -> bool:
        """Whether the signature this is written under has flats in it."""
        steps = _SIGNATURE_STEPS[self.scale.lilypond_mode]
        return sum(alter for _, alter in _spell_seven(self.letter, self.tonic_class, steps)) < 0

    def spelling(self) -> dict[int, tuple[str, int]]:
        """Every pitch class as (letter, alteration), as this key writes it.

        The parent scale's seven come from the scale.  The other five are
        chromatic: a white key keeps its plain name (F in G major is F♮), and
        a black one takes the sharp or flat that matches the signature — a
        stray note in F major is E♭, not D♯.
        """
        spelled = {
            (NATURAL[letter] + alter) % 12: (letter, alter)
            for letter, alter in _spell_seven(self.letter, self.tonic_class, self.scale.parent)
        }
        flats = self.prefers_flats
        by_class = {natural: letter for letter, natural in NATURAL.items()}
        for pitch_class in range(12):
            if pitch_class in spelled:
                continue
            if pitch_class in by_class:
                spelled[pitch_class] = (by_class[pitch_class], 0)
            elif flats:
                spelled[pitch_class] = (by_class[(pitch_class + 1) % 12], -1)
            else:
                spelled[pitch_class] = (by_class[(pitch_class - 1) % 12], 1)
        return spelled

    # -- rounding ------------------------------------------------------

    def nearest_in_key(self, number: float, lean: float = math.nan, previous: float | None = None) -> float:
        """`number` if it is in the key, else the closest pitch that is.

        A note outside major or minor is a semitone from the scale on both
        sides, so ties are the ordinary case, not a corner one.  `lean` is how
        far off its named pitch the note was really sung, in semitones —
        the rounding that named it threw that away, and it says which way
        the singer was headed.  Without a lean, the side nearer the note
        before wins, on the reasoning that a line moves by step; without
        that either, down.  A lean too small to trust counts as none.
        """
        whole = int(round(number))
        if self.contains(whole):
            return float(whole)
        below = next(whole - d for d in range(1, 12) if self.contains(whole - d))
        above = next(whole + d for d in range(1, 12) if self.contains(whole + d))
        trusted = math.isfinite(lean) and abs(lean) >= LEAN_TRUSTED
        sung = whole + (max(-0.5, min(0.5, lean)) if trusted else 0.0)
        down, up = sung - below, above - sung
        if down != up:
            return float(below if down < up else above)
        if previous is not None and abs(previous - above) < abs(previous - below):
            return float(above)
        return float(below)

    def round_notes(self, notes, leans=None):
        """Every note pulled into the key; `notes` as (start, end, number) rows.

        Leans are per note, NaN where nothing could be measured.  The note
        before is taken as it was rounded, since that is what the listener
        will hear it against.
        """
        rounded = []
        previous = None
        for index, (start, end, number) in enumerate(notes):
            lean = math.nan if leans is None else float(leans[index])
            number = self.nearest_in_key(number, lean, previous)
            rounded.append((float(start), float(end), number))
            previous = number
        return rounded

    # -- storage -------------------------------------------------------

    def to_dict(self) -> dict:
        return {"tonic": self.tonic, "scale": self.scale_id}

    @classmethod
    def from_dict(cls, data) -> "Key":
        if not isinstance(data, dict):
            raise ValueError("a key is an object with a tonic and a scale")
        tonic, scale_id = data.get("tonic"), data.get("scale")
        if not isinstance(tonic, str) or not isinstance(scale_id, str):
            raise ValueError("a key is an object with a tonic and a scale")
        return cls.parse(tonic, scale_id)


def _spell_seven(letter: str, tonic_class: int, steps) -> list[tuple[str, int]]:
    """A seven-note scale, one letter per degree, starting from `letter`."""
    start = LETTERS.index(letter)
    spelled = []
    for degree, step in enumerate(steps):
        name = LETTERS[(start + degree) % 7]
        alter = (tonic_class + step - NATURAL[name]) % 12
        spelled.append((name, alter - 12 if alter > 6 else alter))
    return spelled
