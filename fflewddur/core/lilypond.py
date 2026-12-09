"""Writing detected notes out as LilyPond.

The notes come off the spectrogram as seconds and pitches, which is what was
sung; a score wants beats and note values, which is what was meant.  Getting
from one to the other needs a beat, and nothing here has detected one — so
the beat is taken to be whatever note length is most common, on the reasoning
that a tune is mostly made of its ordinary note, and that note is the one you
would call a quarter.

Everything is then rounded to the note values a score actually uses: the
powers of two and their dotted forms, and nothing stranger.  A performance
never lands on those exactly, and pretending otherwise with triplets and
quintuplets would spell out the performance's wobble rather than its rhythm.
"""

from __future__ import annotations

import numpy as np

from .util import A4_MIDI

#: Note values, as multiples of the beat, with how LilyPond spells them.
#: Dotted forms included, nothing divided by three.
DURATIONS: tuple[tuple[float, str], ...] = (
    (4.0, "1"),
    (3.0, "2."),
    (2.0, "2"),
    (1.5, "4."),
    (1.0, "4"),
    (0.75, "8."),
    (0.5, "8"),
    (0.375, "16."),
    (0.25, "16"),
    (0.1875, "32."),
    (0.125, "32"),
)

#: Nothing shorter than this, in beats, is worth a rest of its own — it is
#: the gap between two notes of a phrase, not silence anybody wrote.  It has
#: to clear the gap that detection itself leaves: each note's ends are
#: trimmed by a tenth, so two notes sung right up against each other arrive
#: here a fifth of a beat apart and must not be given a rest between them.
LEAST_REST = 0.3

#: How far apart two note lengths can be and still count as the same one when
#: looking for the commonest.  A ratio, not a difference: an eighth and a
#: quarter are as far apart as a quarter and a half.
SAME_LENGTH = 1.3

#: What the output claims to need.  Nothing here is new: the score is a
#: \header, a \score of one \new Staff, a \clef, absolute pitches, dotted
#: durations, r rests and ~ ties, all of which are 2.0-era.  The most recent
#: thing is \tempo 4 = N printing a metronome mark, which dates to 2.16.
#: Claiming a later version than the file needs only turns away people
#: running an older LilyPond.
VERSION = "2.18.0"

#: Without a key — nothing detects one; Round to Key is where one comes from —
#: there is nothing to settle how to spell a black note, so the caller says
#: which it wants and the default is sharps.  LilyPond's own names: -is for a
#: sharp, -es for a flat, with the two irregular ones (ees, aes) as LilyPond
#: writes them.
SHARP_NAMES = ("c", "cis", "d", "dis", "e", "f", "fis", "g", "gis", "a", "ais", "b")
FLAT_NAMES = ("c", "des", "d", "ees", "e", "f", "ges", "g", "aes", "a", "bes", "b")


def beat_of(notes) -> float:
    """The commonest note length in `notes`, in seconds.

    Commonest in the loose sense: each length is credited with every other
    length within `SAME_LENGTH` of it, and the winner speaks for its cluster.
    Sung notes of one written value vary by a good deal, so counting exact
    matches would find nothing.
    """
    lengths = np.asarray([end - start for start, end, _ in notes], dtype=float)
    lengths = np.sort(lengths[lengths > 0])
    if not len(lengths):
        return 0.0

    # Each length against every other; the one with most company wins.  The
    # lengths are sorted, so a tie goes to the shorter, which keeps a few
    # held notes from setting the beat for a tune that is mostly quick.
    ratios = lengths[:, None] / lengths[None, :]
    near = (ratios <= SAME_LENGTH) & (ratios >= 1.0 / SAME_LENGTH)
    best = int(np.argmax(near.sum(axis=1)))
    return float(np.median(lengths[near[best]]))


def spell_duration(beats: float) -> list[str]:
    """`beats` as note values to be tied together, longest first.

    Usually one value.  A note longer than a whole note has no single spelling
    and comes back as several to tie, rather than being quietly shortened.
    """
    if beats <= 0:
        return []
    spelled: list[str] = []
    remaining = float(beats)
    # Longer than a whole note has no single spelling.  The slack keeps a
    # note a shade over from picking up an absurd little tail to tie to.
    longest, shortest = DURATIONS[0][0], DURATIONS[-1][0]
    while remaining > longest + 2 * shortest:
        spelled.append(DURATIONS[0][1])
        remaining -= longest
    # Nearest by ratio rather than by difference: being an eighth out matters
    # more to a sixteenth than to a whole note.
    nearest = min(DURATIONS, key=lambda d: abs(np.log(remaining / d[0])))
    spelled.append(nearest[1])
    return spelled


def spell_pitch(number: float, flats: bool = False, key=None) -> str:
    """A MIDI note number as LilyPond spells it, in absolute octaves.

    With a `key`, spelled as that key spells it — B♭ in F major, A♯ in B
    major — and `flats` is not consulted.
    """
    whole = int(round(number))
    alter = 0
    if key is not None:
        letter, alter = key.spelling()[whole % 12]
        name = _lily_name(letter, alter)
    else:
        name = (FLAT_NAMES if flats else SHARP_NAMES)[whole % 12]
    # LilyPond's c' is middle C, which is MIDI 60; plain c is the octave
    # below it.  The octave goes by the letter, not the sound: B♯3 sounds as
    # C4 but is written in the octave below it.
    octave = (whole - alter) // 12 - 4
    return name + ("'" * octave if octave > 0 else "," * -octave)


def _lily_name(letter: str, alter: int) -> str:
    return letter.lower() + ("is" * alter if alter > 0 else "es" * -alter)


def key_signature(key) -> str:
    """LilyPond's \\key line for `key`, e.g. "\\key fis \\minor"."""
    return f"\\key {_lily_name(key.letter, key.alter)} \\{key.scale.lilypond_mode}"


def to_lilypond(
    notes,
    title: str = "",
    beat: float | None = None,
    flats: bool = False,
    key=None,
) -> str:
    """A LilyPond score for `notes`, as (start, end, midi) in seconds.

    `beat` overrides the note length taken to be a quarter; without one it is
    whatever length is commonest.  `flats` spells the black notes as flats
    rather than sharps — the same choice View ▸ Flat Note Names makes for what
    goes on screen, so a score agrees with the window it came from.  A `key`
    overrides it: the score gets that key signature, spelled to match.
    """
    notes = sorted((float(a), float(b), float(n)) for a, b, n in notes)
    beat = beat_of(notes) if beat is None else float(beat)
    if not notes or beat <= 0:
        return _wrap("", title, 0.0, "treble", key)

    written: list[str] = []
    previous_end = notes[0][0]
    for start, end, number in notes:
        gap = (start - previous_end) / beat
        if gap >= LEAST_REST:
            written.extend(f"r{value}" for value in spell_duration(gap))
        pitch = spell_pitch(number, flats, key)
        values = spell_duration((end - start) / beat)
        written.append("~ ".join(f"{pitch}{value}" for value in values))
        previous_end = end

    middle = float(np.median([n for _, _, n in notes]))
    clef = "bass" if middle < A4_MIDI - 9 else "treble"  # middle C
    return _wrap(_in_lines(written), title, beat, clef, key)


def _in_lines(written: list[str], per_line: int = 8) -> str:
    lines = [
        "    " + " ".join(written[at : at + per_line])
        for at in range(0, len(written), per_line)
    ]
    return "\n".join(lines)


def _wrap(body: str, title: str, beat: float, clef: str, key=None) -> str:
    tempo = int(round(60.0 / beat)) if beat > 0 else 0
    header = ""
    if title:
        header = f'\\header {{\n  title = "{_escaped(title)}"\n}}\n\n'
    marking = f"    \\tempo 4 = {tempo}\n" if tempo else ""
    signature = f"    {key_signature(key)}\n" if key is not None else ""
    return (
        f'\\version "{VERSION}"\n\n'
        "% Written by Fflewddur from a detected melody.\n"
        f"% One quarter note is {beat:.3f} s of the recording.\n"
        "% Bar lines fall where 4/4 puts them; no meter was detected.\n\n"
        f"{header}"
        "\\score {\n"
        "  \\new Staff {\n"
        f"    \\clef {clef}\n"
        f"{signature}"
        f"{marking}"
        f"{body}\n"
        "  }\n"
        "  \\layout { }\n"
        "  \\midi { }\n"
        "}\n"
    )


def _escaped(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')
