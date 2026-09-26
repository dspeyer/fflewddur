#!/usr/bin/env python3
"""Check melody detection against something that is not itself.

Unit tests say whether detection still does what it did.  This says whether
it is *right*, which needs an answer from somewhere else:

  * for a real recording, a plain autocorrelation pitch track.  It is a poor
    melody detector — it octave-errors, it has no idea about bands of
    interest — but it is wrong in completely different ways, so where the two
    disagree is worth looking at.  Every real bug in detection so far was
    found by this disagreement and not by the test suite.

  * for synthesised singing, the answer is known by construction, and the
    interesting question is how the parameters trade against each other.  The
    sweep prints both sides of the trade: how many held notes survive intact
    (vibrato must not shatter them) against the shortest slurred note still
    told apart from its neighbour (smoothing must not merge them).

    packaging aside, this is the file to reach for when someone reports that
    detection "does the thing" again.

Usage:
    tools/melody_check.py                        # doreme.mp3 vs the oracle
    tools/melody_check.py FILE --foi 62,1000
    tools/melody_check.py --sweep                # synthetic parameter sweep
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from fflewddur.core.document import AudioDocument  # noqa: E402
from fflewddur.core.util import A4_HZ, A4_MIDI, note_name  # noqa: E402
from fflewddur.dsp import melody as M  # noqa: E402
from fflewddur.dsp.spectrogram import (  # noqa: E402
    SpectrogramAnalyzer,
    SpectrogramCache,
)

#: The recording Daniel supplied when synthetic voices kept reproducing the
#: symptom for the wrong reason.  A low male voice, F2 to G3, which the
#: default band of interest (from 125 Hz) does not cover — hence the --foi.
SAMPLE = "doreme.mp3"
SAMPLE_FOI = (62.0, 1000.0)


def hz_of(number: float) -> float:
    return A4_HZ * 2.0 ** ((number - A4_MIDI) / 12.0)


# --------------------------------------------------------------- the oracle


def autocorrelation_track(mono, rate, window=0.05, hop=0.02, low=70, high=400):
    """Pitch per frame in semitones, NaN where nothing is periodic enough."""
    span, step = int(window * rate), int(hop * rate)
    out = []
    for at in range(0, max(0, len(mono) - span), step):
        piece = mono[at : at + span]
        piece = piece - piece.mean()
        if np.sqrt((piece**2).mean()) < 1e-4:
            out.append(np.nan)
            continue
        correlation = np.correlate(piece, piece, "full")[span - 1 :]
        correlation /= correlation[0] + 1e-20
        first, last = int(rate / high), int(rate / low)
        best = int(np.argmax(correlation[first:last])) + first
        out.append(
            12 * np.log2((rate / best) / A4_HZ) + A4_MIDI
            if correlation[best] > 0.35
            else np.nan
        )
    return np.asarray(out), step / rate


def oracle_notes(mono, rate, least=0.25):
    """The autocorrelation track as notes, smoothed enough to be readable."""
    track, seconds = autocorrelation_track(mono, rate)
    steady = np.full_like(track, np.nan)
    for index in range(len(track)):
        near = track[max(index - 2, 0) : index + 3]
        near = near[~np.isnan(near)]
        if len(near) >= 3:
            steady[index] = np.median(near)

    notes, start, current = [], None, None
    for index, value in enumerate(np.append(steady, np.nan)):
        name = None if np.isnan(value) else int(round(float(value)))
        if name != current:
            if current is not None and (index - start) * seconds >= least:
                notes.append((start * seconds, index * seconds, float(current)))
            start, current = index, name
    return notes


# ------------------------------------------------------------ the real file


def check_file(path: Path, foi) -> None:
    document = AudioDocument.load(str(path))
    rate = document.samplerate
    analyzer = SpectrogramAnalyzer(rate, foi=foi)
    detected = M.detect_melody(
        SpectrogramCache(analyzer, document.samples), rate, 0, document.n_frames
    )
    oracle = oracle_notes(document.samples.mean(axis=1), rate)

    print(f"{path}  {document.n_frames / rate:.1f} s, band {foi[0]:.0f}-{foi[1]:.0f} Hz")
    lengths = [end - start for start, end, _ in detected.notes]
    floor = sum(1 for length in lengths if length <= M.MIN_NOTE_SECONDS + 1e-6)
    print(
        f"  detected {len(detected)} notes, median {np.median(lengths):.2f} s"
        f"  ({floor} at the {M.MIN_NOTE_SECONDS:.2f} s floor)"
    )
    print(f"  oracle   {len(oracle)} notes, median "
          f"{np.median([b - a for a, b, _ in oracle]):.2f} s")
    print()
    print("  detected                    nearest thing the oracle heard")
    for start, end, number in detected.notes:
        best, overlap = None, 0.0
        for begins, ends, other in oracle:
            shared = max(0.0, min(end, ends) - max(start, begins))
            if shared > overlap:
                best, overlap = (begins, ends, other), shared
        if best is None:
            match = "— nothing, so probably not a note"
        else:
            agrees = "" if abs(best[2] - number) < 0.5 else "   <-- DIFFERENT PITCH"
            match = (
                f"{note_name(int(best[2])):>4} {best[0]:5.2f} -> {best[1]:5.2f}{agrees}"
            )
        print(
            f"  {note_name(int(round(number))):>4} {start:5.2f} -> {end:5.2f}"
            f"  ({end - start:4.2f}s)   {match}"
        )
    print()
    print("  The oracle octave-errors and knows nothing of the band, so treat a")
    print("  disagreement as a question rather than a verdict.")


# ----------------------------------------------------------- synthetic voice


def held_note(
    number,
    start,
    end,
    seconds=4.0,
    rate=22050,
    detune=0.0,
    vibrato_cents=45.0,
    vibrato_hz=5.5,
    partials=(1.0, 0.7, 0.45, 0.3, 0.2),
):
    """A note sung and held: attack overshoot, vibrato in pitch and level.

    `detune` is how far off the named pitch the voice sits, in cents, which
    is what makes vibrato straddle the line between two note names.
    """
    time = np.arange(int(seconds * rate)) / rate
    samples = np.zeros((len(time), 1), np.float32)
    span = (time >= start) & (time < end)
    local = time[span] - start

    envelope = np.clip(local / 0.06, 0, 1) * np.clip((end - start - local) / 0.08, 0, 1)
    envelope *= 1 + 0.8 * np.exp(-local / 0.25)
    envelope *= 10 ** (3 / 20 * np.sin(2 * np.pi * vibrato_hz * local) / 2)

    cents = detune + vibrato_cents * np.sin(2 * np.pi * vibrato_hz * local)
    phase = 2 * np.pi * hz_of(number) * np.cumsum(2 ** (cents / 1200)) / rate
    for index, amplitude in enumerate(partials, start=1):
        samples[span, 0] += (amplitude * envelope * np.sin(index * phase)).astype(
            np.float32
        )
    return samples * 0.5


def analysed(samples, rate=22050, foi=(150.0, 1000.0)):
    """(cache, rate, frames), ready to detect against.

    Built once and reused across the whole parameter sweep: the analysis does
    not depend on any of the parameters being swept, and building it is by
    far the expensive part.
    """
    analyzer = SpectrogramAnalyzer(rate, foi=foi)
    return SpectrogramCache(analyzer, samples), rate, len(samples)


def detect(samples, rate=22050, foi=(150.0, 1000.0), **kwargs):
    cache, rate, frames = analysed(samples, rate, foi)
    return M.detect_melody(cache, rate, 0, frames, **kwargs)


def held_cases():
    """One analysed held note per vibrato rate, depth and detuning."""
    return [
        analysed(
            held_note(64, 0.5, 3.5, detune=detune, vibrato_cents=width,
                      vibrato_hz=rate_hz)
        )
        for rate_hz in (4.0, 4.5, 5.5, 6.5, 7.5)
        for detune in (-20, 0, 20, 35, 50)
        for width in (0, 30, 45, 60)
    ]


def legato_cases():
    """Analysed runs of six slurred notes, per note length."""
    cases = {}
    for length in (0.08, 0.10, 0.12, 0.16, 0.20, 0.30):
        for step in (1, 4):  # a semitone apart, and a major third
            total = 0.8 + 6 * length
            samples = np.zeros((int(total * 22050), 1), np.float32)
            at = 0.4
            for index in range(6):
                piece = held_note(
                    64 + step * (index % 2), at, at + length,
                    seconds=total, vibrato_cents=25,
                )
                samples += piece[: len(samples)]
                at += length  # butted up together, with no silence between
            cases.setdefault(length, []).append(analysed(samples))
    return cases


def held_intact(cases, **kwargs) -> tuple[int, int, int]:
    """(held note survived, nothing else detected either, cases).

    Two numbers because they fail for different reasons.  The first is the
    vibrato question these parameters govern: did one held note come back as
    one note, or shatter?  The second is stricter — nothing spurious anywhere
    — and where it alone fails, the culprit is an overtone winning a slice
    somewhere, which no amount of pitch smoothing will fix.
    """
    survived = clean = 0
    for cache, rate, frames in cases:
        found = M.detect_melody(cache, rate, 0, frames, **kwargs)
        whole = [n for n in found.notes if n[1] - n[0] > 2.5]
        survived += len(whole) == 1
        clean += len(whole) == 1 and len(found) == 1
    return survived, clean, len(cases)


def shortest_legato(cases, **kwargs) -> float | None:
    """Shortest slurred note still told apart from its neighbour."""
    for length in sorted(cases):
        if all(
            len(M.detect_melody(cache, rate, 0, frames, **kwargs)) == 6
            for cache, rate, frames in cases[length]
        ):
            return length
    return None


def sweep() -> None:
    print("Held notes kept whole, against the shortest slurred note resolved.")
    print("Both matter: vibrato must not shatter a held note, and smoothing")
    print("must not merge two quick ones.  Current settings marked.")
    print()
    print("  held  = the held note came back as one note (the vibrato question)")
    print("  clean = ...and nothing spurious anywhere else (an overtone problem,")
    print("          which these parameters cannot fix)")
    print("  (analysing the cases once, which is the slow part)")
    held, legato = held_cases(), legato_cases()
    print(f"\n{'smoothing':>9} {'hold':>6} | {'held':>9} {'clean':>9} | legato")
    for smoothing in (0.08, 0.10, 0.12, 0.16, 0.20):
        for hold in (0.02, 0.04, 0.08):
            kwargs = dict(
                pitch_smoothing_seconds=smoothing, pitch_hold_seconds=hold
            )
            survived, clean, total = held_intact(held, **kwargs)
            least = shortest_legato(legato, **kwargs)
            now = (
                "  <- now"
                if abs(smoothing - M.PITCH_SMOOTHING_SECONDS) < 1e-9
                and abs(hold - M.PITCH_HOLD_SECONDS) < 1e-9
                else ""
            )
            print(
                f"{smoothing:8.2f}s {hold:5.2f}s | {survived:3d}/{total:<5d} "
                f"{clean:3d}/{total:<5d} | {least if least else '> 0.30'}s{now}"
            )


def main(argv) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", nargs="?", help=f"audio to check, default {SAMPLE}")
    parser.add_argument("--foi", help="band of interest, LOW,HIGH in Hz")
    parser.add_argument("--sweep", action="store_true", help="synthetic sweep instead")
    args = parser.parse_args(argv[1:])

    if args.sweep:
        sweep()
        return 0

    path = Path(args.file or (Path(__file__).resolve().parent.parent / SAMPLE))
    if not path.exists():
        print(f"{path} is not there; pass a file to check", file=sys.stderr)
        return 1
    foi = (
        tuple(float(part) for part in args.foi.split(","))
        if args.foi
        else SAMPLE_FOI
    )
    check_file(path, foi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
