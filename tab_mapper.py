"""Instrument definitions, smart transposition and fret-path optimisation.

This is the core engine. Given transcribed notes (seconds + MIDI pitch) it:

1. applies a manual semitone transposition,
2. chooses a global octave shift (and folds remaining outliers) so the part sits
   inside - and comfortably within - the target instrument's range,
3. groups simultaneous notes into chord events and snaps them to a rhythmic grid,
4. enumerates every physically playable string/fret assignment for each event,
5. picks the globally cheapest path through those assignments with a
   Viterbi-style dynamic program that minimises hand movement and avoids
   impossible stretches.

Conventions
-----------
* Pitches are MIDI numbers (60 = middle C = "C4"), i.e. *sounding* pitch.
* Tunings are listed the way musicians name them: from the highest-numbered
  string down to string 1, e.g. guitar ``E2 A2 D3 G3 B3 E4``, ukulele
  ``G4 C4 E4 A4``, banjo ``g4 D3 G3 B3 D4``. Internally ``string index 0`` is
  the first entry of that list. Tab lines are drawn with string 1 on top.
"""
from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from transcriber import NoteEvent, Riff2TabError

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NOTE_RE = re.compile(r"^\s*([A-Ga-g])\s*([#\u266fb\u266d]?)\s*(-?\d+)\s*$")

CUSTOM_TUNING = "Custom..."
COMFORT_FRET = 12  # frets up to here count as the "comfortable" register


class MappingError(Riff2TabError):
    """Raised for invalid mapping parameters (bad tuning, time signature...)."""


# --------------------------------------------------------------------------- #
# Note names
# --------------------------------------------------------------------------- #
def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[int(midi) % 12]}{int(midi) // 12 - 1}"


def pitch_class_name(midi: int) -> str:
    return NOTE_NAMES[int(midi) % 12]


def name_to_midi(text: str) -> int:
    m = _NOTE_RE.match(text)
    if not m:
        raise MappingError(
            f"'{text}' is not a valid note name. Use a letter, optional # or b, and an octave number, e.g. E2, F#3, Bb1."
        )
    letter, acc, octave = m.group(1).upper(), m.group(2), int(m.group(3))
    pc = _LETTER_PC[letter] + (1 if acc in ("#", "\u266f") else -1 if acc in ("b", "\u266d") else 0)
    midi = (octave + 1) * 12 + pc
    if not 0 <= midi <= 127:
        raise MappingError(f"Note '{text}' is outside the MIDI range.")
    return midi


def parse_tuning(text: str, n_strings: int) -> Tuple[int, ...]:
    """Parse e.g. ``"D2 A2 D3 G3 B3 E4"`` (highest-numbered string first)."""
    tokens = [t for t in re.split(r"[\s,;]+", (text or "").strip()) if t]
    if len(tokens) != n_strings:
        raise MappingError(
            f"Custom tuning needs exactly {n_strings} notes (found {len(tokens)}). "
            "List them from the highest-numbered string to string 1 with octave numbers, "
            "e.g. 'E2 A2 D3 G3 B3 E4'."
        )
    return tuple(name_to_midi(t) for t in tokens)


# --------------------------------------------------------------------------- #
# Instruments
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Instrument:
    key: str
    label: str
    kind: str                                   # "fretted" | "keyboard"
    tunings: Dict[str, Tuple[int, ...]]
    default_tuning: str
    max_fret: int = 22
    nut_offsets: Tuple[int, ...] = ()           # per string; >0 for short strings (banjo 5th)
    gm_program: int = 25                        # General MIDI program (0-based)
    low: int = 21                               # keyboard range
    high: int = 108
    split_point: int = 60                       # keyboard hand split (>= goes to right hand)
    legend: str = ""

    @property
    def is_keyboard(self) -> bool:
        return self.kind == "keyboard"

    @property
    def n_strings(self) -> int:
        return len(self.tunings[self.default_tuning])

    @property
    def supports_custom_tuning(self) -> bool:
        return not self.is_keyboard

    def tuning_choices(self) -> List[str]:
        names = list(self.tunings)
        return names + ([CUSTOM_TUNING] if self.supports_custom_tuning else [])


INSTRUMENTS: Dict[str, Instrument] = {
    "guitar": Instrument(
        key="guitar",
        label="6-String Guitar",
        kind="fretted",
        tunings={
            "Standard (EADGBE)": (40, 45, 50, 55, 59, 64),
            "Drop D (DADGBE)": (38, 45, 50, 55, 59, 64),
            "Half step down (Eb Ab Db Gb Bb Eb)": (39, 44, 49, 54, 58, 63),
            "Full step down (DGCFAD)": (38, 43, 48, 53, 57, 62),
            "DADGAD": (38, 45, 50, 55, 57, 62),
            "Open G (DGDGBD)": (38, 43, 50, 55, 59, 62),
            "Open D (DADF#AD)": (38, 45, 50, 54, 57, 62),
        },
        default_tuning="Standard (EADGBE)",
        max_fret=22,
        nut_offsets=(0,) * 6,
        gm_program=25,
        legend="Numbers are frets; 0 = open string.",
    ),
    "bass": Instrument(
        key="bass",
        label="4-String Bass",
        kind="fretted",
        tunings={
            "Standard (EADG)": (28, 33, 38, 43),
            "Drop D (DADG)": (26, 33, 38, 43),
            "Half step down (EbAbDbGb)": (27, 32, 37, 42),
        },
        default_tuning="Standard (EADG)",
        max_fret=20,
        nut_offsets=(0,) * 4,
        gm_program=33,
        legend="Numbers are frets; 0 = open string.",
    ),
    "ukulele": Instrument(
        key="ukulele",
        label="4-String Ukulele",
        kind="fretted",
        tunings={
            "Standard (GCEA, re-entrant)": (67, 60, 64, 69),
            "Low G (gCEA)": (55, 60, 64, 69),
            "Baritone (DGBE)": (50, 55, 59, 64),
            "D tuning (ADF#B)": (69, 62, 66, 71),
        },
        default_tuning="Standard (GCEA, re-entrant)",
        max_fret=15,
        nut_offsets=(0,) * 4,
        gm_program=24,
        legend="Numbers are frets; 0 = open string. The G string is the high 're-entrant' string.",
    ),
    "banjo": Instrument(
        key="banjo",
        label="5-String Banjo",
        kind="fretted",
        tunings={
            "Open G (gDGBD)": (67, 50, 55, 59, 62),
            "Double C (gCGCD)": (67, 48, 55, 60, 62),
            "Sawmill / G modal (gDGCD)": (67, 50, 55, 60, 62),
            "Open D (f#DF#AD)": (66, 50, 54, 57, 62),
        },
        default_tuning="Open G (gDGBD)",
        max_fret=22,
        nut_offsets=(5, 0, 0, 0, 0),
        gm_program=105,
        legend=(
            "Numbers are frets; 0 = open string. The short 5th string (bottom line) starts at the 5th fret, "
            "so its first fretted note is written 6."
        ),
    ),
    "piano": Instrument(
        key="piano",
        label="Piano / Keyboard",
        kind="keyboard",
        tunings={"Concert pitch (88 keys)": ()},
        default_tuning="Concert pitch (88 keys)",
        gm_program=0,
        low=21,
        high=108,
        split_point=60,
        legend="Note names with octave (C4 = middle C). RH = right hand (C4 and above), LH = left hand.",
    ),
}


def get_instrument(key: str) -> Instrument:
    try:
        return INSTRUMENTS[key]
    except KeyError:
        raise MappingError(f"Unknown instrument '{key}'. Choose from: {', '.join(INSTRUMENTS)}.") from None


def string_pitch(open_midi: int, fret: int, nut_offset: int = 0) -> int:
    """Sounding pitch of a string at a given (physical) fret number."""
    return open_midi if fret == 0 else open_midi + fret - nut_offset


@dataclass(frozen=True)
class Setup:
    """An instrument bound to a concrete tuning, with derived range data."""

    instrument: Instrument
    tuning_name: str
    tuning: Tuple[int, ...]
    max_fret: int
    playable: FrozenSet[int]
    comfy: FrozenSet[int]

    @property
    def low(self) -> int:
        return min(self.playable)

    @property
    def high(self) -> int:
        return max(self.playable)

    @property
    def center(self) -> float:
        return (self.low + max(self.comfy)) / 2.0

    @property
    def nut_offsets(self) -> Tuple[int, ...]:
        return self.instrument.nut_offsets or (0,) * len(self.tuning)

    def options(self, pitch: int) -> List[Tuple[int, int]]:
        """All (string_index, fret) pairs that sound ``pitch``."""
        out: List[Tuple[int, int]] = []
        for i, (op, off) in enumerate(zip(self.tuning, self.nut_offsets)):
            if pitch == op:
                out.append((i, 0))
            else:
                fret = pitch - op + off
                if fret > off and fret <= self.max_fret:
                    out.append((i, fret))
        return out

    def string_labels(self) -> List[str]:
        """Row labels from the top tab line (string 1) to the bottom line."""
        names = [pitch_class_name(p) for p in self.tuning]
        labels = []
        for p, nm in zip(self.tuning, names):
            dup = names.count(nm) > 1
            labels.append(nm.lower() if dup and p >= 64 else nm)
        return list(reversed(labels))

    def tuning_text(self) -> str:
        return " ".join(midi_to_name(p) for p in self.tuning)


def resolve_setup(
    instrument_key: str,
    tuning_name: Optional[str] = None,
    custom_tuning: Optional[str] = None,
    max_fret: Optional[int] = None,
) -> Setup:
    inst = get_instrument(instrument_key)
    if inst.is_keyboard:
        playable = frozenset(range(inst.low, inst.high + 1))
        comfy = frozenset(range(36, 97))  # C2..C7
        return Setup(inst, inst.default_tuning, (), 0, playable, comfy)

    name = tuning_name or inst.default_tuning
    if name == CUSTOM_TUNING:
        tuning = parse_tuning(custom_tuning or "", inst.n_strings)
        name = "Custom"
    elif name in inst.tunings:
        tuning = inst.tunings[name]
    else:
        raise MappingError(f"Unknown tuning '{name}' for {inst.label}. Options: {', '.join(inst.tuning_choices())}.")
    mf = int(max_fret) if max_fret else inst.max_fret
    if mf < 5:
        raise MappingError("Max fret must be at least 5.")
    offs = inst.nut_offsets or (0,) * len(tuning)
    playable: set = set()
    comfy: set = set()
    for op, off in zip(tuning, offs):
        playable.add(op)
        comfy.add(op)
        for fret in range(off + 1, mf + 1):
            p = op + fret - off
            playable.add(p)
            if fret <= COMFORT_FRET:
                comfy.add(p)
    return Setup(inst, name, tuning, mf, frozenset(playable), frozenset(comfy))


# --------------------------------------------------------------------------- #
# Smart transposition
# --------------------------------------------------------------------------- #
def choose_octave_shift(pitches: Sequence[int], setup: Setup) -> int:
    """Pick the whole-octave shift that best fits a part into ``setup``.

    Every note is charged a "fit cost" after shifting: 0 if it lies in the
    instrument's comfortable register, 0.5 if it is playable but awkward (very
    high frets), and 1.0 if it would have to be folded by an octave. The mean
    cost dominates; the distance between the part's median pitch and the
    instrument's sweet spot breaks near-ties (e.g. guitar riff -> bass).
    """
    if not len(pitches):
        return 0
    arr = np.asarray(pitches, dtype=int)
    med = float(np.median(arr))
    best_shift, best_score = 0, -1e18
    for s in range(-48, 49, 12):
        shifted = arr + s
        cost = np.mean([0.0 if p in setup.comfy else 0.5 if p in setup.playable else 1.0 for p in shifted])
        score = -100.0 * cost - 0.5 * abs(med + s - setup.center) - 0.001 * abs(s)
        if score > best_score:
            best_shift, best_score = s, score
    return best_shift


def fold_into_range(pitch: int, setup: Setup) -> Optional[int]:
    """Nearest octave-equivalent of ``pitch`` that the instrument can play."""
    if pitch in setup.playable:
        return pitch
    for k in range(1, 8):
        for cand in (pitch - 12 * k, pitch + 12 * k):
            if cand in setup.playable:
                return cand
    return None


def transpose_notes(
    notes: Sequence[NoteEvent], setup: Setup, semitones: int = 0, auto_octave: bool = True
) -> Tuple[List[NoteEvent], int, int, int]:
    """Return ``(notes, octave_shift, folded_count, dropped_count)``."""
    base = [replace(n, pitch=n.pitch + int(semitones)) for n in notes]
    shift = choose_octave_shift([n.pitch for n in base], setup) if auto_octave else 0
    out: List[NoteEvent] = []
    folded = dropped = 0
    for n in base:
        p = n.pitch + shift
        if p not in setup.playable:
            if not auto_octave:
                dropped += 1
                continue
            q = fold_into_range(p, setup)
            if q is None:
                dropped += 1
                continue
            p = q
            folded += 1
        out.append(replace(n, pitch=p))
    return out, shift, folded, dropped


# --------------------------------------------------------------------------- #
# Rhythmic grid
# --------------------------------------------------------------------------- #
def parse_time_signature(text: str) -> Tuple[int, int]:
    m = re.match(r"^\s*(\d{1,2})\s*/\s*(\d{1,2})\s*$", text or "")
    if not m:
        raise MappingError(f"Invalid time signature '{text}'. Use a form like 4/4, 3/4 or 6/8.")
    num, den = int(m.group(1)), int(m.group(2))
    if den not in (2, 4, 8) or num < 1:
        raise MappingError("Supported time signature denominators are 2, 4 and 8.")
    return num, den


def slots_per_measure(ts: Tuple[int, int], grid: int) -> int:
    num, den = ts
    if (num * grid) % den != 0:
        raise MappingError(f"A {num}/{den} measure does not divide evenly into a 1/{grid}-note grid.")
    return num * grid // den


def beat_length_slots(ts: Tuple[int, int], grid: int) -> int:
    num, den = ts
    if den == 8 and num >= 6 and num % 3 == 0:
        return max(1, 3 * grid // 8)       # compound meter: dotted-quarter beat
    return max(1, grid // den)


@dataclass
class RawEvent:
    slot: int
    time: float
    notes: List[NoteEvent]
    end_slot: int


def refine_bpm(onsets: np.ndarray, bpm: float, grid: int, t0: float, span: float = 0.06, step: float = 0.25) -> float:
    """Nudge ``bpm`` (+-6%) so onsets land as close as possible to grid lines."""
    onsets = np.unique(np.round(onsets, 3))
    if len(onsets) < 6:
        return bpm
    cands = np.arange(bpm * (1 - span), bpm * (1 + span) + 1e-9, step)
    best_b, best_c = bpm, float("inf")
    for b in cands:
        sd = 240.0 / b / grid
        x = (onsets - t0) / sd
        cost = float(np.mean((x - np.round(x)) ** 2)) + 1e-4 * ((b - bpm) / bpm) ** 2
        if cost < best_c:
            best_b, best_c = float(b), cost
    return round(best_b, 2)


def quantize_events(
    notes: Sequence[NoteEvent], bpm: float, grid: int, t0: float, cluster_window: float = 0.06
) -> List[RawEvent]:
    """Group near-simultaneous notes into chords and snap them to grid slots."""
    sd = 240.0 / bpm / grid
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    clusters: List[List[NoteEvent]] = []
    for n in ordered:
        if clusters and n.start - clusters[-1][0].start <= cluster_window:
            clusters[-1].append(n)
        else:
            clusters.append([n])

    events: Dict[int, RawEvent] = {}
    for cl in clusters:
        time = cl[0].start
        slot = max(0, int(round((time - t0) / sd)))
        end_slot = max(slot + 1, int(round((max(n.end for n in cl) - t0) / sd)))
        if slot in events:
            if slot + 1 not in events:
                slot += 1
                end_slot = max(end_slot, slot + 1)
            else:
                ev = events[slot]
                ev.notes.extend(cl)
                ev.end_slot = max(ev.end_slot, end_slot)
                continue
        events[slot] = RawEvent(slot=slot, time=time, notes=list(cl), end_slot=end_slot)
    return [events[k] for k in sorted(events)]


# --------------------------------------------------------------------------- #
# Fingering enumeration + cost model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Weights:
    fret: float = 0.05            # prefer lower positions
    high: float = 0.08            # extra (quadratic) penalty for frets above `high_from`
    high_from: int = 9
    span: float = 0.15            # penalise wide stretches (quadratic in span)
    open_bonus: float = 0.25      # open strings are easy
    skip: float = 0.40            # skipped strings inside a chord
    move: float = 1.0             # hand-position change between events
    shift: float = 0.8            # extra cost when the hand cannot stay in one position
    jump: float = 0.3             # quadratic penalty for big leaps (> 3 frets)
    string: float = 0.12          # string-crossing distance between events
    open_transition: float = 0.25 # moving to/from an all-open event (hand position unknown)
    hand_span: int = 4            # frets covered without moving the hand
    max_candidates: int = 48      # per event, after intrinsic-cost pruning


@dataclass(frozen=True)
class Fingering:
    placements: Tuple[Tuple[int, int, int], ...]  # (string_idx, fret, pitch)
    pos: float
    lo: float
    hi: float
    mean_string: float
    cost: float


def _make_fingering(placements: Tuple[Tuple[int, int, int], ...], w: Weights) -> Fingering:
    frets = [f for _, f, _ in placements if f > 0]
    strings = [s for s, _, _ in placements]
    n = len(placements)
    if frets:
        lo, hi = float(min(frets)), float(max(frets))
        pos = (lo + hi) / 2.0
        mean_fret = float(np.mean(frets))
        span = hi - lo
    else:
        lo = hi = pos = float("nan")
        mean_fret = span = 0.0
    skips = (max(strings) - min(strings) + 1 - n) if n > 1 else 0
    high = max(0.0, hi - w.high_from) ** 2 if frets else 0.0
    cost = (w.fret * mean_fret + w.high * high + w.span * span ** 2
            - w.open_bonus * (n - len(frets)) + w.skip * skips)
    return Fingering(
        placements=tuple(sorted(placements)),
        pos=pos, lo=lo, hi=hi,
        mean_string=float(np.mean(strings)),
        cost=float(cost),
    )


def _enumerate_assignments(
    pitches: Sequence[int], opts: Sequence[Sequence[Tuple[int, int]]], max_span: int, limit: int = 6000
) -> List[Tuple[Tuple[int, int, int], ...]]:
    """Backtracking search: distinct strings, fretted span <= ``max_span``."""
    order = sorted(range(len(pitches)), key=lambda i: len(opts[i]))
    results: List[Tuple[Tuple[int, int, int], ...]] = []

    def rec(k: int, used: set, chosen: list, lo: Optional[int], hi: Optional[int]) -> None:
        if len(results) >= limit:
            return
        if k == len(order):
            results.append(tuple(chosen))
            return
        i = order[k]
        for s, f in opts[i]:
            if s in used:
                continue
            nlo, nhi = lo, hi
            if f > 0:
                nlo = f if lo is None else min(lo, f)
                nhi = f if hi is None else max(hi, f)
                if nhi - nlo > max_span:
                    continue
            used.add(s)
            chosen.append((s, f, pitches[i]))
            rec(k + 1, used, chosen, nlo, nhi)
            chosen.pop()
            used.discard(s)

    rec(0, set(), [], None, None)
    return results


def fingerings_for_event(
    notes: Sequence[NoteEvent], setup: Setup, max_span: int, w: Weights
) -> Tuple[List[Fingering], List[int]]:
    """All playable fingerings for one chord event.

    Returns ``(fingerings, dropped_pitches)``. If the full chord is unplayable
    (too many notes, impossible stretch) the least important notes are dropped:
    the lowest and highest voices are protected, inner voices go quietest first.
    """
    amp: Dict[int, float] = {}
    for n in notes:
        amp[n.pitch] = max(amp.get(n.pitch, 0.0), n.amplitude)
    pitches = sorted(amp)
    opts_cache = {p: setup.options(p) for p in pitches}
    pitches = [p for p in pitches if opts_cache[p]]
    dropped: List[int] = [p for p in amp if p not in pitches]
    if not pitches:
        return [], dropped

    n_strings = len(setup.tuning)
    protected = {pitches[0], pitches[-1]}

    def priority(p: int) -> float:
        return amp[p] + (10.0 if p in protected else 0.0)

    if len(pitches) > n_strings:
        keep = sorted(sorted(pitches, key=priority, reverse=True)[:n_strings])
        dropped += [p for p in pitches if p not in keep]
        pitches = keep

    for size in range(len(pitches), 0, -1):
        combos = sorted(itertools.combinations(pitches, size), key=lambda c: -sum(priority(p) for p in c))
        for combo in combos:
            assigns = _enumerate_assignments(list(combo), [opts_cache[p] for p in combo], max_span)
            if assigns:
                fing = sorted((_make_fingering(a, w) for a in assigns), key=lambda f: f.cost)[: w.max_candidates]
                dropped += [p for p in pitches if p not in combo]
                return fing, dropped
    return [], dropped + pitches


def optimise_path(candidates: Sequence[Sequence[Fingering]], times: Sequence[float], w: Weights) -> Tuple[List[int], float]:
    """Viterbi search for the cheapest sequence of fingerings.

    State = the fingering chosen for an event. Cost = intrinsic cost of the
    fingering + transition cost from the previous event: hand-position change,
    extra shift when the combined fret range exceeds ``hand_span``, a quadratic
    penalty for leaps and a small string-crossing term. Transitions are cheaper
    when there is more time between events (fast passages are penalised more).

    Events played entirely on open strings carry no fret information, so each
    state remembers the hand position of its best path ("survivor memory");
    an open string therefore never lets the hand teleport for free.
    Fully vectorised with numpy.
    """
    n = len(candidates)
    if n == 0:
        return [], 0.0

    def arrays(c: Sequence[Fingering]):
        return (
            np.array([f.pos for f in c]), np.array([f.lo for f in c]), np.array([f.hi for f in c]),
            np.array([f.mean_string for f in c]), np.array([f.cost for f in c]),
        )

    pos_p, lo_p, hi_p, ms_p, cost = arrays(candidates[0])   # *_p: effective (carried) hand state
    back: List[np.ndarray] = []
    for i in range(1, n):
        pos_c, lo_c, hi_c, ms_c, own_c = arrays(candidates[i])
        open_c = np.isnan(pos_c)
        valid = (~np.isnan(pos_p))[:, None] & (~open_c)[None, :]
        move = np.where(valid, np.abs(pos_p[:, None] - pos_c[None, :]), 0.0)
        union = np.where(valid, np.fmax(hi_p[:, None], hi_c[None, :]) - np.fmin(lo_p[:, None], lo_c[None, :]), 0.0)
        shift = np.maximum(0.0, union - w.hand_span)
        dt = max(0.0, float(times[i] - times[i - 1]))
        scale = 0.5 + 0.5 * math.exp(-dt / 0.5)
        trans = (
            scale * (w.move * move + w.shift * shift + w.jump * np.maximum(0.0, move - 3.0) ** 2)
            + w.string * np.abs(ms_p[:, None] - ms_c[None, :])
            + np.where(open_c[None, :], w.open_transition, 0.0)
        )
        total = cost[:, None] + trans
        arg = np.argmin(total, axis=0)
        cost = total[arg, np.arange(total.shape[1])] + own_c
        back.append(arg)
        # open-only fingerings inherit the hand position of their best predecessor
        pos_p = np.where(open_c, pos_p[arg], pos_c)
        lo_p = np.where(open_c, lo_p[arg], lo_c)
        hi_p = np.where(open_c, hi_p[arg], hi_c)
        ms_p = ms_c

    k = int(np.argmin(cost))
    best = float(cost[k])
    path = [k]
    for arg in reversed(back):
        k = int(arg[k])
        path.append(k)
    path.reverse()
    return path, best


# --------------------------------------------------------------------------- #
# Result structures
# --------------------------------------------------------------------------- #
@dataclass
class MappedNote:
    pitch: int                    # sounding pitch after transposition
    start: float
    end: float
    velocity: int
    string: Optional[int] = None  # string index (0 = first entry of the tuning list)
    fret: Optional[int] = None
    hand: Optional[str] = None    # "RH" / "LH" (keyboard)
    source_pitch: Optional[int] = None

    @property
    def name(self) -> str:
        return midi_to_name(self.pitch)


@dataclass
class TabEvent:
    slot: int
    time: float
    duration_slots: int
    notes: List[MappedNote]


@dataclass
class TabResult:
    setup: Setup
    events: List[TabEvent]
    bpm: float
    time_signature: Tuple[int, int]
    grid: int
    slots_per_measure: int
    beat_slots: int
    t0: float
    transpose: int = 0
    octave_shift: int = 0
    stats: Dict[str, float] = field(default_factory=dict)

    @property
    def slot_seconds(self) -> float:
        return 240.0 / self.bpm / self.grid

    @property
    def n_measures(self) -> int:
        if not self.events:
            return 0
        last = max(e.slot + max(1, e.duration_slots) - 1 for e in self.events)
        return last // self.slots_per_measure + 1


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def build_tab(
    notes: Sequence[NoteEvent],
    instrument: str = "guitar",
    tuning: Optional[str] = None,
    custom_tuning: Optional[str] = None,
    *,
    transpose: int = 0,
    auto_octave: bool = True,
    bpm: float = 120.0,
    refine_tempo: bool = True,
    time_signature: str = "4/4",
    grid: int = 16,
    max_span: int = 4,
    max_fret: Optional[int] = None,
    weights: Optional[Weights] = None,
) -> TabResult:
    """Map notes onto ``instrument`` and optimise the playing positions."""
    if not notes:
        raise MappingError("There are no notes to map.")
    if grid not in (8, 16, 32):
        raise MappingError("Grid must be 8, 16 or 32 (eighth, sixteenth or thirty-second notes).")
    if not 2 <= int(max_span) <= 7:
        raise MappingError("Maximum fret span must be between 2 and 7.")
    if not bpm or bpm <= 0:
        raise MappingError("Tempo must be a positive number of BPM.")
    w = weights or Weights()
    setup = resolve_setup(instrument, tuning, custom_tuning, max_fret)
    ts = parse_time_signature(time_signature)
    spm = slots_per_measure(ts, grid)

    shifted, octave_shift, folded, dropped_range = transpose_notes(notes, setup, transpose, auto_octave)
    if not shifted:
        raise MappingError(
            f"None of the notes can be played on {setup.instrument.label} ({setup.tuning_name}) "
            "even after transposition. Enable 'Auto-fit octave' or change the transposition."
        )

    t0 = min(n.start for n in shifted)
    bpm_used = float(bpm)
    if refine_tempo:
        bpm_used = refine_bpm(np.array([n.start for n in shifted]), bpm_used, grid, t0)
    raw = quantize_events(shifted, bpm_used, grid, t0)

    events: List[TabEvent] = []
    dropped_poly = 0
    total_cost = 0.0
    avg_move = 0.0

    if setup.instrument.is_keyboard:
        split = setup.instrument.split_point
        for k, ev in enumerate(raw):
            nxt = raw[k + 1].slot if k + 1 < len(raw) else ev.end_slot
            by_pitch: Dict[int, NoteEvent] = {}
            for n in ev.notes:
                if n.pitch not in by_pitch or n.amplitude > by_pitch[n.pitch].amplitude:
                    by_pitch[n.pitch] = n
            mapped = [
                MappedNote(pitch=p, start=n.start, end=n.end, velocity=n.velocity,
                           hand="RH" if p >= split else "LH", source_pitch=n.source_pitch)
                for p, n in sorted(by_pitch.items())
            ]
            events.append(TabEvent(ev.slot, ev.time, max(1, min(ev.end_slot, nxt) - ev.slot), mapped))
    else:
        cand_lists: List[List[Fingering]] = []
        kept_raw: List[RawEvent] = []
        for ev in raw:
            fings, dropped = fingerings_for_event(ev.notes, setup, max_span, w)
            dropped_poly += len(dropped)
            if fings:
                cand_lists.append(fings)
                kept_raw.append(ev)
        if not kept_raw:
            raise MappingError("No playable fingerings were found for any note.")
        path, total_cost = optimise_path(cand_lists, [e.time for e in kept_raw], w)
        chosen = [cand_lists[i][j] for i, j in enumerate(path)]
        for k, (ev, fg) in enumerate(zip(kept_raw, chosen)):
            nxt = kept_raw[k + 1].slot if k + 1 < len(kept_raw) else ev.end_slot
            by_pitch = {}
            for n in ev.notes:
                if n.pitch not in by_pitch or n.amplitude > by_pitch[n.pitch].amplitude:
                    by_pitch[n.pitch] = n
            mapped = []
            for s, f, p in fg.placements:
                n = by_pitch[p]
                mapped.append(MappedNote(pitch=p, start=n.start, end=n.end, velocity=n.velocity,
                                         string=s, fret=f, source_pitch=n.source_pitch))
            events.append(TabEvent(ev.slot, ev.time, max(1, min(ev.end_slot, nxt) - ev.slot), mapped))
        moves = [
            abs(a.pos - b.pos) for a, b in zip(chosen, chosen[1:])
            if not (math.isnan(a.pos) or math.isnan(b.pos))
        ]
        avg_move = float(np.mean(moves)) if moves else 0.0

    placed = sum(len(e.notes) for e in events)
    stats = {
        "notes_in": float(len(notes)),
        "notes_placed": float(placed),
        "notes_folded": float(folded),
        "notes_dropped": float(dropped_range + dropped_poly),
        "events": float(len(events)),
        "avg_hand_move": avg_move,
        "path_cost": float(total_cost),
        "bpm_input": float(bpm),
        "bpm_used": bpm_used,
    }
    return TabResult(
        setup=setup, events=events, bpm=bpm_used, time_signature=ts, grid=grid,
        slots_per_measure=spm, beat_slots=beat_length_slots(ts, grid), t0=t0,
        transpose=int(transpose), octave_shift=int(octave_shift), stats=stats,
    )
