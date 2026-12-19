"""File exporters: transposed MIDI, MusicXML (with a TAB staff) and a preview WAV."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from tab_mapper import MappedNote, TabResult, midi_to_name


# --------------------------------------------------------------------------- #
# MIDI
# --------------------------------------------------------------------------- #
def export_midi(result: TabResult, path: "str | Path", quantize: bool = False) -> Path:
    """Write the transposed part as a Standard MIDI File.

    ``quantize=False`` keeps the performance's original timing (shifted so the
    first note starts at 0); ``quantize=True`` snaps notes to the tab grid.
    """
    import pretty_midi

    inst_def = result.setup.instrument
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(result.bpm))
    pm.time_signature_changes.append(
        pretty_midi.TimeSignature(result.time_signature[0], result.time_signature[1], 0.0)
    )
    track = pretty_midi.Instrument(program=int(inst_def.gm_program), name=inst_def.label)
    sd = result.slot_seconds
    for ev in result.events:
        for n in ev.notes:
            if quantize:
                start = ev.slot * sd
                end = start + max(1, ev.duration_slots) * sd
            else:
                start = max(0.0, n.start - result.t0)
                end = max(start + 0.05, n.end - result.t0)
            track.notes.append(pretty_midi.Note(velocity=int(n.velocity), pitch=int(n.pitch), start=float(start), end=float(end)))
    pm.instruments.append(track)
    out = Path(path)
    pm.write(str(out))
    return out


# --------------------------------------------------------------------------- #
# Preview audio (simple additive pluck synth, no soundfont needed)
# --------------------------------------------------------------------------- #
def export_preview_wav(result: TabResult, path: "str | Path", sr: int = 22050, max_seconds: float = 180.0) -> Path:
    """Render the transposed notes to a WAV so the result can be auditioned."""
    import soundfile as sf

    inst = result.setup.instrument
    keyboard = inst.is_keyboard
    notes: List[MappedNote] = [n for ev in result.events for n in ev.notes]
    if not notes:
        raise ValueError("No notes to render.")
    t_end = min(max_seconds, max(n.end - result.t0 for n in notes) + 1.5)
    y = np.zeros(int(t_end * sr) + 1, dtype=np.float64)
    decay_rate = 1.4 if keyboard else 2.6
    for n in notes:
        start = max(0.0, n.start - result.t0)
        if start >= t_end:
            continue
        held = min(max(n.end - n.start, 0.12), 3.0)
        length = held + 0.25
        count = int(length * sr)
        s0 = int(start * sr)
        count = min(count, len(y) - s0)
        if count <= 0:
            continue
        t = np.arange(count) / sr
        f = 440.0 * 2.0 ** ((n.pitch - 69) / 12.0)
        rate = decay_rate * (1.0 + (f / 440.0) * 0.5)  # higher notes die faster
        env = np.minimum(1.0, t / 0.004) * np.exp(-rate * t)
        env *= np.minimum(1.0, np.maximum(0.0, (length - t) / 0.25))  # release
        tone = np.zeros(count)
        for h in range(1, 8):
            if f * h >= sr / 2:
                break
            tone += (1.0 / h ** 1.15) * np.sin(2 * np.pi * f * h * t) * np.exp(-0.35 * (h - 1) * t * rate / 2.6)
        y[s0:s0 + count] += tone * env * (n.velocity / 127.0) * 0.35
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak * 0.85
    out = Path(path)
    sf.write(str(out), y.astype(np.float32), sr, subtype="PCM_16")
    return out


# --------------------------------------------------------------------------- #
# MusicXML
# --------------------------------------------------------------------------- #
_TYPES: Dict[Fraction, Tuple[str, int]] = {
    Fraction(1, 1): ("whole", 0), Fraction(3, 4): ("half", 1), Fraction(1, 2): ("half", 0),
    Fraction(3, 8): ("quarter", 1), Fraction(1, 4): ("quarter", 0), Fraction(3, 16): ("eighth", 1),
    Fraction(1, 8): ("eighth", 0), Fraction(3, 32): ("16th", 1), Fraction(1, 16): ("16th", 0),
    Fraction(3, 64): ("32nd", 1), Fraction(1, 32): ("32nd", 0),
}


def _allowed_sizes(grid: int) -> Dict[int, Tuple[str, int]]:
    out: Dict[int, Tuple[str, int]] = {}
    for frac, info in _TYPES.items():
        size = frac * grid
        if size.denominator == 1 and size >= 1:
            out[int(size)] = info
    return out


def _split(start: int, dur: int, spm: int, allowed: List[int]) -> List[Tuple[int, int]]:
    """Split a span into notatable pieces that never cross a barline."""
    pieces: List[Tuple[int, int]] = []
    while dur > 0:
        chunk = min(dur, spm - (start % spm))
        while chunk > 0:
            size = max(a for a in allowed if a <= chunk)
            pieces.append((start, size))
            start += size
            chunk -= size
            dur -= size
    return pieces


def _pitch_parts(midi: int) -> Tuple[str, int, int]:
    name = midi_to_name(midi)          # e.g. "C#4"
    step = name[0]
    alter = 1 if "#" in name else 0
    octave = int(name[-1]) if not name[-2] == "-" else -int(name[-1])
    return step, alter, octave


class _Piece:
    __slots__ = ("start", "size", "notes", "tie_start", "tie_stop")

    def __init__(self, start: int, size: int, notes: Optional[List[MappedNote]], tie_start=False, tie_stop=False):
        self.start, self.size, self.notes = start, size, notes
        self.tie_start, self.tie_stop = tie_start, tie_stop


def _voice_pieces(items: List[Tuple[int, int, List[MappedNote]]], total_slots: int, spm: int, allowed: List[int]) -> Dict[int, List[_Piece]]:
    """Turn (slot, duration, notes) items into per-measure pieces incl. rests and ties."""
    timeline: List[Tuple[int, int, Optional[List[MappedNote]]]] = []
    cursor = 0
    items = sorted(items, key=lambda x: x[0])
    for k, (slot, dur, notes) in enumerate(items):
        if slot > cursor:
            timeline.append((cursor, slot - cursor, None))
        nxt = items[k + 1][0] if k + 1 < len(items) else total_slots
        dur = max(1, min(dur, nxt - slot))
        timeline.append((slot, dur, notes))
        cursor = slot + dur
    if cursor < total_slots:
        timeline.append((cursor, total_slots - cursor, None))

    by_measure: Dict[int, List[_Piece]] = {}
    for start, dur, notes in timeline:
        parts = _split(start, dur, spm, allowed)
        for idx, (ps, size) in enumerate(parts):
            tie_start = notes is not None and idx < len(parts) - 1
            tie_stop = notes is not None and idx > 0
            by_measure.setdefault(ps // spm, []).append(_Piece(ps % spm, size, notes, tie_start, tie_stop))
    return by_measure


def _sub(parent: ET.Element, tag: str, text: Optional[str] = None, **attrs: str) -> ET.Element:
    el = ET.SubElement(parent, tag, **attrs)
    if text is not None:
        el.text = text
    return el


def _write_note(measure: ET.Element, piece: _Piece, note: Optional[MappedNote], first: bool, info: Tuple[str, int],
                voice: int, staff: Optional[int], tab: bool, n_strings: int, strings_top_first: bool = True) -> None:
    el = _sub(measure, "note")
    if note is None:
        _sub(el, "rest")
    else:
        if not first:
            _sub(el, "chord")
        pitch = _sub(el, "pitch")
        step, alter, octave = _pitch_parts(note.pitch)
        _sub(pitch, "step", step)
        if alter:
            _sub(pitch, "alter", str(alter))
        _sub(pitch, "octave", str(octave))
    _sub(el, "duration", str(piece.size))
    if note is not None:
        if piece.tie_stop:
            _sub(el, "tie", type="stop")
        if piece.tie_start:
            _sub(el, "tie", type="start")
    _sub(el, "voice", str(voice))
    type_name, dots = info
    _sub(el, "type", type_name)
    for _ in range(dots):
        _sub(el, "dot")
    if staff is not None:
        _sub(el, "staff", str(staff))
    if note is not None and (piece.tie_start or piece.tie_stop or (tab and note.string is not None)):
        nota = _sub(el, "notations")
        if piece.tie_stop:
            _sub(nota, "tied", type="stop")
        if piece.tie_start:
            _sub(nota, "tied", type="start")
        if tab and note.string is not None:
            tech = _sub(nota, "technical")
            # MusicXML: string 1 = highest-pitched string (top tab line).
            _sub(tech, "string", str(n_strings - note.string))
            _sub(tech, "fret", str(note.fret))


def export_musicxml(result: TabResult, path: "str | Path", title: str = "Riff2Tab transcription") -> Path:
    """Write a MusicXML 3.1 file (TAB staff for fretted instruments, grand staff for piano)."""
    setup = result.setup
    inst = setup.instrument
    grid, spm = result.grid, result.slots_per_measure
    n_meas = max(1, result.n_measures)
    total = n_meas * spm
    types = _allowed_sizes(grid)
    allowed = sorted(types)
    divisions = max(1, grid // 4)

    root = ET.Element("score-partwise", version="3.1")
    work = _sub(root, "work")
    _sub(work, "work-title", title)
    ident = _sub(root, "identification")
    _sub(_sub(ident, "encoding"), "software", "Riff2Tab")
    plist = _sub(root, "part-list")
    sp = _sub(plist, "score-part", id="P1")
    _sub(sp, "part-name", inst.label)
    si = _sub(sp, "score-instrument", id="P1-I1")
    _sub(si, "instrument-name", inst.label)
    mi = _sub(sp, "midi-instrument", id="P1-I1")
    _sub(mi, "midi-channel", "1")
    _sub(mi, "midi-program", str(inst.gm_program + 1))
    part = _sub(root, "part", id="P1")

    # Build per-voice measure pieces.
    voices: List[Tuple[int, Optional[int], Dict[int, List[_Piece]]]] = []
    if inst.is_keyboard:
        for voice, staff, hand in ((1, 1, "RH"), (2, 2, "LH")):
            items = []
            for ev in result.events:
                ns = [n for n in ev.notes if n.hand == hand]
                if ns:
                    items.append((ev.slot, ev.duration_slots, ns))
            voices.append((voice, staff, _voice_pieces(items, total, spm, allowed)))
    else:
        items = [(ev.slot, ev.duration_slots, ev.notes) for ev in result.events]
        voices.append((1, None, _voice_pieces(items, total, spm, allowed)))

    n_strings = len(setup.tuning)
    for m in range(n_meas):
        meas = _sub(part, "measure", number=str(m + 1))
        if m == 0:
            attrs = _sub(meas, "attributes")
            _sub(attrs, "divisions", str(divisions))
            _sub(_sub(attrs, "key"), "fifths", "0")
            tm = _sub(attrs, "time")
            _sub(tm, "beats", str(result.time_signature[0]))
            _sub(tm, "beat-type", str(result.time_signature[1]))
            if inst.is_keyboard:
                _sub(attrs, "staves", "2")
                c1 = _sub(attrs, "clef", number="1")
                _sub(c1, "sign", "G")
                _sub(c1, "line", "2")
                c2 = _sub(attrs, "clef", number="2")
                _sub(c2, "sign", "F")
                _sub(c2, "line", "4")
            else:
                clef = _sub(attrs, "clef")
                _sub(clef, "sign", "TAB")
                _sub(clef, "line", "5")
                det = _sub(attrs, "staff-details")
                _sub(det, "staff-lines", str(n_strings))
                for i, p in enumerate(setup.tuning):  # line 1 = bottom line = last-numbered string
                    st = _sub(det, "staff-tuning", line=str(i + 1))
                    step, alter, octave = _pitch_parts(p)
                    _sub(st, "tuning-step", step)
                    if alter:
                        _sub(st, "tuning-alter", str(alter))
                    _sub(st, "tuning-octave", str(octave))
            d = _sub(meas, "direction", placement="above")
            dt = _sub(d, "direction-type")
            met = _sub(dt, "metronome")
            _sub(met, "beat-unit", "quarter")
            _sub(met, "per-minute", f"{result.bpm:g}")
            _sub(d, "sound", tempo=f"{result.bpm:g}")

        for v_idx, (voice, staff, by_measure) in enumerate(voices):
            if v_idx > 0:
                back = _sub(meas, "backup")
                _sub(back, "duration", str(spm))
            pieces = by_measure.get(m, [])
            if len(pieces) == 1 and pieces[0].notes is None and pieces[0].size == spm:
                n_el = _sub(meas, "note")
                _sub(n_el, "rest", measure="yes")
                _sub(n_el, "duration", str(spm))
                _sub(n_el, "voice", str(voice))
                if staff is not None:
                    _sub(n_el, "staff", str(staff))
                continue
            for piece in sorted(pieces, key=lambda p: p.start):
                info = types[piece.size]
                if piece.notes is None:
                    _write_note(meas, piece, None, True, info, voice, staff, False, n_strings)
                else:
                    ordered = sorted(piece.notes, key=lambda n: n.pitch)
                    for k, note in enumerate(ordered):
                        _write_note(meas, piece, note, k == 0, info, voice, staff, not inst.is_keyboard, n_strings)

    ET.indent(root, space="  ")
    header = (
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
    )
    out = Path(path)
    out.write_text(header + ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    return out
