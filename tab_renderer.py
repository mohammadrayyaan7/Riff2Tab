"""Render a :class:`tab_mapper.TabResult` as clean, time-aligned ASCII tablature.

Layout rules
------------
* Every grid slot (e.g. a 16th note) is one column. A column is at least
  ``slot_width`` characters wide and widens automatically when it holds a
  two-digit fret (or a long piano chord) so that rhythm stays aligned across
  all lines.
* Measures are separated by ``|`` and packed onto lines no wider than
  ``max_width`` characters.
* A counting line (1 & 2 & ...) is printed above each system.
* Fretted instruments draw string 1 on the top line. Piano uses two rows,
  RH (right hand) over LH (left hand), holding note names such as ``C4`` or
  ``E3+G3+C4`` for chords.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from tab_mapper import TabResult, midi_to_name

GRID_NAMES = {8: "8th", 16: "16th", 32: "32nd"}


def _cell_texts(result: TabResult) -> Tuple[List[str], Dict[int, Dict[int, str]]]:
    """Return row labels (top to bottom) and ``{slot: {row: text}}``."""
    setup = result.setup
    cells: Dict[int, Dict[int, str]] = {}
    if setup.instrument.is_keyboard:
        labels = ["RH", "LH"]
        for ev in result.events:
            row_notes: Dict[int, List[int]] = {0: [], 1: []}
            for n in ev.notes:
                row_notes[0 if n.hand == "RH" else 1].append(n.pitch)
            cells[ev.slot] = {r: "+".join(midi_to_name(p) for p in sorted(ps)) for r, ps in row_notes.items() if ps}
        return labels, cells

    labels = setup.string_labels()
    n_strings = len(setup.tuning)
    for ev in result.events:
        row_map: Dict[int, str] = {}
        for n in ev.notes:
            assert n.string is not None and n.fret is not None
            row = n_strings - 1 - n.string  # string index 0 is the bottom line
            row_map[row] = str(n.fret)
        cells[ev.slot] = row_map
    return labels, cells


def _count_label(slot_in_measure: int, result: TabResult) -> str:
    beat = result.beat_slots
    if slot_in_measure % beat == 0:
        return str(slot_in_measure // beat + 1)
    compound = result.time_signature[1] == 8 and result.time_signature[0] >= 6 and result.time_signature[0] % 3 == 0
    if not compound and beat % 2 == 0 and slot_in_measure % beat == beat // 2:
        return "&"
    return ""


def render_ascii_tab(
    result: TabResult,
    title: Optional[str] = None,
    max_width: int = 80,
    slot_width: int = 2,
    show_counts: bool = True,
    include_header: bool = True,
) -> str:
    """Format ``result`` as text (monospace font required)."""
    setup = result.setup
    spm = result.slots_per_measure
    labels, cells = _cell_texts(result)
    n_rows = len(labels)
    label_w = max(len(s) for s in labels)
    n_measures = max(1, result.n_measures)

    def measure_layout(m: int) -> Tuple[List[int], str, List[str]]:
        """Column widths, count line, and one string per row for measure ``m``."""
        widths: List[int] = []
        for k in range(spm):
            slot = m * spm + k
            longest = max((len(t) for t in cells.get(slot, {}).values()), default=0)
            widths.append(max(slot_width, longest + 1))
        rows = []
        for r in range(n_rows):
            parts = []
            for k in range(spm):
                text = cells.get(m * spm + k, {}).get(r, "")
                parts.append(text.ljust(widths[k], "-"))
            rows.append("".join(parts))
        counts = "".join(_count_label(k, result).ljust(widths[k]) for k in range(spm))
        return widths, counts, rows

    layouts = [measure_layout(m) for m in range(n_measures)]

    # Greedy packing of measures into systems of at most max_width characters.
    systems: List[List[int]] = []
    current: List[int] = []
    used = label_w + 1
    for m, (_w, _c, rows) in enumerate(layouts):
        need = len(rows[0]) + 1
        if current and used + need > max_width:
            systems.append(current)
            current, used = [], label_w + 1
        current.append(m)
        used += need
    if current:
        systems.append(current)

    out: List[str] = []
    if include_header:
        out.extend(_header(result, title))
        out.append("")
    for sys_measures in systems:
        first, last = sys_measures[0] + 1, sys_measures[-1] + 1
        out.append(f"Measure {first}" if first == last else f"Measures {first}-{last}")
        if show_counts:
            line = " " * (label_w + 1)
            for m in sys_measures:
                line += layouts[m][1] + " "
            out.append(line.rstrip())
        row_lines = [labels[r].ljust(label_w) + "|" for r in range(n_rows)]
        for m in sys_measures:
            for r in range(n_rows):
                row_lines[r] += layouts[m][2][r] + "|"
        out.extend(row_lines)
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _header(result: TabResult, title: Optional[str]) -> List[str]:
    setup = result.setup
    inst = setup.instrument
    num, den = result.time_signature
    lines = [title or f"Riff2Tab - {inst.label}"]
    lines.append("=" * len(lines[0]))
    if inst.is_keyboard:
        lines.append(f"Instrument : {inst.label}")
    else:
        top_to_bottom = " ".join(setup.string_labels())
        lines.append(f"Instrument : {inst.label} | Tuning: {setup.tuning_name} [{setup.tuning_text()}]")
        lines.append(f"Strings    : {len(setup.tuning)} (top line to bottom line: {top_to_bottom})")
    lines.append(
        f"Tempo/Time : {result.bpm:.1f} BPM | {num}/{den} | grid: {GRID_NAMES.get(result.grid, result.grid)} notes"
    )
    shift_bits = []
    if result.transpose:
        shift_bits.append(f"{result.transpose:+d} semitones")
    if result.octave_shift:
        shift_bits.append(f"{result.octave_shift // 12:+d} octave(s) auto-fit")
    folded = int(result.stats.get("notes_folded", 0))
    if folded:
        shift_bits.append(f"{folded} note(s) octave-folded")
    lines.append(f"Transposed : {', '.join(shift_bits) if shift_bits else 'no'}")
    dropped = int(result.stats.get("notes_dropped", 0))
    lines.append(
        f"Notes      : {int(result.stats.get('notes_placed', 0))} placed"
        + (f", {dropped} dropped (out of range / unplayable)" if dropped else "")
    )
    if inst.legend:
        lines.append(f"Legend     : {inst.legend}")
    return lines


def summarize(result: TabResult) -> str:
    """Short Markdown summary for UIs."""
    s = result.stats
    inst = result.setup.instrument
    parts = [
        f"**{inst.label}** - {result.setup.tuning_name}" if not inst.is_keyboard else f"**{inst.label}**",
        f"{int(s['notes_placed'])} notes in {result.n_measures} measure(s) at {result.bpm:.1f} BPM, {result.time_signature[0]}/{result.time_signature[1]}",
    ]
    if result.octave_shift:
        parts.append(f"auto octave shift {result.octave_shift // 12:+d}")
    if s.get("notes_folded"):
        parts.append(f"{int(s['notes_folded'])} note(s) folded by octave")
    if s.get("notes_dropped"):
        parts.append(f"{int(s['notes_dropped'])} note(s) dropped")
    if not inst.is_keyboard:
        parts.append(f"avg hand movement {s.get('avg_hand_move', 0.0):.2f} frets")
    return " | ".join(parts)
