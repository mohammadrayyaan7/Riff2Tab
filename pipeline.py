"""End-to-end orchestration (and command-line interface).

    audio -> [Demucs stem] -> Basic Pitch notes -> transposition + fret optimiser
          -> ASCII tab (.txt) + MIDI (.mid) + MusicXML (.musicxml) + preview (.wav)

Usage from Python::

    from pipeline import run_pipeline
    res = run_pipeline("riff.wav", instrument="bass")
    print(res.tab_text)

Usage from a shell::

    python pipeline.py riff.wav --instrument ukulele --sensitivity 0.6
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from exporters import export_midi, export_musicxml, export_preview_wav
from tab_mapper import (
    CUSTOM_TUNING,
    INSTRUMENTS,
    MappingError,
    TabResult,
    build_tab,
    get_instrument,
    parse_time_signature,
    resolve_setup,
    slots_per_measure,
)
from tab_renderer import render_ascii_tab, summarize
from transcriber import (
    STEM_CHOICES,
    SOURCE_RANGES,
    ProgressFn,
    Riff2TabError,
    TranscriptionResult,
    run_transcription,
)

log = logging.getLogger("riff2tab.pipeline")


@dataclass
class PipelineResult:
    tab_text: str
    summary: str
    warnings: List[str]
    txt_path: Path
    midi_path: Path
    musicxml_path: Path
    preview_path: Optional[Path]
    tab: TabResult
    transcription: TranscriptionResult
    output_dir: Path

    @property
    def files(self) -> List[str]:
        paths = [self.txt_path, self.midi_path, self.musicxml_path]
        return [str(p) for p in paths]


def _noop(_f: float, _m: str) -> None:
    return None


def resolve_tuning_name(instrument: str, text: Optional[str]) -> Optional[str]:
    """Match a user-supplied tuning label loosely (case-insensitive, prefix/substring)."""
    if not text:
        return None
    inst = get_instrument(instrument)
    choices = inst.tuning_choices()
    low = text.strip().lower()
    for c in choices:
        if c.lower() == low:
            return c
    hits = [c for c in choices if c.lower().startswith(low)] or [c for c in choices if low in c.lower()]
    if len(hits) == 1:
        return hits[0]
    raise MappingError(
        f"Tuning '{text}' is not recognised for {inst.label}. Options: " + "; ".join(choices)
        if not hits else f"Tuning '{text}' is ambiguous for {inst.label}: " + "; ".join(hits)
    )


def run_pipeline(
    audio_path: "str | Path | None",
    instrument: str = "guitar",
    tuning: Optional[str] = None,
    custom_tuning: Optional[str] = None,
    *,
    separate: bool = False,
    stem: str = "guitar",
    sensitivity: float = 0.5,
    transpose: int = 0,
    auto_octave: bool = True,
    polyphonic: bool = True,
    source: str = "guitar",
    bpm: float = 0.0,
    time_signature: str = "4/4",
    grid: int = 16,
    max_span: int = 4,
    start_sec: float = 0.0,
    duration_sec: float = 0.0,
    quantize_midi: bool = False,
    backend: str = "auto",
    min_note_ms: float = 80.0,
    clean_ghosts: bool = True,
    output_dir: "str | Path | None" = None,
    progress: ProgressFn = _noop,
) -> PipelineResult:
    """Run the whole pipeline and write all output files."""
    inst = get_instrument(instrument)
    tuning_name = resolve_tuning_name(instrument, tuning)
    out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="riff2tab_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"

    # Fail fast on bad mapping options before spending minutes on separation.
    resolve_setup(instrument, tuning_name, custom_tuning)
    slots_per_measure(parse_time_signature(time_signature), int(grid))

    trans = run_transcription(
        audio_path,
        work_dir,
        separate=separate,
        stem=stem,
        sensitivity=sensitivity,
        polyphonic=polyphonic,
        source=source,
        min_note_ms=min_note_ms,
        suppress_ghosts=clean_ghosts,
        backend=backend,
        bpm=bpm,
        start_sec=start_sec,
        duration_sec=duration_sec,
        progress=progress,
    )

    progress(0.82, f"Optimising {inst.label} fingerings")
    tab = build_tab(
        trans.notes,
        instrument,
        tuning_name,
        custom_tuning,
        transpose=int(transpose),
        auto_octave=auto_octave,
        bpm=trans.tempo,
        refine_tempo=not (bpm and bpm > 0),
        time_signature=time_signature,
        grid=int(grid),
        max_span=int(max_span),
    )

    stem_name = Path(str(audio_path)).stem or "riff"
    title = f"{stem_name} - {inst.label}"
    progress(0.92, "Writing tab, MIDI and MusicXML")
    tab_text = render_ascii_tab(tab, title=title)
    base = f"{stem_name}_{inst.key}"
    txt_path = out_dir / f"{base}.txt"
    txt_path.write_text(tab_text, encoding="utf-8")
    midi_path = export_midi(tab, out_dir / f"{base}.mid", quantize=quantize_midi)
    xml_path = export_musicxml(tab, out_dir / f"{base}.musicxml", title=title)
    preview: Optional[Path] = None
    try:
        preview = export_preview_wav(tab, out_dir / f"{base}_preview.wav")
    except Exception as exc:  # preview is a nicety; never fail the run for it
        log.warning("Preview rendering failed: %s", exc)

    warnings = list(trans.warnings)
    if tab.stats.get("notes_dropped"):
        warnings.append(
            f"{int(tab.stats['notes_dropped'])} note(s) could not be placed (out of range or impossible chord) and were dropped."
        )
    bits = [
        summarize(tab),
        f"Transcribed {len(trans.notes)} notes with {trans.backend}"
        + (f" after isolating the '{trans.stem}' stem" if trans.separated else "")
        + f" (tempo {'set to' if bpm else 'estimated at'} {trans.tempo:.1f} BPM, grid-refined to {tab.bpm:.1f}).",
    ]
    return PipelineResult(
        tab_text=tab_text,
        summary="\n\n".join(bits),
        warnings=warnings,
        txt_path=txt_path,
        midi_path=midi_path,
        musicxml_path=xml_path,
        preview_path=preview,
        tab=tab,
        transcription=trans,
        output_dir=out_dir,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Transcribe a guitar riff/song to tablature for another instrument.")
    p.add_argument("audio", help="input .wav / .mp3 / .flac / .ogg file")
    p.add_argument("-i", "--instrument", default="guitar", choices=list(INSTRUMENTS))
    p.add_argument("-t", "--tuning", default=None, help="tuning name (partial match ok), e.g. 'Drop D'")
    p.add_argument("--custom-tuning", default=None, help="e.g. 'D2 A2 D3 G3 A3 D4' (use with --tuning custom)")
    p.add_argument("--separate", action="store_true", help="isolate a stem with Demucs first (full songs)")
    p.add_argument("--stem", default="guitar", choices=list(STEM_CHOICES))
    p.add_argument("--sensitivity", type=float, default=0.5, help="0..1, higher detects more notes")
    p.add_argument("--transpose", type=int, default=0, help="semitones")
    p.add_argument("--no-auto-octave", action="store_true", help="disable automatic octave fitting")
    p.add_argument("--mono", action="store_true", help="single notes only (no chords)")
    p.add_argument("--source", default="guitar", choices=list(SOURCE_RANGES), help="what instrument is in the recording")
    p.add_argument("--bpm", type=float, default=0.0, help="override tempo (0 = auto)")
    p.add_argument("--time-signature", default="4/4")
    p.add_argument("--grid", type=int, default=16, choices=[8, 16, 32])
    p.add_argument("--max-span", type=int, default=4, help="widest fret stretch allowed in a chord")
    p.add_argument("--start", type=float, default=0.0, help="start offset in seconds")
    p.add_argument("--duration", type=float, default=0.0, help="seconds to analyse (0 = to the end)")
    p.add_argument("--quantize-midi", action="store_true")
    p.add_argument("--keep-ghosts", action="store_true", help="skip overtone / ring-through ghost-note removal")
    p.add_argument("--backend", default="auto", choices=["auto", "basic-pitch", "pyin"])
    p.add_argument("-o", "--output-dir", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    tuning = args.tuning
    if tuning and tuning.lower() in ("custom", "custom..."):
        tuning = CUSTOM_TUNING
    elif args.custom_tuning and not tuning:
        tuning = CUSTOM_TUNING
    try:
        res = run_pipeline(
            args.audio,
            args.instrument,
            tuning,
            args.custom_tuning,
            separate=args.separate,
            stem=args.stem,
            sensitivity=args.sensitivity,
            transpose=args.transpose,
            auto_octave=not args.no_auto_octave,
            polyphonic=not args.mono,
            source=args.source,
            bpm=args.bpm,
            time_signature=args.time_signature,
            grid=args.grid,
            max_span=args.max_span,
            start_sec=args.start,
            duration_sec=args.duration,
            quantize_midi=args.quantize_midi,
            clean_ghosts=not args.keep_ghosts,
            backend=args.backend,
            output_dir=args.output_dir,
            progress=lambda f, m: print(f"[{f * 100:3.0f}%] {m}", file=sys.stderr),
        )
    except Riff2TabError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(res.tab_text)
    for w in res.warnings:
        print(f"Warning: {w}", file=sys.stderr)
    print("Files:", *res.files, res.preview_path or "", sep="\n  ", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
