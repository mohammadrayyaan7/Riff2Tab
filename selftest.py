"""Self-test: ``python selftest.py``

Synthesises a plucked-string riff (Karplus-Strong), runs the real pipeline on
it for every instrument, and checks the physical validity of every fingering,
the exported files and the error handling. Uses Basic Pitch if installed
(otherwise the pYIN fallback), and does not need Demucs or an internet
connection.
"""
from __future__ import annotations

import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, List

import numpy as np
import soundfile as sf

from pipeline import run_pipeline
from tab_mapper import INSTRUMENTS, NoteEvent, build_tab, name_to_midi, parse_tuning, string_pitch
from transcriber import (
    AudioDecodeError,
    Riff2TabError,
    SilentAudioError,
    UnsupportedFormatError,
    basic_pitch_available,
)

SR = 22050


def pluck(freq: float, dur: float, decay: float = 0.996) -> np.ndarray:
    n, period = int(SR * dur), int(SR / freq)
    rng = np.random.default_rng(1)
    buf = rng.uniform(-1, 1, period)
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % period]
        buf[i % period] = decay * 0.5 * (buf[i % period] + buf[(i + 1) % period])
    return out


def make_riff(path: Path, midi_notes: List[List[int]], step: float = 0.3) -> None:
    """Each entry is a list of pitches struck together (a chord or single note)."""
    y = np.zeros(int(SR * (step * len(midi_notes) + 1.2)))
    for i, chord in enumerate(midi_notes):
        for m in chord:
            s = pluck(440 * 2 ** ((m - 69) / 12), 0.9)
            a = int(i * step * SR)
            y[a:a + len(s)] += s
    sf.write(str(path), 0.8 * y / np.max(np.abs(y)), SR)


RIFF = [[52], [55], [57], [59], [62], [59], [57], [55], [52, 59, 64], [57], [55], [52]]


def check_tab_validity(res, label: str) -> None:
    tab = res.tab
    setup = tab.setup
    assert tab.events, f"{label}: no events"
    last_slot = -1
    for ev in tab.events:
        assert ev.slot > last_slot, f"{label}: event slots must be strictly increasing"
        last_slot = ev.slot
        if setup.instrument.is_keyboard:
            assert all(setup.instrument.low <= n.pitch <= setup.instrument.high for n in ev.notes)
            continue
        strings = [n.string for n in ev.notes]
        assert len(strings) == len(set(strings)), f"{label}: two notes on one string at slot {ev.slot}"
        fretted = [n.fret for n in ev.notes if n.fret]
        if fretted:
            assert max(fretted) - min(fretted) <= 4, f"{label}: stretch > 4 frets at slot {ev.slot}"
        for n in ev.notes:
            off = setup.nut_offsets[n.string]
            assert 0 <= n.fret <= setup.max_fret
            assert string_pitch(setup.tuning[n.string], n.fret, off) == n.pitch, f"{label}: fret does not sound pitch"


TESTS: List[Callable[[], None]] = []


def test(fn: Callable[[], None]) -> Callable[[], None]:
    TESTS.append(fn)
    return fn


@test
def mapper_unit_all_instruments() -> None:
    rng = np.random.default_rng(0)
    notes, t = [], 0.0
    for k in range(60):  # wide-ranging line with some chords
        base = int(rng.integers(36, 90))
        for p in ([base] if k % 5 else [base, base + 4, base + 7]):
            notes.append(NoteEvent(start=t, end=t + 0.2, pitch=p, amplitude=0.7))
        t += 0.25
    for key, inst in INSTRUMENTS.items():
        res = build_tab(notes, key, bpm=120)

        class _R:  # minimal stand-in for PipelineResult
            tab = res
        check_tab_validity(_R, key)


@test
def octave_fit_guitar_riff_to_bass_and_ukulele() -> None:
    notes = [NoteEvent(start=i * 0.25, end=i * 0.25 + 0.2, pitch=p) for i, p in enumerate([64, 67, 71, 76, 71, 67, 64, 59])]
    bass = build_tab(notes, "bass", bpm=120)
    assert bass.octave_shift < 0, "guitar riff should drop an octave or more for bass"
    uke = build_tab([NoteEvent(start=i * 0.25, end=i * 0.25 + 0.2, pitch=p) for i, p in enumerate([40, 43, 47, 52])], "ukulele", bpm=120)
    assert uke.octave_shift > 0, "low guitar notes should be raised for ukulele"


@test
def viterbi_prefers_one_position() -> None:
    # G major scale in the middle of the neck should stay in a compact position.
    scale = [55, 57, 59, 60, 62, 64, 66, 67]
    notes = [NoteEvent(start=i * 0.25, end=i * 0.25 + 0.2, pitch=p) for i, p in enumerate(scale)]
    res = build_tab(notes, "guitar", bpm=120)
    frets = [n.fret for e in res.events for n in e.notes if n.fret]
    assert max(frets) - min(frets) <= 5, f"scale spread over frets {min(frets)}-{max(frets)}"
    assert res.stats["avg_hand_move"] < 2.0


@test
def open_strings_do_not_reset_hand_position() -> None:
    # Regression: an open string between fretted notes must not let the hand "teleport".
    seq = [64, 67, 71, 76, 71, 67, 64, 59]  # E4 G4 B4 E5 B4 G4 E4 B3 on banjo
    notes = [NoteEvent(start=i * 0.25, end=i * 0.25 + 0.2, pitch=p) for i, p in enumerate(seq)]
    res = build_tab(notes, "banjo", bpm=120, refine_tempo=False)
    frets = [n.fret for e in res.events for n in e.notes if n.fret]
    assert max(frets) <= 15, f"absurd position chosen: frets {sorted(frets)}"
    fretted_pos = [np.mean([n.fret for n in e.notes if n.fret]) for e in res.events if any(n.fret for n in e.notes)]
    assert max(abs(a - b) for a, b in zip(fretted_pos, fretted_pos[1:])) <= 8, "hand jumped more than 8 frets"


@test
def custom_tuning_and_drop_d() -> None:
    notes = [NoteEvent(start=0, end=0.5, pitch=38), NoteEvent(start=0.5, end=1.0, pitch=45)]
    res = build_tab(notes, "guitar", "Drop D (DADGBE)", bpm=120)
    assert res.events[0].notes[0].fret == 0, "open low D in Drop D"
    from tab_mapper import CUSTOM_TUNING
    res2 = build_tab(notes, "guitar", CUSTOM_TUNING, "D2 A2 D3 G3 A3 D4", bpm=120)
    assert res2.setup.tuning == parse_tuning("D2 A2 D3 G3 A3 D4", 6)
    try:
        build_tab(notes, "guitar", CUSTOM_TUNING, "D2 A2", bpm=120)
        raise AssertionError("short custom tuning should fail")
    except Riff2TabError:
        pass


@test
def banjo_fifth_string_numbering() -> None:
    # g4 (67) open on the 5th string; 68 is one semitone up = fret 6 on that string if chosen.
    from tab_mapper import resolve_setup
    s = resolve_setup("banjo")
    assert (0, 0) in s.options(67)
    assert (0, 6) in s.options(68) and (0, 5) not in s.options(68)
    assert (0, 7) in s.options(69)


@test
def end_to_end_all_instruments() -> None:
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "demo_riff.wav"
        make_riff(wav, RIFF)
        print(f"    (transcription backend available: {'basic-pitch' if basic_pitch_available() else 'pYIN fallback only'})")
        for key in INSTRUMENTS:
            res = run_pipeline(wav, key, output_dir=Path(d) / key, sensitivity=0.6, polyphonic=True)
            check_tab_validity(res, key)
            assert res.txt_path.exists() and res.midi_path.exists() and res.musicxml_path.exists()
            ET.parse(res.musicxml_path)  # must be well-formed XML
            import pretty_midi
            pm = pretty_midi.PrettyMIDI(str(res.midi_path))
            assert sum(len(i.notes) for i in pm.instruments) == int(res.tab.stats["notes_placed"])
            if key == "guitar":
                got = {n.pitch for e in res.tab.events for n in e.notes}
                expected = {p for chord in RIFF for p in chord}
                hit = len(got & expected) / len(expected)
                assert hit >= 0.7, f"only {hit:.0%} of the riff's pitches were recovered: {sorted(got)}"
                print(res.tab_text)


@test
def mp3_input_is_decoded() -> None:
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "r.wav"
        make_riff(wav, RIFF[:8])
        y, sr = sf.read(str(wav))
        mp3 = Path(d) / "r.mp3"
        try:
            sf.write(str(mp3), y, sr, format="MP3")
        except Exception as exc:  # libsndfile without MP3 support
            print(f"    (skipped: cannot write test mp3: {exc})")
            return
        res = run_pipeline(mp3, "guitar", output_dir=Path(d) / "o")
        assert res.tab.events


@test
def error_handling() -> None:
    with tempfile.TemporaryDirectory() as d:
        silent = Path(d) / "silent.wav"
        sf.write(str(silent), np.zeros(SR * 2), SR)
        bad_ext = Path(d) / "song.m4a"
        bad_ext.write_bytes(b"not audio")
        corrupt = Path(d) / "corrupt.wav"
        corrupt.write_bytes(b"RIFF....garbage")
        empty = Path(d) / "empty.mp3"
        empty.write_bytes(b"")
        cases = [
            (None, Riff2TabError),
            (Path(d) / "missing.wav", Riff2TabError),
            (bad_ext, UnsupportedFormatError),
            (silent, SilentAudioError),
            (corrupt, AudioDecodeError),
            (empty, AudioDecodeError),
        ]
        for path, exc_type in cases:
            try:
                run_pipeline(path, "guitar", output_dir=Path(d) / "o")
            except exc_type as exc:
                print(f"    {type(exc).__name__}: {str(exc)[:90]}")
            else:
                raise AssertionError(f"{path} should raise {exc_type.__name__}")


def main() -> int:
    failed = 0
    for fn in TESTS:
        print(f"- {fn.__name__}")
        try:
            fn()
            print("  PASS")
        except Exception:
            failed += 1
            print("  FAIL")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
