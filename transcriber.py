"""Audio preprocessing and audio-to-note transcription.

Pipeline stages implemented here
--------------------------------
1. Input validation (extension, decodability, silence, length).
2. Optional stem separation with Demucs (``htdemucs_6s`` has a guitar stem).
3. Audio-to-notes with Spotify's Basic Pitch (ONNX backend, no TensorFlow
   needed) or, if Basic Pitch is not installed, a monophonic librosa pYIN
   fallback.
4. Note clean-up (amplitude gate, harmonic-ghost removal, monophonic mode).
5. Tempo estimation (used later for the notation grid).

Heavy libraries (librosa, torch, demucs, basic_pitch) are imported lazily so
that ``import transcriber`` is cheap and the mapping/rendering code can be used
(and tested) without them.
"""
from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("riff2tab.transcriber")

SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg")
ANALYSIS_SR = 22050            # sample rate used for analysis and Basic Pitch
SILENCE_PEAK = 1e-3            # peak amplitude below this => silent file
SILENCE_ACTIVE_FRACTION = 0.01  # < 1% of frames above the activity floor => "silent"
ACTIVITY_FLOOR_DB = -50.0
WARN_SECONDS = 300.0
MAX_SECONDS = 900.0

# Stems offered by the 6-source Demucs model.
STEM_CHOICES: Tuple[str, ...] = ("guitar", "bass", "piano", "other")
DEMUCS_MODEL = "htdemucs_6s"

# Frequency windows (Hz) for the source instrument, with a little margin.
SOURCE_RANGES: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "guitar": (70.0, 1500.0),
    "bass": (35.0, 520.0),
    "any": (None, None),
}

# Harmonic partial intervals in semitones (2nd..8th partial, rounded).
_HARMONIC_INTERVALS = frozenset({12, 19, 24, 28, 31, 34, 36})


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class Riff2TabError(Exception):
    """Base class for all user-facing errors raised by this project."""


class UnsupportedFormatError(Riff2TabError):
    """The uploaded file type is not supported."""


class AudioDecodeError(Riff2TabError):
    """The file could not be decoded as audio."""


class SilentAudioError(Riff2TabError):
    """The audio is silent (or practically silent)."""


class AudioTooLongError(Riff2TabError):
    """The selected analysis window is longer than the hard limit."""


class NoNotesDetectedError(Riff2TabError):
    """The transcriber found no usable notes."""


class BackendUnavailableError(Riff2TabError):
    """A requested transcription / separation backend is not installed."""


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class NoteEvent:
    """A single transcribed note (times in seconds, pitch as MIDI number)."""

    start: float
    end: float
    pitch: int
    amplitude: float = 0.7           # 0..1
    source_pitch: Optional[int] = None  # pitch before transposition

    def __post_init__(self) -> None:
        if self.source_pitch is None:
            self.source_pitch = self.pitch

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def velocity(self) -> int:
        return int(np.clip(round(30 + 97 * float(self.amplitude)), 1, 127))


@dataclass
class TranscriptionResult:
    notes: List[NoteEvent]
    tempo: float
    duration: float
    backend: str
    separated: bool = False
    stem: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


ProgressFn = Callable[[float, str], None]


def _noop_progress(_frac: float, _msg: str) -> None:
    return None


# --------------------------------------------------------------------------- #
# Validation + loading
# --------------------------------------------------------------------------- #
def validate_input_path(path: "os.PathLike[str] | str | None") -> Path:
    """Check that ``path`` exists and has a supported audio extension."""
    if path is None or str(path).strip() == "":
        raise Riff2TabError("No audio file was provided. Upload a .wav or .mp3 file first.")
    p = Path(str(path))
    if not p.exists() or not p.is_file():
        raise Riff2TabError(f"Audio file not found: {p}")
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported audio format '{ext or p.name}'. "
            f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}. "
            "Convert the file to .wav or .mp3 and try again."
        )
    if p.stat().st_size == 0:
        raise AudioDecodeError(f"'{p.name}' is an empty file.")
    return p


def load_audio(
    path: Path,
    sr: int = ANALYSIS_SR,
    mono: bool = True,
    start_sec: float = 0.0,
    duration_sec: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """Decode audio with librosa, translating failures into ``AudioDecodeError``."""
    import librosa

    if start_sec < 0:
        raise Riff2TabError("Start time must be 0 or greater.")
    if duration_sec < 0:
        raise Riff2TabError("Duration must be 0 (whole file) or greater.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, out_sr = librosa.load(
                str(path),
                sr=sr,
                mono=mono,
                offset=float(start_sec),
                duration=float(duration_sec) if duration_sec else None,
            )
    except Exception as exc:  # decoding backends raise many different types
        raise AudioDecodeError(
            f"Could not decode '{path.name}' as audio ({type(exc).__name__}: {exc}). "
            "The file may be corrupted or encoded with an unsupported codec; "
            "try re-exporting it as a 16-bit .wav."
        ) from exc
    if y.size == 0:
        raise AudioDecodeError(
            f"No audio samples were read from '{path.name}'"
            + (f" (start={start_sec}s is beyond the end of the file?)." if start_sec else ".")
        )
    seconds = y.shape[-1] / float(out_sr)
    if seconds > MAX_SECONDS:
        raise AudioTooLongError(
            f"The selected audio is {seconds / 60:.1f} minutes long (limit {MAX_SECONDS / 60:.0f}). "
            "Set a start time and duration to analyse a shorter section."
        )
    return y, int(out_sr)


def check_not_silent(y: np.ndarray, sr: int, what: str = "audio") -> None:
    """Raise ``SilentAudioError`` for silent or near-silent signals."""
    import librosa

    mono = y if y.ndim == 1 else y.mean(axis=0)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if not np.isfinite(peak) or peak < SILENCE_PEAK:
        raise SilentAudioError(f"The {what} is silent (peak level {peak:.5f}). Nothing to transcribe.")
    rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]
    db = librosa.amplitude_to_db(rms, ref=peak)
    active = float(np.mean(db > ACTIVITY_FLOOR_DB))
    if active < SILENCE_ACTIVE_FRACTION:
        raise SilentAudioError(
            f"The {what} is almost entirely silent (only {active * 100:.2f}% of it is audible)."
        )


def prepare_audio(
    path: Path, work_dir: Path, start_sec: float = 0.0, duration_sec: float = 0.0
) -> Tuple[Path, np.ndarray, int]:
    """Load, trim, peak-normalise and write a mono WAV for the transcriber."""
    import soundfile as sf

    y, sr = load_audio(path, ANALYSIS_SR, True, start_sec, duration_sec)
    check_not_silent(y, sr, f"file '{path.name}'")
    peak = float(np.max(np.abs(y)))
    y = (y / peak * 0.9).astype(np.float32)
    out = work_dir / "prepared.wav"
    sf.write(str(out), y, sr, subtype="PCM_16")
    return out, y, sr


# --------------------------------------------------------------------------- #
# Optional source separation (Demucs)
# --------------------------------------------------------------------------- #
_SEPARATOR_CACHE: Dict[str, object] = {}


def separate_stem(
    path: Path,
    work_dir: Path,
    stem: str = "guitar",
    start_sec: float = 0.0,
    duration_sec: float = 0.0,
    progress: ProgressFn = _noop_progress,
) -> Path:
    """Isolate one stem with Demucs ``htdemucs_6s`` and write it as a mono WAV."""
    if stem not in STEM_CHOICES:
        raise Riff2TabError(f"Unknown stem '{stem}'. Choose one of: {', '.join(STEM_CHOICES)}.")
    try:
        import torch
        from demucs.api import Separator
    except Exception as exc:
        raise BackendUnavailableError(
            "Source separation needs the optional 'demucs' + 'torch' packages "
            f"({type(exc).__name__}: {exc}). Install them with `pip install -r requirements.txt`, "
            "or untick 'Separate stem' for clean, isolated riffs."
        ) from exc
    import soundfile as sf

    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = f"{DEMUCS_MODEL}:{device}"
    try:
        progress(0.12, f"Loading Demucs model ({DEMUCS_MODEL}, {device})")
        sep = _SEPARATOR_CACHE.get(key)
        if sep is None:
            sep = Separator(model=DEMUCS_MODEL, device=device, shifts=1, overlap=0.25, split=True, progress=False)
            _SEPARATOR_CACHE[key] = sep
    except Exception as exc:
        raise BackendUnavailableError(
            f"Could not load the Demucs model '{DEMUCS_MODEL}' ({type(exc).__name__}: {exc}). "
            "The first run downloads ~55 MB of weights, so an internet connection is required."
        ) from exc

    model_sr = int(sep.samplerate)       # type: ignore[attr-defined]
    channels = int(sep.audio_channels)   # type: ignore[attr-defined]
    y, _ = load_audio(path, model_sr, mono=False, start_sec=start_sec, duration_sec=duration_sec)
    if y.ndim == 1:
        y = np.stack([y] * channels)
    elif y.shape[0] == 1 and channels == 2:
        y = np.repeat(y, 2, axis=0)
    elif y.shape[0] > channels:
        y = y[:channels]
    check_not_silent(y, model_sr, f"file '{path.name}'")

    progress(0.2, f"Separating '{stem}' stem on {device} (this can take a few minutes on CPU)")
    try:
        _, stems = sep.separate_tensor(torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), model_sr)  # type: ignore[attr-defined]
    except Exception as exc:
        raise Riff2TabError(f"Source separation failed ({type(exc).__name__}: {exc}).") from exc
    if stem not in stems:
        raise Riff2TabError(f"Model '{DEMUCS_MODEL}' did not return a '{stem}' stem (got {sorted(stems)}).")

    mono = stems[stem].detach().cpu().numpy().mean(axis=0)
    try:
        check_not_silent(mono, model_sr, f"separated '{stem}' stem")
    except SilentAudioError as exc:
        raise SilentAudioError(
            f"No audible '{stem}' was found in the recording ({exc}). "
            "Try a different stem, or untick separation if the file is already an isolated riff."
        ) from exc
    mono = (mono / float(np.max(np.abs(mono))) * 0.9).astype(np.float32)
    out = work_dir / f"stem_{stem}.wav"
    sf.write(str(out), mono, model_sr, subtype="PCM_16")
    return out


# --------------------------------------------------------------------------- #
# Tempo
# --------------------------------------------------------------------------- #
def estimate_tempo(y: np.ndarray, sr: int, lo: float = 70.0, hi: float = 160.0, default: float = 120.0) -> float:
    """Estimate tempo with librosa and fold it into ``[lo, hi]`` BPM."""
    import librosa

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        t = float(np.atleast_1d(tempo)[0])
    except Exception as exc:
        log.warning("Tempo estimation failed (%s); using %.0f BPM", exc, default)
        return default
    if not np.isfinite(t) or t <= 0:
        return default
    while t < lo:
        t *= 2.0
    while t > hi:
        t /= 2.0
    return round(t, 1)


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
def basic_pitch_available() -> bool:
    try:
        import basic_pitch  # noqa: F401
        import basic_pitch.inference  # noqa: F401
        return True
    except Exception:
        return False


_BP_MODEL_CACHE: Dict[str, object] = {}


def _transcribe_basic_pitch(
    audio_path: Path,
    onset_threshold: float,
    frame_threshold: float,
    min_note_ms: float,
    fmin: Optional[float],
    fmax: Optional[float],
) -> List[NoteEvent]:
    try:
        import basic_pitch
        from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
        from basic_pitch.inference import Model, predict
    except Exception as exc:
        raise BackendUnavailableError(
            f"Basic Pitch is not importable ({type(exc).__name__}: {exc}). "
            "Install it with `pip install --no-deps basic-pitch==0.4.0` (see README), "
            "or choose the 'pYIN' backend."
        ) from exc

    # Prefer the bundled ONNX model: it needs only onnxruntime, so TensorFlow
    # (whose pin in basic-pitch 0.4.0 cannot be satisfied on Python >= 3.12) is
    # never required, even when a different TF version is preinstalled (Colab).
    model_path = basic_pitch.ICASSP_2022_MODEL_PATH
    if getattr(basic_pitch, "ONNX_PRESENT", False):
        model_path = build_icassp_2022_model_path(FilenameSuffix.onnx)
    model = _BP_MODEL_CACHE.get(str(model_path))
    if model is None:
        model = Model(model_path)
        _BP_MODEL_CACHE[str(model_path)] = model

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, events = predict(
                str(audio_path),
                model,
                onset_threshold=float(onset_threshold),
                frame_threshold=float(frame_threshold),
                minimum_note_length=float(min_note_ms),
                minimum_frequency=fmin,
                maximum_frequency=fmax,
                multiple_pitch_bends=False,
                melodia_trick=True,
            )
    except Exception as exc:
        raise Riff2TabError(f"Basic Pitch failed ({type(exc).__name__}: {exc}).") from exc
    return [
        NoteEvent(start=float(s), end=float(e), pitch=int(p), amplitude=float(np.clip(a, 0.0, 1.0)))
        for (s, e, p, a, *_rest) in events
    ]


def _transcribe_pyin(
    y: np.ndarray,
    sr: int,
    sensitivity: float,
    min_note_ms: float,
    fmin: Optional[float],
    fmax: Optional[float],
) -> List[NoteEvent]:
    """Monophonic fallback: librosa pYIN f0 track segmented into notes."""
    import librosa
    from scipy.ndimage import median_filter

    hop = 256
    fmin = fmin or 65.0
    fmax = fmax or 1500.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, voiced, _prob = librosa.pyin(
            y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=hop, fill_na=np.nan
        )
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
        onset_frames = set(
            int(f) for f in librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, backtrack=False,
                                                       delta=0.25 - 0.2 * sensitivity)
        )
    n = min(len(f0), len(rms))
    f0, voiced, rms = f0[:n], voiced[:n], rms[:n]
    midi = np.full(n, np.nan)
    ok = voiced & np.isfinite(f0)
    midi[ok] = np.round(librosa.hz_to_midi(f0[ok]))
    if ok.any():  # light smoothing of octave/semitone flicker
        filled = np.where(ok, midi, 0.0)
        smooth = median_filter(filled, size=5, mode="nearest")
        midi = np.where(ok, smooth, np.nan)
    rms_n = rms / (float(np.max(rms)) + 1e-9)
    frame_dur = hop / float(sr)

    notes: List[NoteEvent] = []
    i = 0
    while i < n:
        if not np.isfinite(midi[i]):
            i += 1
            continue
        j = i + 1
        while j < n and np.isfinite(midi[j]) and midi[j] == midi[i] and j not in onset_frames:
            j += 1
        dur = (j - i) * frame_dur
        if dur * 1000.0 >= min_note_ms:
            notes.append(NoteEvent(start=i * frame_dur, end=j * frame_dur, pitch=int(midi[i]),
                                   amplitude=float(np.clip(np.mean(rms_n[i:j]) * 1.2, 0.0, 1.0))))
        i = j
    return notes


# --------------------------------------------------------------------------- #
# Note clean-up
# --------------------------------------------------------------------------- #
def _suppress_overtones(notes: List[NoteEvent]) -> List[NoteEvent]:
    """Drop weaker notes that sit a harmonic interval above a stronger sounding note."""
    drop = set()
    for i, p in enumerate(notes):
        j = i - 1
        while j >= 0 and notes[j].start >= p.start - 4.0:  # candidates may be long sustained notes
            q = notes[j]
            j -= 1
            if (p.pitch - q.pitch) in _HARMONIC_INTERVALS and p.amplitude < q.amplitude and q.end > p.start:
                overlap = min(p.end, q.end) - p.start
                near_onset = abs(p.start - q.start) <= 0.08
                weak_partial = p.amplitude < 0.5
                if overlap >= 0.6 * p.duration and (near_onset or weak_partial):
                    drop.add(i)
                    break
        if i in drop:
            continue
        j = i + 1
        while j < len(notes) and notes[j].start <= p.start + 0.08:  # simultaneous, listed later
            q = notes[j]
            j += 1
            if (p.pitch - q.pitch) in _HARMONIC_INTERVALS and p.amplitude < q.amplitude:
                if min(p.end, q.end) - max(p.start, q.start) >= 0.6 * p.duration:
                    drop.add(i)
                    break
    return [n for k, n in enumerate(notes) if k not in drop]


def _suppress_retriggers(notes: List[NoteEvent]) -> List[NoteEvent]:
    """Drop 'ring-through' re-detections.

    When a new note is struck, the transcriber often re-reports an earlier note
    that is still ringing. Such a ghost (a) continues a same-pitch note that
    ended at or after its own start, (b) is not louder than that earlier note
    (a genuine re-strike is), and (c) begins together with a brand-new pitch.
    Repeated chord strums survive: all of their notes are continuations, so
    none of them has a "new" neighbour.
    """
    last_by_pitch: Dict[int, NoteEvent] = {}
    continuation = [False] * len(notes)
    for i, q in enumerate(notes):
        p = last_by_pitch.get(q.pitch)
        if p is not None and q.start - p.start > 0.05 and q.start - p.end <= 0.04 and q.amplitude <= p.amplitude * 1.05:
            continuation[i] = True
        last_by_pitch[q.pitch] = q
    drop = set()
    for i, q in enumerate(notes):
        if not continuation[i]:
            continue
        for direction in (-1, 1):
            j = i + direction
            while 0 <= j < len(notes) and abs(notes[j].start - q.start) <= 0.05:
                if notes[j].pitch != q.pitch and not continuation[j]:
                    drop.add(i)
                    break
                j += direction
            if i in drop:
                break
    return [n for k, n in enumerate(notes) if k not in drop]


def clean_notes(
    notes: List[NoteEvent],
    *,
    min_amplitude: float,
    min_duration: float,
    polyphonic: bool = True,
    suppress_ghosts: bool = True,
) -> List[NoteEvent]:
    """Remove weak notes, overtone / ring-through ghosts and (optionally) overlaps."""
    kept = [n for n in notes if n.amplitude >= min_amplitude and n.duration >= min_duration and 0 <= n.pitch <= 127]
    kept.sort(key=lambda n: (n.start, n.pitch))

    if suppress_ghosts and len(kept) > 1:
        kept = _suppress_overtones(kept)
        kept = _suppress_retriggers(kept)

    if not polyphonic:
        mono: List[NoteEvent] = []
        for n in kept:
            if mono and n.start < mono[-1].end:
                prev = mono[-1]
                if n.start - prev.start < 0.05:
                    if n.amplitude > prev.amplitude:
                        mono[-1] = n
                    continue
                prev.end = n.start
                if prev.duration < min(0.03, min_duration):
                    mono.pop()
            mono.append(n)
        kept = mono
    return kept


# --------------------------------------------------------------------------- #
# High-level entry point
# --------------------------------------------------------------------------- #
def run_transcription(
    audio_path: "os.PathLike[str] | str | None",
    work_dir: "os.PathLike[str] | str",
    *,
    separate: bool = False,
    stem: str = "guitar",
    sensitivity: float = 0.5,
    polyphonic: bool = True,
    source: str = "guitar",
    min_note_ms: float = 80.0,
    backend: str = "auto",
    suppress_ghosts: bool = True,
    bpm: float = 0.0,
    start_sec: float = 0.0,
    duration_sec: float = 0.0,
    progress: ProgressFn = _noop_progress,
) -> TranscriptionResult:
    """Validate -> (separate) -> transcribe -> clean. Returns notes in seconds."""
    if backend not in ("auto", "basic-pitch", "pyin"):
        raise Riff2TabError(f"Unknown transcription backend '{backend}'.")
    if source not in SOURCE_RANGES:
        raise Riff2TabError(f"Unknown source instrument '{source}'. Choose from {sorted(SOURCE_RANGES)}.")
    sensitivity = float(np.clip(sensitivity, 0.0, 1.0))
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    warn: List[str] = []

    progress(0.02, "Validating audio")
    src = validate_input_path(audio_path)

    progress(0.06, "Decoding and normalising audio")
    prepared, y_mix, sr = prepare_audio(src, work, start_sec, duration_sec)
    if len(y_mix) / sr > WARN_SECONDS:
        warn.append(f"Long input ({len(y_mix) / sr / 60:.1f} min): consider analysing a shorter section.")

    tempo = float(bpm) if bpm and bpm > 0 else estimate_tempo(y_mix, sr)

    audio_for_notes = prepared
    y_notes = y_mix
    if separate:
        audio_for_notes = separate_stem(src, work, stem, start_sec, duration_sec, progress)
        y_notes, sr = load_audio(audio_for_notes, ANALYSIS_SR)

    # sensitivity 0..1 -> thresholds (0.5 reproduces Basic Pitch defaults 0.5 / 0.3)
    onset_thr = 0.75 - 0.5 * sensitivity
    frame_thr = 0.45 - 0.3 * sensitivity
    min_amp = 0.40 - 0.30 * sensitivity
    fmin, fmax = SOURCE_RANGES[source]

    use_bp = backend in ("auto", "basic-pitch") and basic_pitch_available()
    if backend == "basic-pitch" and not use_bp:
        raise BackendUnavailableError(
            "Basic Pitch is not installed. Run `pip install --no-deps basic-pitch==0.4.0` "
            "(see README) or choose the 'pYIN' backend."
        )
    if use_bp:
        progress(0.45, "Transcribing with Basic Pitch")
        raw = _transcribe_basic_pitch(audio_for_notes, onset_thr, frame_thr, min_note_ms, fmin, fmax)
        used = "basic-pitch"
    else:
        if backend == "auto":
            warn.append("Basic Pitch is not installed; used the monophonic pYIN fallback (single notes only).")
        progress(0.45, "Transcribing with pYIN (monophonic)")
        raw = _transcribe_pyin(y_notes, sr, sensitivity, min_note_ms, fmin, fmax)
        used = "pyin"
        polyphonic = False

    progress(0.75, "Cleaning notes")
    notes = clean_notes(
        raw,
        min_amplitude=min_amp,
        min_duration=min_note_ms / 1000.0 * 0.6,
        polyphonic=polyphonic,
        suppress_ghosts=suppress_ghosts,
    )
    if not notes:
        raise NoNotesDetectedError(
            "No notes were detected. Try raising the sensitivity, choosing the right source instrument, "
            "or enabling stem separation if this is a full mix."
        )
    t0 = min(n.start for n in notes)
    log.info("Transcribed %d notes (%d before clean-up), tempo %.1f BPM, first onset %.2fs", len(notes), len(raw), tempo, t0)
    return TranscriptionResult(
        notes=notes,
        tempo=tempo,
        duration=len(y_mix) / float(sr),
        backend=used,
        separated=separate,
        stem=stem if separate else None,
        warnings=warn,
    )
