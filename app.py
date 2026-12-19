"""Riff2Tab - Gradio web app.

Run locally::

    python app.py                 # http://127.0.0.1:7860
    python app.py --share         # public gradio.live link (use this in Colab)
"""
from __future__ import annotations

import argparse
import logging
from typing import List, Optional, Tuple

import gradio as gr

from pipeline import run_pipeline
from tab_mapper import CUSTOM_TUNING, INSTRUMENTS, get_instrument, midi_to_name
from transcriber import STEM_CHOICES, SUPPORTED_EXTENSIONS, Riff2TabError, basic_pitch_available

log = logging.getLogger("riff2tab.app")

INSTRUMENT_CHOICES = [(inst.label, key) for key, inst in INSTRUMENTS.items()]
TIME_SIGNATURES = ["4/4", "3/4", "2/4", "5/4", "6/8"]
GRID_CHOICES = [("16th notes (default)", 16), ("8th notes (simpler)", 8), ("32nd notes (fast runs)", 32)]
SOURCE_CHOICES = [("Guitar", "guitar"), ("Bass guitar", "bass"), ("Anything / full range", "any")]
POLY_CHOICES = [("Chords and single notes", "poly"), ("Single notes only (melody / riff)", "mono")]
BACKEND_CHOICES = [
    ("Auto (Basic Pitch if installed)", "auto"),
    ("Basic Pitch (polyphonic)", "basic-pitch"),
    ("pYIN (single notes, no extra install)", "pyin"),
]

CSS = """
#tab-out textarea {
    font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, "Liberation Mono", monospace !important;
    font-size: 13px; line-height: 1.35; white-space: pre; overflow-x: auto;
}
#run-btn { margin-top: 4px; }
"""

THEME = gr.themes.Default(
    primary_hue="teal",
    neutral_hue="slate",
    font=["ui-sans-serif", "system-ui", "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"],
    font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"],
)


def _custom_placeholder(inst_key: str) -> str:
    inst = get_instrument(inst_key)
    if inst.is_keyboard:
        return ""
    return " ".join(midi_to_name(p) for p in inst.tunings[inst.default_tuning])


def on_instrument_change(key: str):
    inst = get_instrument(key)
    keyboard = inst.is_keyboard
    return (
        gr.update(choices=inst.tuning_choices(), value=inst.default_tuning, visible=not keyboard),
        gr.update(visible=False, value="", placeholder=_custom_placeholder(key)),
    )


def on_tuning_change(name: str, key: str):
    return gr.update(visible=(name == CUSTOM_TUNING and not get_instrument(key).is_keyboard))


def transcribe(
    audio: Optional[str],
    instrument: str,
    tuning: str,
    custom_tuning: str,
    separate: bool,
    stem: str,
    sensitivity: float,
    transpose: float,
    auto_octave: bool,
    source: str,
    polyphony: str,
    bpm: float,
    time_signature: str,
    grid: int,
    max_span: float,
    start_sec: float,
    duration_sec: float,
    quantize_midi: bool,
    clean_ghosts: bool,
    backend: str,
    progress: gr.Progress = gr.Progress(),
) -> Tuple[str, str, List[str], Optional[str]]:
    def cb(frac: float, msg: str) -> None:
        progress(frac, desc=msg)

    try:
        res = run_pipeline(
            audio,
            instrument,
            tuning if tuning else None,
            custom_tuning,
            separate=bool(separate),
            stem=stem,
            sensitivity=float(sensitivity),
            transpose=int(transpose or 0),
            auto_octave=bool(auto_octave),
            polyphonic=(polyphony == "poly"),
            source=source,
            bpm=float(bpm or 0),
            time_signature=time_signature,
            grid=int(grid),
            max_span=int(max_span),
            start_sec=float(start_sec or 0),
            duration_sec=float(duration_sec or 0),
            quantize_midi=bool(quantize_midi),
            clean_ghosts=bool(clean_ghosts),
            backend=backend,
            progress=cb,
        )
    except Riff2TabError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:  # last-resort guard so the UI always shows a readable message
        log.exception("Unexpected failure")
        raise gr.Error(f"Unexpected error ({type(exc).__name__}): {exc}") from exc

    for w in res.warnings:
        gr.Warning(w)
    summary = res.summary
    if res.warnings:
        summary += "\n\n" + "\n".join(f"- {w}" for w in res.warnings)
    preview = str(res.preview_path) if res.preview_path else None
    return res.tab_text, summary, res.files, preview


def build_demo() -> gr.Blocks:
    default_inst = INSTRUMENTS["guitar"]
    with gr.Blocks(title="Riff2Tab", theme=THEME, css=CSS) as demo:
        gr.Markdown(
            "# Riff2Tab\n"
            "Upload a guitar riff or song, pick the instrument you want to play it on, "
            "and get tablature, a transposed MIDI file and MusicXML."
        )
        if not basic_pitch_available():
            gr.Markdown(
                "**Basic Pitch is not installed**, so only the single-note pYIN backend is available. "
                "Run `pip install --no-deps basic-pitch==0.4.0` for chord support."
            )
        with gr.Row():
            with gr.Column(scale=2, min_width=340):
                audio = gr.Audio(
                    label=f"Audio ({', '.join(SUPPORTED_EXTENSIONS)})",
                    type="filepath",
                    sources=["upload", "microphone"],
                )
                with gr.Row():
                    instrument = gr.Dropdown(INSTRUMENT_CHOICES, value="guitar", label="Target instrument")
                    tuning = gr.Dropdown(
                        default_inst.tuning_choices(), value=default_inst.default_tuning, label="Tuning"
                    )
                custom_tuning = gr.Textbox(
                    label="Custom tuning",
                    info="Notes with octave, from the highest-numbered string to string 1.",
                    placeholder=_custom_placeholder("guitar"),
                    visible=False,
                )
                separate = gr.Checkbox(
                    label="Separate a stem first (for full songs)",
                    value=False,
                    info="Uses Demucs. Slow on CPU and downloads ~55 MB on first use. Skip it for clean riffs.",
                )
                stem = gr.Dropdown(list(STEM_CHOICES), value="guitar", label="Stem to transcribe", visible=False)
                sensitivity = gr.Slider(
                    0.0, 1.0, value=0.5, step=0.05, label="Note sensitivity",
                    info="Higher finds more (and quieter) notes; lower gives cleaner but sparser tabs.",
                )
                transpose = gr.Slider(-24, 24, value=0, step=1, label="Transpose (semitones)")
                auto_octave = gr.Checkbox(
                    label="Auto-fit octave to the instrument's range", value=True,
                    info="Shifts the part by whole octaves so it is playable and comfortable.",
                )
                with gr.Accordion("Advanced", open=False):
                    source = gr.Dropdown(SOURCE_CHOICES, value="guitar", label="Instrument in the recording")
                    polyphony = gr.Radio(POLY_CHOICES, value="poly", label="Texture")
                    with gr.Row():
                        bpm = gr.Number(value=0, label="Tempo override (BPM, 0 = auto)", precision=1)
                        time_signature = gr.Dropdown(TIME_SIGNATURES, value="4/4", label="Time signature")
                    with gr.Row():
                        grid = gr.Dropdown(GRID_CHOICES, value=16, label="Tab grid")
                        max_span = gr.Slider(3, 6, value=4, step=1, label="Max fret stretch")
                    with gr.Row():
                        start_sec = gr.Number(value=0, label="Start at (seconds)", precision=2)
                        duration_sec = gr.Number(value=0, label="Analyse (seconds, 0 = all)", precision=2)
                    clean_ghosts = gr.Checkbox(
                        label="Remove overtone and ring-through ghost notes", value=True
                    )
                    quantize_midi = gr.Checkbox(label="Snap exported MIDI to the tab grid", value=False)
                    backend = gr.Dropdown(BACKEND_CHOICES, value="auto", label="Transcription engine")
                run = gr.Button("Transcribe to tab", variant="primary", elem_id="run-btn")

            with gr.Column(scale=3, min_width=420):
                summary = gr.Markdown()
                tab_out = gr.Textbox(
                    label="Tablature", lines=22, max_lines=40, interactive=False,
                    show_copy_button=True, elem_id="tab-out",
                )
                preview = gr.Audio(label="Preview of the transposed part (simple synth)", type="filepath", interactive=False)
                files = gr.File(label="Downloads (.txt tab, .mid, .musicxml)", file_count="multiple", interactive=False)

        instrument.change(on_instrument_change, instrument, [tuning, custom_tuning])
        tuning.change(on_tuning_change, [tuning, instrument], custom_tuning)
        separate.change(lambda v: gr.update(visible=bool(v)), separate, stem)
        run.click(
            transcribe,
            inputs=[audio, instrument, tuning, custom_tuning, separate, stem, sensitivity, transpose, auto_octave,
                    source, polyphony, bpm, time_signature, grid, max_span, start_sec, duration_sec,
                    quantize_midi, clean_ghosts, backend],
            outputs=[tab_out, summary, files, preview],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Riff2Tab web app.")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to expose on your network")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link (needed in Colab)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    demo = build_demo()
    demo.queue(max_size=8, default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share
    )


if __name__ == "__main__":
    main()
