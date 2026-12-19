# Riff2Tab

Turn a guitar riff (or a whole song) into tablature for a different instrument.

Upload a `.wav` or `.mp3`, pick a target instrument and tuning, and get:

| Output | What it is |
|---|---|
| `*.txt` | Time-aligned ASCII tab, grouped into measures with a counting line |
| `*.mid` | The transposed part as a MIDI file, so you can hear it on the new instrument |
| `*.musicxml` | Opens in MuseScore, Guitar Pro, Finale and similar (TAB staff, or grand staff for piano) |
| in-browser preview | A quick synth rendering of the transposed notes |

No model is trained here. The project chains proven components:

```
audio ──► [Demucs stem split, optional] ──► Basic Pitch (notes) ──► clean-up
      ──► transpose + octave fit ──► quantise to a grid ──► Viterbi fret optimiser
      ──► ASCII tab / MIDI / MusicXML
```

Supported targets: 6-string guitar, 4-string bass, 4-string ukulele, 5-string banjo, piano (note names).

---

## Project layout

```
riff2tab/
├── requirements.txt   pinned dependencies
├── transcriber.py     validation, preprocessing, Demucs separation, Basic Pitch / pYIN, note clean-up
├── tab_mapper.py      instruments + tunings, octave fitting, quantising, Viterbi fingering optimiser
├── tab_renderer.py    ASCII tab layout
├── exporters.py       MIDI, MusicXML and preview-WAV writers
├── pipeline.py        orchestration + command-line interface
├── app.py             Gradio web interface
├── selftest.py        end-to-end checks on synthetic audio
└── README.md
```

---

## Setup (local)

Requires Python 3.10 or newer (verified on 3.12). No ffmpeg is needed; MP3 is decoded by libsndfile.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install --no-deps basic-pitch==0.4.0     # second step, explained below

python selftest.py                 # optional: verifies the install (under a minute)
python app.py                      # opens http://127.0.0.1:7860
```

### Why is basic-pitch a separate step?

`basic-pitch 0.4.0` declares `tensorflow<2.15.1` for Python 3.11+, but no such TensorFlow exists for Python 3.12, so a normal `pip install basic-pitch` fails with a resolution error on current systems (including Colab). Installing it with `--no-deps` and running its bundled **ONNX** model through `onnxruntime` avoids TensorFlow completely. All of its real runtime dependencies are pinned in `requirements.txt`.

`pip check` will still print one line saying basic-pitch wants `tensorflow`. That is expected and harmless: the ONNX path never imports it. If Basic Pitch is missing entirely, the app falls back to a single-note pYIN tracker and says so.

### Source separation (optional)

Tick **Separate a stem first** for full songs. This runs Demucs `htdemucs_6s` and transcribes its `guitar` stem (or `bass`, `piano`, `other`). The first run downloads about 55 MB of model weights. On CPU, expect several minutes for a 3-4 minute song; a GPU is much faster. For clean, isolated riffs leave it off.

---

## Usage

### Web app

```bash
python app.py                 # local
python app.py --share         # public gradio.live link
python app.py --host 0.0.0.0 --port 8000
```

| Control | Effect |
|---|---|
| Target instrument / Tuning | Choose from the presets or **Custom...** (see below) |
| Separate a stem first | Demucs isolation for full mixes |
| Note sensitivity | Higher detects quieter notes; lower gives a cleaner but sparser tab |
| Transpose | Whole-semitone shift applied before anything else |
| Auto-fit octave | Moves the part by whole octaves so it fits the instrument's range and sits in a comfortable register; stray notes are folded by octave |
| Advanced | Source instrument (frequency window), single-note vs chord mode, tempo override, time signature, 8th/16th/32nd grid, max fret stretch, start/length of the section to analyse, ghost-note removal, MIDI snapping, engine choice |

**Custom tuning** is written the way musicians name tunings: from the highest-numbered string down to string 1, with octave numbers (middle C = `C4`).

| Instrument | Example |
|---|---|
| Guitar, DADGAD | `D2 A2 D3 G3 A3 D4` |
| Ukulele, standard | `G4 C4 E4 A4` |
| Banjo, Open G | `G4 D3 G3 B3 D4` (the first note is the short 5th string) |

Note names are sounding pitch (middle C = `C4`). A guitar is written an octave higher than it sounds, so its open low string is `E2` here.

### Command line

```bash
python pipeline.py riff.wav -i bass -t "Drop D" --sensitivity 0.6 -o out/
python pipeline.py song.mp3 -i ukulele --separate --start 30 --duration 20
python pipeline.py riff.wav -i guitar --custom-tuning "D2 A2 D3 G3 A3 D4"
python pipeline.py --help
```

### From Python

```python
from pipeline import run_pipeline

res = run_pipeline("riff.wav", instrument="banjo", tuning="Open G (gDGBD)", sensitivity=0.55)
print(res.tab_text)
print(res.midi_path, res.musicxml_path)
```

### Example output

```
Measures 1-2
  1   &   2   &   3   &   4   &    1   &   2   &   3   &   4   &
e|--------------------------------|--------------------------------|
B|------------0---3---0-----------|0-------------------------------|
G|----0---2---------------2---0---|----2---0-----------------------|
D|2-------------------------------|2-----------2-------2-----------|
A|--------------------------------|--------------------------------|
E|--------------------------------|--------------------------------|
```

Each column is one grid slot (a 16th note by default). Columns widen for two-digit frets, so rhythm stays aligned on every line. Piano uses two rows, `RH` over `LH`, holding note names such as `E3+G3+C4`.

---

## Google Colab (one cell)

1. Zip this folder as `riff2tab.zip` (the zip must contain the `riff2tab/` folder), or push it to GitHub.
2. In Colab, optionally pick **Runtime > Change runtime type > T4 GPU** if you plan to use stem separation.
3. Paste this into one cell and run it:

```python
# Riff2Tab: one-cell Colab setup. Choose riff2tab.zip when asked to upload.
import os, zipfile
from google.colab import files

if not os.path.isdir("/content/riff2tab"):
    uploaded = files.upload()                       # select riff2tab.zip
    zipfile.ZipFile(next(iter(uploaded))).extractall("/content")
    # GitHub alternative:  !git clone https://github.com/<you>/riff2tab /content/riff2tab

%cd /content/riff2tab
!pip install -q -r requirements.txt
!pip install -q --no-deps basic-pitch==0.4.0
!python app.py --share
```

Click the `https://....gradio.live` link that appears. The app runs in its own process, so you do not need to restart the Colab runtime even though pip updates NumPy. To verify the install first, run `!python selftest.py` before the last line.

---

## How it works

**1. Transcription (`transcriber.py`).** Input is validated (extension, decodability, silence, length), trimmed to the chosen section and peak-normalised. Basic Pitch returns note events (onset, offset, pitch, confidence). A clean-up pass then removes weak notes, overtone ghosts (a quieter note a harmonic interval above a louder one) and "ring-through" re-detections (an earlier note reported again each time a new one is struck). In single-note mode overlaps are resolved. Tempo is estimated with librosa's beat tracker, folded into 70-160 BPM.

**2. Smart transposition (`tab_mapper.py`).** After your manual semitone shift, every whole-octave shift from -4 to +4 is scored: each note costs 0 if it falls in the instrument's comfortable register (up to the 12th fret), 0.5 if it is playable but awkward, 1 if it would have to be folded. The cheapest shift wins, with the distance to the instrument's sweet spot breaking ties (this is why a guitar riff drops an octave on bass). Remaining out-of-range notes are folded by octave.

**3. Quantising.** Notes that start within 60 ms are treated as one chord. The tempo is nudged by up to 6% so onsets sit as close to the grid as possible (skipped if you set a BPM), then each chord snaps to a grid slot. The first note defines beat 1 of measure 1.

**4. Playability optimiser (Viterbi).** For each chord, every string/fret assignment is enumerated with distinct strings and a fretted span of at most the chosen limit (4 frets by default). If a chord is impossible, the quietest inner notes are dropped first and the lowest and highest voices are protected. A dynamic program then picks the cheapest path through all events:

- *Per-fingering cost:* higher frets, wide stretches, skipped strings inside chords, with a small bonus for open strings and a steep penalty above the 9th fret.
- *Transition cost:* change of hand position, extra cost when the combined fret range cannot be held in one hand position, a quadratic penalty for leaps over 3 frets, and a small string-crossing term. Movement counts for less when there is more time between notes.
- Open-string events remember where the hand was, so an open string never allows a free jump.

The weights live in the `Weights` dataclass in `tab_mapper.py` if you want to tune the playing style.

**5. Banjo note.** The short 5th string is notated like on a real neck: `0` is open and its first fretted note is `6`.

---

## Tips for better tabs

- Start with a clean, short section (use *Start at* and *Analyse*). Full songs work best through stem separation.
- Too many wrong notes: lower the sensitivity, tick *Single notes only* for melodies, and check *Instrument in the recording*.
- Missing quiet notes: raise the sensitivity.
- Rhythm looks off: set the tempo manually and pick the right time signature. A finer grid (32nd) helps fast runs; the 8th-note grid gives a simpler picture.
- Fingerings feel awkward: lower *Max fret stretch*, or change the tuning/transposition so the part lies lower on the neck.

## Limitations

- Basic Pitch is accurate on clean single-instrument audio but can miss notes in dense chords or distorted tones; always check the result by ear using the MIDI/preview.
- Ornaments (bends, slides, hammer-ons, vibrato) are not notated; they appear as plain notes.
- Note lengths are approximate; the ASCII tab shows onsets only, while MusicXML and MIDI carry durations.
- The grid assumes a steady tempo and a single time signature.
- Chords with more notes than strings are reduced to fit.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `pip` fails on `tensorflow<2.15.1` | You installed basic-pitch normally. Use `pip install --no-deps basic-pitch==0.4.0` |
| "Basic Pitch is not installed" banner | Run the `--no-deps` install above; meanwhile the pYIN fallback works for single notes |
| "No notes were detected" | Raise sensitivity, choose the right source instrument, or enable stem separation for a full mix |
| "The file is silent" | The audio is empty or extremely quiet; check the start offset |
| Unsupported audio format | Convert to `.wav` or `.mp3` (`.flac` and `.ogg` also work) |
| Demucs model download fails | The first separation needs internet access for the weights |
| Port already in use | `python app.py --port 7861` |
