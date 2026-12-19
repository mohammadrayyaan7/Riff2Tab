# Riff2Tab
# Riff2Tab is an AI model that converts uploaded guitar audio into playable ASCII tablature and MIDI for other string # instruments and keyboard, using source separation (demucs), pitch transcription (basic-pitch), and a playability    # optimizer.
# The packages below declare support for Python 3.10+; 3.10 and 3.11 were not tested.
#
#   pip install -r requirements.txt
#   pip install --no-deps basic-pitch==0.4.0      # <- second step, see note below
#
# Why basic-pitch is NOT listed here:
#   basic-pitch 0.4.0 declares "tensorflow<2.15.1" for Python >= 3.11, but no such
#   TensorFlow build exists for Python 3.12 (Colab, Ubuntu 24.04, ...), so pip
#   aborts with a resolution error. Installing it with --no-deps and running its
#   bundled ONNX model through onnxruntime (pinned below) avoids TensorFlow
#   entirely and gives identical results. Its other runtime dependencies
#   (librosa, mir_eval, resampy, pretty_midi, scipy, numpy) are pinned here.
#
# torch is deliberately unpinned: demucs pulls in a suitable build, and Colab /
# GPU machines can keep their preinstalled one. For a CPU-only wheel use
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
# before running the install above.
mpmath
sympy
pyaml
mido
cattrs
resampy
pretty-midi
mir-eval 
coremltools 
soundfile 
numpy 
scipy 
onnxruntime 
demucs 
gradio>=5.0,<6.0 
pydantic==2.10.6
