#!/usr/bin/env bash
# Convert a Hugging Face Whisper fine-tune (PyTorch/safetensors) to an OpenVINO int8 model the app can use.
#   ./convert-model.sh vumenira/whisper-small-uk small-uk-vumenira-int8
# -> <models>/whisper-small-uk-vumenira-int8-ov, selectable as model "small-uk-vumenira-int8".
# <models> is the checkout's models/ if it has one, else ~/.local/share/stenographist/models.
# Uses a separate venv (CPU PyTorch + optimum-intel, ~1.6 GB) so the app's own stays lean.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
SRC="$1"; NAME="$2"
MODELS="$(/usr/bin/python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import paths; print(paths.MODELS_DIR)' "$HERE")"
OUT="$MODELS/whisper-$NAME-ov"
CONV="$HERE/.venv-convert"
[[ -w "$HERE" ]] || CONV="${XDG_DATA_HOME:-$HOME/.local/share}/stenographist/venv-convert"
if [[ ! -x "$CONV/bin/optimum-cli" ]]; then
  /usr/bin/python3 -m venv "$CONV"
  # torch AND torchvision from the CPU index: a PyPI torchvision doesn't match CPU torch ("torchvision::nms does not exist")
  "$CONV/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
  "$CONV/bin/pip" install -q "optimum-intel[openvino]" "openvino==2026.5.1" "openvino-tokenizers==2026.5.1.0" transformers
fi
"$CONV/bin/optimum-cli" export openvino --model "$SRC" --task automatic-speech-recognition-with-past \
  --weight-format int8 "$OUT"   # no --trust-remote-code: only the standard Whisper architecture, weights from safetensors
echo "converted $SRC -> $OUT"
