#!/usr/bin/env bash
# Convert a Hugging Face Whisper fine-tune (PyTorch/safetensors) to an OpenVINO int8 model the app can use.
#   ./convert-model.sh vumenira/whisper-small-uk small-uk-vumenira-int8
# -> models/whisper-small-uk-vumenira-int8-ov, selectable as model "small-uk-vumenira-int8".
# Uses a separate venv (.venv-convert: CPU PyTorch + optimum-intel) so the app's venv stays lean.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$1"; NAME="$2"; OUT="$HERE/models/whisper-$NAME-ov"
if [[ ! -x "$HERE/.venv-convert/bin/optimum-cli" ]]; then
  python3 -m venv "$HERE/.venv-convert"
  # torch AND torchvision from the CPU index: a PyPI torchvision doesn't match CPU torch ("torchvision::nms does not exist")
  "$HERE/.venv-convert/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
  "$HERE/.venv-convert/bin/pip" install -q "optimum-intel[openvino]" "openvino==2026.5.1" "openvino-tokenizers==2026.5.1.0" transformers
fi
"$HERE/.venv-convert/bin/optimum-cli" export openvino --model "$SRC" --task automatic-speech-recognition-with-past \
  --weight-format int8 "$OUT"   # no --trust-remote-code: only the standard Whisper architecture, weights from safetensors
echo "converted $SRC -> $OUT"
