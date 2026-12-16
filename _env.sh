# Sourced by the launchers (stenographist, stenographist-tuning, run.sh). Works the same from a source checkout
# and from the installed package (/usr/lib/stenographist, read-only):
#   Python libraries: the checkout's .venv if it has one, else the per-user venv firstrun.py sets up on first start
#   Intel GPU driver: the checkout's gpu-runtime/ (setup-gpu.sh) if present, else the per-user copy from first start
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/stenographist"
if [[ "${1:-}" == "--setup" ]]; then  # `stenographist --setup`: run the first-start setup again (repair, retry GPU)
  exec /usr/bin/python3 "$HERE/firstrun.py" --force
fi
if [[ "${1:-}" == "--models" ]]; then  # `stenographist --models [--list | --get NAME...]`: the model downloader
  exec /usr/bin/python3 "$HERE/downloader.py" "${@:2}"
fi
if [[ -x "$HERE/.venv/bin/python" ]]; then
  PY="$HERE/.venv/bin/python"
else
  /usr/bin/python3 "$HERE/firstrun.py" || exit 1  # returns at once when everything is in place
  PY="$DATA/venv/bin/python"
fi
for G in "$HERE/gpu-runtime" "$DATA/gpu-runtime"; do
  if [[ -f "$G/vendors/intel.icd" ]]; then
    R="$G/root"
    export OCL_ICD_VENDORS="$G/vendors"
    export LD_LIBRARY_PATH="$R/usr/lib/x86_64-linux-gnu:$R/usr/lib/x86_64-linux-gnu/intel-opencl:$R/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    break
  fi
done
