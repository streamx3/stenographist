#!/usr/bin/env bash
# Terminal mode: ./run.sh [dictate.py options]   (the GUI is ./whisper-live)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
exec "$HERE/.venv/bin/python" "$HERE/dictate.py" "$@"
