#!/usr/bin/env bash
# Terminal mode: ./run.sh [dictate.py options]   (the GUI is ./stenographist)
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"
exec "$PY" "$HERE/dictate.py" "$@"
