#!/usr/bin/env bash
# Install Intel's GPU compute runtime (OpenCL + Level Zero) for the iGPU *without root*, into ./gpu-runtime of this
# checkout: downloads the official, unmodified release .debs from Intel's GitHub, checks their sha256, unpacks them
# and writes an OpenCL ICD file that _env.sh points the OpenCL loader at. Versions and checksums: firstrun.py.
# (Ubuntu 24.04's apt intel-opencl-icd 23.43 is too old for OpenVINO 2026: CL_OUT_OF_HOST_MEMORY.)
# The installed package does the same per user on first start, into ~/.local/share/stenographist/gpu-runtime.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
exec /usr/bin/python3 "$HERE/firstrun.py" --cli --gpu-only --dest "$HERE/gpu-runtime"
