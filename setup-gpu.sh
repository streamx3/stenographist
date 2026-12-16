#!/usr/bin/env bash
# Install Intel's GPU compute runtime (OpenCL + Level Zero) for the iGPU *without root*:
# downloads the official release .debs from Intel's GitHub, verifies checksums, unpacks them into
# ./gpu-runtime and writes an OpenCL ICD file that run.sh points the OpenCL loader at.
# (Ubuntu 24.04's apt intel-opencl-icd 23.43 is too old for OpenVINO 2026: CL_OUT_OF_HOST_MEMORY.)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="$HERE/gpu-runtime"
CR=26.44.40734.8   # https://github.com/intel/compute-runtime/releases
IGC=2.43.9         # https://github.com/intel/intel-graphics-compiler/releases (as listed in the CR release)
B=https://github.com/intel/compute-runtime/releases/download/$CR
G=https://github.com/intel/intel-graphics-compiler/releases/download/v$IGC

declare -A SHA=(
  [intel-opencl-icd_${CR}-0_amd64.deb]=9d54a23957cb695a9602d389e70d124b3734331a732e7e20074bb6894e221d22
  [libze-intel-gpu1_${CR}-0_amd64.deb]=9e0a335ffeee6d38974b275d074ef2a95c48ddddbd507af810418857278e8142
  [libigdgmm12_22.10.2_amd64.deb]=053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d
  [intel-igc-core-2_${IGC}+23453_amd64.deb]=552916f771d8ec69a04e88f7c5a760f29c9cb2302dbf721ebde2144eae94817f
  [intel-igc-opencl-2_${IGC}+23453_amd64.deb]=aec09bf2e1f30f6bfb79597a42b3f7d9935c5835c5cfbf863f28ceff48fc88d6
)

mkdir -p "$DIR/debs" "$DIR/vendors"
cd "$DIR/debs"
for f in "${!SHA[@]}"; do
  case "$f" in intel-igc-*) url="$G/$f" ;; *) url="$B/$f" ;; esac
  [[ -f "$f" ]] || { echo "downloading $f"; curl -fsSLo "$f" "$url"; }
  echo "${SHA[$f]}  $f" | sha256sum -c --quiet
done

rm -rf "$DIR/root"
for f in *.deb; do dpkg -x "$f" "$DIR/root"; done
echo "$DIR/root/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so" > "$DIR/vendors/intel.icd"
echo "Intel GPU runtime $CR unpacked into $DIR"
echo "check:  ./run.sh --list-devices"
