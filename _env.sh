# shared by run.sh / whisper-live: use the user-local Intel GPU runtime if setup-gpu.sh unpacked it
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="$HERE/gpu-runtime/root"
if [[ -f "$HERE/gpu-runtime/vendors/intel.icd" ]]; then
  export OCL_ICD_VENDORS="$HERE/gpu-runtime/vendors"
  export LD_LIBRARY_PATH="$R/usr/lib/x86_64-linux-gnu:$R/usr/lib/x86_64-linux-gnu/intel-opencl:$R/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
