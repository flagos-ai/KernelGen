#!/bin/bash

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# usage: run_on_idle.sh <command...>   Waits (up to ~7 min) for an idle card (excluding HIP 5, the other agent's); falls back to HIP 5 under its shared lock.
. /root/ft_venv/bin/activate
sel=""
for t in $(seq 1 20); do
  sel=$(python /root/optwork/amd_pick_gpu.py --samples 4 --max-use 8 --exclude 5 2>/dev/null | grep HIP_VISIBLE | sed 's/HIP_VISIBLE_DEVICES=\([0-9]*\).*/\1/')
  [ -n "$sel" ] && break; sleep 20
done
if [ -z "$sel" ]; then sel=5; echo "no idle card after ~7 min: using HIP 5 under the shared lock /tmp/gpu_hip5.lock"; fi
export HIP_VISIBLE_DEVICES=$sel
card=$(python - <<PY
import re, subprocess, torch
bus = {}
for l in subprocess.run(["rocm-smi", "--showbus"], capture_output=True, text=True).stdout.splitlines():
    m = re.match(r"GPU\[(\d+)\]\s*:\s*PCI Bus:\s*[0-9A-Fa-f]{4}:([0-9A-Fa-f]{2}):", l)
    if m: bus[int(m.group(2), 16)] = int(m.group(1))
print(bus.get(torch.cuda.get_device_properties(0).pci_bus_id, "?"))
PY
)
echo "device: HIP $sel = rocm-smi card $card; use before: $(rocm-smi --showuse | grep -E "GPU\[$card\].*GPU use" | awk '{print $NF}')%"
cd "${RUN_DIR:-$PWD}"
flock /tmp/gpu_hip$sel.lock "$@"
echo "use after: $(rocm-smi --showuse | grep -E "GPU\[$card\].*GPU use" | awk '{print $NF}')% (includes my own residual)"
