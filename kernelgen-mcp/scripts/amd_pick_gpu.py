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
"""Pick an idle AMD GPU on a shared host and print the HIP device index to use.

rocm-smi card numbers and HIP/torch device numbers are not the same ordering, so cards are matched by PCI bus.
Utilisation is sampled several times; the card with the lowest maximum is chosen and must be <= --max-use (default 5%).
usage: python amd_pick_gpu.py [--samples 4] [--max-use 5]      -> prints e.g. "HIP_VISIBLE_DEVICES=3 (rocm-smi card 1, PCI 23:00.0, use max 0%)"
exit code 1 when no card is idle enough (the table is still printed).
"""
import argparse, os, re, subprocess, time
# The picker must see ALL devices: an inherited HIP_VISIBLE_DEVICES makes torch renumber (a card picked as "HIP 0" would then be the first VISIBLE
# card, not physical HIP 0 once the caller exports it again). Found 2026-12-08 in a loop that re-exported the variable between picks.
for _v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ.pop(_v, None)
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--samples", type=int, default=4); ap.add_argument("--max-use", type=float, default=5.0); ap.add_argument("--exclude", type=int, nargs="*", default=[], help="HIP indices used by someone else")
ap.add_argument("--only", type=int, nargs="*", default=None, help="consider only these HIP indices (physical, picker sees all devices)")
a = ap.parse_args()
bus = {}   # card -> bus number (int)
for line in subprocess.run(["rocm-smi", "--showbus"], capture_output=True, text=True).stdout.splitlines():
    m = re.match(r"GPU\[(\d+)\]\s*:\s*PCI Bus:\s*[0-9A-Fa-f]{4}:([0-9A-Fa-f]{2}):", line)
    if m: bus[int(m.group(1))] = int(m.group(2), 16)
hip = {torch.cuda.get_device_properties(i).pci_bus_id: i for i in range(torch.cuda.device_count())}   # torch reports the bus number
use = {c: [] for c in bus}
for _ in range(a.samples):
    for line in subprocess.run(["rocm-smi", "--showuse"], capture_output=True, text=True).stdout.splitlines():
        m = re.match(r"GPU\[(\d+)\]\s*:\s*GPU use \(%\):\s*(\d+)", line)
        if m and int(m.group(1)) in use: use[int(m.group(1))].append(int(m.group(2)))
    time.sleep(1.5)
rows = sorted(((max(v), c) for c, v in use.items() if bus[c] in hip and hip[bus[c]] not in a.exclude and (a.only is None or hip[bus[c]] in a.only)))
for mx, c in rows: print(f"  card {c}  PCI {bus[c]:02x}:00.0  HIP {hip[bus[c]]}  use max {mx}%")
if rows and rows[0][0] <= a.max_use:
    mx, c = rows[0]
    print(f"HIP_VISIBLE_DEVICES={hip[bus[c]]} (rocm-smi card {c}, PCI {bus[c]:02x}:00.0, use max {mx}%)")
else:
    print("NO IDLE GPU"); raise SystemExit(1)
