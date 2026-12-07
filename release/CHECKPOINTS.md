# Checkpoints

**No PyTorch weights were prepared for this repo.** Expected: a `fcw_student.Student` state_dict (`student_vits_kd.pt`, keys `net.*`). Searched on 7 Dec 2026: `eval/fcw/ckpt_local/`, the local models folder (`fcw/models`, `fcw/export`), the external drive's project folders by file name (horizons, student_vits, zwager, gru, riskprop, naive) and the cloud-drive checkpoint listing (`DRIVE_CHECKPOINTS_LISTING.txt`: only nuScenes, world-model and `*/student_stage1.pt` JEPA-pretrain files are listed). Nothing matched, so no fp16 slimming or output check was possible. The earlier model-zoo repo says these weights 'exist only on a cloud drive'; they are not in the checkpoint listing the coordinator provided, so the Drive location needs to be confirmed (unverified).

## Core ML package found locally

| File | Local source | Directory size | Zip size (B) | Zip sha256 | Format | What it is |
|---|---|---|---|---|---|---|
| `release/student_vits_kd_fp16.mlpackage.zip` | `p114-models/fcw/export/student_vits_kd_fp16.mlpackage` (research repo / local models folder) | 43M | 41,308,013 | `c8c06a29153aa50d540a930d895f336094f1822332686961f632ed64f2777f21` | Core ML mlpackage, fp16, zipped with `zip -r -X` (hash depends on file timestamps and identifies this zip only) | the distilled ViT-S student, input `frames` multi-array (16 frames), outputs risk and heat |

Load check (`scripts/check_coreml.py`, coremltools on macOS): loaded and ran blank inputs.
```
input frames array [1, 16, 224, 224, 3]
output risk (1,) first values [0.3743]
output heat (1, 14, 14) first values [0.075  0.4207 0.2203 0.2407]
core ml load + predict OK
```
The numerical output was not compared with a PyTorch reference here (no PyTorch weights); the iPhone self-check of the original package is in the README. That this file is the 0.891 run is inferred from its name and the earlier zoo repo's notes (unverified).

Publishable: yes, with attribution (trained on Nexar data under the Nexar Open Data License; distilled from BADAS-Open, Apache-2.0). The zip is in `release/` (gitignored) for upload as a release asset.
