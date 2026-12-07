# ViT-S student distilled from BADAS-Open

A phone-sized video model (VideoMAE V2 ViT-S, 21.9 M parameters, 16 frames at 8 fps) trained on Nexar's labels and on the soft collision probabilities of Nexar's BADAS-Open (V-JEPA 2 ViT-L, 331.6 M parameters, Apache-2.0), the teacher. On the official Nexar test it scores AP 0.891 / AUC 0.903, against 0.903 / 0.906 for BADAS-Open run by us and 0.857 / 0.867 for the same student without the teacher. It is about 15 times smaller than its teacher and 0.012 AP behind it. Full comparison: [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/).

## Demo

<!-- inline-videos -->
**Demo video** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/541a3061-78df-4f89-b411-8f764f7b3279


[Demo video, mp4](media/demo.mp4). Left: a Nexar clip (10 s). Right: this model's saved risk over time, its warning level (yellow line, 0.700) and danger level (red line, 0.971), the annotator's alert time and the marked collision. Only saved model outputs are drawn (`demo_data/clips.json`); nothing is predicted when you render. Re-render with `python scripts/render_demo.py --out media/demo.mp4`.

| Clip | Kind | Marked | First time at or above the warning level | Peak risk |
|---|---|---|---|---|
| 00665 | collision | collision marked at 8.0 s | 2.00 s | 1.00 |
| 01333 | normal driving | no collision | never (under its warning level) | 0.58 |
| 00546 | collision | collision marked at 8.0 s | 0.87 s | 0.99 |

These three clips come from our held-out split of Nexar's training videos (fixed seed, not hand-picked), not from the official test. Three clips illustrate behaviour; they are not a measurement. The warning and danger levels come from the comparison site's data file (`thresholds`, computed over 1,344 clips); how they were chosen is not documented in the source files, so treat them as illustrative (unverified). Clips are Nexar's, see NOTICE.md.

## Results

Official Nexar test, 1,344 clips, half ending just before a collision. One training run per model [1][2]. This model in bold; the other rows are the models of [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/), which has the full comparison and the interactive site.

| Rank | System | Params | Public mAP | Private mAP | All AP | All AUC | False alarms at 80% recall |
|---|---|---|---|---|---|---|---|
| 1 | BADAS-Open (V-JEPA 2 ViT-L), run by us | 331.6 M | 0.908 | 0.900 | 0.903 | 0.906 | 15.9% |
| **2** | **ViT-S student distilled from BADAS-Open (ours)** | **21.9 M** | **0.893** | **0.886** | **0.891** | **0.903** | **15.2%** |
| 3 | Two-frame (3rd place) + time horizons (ours) | 22.6 M | 0.878 | 0.885 | 0.882 | 0.880 | 19.6% |
| 4 | Two-frame, yes/no labels (ours) | 22.6 M | 0.855 | 0.879 | 0.868 | 0.878 | 18.5% |
| 5 | ViT-S, no teacher (ours) | 21.9 M | 0.848 | 0.855 | 0.857 | 0.867 | 23.5% |
| 6 | Two-frame features + GRU (ours) | 23.6 M | 0.823 | 0.853 | 0.844 | 0.863 | 22.5% |
| 7 | Two-frame + RiskProp (ours) | 22.6 M | 0.805 | 0.816 | 0.819 | 0.812 | 31.1% |
| 8 | X3D-S video network (ours) | 3.0 M | 0.709 | 0.809 | 0.771 | 0.775 | 41.8% |
| 9 | Naive: one frame (baseline) | 11.2 M | 0.737 | 0.750 | 0.740 | 0.770 | 40.2% |
| 10 | Time-to-collision rule | none | 0.612 | 0.604 | 0.593 | 0.591 | 100% |

Public and private mAP follow Nexar's own grouping; the 'All' columns pool every clip. Parameter counts and the false-alarm column are from [1].

Sources (paths in the private research repo these were extracted from):
1. `docs/BENCHMARK.md`, section 'Current result' (official Nexar test, 1,344 clips; one training run per model).
2. `webui/data/models.js` (the comparison site's per-model official numbers; every number for this model matches [1]).
3. `docs/SUMMARY_2026-11-28.md`, section 1 (later JEPA-pretrained student).

## What worked / what failed

- Distillation worked: the same ViT-S goes from AP 0.857 to 0.891 and false alarms at 80% recall fall from 23.5% to 15.2% [1]; the teacher's figure is 15.9% [1].
- Getting the teacher right mattered: our first try (BADAS-Open fed our cached 224 px frames directly) did not reproduce its own loader's scores and the notebook kept that run as a record. The second try resized to 292 and centre-cropped to 256 as BADAS-Open's processor does, passed a gate (AP within 0.015 of the reference run and rank correlation above 0.9), and then labelled 20,467 training windows.
- Loss: 0.4 x hard BCE + 0.6 x T^2 x KL(teacher || student) at temperature T = 4, and the last quarter of training steps use hard labels only (BADAS-2.0's schedule).
- In the demo it stays under its warning level (0.70) on the normal clip 01333 (peak 0.58) and warns on collision clip 00665 at 2.0 s (6.0 s before the marked collision) and on 00546 at 0.87 s. Three clips are an illustration, not a measurement.
- A later student with JEPA pretraining reached 0.9069 / 0.8997 public/private mAP [3]; see `collision-anticipation-jepa`.
- A small mismatch to know: the comparison site's data file lists BADAS-Open AP as 0.902 while `BENCHMARK.md` has 0.903; this repo uses the file `BENCHMARK.md`.

## How it works

```mermaid
flowchart LR
    W[16-frame window] --> T["teacher BADAS-Open: resize 292, centre-crop 256"]
    W --> S["student ViT-S: 224x224, flip + photometric aug"]
    T -->|soft label| LOSS["0.4 BCE(hard) + 0.6 T^2 KL(teacher || student), T = 4; last 25% of steps hard only"]
    Y[Nexar crash labels] --> LOSS
    S --> LOSS
    S --> R[collision risk]
```

- Student: `fcw_student.Student` (VideoMAE V2 ViT-S; the recipe shared with the no-teacher control is in the sibling repo `vits-video-collision-scratch`).
- Teacher labels: `docs/teacher_labeling_excerpt.py` (an excerpt of the notebook cell, not runnable alone) shows how BADAS-Open is fed (`teacher_prep`), the gate against its reference scores, and how soft labels are written to a JSON of `clip|index|end_frame -> probability`. The teacher's softmax temperature for these labels (1 or 2) is picked there by agreement with the reference scores. `train_student(..., soft=soft, alpha=0.6, temperature=4.0)` consumes them.
- Windows are drawn only where the teacher gave a label (clips it did not score keep all their windows).
- BADAS-Open weights are gated on Hugging Face (`nexar-ai/BADAS-Open`) and not included; you need your own access.

## How to train

Needs Nexar data, a 24 GB GPU, BADAS-Open access, `third_party/modeling_finetune.py` and the K710 ViT-S weights.
```python
import sys, json; sys.path.insert(0, "src/fcw")
import fcw_student as S, torch
# 1. frame cache and clips exactly as in the no-teacher repo; 2. teacher soft labels (docs/teacher_labeling_excerpt.py) -> teacher_soft_train.json
soft = {(k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])): v for k, v in json.load(open("teacher_soft_train.json")).items()}
device = torch.device("cuda"); student = S.Student("vit_s_k710_dl_from_giant.pth").to(device); student.net.with_cp = True
S.train_student(student, clips["train"], clips["val"], device, "work", "student_vits_kd", epochs=20, batch=8, soft=soft)
```
Originally run in Colab (section 3.6 of the zoo notebook); not re-run end to end after the copy (unverified).

## How to run

Commands below were run from a clean shell with Python 3.11 in a virtual environment that already had torch 2.15.0, numpy 2.4.6, opencv 5.1.0 and timm 1.0.31 (versions as in `requirements.txt`); nothing was downloaded for the check. Commands marked (unverified) were not run.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
curl -L https://raw.githubusercontent.com/OpenGVLab/VideoMAEv2/master/models/modeling_finetune.py -o third_party/modeling_finetune.py   # URL path unverified
python scripts/smoke.py                              # student + the distillation loss on synthetic windows (reads third_party/, or pass --code-dir DIR)
python scripts/check_coreml.py PATH/student_vits_kd_fp16.mlpackage   # optional, macOS + coremltools: loads the Core ML package and runs blank frames
python scripts/render_demo.py --out media/demo.mp4
```
`scripts/smoke.py` exits with a message if `modeling_finetune.py` is missing.

## Checkpoints

Weights are not in git. They are assets of the GitHub Release [v1.0](https://github.com/workcaominh-gif/vits-badas-distilled-student/releases/tag/v1.0):

- `student_vits_kd_fp16.pt`: PyTorch fp16 weights (`fcw_student.Student` state_dict with `net.*` keys), AP 0.891 / AUC 0.903 on the Nexar official test. Recovered from the project's cloud archive after this README was first written.
- `student_vits_kd_fp16.mlpackage.zip`: the Core ML fp16 package used on iPhone, load-checked with `scripts/check_coreml.py`.

Download both into `release/`. Sizes and hashes are listed on the release page; licences in NOTICE.md.

## Data and licences

Nexar Dashcam Collision Prediction dataset (Nexar Open Data License; citation in NOTICE.md). Other third-party code and models are listed in NOTICE.md. Our code is MIT (LICENSE).

## Limitations

- The teacher is also trained on Nexar videos, so the student inherits any dataset bias; the official test clips are separate from the training set.
- Single run; the 0.012 AP gap to the teacher is within what one seed can change.
- The smoke test restates the loss from `train_student` on synthetic numbers; the function itself was not run end to end here.
- Scored at the last frame only; no false-alarms-per-hour measurement on the official test.
- This is the Nexar-only student; models fine-tuned later on Vietnamese roads behave differently.
- The PyTorch weights of this run were not found locally; only the Core ML fp16 package.

## Citation of work built on

- Nexar, BADAS, 2025, arXiv 2510.14876; BADAS-Open <https://github.com/getnexar/BADAS-Open> (Apache-2.0 per its repository); V-JEPA 2, arXiv 2506.09985.
- VideoMAE V2, CVPR 2023, arXiv 2303.16727.
- Hinton, Vinyals, Dean, Distilling the Knowledge in a Neural Network, 2015.
- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
