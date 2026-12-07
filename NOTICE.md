# Third-party code, models and data

Our code (MIT, see LICENSE) is our own implementation from papers and write-ups. Licences marked (unverified) were not checked against the upstream text.

## Code and models built on
- **BADAS-Open** (Nexar), Apache-2.0 per its repository <https://github.com/getnexar/BADAS-Open>: teacher. Weights not included; it builds on V-JEPA 2 (Meta).
- **VideoMAE V2** (OpenGVLab), ViT-S weights and `modeling_finetune.py`: <https://github.com/OpenGVLab/VideoMAEv2>. Not copied here (licence unverified); fetch into `third_party/`.

## Data
- **Nexar Dashcam Collision Prediction dataset**, Nexar Open Data License. Required citation:
  Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
  The clips in `media/clips/` are excerpts of at most 10 s each (from the dataset's training videos, in our held-out split), shown with this model's saved outputs. They remain Nexar's.
