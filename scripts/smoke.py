import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src" / "fcw"))
import numpy as np, torch
import argparse, os
import torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument("--code-dir", default=os.environ.get("VIDEOMAE_CODE_DIR", "third_party")); a = ap.parse_args()
import fcw_student as S
if not os.path.exists(os.path.join(a.code_dir, "modeling_finetune.py")):
    sys.exit("modeling_finetune.py not found in %s: fetch it from the VideoMAE V2 repository (see README)" % a.code_dir)
torch.manual_seed(0)
m = S.Student(weights=None, code_dir=a.code_dir)
print("parameters:", sum(q.numel() for q in m.parameters()))
x = torch.randint(0, 255, (2, S.FRAMES, 224, 224, 3), dtype=torch.uint8)
m.train(); opt = torch.optim.AdamW(m.groups(3e-4), lr=3e-4)
z = m(S.prep(x, True)).float(); hard = torch.tensor([0., 1.]); T, alpha = 4.0, 0.6
# the distillation term of train_student (fcw_student.py), restated on synthetic teacher probabilities
p_t = torch.tensor([0.1, 0.9]).clamp(1e-4, 1 - 1e-4); z_t = torch.log(p_t) - torch.log1p(-p_t)
q_t, q_s = torch.sigmoid(z_t / T), torch.sigmoid(z / T)
kl = q_t * (torch.log(q_t) - torch.log(q_s.clamp(1e-6))) + (1 - q_t) * (torch.log1p(-q_t) - torch.log((1 - q_s).clamp(1e-6)))
loss = (1 - alpha) * F.binary_cross_entropy_with_logits(z, hard) + alpha * T * T * kl.mean()
opt.zero_grad(); loss.backward(); opt.step(); print("distillation step OK", float(loss)); print("smoke OK")
