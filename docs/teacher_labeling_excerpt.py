"""EXCERPT of the notebook cell that labelled the training windows with BADAS-Open and trained the distilled student.
Not runnable alone: it expects, from earlier cells, `tnet` (BADAS-Open loaded the way its own loader does), `S` (fcw_student),
`clips`, `tclips` (official test clips), `ref` (reference scores of the teacher on those clips), `audit`, `device`, `OUT`,
`DATA`, `WEIGHTS`, `spearmanr`. The notebook is in the sibling repo dashcam-collision-model-zoo.
"""
# Teacher, second try: feed it the way its own code does (processor: resize short side to 292, centre crop 256, normalise).
# Gate: it must reproduce yesterday's scores on the test clips. Only then label the training windows and train the distilled student.
import torch.nn.functional as F, gc
MEAN_T = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1); STD_T = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)
def teacher_prep(x):   # uint8 B x 16 x 224 x 224 x 3 -> float B x 16 x 3 x 256 x 256
    b, t = x.shape[:2]
    x = x.permute(0, 1, 4, 2, 3).reshape(b * t, 3, 224, 224).float() / 255
    x = F.interpolate(x, size=(292, 292), mode='bilinear', antialias=True, align_corners=False)[:, :, 18:274, 18:274]
    return (x.reshape(b, t, 3, 256, 256) - MEAN_T) / STD_T
@torch.no_grad()
def teacher_logits(items, batch=16, every=0):
    arrays, out, t0 = {}, [], time.time()
    for s in range(0, len(items), batch):
        part = items[s:s + batch]
        x = np.stack([S._window(arrays.setdefault(c['array'], np.load(c['array'], mmap_mode='r')), e) for c, e in part])
        with torch.autocast('cuda'):
            out.append(tnet(teacher_prep(torch.from_numpy(x).to(device))).float().cpu())
        if every and (s // batch) % every == 0:
            print(f'teacher {s}/{len(items)} windows, {(time.time() - t0) / 60:.1f} min', flush=True)
    return torch.cat(out)
t0 = time.time(); z = teacher_logits([(c, c['frames'] - 1) for c in tclips]); sec = time.time() - t0
print('windows/s', round(len(tclips) / sec, 1))
fit = {}
for T in (1.0, 2.0):
    p = torch.softmax(z / T, 1)[:, 1].numpy()
    fit[T] = float(np.abs(p - ref).mean())
    print('temperature', T, '| mean abs diff vs yesterday', round(fit[T], 4), '| rank corr', round(float(spearmanr(p, ref)[0]), 4))
    audit(f'teacher on cached frames T={T}', {c['id']: float(v) for c, v in zip(tclips, p)})
T_BEST = min(fit, key=fit.get); p = torch.softmax(z / T_BEST, 1)[:, 1].numpy()
from sklearn.metrics import average_precision_score as _ap
labels_t = np.array([c['label'] for c in tclips])
ap_now, ap_ref, rho = _ap(labels_t, p), _ap(labels_t, ref), float(spearmanr(p, ref)[0])
print('GATE: AP now', round(ap_now, 4), 'AP yesterday', round(ap_ref, 4), 'rank corr', round(rho, 4))
assert ap_now > ap_ref - 0.015 and rho > 0.9, 'teacher on cached frames does not match its real scores - stop'
SOFT_PATH = OUT + '/teacher_soft_train.json'
items = [(c, e) for c in clips['train'] for e in range(c['frames'] - 1, S.FRAMES - 2, -2)]
if os.path.exists(SOFT_PATH):
    soft_json = json.load(open(SOFT_PATH))
else:
    zt = teacher_logits(items, every=100)
    pt = torch.softmax(zt / T_BEST, 1)[:, 1].numpy()
    soft_json = {f"{c['id']}|{c['index']}|{e}": float(v) for (c, e), v in zip(items, pt)}
    json.dump(soft_json, open(SOFT_PATH, 'w'))
soft = {(k.split('|')[0], int(k.split('|')[1]), int(k.split('|')[2])): v for k, v in soft_json.items()}
hard = {(c['id'], c['index'], e): (c['label'], c['times'][e]) for c, e in items}
late = [soft[k] for k, (y, t) in hard.items() if y == 1 and t >= -S.WINDOW]; early = [soft[k] for k, (y, t) in hard.items() if y == 1 and t <= -S.SAFE]; normal = [soft[k] for k, (y, t) in hard.items() if y == 0]
print('teacher labels:', len(soft), '| mean risk: last 1.5 s before collision', round(float(np.mean(late)), 3), '| 2.5 s or more before', round(float(np.mean(early)), 3), '| normal driving', round(float(np.mean(normal)), 3))
del tnet, teacher; gc.collect(); torch.cuda.empty_cache()
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
student = S.Student(WEIGHTS).to(device); student.net.with_cp = True
print('GPU GB in use before training:', round(torch.cuda.memory_allocated() / 2**30, 2))
best = S.train_student(student, clips['train'], clips['val'], device, OUT, 'student_vits_kd', epochs=20, batch=8, soft=soft)
scores = S.score_test(student, tclips, device)
json.dump(scores, open(OUT + '/student_vits_kd_test.json', 'w'))
row = S.official(scores, DATA + '/solution.csv'); row.update(best_epoch=best['epoch'], val_mAP=best['score'], teacher_temperature=T_BEST)
json.dump(row, open(OUT + '/report_student_kd.json', 'w'))
print('DISTILLED', {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})