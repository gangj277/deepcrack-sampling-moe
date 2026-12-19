"""Evaluation on full-size images (validation 30, test 237).

Thresholds
- F1 threshold     : each model's best whole-crack F1 threshold on the validation images (operating point)
- matched FPR      : threshold giving the same validation background FPR as the reference (baseline) model
                     -> compares how well two models separate cracks from background at equal false alarms
Reported per threshold
- thin_recall  : recall on thin-crack pixels (width <= 3 px)          [main metric]
- thick_recall : recall on the remaining crack pixels (width > 3 px)
- recall, iou, bg_fpr                                                  (whole crack)
- thin_rec2 / prec2 / thin_f1_2 : 2-px tolerant thin recall, precision, F1
- frag_rate    : share of thin-crack fragments (8-connected, >= 10 px) with >= half their pixels found within 2 px
Threshold-free
- thin_band    : mean thin recall over test background FPR 0.1 % - 1 %
"""
import numpy as np
import torch
from scipy import ndimage

NB = 1000                                                       # probability histogram bins
DISK2 = (np.add.outer(np.arange(-2, 3) ** 2, np.arange(-2, 3) ** 2) <= 4)[None]


def norm_img(x):  # uint8 (B,H,W,3) tensor -> float (B,3,H,W)
    return (x.permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.25


@torch.no_grad()
def probs(m, x, dev, amp, bs=8):
    m.eval(); out = []
    for i in range(0, len(x), bs):
        xb = norm_img(torch.from_numpy(x[i:i + bs]).to(dev))
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            out.append(torch.sigmoid(m(xb).float())[:, 0].cpu().numpy())
    return np.concatenate(out)


def hist_stats(p, y, th):
    p = np.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
    b = np.clip((p * NB).astype(int), 0, NB - 1)
    return dict(fg=np.bincount(b[y], minlength=NB), bg=np.bincount(b[~y], minlength=NB), thin=np.bincount(b[th], minlength=NB))


def best_f1_thr(h):
    tp = h["fg"][::-1].cumsum()[::-1]; fp = h["bg"][::-1].cumsum()[::-1]; fn = h["fg"].sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1); k = int(np.argmax(f1))
    return k, float(f1[k]), float(fp[k] / h["bg"].sum())


def thr_for_fpr(h, fpr):
    fp = h["bg"][::-1].cumsum()[::-1] / h["bg"].sum()
    ok = np.where(fp <= fpr)[0]
    return int(ok[0]) if len(ok) else NB - 1


def per_image(p, y, th, k):
    p = np.nan_to_num(p, nan=0.0); pb = p >= k / NB
    return dict(thin_tp=(pb & th).sum((1, 2)), thin_n=th.sum((1, 2)), thick_tp=(pb & y & ~th).sum((1, 2)), thick_n=(y & ~th).sum((1, 2)),
                tp=(pb & y).sum((1, 2)), fp=(pb & ~y).sum((1, 2)), fn=(~pb & y).sum((1, 2)), bg=(~y).sum((1, 2)))


def summarize(pi):
    s = {k: v.sum() for k, v in pi.items()}
    return dict(thin_recall=float(s["thin_tp"] / s["thin_n"]), thick_recall=float(s["thick_tp"] / max(s["thick_n"], 1)),
                iou=float(s["tp"] / (s["tp"] + s["fp"] + s["fn"])), recall=float(s["tp"] / (s["tp"] + s["fn"])),
                bg_fpr=float(s["fp"] / s["bg"]))


def _fragments(D):
    if "tfrag" not in D:
        lab = np.zeros(D["tth"].shape, np.int32)
        for i in range(len(lab)):
            l, n = ndimage.label(D["tth"][i], structure=np.ones((3, 3)))
            if n:
                sz = np.bincount(l.ravel()); keep = np.where(sz >= 10)[0]; keep = keep[keep > 0]
                l = np.where(np.isin(l, keep), l, 0)
            lab[i] = l
        D["tfrag"] = lab; D["ty_d2"] = ndimage.binary_dilation(D["ty"], structure=DISK2)
    return D["tfrag"]


def tolerant(p, D, k):
    lab = _fragments(D); pb = p >= k / NB
    found = ndimage.binary_dilation(pb, structure=DISK2) & D["tth"]
    fr_f, fr_n = np.zeros(len(p)), np.zeros(len(p))
    for i in range(len(p)):
        l = lab[i]
        if l.max() == 0:
            continue
        tot = np.bincount(l.ravel()); hit = np.bincount(l[found[i]].ravel(), minlength=len(tot))
        ids = np.where(tot[1:] > 0)[0] + 1; fr_n[i] = len(ids); fr_f[i] = (hit[ids] >= 0.5 * tot[ids]).sum()
    img = dict(thin_tp2=found.sum((1, 2)), pred_n=pb.sum((1, 2)), pred_ok2=(pb & D["ty_d2"]).sum((1, 2)), frag_found=fr_f, frag_n=fr_n)
    r2 = img["thin_tp2"].sum() / D["tth"].sum(); p2 = img["pred_ok2"].sum() / max(img["pred_n"].sum(), 1)
    return dict(thin_rec2=float(r2), prec2=float(p2), thin_f1_2=float(2 * r2 * p2 / max(r2 + p2, 1e-12)),
                frag_rate=float(fr_f.sum() / max(fr_n.sum(), 1))), img


def band_recall(h, lo=1e-3, hi=1e-2):
    fp = h["bg"][::-1].cumsum()[::-1] / h["bg"].sum(); rc = h["thin"][::-1].cumsum()[::-1] / h["thin"].sum()
    o = np.argsort(fp)
    return float(np.interp(np.linspace(lo, hi, 50), fp[o], rc[o]).mean())


def evaluate(m, D, hv, ref_fpr, dev, amp):
    """hv: validation histogram of this model; ref_fpr: validation background FPR of the reference model (None = own)."""
    kf, _, vfpr = best_f1_thr(hv)
    kr = thr_for_fpr(hv, ref_fpr) if ref_fpr is not None else kf
    pt = probs(m, D["tx"], dev, amp); res, imgs = {}, {}
    for name, k in (("f1thr", kf), ("fprthr", kr)):
        pi = per_image(pt, D["ty"], D["tth"], k); tm, ti = tolerant(pt, D, k); pi.update(ti)
        res[name] = dict(thr=k / NB, **summarize(pi), **tm); imgs[name] = pi
    res["val_fpr_at_f1"] = vfpr
    res["thin_band"] = band_recall(hist_stats(pt, D["ty"], D["tth"]))
    return res, imgs
