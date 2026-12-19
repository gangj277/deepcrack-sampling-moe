"""Train one U-Net with uniform sampling and a given thin-crack loss weight, then evaluate on the test set.

  weight = 1 : baseline (BCE + Dice). Must run first for a seed: it saves the epoch-1 state and the
               reference validation FPR used by every other weight of the same seed.
  weight > 1 : starts from the baseline's epoch-1 state (paired comparison) and trains epochs 2..60 with the
               thin-weighted loss. Evaluated at its own F1 threshold and at the baseline's validation FPR.

Training follows the team common protocol: 2,160 tiles once per epoch in a seeded random order, batch 16
(135 steps/epoch), AdamW lr 1e-3 / wd 1e-4, 100-step linear warm-up then cosine decay, 60 epochs,
horizontal/vertical flips and brightness x U(0.8, 1.2) drawn per position from the seed, mixed precision
(initial loss scale 128).

usage: python train.py --data <DeepCrack dir> --out results --seed 307 --weight 1
       python train.py --data <DeepCrack dir> --out results --seed 307 --weight 5
"""
import os, json, math, time, copy, argparse
import numpy as np
import torch

from data import load_dataset
from model import UNet
import torch.nn.functional as F
from losses import bce_dice, thin_weighted, focal_dice
from metrics import probs, hist_stats, best_f1_thr, evaluate, norm_img, thr_for_fpr, per_image, summarize

BS, LR, WD, WARM, N_TILES = 16, 1e-3, 1e-4, 100, 2160
REFRESH = 27   # target gradient refreshed every 27 steps (5x per epoch), as in the 11/30 analysis


def base_order(seed, ep):                       # tile visiting order of epoch `ep`
    return np.random.default_rng([seed, ep, 1]).permutation(N_TILES)


def aug_params(seed, ep):                       # flips + brightness per position of epoch `ep`
    r = np.random.default_rng([seed, ep, 2])
    return r.random(N_TILES) < 0.5, r.random(N_TILES) < 0.5, r.uniform(0.8, 1.2, N_TILES).astype(np.float32)


class Trainer:
    def __init__(self, D, seed, weight, epochs, dev, region="thin", loss="bce"):
        self.D, self.seed, self.weight, self.epochs, self.dev = D, seed, weight, epochs, dev
        self.region, self.loss = region, loss
        self.amp = dev.type == "cuda"
        torch.manual_seed(seed); np.random.seed(seed)
        self.x = torch.from_numpy(D["x"]).to(dev); self.y = torch.from_numpy(D["y"]).to(dev); self.yth = torch.from_numpy(D["yth"]).to(dev)
        self.m = UNet().to(dev)
        self.opt = torch.optim.AdamW(self.m.parameters(), lr=LR, weight_decay=WD)
        total = epochs * N_TILES // BS
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda i: (i + 1) / WARM if i < WARM else 0.5 * (1 + math.cos(math.pi * (i - WARM) / max(1, total - WARM))))
        self.scaler = torch.amp.GradScaler("cuda", init_scale=128.0, enabled=self.amp)
        self.src = np.arange(N_TILES) // 8                                  # training image index of each tile
        self.has_thin = D["yth"].reshape(N_TILES, -1).any(1)

    def target_set(self, ep):
        """same as the 11/30 analysis: 64 training tiles with thin cracks from a seeded half of the training images"""
        g1 = np.random.default_rng([self.seed, ep, 3]).permutation(270)[:135]
        ids = np.where(np.isin(self.src, g1) & self.has_thin)[0]
        return np.sort(np.random.default_rng([self.seed, ep, 8]).choice(ids, min(64, len(ids)), replace=False))

    def target_full(self, ids):
        """balanced thin-crack target gradient over all parameters (BN eval, no augmentation): BCE on thin pixels + BCE on background"""
        self.m.eval(); P = list(self.m.parameters()); grads = [torch.zeros_like(q) for q in P]; nb = 0
        for b in range(0, len(ids), BS):
            idx = torch.as_tensor(ids[b:b + BS], device=self.dev)
            lg = self.m(norm_img(self.x[idx])); y = self.y[idx][:, None]; th = self.yth[idx][:, None]; bg = ~y
            l = F.binary_cross_entropy_with_logits(lg[th], torch.ones_like(lg[th])) + F.binary_cross_entropy_with_logits(lg[bg], torch.zeros_like(lg[bg]))
            for g, gg in zip(grads, torch.autograd.grad(l, P)): g += gg
            nb += 1
        self.m.train()
        return torch.cat([g.flatten() for g in grads]) / nb

    def state(self):
        return dict(m=copy.deepcopy(self.m.state_dict()), opt=copy.deepcopy(self.opt.state_dict()),
                    sched=self.sched.state_dict(), scaler=self.scaler.state_dict())

    def load(self, s):
        self.m.load_state_dict(s["m"]); self.opt.load_state_dict(s["opt"]); self.sched.load_state_dict(s["sched"]); self.scaler.load_state_dict(s["scaler"])

    def train_epoch(self, ep, weight, n_tiles=N_TILES, log_conflict=False):
        st = dict(steps=0, conflict=0, cos=0.0); gT = None; self.tl = torch.zeros(N_TILES, device=self.dev); acc = torch.zeros(4, device=self.dev); P = list(self.m.parameters()); tgt = self.target_set(ep) if log_conflict else None
        hf, vf, br = (torch.from_numpy(a).to(self.dev) for a in aug_params(self.seed, ep))
        seq = torch.from_numpy(base_order(self.seed, ep)).to(self.dev); self.m.train(); total = 0.0
        for b in range(0, n_tiles, BS):
            idx, pos = seq[b:b + BS], slice(b, b + BS)
            x = self.x[idx].permute(0, 3, 1, 2).float() / 255; y = self.y[idx][:, None].float(); th = self.yth[idx][:, None].float()
            h, v = hf[pos][:, None, None, None], vf[pos][:, None, None, None]
            x, y, th = (torch.where(h, t.flip(3), t) for t in (x, y, th))
            x, y, th = (torch.where(v, t.flip(2), t) for t in (x, y, th))
            x = ((x * br[pos][:, None, None, None]).clamp(0, 1) - 0.5) / 0.25
            with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.amp):
                logit = self.m(x)
            if weight == 1 and self.loss == "bce":
                lt = bce_dice(logit.float(), y)
            elif self.loss == "focal":
                lt = focal_dice(logit.float(), y)
            else:
                if self.region == "thin": reg = th
                elif self.region == "crack": reg = y
                else: reg = F.max_pool2d(th, 7, 1, 3)        # "band": thin cracks plus a 3-px neighbourhood (7x7)
                lt = thin_weighted(logit.float(), y, reg, weight)
            loss = lt.mean()
            with torch.no_grad():                    # v12 logging: per-tile loss, thin share of the BCE loss value, BCE vs Dice
                self.tl[idx] = lt.detach().float()
                bm = F.binary_cross_entropy_with_logits(logit.float(), y, reduction="none")
                acc[0] += (bm * th).sum(); acc[1] += bm.sum(); acc[2] += bm.mean((1, 2, 3)).sum()
                acc[3] += (lt.detach().float() - bm.mean((1, 2, 3))).sum() if (weight == 1 and self.loss == "bce") else 0.0
            if log_conflict and (b // BS) % REFRESH == 0:
                gT = self.target_full(tgt)
            self.opt.zero_grad(set_to_none=True); self.scaler.scale(loss).backward()
            if log_conflict:                         # measurement only: the update itself is not changed
                self.scaler.unscale_(self.opt); g = torch.cat([q.grad.flatten() for q in P])
                if torch.isfinite(g).all():
                    d = float(g @ gT); st["steps"] += 1; st["conflict"] += int(d < 0)
                    st["cos"] += d / (float(g.norm()) * float(gT.norm()) + 1e-12)
            self.scaler.step(self.opt); self.scaler.update(); self.sched.step(); total += float(loss)
        self.conf = dict(conflict=st["conflict"] / max(st["steps"], 1), cos=st["cos"] / max(st["steps"], 1), steps=st["steps"]) if log_conflict else None
        self.extra = dict(bce_thin_share=float(acc[0] / acc[1]), bce_mean=float(acc[2] / N_TILES), dice_mean=float(acc[3] / N_TILES))
        return total / (N_TILES // BS)

    def val_eval(self):
        pv = probs(self.m, self.D["vx"], self.dev, self.amp); hv = hist_stats(pv, self.D["vy"], self.D["vth"])
        k, f1, fpr = best_f1_thr(hv)
        return hv, dict(val_f1=f1, val_thr=k / 1000, val_fpr=fpr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="DeepCrack folder with train_img, train_lab, test_img, test_lab")
    ap.add_argument("--out", default="results"); ap.add_argument("--cache", default=None)
    ap.add_argument("--seed", type=int, default=307); ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--region", default="thin", choices=["thin", "crack", "band"],
                    help="pixels that get the weight: thin cracks (main), all cracks, or thin cracks + 3-px band")
    ap.add_argument("--loss", default="bce", choices=["bce", "focal"], help="focal: focal loss + Dice (no weighting)")
    ap.add_argument("--debug_tiles", type=int, default=N_TILES, help="debugging only: train on the first N positions per epoch")
    ap.add_argument("--log_conflict", action="store_true", help="log the share of steps whose gradient points against the thin-crack target")
    ap.add_argument("--test_fprs", default="0.006", help="also evaluate at these fixed TEST background FPRs (comma-separated)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cudnn.benchmark = True
    D = load_dataset(a.data, a.cache or os.path.join(a.out, "deepcrack_cache.npz"))
    w = int(a.weight) if float(a.weight).is_integer() else a.weight
    tag = "focal" if a.loss == "focal" else ("" if a.region == "thin" else a.region + "_") + f"w{w}"
    name = f"{tag}_s{a.seed}"; ref_path = os.path.join(a.out, f"reference_s{a.seed}.json"); ep1_path = os.path.join(a.out, f"epoch1_s{a.seed}.pt")
    R = Trainer(D, a.seed, a.weight, a.epochs, dev, a.region, a.loss); R.conf = None
    log = dict(seed=a.seed, weight=a.weight, region=a.region, loss=a.loss, epochs=[]); t0 = time.time()
    start = 1
    is_base = a.weight == 1 and a.loss == "bce"
    if not is_base:                              # paired with the baseline: same epoch-1 state, baseline's validation FPR
        assert os.path.exists(ep1_path) and os.path.exists(ref_path), "run --weight 1 for this seed first"
        R.load(torch.load(ep1_path, map_location=dev, weights_only=False)); start = 2
    for ep in range(start, a.epochs + 1):
        if ep == 1:
            R.loss, keep = "bce", R.loss              # epoch 1 is always the baseline loss (shared state)
        tr = R.train_epoch(ep, a.weight if ep > 1 else 1, a.debug_tiles, log_conflict=a.log_conflict and ep >= 2)
        if ep == 1:
            R.loss = keep
        if ep == 1 and is_base:
            torch.save(R.state(), ep1_path)
        hv, vm = R.val_eval(); rec = dict(epoch=ep, train_loss=tr, **vm)
        if R.conf: rec.update(R.conf); R.conf = None
        rec.update(R.extra)
        if is_base:                                  # thin-pixel share among the hardest tiles of this epoch (by training loss)
            ts = R.yth.reshape(N_TILES, -1).float().mean(1); order = torch.argsort(R.tl, descending=True)
            crack = R.y.reshape(N_TILES, -1).any(1); oc = order[crack[order]]
            rec.update(thin_share_all=float(ts.mean()), thin_share_top25=float(ts[order[:540]].mean()), thin_share_top10=float(ts[order[:216]].mean()),
                       thin_share_crack=float(ts[crack].mean()), thin_share_crack_top25=float(ts[oc[:len(oc) // 4]].mean()))
        log["epochs"].append(rec)
        print(f"[{name}] ep{ep:2d} loss={tr:.4f} valF1={vm['val_f1']:.4f} bceThin={rec['bce_thin_share']:.4f}" + (f" share all/top25={rec['thin_share_all']:.4f}/{rec['thin_share_top25']:.4f}" if 'thin_share_all' in rec else "") + (f" conflict={rec['conflict']:.3f} cos={rec['cos']:+.4f}" if 'conflict' in rec else ""), flush=True)
    ref = best_f1_thr(hv)[2] if is_base else json.load(open(ref_path))["ref_fpr"]
    if is_base:
        json.dump(dict(seed=a.seed, ref_fpr=ref), open(ref_path, "w"))
    res, imgs = evaluate(R.m, D, hv, ref, dev, R.amp)
    pt = probs(R.m, D["tx"], dev, R.amp); ht = hist_stats(pt, D["ty"], D["tth"])
    for f_ in (float(s) for s in a.test_fprs.split(",")):
        k = thr_for_fpr(ht, f_); pi = per_image(pt, D["ty"], D["tth"], k)
        res[f"testfpr_{f_:g}"] = dict(thr=k / 1000, **summarize(pi)); imgs[f"testfpr_{f_:g}"] = pi
    log.update(final=res, ref_fpr=ref, minutes=(time.time() - t0) / 60)
    json.dump(log, open(os.path.join(a.out, name + ".json"), "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(a.out, name + "_img.npz"), **{f"{t}__{k}": v for t, d in imgs.items() for k, v in d.items()})
    torch.save(R.m.state_dict(), os.path.join(a.out, name + "_final.pt"))
    f, r = res["f1thr"], res["fprthr"]
    print(f"[{name}] FINAL | matched FPR: thin={r['thin_recall']:.4f} thick={r['thick_recall']:.4f} iou={r['iou']:.4f} | "
          f"F1 thr: thin={f['thin_recall']:.4f} thick={f['thick_recall']:.4f} iou={f['iou']:.4f} | band={res['thin_band']:.4f} | "
          f"{log['minutes']:.1f} min" + "".join(f" | test FPR {k[8:]}: thin={v['thin_recall']:.4f} thick={v['thick_recall']:.4f} fpr={v['bg_fpr']:.5f}" for k, v in res.items() if k.startswith("testfpr_")), flush=True)


if __name__ == "__main__":
    main()
