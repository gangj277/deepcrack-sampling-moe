"""Large-scale check of loss-based hard-example sampling: CrackSeg9k (~6.7k train images) + SegFormer-B2 (ImageNet-pretrained, 27M).

arms (same number of draws per epoch = size of train pool, same everything else)
  uniform : every image once per epoch, random order
  hard4x  : from epoch 2, draw with replacement with prob ~ 4^(loss rank / (N-1))  (team L `hard4x`: top 1.85x, bottom 0.46x)
  late    : uniform for the first 30% of epochs, then hard4x  ("focus on hard examples late in training")
  *_c     : same, but only crack-containing images are ranked (empty-mask images keep weight 1; soft Dice is ~1 on them)
pairing   : the uniform run of a seed saves its state after epoch 1 and after the late switch; other arms start from it
switch    : at the first hard epoch every train image's loss is re-measured once (eval mode, centre crop)
histograms: 2000 bins in logit space [-10, 10] so the high-confidence end does not saturate
loss rank = each image's last observed training loss (BCE + soft Dice, team baseline loss)
outputs per run: json summary + npz with per-epoch val / DeepCrack-test histograms and final per-image test histograms
"""
import os, json, math, time, argparse, threading, queue, shutil
import numpy as np
import torch
import torch.nn.functional as F

NB, ZMAX = 2000, 10.0
WORK = os.environ.get('BIG_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs'))  # Colab run: /content
R = os.path.join(WORK, 'cs9k')
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def soft_dice(logit, y):
    p = torch.sigmoid(logit); inter = (p * y).sum((1, 2, 3))
    return 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)


def bce_dice(logit, y):
    return F.binary_cross_entropy_with_logits(logit, y, reduction='none').mean((1, 2, 3)) + soft_dice(logit, y)


def build_model(name):
    from transformers import SegformerForSemanticSegmentation
    return SegformerForSemanticSegmentation.from_pretrained(name, num_labels=1, ignore_mismatched_sizes=True)


def forward(m, x):  # x float (B,3,H,W) normalized -> logits (B,1,H,W)
    lg = m(pixel_values=x).logits
    return F.interpolate(lg, size=x.shape[-2:], mode='bilinear', align_corners=False)


def img_hists(z, y):  # z logits (B,H,W) on gpu, y uint8 (B,H,W) on gpu -> (B,3,NB) int64 [crack, bg, thin]
    p = z; b = ((z.clamp(-ZMAX, ZMAX) + ZMAX) * (NB / (2 * ZMAX))).long().clamp_(0, NB - 1); out = torch.zeros(len(p), 3, NB, dtype=torch.long, device=p.device)
    for c, msk in enumerate((y > 0, y == 0, y == 2)):
        idx = b + torch.arange(len(p), device=p.device).view(-1, 1, 1) * NB
        out[:, c] = torch.bincount(idx[msk], minlength=len(p) * NB).view(len(p), NB)
    return out


@torch.no_grad()
def eval_set(m, X, Y, dev, bs=16):
    m.eval(); H = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(dev).permute(0, 3, 1, 2).float() / 255
        x = (x - MEAN.to(dev)) / STD.to(dev)
        with torch.autocast('cuda', dtype=torch.float16):
            lg = m(pixel_values=x).logits
        z = torch.nan_to_num(F.interpolate(lg.float(), size=x.shape[-2:], mode='bilinear', align_corners=False)[:, 0], nan=-ZMAX)
        H.append(img_hists(z, torch.from_numpy(np.ascontiguousarray(Y[i:i + bs])).to(dev)).cpu())
    return torch.cat(H).numpy().astype(np.int32)


@torch.no_grad()
def full_losses(m, X, Y, dev, bs=32):  # every train image's BCE+Dice, eval mode, centre 384 crop, no augmentation
    m.eval(); out = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + bs, 8:392, 8:392])).to(dev).permute(0, 3, 1, 2).float() / 255
        y = torch.from_numpy(np.ascontiguousarray(Y[i:i + bs, 8:392, 8:392])).to(dev)[:, None].float().clamp_(max=1)
        with torch.autocast('cuda', dtype=torch.float16):
            lg = forward(m, (x - MEAN.to(dev)) / STD.to(dev))
        out.append(bce_dice(lg.float(), y).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def summ(h):  # h (3,NB) aggregated -> best-F1 operating point
    fg, bg, th = h; tp = fg[::-1].cumsum()[::-1]; fp = bg[::-1].cumsum()[::-1]; fn = fg.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1); k = int(np.argmax(f1))
    return dict(f1=float(f1[k]), thr=1 / (1 + math.exp(-(k * 2 * ZMAX / NB - ZMAX))), fpr=float(fp[k] / bg.sum()), iou=float(tp[k] / max(tp[k] + fp[k] + fn[k], 1)),
                thin=float(th[k:].sum() / max(th.sum(), 1)))


class Prefetch:
    def __init__(s, X, Y, order, bs, seed, ep):
        s.q = queue.Queue(maxsize=6); r = np.random.default_rng([seed, ep, 2]); n = len(order)
        s.aug = (r.integers(0, 17, n), r.integers(0, 17, n), r.random(n) < 0.5, r.random(n) < 0.5, r.uniform(0.8, 1.2, n).astype(np.float32))
        s.X, s.Y, s.order, s.bs = X, Y, order, bs
        threading.Thread(target=s.run, daemon=True).start()

    def run(s):
      try:
        for b in range(0, len(s.order) - s.bs + 1, s.bs):
            idx = s.order[b:b + s.bs]; oy, ox, hf, vf, br = (a[b:b + s.bs] for a in s.aug)
            x = np.stack([s.X[i, a:a + 384, c:c + 384] for i, a, c in zip(idx, oy, ox)])
            y = np.stack([s.Y[i, a:a + 384, c:c + 384] for i, a, c in zip(idx, oy, ox)])
            s.q.put((idx, torch.from_numpy(x).pin_memory(), torch.from_numpy(y).pin_memory(), hf, vf, br))
        s.q.put(None)
      except BaseException as e:
        s.q.put(e)

    def __iter__(s):
        while True:
            it = s.q.get()
            if it is None:
                return
            if isinstance(it, BaseException):
                raise it
            yield it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='uniform'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--model', default='nvidia/mit-b2'); ap.add_argument('--out', default=os.path.join(WORK, 'bigres'))
    ap.add_argument('--F', type=float, default=4.0); ap.add_argument('--late_frac', type=float, default=0.3)
    ap.add_argument('--limit', type=int, default=0, help='benchmark: stop after this many steps')
    ap.add_argument('--sub', type=int, default=0, help='smoke test: use only the first SUB train images and small eval sets')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); name = f'{a.arm}_s{a.seed}'
    dev = torch.device('cuda'); torch.backends.cudnn.benchmark = True; torch.manual_seed(a.seed); np.random.seed(a.seed)
    t0 = time.time()
    X = np.load(f'{R}/train_x.npy', mmap_mode='r'); Y = np.load(f'{R}/train_y.npy', mmap_mode='r')   # page cache, not RSS
    VX, VY = np.load(f'{R}/val_x.npy'), np.load(f'{R}/val_y.npy')
    DX, DY = np.load(f'{R}/dc_test_x.npy'), np.load(f'{R}/dc_test_y.npy')
    src = np.array([n.split('_')[0] for n in json.load(open(f'{R}/meta.json'))['train']])
    if a.sub:
        X, Y, src, VX, VY, DX, DY = X[:a.sub], Y[:a.sub], src[:a.sub], VX[:32], VY[:32], DX[:16], DY[:16]
    N = len(X); E = a.epochs; steps = N // a.bs; assert len(src) == N
    shutil.copy(f'{R}/meta.json', a.out)
    print(name, 'N', N, 'load %.0fs' % (time.time() - t0), flush=True)
    m = build_model(a.model).to(dev)
    enc = [p for n, p in m.named_parameters() if n.startswith('segformer.')]; head = [p for n, p in m.named_parameters() if not n.startswith('segformer.')]
    opt = torch.optim.AdamW([dict(params=enc, lr=1e-4), dict(params=head, lr=1e-3)], weight_decay=0.01)
    total, warm = E * steps, 300
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler('cuda')
    last = np.full(N, np.nan, np.float32); L = np.full((E, N), np.nan, np.float16); C = np.zeros((E, N), np.uint8)
    late_from = max(1, int(round(a.late_frac * E)))
    hard_from = {'uniform': 10 ** 9, 'hard4x': 1, 'hard4x_c': 1, 'late': late_from, 'late_c': late_from}[a.arm]
    empty = np.array([not Y[i].any() for i in range(N)])   # images with no crack pixel (soft Dice ~1 there)
    print('empty-mask images in train: %d (%.1f%%)' % (empty.sum(), 100 * empty.mean()), flush=True)
    log, VH, DH = [], [], []; mean, std = MEAN.to(dev), STD.to(dev); step = 0; vh = dh = None; refresh = None
    ck_run = f'{a.out}/{name}_ck.pt'; shared = lambda k: f'{a.out}/shared_s{a.seed}_ep{k}.pt'

    def save(path, ep):
        torch.save(dict(ep=ep, m=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), step=step,
                        last=last, L=L, C=C, log=log, VH=VH, DH=DH, vh=vh, dh=dh, refresh=refresh,
                        trng=torch.get_rng_state(), crng=torch.cuda.get_rng_state()), path + '.tmp')
        os.replace(path + '.tmp', path)
    start = 0
    src_ck = ck_run if os.path.exists(ck_run) else (shared(hard_from) if a.arm != 'uniform' else None)
    if src_ck:
        assert os.path.exists(src_ck), f'missing {src_ck}: run the uniform arm of this seed first'
        s = torch.load(src_ck, map_location=dev, weights_only=False)
        m.load_state_dict(s['m']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched']); scaler.load_state_dict(s['scaler'])
        torch.set_rng_state(s['trng'].cpu()); torch.cuda.set_rng_state(s['crng'].cpu())
        last, L, C, log, VH, DH, vh, dh, step, refresh = (s[k] for k in ('last', 'L', 'C', 'log', 'VH', 'DH', 'vh', 'dh', 'step', 'refresh'))
        last = last.copy(); start = s['ep'] + 1; del s
        print(f'resumed from {src_ck} at epoch {start + 1}', flush=True)
    for ep in range(start, E):
        te = time.time()
        if ep == hard_from:
            t1 = time.time(); last = full_losses(m, X, Y, dev); refresh = last.copy(); print('loss refresh %.0fs' % (time.time() - t1), flush=True)
        if ep >= hard_from:
            seen = ~np.isnan(last); lv = np.where(seen, last, np.nanmedian(last))
            if a.arm.endswith('_c'):   # rank only crack-containing images; empty-mask images keep weight 1
                ne = ~empty; k = int(ne.sum()); rr = np.empty(k); rr[np.argsort(lv[ne], kind='stable')] = np.arange(k) / (k - 1)
                w = np.ones(N); wn = a.F ** rr; w[ne] = wn / wn.mean(); p = w / w.sum()
            else:
                r = np.empty(N); r[np.argsort(lv, kind='stable')] = np.arange(N) / (N - 1)
                p = a.F ** r; p /= p.sum()
            order = np.random.default_rng([a.seed, ep, 3]).choice(N, N, p=p)
        else:
            order = np.random.default_rng([a.seed, ep, 1]).permutation(N)
        np.add.at(C[ep], order[:steps * a.bs], 1)
        m.train(); tl = 0.0
        for idx, x, y, hf, vf, br in Prefetch(X, Y, order, a.bs, a.seed, ep):
            x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255; y = y.to(dev, non_blocking=True)[:, None].float().clamp_(max=1)
            h = torch.from_numpy(hf).to(dev).view(-1, 1, 1, 1); v = torch.from_numpy(vf).to(dev).view(-1, 1, 1, 1)
            x, y = (torch.where(h, t.flip(3), t) for t in (x, y)); x, y = (torch.where(v, t.flip(2), t) for t in (x, y))
            x = ((x * torch.from_numpy(br).to(dev).view(-1, 1, 1, 1)).clamp(0, 1) - mean) / std
            with torch.autocast('cuda', dtype=torch.float16):
                lg = forward(m, x)
            lt = bce_dice(lg.float(), y); loss = lt.mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss at step {step}')
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            lv = lt.detach().cpu().numpy(); last[idx] = lv; L[ep, idx] = lv; tl += float(loss.detach()); step += 1
            if a.limit and step >= a.limit:
                torch.cuda.synchronize(); dt = time.time() - te
                print(f'BENCH {step} steps {dt:.1f}s -> {dt / step:.3f}s/step, epoch ~{dt / step * steps / 60:.1f} min, mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
                t1 = time.time(); vh = eval_set(m, VX, VY, dev); print('val eval %.0fs' % (time.time() - t1), flush=True); return
        ttrain = time.time() - te
        vh = eval_set(m, VX, VY, dev); dh = eval_set(m, DX, DY, dev)
        VH.append(vh.sum(0)); DH.append(dh.sum(0)); vs, ds = summ(VH[-1]), summ(DH[-1])
        uniq = float((C[ep] > 0).mean()); hs = {s: float(C[ep][src == s].sum() / max((src == s).sum(), 1)) for s in np.unique(src)}
        log.append(dict(ep=ep + 1, loss=tl / steps, val=vs, dc=ds, unique=uniq, draws_per_img_by_src=hs, train_min=ttrain / 60, min=(time.time() - te) / 60))
        save(ck_run, ep)
        if a.arm == 'uniform' and ep + 1 in (1, late_from):
            save(shared(ep + 1), ep)
        print(f'[{name}] ep{ep + 1} loss {tl / steps:.4f} | val F1 {vs["f1"]:.4f} IoU {vs["iou"]:.4f} thin {vs["thin"]:.4f} | DC F1 {ds["f1"]:.4f} thin {ds["thin"]:.4f} | uniq {uniq:.2f} | {ttrain / 60:.1f}+{(time.time() - te - ttrain) / 60:.1f} min', flush=True)
    t1 = time.time(); CX, CY = np.load(f'{R}/cs_test_x.npy', mmap_mode='r'), np.load(f'{R}/cs_test_y.npy', mmap_mode='r')
    if a.sub:
        CX, CY = CX[:32], CY[:32]
    ch = eval_set(m, CX, CY, dev); print('cs_test eval %.0fs' % (time.time() - t1), flush=True)
    np.savez_compressed(f'{a.out}/{name}.npz', val_hist=np.stack(VH), dc_hist=np.stack(DH), val_img=vh, dc_img=dh, cs_img=ch, loss=L, counts=C, empty=empty,
                        refresh=refresh if refresh is not None else np.zeros(0, np.float32))
    json.dump(dict(arm=a.arm, seed=a.seed, epochs=E, bs=a.bs, model=a.model, F=a.F, hard_from=hard_from, N=N, log=log,
                   cs=summ(ch.sum(0)), minutes=(time.time() - t0) / 60), open(f'{a.out}/{name}.json', 'w'), indent=1)
    os.remove(ck_run)
    print(f'[{name}] FINAL cs {summ(ch.sum(0))} | {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
