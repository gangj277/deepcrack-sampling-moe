"""본/못 본 모델 차이로 '진짜 어려운 타일'을 고르는 샘플링 실험 (Colab용, 자체 구현).

gen4 (주 실험군): 점수 = 직전 타일 손실 × (그 사진을 본 참조 모델 손실 ÷ 못 본 참조 모델 손실).
  - 비율이 1에 가까우면 사진을 봐도 안 봐도 똑같이 어려운 타일(일반적인 어려움) → 손실이 크면 더 뽑음
  - 비율이 작으면 그 사진을 봐야만 풀리는 타일(사진 고유의 어려움) → 손실이 커도 점수가 깎임
기존 rho4는 점수 = 직전 손실 − 못 본 모델 손실 ≈ −(차이)라서 어려움의 크기를 보지 않는다.

(아래는 이전 2×2 설명, 참고용)

2×2 설계: 손실을 재는 곳(타일 전체 / 균열 픽셀) × 못 본 모델의 손실을 빼는지(아니오 / 예)
  loss4 : 타일 전체 손실(BCE+Dice) 순위 4배
  rho4  : 타일 전체 손실 − 못 본 참조 모델의 타일 손실, 순위 4배
  C     : 균열 픽셀 BCE 평균 순위 4배
  CR    : 균열 픽셀 BCE 평균 − 못 본 참조 모델의 균열 픽셀 BCE 평균, 순위 4배 (주 실험군)
  uniform : 모든 타일을 epoch마다 한 번씩
주 지표: 시험 배경 오탐률 0.6%에 맞춘 임계값에서 가는 균열 재현율, 균등 대비 차이, 시험 사진 부트스트랩 95% 구간.

사용:
  python gen_rule.py --root DATA --out OUT --ref               # 참조 모델 두 개 학습, 못 본 손실 저장
  python gen_rule.py --root DATA --out OUT --arm gen4 --seed 1201
  python gen_rule.py --root DATA --out OUT --summary           # cr_summary.md 작성
"""
import argparse, glob, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

XS, YS, T = [0, 96, 192, 288], [0, 128], 256          # 544×384 사진 한 장에서 256×256 타일 8개(겹침)
ARMS = ['uniform', 'loss4', 'rho4', 'gen4', 'C', 'CR']
MIN_CRACK_PX = 64                                       # 균열 픽셀이 이보다 적은 타일은 C·CR에서 맨 아래 순위
FACTOR = 4.0                                            # 최상위 약 1.85배, 최하위 약 0.46배
TARGET_FPR = 0.006
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


# ---------------- 데이터 ----------------
def names_in(d):
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(d, '*.jpg')))


def split(root, val_list=None, quick=False):
    tr = names_in(os.path.join(root, 'train_img'))
    te = names_in(os.path.join(root, 'test_img'))
    if val_list and os.path.exists(val_list):
        val = [l.strip() for l in open(val_list) if l.strip()]
    else:
        val = sorted(np.random.RandomState(0).permutation(tr)[:30].tolist())
    train = [n for n in tr if n not in set(val)]
    if quick:
        train, val, te = train[:8], val[:3], te[:6]
    return train, val, te


def load(root, sub, name):
    img = np.asarray(Image.open(os.path.join(root, sub + '_img', name + '.jpg')).convert('RGB'))
    lab = np.asarray(Image.open(os.path.join(root, sub + '_lab', name + '.png')).convert('L')) > 127
    if img.shape[0] > img.shape[1]:                     # 세로 사진 47장은 반시계 90도로 돌려 544×384로 맞춤(팀 코드와 같음)
        img, lab = np.rot90(img, 1).copy(), np.rot90(lab, 1).copy()
    return img, lab


def thin_of(lab):
    """가는 균열(팀 정의에 맞춤): 균열 중심선(skeleton)에서 배경까지 거리 r이 2 이하(폭 2r−1 ≤ 3px)인 중심선에
    가장 가까운 균열 픽셀."""
    from skimage.morphology import skeletonize
    if not lab.any():
        return lab.copy()
    sk = skeletonize(lab); d = ndimage.distance_transform_edt(lab)
    _, (iy, ix) = ndimage.distance_transform_edt(~sk, return_indices=True)
    return lab & (d[iy, ix] <= 2)


def build_tiles(root, train):
    X, Y, TH, P = [], [], [], []
    for pi, n in enumerate(train):
        img, lab = load(root, 'train', n)
        th = thin_of(lab)
        for y in YS:
            for x in XS:
                X.append(img[y:y + T, x:x + T]); Y.append(lab[y:y + T, x:x + T]); TH.append(th[y:y + T, x:x + T]); P.append(pi)
    X = torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2).contiguous()            # uint8 N×3×T×T
    Y = torch.from_numpy(np.stack(Y)[:, None].astype(np.uint8))
    TH = np.stack(TH)
    return X, Y, TH, np.array(P)


# ---------------- 모델 (폭 16 U-Net, 약 194만 파라미터) ----------------
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        c = [w, w * 2, w * 4, w * 8, w * 16]
        self.enc = nn.ModuleList([block(3, c[0])] + [block(c[i], c[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([block(c[i] * 2, c[i]) for i in reversed(range(4))])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        s = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            s.append(x)
        x = s.pop()
        for u, d in zip(self.up, self.dec):
            x = d(torch.cat([u(x), s.pop()], 1))
        return self.out(x)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep(xb):
    return (xb.float() / 255 - MEAN.to(xb.device)) / STD.to(xb.device)


def tile_losses(logit, y):
    """타일별 (BCE+Dice 손실, 균열 픽셀 BCE 평균, 균열 픽셀 수)."""
    logit = logit.float(); y = y.float()
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction='none')
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    npx = y.sum((1, 2, 3))
    crack_bce = (bce * y).sum((1, 2, 3)) / npx.clamp(min=1)
    return bce.mean((1, 2, 3)) + dice, crack_bce, npx


# ---------------- 샘플링 ----------------
def schedule(score, rng, n):
    """점수 순위로 뽑는 횟수 기대값 w = F^r / 평균, 확률적 반올림, 합은 n개로 맞춤."""
    order = np.lexsort((rng.random(n), score))            # 동점(−inf 등)은 무작위 순서
    r = np.empty(n); r[order] = np.arange(n) / (n - 1)
    w = FACTOR ** r; w = w / w.mean()
    cnt = np.floor(w).astype(int) + (rng.random(n) < (w - np.floor(w)))
    while cnt.sum() != n:
        if cnt.sum() < n:
            cnt[rng.choice(n, p=w / w.sum())] += 1
        else:
            j = rng.choice(np.flatnonzero(cnt > 0)); cnt[j] -= 1
    return cnt


def scores_for(arm, last_loss, last_cbce, npx, ref):
    if arm == 'loss4':
        return last_loss.copy()
    if arm == 'rho4':
        return last_loss - ref['loss']
    if arm == 'gen4':
        return last_loss * np.clip(ref['seen'] / np.maximum(ref['loss'], 1e-6), 0, 1.5)
    s = last_cbce.copy() if arm == 'C' else last_cbce - ref['cbce']
    s[npx < MIN_CRACK_PX] = -np.inf
    return s


# ---------------- 학습 ----------------
def train_model(X, Y, idx_pool, arm, seed, epochs, ref=None, log=None, bs=16, TH=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n = len(idx_pool)
    m = UNet().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * math.ceil(n / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler('cuda', enabled=DEV == 'cuda')
    last_loss = np.zeros(n); last_cbce = np.zeros(n)
    npx = Y[torch.as_tensor(idx_pool, device=Y.device)].float().sum((1, 2, 3)).cpu().numpy()
    thin_px = TH[idx_pool].reshape(n, -1).sum(1) if TH is not None else None
    stats = []
    for ep in range(epochs):
        if arm == 'uniform' or ep == 0:
            cnt = np.ones(n, int)
        else:
            cnt = schedule(scores_for(arm, last_loss, last_cbce, npx, ref), rng, n)
        if ep > 0 and arm != 'uniform':
            rep = cnt >= 2
            qd = None
            if ref is not None and 'qhard' in ref:
                qd = [float(cnt[ref['qhard'] == k].mean()) for k in range(4)]
            stats.append(dict(epoch=ep, unique=int((cnt > 0).sum()), max_rep=int(cnt.max()),
                              rep_nocrack=float((npx[rep] == 0).mean()) if rep.any() else 0.0,
                              rep_small=float((npx[rep] < MIN_CRACK_PX).mean()) if rep.any() else 0.0,
                              thin_share=float((cnt * thin_px).sum() / (cnt.sum() * T * T)) if thin_px is not None else None,
                              draws_by_unseen_quartile=qd))
        order = np.repeat(np.arange(n), cnt); rng.shuffle(order)
        m.train()
        for b in range(0, n, bs):
            loc = order[b:b + bs]; gi = torch.as_tensor(idx_pool[loc], device=X.device)
            xb = X[gi].to(DEV, non_blocking=True); yb = Y[gi].to(DEV, non_blocking=True)
            if rng.random() < 0.5: xb, yb = xb.flip(3), yb.flip(3)
            if rng.random() < 0.5: xb, yb = xb.flip(2), yb.flip(2)
            with torch.autocast(device_type='cuda', enabled=DEV == 'cuda'):
                logit = m(prep(xb))
            lt, cb, _ = tile_losses(logit, yb)
            loss = lt.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            last_loss[loc] = lt.detach().cpu().numpy(); last_cbce[loc] = cb.detach().cpu().numpy()
        if log: log(f'  {arm} seed {seed} epoch {ep + 1}/{epochs} loss {float(np.mean(last_loss)):.4f}')
    return m, stats


@torch.no_grad()
def tile_eval(m, X, Y, idx, bs=32):
    m.eval(); L, C = [], []
    for b in range(0, len(idx), bs):
        gi = torch.as_tensor(idx[b:b + bs], device=X.device)
        lt, cb, _ = tile_losses(m(prep(X[gi].to(DEV))), Y[gi].to(DEV))
        L.append(lt.cpu().numpy()); C.append(cb.cpu().numpy())
    return np.concatenate(L), np.concatenate(C)


@torch.no_grad()
def predict(m, root, sub, names):
    m.eval(); out = []
    for n in names:
        img, _ = load(root, sub, n)
        x = torch.from_numpy(img).permute(2, 0, 1)[None].to(DEV)
        out.append(torch.sigmoid(m(prep(x)))[0, 0].float().cpu().numpy().astype(np.float16))
    return out


def per_image_counts(probs, labs, thins, t):
    rows = []
    for p, l, th in zip(probs, labs, thins):
        pos = p > t
        rows.append([int((pos & th).sum()), int(th.sum()), int((pos & l).sum()), int(l.sum()), int((pos & ~l).sum()), int((~l).sum())])
    return rows


def thr_fpr(probs, labs, fpr):
    bg = np.concatenate([p[~l].astype(np.float32) for p, l in zip(probs, labs)])
    k = int(len(bg) * (1 - fpr))
    return float(np.partition(bg, k)[k])


def thr_valf1(probs, labs):
    best, bt = -1, 0.5
    P = np.concatenate([p.ravel() for p in probs]).astype(np.float32); Lb = np.concatenate([l.ravel() for l in labs])
    for t in np.linspace(0.05, 0.95, 91):
        pos = P > t; tp = (pos & Lb).sum(); f1 = 2 * tp / (pos.sum() + Lb.sum() + 1e-9)
        if f1 > best: best, bt = f1, float(t)
    return bt


# ---------------- 실행 단위 ----------------
def run_ref(a):
    train, val, te = split(a.root, a.val_list, a.quick)
    X, Y, TH, P = build_tiles(a.root, train); X, Y = X.to(DEV), Y.to(DEV)
    rng = np.random.RandomState(0); perm = rng.permutation(len(train)); half = set(perm[:len(train) // 2].tolist())
    inA = np.array([p in half for p in P])
    loss = np.zeros(len(P)); cbce = np.zeros(len(P)); seen = np.zeros(len(P)); seen_c = np.zeros(len(P))
    for name, pool, other in [('A', np.flatnonzero(inA), np.flatnonzero(~inA)), ('B', np.flatnonzero(~inA), np.flatnonzero(inA))]:
        print(f'reference model {name}: train {len(pool)} tiles'); t0 = time.time()
        m, _ = train_model(X, Y, pool, 'uniform', 0, a.epochs, log=print if a.verbose else None)
        l, c = tile_eval(m, X, Y, other)                  # 이 모델이 못 본 타일의 손실
        loss[other] = l; cbce[other] = c
        l, c = tile_eval(m, X, Y, pool)                   # 이 모델이 본 타일의 손실
        seen[pool] = l; seen_c[pool] = c
        torch.save(m.state_dict(), os.path.join(a.out, f'ref_{name}.pt'))
        print(f'  done {time.time() - t0:.0f}s')
    np.savez(os.path.join(a.out, 'ref_unseen.npz'), loss=loss, cbce=cbce, inA=inA, seen=seen, seen_cbce=seen_c)
    q = np.argsort(np.argsort(loss)) * 4 // len(loss)
    for k in range(4):
        print(f'  못 본 손실 묶음 {k}: 못 본 {loss[q == k].mean():.4f}  본 {seen[q == k].mean():.4f}  비율 {(seen[q == k] / loss[q == k]).mean():.3f}')
    print('saved ref_unseen.npz')


def run_arm(a):
    path = os.path.join(a.out, f'run_{a.arm}_{a.seed}.json')
    if os.path.exists(path):
        print('skip (exists)', path); return
    train, val, te = split(a.root, a.val_list, a.quick)
    X, Y, TH, P = build_tiles(a.root, train); X, Y = X.to(DEV), Y.to(DEV)
    ref = None
    if a.arm != 'uniform' and os.path.exists(os.path.join(a.out, 'ref_unseen.npz')):
        z = np.load(os.path.join(a.out, 'ref_unseen.npz')); ref = dict(loss=z['loss'], cbce=z['cbce'], seen=z['seen'])
        ref['qhard'] = np.argsort(np.argsort(ref['loss'])) * 4 // len(ref['loss'])
    idx = np.arange(len(P)); t0 = time.time()
    m, stats = train_model(X, Y, idx, a.arm, a.seed, a.epochs, ref=ref, log=print if a.verbose else None, TH=TH)
    tl, tc = tile_eval(m, X, Y, idx)
    vl = [load(a.root, 'train', n) for n in val]; tl_ = [load(a.root, 'test', n) for n in te]
    vp = predict(m, a.root, 'train', val); tp = predict(m, a.root, 'test', te)
    vlab = [l for _, l in vl]; tlab = [l for _, l in tl_]; tthin = [thin_of(l) for l in tlab]
    t_fpr = thr_fpr(tp, tlab, TARGET_FPR); t_val = thr_valf1(vp, vlab)
    res = dict(arm=a.arm, seed=a.seed, epochs=a.epochs, minutes=(time.time() - t0) / 60,
               t_fpr=t_fpr, t_val=t_val, test_names=te,
               counts_fpr=per_image_counts(tp, tlab, tthin, t_fpr), counts_val=per_image_counts(tp, tlab, tthin, t_val),
               train_tile_loss=tl.tolist(), sampler=stats,
               thin_share_train=float(TH.sum() / TH.size))
    json.dump(res, open(path, 'w'))
    c = np.array(res['counts_fpr']).sum(0)
    print(f'{a.arm} seed {a.seed}: thin recall {100 * c[0] / c[1]:.2f}%  crack recall {100 * c[2] / c[3]:.2f}%  '
          f'fpr {100 * c[4] / c[5]:.3f}%  ({res["minutes"]:.1f} min)')


# ---------------- 요약 ----------------
def summarize(a):
    runs = {}
    for p in glob.glob(os.path.join(a.out, 'run_*.json')):
        r = json.load(open(p)); runs[(r['arm'], r['seed'])] = r
    seeds = sorted({s for (_, s) in runs})
    rng = np.random.default_rng(0)
    any_r = next(iter(runs.values())); n_img = len(any_r['test_names'])
    B = rng.integers(0, n_img, size=(4000, n_img))

    def rec(r, key, k):                       # k=0 가는 균열, k=2 전체 균열
        c = np.array(r[key]); return c[:, k], c[:, k + 1]

    def diff_boot(arm, seed, key, k):
        a_tp, a_n = rec(runs[(arm, seed)], key, k); u_tp, u_n = rec(runs[('uniform', seed)], key, k)
        point = 100 * (a_tp.sum() / a_n.sum() - u_tp.sum() / u_n.sum())
        boot = 100 * (a_tp[B].sum(1) / a_n[B].sum(1) - u_tp[B].sum(1) / u_n[B].sum(1))
        return point, boot

    lines = ['| 실험군 | 시드 | 가는 균열 재현율 | 균등 대비 [95% 구간] | 전체 균열 차이 | 검증 임계값 가는 균열 차이 | 서로 다른 타일 | 반복 타일 중 무균열·64px 미만 | 반복·추출 타일의 가는 균열 픽셀 비중 | 어려운 묶음 학습 손실 | 쉬운 묶음 학습 손실 |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    verdict = {}
    for arm in [x for x in ARMS if any(k[0] == x for k in runs)]:
        boots = []; pts = []
        for s in seeds:
            if (arm, s) not in runs or ('uniform', s) not in runs:
                lines.append(f'| {arm} | {s} | 미완료 |  |  |  |  |  |  |  |  |'); continue
            r = runs[(arm, s)]; u = runs[('uniform', s)]
            tp, n = rec(r, 'counts_fpr', 0); thin = 100 * tp.sum() / n.sum()
            q = np.argsort(np.array(u['train_tile_loss'])); k = len(q) // 4
            tl = np.array(r['train_tile_loss']); hard, easy = tl[q[-k:]].mean(), tl[q[:k]].mean()
            st = r['sampler']
            uq = np.mean([x['unique'] for x in st]) if st else len(tl)
            rn = f"{np.mean([x['rep_nocrack'] for x in st]):.2f}·{np.mean([x['rep_small'] for x in st]):.2f}" if st else '-'
            ts = f"{np.mean([x['thin_share'] for x in st]) * 100:.3f}%" if st else f"{r['thin_share_train'] * 100:.3f}%"
            if st and st[0].get('draws_by_unseen_quartile'):
                ts += ' · 묶음별 평균 추출 ' + '/'.join(f"{np.mean([x['draws_by_unseen_quartile'][k] for x in st]):.2f}" for k in range(4))
            if arm == 'uniform':
                lines.append(f'| uniform | {s} | {thin:.2f} | 기준 | 기준 | 기준 | {uq:.0f} | - | {ts} | {hard:.3f} | {easy:.3f} |'); continue
            p, b = diff_boot(arm, s, 'counts_fpr', 0); p2, _ = diff_boot(arm, s, 'counts_fpr', 2); p3, _ = diff_boot(arm, s, 'counts_val', 0)
            lo, hi = np.percentile(b, [2.5, 97.5]); boots.append(b); pts.append(p)
            lines.append(f'| {arm} | {s} | {thin:.2f} | {p:+.2f} [{lo:+.2f}, {hi:+.2f}] | {p2:+.2f} | {p3:+.2f} | {uq:.0f} | {rn} | {ts} | {hard:.3f} | {easy:.3f} |')
        if arm != 'uniform' and boots:
            mb = np.mean(boots, 0); lo, hi = np.percentile(mb, [2.5, 97.5])
            lines.append(f'| **{arm} (시드 {len(boots)}개 합침)** | - | - | **{np.mean(pts):+.2f} [{lo:+.2f}, {hi:+.2f}]** |  |  |  |  |  |  |  |')
            verdict[arm] = (np.mean(pts), lo, hi, len(boots))
    txt = '# 본/못 본 차이 기준 샘플링(gen4) 실험 결과 (Colab 자체 구현)\n\n' + '\n'.join(lines) + '\n\n'
    if 'gen4' in verdict:
        m_, lo, hi, k = verdict['gen4']
        g = 'A (효과 있음)' if (k >= 3 and m_ > 0 and lo > 0) else ('B (효과 없음 또는 불확실)' if k >= 3 else f'판정 보류 (시드 {k}개)')
        txt += f'- 판정: 갈래 {g} · gen4 시드 {k}개 평균 {m_:+.2f}%p [{lo:+.2f}, {hi:+.2f}]\n'
    txt += f'- 주 지표: 시험 배경 오탐률 {TARGET_FPR * 100:.1f}% 임계값에서 가는 균열 재현율, 균등 대비 %p, 시험 사진 부트스트랩 4,000번\n'
    txt += f'- 가는 균열 정의: 중심선에서 배경까지 거리 r ≤ 2(폭 2r−1 ≤ 3px)인 중심선에 가장 가까운 균열 픽셀 · 학습 픽셀 중 가는 균열 비중 {any_r["thin_share_train"] * 100:.2f}%\n'
    open(os.path.join(a.out, 'cr_summary.md'), 'w', encoding='utf-8').write(txt)
    print(txt)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--arm', choices=ARMS); ap.add_argument('--seed', type=int, default=1201)
    ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--val_list')
    ap.add_argument('--ref', action='store_true'); ap.add_argument('--summary', action='store_true')
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.ref: run_ref(a)
    elif a.summary: summarize(a)
    else: run_arm(a)
