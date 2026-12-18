"""Offline analysis of big.py runs: uniform / hard4x / late / hard4x_c with seeds paired across arms.
usage: python ana_big.py RES_DIR [OUT_DIR]     RES_DIR: {arm}_s{seed}.json/.npz + meta.json   OUT_DIR default ./outputs/figs
writes OUT_DIR/big_info.json, b_result.png, b_curve.png, b_sampling.png and prints a plain summary.

thresholds (metrics.py): f1thr = arm's own best-F1 threshold on summed val_img; matched = first bin whose val bg FPR <= ref_fpr,
ref_fpr = same seed's uniform val bg FPR at its best-F1 threshold. band = mean thin recall over test bg FPR 0.1-1 % (50 points).
paired diffs (pp) = arm - uniform per seed; CI = 2.5/97.5 % of 2000 test-image bootstrap reps (one resample shared by all
arms and seeds in a rep, per-seed diffs averaged within the rep). seeds without a uniform run are left out of the comparisons.
"""
import os, sys, json, glob
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

NB, B, FIX_FPR = 1000, 2000, 0.006   # NB is re-read from the data (big.py v2 writes 2000 logit bins)
ARMS = ['uniform', 'hard4x', 'hard4x_c', 'late', 'late_c']
KO = dict(uniform='균등', hard4x='손실 순위 4배', late='후반 집중', hard4x_c='손실 순위 4배 (균열 사진만)', late_c='후반 집중 (균열 사진만)')
BLUE, GREY, ORANGE, INK, LIGHT, BGC = '#2E5FC9', '#8A93A3', '#C0612A', '#172033', '#A9BCE6', '#FAFAF7'
COL = dict(uniform=GREY, hard4x=BLUE, late=ORANGE, hard4x_c=INK, late_c='#E3A57A')
TESTS = dict(dc='DeepCrack', cs='CrackSeg9k', csu='CrackSeg9k (학습과 사진 공유 없음)')
MET = ['thin@matched', 'thick@matched', 'iou@matched', 'fpr@matched', 'thin@f1thr', 'thick@f1thr', 'iou@f1thr', 'fpr@f1thr', 'band', 'thin@fpr06']
RES = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs', 'figs')
os.makedirs(OUT, exist_ok=True)

# ---------- metric helpers (mirror metrics.py / big.summ) ----------
rc = lambda a: a[..., ::-1].cumsum(-1)[..., ::-1]            # count with bin >= k
nmean = lambda v: float(np.mean([x for x in v if not np.isnan(x)])) if any(not np.isnan(x) for x in v) else np.nan


def best_f1(h):
    tp, fp = rc(h[0]), rc(h[1]); f1 = 2 * tp / np.maximum(2 * tp + fp + h[0].sum() - tp, 1); k = int(np.argmax(f1))
    return k, float(f1[k]), float(fp[k] / h[1].sum())


def thr_for_fpr(h, fpr):
    ok = np.where(rc(h[1]) / h[1].sum() <= fpr)[0]; return int(ok[0]) if len(ok) else NB - 1


def thin_at(h, x):  # thin recall at test bg FPR x (interpolated, threshold-free); band_recall when x is the 50-point grid
    fp = rc(h[1]) / h[1].sum(); r = rc(h[2]) / max(h[2].sum(), 1); o = np.argsort(fp); return np.interp(x, fp[o], r[o])


band = lambda h: float(thin_at(h, np.linspace(1e-3, 1e-2, 50)).mean())


def counts(cum, tot, k):  # per-image counts at threshold bin k -> (n,8)
    tp, fp, th = cum[:, 0, k], cum[:, 1, k], cum[:, 2, k]
    return np.stack([th, tot[:, 2], tp - th, tot[:, 0] - tot[:, 2], tp, tot[:, 0], fp, tot[:, 1]], 1).astype(float)


def ratios(S):  # summed counts (...,8) -> thin recall, thick recall, IoU, bg FPR
    return np.stack([S[..., 0] / np.maximum(S[..., 1], 1), S[..., 2] / np.maximum(S[..., 3], 1),
                     S[..., 4] / np.maximum(S[..., 5] + S[..., 6], 1), S[..., 6] / np.maximum(S[..., 7], 1)], -1)


def clean(o):  # json-safe (NaN -> null)
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)): return None if np.isnan(o) else round(float(o), 6)
    if isinstance(o, (np.integer, np.bool_)): return o.item()
    return o


# ---------- load ----------
meta = json.load(open(os.path.join(RES, 'meta.json')))
runs = {}
for j in sorted(glob.glob(os.path.join(RES, '*_s*.json'))):
    tag = os.path.basename(j)[:-5]; arm, s = tag.rsplit('_s', 1)
    if not s.isdigit() or not os.path.exists(j[:-5] + '.npz'):
        print('skip (no npz / bad name):', tag); continue
    runs[arm, int(s)] = dict(j=json.load(open(j)), z=dict(np.load(j[:-5] + '.npz')))
arms = [a for a in ARMS if any(k[0] == a for k in runs)] + sorted({k[0] for k in runs} - set(ARMS))
seeds = sorted({k[1] for k in runs}); pseeds = [s for s in seeds if ('uniform', s) in runs]
missing = [f'{a}_s{s}' for a in arms for s in seeds if (a, s) not in runs]
HARD = [a for a in arms if a != 'uniform']; ko = lambda a: KO.get(a, a)
info = dict(runs={a: [s for s in seeds if (a, s) in runs] for a in arms}, missing=missing, paired_seeds=pseeds)
src_tr = np.array([n.split('_')[0] for n in meta['train']]); src_cs = np.array([n.split('_')[0] for n in meta['cs_test']])


def group(n):  # same as prep_big.group: crops of one source photo share a group
    q = n.split('_')[0].split('-')[0]
    if q == 'DeepCrack': return 'DC_' + n[10:].split('-')[0]
    k = {'Rissbilder': 4, 'Volker': 4, 'CRACK500': 2, 'GAPS384': 2, 'noncrack': 1, 'a': 1, 'b': 1, 'c': 1, 'd': 1, 'h': 1}.get(q, 0)
    return '_'.join(n.split('_')[:len(n.split('_')) - k]) if k else n


gtr = set(map(group, meta['train']) ) | set(map(group, meta['val']))
unseen = np.array([group(n) not in gtr for n in meta['cs_test']]); info['cs_unseen_n'] = int(unseen.sum())
NB = next(iter(runs.values()))['z']['val_img'].shape[-1]
thrp = (lambda k: 1 / (1 + np.exp(-(k * 20.0 / NB - 10.0)))) if NB == 2000 else (lambda k: k / NB)
getimg = lambda r, T: r['z']['cs_img'][unseen] if T == 'csu' else r['z'][f'{T}_img']

# ---------- test metrics at matched / f1 thresholds, band, bootstrap ----------
for r in runs.values():
    r['hv'] = r['z']['val_img'].sum(0).astype(np.int64); r['kf'], r['f1v'], r['fprv'] = best_f1(r['hv'])
ref = {s: runs['uniform', s]['fprv'] for s in pseeds}
for (a, s), r in runs.items():
    if s in ref: r['km'] = thr_for_fpr(r['hv'], ref[s])
info['thresholds'] = {f'{a}_s{s}': dict(f1thr=thrp(r['kf']), matched=thrp(r['km']) if 'km' in r else np.nan, val_f1=r['f1v'], val_fpr_at_f1=r['fprv'],
                                         val_fpr_at_matched=float(rc(r['hv'][1])[r['km']] / r['hv'][1].sum()) if 'km' in r else np.nan)
                      for (a, s), r in sorted(runs.items())}
info['ref_fpr'] = ref
rng = np.random.default_rng(0)
for T in TESTS:
    W = None; rng = np.random.default_rng(0)
    for (a, s), r in runs.items():
        if 'km' not in r: continue
        if W is not None and W.shape[1] != len(getimg(r, T)): W = None
        img = getimg(r, T).astype(np.int64); n = len(img); cum, tot = rc(img), img.sum(-1)
        if W is None:
            W = np.stack([np.bincount(i, minlength=n) for i in rng.integers(0, n, (B, n))]).astype(float)
        Cm, Cf = counts(cum, tot, r['km']), counts(cum, tot, r['kf'])
        r[T] = np.r_[ratios(Cm.sum(0)), ratios(Cf.sum(0)), band(img.sum(0)), thin_at(img.sum(0), FIX_FPR)]
        H = (W @ img.reshape(n, -1)).reshape(B, 3, NB)
        r[T + 'b'] = np.c_[ratios(W @ Cm), ratios(W @ Cf), [band(h) for h in H], [thin_at(h, FIX_FPR) for h in H]]
        if T == 'cs' and len(src_cs) == n:
            r['src_thin'] = {u: Cm[src_cs == u, 0].sum() / Cm[src_cs == u, 1].sum() if Cm[src_cs == u, 1].sum() else np.nan for u in np.unique(src_cs)}
res = {}
for T in TESTS:
    res[T] = {}
    for a in arms:
        ss = [s for s in pseeds if (a, s) in runs]
        if not ss: continue
        A = np.array([runs[a, s][T] for s in ss]) * 100; e = dict(seeds=ss, n_img=len(getimg(runs[a, ss[0]], T)),
                                                                 mean=dict(zip(MET, A.mean(0))), per_seed=dict(zip(MET, A.T)))
        if a != 'uniform':
            D = A - np.array([runs['uniform', s][T] for s in ss]) * 100
            Db = np.mean([runs[a, s][T + 'b'] - runs['uniform', s][T + 'b'] for s in ss], 0) * 100; lo, hi = np.percentile(Db, [2.5, 97.5], 0)
            e['diff'] = {m: dict(per_seed=D[:, i], mean=D[:, i].mean(), ci=[lo[i], hi[i]]) for i, m in enumerate(MET)}
        res[T][a] = e
info['test'] = res
srcs = sorted({u for r in runs.values() for u in r.get('src_thin', {})}, key=lambda u: -(src_cs == u).sum())
info['cs_source_thin_matched'] = {a: {u: nmean([runs[a, s]['src_thin'][u] * 100 for s in pseeds if (a, s) in runs]) for u in srcs}
                                  for a in arms if any((a, s) in runs for s in pseeds)} if srcs else {}
info['cs_source_n'] = {u: dict(images=int((src_cs == u).sum())) for u in srcs}

# ---------- learning speed ----------
for r in runs.values():
    r['cv'] = np.array([best_f1(h)[1] for h in r['z']['val_hist']]) * 100
    r['cd'] = np.array([thin_at(h, FIX_FPR) for h in r['z']['dc_hist']]) * 100
curve = {}
for a in arms:
    rs = [runs[a, s] for s in seeds if (a, s) in runs]; e = min(len(r['cv']) for r in rs)
    curve[a] = dict(seeds=[s for s in seeds if (a, s) in runs], val_f1=np.mean([r['cv'][:e] for r in rs], 0), dc_thin_fpr06=np.mean([r['cd'][:e] for r in rs], 0))
first = lambda v, t: int(np.argmax(v >= t)) + 1 if (v >= t).any() else None
ep99 = {}
if 'uniform' in curve:
    tgt = .99 * curve['uniform']['val_f1'][-1]
    for a in arms:
        ps = {s: first(runs[a, s]['cv'], .99 * runs['uniform', s]['cv'][-1]) for s in pseeds if (a, s) in runs}
        ep99[a] = dict(mean_curve=first(curve[a]['val_f1'], tgt), per_seed=ps)
    info['ep99_target_val_f1'] = tgt
info['curve'], info['ep99'] = curve, ep99


# ---------- sampling ----------
def last_loss(L):  # last observed training loss per image at the end of training (= what the sampler ranks on)
    L = L.astype(np.float32); v = L[-1].copy()
    for e in range(len(L) - 2, -1, -1): v[np.isnan(v)] = L[e][np.isnan(v)]
    return v


samp = {}
for (a, s), r in runs.items():
    z = r['z']; C = z['counts'].astype(float); emp = z['empty'].astype(bool); E = len(C); h = min(r['j']['hard_from'], E)
    hp = slice(h, E) if h < E else slice(0, E); ok_src = len(src_tr) == C.shape[1]
    v = last_loss(z['loss']); ok = ~np.isnan(v); rk = stats.rankdata(v[ok]) / ok.sum(); so = src_tr[ok] if ok_src else None
    sp = lambda x: float(stats.spearmanr(v[ok], x).statistic) if 0 < x.sum() < len(x) else np.nan
    samp[a, s] = dict(empty_share=C[:, emp].sum(1) / C.sum(1), unique=(C > 0).mean(1), hard_from=h, empty_frac=emp.mean(), unique_hard=(C[hp] > 0).mean(),
                      empty_share_hard=(C[hp][:, emp].sum() / C[hp].sum()), rate={u: C[hp][:, src_tr == u].mean() for u in np.unique(src_tr)} if ok_src else {},
                      rho_empty=sp(emp[ok]), rho_src={u: sp(so == u) for u in np.unique(so)} if ok_src else {},
                      rank_pct={u: rk[so == u].mean() for u in np.unique(so)} if ok_src else {},
                      eta2_src=sum((so == u).sum() * (rk[so == u].mean() - rk.mean()) ** 2 for u in np.unique(so)) / (len(rk) * rk.var()) if ok_src else np.nan)
usrc = sorted(set(src_tr), key=lambda u: -(src_tr == u).sum())
urate = {u: np.mean([samp['uniform', s]['rate'][u] for s in seeds if ('uniform', s) in samp]) for u in usrc} if 'uniform' in arms else {}
S = {}
for a in arms:
    L = [samp[a, s] for s in seeds if (a, s) in samp]; mean = lambda k: np.mean([x[k] for x in L], 0)
    S[a] = dict(empty_frac_train=mean('empty_frac'), empty_share_hard=mean('empty_share_hard'), empty_share=mean('empty_share'), unique=mean('unique'), unique_hard=mean('unique_hard'),
                hard_from=L[0]['hard_from'], rho_empty=mean('rho_empty'), eta2_src=mean('eta2_src'),
                mult={u: np.mean([x['rate'][u] for x in L]) / urate[u] for u in usrc} if urate and L[0]['rate'] else {},
                rank_pct={u: nmean([x['rank_pct'].get(u, np.nan) for x in L]) for u in usrc} if L[0]['rank_pct'] else {},
                rho_src={u: nmean([x['rho_src'].get(u, np.nan) for x in L]) for u in usrc} if L[0]['rho_src'] else {})
info['sampling'], info['train_source_n'] = S, {u: int((src_tr == u).sum()) for u in usrc}

# ---------- printed summary ----------
P = lambda *x: print(*x)
P('\nruns:', ' | '.join(f'{a} s' + ','.join(map(str, info['runs'][a])) for a in arms), '| missing:', ', '.join(missing) or '-',
  '| paired seeds (have uniform):', ','.join(map(str, pseeds)) or '-')
P('ref val bg FPR (uniform, best-F1 thr):', '  '.join(f's{s} {v * 100:.3f}%' for s, v in ref.items()))
P('thresholds f1thr/matched:', '  '.join(f'{a}_s{s} {thrp(r["kf"]):.3f}/{thrp(r["km"]) if "km" in r else np.nan:.3f}' for (a, s), r in sorted(runs.items())))
for T, tn in TESTS.items():
    if 'uniform' not in res[T]: continue
    P(f'\n[{tn} test, {res[T]["uniform"]["n_img"]} imgs] % mean over paired seeds; arm: abs  diff-vs-uniform pp [95% boot CI]')
    P(f'{"metric":<14}{"uniform":>9}' + ''.join(f'{a:>34}' for a in HARD if a in res[T]))
    for i, m in enumerate(MET):
        f = '%.3f' if m.startswith('fpr') else '%.2f'; row = f'{m:<14}{f % res[T]["uniform"]["mean"][m]:>9}'
        for a in HARD:
            if a not in res[T]: continue
            d = res[T][a]['diff'][m]; q = 3 if m.startswith('fpr') else 2; c = f'{f % res[T][a]["mean"][m]} {d["mean"]:+.{q}f} [{d["ci"][0]:+.{q}f},{d["ci"][1]:+.{q}f}]'
            row += f'{c:>34}'
        P(row)
P('\nper-seed diffs vs uniform (pp):')
for a in HARD:
    if a not in res['dc']: continue
    for T, m in (('dc', 'thin@fpr06'), ('dc', 'band'), ('cs', 'thin@matched'), ('csu', 'thin@matched'), ('cs', 'band')):
        P(f'  {a:<9} {T} {m:<13}' + ' '.join(f's{s} {v:+.2f}' for s, v in zip(res[T][a]['seeds'], res[T][a]['diff'][m]['per_seed'])))
P(f'\nlearning curve (mean over seeds): val F1 % | DC thin recall % at DC bg FPR {FIX_FPR * 100:.1f}%')
P(f'{"ep":<4}' + ''.join(f'{a:>10}' for a in arms) + '  |' + ''.join(f'{a:>10}' for a in arms))
for e in range(max(len(c['val_f1']) for c in curve.values())):
    g = lambda a, k: f'{curve[a][k][e]:>10.2f}' if e < len(curve[a][k]) else ' ' * 10
    P(f'{e + 1:<4}' + ''.join(g(a, 'val_f1') for a in arms) + '  |' + ''.join(g(a, 'dc_thin_fpr06') for a in arms))
if ep99:
    P(f'epochs to 99% of uniform final val F1 ({info["ep99_target_val_f1"]:.2f}): ' + '  '.join(f'{a} {v["mean_curve"] or "never"} (seeds ' + ','.join(f'{s}:{e or "-"}' for s, e in v['per_seed'].items()) + ')' for a, v in ep99.items()))
P('\nsampling over the hard phase (from 1st hard epoch, all epochs for uniform); train empty-mask share %.1f%%' % (S[arms[0]]['empty_frac_train'] * 100))
P(f'{"arm":<10}{"1st hard ep":>12}{"empty draw%":>13}{"unique%":>9}{"rho(loss,empty)":>17}{"eta2 src":>10}')
for a in arms:
    x = S[a]
    P(f'{a:<10}{x["hard_from"] + 1 if x["hard_from"] < len(x["unique"]) else "-":>12}{x["empty_share_hard"] * 100:>13.1f}{x["unique_hard"] * 100:>9.1f}{x["rho_empty"]:>17.2f}{x["eta2_src"]:>10.3f}')
if S[arms[0]]['mult']:
    P(f'\n{"source (n train)":<22}' + ''.join(f'{a + " x":>12}' for a in HARD) + f'{"loss rank pct (uniform)":>26}')
    for u in usrc:
        P(f'{u + " (%d)" % (src_tr == u).sum():<22}' + ''.join(f'{S[a]["mult"][u]:>12.2f}' for a in HARD) + f'{S.get("uniform", S[arms[0]])["rank_pct"].get(u, np.nan):>26.2f}')
if srcs:
    P(f'\nCS-test thin recall % at matched threshold by source (mean over paired seeds)')
    P(f'{"source (n imgs)":<22}' + ''.join(f'{a:>10}' for a in info['cs_source_thin_matched']))
    for u in srcs:
        P(f'{u + " (%d)" % (src_cs == u).sum():<22}' + ''.join(f'{v[u]:>10.2f}' for v in info['cs_source_thin_matched'].values()))
json.dump(clean(info), open(os.path.join(OUT, 'big_info.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

# ---------- figures ----------
FD = './fonts/'
for f in ('Pretendard-Regular.otf', 'Pretendard-Bold.otf'):
    if os.path.exists(FD + f): fm.fontManager.addfont(FD + f)
plt.rcParams.update({'font.family': 'Pretendard', 'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#9AA3B2', 'axes.labelcolor': '#3F4A5C', 'xtick.color': '#3F4A5C', 'ytick.color': '#3F4A5C',
                     'figure.facecolor': BGC, 'axes.facecolor': BGC, 'savefig.facecolor': BGC, 'legend.frameon': False})
BOLD = fm.FontProperties(fname=FD + 'Pretendard-Bold.otf', size=15) if os.path.exists(FD + 'Pretendard-Bold.otf') else None
title = lambda ax, s: ax.set_title(s, fontproperties=BOLD, color=INK, loc='left', pad=10)

# b_result: paired diffs (forest plot)
H = [a for a in HARD if all(a in res[T] for T in TESTS)]
if H:
    fig, axs = plt.subplots(2, 2, figsize=(13, 2.6 + 1.5 * len(H)), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.83, bottom=0.11, hspace=0.62, wspace=0.12)
    for ax, (T, m, t) in zip(axs.flat, [('dc', 'thin@fpr06', 'DeepCrack 시험 · 오탐률 0.6%'), ('dc', 'band', 'DeepCrack 시험 · 오탐률 0.1~1% 구간 평균'),
                                        ('cs', 'thin@matched', 'CrackSeg9k 시험 · 균등과 같은 오탐률'), ('csu', 'thin@matched', 'CrackSeg9k 새 사진만 · 균등과 같은 오탐률')]):
        xs = [0]
        for i, a in enumerate(H):
            d = res[T][a]['diff'][m]; y = len(H) - 1 - i; xs += list(d['per_seed']) + d['ci']
            ax.scatter(d['per_seed'], [y] * len(d['per_seed']), s=55, color=LIGHT, edgecolor=BGC, zorder=2)
            ax.plot(d['ci'], [y, y], color=BLUE, lw=2.5, solid_capstyle='round', zorder=3)
            ax.scatter([d['mean']], [y], s=110, color=BLUE, edgecolor=BGC, lw=1.5, zorder=4)
            ax.text(d['mean'], y + 0.2, f'{d["mean"]:+.2f}', ha='center', va='bottom', fontsize=12, color=INK, zorder=5,
                    bbox=dict(fc=BGC, ec='none', pad=1))
        lim = max(map(abs, xs)) * 1.25 + 0.05; ax.set_xlim(-lim, lim); ax.set_ylim(-0.6, len(H) - 0.25)
        ax.axvline(0, color=GREY, lw=1, ls='--', zorder=1); title(ax, t)
        ax.set_yticks(range(len(H))); ax.set_yticklabels([ko(a) for a in H[::-1]]); ax.tick_params(axis='y', length=0)
    for ax in axs[1]: ax.set_xlabel('균등 대비 가는 균열 재현율 차이 (%p)')
    fig.text(0.015, 0.955, '균등 대비 가는 균열 재현율 차이', fontproperties=BOLD, fontsize=17, color=INK)
    h1 = plt.Line2D([], [], marker='o', ls='', color=LIGHT, ms=8); h2 = plt.Line2D([], [], marker='o', color=BLUE, lw=2.5, ms=10)
    fig.legend([h1, h2], ['시드별', '시드 평균과 95% 구간 (테스트 사진 재표집)'], loc='upper right', bbox_to_anchor=(0.98, 0.985), ncol=2, fontsize=12)
    fig.savefig(os.path.join(OUT, 'b_result.png'), dpi=150); plt.close(fig)

# b_curve: learning speed
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2)); fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.13, wspace=0.22)
for ax, k, t in ((axs[0], 'val_f1', '검증 F1'), (axs[1], 'dc_thin_fpr06', f'DeepCrack 가는 균열 재현율 (오탐률 {FIX_FPR * 100:.1f}%)')):
    for a in arms:
        v = curve[a][k]; ax.plot(np.arange(1, len(v) + 1), v, marker='o', ms=4, lw=2, color=COL.get(a, LIGHT), label=ko(a))
    title(ax, t); ax.set_xlabel('에폭'); ax.set_ylabel('%'); ax.set_xticks(np.arange(1, len(curve[arms[0]][k]) + 1))
    if 'late' in S and S['late']['hard_from'] < len(curve['late'][k]) and k == 'val_f1':
        ax.axvline(S['late']['hard_from'] + 0.5, color=ORANGE, lw=1, ls=':')
        ax.text(S['late']['hard_from'] + 0.6, ax.get_ylim()[0], ' 후반 집중 시작', color=ORANGE, fontsize=11, va='bottom')
if ep99:
    axs[0].axhline(info['ep99_target_val_f1'], color=GREY, lw=1, ls='--')
    axs[0].text(1, info['ep99_target_val_f1'], '균등 최종값의 99%', color=GREY, fontsize=11, ha='left', va='bottom')
fig.legend(*axs[0].get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(0.06, 0.99), ncol=len(arms), fontsize=12)
fig.savefig(os.path.join(OUT, 'b_curve.png'), dpi=150); plt.close(fig)

# b_sampling: where the draws go
if HARD and S[HARD[0]]['mult']:
    fig = plt.figure(figsize=(14, 3.2 + 0.36 * len(usrc))); gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], left=0.17, right=0.98, top=0.86, bottom=0.09, hspace=0.6, wspace=0.28)
    ax = fig.add_subplot(gs[:, 0]); y = np.arange(len(usrc)); hh = 0.8 / len(HARD)
    for j, a in enumerate(HARD):
        ax.barh(y + (j - (len(HARD) - 1) / 2) * hh, [S[a]['mult'][u] for u in usrc], height=hh, color=COL.get(a, LIGHT), label=ko(a))
    ax.axvline(1, color=GREY, lw=1, ls='--'); ax.set_yticks(y); ax.set_yticklabels([f'{u} ({(src_tr == u).sum()})' for u in usrc]); ax.invert_yaxis()
    ax.tick_params(axis='y', length=0); ax.set_xlabel('균등 대비 뽑힌 횟수 (배)'); title(ax, '출처별 뽑힘 배수 (순위 뽑기 구간)')
    for ax2, k, t in ((fig.add_subplot(gs[0, 1]), 'empty_share', '균열 없는 사진에 간 뽑기 비율'), (fig.add_subplot(gs[1, 1]), 'unique', '한 에폭에 한 번 이상 뽑힌 사진 비율')):
        for a in arms:
            v = S[a][k] * 100; ax2.plot(np.arange(1, len(v) + 1), v, marker='o', ms=3.5, lw=2, color=COL.get(a, LIGHT), label=ko(a))
        title(ax2, t); ax2.set_ylabel('%'); ax2.set_xlabel('에폭'); ax2.set_xticks(np.arange(1, len(v) + 1))
    fig.legend(*ax2.get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(0.01, 0.995), ncol=len(arms), fontsize=12)
    fig.savefig(os.path.join(OUT, 'b_sampling.png'), dpi=150); plt.close(fig)
print('\nwrote', os.path.abspath(OUT))
