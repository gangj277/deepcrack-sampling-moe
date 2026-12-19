"""Classical (no deep learning) crack segmentation baselines on DeepCrack, scored with the team's own metrics.

Same data and split as the team U-Net (data.py: train 270 / val 30 fixed list, test 237, portrait photos rotated,
thin crack = width <= 3 px) and the same metric functions (metrics.py: hist_stats, thr_for_fpr, per_image,
summarize, tolerant, band_recall, best_f1_thr) imported unchanged from the team src folder.

Methods (every one outputs a continuous per-pixel score, higher = more crack-like)
  dark_global : inverted grey level (a global brightness threshold)
  dark_local  : median background minus (smoothed) pixel, optionally divided by the background
  blackhat    : morphological black-hat (closing - image), disk kernels, max over the listed radii
  hessian     : multi-scale Hessian ridge filter (skimage sato or frangi, black_ridges=True)
  combo       : linear combination of the four selected scores (logistic regression on training pixels)
  canny       : binary edges, reported only as (FPR, recall) points

Hyper-parameters are chosen on the 270 training photos only (criterion: thin-crack band recall, i.e. mean
thin recall over background FPR 0.1-1 %). The 30 validation photos are used only for the README-style
threshold, the 237 test photos only for the final numbers.

Scores are mapped to [0, 1] with a monotone transform fitted on training pixels, p = -log10(1 - F_train(s)) / 5,
so that the 1000 histogram bins of metrics.py resolve the 0.1-1 % FPR range finely. A monotone map does not
change any ranking, so recall at a fixed FPR is unaffected apart from bin quantisation.

usage: python -E -P baseline.py --data <DeepCrack dir> --out <output dir>   (--src defaults to vendor/)
       python -E -P baseline.py ... --figs_only          (redraw figures from results.json + cache)
"""
import os, sys, json, time, argparse
import numpy as np
import cv2
from concurrent.futures import ProcessPoolExecutor
from skimage.filters import sato, frangi
from skimage.feature import canny

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
U_MAX = 5.0                    # p = u / 5, u = -log10(exceedance); p = 1 beyond the top 0.001 % of training pixels
UGRID = np.linspace(0.0, U_MAX, 1001)
TEST_FPR = 0.006               # local-experiment convention: threshold set on the test background FPR
N_SAMPLE = 4_000_000           # training pixels used for the score transform and the combination fit

# Team U-Net (uniform sampling, base loss x1) reference values. Not recomputed here (no weights available).
UNET = {
    "local_test_fpr_0.6": dict(
        thin_recall=0.7586,
        source="로컬실험_전체정리.md 3.3 L, seed 1201 uniform, 시험 배경 오탐률 0.6%에서 가는 균열 재현율 75.86% "
               "(같은 문서 K의 무작위 추첨 대조 3시드 76.04%)"),
    "team_code_repro_4seeds": dict(
        thin_band=[0.7287, 0.7293, 0.7385, 0.7246],
        val_f1_thr=dict(thin_recall=[0.7014, 0.6849, 0.7235, 0.6796], thick_recall=[0.7895, 0.7846, 0.8046, 0.7836],
                        iou=[0.7265, 0.7254, 0.7364, 0.7265], test_bg_fpr=[0.0035, 0.0032, 0.0038, 0.0031]),
        ref_val_fpr=[0.005905, 0.005726, 0.006346, 0.005414],
        seeds=[1234, 2026, 307, 919],
        source="팀 코드(crack_thinweight) Colab 재현 tw/res2/w1_s*.json, 같은 metrics.py. 검증 F1 임계값 = README의 오탐 맞춤(×1 자신)"),
    "readme": dict(thin_recall=0.6987, thick_recall=0.7881,
                   source="crack_thinweight README 결과표, 기본 손실 ×1 4시드 평균, 검증 오탐률 맞춤(=×1 자신의 검증 F1 임계값)"),
}
REF_FPR = float(np.mean(UNET["team_code_repro_4seeds"]["ref_val_fpr"]))   # U-Net x1 validation background FPR

FAMILIES = {
    "dark_global": [dict(method="dark_global")],
    "dark_local": [dict(method="dark_local", k=k, sigma=s, rel=r) for k in (15, 31, 61, 101) for s in (0, 1, 2) for r in (0, 1)],
    "blackhat": [dict(method="blackhat", radii=rr, sigma=s) for rr in ((2,), (3,), (5,), (7,), (10,), (15,), (3, 5, 7), (3, 5, 7, 10, 15))
                 for s in (0, 1, 2, 3)],
    "hessian": [dict(method=m, sigmas=ss) for m in ("sato", "frangi")
                for ss in ((1,), (1.5,), (2,), (3,), (4,), (1, 2), (1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 6), (1, 2, 4, 8))],
}
EXAMPLES = {"IMG_6516-2": "아스팔트 골재 질감", "11266-2": "콘크리트 얼룩", "IMG_6472-2": "밝기가 바뀌는 경계와 얼룩"}
LABEL = {"dark_global": "밝기 문턱 (그레이 반전)", "dark_local": "국소 어두움 (median 배경 차)",
         "blackhat": "형태학 black-hat", "hessian": "Hessian 능선 필터", "combo": "네 점수의 선형 결합"}


# ---------------------------------------------------------------- scores (run in worker processes)
def gray(im):
    return (im.astype(np.float32) @ LUMA) / 255.0


def smooth(g, s):
    return cv2.GaussianBlur(g, (0, 0), s) if s > 0 else g


def score(im, cfg):
    m, g = cfg["method"], gray(im)
    if m == "dark_global":
        return 1.0 - g
    if m == "dark_local":
        bg = cv2.medianBlur(np.clip(g * 255 + 0.5, 0, 255).astype(np.uint8), cfg["k"]).astype(np.float32) / 255
        d = bg - smooth(g, cfg["sigma"])
        return d / (bg + 0.05) if cfg["rel"] else d
    if m == "blackhat":
        gs = smooth(g, cfg["sigma"])
        return np.max([cv2.morphologyEx(gs, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
                       for r in cfg["radii"]], axis=0)
    if m == "sato":
        return sato(g, sigmas=cfg["sigmas"], black_ridges=True).astype(np.float32)
    if m == "frangi":
        return frangi(g, sigmas=cfg["sigmas"], black_ridges=True).astype(np.float32)
    if m == "canny":
        return canny(g, sigma=cfg["sigma"], low_threshold=cfg["lo"], high_threshold=cfg["hi"], use_quantiles=True)
    raise ValueError(m)


_G = {}


def _init(cache_dir):
    cv2.setNumThreads(1)
    for s in ("train", "val", "test"):
        _G[s] = np.load(os.path.join(cache_dir, f"{s}_x.npy"), mmap_mode="r", allow_pickle=False)


def _work(a):
    split, i, cfg = a
    return score(np.asarray(_G[split][i]), cfg)


def score_split(pool, split, n, cfg):
    return np.stack(list(pool.map(_work, [(split, i, cfg) for i in range(n)], chunksize=6)))


# ---------------------------------------------------------------- transform and evaluation helpers
def fit_tail(sample):
    return np.quantile(sample.astype(np.float64), 1.0 - 10.0 ** (-UGRID))


def to_u(S, q):
    return np.interp(S, q, UGRID).astype(np.float32)


def u_to_p(U):
    return (U / U_MAX).astype(np.float32)


def name_of(cfg):
    return "_".join(f"{k}={v}" for k, v in cfg.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="DeepCrack folder with train_img, train_lab, test_img, test_lab")
    ap.add_argument("--src", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"),
                    help="folder with the team data.py and metrics.py (default: vendor/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--examples", default="", help="comma-separated test names for the example figure (default: automatic)")
    ap.add_argument("--figs_only", action="store_true")
    a = ap.parse_args()
    a.data, a.src, a.out = (os.path.abspath(p) for p in (a.data, a.src, a.out))
    sys.path.insert(0, a.src)                       # the team src folder only, added explicitly
    from data import load_pair, thin_mask, VAL_NAMES
    from metrics import NB, hist_stats, thr_for_fpr, per_image, summarize, tolerant, band_recall, best_f1_thr
    cache = os.path.join(a.out, "cache"); os.makedirs(cache, exist_ok=True)
    t0 = time.time()

    # ---------------- data (team split, rotation and thin-crack definition)
    lab_path = os.path.join(cache, "labels.npz")
    if not os.path.exists(lab_path):
        names = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(a.data, "train_img")))
        train = [n for n in names if n not in set(VAL_NAMES)]
        assert len(train) == 270, len(train)
        tnames = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(a.data, "test_img")))
        out = {}
        for split, src, ns in (("train", "train", train), ("val", "train", list(VAL_NAMES)), ("test", "test", tnames)):
            X, Y, TH = [], [], []
            for n in ns:
                im, lb = load_pair(a.data, src, n); X.append(im); Y.append(lb); TH.append(thin_mask(lb))
            np.save(os.path.join(cache, f"{split}_x.npy"), np.stack(X))
            out[f"{split}_y"], out[f"{split}_th"], out[f"{split}_names"] = np.stack(Y), np.stack(TH), np.array(ns)
        np.savez_compressed(lab_path, **out)
        print(f"data cached ({time.time() - t0:.0f}s)", flush=True)
    L = np.load(lab_path, allow_pickle=False)
    Y = {s: L[f"{s}_y"] for s in ("train", "val", "test")}; TH = {s: L[f"{s}_th"] for s in ("train", "val", "test")}
    NAMES = {s: [str(x) for x in L[f"{s}_names"]] for s in ("train", "val", "test")}
    N = {s: len(Y[s]) for s in Y}
    print({s: N[s] for s in N}, "thin px share of test cracks:", round(float(TH["test"].sum() / Y["test"].sum()), 3), flush=True)

    res_path, pbest_path = os.path.join(a.out, "results.json"), os.path.join(cache, "best_test_p.npy")
    if a.figs_only:
        R = json.load(open(res_path, encoding="utf-8"))
        make_figures(R, np.load(pbest_path).astype(np.float32) / 65535, Y["test"], TH["test"], NAMES["test"], a, NB)
        return

    rng = np.random.default_rng(2026)
    SIDX = np.sort(rng.integers(0, Y["train"].size, N_SAMPLE))
    y_s = Y["train"].reshape(-1)[SIDX]

    def thin_at(h, fpr):
        k = thr_for_fpr(h, fpr); return float(h["thin"][k:].sum() / h["thin"].sum())

    R = dict(protocol=dict(
        data="DeepCrack: train 270 / val 30 (team fixed list) / test 237, portrait rotated (data.load_pair), thin = width <= 3 px (data.thin_mask)",
        metrics="team metrics.py imported unchanged (hist_stats, thr_for_fpr, per_image, summarize, tolerant, band_recall, best_f1_thr), NB=%d bins" % NB,
        selection="hyper-parameters chosen on the 270 training photos by thin-crack band recall (train FPR 0.1-1%); val 30 only for the README-style threshold; test 237 only for final numbers",
        score_map="p = -log10(1 - F_train(score)) / 5, F_train = empirical CDF of %d random training pixels (monotone, ranking unchanged)" % N_SAMPLE,
        test_fpr=TEST_FPR, ref_val_fpr=REF_FPR), unet=UNET, grid={}, selected={}, test={}, canny=[])

    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cache,)) as pool:
        # ---------------- grid search on training photos
        best = {}
        for fam, cfgs in FAMILIES.items():
            R["grid"][fam] = []
            for cfg in cfgs:
                t1 = time.time()
                S = score_split(pool, "train", N["train"], cfg)
                q = fit_tail(S.reshape(-1)[SIDX])
                P = u_to_p(to_u(S, q)); del S
                h = hist_stats(P, Y["train"], TH["train"])
                row = dict(cfg=cfg, train_band=band_recall(h), train_thin_at_0p6=thin_at(h, TEST_FPR))
                R["grid"][fam].append(row)
                if fam not in best or row["train_band"] > best[fam]["row"]["train_band"]:
                    best[fam] = dict(row=row, q=q, u_s=P.reshape(-1)[SIDX] * U_MAX)      # u values of the sampled pixels
                del P
                print(f"[grid {fam}] {name_of(cfg):45s} band={row['train_band']:.4f} thin@0.6={row['train_thin_at_0p6']:.4f} "
                      f"({time.time() - t1:.1f}s)", flush=True)
            R["selected"][fam] = best[fam]["row"]
        json.dump(R, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

        # ---------------- combination (logistic regression on training pixels; no deep learning)
        from sklearn.linear_model import LogisticRegression
        fams = list(FAMILIES)
        Fs = np.stack([best[f]["u_s"] for f in fams], 1)
        th_s = TH["train"].reshape(-1)[SIDX]
        fit_idx = rng.choice(N_SAMPLE, 1_000_000, replace=False)
        cands = {}
        for target in ("crack", "thin"):            # all cracks vs background, or thin cracks vs background (thick pixels left out)
            idx = fit_idx if target == "crack" else fit_idx[~(y_s & ~th_s)[fit_idx]]
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(Fs[idx], (y_s if target == "crack" else th_s)[idx])
            cs = Fs @ lr.coef_[0] + lr.intercept_[0]; qc = fit_tail(cs)
            band = band_recall(hist_stats(u_to_p(to_u(cs, qc)), y_s, th_s))   # on the 4M sampled training pixels
            cands[target] = dict(lr=lr, q=qc, cs=cs, band=band)
            print(f"[combo target={target}] coef={np.round(lr.coef_[0], 3).tolist()} train band (sampled)={band:.4f}", flush=True)
        tgt = max(cands, key=lambda t: cands[t]["band"])
        lr, q_combo, combo_s = cands[tgt]["lr"], cands[tgt]["q"], cands[tgt]["cs"]
        R["selected"]["combo"] = dict(features=fams, target=tgt, coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]),
                                      train_band_by_target={t: c["band"] for t, c in cands.items()},
                                      note="logistic regression on u-transformed selected scores, 1,000,000 random training pixels; "
                                           "target (all cracks or thin cracks vs background) chosen by training band")

        # ---------------- final evaluation (val 30, test 237)
        Dt = dict(ty=Y["test"], tth=TH["test"])
        U = {s: {} for s in ("val", "test")}
        for fam in fams:
            for s in ("val", "test"):
                U[s][fam] = to_u(score_split(pool, s, N[s], best[fam]["row"]["cfg"]), best[fam]["q"])
        for s in ("val", "test"):
            c = sum(U[s][f] * w for f, w in zip(fams, lr.coef_[0])) + lr.intercept_[0]
            U[s]["combo"] = to_u(c, q_combo)

        def evaluate(P, k):
            pi = per_image(P, Dt["ty"], Dt["tth"], k); r = summarize(pi); tm, _ = tolerant(P, Dt, k); r.update(tm); r["thr_bin"] = int(k)
            return r, pi

        per_img = {}
        for meth in fams + ["combo"]:
            Pv, Pt = u_to_p(U["val"][meth]), u_to_p(U["test"][meth])
            hv, ht = hist_stats(Pv, Y["val"], TH["val"]), hist_stats(Pt, Y["test"], TH["test"])
            k06 = thr_for_fpr(ht, TEST_FPR); r06, pi = evaluate(Pt, k06)
            kr = thr_for_fpr(hv, REF_FPR); rr, _ = evaluate(Pt, kr); rr["val_bg_fpr"] = float(hv["bg"][kr:].sum() / hv["bg"].sum())
            kf, f1v, vfpr = best_f1_thr(hv); rf, _ = evaluate(Pt, kf); rf.update(val_f1=f1v, val_bg_fpr=vfpr)
            R["test"][meth] = dict(at_test_fpr_0p6=r06, band=band_recall(ht), val_fpr_matched=rr, own_val_f1=rf, val_band=band_recall(hv),
                                   test_band_curve=[thin_at(ht, f) for f in (0.001, 0.002, 0.004, 0.006, 0.008, 0.01)])
            per_img[meth] = dict(fp=pi["fp"].tolist(), bg=pi["bg"].tolist(), thin_tp=pi["thin_tp"].tolist(), thin_n=pi["thin_n"].tolist())
            print(f"[test {meth}] thin@0.6={r06['thin_recall']:.4f} thick={r06['thick_recall']:.4f} iou={r06['iou']:.4f} "
                  f"fpr={r06['bg_fpr']:.4f} band={R['test'][meth]['band']:.4f} | valFPR-matched thin={rr['thin_recall']:.4f} "
                  f"(test fpr {rr['bg_fpr']:.4f}) | own valF1 thin={rf['thin_recall']:.4f}", flush=True)

        # best classical method = highest training band among the evaluated methods (chosen before looking at test)
        train_band = {f: best[f]["row"]["train_band"] for f in fams}
        train_band["combo"] = cands[tgt]["band"]       # on the 4M sampled training pixels (the combo was fitted on 1M of them)
        R["selected"]["combo"]["train_band_sampled"] = train_band["combo"]
        best_m = max(train_band, key=train_band.get)
        R["best_method"] = dict(method=best_m, rule="highest training band recall", train_band=train_band)
        R["per_image_test"] = dict(names=NAMES["test"], **{m: per_img[m] for m in per_img})
        Pbest = u_to_p(U["test"][best_m])
        np.save(pbest_path, np.round(Pbest * 65535).astype(np.uint16))

        # ---------------- Canny (binary): a few (FPR, recall) points on the test photos, no selection
        for sg in (1.0, 2.0, 3.0):
            for lo, hi in ((0.80, 0.90), (0.90, 0.95), (0.95, 0.98)):
                cfg = dict(method="canny", sigma=sg, lo=lo, hi=hi)
                E = score_split(pool, "test", N["test"], cfg).astype(np.float32)
                r, _ = evaluate(E, NB // 2)
                R["canny"].append(dict(cfg=cfg, **r))
                print(f"[canny] sigma={sg} q=({lo},{hi}) fpr={r['bg_fpr']:.4f} thin={r['thin_recall']:.4f} thin2px={r['thin_rec2']:.4f}", flush=True)

    R["minutes"] = (time.time() - t0) / 60
    json.dump(R, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    make_figures(R, Pbest, Y["test"], TH["test"], NAMES["test"], a, NB)
    print(f"done in {R['minutes']:.1f} min", flush=True)


# ---------------------------------------------------------------- figures (deck theme, figs4.py rcParams)
def make_figures(R, Pbest, ty, tth, tnames, a, NB):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.patches import Patch
    FD = "./fonts/"
    for f in ["Pretendard-Regular.otf", "Pretendard-Bold.otf"]:
        if os.path.exists(FD + f): fm.fontManager.addfont(FD + f)
    plt.rcParams.update({'font.family': 'Pretendard', 'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#9AA3B2', 'axes.labelcolor': '#3F4A5C', 'xtick.color': '#3F4A5C', 'ytick.color': '#3F4A5C',
                         'figure.facecolor': '#FAFAF7', 'axes.facecolor': '#FAFAF7', 'savefig.facecolor': '#FAFAF7'})
    BLUE, GREY, ORANGE, INK, LIGHT, SUB = '#2E5FC9', '#8A93A3', '#C0612A', '#172033', '#A9BCE6', '#3F4A5C'
    LGREY = '#D3D7DE'
    BOLD = fm.FontProperties(fname=FD + 'Pretendard-Bold.otf') if os.path.exists(FD + 'Pretendard-Bold.otf') else None
    T = R["test"]; U = R["unet"]

    # ---------- fig_baseline: thin (and thick) recall at test FPR 0.6 %, and band recall
    meths = sorted(T, key=lambda m: T[m]["at_test_fpr_0p6"]["thin_recall"])          # ascending -> best classical on top
    rows = meths + ["unet"]
    fig = plt.figure(figsize=(13, 5.2))
    axL = fig.add_axes([0.255, 0.20, 0.44, 0.68]); axR = fig.add_axes([0.745, 0.20, 0.225, 0.68])
    yy = np.arange(len(rows)) * 1.0
    h = 0.36
    u_thin = U["local_test_fpr_0.6"]["thin_recall"] * 100
    for yi, m in zip(yy, rows):
        if m == "unet":
            axL.barh(yi + h / 2, u_thin, height=h, color=BLUE)
            axL.text(u_thin + 1, yi + h / 2, f"{u_thin:.1f}", va="center", fontsize=13, color=INK)
            axL.text(1, yi - h / 2, "같은 0.6% 굵은 균열 값은 기록 없음", va="center", fontsize=11, color=GREY)
            lab, col = "팀 U-Net (균등 학습)", INK
        else:
            r = T[m]["at_test_fpr_0p6"]; th, tk = r["thin_recall"] * 100, r["thick_recall"] * 100
            axL.barh(yi + h / 2, th, height=h, color=GREY)
            axL.barh(yi - h / 2, tk, height=h, color=LGREY)
            axL.text(th + 1, yi + h / 2, f"{th:.1f}", va="center", fontsize=13, color=INK)
            axL.text(tk + 1, yi - h / 2, f"{tk:.1f}", va="center", fontsize=11, color=GREY)
            lab, col = LABEL[m], SUB
        axL.text(-2, yi, lab, ha="right", va="center", fontsize=14, color=col,
                 fontproperties=BOLD if m == "unet" else None)
    axL.set_xlim(0, 100); axL.set_yticks([]); axL.spines["left"].set_visible(False)
    axL.set_ylim(-0.7, len(rows) - 0.3)
    axL.set_xlabel("재현율 (%), 시험 배경 오탐률 0.6%에서")
    axL.set_title("같은 오탐률 0.6%에서 찾은 균열 비율", fontproperties=BOLD, fontsize=16, color=INK, loc="left")
    axL.legend(handles=[Patch(color=GREY, label="가는 균열 (폭 3px 이하)"), Patch(color=LGREY, label="굵은 균열"),
                        Patch(color=BLUE, label="팀 U-Net 가는 균열")],
               loc="upper right", fontsize=11.5, frameon=False, bbox_to_anchor=(1.02, 0.79))

    ub = np.array(U["team_code_repro_4seeds"]["thin_band"]) * 100
    for yi, m in zip(yy, rows):
        if m == "unet":
            axR.barh(yi, ub.mean(), height=0.5, color=BLUE)
            axR.plot([ub.min(), ub.max()], [yi, yi], color=INK, lw=1.4)
            axR.text(ub.max() + 1.5, yi, f"{ub.mean():.1f}", va="center", fontsize=13, color=INK)
        else:
            b = T[m]["band"] * 100
            axR.barh(yi, b, height=0.5, color=GREY)
            axR.text(b + 1.5, yi, f"{b:.1f}", va="center", fontsize=13, color=INK)
    axR.set_xlim(0, 100); axR.set_yticks([]); axR.spines["left"].set_visible(False); axR.set_ylim(-0.7, len(rows) - 0.3)
    axR.set_xlabel("가는 균열 재현율 (%)")
    axR.set_title("오탐률 0.1~1% 구간 평균", fontproperties=BOLD, fontsize=16, color=INK, loc="left")
    fig.text(0.015, 0.035, "시험 237장, 팀 metrics.py로 계산. 고전 방법의 설정은 학습 270장에서만 골랐다.  "
             "팀 U-Net: 왼쪽 75.9%는 로컬 실험 정리(시드 1201), 오른쪽은 팀 코드 재현 4시드 평균(가로선은 시드 범위).",
             fontsize=10.5, color=GREY)
    fig.savefig(os.path.join(a.out, "fig_baseline.png"), dpi=150); plt.close(fig)
    print("saved fig_baseline.png", flush=True)

    # ---------- fig_baseline_examples: original / ground truth / best classical detection at test FPR 0.6 %
    bm = R["best_method"]["method"]; k = T[bm]["at_test_fpr_0p6"]["thr_bin"]
    pi = R["per_image_test"][bm]
    if a.examples:
        pick = [tnames.index(n) for n in a.examples.split(",")]
    elif all(n in tnames for n in EXAMPLES):          # chosen by eye among the photos with the most false positives
        pick = [tnames.index(n) for n in EXAMPLES]
    else:
        fpr = np.array(pi["fp"]) / np.array(pi["bg"])
        order = np.argsort(-fpr); pick, used = [], set()
        for i in order:                                   # two IMG_ camera photos (different shots) + one other photo
            grp = tnames[i].split("-")[0]
            is_cam = tnames[i].startswith("IMG_")
            if grp in used: continue
            if (is_cam and sum(tnames[j].startswith("IMG_") for j in pick) < 2) or (not is_cam and all(tnames[j].startswith("IMG_") for j in pick)):
                pick.append(int(i)); used.add(grp)
            if len(pick) == 3: break
    R["examples"] = [tnames[i] for i in pick]
    from PIL import Image
    imgs = np.load(os.path.join(a.out, "cache", "test_x.npy"), mmap_mode="r")
    n = len(pick)
    FW, ML, GAP, HEAD, CAP, FOOT = 13.0, 0.15, 0.15, 0.5, 0.36, 0.55       # inches
    pw = (FW - 2 * ML - 2 * GAP) / 3; ph = pw * 384 / 544
    FH = HEAD + n * (ph + CAP) + FOOT
    fig = plt.figure(figsize=(FW, FH))
    for r_i, i in enumerate(pick):
        im = np.asarray(imgs[i]); y, th = ty[i], tth[i]; pb = Pbest[i] >= k / NB
        tp, fn, fp = pb & y, ~pb & y, pb & ~y
        faded = (0.45 * im.astype(np.float32) + 0.55 * 250).astype(np.uint8)
        det = faded.copy()
        det[fn] = (138, 147, 163); det[tp] = (46, 95, 201); det[fp] = (192, 97, 42)
        gt = np.full_like(im, 250); gt[y & ~th] = (110, 118, 134); gt[th] = (23, 32, 51)
        top = FH - HEAD - r_i * (ph + CAP)                                 # top edge of this row, inches from bottom
        for c_i, (pic, ttl) in enumerate(((im, "원본"), (gt, "정답 마스크"), (det, f"{LABEL[bm]} 검출 (오탐률 0.6%)"))):
            ax = fig.add_axes([(ML + c_i * (pw + GAP)) / FW, (top - ph) / FH, pw / FW, ph / FH])
            ax.imshow(pic, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            if r_i == 0: ax.set_title(ttl, fontproperties=BOLD, fontsize=14.5, color=INK, loc="left", pad=8)
        fr = fp.sum() / (~y).sum(); cr = tp.sum() / max(y.sum(), 1)
        thin_txt = f", 가는 균열 {(pb & th).sum() / th.sum() * 100:.0f}%" if th.sum() >= 300 else ", 가는 균열은 거의 없는 사진"
        scene = EXAMPLES.get(tnames[i], "")
        fig.text(ML / FW, (top - ph - 0.25) / FH, f"{tnames[i]}{'   ' + scene if scene else ''}   이 사진의 배경 오탐률 {fr * 100:.1f}%, "
                 f"균열 재현율 {cr * 100:.0f}%{thin_txt}", fontsize=11.5, color=SUB)
    fig.legend(handles=[Patch(color=BLUE, label="맞힌 균열"), Patch(color=GREY, label="놓친 균열"), Patch(color=ORANGE, label="오탐 (균열 아님)"),
                        Patch(color="#172033", label="정답: 가는 균열"), Patch(color="#6E7686", label="정답: 굵은 균열")],
               loc="lower center", ncol=5, fontsize=12.5, frameon=False, bbox_to_anchor=(0.5, 0.05 / FH))
    fig.savefig(os.path.join(a.out, "fig_baseline_examples.png"), dpi=150); plt.close(fig)
    json.dump(R, open(os.path.join(a.out, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("saved fig_baseline_examples.png", R["examples"], flush=True)


if __name__ == "__main__":
    main()
