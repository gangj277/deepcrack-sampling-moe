"""Summarise a thin-crack weight sweep: absolute means per weight and paired differences against the baseline (w1).

usage: python analyze.py --out results --seeds 307,919,1234,2026 --weights 2,3,4,5,8,12,20 [--csv summary.csv]
       python analyze.py --out results --arms w5,w12,crack_w5,crack_w12,band_w5,band_w12,focal   (named runs)
"""
import os, json, argparse
import numpy as np

KEYS = [("thin_ref", "thin@matchedFPR"), ("thick_ref", "thick@matchedFPR"), ("all_ref", "all@matchedFPR"),
        ("thin_f1", "thin@F1thr"), ("thick_f1", "thick@F1thr"), ("iou_f1", "IoU@F1thr"),
        ("band", "thin_band(0.1-1%)"), ("thin2_ref", "thin@2px"), ("frag_ref", "fragment")]


def metrics(d):
    f = d["final"]; r, q = f["fprthr"], f["f1thr"]
    return dict(thin_ref=r["thin_recall"], thick_ref=r["thick_recall"], all_ref=r["recall"],
                thin_f1=q["thin_recall"], thick_f1=q["thick_recall"], iou_f1=q["iou"],
                band=f["thin_band"], thin2_ref=r["thin_rec2"], frag_ref=r["frag_rate"])


def load(out, tag, s):
    p = os.path.join(out, f"{tag}_s{s}.json")
    return metrics(json.load(open(p))) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results"); ap.add_argument("--seeds", default="307,919,1234,2026")
    ap.add_argument("--weights", default="2,3,4,5,8,12,20"); ap.add_argument("--csv", default=None)
    ap.add_argument("--arms", default=None, help="comma-separated run tags (w5, crack_w12, band_w12, focal, ...)")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    arms = a.arms.split(",") if a.arms else [f"w{w}" for w in a.weights.split(",")]
    base = {s: load(a.out, "w1", s) for s in seeds}; seeds = [s for s in seeds if base[s]]
    rows = []
    print("absolute means (%)\n" + f"{'run':11s}" + "".join(f"{lab:>19s}" for _, lab in KEYS))
    for w in ["w1"] + arms:
        M = [load(a.out, w, s) for s in seeds]
        if any(m is None for m in M):
            continue
        print(f"{w:11s}" + "".join(f"{100 * np.mean([m[k] for m in M]):19.2f}" for k, _ in KEYS))
        if w == "w1":
            continue
        row = dict(weight=w)
        for k, _ in KEYS:
            dv = 100 * np.array([m[k] - base[s][k] for m, s in zip(M, seeds)])
            row[k] = (dv.mean(), dv.std(ddof=1) / np.sqrt(len(dv)) if len(dv) > 1 else float("nan"), int((dv > 0).sum()), len(dv), dv)
        rows.append(row)
    print("\npaired difference vs w1 = BCE+Dice (%p): mean ± SE (seeds up / seeds)")
    for row in rows:
        print(f"{row['weight']}: " + " | ".join(f"{lab} {row[k][0]:+.2f}±{row[k][1]:.2f} ({row[k][2]}/{row[k][3]})" for k, lab in KEYS))
        print("     per-seed thin@matchedFPR " + " ".join(f"{v:+.2f}" for v in row["thin_ref"][4])
              + " | thick@matchedFPR " + " ".join(f"{v:+.2f}" for v in row["thick_ref"][4]))
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("weight," + ",".join(f"{k}_mean,{k}_se,{k}_up" for k, _ in KEYS) + "\n")
            for row in rows:
                f.write(f"{row['weight']}," + ",".join(f"{row[k][0]:.3f},{row[k][1]:.3f},{row[k][2]}" for k, _ in KEYS) + "\n")


if __name__ == "__main__":
    main()
