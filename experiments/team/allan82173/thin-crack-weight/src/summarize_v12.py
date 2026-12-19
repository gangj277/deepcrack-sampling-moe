"""v12 summary: (1) thin-pixel share among hardest tiles + thin share of the BCE loss value, (2) controls rerun,
(3) run-to-run variability of x3 (r1 vs r2)."""
import json, os, sys
import numpy as np
OUT = sys.argv[1] if len(sys.argv) > 1 else "../results"
SEEDS = [307, 919, 1234, 2026]
def L(r, name, s):
    p = os.path.join(OUT, r, f"{name}_s{s}.json")
    return json.load(open(p)) if os.path.exists(p) else None
def ep_mean(log, k, a=2, b=60):
    v = [e[k] for e in log["epochs"] if a <= e["epoch"] <= b and k in e]
    return float(np.mean(v)) if v else float("nan")
print("== (1) thin-pixel share (%): all tiles / top-25% loss tiles / top-10% / crack tiles / crack top-25%  (mean of epochs 2-60, baseline)")
for r in ("r1", "r2"):
    for s in SEEDS:
        lg = L(r, "w1", s)
        if lg: print(f"  {r} s{s}: " + " / ".join(f"{100*ep_mean(lg, k):.3f}" for k in ("thin_share_all", "thin_share_top25", "thin_share_top10", "thin_share_crack", "thin_share_crack_top25"))
          + f" | BCE loss-value thin share {100*ep_mean(lg,'bce_thin_share'):.2f}% | BCE {ep_mean(lg,'bce_mean'):.4f} Dice {ep_mean(lg,'dice_mean'):.4f} (Dice share {100*ep_mean(lg,'dice_mean')/(ep_mean(lg,'dice_mean')+ep_mean(lg,'bce_mean')):.1f}%)")
print("   thin share of the BCE loss value for weighted runs (r1, mean of seeds, epochs 2-60):")
for name in ("w1", "w3", "w5", "w12", "band_w5", "band_w12", "crack_w5", "crack_w12", "focal"):
    v = [ep_mean(L("r1", name, s), "bce_thin_share") for s in SEEDS if L("r1", name, s)]
    if v: print(f"     {name:<10} {100*np.mean(v):.2f}%")
print("\n== (2) r1: difference vs w1 (same run), %p, seeds up  [val-matched FPR] thin / thick || [test FPR 0.6%] thin / thick")
def diff(r, name, key, part):
    out = []
    for s in SEEDS:
        a, b = L(r, name, s), L(r, "w1", s)
        if a and b and key in a["final"]: out.append(100 * (a["final"][key][part] - b["final"][key][part]))
    return out
for name in ("w3", "w5", "w12", "band_w5", "band_w12", "crack_w5", "crack_w12", "focal"):
    row = []
    for key in ("fprthr", "testfpr_0.006"):
        for part in ("thin_recall", "thick_recall"):
            d = diff("r1", name, key, part)
            row.append(f"{np.mean(d):+.2f} ({sum(x > 0 for x in d)}/{len(d)})" if d else "n/a")
    print(f"  {name:<10} " + " / ".join(row[:2]) + " || " + " / ".join(row[2:]))
    print(f"     per seed thin (val-matched): " + ", ".join(f"{x:+.2f}" for x in diff('r1', name, 'fprthr', 'thin_recall')))
print("\n== (3) x3 run-to-run: w3 - w1 thin (val-matched FPR), per seed, r1 vs r2")
d1, d2 = diff("r1", "w3", "fprthr", "thin_recall"), diff("r2", "w3", "fprthr", "thin_recall")
print("  r1: " + ", ".join(f"{x:+.2f}" for x in d1) + f"  mean {np.mean(d1):+.2f}")
print("  r2: " + ", ".join(f"{x:+.2f}" for x in d2) + f"  mean {np.mean(d2):+.2f}")
if d1 and d2: print("  |r1 - r2| per seed: " + ", ".join(f"{abs(a-b):.2f}" for a, b in zip(d1, d2)) + f"  mean {np.mean([abs(a-b) for a,b in zip(d1,d2)]):.2f}")
w1a = [100 * L("r1", "w1", s)["final"]["fprthr"]["thin_recall"] for s in SEEDS if L("r1", "w1", s)]
w1b = [100 * L("r2", "w1", s)["final"]["fprthr"]["thin_recall"] for s in SEEDS if L("r2", "w1", s)]
print("  w1 absolute thin recall r1: " + ", ".join(f"{x:.2f}" for x in w1a) + " | r2: " + ", ".join(f"{x:.2f}" for x in w1b))
