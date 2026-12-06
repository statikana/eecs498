"""Measured BPSK P_e vs n-bar, with homodyne / heterodyne / Helstrom overlays.
Usage (from the repo folder):  python plot_results.py
Reads every */counts.csv that has only symbols 0 and 2 (BPSK runs)."""
import glob, math
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc
from lib import load_counts, analyse

def family(name):
    # one curve per receiver type; sweep_adaptive.py names are like "2bin_n0.30" or "2bin_n0.30_cal"
    cal = " (calibrated)" if name.endswith("_cal") else ""
    for key in ("adaptive_3bin_node", "adaptive_3bin", "adaptive_2bin", "kennedy_opt", "kennedy", "kopt", "2bin", "3bin"):
        if name.startswith(key):
            return {"kopt": "kennedy_opt", "2bin": "adaptive_2bin", "3bin": "adaptive_3bin"}.get(key, key) + cal
    return name

points = {}   # family -> list of (nbar, pe, sigma)
alphas = {}
for path in sorted(glob.glob("*/counts.csv")):
    import csv
    for r in csv.DictReader(open(path)):
        alphas[(path, r["design"])] = float(r["alpha"])
    for name, by_path in load_counts(path).items():
        pe, T, symbols = analyse(by_path)
        if symbols != [0, 2]:
            continue                                   # skip the QPSK run
        shots = sum(sum(c.values()) for c in by_path.values())
        n = alphas[(path, name)] ** 2
        points.setdefault(family(name), []).append((n, pe, math.sqrt(pe * (1 - pe) / shots)))
        print("%-30s nbar=%.3f  P_e=%.4f ± %.4f   P(2|0)=%.4f  P(0|2)=%.4f" % (name, n, pe, points[family(name)][-1][2], T[0, 1], T[1, 0]))

nn = np.linspace(0.01, 0.9, 300)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, log in zip(axes, (False, True)):
    ax.plot(nn, 0.5 * erfc(np.sqrt(nn)), "k:", label="heterodyne")
    ax.plot(nn, 0.5 * erfc(np.sqrt(2 * nn)), "k--", label="homodyne")
    ax.plot(nn, 0.5 * (1 - np.sqrt(1 - np.exp(-4 * nn))), "k-", label="Helstrom")
    for i, (fam, pts) in enumerate(sorted(points.items())):
        pts.sort()
        x, y, s = map(np.array, zip(*pts))
        ax.errorbar(x, y, yerr=s, fmt="o-" if len(x) > 1 else "o", ms=5, capsize=3, label=fam + " (measured)", color="C%d" % i)
    ax.set_xlabel(r"$\bar n = \alpha^2$ (nominal)"); ax.set_ylabel("$P_e$"); ax.grid(alpha=0.3)
    if log:
        ax.set_yscale("log"); ax.set_title("BPSK, semilog")
    else:
        ax.set_title("BPSK, linear")
axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig("bpsk_pe_vs_nbar.png", dpi=150)
print("saved bpsk_pe_vs_nbar.png")
