import csv
import glob
import os
import sys
from collections import defaultdict
import matplotlib.pyplot as plt


def load_counts(path):
    """Load counts.csv grouped by design -> {symbol: {outcome: count}}."""
    designs = defaultdict(lambda: {"alpha": None, "counts": defaultdict(dict)})
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            d = designs[row["design"]]
            d["alpha"] = float(row["alpha"])
            d["counts"][int(row["symbol"])][row["outcome"]] = int(row["count"])
    return designs


def error_prob(counts_by_symbol):
    """MAP error probability from {symbol: {outcome: count}}."""
    symbols = list(counts_by_symbol.keys())
    outcomes = {o for sym in counts_by_symbol.values() for o in sym}
    totals = {s: sum(counts_by_symbol[s].values()) for s in symbols}
    correct = sum(
        max(counts_by_symbol[s].get(o, 0) / totals[s] for s in symbols)
        for o in outcomes
    )
    return 1.0 - correct / len(symbols)


def plot_file(path):
    designs = load_counts(path)
    alphas = sorted({d["alpha"] for d in designs.values()})
    out_path = os.path.splitext(path)[0] + ".png"

    if len(alphas) > 1:
        # Sweep over alpha: plot P_e vs alpha and P_e vs n_bar
        items = sorted(designs.items(), key=lambda kv: kv[1]["alpha"])
        xs_alpha = [d["alpha"] for _, d in items]
        xs_nbar = [a**2 for a in xs_alpha]
        ys = [error_prob(d["counts"]) for _, d in items]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        ax1.plot(xs_alpha, ys, marker="o")
        ax1.set_xlabel(r"$\alpha$")
        ax1.set_ylabel(r"Error probability ($P_e$)")
        ax1.set_title(r"$P_e$ vs $\alpha$")
        ax1.grid(True, alpha=0.3)

        ax2.plot(xs_nbar, ys, marker="o")
        ax2.set_xlabel(r"$\bar{n}$")
        ax2.set_ylabel(r"Error probability ($P_e$)")
        ax2.set_title(r"$P_e$ vs $\bar{n}$")
        ax2.grid(True, alpha=0.3)

        fig.suptitle(path)
    else:
        # Single alpha, multiple designs: bar chart of P_e + outcome counts
        names = list(designs.keys())
        pes = [error_prob(designs[n]["counts"]) for n in names]

        fig, ax = plt.subplots()
        ax.bar(names, pes)
        ax.set_ylabel("Error probability (P_e)")
        ax.set_title(f"{path} (alpha={alphas[0]})")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(glob.glob("**/counts.csv", recursive=True))
    for p in paths:
        plot_file(p)
