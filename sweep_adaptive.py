"""Sweep n-bar for the trained Kennedy, 2-bin and 3-bin adaptive BPSK receivers.

Trains every design with the model in lib.py, checks the beta limit, writes one
design table for the testbed, and prints the ssh commands to submit and fetch it.

    python sweep_adaptive.py                 # ideal model (what lib.py uses now)
    python sweep_adaptive.py --calibrated    # model fitted to the Dec 6 Kennedy sweep
"""
import itertools
import sys
import time
import lib
from lib import *

NBARS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]   # evenly in n-bar, not alpha
RECEIVERS = ["kopt", "2bin", "3bin"]            # drop any you don't need
TEAM, IP = "taco-luvrs", "35.3.2.154"

# Hardware model fitted to 20261206T142110_qpsk (plain Kennedy sweep):
# the detected photon number is ~23% above nominal, visibility ~0.992, dark ~2.4e-4 per shot.
GAIN2, VIS, DARK_FIT = 1.228, 0.9916, 2.4e-4


def calibrated_mean_clicks(s, b, f):
    return GAIN2 * (VIS * abs(s + b) ** 2 + (1 - VIS) * (abs(s) ** 2 + abs(b) ** 2)) + DARK_FIT * f


CALIBRATED = "--calibrated" in sys.argv
if CALIBRATED:
    lib.mean_clicks = calibrated_mean_clicks    # every training/evaluation function in lib uses this


SAFE = 0.95 * BETA_LIMIT    # stay a little under the testbed's limit
MIN_SHARE = 0.05            # smallest share of the pulse a bin may get


def limit_penalty(d, states):
    # 0 while every node is under SAFE; grows quickly once a node goes over
    pen = 0.0
    for level in range(depth(d)):
        for path in itertools.product(range(d["branch"]), repeat=level):
            i, f = node_index(path, d["branch"]), node_fraction(d, path)
            ratio = max(abs(d["beta"][i]) ** 2 / (f * abs(s) ** 2) for s in states)
            pen += max(0.0, ratio / SAFE - 1.0) ** 2
            pen += max(0.0, MIN_SHARE - f) ** 2 * 100      # no near-empty bins
    return 10.0 * pen


def train(make, x0, alpha):
    # error probability + beta-limit penalty, so the result is the best design the testbed accepts
    states = bpsk(alpha)
    loss = lambda x: error_probability(make(x), states) + limit_penalty(make(x), states)
    return make(gradient_descent(loss, x0))


def train_kopt(alpha):
    return train(lambda x: dict(alpha=alpha, branch=2, ratios=[1], beta=[float(x[0])]), [alpha], alpha)


def train_2bin(alpha):
    return train(lambda x: two_bin(alpha, x), [-1.0, alpha, 0.8 * alpha, -0.8 * alpha], alpha)


def train_3bin(alpha):
    # same start as three_bin.py (each node nulls its current guess, flipping after every click),
    # tried with a few different bin lengths; keeps the best, since 3 bins easily get stuck
    clicks = [0, 0, 1, 0, 1, 1, 2]
    #       0
    #   0       1
    # 0   1   1    2
    betas = [0.85 * alpha * (-1) ** c for c in clicks]
    states = bpsk(alpha)
    best = None
    for z in ([-0.7, 0.0], [-1.8, -0.4], [-1.2, 0.6], [0.0, 0.0]):
        d = train(lambda x: three_bin(alpha, x, False), z + betas, alpha)
        score = error_probability(d, states) + limit_penalty(d, states)
        if best is None or score < best[0]:
            best = (score, d)
    return best[1]


TRAIN = {"kopt": train_kopt, "2bin": train_2bin, "3bin": train_3bin}

designs, rows = {}, []
for n in NBARS:
    alpha = math.sqrt(n)
    states = bpsk(alpha)
    for kind in RECEIVERS:
        t0 = time.time()
        d = TRAIN[kind](alpha)
        name = "%s_n%.2f%s" % (kind, n, "_cal" if CALIBRATED else "")
        bad = check_beta_limit(d, states)
        pe = error_probability(d, states)
        rows.append((name, n, pe, bad))
        tiny = min(node_fraction(d, p) for lv in range(depth(d)) for p in itertools.product(range(2), repeat=lv))
        print("%-16s nbar=%.2f  model P_e=%.4f  beta limit: %-6s (%.0fs)%s"
              % (name, n, pe, "OK" if not bad else bad, time.time() - t0,
                 "   note: a bin has only %.1f%% of the pulse" % (100 * tiny) if tiny < 0.03 else ""))
        if bad:
            print("   -> skipped: the testbed would reject this design")
            continue
        designs[name] = d

out = "tables/sweep_adaptive%s.md" % ("_cal" if CALIBRATED else "")
write_table(out, designs)

print("\nwrote %d designs to %s" % (len(designs), out))
print("helstrom / homodyne for reference:")
for n in NBARS:
    print("   nbar=%.2f  Helstrom=%.4f  homodyne=%.4f" % (n, 0.5 * (1 - math.sqrt(1 - math.exp(-4 * n))), 0.5 * erfc(math.sqrt(2 * n))))

print("\nrun:")
print(f"ssh {TEAM}@{IP} submit --symbols 0,2 < {out}")
print(f"ssh {TEAM}@{IP} status")
print(f"ssh {TEAM}@{IP} fetch | tar -x")
print("python plot_results.py")
print("\nafter fetching, check every design came back (the server doesn't say why it skips one):")
print("   " + ", ".join(designs))
