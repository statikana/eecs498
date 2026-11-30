import itertools, math, csv, collections
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc

# Noise of the testbed (used only if you switch the noise line on in mean_clicks)
V = 0.985      # interference visibility
DARK = 0.005   # dark counts per shot (spread over the bins in proportion to their length)


def mean_clicks(s, b, f):
    # ================= PHYSICAL MODEL =================
    # s: the signal's amplitude in this bin (alpha * i^k * sqrt(f)); b: the displacement beta; f: the bin's share.
    mu = abs(s + b) ** 2                                                                   # ideal displacement + photon counting
    # mu = V * abs(s + b) ** 2 + (1 - V) * (abs(s) ** 2 + abs(b) ** 2) + DARK * f       # with noise: visibility V, dark counts
    # ===================================================
    return mu


def bucket_probs(mu, branch):
    # Poisson click counts sorted into 0, 1, ..., branch-2, "branch-1 or more"
    p = [math.exp(-mu) * mu**m / math.factorial(m) for m in range(branch - 1)]
    return p + [max(0.0, 1.0 - sum(p))]


def node_index(path, branch):
    # position in the beta list of the node reached by the outcomes in `path`
    idx = 0
    for o in path:
        idx = idx * branch + o
    return (branch ** len(path) - 1) // (branch - 1) + idx


def depth(d):
    # mode_num, from the number of nodes
    m, n = 0, 0
    while n < len(d["beta"]):
        n += d["branch"] ** m
        m += 1
    return m


def node_fraction(d, path):
    # the share f of the node reached by `path`: ratios per bin (rescaled to sum to 1), or per node (as given)
    r = np.asarray(d["ratios"], float)
    if len(r) == depth(d):
        return r[len(path)] / r.sum()
    return r[node_index(path, d["branch"])]


def path_probability(d, path, state):
    # probability that `state` gives the outcome path `path`
    p = 1.0
    for level, o in enumerate(path):
        f = node_fraction(d, path[:level])
        b = d["beta"][node_index(path[:level], d["branch"])]
        p *= bucket_probs(mean_clicks(state * math.sqrt(f), b, f), d["branch"])[o]
    return p


def all_paths(d):
    return list(itertools.product(range(d["branch"]), repeat=depth(d)))


def error_probability(d, states):
    # equal priors; every path is decided as the state most likely to give it (the best decision for this model)
    correct = sum(max(path_probability(d, path, s) for s in states) for path in all_paths(d))
    return 1.0 - correct / len(states)


def bpsk(alpha):
    return [alpha, -alpha]          # symbols 0 and 2


def qpsk(alpha):
    return [alpha * 1j ** k for k in range(4)]


BETA_LIMIT = 10.0


def check_beta_limit(d, states):
    # nodes whose |beta|^2 exceeds BETA_LIMIT x the signal energy in their bin, for any of the states sent
    bad = []
    for level in range(depth(d)):
        for path in itertools.product(range(d["branch"]), repeat=level):
            i, f = node_index(path, d["branch"]), node_fraction(d, path)
            ratio = max(abs(d["beta"][i]) ** 2 / (f * abs(s) ** 2) for s in states)
            if ratio > BETA_LIMIT:
                bad.append((i, round(float(ratio), 1)))
    return bad   # [(node position, |beta|^2 / (alpha^2 f)), ...]; empty = fine


def gradient_descent(loss, x0, lr=0.02, steps=1500, eps=1e-6):
    # gradient descent with Adam steps; the gradient of `loss` is taken numerically
    x = np.array(x0, float)
    m, v = np.zeros_like(x), np.zeros_like(x)
    for t in range(1, steps + 1):
        grad = np.array([(loss(x + eps * e) - loss(x - eps * e)) / (2 * eps) for e in np.eye(len(x))])
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        x = x - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
    return x
