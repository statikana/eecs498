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

def train_kennedy(alpha):
    loss = lambda x: error_probability(dict(alpha=alpha, branch=2, ratios=[1], beta=[x[0]]), bpsk(alpha))
    x = gradient_descent(loss, [alpha])
    return dict(alpha=alpha, branch=2, ratios=[1], beta=[float(x[0])])


def three_bin(alpha, x, per_node):
    # x = [z for the length parameters ..., 7 betas]; the last bin takes what is left of each path
    u = 1 / (1 + np.exp(-np.asarray(x[:-7])))
    beta = [float(b) for b in x[-7:]]
    if not per_node:                                   # u = [u1, u2]: one share per bin
        f1 = u[0]; f2 = (1 - f1) * u[1]
        return dict(alpha=alpha, branch=2, ratios=[float(f1), float(f2), float(1 - f1 - f2)], beta=beta)
    f = [u[0], (1 - u[0]) * u[1], (1 - u[0]) * u[2]]  # root, then the two nodes of bin 2
    f += [1 - f[0] - f[1]] * 2 + [1 - f[0] - f[2]] * 2  # bin 3: after 0-0, 0-1 (via node 1), 1-0, 1-1 (via node 2)
    return dict(alpha=alpha, branch=2, ratios=[float(v) for v in f], beta=beta)


def train_three_bin(alpha, per_node, x0):
    loss = lambda x: error_probability(three_bin(alpha, x, per_node), bpsk(alpha))
    return gradient_descent(loss, x0)

def noisy_mean_clicks(s, b, f):
    # the simulated "testbed": the model with the noise line switched on
    return V * abs(s + b) ** 2 + (1 - V) * (abs(s) ** 2 + abs(b) ** 2) + DARK * f

SHOTS = 28800
def simulate_counts(filename, designs, symbols, alpha_states, seed=1):
    rng = np.random.default_rng(seed)
    global mean_clicks
    ideal, mean_clicks = mean_clicks, noisy_mean_clicks
    try:
        with open(filename, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["alpha", "branch", "mode_num", "symbol", "outcome", "count", "design"])
            for name, d in designs.items():
                paths = all_paths(d)
                for k in symbols:
                    p = np.array([path_probability(d, path, alpha_states(d["alpha"])[k]) for path in paths])
                    for path, n in zip(paths, rng.multinomial(SHOTS, p / p.sum())):
                        if n:
                            w.writerow([d["alpha"], d["branch"], depth(d), k, "-".join(map(str, path)), n, name])
    finally:
        mean_clicks = ideal

def load_counts(filename):
    data = collections.defaultdict(lambda: collections.defaultdict(dict))   # data[design][outcome][symbol] = count
    for r in csv.DictReader(open(filename)):
        data[r["design"]][r["outcome"]][int(r["symbol"])] = int(r["count"])
    return data


def analyse(counts_by_path):
    symbols = sorted({k for c in counts_by_path.values() for k in c})
    decision = {path: max(c, key=c.get) for path, c in counts_by_path.items()}       # most frequent symbol per path
    sent = {k: sum(c.get(k, 0) for c in counts_by_path.values()) for k in symbols}
    T = np.zeros((len(symbols), len(symbols)))                                        # T[k, j] = P(decide j | sent k)
    for path, c in counts_by_path.items():
        for k, n in c.items():
            T[symbols.index(k), symbols.index(decision[path])] += n / sent[k]
    pe = 1 - np.mean(np.diag(T))
    return pe, T, symbols

def two_bin(alpha, x):
    f1 = 1 / (1 + np.exp(-x[0]))
    return dict(alpha=alpha, branch=2, ratios=[float(f1), float(1 - f1)], beta=[float(b) for b in x[1:]])


def train_two_bin(alpha):
    loss = lambda x: error_probability(two_bin(alpha, x), bpsk(alpha))
    x = gradient_descent(loss, [-1.0, alpha, 0.8 * alpha, -0.8 * alpha])
    return two_bin(alpha, x)


def fmt(z):
    z = complex(z)
    if abs(z.imag) < 1e-12:
        return "%.4g" % z.real
    if abs(z.real) < 1e-12:
        return "%.4gj" % z.imag
    return "%.4g%+.4gj" % (z.real, z.imag)


def write_table(filename, designs): 
    # designs: {name: design dict}
    lines = ["| name | alpha | branch | mode_num | params |", "|---|---|---|---|---|"]
    for name, d in designs.items():
        params = "`ratios=[%s]; β=[%s]`" % (", ".join("%.4g" % r for r in d["ratios"]), ", ".join(fmt(b) for b in d["beta"]))
        lines.append("| %s | %.4g | %d | %d | %s |" % (name, d["alpha"], d["branch"], depth(d), params))
    with open(filename, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    # print("\n".join(lines))

def nulling_design(alpha, n_bins):
    f = 1 / n_bins
    beta = [-alpha * 1j ** (sum(path) % 4) * math.sqrt(f) for level in range(n_bins) for path in itertools.product(range(2), repeat=level)]
    return dict(alpha=alpha, branch=2, ratios=[f] * n_bins, beta=beta)


def qpsk_helstrom(alpha):
    G = np.array([[np.exp(-abs(a) ** 2 / 2 - abs(b) ** 2 / 2 + np.conj(a) * b) for b in qpsk(alpha)] for a in qpsk(alpha)])
    lam = np.clip(np.linalg.eigvalsh(G), 0, None)
    return 1 - np.sum(np.sqrt(lam)) ** 2 / 16

