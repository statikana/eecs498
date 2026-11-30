from model import *

def two_bin(alpha, x):
    f1 = 1 / (1 + np.exp(-x[0]))
    return dict(alpha=alpha, branch=2, ratios=[float(f1), float(1 - f1)], beta=[float(b) for b in x[1:]])


def train_two_bin(alpha):
    loss = lambda x: error_probability(two_bin(alpha, x), bpsk(alpha))
    x = gradient_descent(loss, [-1.0, alpha, 0.8 * alpha, -0.8 * alpha])
    return two_bin(alpha, x)


alpha = 0.7
adaptive = train_two_bin(alpha)
print("ratios =", np.round(adaptive["ratios"], 3), " beta =", np.round(adaptive["beta"], 3))
print("P_e = %.4f   beta limit: %s" % (error_probability(adaptive, bpsk(alpha)), check_beta_limit(adaptive, bpsk(alpha)) or "fine"))
