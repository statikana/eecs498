import numpy as np
from model import *
from matplotlib import pyplot as plt
import math


def train_kennedy(alpha):
    loss = lambda x: error_probability(dict(alpha=alpha, branch=2, ratios=[1], beta=[x[0]]), bpsk(alpha))
    x = gradient_descent(loss, [alpha])
    return dict(alpha=alpha, branch=2, ratios=[1], beta=[float(x[0])])

alpha = 0.7
kennedy = dict(alpha=alpha, branch=2, ratios=[1], beta=[alpha])
print("P_e from the model: %.4f" % error_probability(kennedy, bpsk(alpha)))
print("e^(-4 alpha^2) / 2: %.4f" % (math.exp(-4 * alpha**2) / 2))


print(check_beta_limit(kennedy, bpsk(alpha)))                                          # [] : fine
print(check_beta_limit(dict(alpha=0.7, branch=2, ratios=[0.1, 0.9], beta=[0.9, 0.7, -0.7]), bpsk(0.7)))  # root too large

kennedy_opt = train_kennedy(alpha)
print("best beta = %.3f, P_e = %.4f  (plain Kennedy, beta = alpha: %.4f)"
      % (kennedy_opt["beta"][0], error_probability(kennedy_opt, bpsk(alpha)), error_probability(kennedy, bpsk(alpha))))

betas = np.linspace(0.3, 1.5, 121)
plt.plot(betas, [error_probability(dict(alpha=alpha, branch=2, ratios=[1], beta=[b]), bpsk(alpha)) for b in betas])
plt.axvline(alpha, ls=":", c="gray", label="β = α (plain Kennedy)")
plt.axvline(kennedy_opt["beta"][0], ls="--", c="C1", label="trained")
plt.xlabel("β"); plt.ylabel("$P_e$"); plt.title("Kennedy receiver, α = %.1f" % alpha); plt.legend(); plt.show()
