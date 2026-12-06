import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

def optimal_beta(alpha, V=1.0):
    """Return optimal 1-bin Kennedy displacement beta* for given alpha and visibility V."""
    a_eff = V * alpha
    if a_eff <= 0:
        return 1.0 / np.sqrt(2.0)  # analytical limit as V*alpha -> 0

    f = lambda b: b * np.tanh(2.0 * a_eff * b) - a_eff
    hi = max(a_eff + 1.0, 1.0)
    while f(hi) <= 0:
        hi *= 2.0
    return brentq(f, a_eff, hi)

# --- Customize your inputs here ---
V_values = [1.0, 0.985, 0.90, 0.80]
alpha_values = [0.3, 0.5, 0.7, 1.0, 1.5]

alpha_grid = np.linspace(0.0, 1.8, 250)
V_grid = np.linspace(0.5, 1.0, 250)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# Plot 1: beta* vs alpha for selected V values
for V in V_values:
    betas = [optimal_beta(a, V) for a in alpha_grid]
    ax1.plot(alpha_grid, betas, label=f"V = {V}")

ax1.plot(alpha_grid, alpha_grid, "k--", alpha=0.6, label=r"Plain Kennedy ($\beta = \alpha$)")
ax1.axhline(1 / np.sqrt(2), color="gray", ls=":", label=r"Low-$\alpha$ limit ($1/\sqrt{2} \approx 0.707$)")
ax1.set_xlabel(r"$\alpha$")
ax1.set_ylabel(r"Optimal $\beta^*$")
ax1.set_title(r"Optimal $\beta^*$ vs. $\alpha$")
ax1.grid(alpha=0.3)
ax1.legend()

# Plot 2: beta* vs V for selected alpha values
for a in alpha_values:
    betas = [optimal_beta(a, V) for V in V_grid]
    ax2.plot(V_grid, betas, label=rf"$\alpha = {a}$")

ax2.set_xlabel("Visibility $V$")
ax2.set_ylabel(r"Optimal $\beta^*$")
ax2.set_title(r"Optimal $\beta^*$ vs. $V$")
ax2.grid(alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig("a.png")