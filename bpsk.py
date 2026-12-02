from lib import *

nbars = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5])
pe_kennedy, pe_opt, pe_two, over_limit = [], [], [], []
for n in nbars:
    # alpha is power of the beam
    alpha = math.sqrt(n)

    # branch=2, either we get it or we don't
    # 
    pe_kennedy.append(error_probability(dict(alpha=alpha, branch=2, ratios=[1], beta=[alpha]), bpsk(alpha)))
    pe_opt.append(error_probability(train_kennedy(alpha), bpsk(alpha)))
    d = train_two_bin(alpha)
    pe_two.append(error_probability(d, bpsk(alpha)))
    over_limit.append(bool(check_beta_limit(d, bpsk(alpha))))

nn = np.linspace(0.05, 1.6, 200)
plt.semilogy(nn, 0.5 * erfc(np.sqrt(2 * nn)), "k--", label="homodyne")
plt.semilogy(nn, 0.5 * (1 - np.sqrt(1 - np.exp(-4 * nn))), "k-", label="Helstrom")
plt.semilogy(nbars, pe_kennedy, "o-", label="Kennedy (β = α)")
plt.semilogy(nbars, pe_opt, "s-", label="Kennedy, trained β")
plt.semilogy(nbars, pe_two, "^-", label="two bins, trained")
plt.semilogy(nbars[over_limit], np.array(pe_two)[over_limit], "rx", ms=12, label="breaks the β limit")
plt.xlabel(r"$\bar n$"); plt.ylabel("$P_e$"); plt.title("BPSK, ideal model"); plt.legend(); plt.show()