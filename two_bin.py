from lib import *



alpha = 0.7
adaptive = train_two_bin(alpha)
print("ratios =", np.round(adaptive["ratios"], 3), " beta =", np.round(adaptive["beta"], 3))
print("P_e = %.4f   beta limit: %s" % (error_probability(adaptive, bpsk(alpha)), check_beta_limit(adaptive, bpsk(alpha)) or "fine"))
