from lib import *

alpha = 0.7
# start: every node nulls its current guess; the guess starts at symbol 2 (beta > 0) and flips after each click
clicks = [0, 0, 1, 0, 1, 1, 2]                            # clicks on the path to each node, in the order of beta
x_bin = train_three_bin(alpha, False, [-0.7, 0.0] + [0.85 * alpha * (-1) ** c for c in clicks])
x_node = train_three_bin(alpha, True, list(x_bin[:2]) + [x_bin[1]] + list(x_bin[2:]))   # per node, from the per-bin result


alpha = 0.7
for per_node, x in ((False, x_bin), (True, x_node)):
    d = three_bin(alpha, x, per_node)
    print("per node" if per_node else "per bin ", " ratios =", np.round(d["ratios"], 3), " P_e = %.4f" % error_probability(d, bpsk(alpha)),
          " beta limit:", check_beta_limit(d, bpsk(alpha)) or "fine")
three_bin_per_node = d