from kennedy import *

adaptive = train_two_bin(alpha=0.7)

COUNTS = "20261206T142110_qpsk/counts.csv"
simulate_counts(COUNTS, {"kennedy": kennedy, "kennedy_opt": kennedy_opt, "adaptive_2bin": adaptive}, [0, 2], qpsk)
print(open(COUNTS).read()[:400])



data = load_counts(COUNTS)
model = {"kennedy": kennedy, "kennedy_opt": kennedy_opt, "adaptive_2bin": adaptive}
for name, by_path in data.items():
    pe, T, symbols = analyse(by_path)
    print("%-14s measured P_e = %.4f   model (mean_clicks as it is now) %.4f" % (name, pe, error_probability(model[name], bpsk(model[name]["alpha"]))))
    print("   P(decide j | sent k), rows k =", symbols, "\n", np.round(T, 4))
