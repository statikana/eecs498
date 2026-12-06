import numpy as np
from lib import *
import visualise

# Go through different laser strengths and get the error rates.

# A kennedy receiver shifts a state +beta
# for us, beta=alpha
# so the state |a> -> |2a>
# and          |-a> -> |0>
# this is how it differentiates between the two (a click means |a>, no click means |-a>).
# This is because vaccuum state has a fixed energy, and we set the threshold of the receiver above that energy
# This is nulling

num = 5
# we want evenly spaced n bar, not alpha

n_bars = np.linspace(0.2, 0.9, num=num)  # ten values, spaced equally between 0.2 and 0.9
alphas = np.sqrt(n_bars)
designs = dict()

for alpha in alphas:
    kennedy = dict(
        alpha=alpha,
        beta=[alpha], # strengh of the displacement
        branch=2,  # number of distinct outcomes
        ratios=[1]  # one time bin
    )
    designs[f"kennedy_a{alpha}"] = kennedy

out = "tables/basic_kennedy_spread.md"
print("made", len(designs), "designs")
write_table(
    out,
    designs
)
print("output to", out)

team="taco-luvrs"
ip="35.3.2.154"
print("run:")
print(f"ssh {team}@{ip} submit --symbols 0,2 < {out}")
print(f"ssh {team}@{ip} status")
print(f"ssh {team}@{ip} fetch | tar -x")
print("python visalise.py")

# fetch:
# ssh taco-luvrs@35.3.2.154 fetch | tar -xz