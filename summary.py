"""Print the normalised quantities behind the figures."""
import json
import numpy as np

load = lambda n: json.load(open("data/%s.json" % n))
np.set_printoptions(linewidth=200)

for name in ("prob_r_n3", "prob_r_n6", "prob_r_n12", "prob_c_n3", "prob_c_n6", "prob_c_n12"):
    d = load(name)
    b = 2 if d["cplx"] else 1
    k = len(d["shifts"])
    e = np.array(d["eps"])
    j = np.array(d["joint"]) / d["N"]
    o = np.array(d["one"]) / d["N"]
    print(name, "joint/eps^bk", " ".join("%.3g" % v for v in (j / e ** (b * k))[::3]),
          "| one/eps^b", " ".join("%.3g" % v for v in (o / e ** b)[::3]))
for name in ("sep_r_n2", "sep_r_n6", "sep_c_n2", "sep_c_n6"):
    d = load(name)
    b = 2 if d["cplx"] else 1
    dl = np.array(d["deltas"])
    j = np.array(d["joint"]) / d["N"]
    for c, e in enumerate(d["eps"]):
        print(name, e, "joint*delta^b/eps^2b", " ".join("%.3g" % v for v in (j[:, c] * dl ** b / e ** (2 * b))[::2]))
for name in ("L_r_k2", "L_c_k2"):
    d = load(name)
    b = 2 if d["cplx"] else 1
    k = len(d["shifts"])
    L = np.array(d["L"])
    j = np.array(d["joint"]) / d["N"]
    print(name, "joint/L^(bk(k-1)/2)", " ".join("%.3g" % v for v in j / L ** (b * k * (k - 1) / 2)))
    print(name, "counts", " ".join("%d" % v for v in d["joint"]))
for c in "rc":
    for n in (4, 8, 16, 32, 64):
        d = load("meso_%s_n%d" % (c, n))
        j = np.array(d["joint"]) / d["N"]
        o = np.array(d["one"]) / d["N"]
        print("meso", c, n, "joint/one^2", " ".join("%.3g" % v for v in j / o ** 2), "one %.3g" % o[0])
