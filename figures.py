"""Draw the figures from the JSON files in data/.  Usage: python3 figures.py"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

matplotlib.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "pdf.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 0.9,
    "axes.unicode_minus": False,
})

SERIES = [("o", "0.0", "0.0"), ("s", "0.55", "0.55"), ("^", "0.0", "1.0"),
          ("D", "0.55", "1.0"), ("v", "0.75", "0.75")]


def load(name):
    with open(os.path.join(HERE, "data", name + ".json")) as fh:
        return json.load(fh)


def style(i):
    m, edge, face = SERIES[i]
    return dict(marker=m, color=edge, markeredgecolor=edge, markerfacecolor=face, markersize=3.6,
                markeredgewidth=0.8)


def legend(ax, **kw):
    ax.legend(frameon=False, handlelength=1.8, **kw)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    print(name)


def joint_figure(prefix, ns, k, beta, name):
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), constrained_layout=True)
    for i, n in enumerate(ns):
        d = load("%s_n%d" % (prefix, n))
        eps = np.array(d["eps"])
        count = np.array(d["joint"])
        keep = count >= 25
        p = count[keep] / d["N"]
        se = np.sqrt(count[keep] * (1 - p)) / d["N"]
        ax[0].errorbar(eps[keep], p, yerr=se, ls="none", label="$n=%d$" % n, **style(i))
        scale = eps[keep] ** (beta * k)
        ax[1].errorbar(eps[keep], p / scale, yerr=se / scale, ls="-", label="$n=%d$" % n, **style(i))
    e = np.geomspace(0.03, 1.0, 50)
    ax[0].plot(e, 0.6 * e ** (beta * k), ls="--", color="0.55", label=r"$0.6\,\varepsilon^{%d}$" % (beta * k))
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(r"$\varepsilon$")
    ax[0].set_ylabel("joint probability")
    ax[1].set_xscale("log")
    ax[1].set_ylim(0, 1.1 if beta == 1 else 1.3)
    ax[1].set_xlabel(r"$\varepsilon$")
    ax[1].set_ylabel(r"probability $/\,\varepsilon^{%d}$" % (beta * k))
    legend(ax[0], loc="upper left")
    legend(ax[1], loc="upper left", ncol=3)
    save(fig, name)


def separation_figure():
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 4.8), constrained_layout=True)
    for row, (tag, beta) in enumerate((("r", 1), ("c", 2))):
        for col, n in enumerate((2, 6)):
            a = ax[row, col]
            d = load("sep_%s_n%d" % (tag, n))
            delta = np.array(d["deltas"])
            for j, e in enumerate(d["eps"][:3]):
                count = np.array(d["joint"])[:, j]
                keep = count >= 25
                p = count[keep] / d["N"]
                a.errorbar(delta[keep], p, yerr=np.sqrt(count[keep]) / d["N"], ls="-",
                           label=r"$\varepsilon=%g$" % e, **style(j))
                x = np.geomspace(2 * e, 2.0, 60)
                if x[0] < x[-1]:
                    a.plot(x, 0.3 * e ** (2 * beta) / np.minimum(1.0, x) ** beta, ls="--", color="0.55", lw=0.8)
            a.set_xscale("log")
            a.set_yscale("log")
            a.set_title("%s, $n=%d$" % ("real" if tag == "r" else "complex", n), fontsize=9)
            if row == 1:
                a.set_xlabel(r"separation $\delta=|z_1-z_2|$")
            if col == 0:
                a.set_ylabel("joint probability")
        # one key per row (the tolerances differ), beside the panels so that no curve runs through it
        legend(ax[row, 1], loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "fig_separation")


def exact_figure(kind, name):
    d = load("exact")
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.7), constrained_layout=True)
    for col, (tag, beta, word) in enumerate((("r", 1, "real"), ("c", 2, "complex"))):
        a = ax[col]
        for i, k in enumerate((2, 3, 4)):
            v = np.array(d["%s_%s_k%d" % (kind, tag, k)])
            x, F, se = v[:, 0], v[:, 1], v[:, 2]
            a.errorbar(x, F, yerr=se, ls="none", label="$k=%d$" % k, **style(i))
            slope = beta * k * (k - 1) / 2
            if kind == "L":
                ref = F[-1] * (x / x[-1]) ** slope
            else:
                ref = F[0] * (x / x[0]) ** (-slope)
            a.plot(x, ref, ls="--", color="0.55", lw=0.8)
        if kind == "L":
            direct = load("L_%s_k2" % tag)
            L = np.array(direct["L"])
            scale = direct["e"] ** (2 * beta)
            a.plot(L, np.array(direct["joint"]) / direct["N"] / scale, ls="none", marker="x", color="0.0",
                   markersize=6, markeredgewidth=0.8, label="$k=2$, sampled")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_title(word, fontsize=9)
        a.set_xlabel("$L$" if kind == "L" else "$h$")
        legend(a, loc="upper left" if kind == "L" else "upper right")
    ax[0].set_ylabel(r"$F=\lim_{\varepsilon\to0}\varepsilon^{-\beta k}\,\mathrm{Prob}$")
    save(fig, name)


def meso_figure():
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6), constrained_layout=True)
    for col, (tag, beta, word) in enumerate((("r", 1, "real"), ("c", 2, "complex"))):
        a = ax[col]
        for i, n in enumerate((4, 8, 16, 32, 64)):
            d = load("meso_%s_n%d" % (tag, n))
            t = np.array(d["t"])
            p = np.array(d["joint"]) / d["N"]
            one = np.array(d["one"]) / d["N"]
            ratio = p / one ** 2
            se = ratio / np.sqrt(np.array(d["joint"]))
            a.errorbar(t, ratio, yerr=se, ls="-", label="$n=%d$" % n, **style(i))
        x = np.geomspace(0.125, 8, 100)
        a.plot(x, np.minimum(1.0, x) ** (-beta), ls="--", color="0.55", lw=0.8,
               label=r"$\min(1,t)^{-%d}$" % beta)
        a.set_xscale("log")
        a.set_ylim(0, 8.5)
        a.set_title(word, fontsize=9)
        a.set_xlabel(r"$t=\sqrt{n}\,|z_1-z_2|$")
        legend(a, loc="upper right")
    ax[0].set_ylabel("joint / (one shift)$^2$")
    save(fig, "fig_meso")


def pseudospectrum_figure():
    d = load("picture")
    x = np.array(d["x"])
    levels = [-2.5, -2.0, -1.5, -1.0, -0.5]
    colors = ["0.0", "0.0", "0.55", "0.55", "0.75"]
    widths = [1.1, 0.7, 1.0, 0.7, 0.9]
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.0), constrained_layout=True)
    for a, key, title, half in ((ax[0], "zero", "$M=0$", 1.7), (ax[1], "jordan", r"$M=2\sqrt{n}\,J$", 2.6)):
        s = np.log10(np.maximum(np.array(d[key]), 1e-12))
        a.contour(x, x, s, levels=levels, colors=colors, linewidths=widths, linestyles="solid")
        ev = np.array(d[key + "_eig"])
        a.plot(ev[:, 0], ev[:, 1], ls="none", marker="+", color="0.0", markersize=6, markeredgewidth=0.9)
        a.set_xlim(-half, half)
        a.set_ylim(-half, half)
        a.set_aspect("equal")
        a.set_title(title, fontsize=9)
        a.set_xlabel(r"$\mathrm{Re}\,z$")
    ax[0].set_ylabel(r"$\mathrm{Im}\,z$")
    save(fig, "fig_pseudospectrum")


def area_figure():
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), constrained_layout=True)
    for i, n in enumerate((2, 4, 8)):
        d = load("area_n%d" % n)
        eps = np.array(d["eps"])
        for col, (key, power) in enumerate((("first", 2), ("second", 4))):
            v = np.array(d[key])
            se = np.array(d[key + "_se"])
            keep = se < 0.3 * v
            ax[col].errorbar(eps[keep], v[keep] / eps[keep] ** power, yerr=se[keep] / eps[keep] ** power,
                             ls="-", label="$n=%d$" % n, **style(i))
    ax[0].set_ylabel(r"$\mathbb{E}\,|\Lambda_\varepsilon\cap D_r|\,/\,\varepsilon^2$")
    ax[1].set_ylabel(r"$\mathbb{E}\,|\Lambda_\varepsilon\cap D_r|^2\,/\,\varepsilon^4$")
    ax[0].set_ylim(0, 0.8)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel(r"$\varepsilon$")
    legend(ax[0], loc="lower left")
    legend(ax[1], loc="upper right")
    save(fig, "fig_area")


if __name__ == "__main__":
    joint_figure("prob_r", (3, 6, 12), 3, 1, "fig_three_real")
    joint_figure("prob_c", (3, 6, 12), 2, 2, "fig_two_complex")
    separation_figure()
    exact_figure("L", "fig_norm")
    exact_figure("h", "fig_cluster")
    meso_figure()
    pseudospectrum_figure()
    area_figure()
    print("ALLDONE")
