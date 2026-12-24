"""Monte Carlo data for the figures.

X(z) = sqrt(n) * s_min(G + M - z sqrt(n) I).  Real G has N(0,1) entries; complex G
has entries (X + iY)/sqrt(2).  M = L sqrt(n) J, J the nilpotent Jordan block.
Usage:  python3 sim.py OUTDIR [processes]
Each task writes one JSON file into OUTDIR and is skipped if the file exists.
"""
import json
import os
import sys
import time
import zlib

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from multiprocessing import Pool


def gauss(rng, size, n, cplx):
    if cplx:
        return (rng.standard_normal((size, n, n)) + 1j * rng.standard_normal((size, n, n))) / np.sqrt(2.0)
    return rng.standard_normal((size, n, n))


def scaled_smin(G, shifts, L=0.0):
    """array (len(shifts), size) of X(z)."""
    size, n, _ = G.shape
    root = np.sqrt(n)
    A = G
    if L:
        A = G.copy()
        for i in range(n - 1):
            A[:, i, i + 1] += L * root
    out = np.empty((len(shifts), size))
    for j, z in enumerate(shifts):
        if n == 2:
            a = A[:, 0, 0] - z * root
            b = A[:, 0, 1]
            c = A[:, 1, 0]
            d = A[:, 1, 1] - z * root
            T = np.abs(a) ** 2 + np.abs(b) ** 2 + np.abs(c) ** 2 + np.abs(d) ** 2
            D = np.abs(a * d - b * c) ** 2
            s2 = 2 * D / (T + np.sqrt(np.maximum(T * T - 4 * D, 0.0)))
        else:
            M = A - z * root * np.eye(n)
            s2 = np.linalg.eigvalsh(np.conj(np.swapaxes(M, 1, 2)) @ M)[:, 0]
        out[j] = root * np.sqrt(np.maximum(s2, 0.0))
    return out


def batches(total, batch):
    done = 0
    while done < total:
        m = min(batch, total - done)
        yield m
        done += m


def task_prob(p, rng):
    """one shift and all shifts, on an epsilon grid."""
    n, cplx, shifts, N = p["n"], p["cplx"], p["shifts"], p["N"]
    eps = np.array(p["eps"])
    one = np.zeros(len(eps))
    joint = np.zeros(len(eps))
    for m in batches(N, p["batch"]):
        X = scaled_smin(gauss(rng, m, n, cplx), shifts)
        mx = np.sort(X.max(axis=0))
        joint += np.searchsorted(mx, eps, side="right")
        first = np.sort(X[p["one_index"]])
        one += np.searchsorted(first, eps, side="right")
    return {"one": one.tolist(), "joint": joint.tolist()}


def task_sep(p, rng):
    """two real shifts -delta/2, delta/2 on a delta grid and several epsilon."""
    n, cplx, N = p["n"], p["cplx"], p["N"]
    deltas, eps = p["deltas"], p["eps"]
    joint = np.zeros((len(deltas), len(eps)))
    one = np.zeros((len(deltas), len(eps)))
    for m in batches(N, p["batch"]):
        G = gauss(rng, m, n, cplx)
        for i, d in enumerate(deltas):
            X = scaled_smin(G, [-d / 2, d / 2])
            mx = X.max(axis=0)
            for j, e in enumerate(eps):
                joint[i, j] += np.count_nonzero(mx <= e)
                one[i, j] += 0.5 * (np.count_nonzero(X[0] <= e) + np.count_nonzero(X[1] <= e))
    return {"one": one.tolist(), "joint": joint.tolist()}


def task_L(p, rng):
    n, cplx, N, shifts, e = p["n"], p["cplx"], p["N"], p["shifts"], p["e"]
    Ls = p["L"]
    joint = np.zeros(len(Ls))
    for m in batches(N, p["batch"]):
        G = gauss(rng, m, n, cplx)
        for i, L in enumerate(Ls):
            X = scaled_smin(G, shifts, L)
            joint[i] += np.count_nonzero(X.max(axis=0) <= e)
    return {"joint": joint.tolist()}


def task_meso(p, rng):
    """shifts -t/(2 sqrt n), t/(2 sqrt n)."""
    n, cplx, N, ts, e = p["n"], p["cplx"], p["N"], p["t"], p["e"]
    joint = np.zeros(len(ts))
    one = np.zeros(len(ts))
    for m in batches(N, p["batch"]):
        G = gauss(rng, m, n, cplx)
        for i, t in enumerate(ts):
            h = t / (2 * np.sqrt(n))
            X = scaled_smin(G, [-h, h])
            joint[i] += np.count_nonzero(X.max(axis=0) <= e)
            one[i] += 0.5 * np.count_nonzero(X <= e)
    return {"one": one.tolist(), "joint": joint.tolist()}


def tasks():
    out = []
    eps = np.geomspace(0.03, 1.0, 22).tolist()
    for n in (3, 6, 12):
        N = {3: 8_000_000, 6: 4_000_000, 12: 2_000_000}[n]
        out.append(dict(name=f"prob_r_n{n}", kind="prob", n=n, cplx=False, shifts=[-0.5, 0.0, 0.5], one_index=1,
                        N=N, batch=100_000, eps=eps))
        out.append(dict(name=f"prob_c_n{n}", kind="prob", n=n, cplx=True, shifts=[-0.5, 0.5], one_index=0,
                        N=N // 2, batch=100_000, eps=eps))
    deltas = np.geomspace(0.002, 2.0, 19).tolist()
    for n in (2, 6):
        N = {2: 20_000_000, 6: 2_000_000}[n]
        out.append(dict(name=f"sep_r_n{n}", kind="sep", n=n, cplx=False, deltas=deltas,
                        eps=[0.025, 0.05, 0.1, 0.2], N=N, batch=200_000 if n == 2 else 50_000))
        out.append(dict(name=f"sep_c_n{n}", kind="sep", n=n, cplx=True, deltas=deltas,
                        eps=[0.1, 0.2, 0.4], N=N, batch=200_000 if n == 2 else 50_000))
    Ls = [1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    out.append(dict(name="L_r_k2", kind="L", n=2, cplx=False, shifts=[-0.25, 0.25], e=0.02, L=Ls,
                    N=40_000_000, batch=200_000))
    out.append(dict(name="L_c_k2", kind="L", n=2, cplx=True, shifts=[-0.25, 0.25], e=0.04, L=Ls,
                    N=40_000_000, batch=200_000))
    ts = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    for n, N in ((4, 2_000_000), (8, 1_000_000), (16, 600_000), (32, 200_000), (64, 80_000)):
        for cplx in (False, True):
            tsn = [t for t in ts if t / (2 * np.sqrt(n)) < 0.75]
            out.append(dict(name=f"meso_{'c' if cplx else 'r'}_n{n}", kind="meso", n=n, cplx=cplx, t=tsn,
                            e=0.4 if cplx else 0.2, N=N, batch=20_000 if n <= 16 else 4_000))
    return out


def run(arg):
    p, out = arg
    path = os.path.join(out, p["name"] + ".json")
    if os.path.exists(path):
        return p["name"]
    t0 = time.time()
    seed = zlib.crc32(p["name"].encode())
    rng = np.random.default_rng(seed)
    res = {"prob": task_prob, "sep": task_sep, "L": task_L, "meso": task_meso}[p["kind"]](p, rng)
    res.update(p)
    res["seed"] = seed
    res["seconds"] = time.time() - t0
    with open(path + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(path + ".tmp", path)
    print(p["name"], round(res["seconds"]), flush=True)
    return p["name"]


if __name__ == "__main__":
    out = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    os.makedirs(out, exist_ok=True)
    with Pool(procs) as pool:
        for _ in pool.imap_unordered(run, [(p, out) for p in tasks()], chunksize=1):
            pass
    print("ALLDONE", flush=True)
