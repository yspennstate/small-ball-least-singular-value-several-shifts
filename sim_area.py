"""First two moments of the area of the pseudospectrum inside the disk |z| <= r.

A = G/sqrt n with G complex Ginibre (entries of variance one).  z lies in Lambda_eps
when sqrt n * s_min(G - z sqrt n I) <= eps.  E|Lambda| is estimated with z uniform in
the disk.  E|Lambda|^2 is estimated with z uniform and w = z + rho exp(i theta), rho
log-uniform on [rho0, 2r], with weight 2 pi rho^2 log(2r/rho0) and w kept inside the disk.
Also writes the grid of sqrt n * s_min for one sample matrix (used for a picture).
Usage:  python3 sim_area.py OUTDIR [processes]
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

R = 0.5
RHO0 = 1e-5


def gauss(rng, m, n):
    return (rng.standard_normal((m, n, n)) + 1j * rng.standard_normal((m, n, n))) / np.sqrt(2.0)


def scaled_smin(G, z):
    """sqrt n * s_min(G[a] - z[a] sqrt n I) for every sample a."""
    n = G.shape[1]
    root = np.sqrt(n)
    M = G - (z * root)[:, None, None] * np.eye(n)
    if n == 2:
        T = (np.abs(M) ** 2).sum(axis=(1, 2))
        D = np.abs(M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]) ** 2
        s2 = 2 * D / (T + np.sqrt(np.maximum(T * T - 4 * D, 0.0)))
    else:
        s2 = np.linalg.eigvalsh(np.conj(np.swapaxes(M, 1, 2)) @ M)[:, 0]
    return root * np.sqrt(np.maximum(s2, 0.0))


def run(arg):
    n, N, out = arg
    name = f"area_n{n}"
    path = os.path.join(out, name + ".json")
    if os.path.exists(path):
        return name
    t0 = time.time()
    seed = zlib.crc32(name.encode())
    rng = np.random.default_rng(seed)
    eps = np.geomspace(0.02, 0.5, 12)
    area = np.pi * R * R
    s1 = np.zeros(len(eps))
    s2 = np.zeros(len(eps))
    q2 = np.zeros(len(eps))
    done = 0
    while done < N:
        m = min(100_000, N - done)
        done += m
        G = gauss(rng, m, n)
        z = R * np.sqrt(rng.random(m)) * np.exp(2j * np.pi * rng.random(m))
        rho = RHO0 * (2 * R / RHO0) ** rng.random(m)
        w = z + rho * np.exp(2j * np.pi * rng.random(m))
        weight = area * 2 * np.pi * rho ** 2 * np.log(2 * R / RHO0) * (np.abs(w) <= R)
        xz = scaled_smin(G, z)
        xw = scaled_smin(G, w)
        both = np.maximum(xz, xw)
        for j, e in enumerate(eps):
            s1[j] += np.count_nonzero(xz <= e)
            v = weight[both <= e]
            s2[j] += v.sum()
            q2[j] += (v ** 2).sum()
    first = area * s1 / N
    first_se = area * np.sqrt(s1 / N * (1 - s1 / N) / N)
    second = s2 / N
    second_se = np.sqrt(np.maximum(q2 / N - second ** 2, 0.0) / N)
    res = dict(name=name, n=n, N=N, r=R, rho0=RHO0, seed=seed, eps=eps.tolist(), first=first.tolist(),
               first_se=first_se.tolist(), second=second.tolist(), second_se=second_se.tolist(),
               seconds=time.time() - t0)
    with open(path + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(path + ".tmp", path)
    print(name, round(res["seconds"]), flush=True)
    return name


def picture(out):
    """one complex Gaussian matrix, n = 6, with M = 0 and M = 2 sqrt n J."""
    rng = np.random.default_rng(20261223)
    n = 6
    G = gauss(rng, 1, n)[0]
    J = np.diag(np.ones(n - 1), 1)
    xs = np.linspace(-2.6, 2.6, 521)
    res = {"n": n, "x": xs.tolist()}
    for key, L in (("zero", 0.0), ("jordan", 2.0)):
        A = G / np.sqrt(n) + L * J
        Z = xs[None, :] + 1j * xs[:, None]
        M = A[None, :, :] - Z.reshape(-1, 1, 1) * np.eye(n)
        s = np.linalg.svd(M, compute_uv=False)[:, -1].reshape(Z.shape)
        res[key] = s.tolist()
        ev = np.linalg.eigvals(A)
        res[key + "_eig"] = [[e.real, e.imag] for e in ev]
    with open(os.path.join(out, "picture.json"), "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    out = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    os.makedirs(out, exist_ok=True)
    picture(out)
    with Pool(procs) as pool:
        for _ in pool.imap_unordered(run, [(2, 20_000_000, out), (4, 8_000_000, out), (8, 4_000_000, out)],
                                     chunksize=1):
            pass
    print("ALLDONE", flush=True)
