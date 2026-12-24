"""The limit F = lim eps^(-beta k) P(X(z_i) <= eps for all i) for matrices of size n = k.

Let Y be the first k-1 rows of G, and let y0 be the last row for which G + M has the
eigenvalues z_i sqrt k.  With d_i = det(G + M - z_i sqrt k I), affine in the last row,
B the matrix of d with respect to that row, and N_i the product of the k-1 nonzero
singular values of G + M - z_i sqrt k I at y0,

  F = (c / sqrt k^beta)^k  E_Y [ phi(y0) prod_i N_i^beta / |det B|^beta ],

c = 2 (real), pi (complex), phi the density of the last row.  M = L sqrt k J.
The expectation over Y is computed by Monte Carlo with the same samples at all points.
Usage:  python3 sim_exact.py OUTDIR [processes]
"""
import json
import os
import sys
import time

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from multiprocessing import Pool

N = 1_000_000
BATCH = 100_000


def value(k, cplx, L, shifts):
    rng = np.random.default_rng(1000 * k + cplx)
    root = np.sqrt(k)
    total = 0.0
    total2 = 0.0
    done = 0
    while done < N:
        m = min(BATCH, N - done)
        done += m
        if cplx:
            Y = (rng.standard_normal((m, k - 1, k)) + 1j * rng.standard_normal((m, k - 1, k))) / np.sqrt(2.0)
        else:
            Y = rng.standard_normal((m, k - 1, k))
        rows = Y.copy()
        for i in range(k - 1):
            rows[:, i, i + 1] += L * root
        B = np.empty((m, k, k), dtype=rows.dtype)
        rhs = np.empty((m, k), dtype=rows.dtype)
        Mz = []
        for i, z in enumerate(shifts):
            R = rows.copy()
            for a in range(k - 1):
                R[:, a, a] -= z * root
            for j in range(k):
                minor = np.delete(R, j, axis=2)
                B[:, i, j] = (-1) ** (k - 1 + j) * np.linalg.det(minor)
            rhs[:, i] = z * root * B[:, i, k - 1]
            Mz.append(R)
        y0 = np.linalg.solve(B, rhs[:, :, None])[:, :, 0]
        logv = np.zeros(m)
        for i, z in enumerate(shifts):
            last = y0.copy()
            last[:, k - 1] -= z * root
            full = np.concatenate([Mz[i], last[:, None, :]], axis=1)
            s = np.linalg.svd(full, compute_uv=False)
            logv += np.log(s[:, :-1]).sum(axis=1)
        beta = 2 if cplx else 1
        norm2 = (np.abs(y0) ** 2).sum(axis=1)
        logphi = -k * np.log(np.pi) - norm2 if cplx else -0.5 * k * np.log(2 * np.pi) - 0.5 * norm2
        logdet = np.linalg.slogdet(B)[1]
        w = np.exp(logphi + beta * (logv - logdet))
        total += w.sum()
        total2 += (w ** 2).sum()
    beta = 2 if cplx else 1
    c = (np.pi if cplx else 2.0) / root ** beta
    mean = total / N
    se = np.sqrt(max(total2 / N - mean ** 2, 0.0) / N)
    return float(c ** k * mean), float(c ** k * se)


def run(arg):
    key, k, cplx, L, shifts, x = arg
    return key, x, value(k, cplx, L, shifts)


if __name__ == "__main__":
    out = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    tasks = []
    for k in (2, 3, 4):
        for cplx in (False, True):
            tag = f"{'c' if cplx else 'r'}_k{k}"
            base = np.linspace(-0.25, 0.25, k)
            for L in [1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128]:
                tasks.append(("L_" + tag, k, cplx, float(L), base.tolist(), float(L)))
            hmin = 0.003 if k < 4 else 0.01
            for h in np.geomspace(hmin, 0.25, 9):
                tasks.append(("h_" + tag, k, cplx, 0.0, (np.linspace(-1, 1, k) * h).tolist(), float(h)))
    res = {}
    with Pool(procs) as pool:
        for n, (key, x, (F, se)) in enumerate(pool.imap(run, tasks, chunksize=1)):
            res.setdefault(key, []).append([x, F, se])
            if n % 11 == 0:
                print(n, len(tasks), round(time.time() - t0), flush=True)
    res["N"] = N
    with open(os.path.join(out, "exact.json"), "w") as fh:
        json.dump(res, fh)
    print("ALLDONE", round(time.time() - t0), flush=True)
