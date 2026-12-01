import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import itertools
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

n = 4 # number of parties
d = 6 # local dimension
seed = 1004 # first random seed to try
tries = 48 # how many seeds to try in total
workers = 8 # parallel processes
stop = True # True: stop as soon as one seed works, False: runs all seeds
max_iter = 3000 # maximum iterations per seed
tol = 1e-12 # acceptable error

m = n // 2

groups = [S for S in itertools.combinations(range(n), m) if n % 2 == 1 or 0 in S]
groups = groups[1:] + groups[:1] # put (0, 1, ..., m-1) last, like "R step, Gamma step, P step" for n = 4

def to_matrix(psi, S):
    rest = [k for k in range(n) if k not in S]
    return psi.transpose(list(S) + rest).reshape(d**m, d**(n - m))

def from_matrix(M, S):
    rest = [k for k in range(n) if k not in S]
    order = list(S) + rest
    psi = M.reshape([d] * n)
    return psi.transpose(np.argsort(order)) # undo the transpose

def project(psi, S):
    M = to_matrix(psi, S)
    V, s, Wh = np.linalg.svd(M, full_matrices=False)
    M_new = (V @ Wh) / np.sqrt(d**m) # all singular values -> 1/sqrt(d^m)
    return from_matrix(M_new, S)

def residual(psi, S):
    M = to_matrix(psi, S) * np.sqrt(d**m)
    return np.linalg.norm(M @ M.conj().T - np.eye(d**m)) / np.sqrt(d**m)

def eps(psi):
    return max(residual(psi, S) for S in groups)

def entropy(psi, S):
    M = to_matrix(psi, S)
    p = np.linalg.svd(M, compute_uv=False) ** 2
    p = p[p > 1e-15] / p.sum()
    return -np.sum(p * np.log2(p))

def random_state(rng):
    psi = rng.normal(size=[d] * n) + 1j * rng.normal(size=[d] * n)
    return psi / np.linalg.norm(psi)

def block_seed_4_6(rng):
    # only for n = 4, d = 6
    table = ["Aα Aβ Cγ Cα Bβ Bγ", "Cα Cβ Bγ Bα Aβ Aγ", "Bγ Bα Aβ Aγ Cα Cβ",
            "Aγ Aα Cβ Cγ Bα Bβ", "Cβ Cγ Bα Bβ Aγ Aα", "Bβ Bγ Aα Aβ Cγ Cα"]
    U = np.zeros((36, 36), dtype=complex)
    for r in range(3):
        for s in range(3):
            rows = [6*i + j for i in range(6) for j in range(6)
                    if table[i].split()[j] == "ABC"[r] + "αβγ"[s]]
            cols = [6*k + l for k in (2*r, 2*r + 1) for l in (2*s, 2*s + 1)]
            Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            Q, _ = np.linalg.qr(Z)
            U[np.ix_(rows, cols)] = Q
    return U.reshape(6, 6, 6, 6) / 6

def group_blocks(M):
    # reorder rows and columns so that disconnected blocks of the support sit on the diagonal
    nz = np.abs(M) > 1e-8
    r, c = nz.shape
    graph = csr_matrix(np.block([[np.zeros((r, r)), nz], [nz.T, np.zeros((c, c))]]))
    _, labels = connected_components(graph, directed=False)
    rows = np.argsort(labels[:r], kind="stable")
    cols = np.argsort(labels[r:], kind="stable")
    return M[np.ix_(rows, cols)]

def run_seed(l_seed, keep_path=False):
    rng = np.random.default_rng(l_seed)
    psi = block_seed_4_6(rng) if (n == 4 and d == 6) else random_state(rng)
    psi = project(psi, groups[-1])

    history = [eps(psi)]
    path = [psi] if keep_path else None
    for it in range(max_iter):
        for S in groups:
            psi = project(psi, S)
            if keep_path and it < 50:
                path.append(psi)
        history.append(eps(psi))
        if history[-1] < tol:
            break
    if keep_path and it >= 50:
        path.append(psi)
    return l_seed, history, psi, path

def main():
    t0 = time.time()
    results = []
    seeds = range(seed, seed + tries)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(run_seed, s) for s in seeds]
        for job in as_completed(jobs):
            s, history, psi, _ = job.result()
            ok = history[-1] < tol
            results.append((s, history, psi))
            print(f"seed {s}: {len(history) - 1} iterations, eps = {history[-1]:.2e}" + ("   <- AME" if ok else ""), flush=True)
            if ok and stop:
                pool.shutdown(wait=False, cancel_futures=True)
                break

    good = sorted(r[0] for r in results if r[1][-1] < tol)
    print(f"\n{len(good)}/{len(results)} seeds converged in {time.time() - t0:.1f} s on {workers} workers")

    if good:
        best, history, psi, path = run_seed(good[0], keep_path=True)
        found = True
        print(f"Found an AME({n},{d}) state (seed {best}).")
    else:
        best = min(results, key=lambda r: r[1][-1])[0]   # closest attempt
        _, history, psi, path = run_seed(best, keep_path=True)
        found = False
        print(f"No AME({n},{d}) found. Best eps = {history[-1]:.3f}")

    report(found, history, psi, path)

def report(found, history, psi, path):
    ents = [entropy(psi, S) for S in groups]
    print(f"average entropy of the {m}-party splits: {np.mean(ents):.4f} bits "
          f"(maximum {m * np.log2(d):.4f})")

    plt.figure(figsize=(6, 4))
    plt.semilogy(history, "k.-", ms=3)
    plt.xlabel("iteration")
    plt.ylabel("eps")
    plt.title(f"AME({n},{d}): residual per iteration")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"residual_N{n}_d{d}.png", dpi=130)

    dist_to_end = [np.linalg.norm(p - path[-1]) for p in path]
    steps = [np.linalg.norm(path[k + 1] - path[k]) for k in range(len(path) - 1)]
    xy = [np.array([dist_to_end[0], 0.0])]
    angle = 0.0
    for k in range(len(steps)):
        r0, r1 = dist_to_end[k], dist_to_end[k + 1]
        if r0 < 1e-12 or r1 < 1e-12:
            xy.append(np.zeros(2))
            continue
        angle += np.arccos(np.clip((r0**2 + r1**2 - steps[k]**2) / (2 * r0 * r1), -1, 1))
        xy.append(r1 * np.array([np.cos(angle), np.sin(angle)]))
    xy = np.array(xy)

    cols = min(5, len(groups))
    rows = (len(groups) + cols - 1) // cols
    plt.figure(figsize=(3 * cols, 3.2 * rows))
    gap = 3 * dist_to_end[0]
    for g, S in enumerate(groups):
        offset = np.array([(g % cols) * gap, -(g // cols) * gap])
        q = xy + offset
        plt.plot(q[:, 0], q[:, 1], "-", color="0.75", lw=1)
        plt.plot(q[1:12, 0], q[1:12, 1], "k.", ms=5)
        plt.plot(*q[0], "o", color="0.6")
        plt.plot(*offset, "o", mfc="w", mec="k", ms=10, mew=2)
        plt.text(offset[0], offset[1] - 0.4 * dist_to_end[0], "rows = parties " + str(S), ha="center")
    plt.axis("equal")
    plt.axis("off")
    plt.title("Every reshaping moves together (each path to scale)")
    plt.tight_layout()
    plt.savefig(f"dots_N{n}_d{d}.png", dpi=130)

    cols = min(5, len(groups))
    rows = (len(groups) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for g, S in enumerate(groups):
        ax = axes[g // cols, g % cols]
        M = np.abs(to_matrix(psi, S)) * np.sqrt(d**m) # scaled so a unitary has entries <= 1
        ax.imshow(group_blocks(M), cmap="Greys", vmin=0, vmax=1)
        ax.set_title(f"rows = parties {S}")
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Final AME({n},{d}) candidate, eps = {history[-1]:.1e}")
    fig.tight_layout()
    fig.savefig(f"final_N{n}_d{d}.png", dpi=130)
    print(f"saved residual_N{n}_d{d}.png, dots_N{n}_d{d}.png, final_N{n}_d{d}.png")
    np.save(f"psi_N{n}_d{d}.npy", psi)

if __name__ == "__main__":
    main()
  
