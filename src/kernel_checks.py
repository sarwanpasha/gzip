"""Checks for the main kernel K = exp(-D'^2 / (2 sigma^2)) applied elementwise to symmetrized NCD
distances, with kernel PCA fitted on the training partition only.

  psd   eigenvalues of the centered training kernel (sigma = 1): smallest eigenvalue, number of
        negative eigenvalues, and the share of negative eigenvalue mass
        sum|lambda_neg| / sum|lambda|. Kernel PCA keeps only leading components, which all have
        positive eigenvalues.
  sens  validation accuracy and macro-F1 (logistic regression) over the bandwidth sigma and the
        number of kernel-PCA components k, on the random-split runs. The test partition is not used.

  python kernel_checks.py psd  --ds spike7k [--schemes random] [--procs 8]
  python kernel_checks.py sens --ds spike7k [--procs 8]
Outputs: results/kernel_checks/<ds>_psd.csv, results/kernel_checks/<ds>_sensitivity.csv
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import ensure_dir, load_config, log, p, read_json

SIGMAS = [0.25, 0.5, 1.0, 2.0, 4.0]
KS = [50, 100, 250, 500, 1000]
CFG = None


def split(ds, scheme, seed):
    return {k: np.array(v, dtype=int) for k, v in read_json(p(CFG, "data", "splits", ds, scheme, f"seed{seed}.json")).items() if k != "stats"}


def center(K):
    r = K.mean(axis=0)
    return K - r[None, :] - r[:, None] + r.mean()


def psd_job(args):
    ds, comp, scheme, seed = args
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    D = np.load(p(CFG, "data", "ncd", ds, comp, "D.npy"), mmap_mode="r")
    tr = split(ds, scheme, seed)["train"]
    K = np.exp(-(np.asarray(D[np.ix_(tr, tr)], dtype=np.float64) ** 2) / 2.0)
    w_raw = np.linalg.eigvalsh(K)
    w = np.linalg.eigvalsh(center(K))
    neg = w[w < 0]
    k = min(500, len(tr) // 4)
    top = np.sort(w)[::-1][:k]
    return {"dataset": ds, "compressor": comp, "scheme": scheme, "seed": seed, "n_train": len(tr),
            "min_eig_centered": float(w.min()), "max_eig_centered": float(w.max()),
            "min_eig_raw": float(w_raw.min()), "n_negative": int((w < -1e-10).sum()),
            "negative_mass_fraction": float(np.abs(neg).sum() / np.abs(w).sum()),
            "kpca_components": k, "min_eig_among_kept_components": float(top.min())}


def sens_job(args):
    ds, comp, seed = args
    from sklearn.decomposition import KernelPCA
    import classify as C
    D = np.load(p(CFG, "data", "ncd", ds, comp, "D.npy"), mmap_mode="r")
    sp = split(ds, "random", seed)
    df = pd.read_csv(p(CFG, "data", "processed", ds, "sequences.csv"), usecols=["label"])
    y = df["label"].astype(str).to_numpy()
    Dtr = np.asarray(D[np.ix_(sp["train"], sp["train"])], dtype=np.float64)
    Dva = np.asarray(D[np.ix_(sp["val"], sp["train"])], dtype=np.float64)
    kmax = min(max(KS), len(sp["train"]) - 1)
    rows = []
    for s in SIGMAS:
        kp = KernelPCA(n_components=kmax, kernel="precomputed", random_state=0)
        Ztr = kp.fit_transform(np.exp(-Dtr ** 2 / (2 * s * s)))
        Zva = kp.transform(np.exp(-Dva ** 2 / (2 * s * s)))
        for k in KS:
            if k > kmax:
                continue
            m = C.make("LR", {"C": 1.0}, seed).fit(Ztr[:, :k], y[sp["train"]])
            met = C.metrics(y[sp["val"]], m.predict(Zva[:, :k]))
            rows.append({"dataset": ds, "compressor": comp, "seed": seed, "sigma": s, "k": k,
                         "val_acc": met["acc"], "val_f1_m": met["f1_m"]})
    return rows


def main():
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["psd", "sens"])
    ap.add_argument("--config")
    ap.add_argument("--ds", required=True)
    ap.add_argument("--schemes", nargs="*", default=["random"])
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    CFG = load_config(a.config)
    comps = [c for c in CFG["compressors"] if p(CFG, "data", "ncd", a.ds, c, "D.npy").exists()]
    od = ensure_dir(p(CFG, "results", "kernel_checks"))
    with Pool(a.procs) as pool:
        if a.cmd == "psd":
            jobs = [(a.ds, c, s, k) for c in comps for s in a.schemes for k in range(CFG["n_seeds"])]
            R = pd.DataFrame(pool.map(psd_job, jobs))
            R.to_csv(od / f"{a.ds}_psd.csv", index=False)
        else:
            jobs = [(a.ds, c, k) for c in comps for k in range(CFG["n_seeds"])]
            R = pd.DataFrame([r for rs in pool.map(sens_job, jobs) for r in rs])
            R.to_csv(od / f"{a.ds}_sensitivity.csv", index=False)
    log("done", a.cmd, a.ds, len(R))


if __name__ == "__main__":
    main()
