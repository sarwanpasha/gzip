"""Baselines from earlier work, re-implemented from the original papers and run on the SAME splits
as every other method (all fitted on the training partition only).

  PWM2Vec       Ali et al., Biology 2022. For each sequence, a position weight matrix is built
                from that sequence's own k-mers (k = 9): counts per residue and k-mer position,
                divided by the number of k-mers, pseudocount 0.1 (columns re-normalized),
                log2 odds against a uniform background (1/20 for proteins, 1/4 for DNA). Each
                k-mer is scored by the sum of its PWM entries; the embedding is the vector of
                k-mer scores in sequence order (length N - k + 1), zero-padded to the longest
                sequence of the dataset.
  String kernel Ali et al., IEEE/ACM TCBB 2023 ("Kernel Approx." baseline, k = 3, m = 0),
                which approximates the (k, m)-mismatch kernel of Farhan et al., NeurIPS 2017.
                With m = 0 the kernel is the k-spectrum kernel, which we compute exactly:
                K(x, y) = <c_k(x), c_k(y)>, with c_k the k-mer count vector. Kernel PCA with 50
                components, fitted on the training kernel; other sequences are projected with
                K(new, train).
  Autoencoder   Xie et al., ICML 2016 (deep embedding). Dense autoencoder with two hidden layers
                in the encoder (input -> 512 -> 128), mirrored decoder, MSE loss, Adam
                (learning rate 1e-3), input = one-hot encoding (zero-padded); trained on the
                training sequences only, early stopping on validation reconstruction loss.
                The 128-dimensional bottleneck is the embedding.
  WDGRL         Shen et al., AAAI 2018. Feature extractor (one-hot -> 512 -> 128), domain critic
                (128 -> 64 -> 1) estimating the Wasserstein-1 distance between source and target
                feature distributions with a gradient penalty (weight 10, 5 critic steps per
                generator step), and a softmax classifier on the source features. Loss of the
                feature extractor: cross-entropy + 1.0 x Wasserstein estimate. Source = labelled
                training sequences; target = unlabelled validation sequences (the test partition
                is never used). The 128-dimensional features are the embedding.
  SeqVec        Heinzinger et al., BMC Bioinformatics 2019 (proteins only): frozen ELMo
                embeddings (see seqvec_embed.py), read from data/emb/<ds>/seqvec.npy.
  ProteinBERT   Brandes et al., Bioinformatics 2022 (proteins only): fine-tuned end to end
                (see proteinbert_ft.py); not part of this script.

Every embedding is evaluated with the same seven classifiers and validation-based selection as all
other representations. Rows are written to results/<ds>/<scheme>/seed<k>_prior.csv.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import classify as C
from common import ensure_dir, load_config, log, p, read_json

DNA = "ACGT"
AA = "ACDEFGHIKLMNPQRSTVWY"


def alphabet_of(alphabet):
    return DNA if alphabet == "dna" else AA


def encode_int(s, alph):
    lut = np.full(256, -1, dtype=np.int16)
    for i, c in enumerate(alph):
        lut[ord(c)] = i
    b = np.frombuffer(s.encode("ascii", "replace"), dtype=np.uint8)
    return lut[b]


# ---------------------------------------------------------------- PWM2Vec
def pwm2vec_one(s, alph, k=9, pseudo=0.1):
    x = encode_int(s, alph)
    n = len(x) - k + 1
    if n <= 0:
        return np.zeros(0)
    win = np.lib.stride_tricks.sliding_window_view(x, k)          # (n, k)
    A = len(alph)
    counts = np.zeros((A, k))
    for j in range(k):
        col = win[:, j]
        col = col[col >= 0]
        counts[:, j] += np.bincount(col, minlength=A)
    ppm = counts / n + pseudo
    ppm /= ppm.sum(axis=0, keepdims=True)
    W = np.log2(ppm / (1.0 / A))
    pos = np.arange(k)[None, :].repeat(n, 0)
    valid = win >= 0
    sc = np.where(valid, W[np.where(valid, win, 0), pos], 0.0)
    return sc.sum(axis=1)


def pwm2vec(seqs, alphabet, k=9):
    alph = alphabet_of(alphabet)
    vecs = [pwm2vec_one(s, alph, k) for s in seqs]
    L = max(len(v) for v in vecs)
    X = np.zeros((len(seqs), L), dtype=np.float32)
    for i, v in enumerate(vecs):
        X[i, :len(v)] = v
    return X


# ---------------------------------------------------------------- string kernel (k-spectrum, m = 0)
def kmer_counts(seqs, alphabet, k=3):
    from scipy.sparse import csr_matrix
    alph = alphabet_of(alphabet)
    A = len(alph)
    rows, cols = [], []
    for i, s in enumerate(seqs):
        x = encode_int(s, alph).astype(np.int64)
        if len(x) < k:
            continue
        win = np.lib.stride_tricks.sliding_window_view(x, k)
        ok = (win >= 0).all(axis=1)
        idx = (win[ok] * (A ** np.arange(k - 1, -1, -1))).sum(axis=1)
        rows.append(np.full(len(idx), i))
        cols.append(idx)
    r, c = np.concatenate(rows), np.concatenate(cols)
    return csr_matrix((np.ones(len(r), dtype=np.float64), (r, c)), shape=(len(seqs), A ** k))


def string_kernel_kpca(seqs, sp, alphabet, k=3, n_components=50):
    from sklearn.decomposition import KernelPCA
    Cm = kmer_counts(seqs, alphabet, k)
    Ctr = Cm[sp["train"]]
    Ktr = (Ctr @ Ctr.T).toarray()
    kp = KernelPCA(n_components=min(n_components, len(sp["train"]) - 1), kernel="precomputed", random_state=0)
    Ztr = kp.fit_transform(Ktr)
    tf = lambda idx: kp.transform((Cm[idx] @ Ctr.T).toarray())
    return Ztr, tf(sp["val"]), tf(sp["test"])


# ---------------------------------------------------------------- one-hot + neural baselines
def one_hot(seqs, idx, alphabet, L):
    alph = alphabet_of(alphabet)
    A = len(alph)
    X = np.zeros((len(idx), L, A), dtype=np.float32)
    for r, i in enumerate(idx):
        x = encode_int(seqs[i][:L], alph)
        ok = x >= 0
        X[r, np.flatnonzero(ok), x[ok]] = 1.0
    return X.reshape(len(idx), -1)


def _torch(seed):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("GZ_NJOBS", "4")))
    return torch


def autoencoder(Xtr, Xva, Xte, seed, epochs=50, patience=5, bs=64, lr=1e-3):
    torch = _torch(seed)
    nn = torch.nn
    d = Xtr.shape[1]
    enc = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, 128), nn.ReLU())
    dec = nn.Sequential(nn.Linear(128, 512), nn.ReLU(), nn.Linear(512, d))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    tr, va = torch.from_numpy(Xtr), torch.from_numpy(Xva)
    best, bad, state = np.inf, 0, None
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        enc.train(); dec.train()
        for b in torch.randperm(len(tr), generator=g).split(bs):
            opt.zero_grad()
            loss = ((dec(enc(tr[b])) - tr[b]) ** 2).mean()
            loss.backward()
            opt.step()
        enc.eval(); dec.eval()
        with torch.no_grad():
            vl = float(((dec(enc(va)) - va) ** 2).mean())
        if vl < best - 1e-6:
            best, bad = vl, 0
            state = ({k: v.clone() for k, v in enc.state_dict().items()})
        else:
            bad += 1
            if bad >= patience:
                break
    enc.load_state_dict(state)
    enc.eval()
    with torch.no_grad():
        f = lambda X: enc(torch.from_numpy(X)).numpy()
        return f(Xtr), f(Xva), f(Xte), {"epochs": ep + 1, "best_val_mse": best}


def wdgrl(Xtr, ytr, Xtgt, Xva, Xte, seed, epochs=50, bs=64, lr=1e-4, lr_critic=1e-4,
          n_critic=5, gp_weight=10.0, wd_weight=1.0):
    torch = _torch(seed)
    nn = torch.nn
    classes = np.unique(ytr)
    yi = torch.from_numpy(np.searchsorted(classes, ytr)).long()
    d = Xtr.shape[1]
    feat = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, 128), nn.ReLU())
    clf = nn.Linear(128, len(classes))
    critic = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    opt_g = torch.optim.Adam(list(feat.parameters()) + list(clf.parameters()), lr=lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr_critic)
    S, T = torch.from_numpy(Xtr), torch.from_numpy(Xtgt)
    g = torch.Generator().manual_seed(seed)
    ce = nn.CrossEntropyLoss()

    def gp(hs, ht):
        n = min(len(hs), len(ht))
        a = torch.rand(n, 1, generator=g)
        h = (a * hs[:n] + (1 - a) * ht[:n]).requires_grad_(True)
        out = critic(h)
        gr = torch.autograd.grad(out.sum(), h, create_graph=True)[0]
        return ((gr.norm(2, dim=1) - 1) ** 2).mean()

    for ep in range(epochs):
        for b in torch.randperm(len(S), generator=g).split(bs):
            tb = torch.randint(0, len(T), (len(b),), generator=g)
            xs, xt = S[b], T[tb]
            with torch.no_grad():
                hs0, ht0 = feat(xs), feat(xt)
            for _ in range(n_critic):  # critic: maximize E f(hs) - E f(ht) - gp
                opt_c.zero_grad()
                wd = critic(hs0).mean() - critic(ht0).mean()
                (-(wd) + gp_weight * gp(hs0, ht0)).backward()
                opt_c.step()
            opt_g.zero_grad()
            hs, ht = feat(xs), feat(xt)
            wd = critic(hs).mean() - critic(ht).mean()
            (ce(clf(hs), yi[b]) + wd_weight * wd).backward()
            opt_g.step()
    feat.eval()
    with torch.no_grad():
        f = lambda X: feat(torch.from_numpy(X)).numpy()
        return f(Xtr), f(Xva), f(Xte), {"epochs": epochs}


# ---------------------------------------------------------------- runner
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--ds", required=True)
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--methods", nargs="*", default=["PWM2Vec", "String kernel", "Autoencoder", "WDGRL", "SeqVec"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    alphabet = cfg["datasets"][a.ds]["alphabet"]
    df = pd.read_csv(p(cfg, "data", "processed", a.ds, "sequences.csv"))
    seqs = df["sequence"].astype(str).str.upper().tolist()
    y = df["label"].astype(str).to_numpy()
    sp = {k: np.array(v, dtype=int) for k, v in read_json(p(cfg, "data", "splits", a.ds, a.scheme, f"seed{a.seed}.json")).items() if k != "stats"}
    out_csv = ensure_dir(p(cfg, "results", a.ds, a.scheme)) / f"seed{a.seed}_prior.csv"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(zip(prev["representation"], prev["classifier"]))
    ytr, yva, yte = y[sp["train"]], y[sp["val"]], y[sp["test"]]
    used = np.concatenate([sp["train"], sp["val"], sp["test"]])
    Lmax = max(len(seqs[i]) for i in used)

    def evaluate(name, Xtr, Xva, Xte, info):
        rows = []
        for c in cfg["classifiers"]:
            if (name, c) in done:
                continue
            t = time.perf_counter()
            r, _ = C.evaluate(c, Xtr, ytr, Xva, yva, Xte, yte, a.seed)
            rows.append({"representation": name, "family": "prior", "dim": Xtr.shape[1], **r, **info})
            log(a.ds, a.scheme, a.seed, name, c, f"acc={r['acc']:.3f} f1m={r['f1_m']:.3f}", f"({time.perf_counter() - t:.1f}s)")
        if rows:
            new = pd.DataFrame(rows)
            if out_csv.exists():
                new = pd.concat([pd.read_csv(out_csv), new], ignore_index=True)
            new.to_csv(out_csv, index=False)

    def todo(name):
        return name in a.methods and any((name, c) not in done for c in cfg["classifiers"])

    if todo("PWM2Vec"):
        t = time.perf_counter()
        X = pwm2vec(seqs, alphabet, k=9)
        evaluate("PWM2Vec", X[sp["train"]], X[sp["val"]], X[sp["test"]], {"embed_s": time.perf_counter() - t})
    if todo("String kernel"):
        t = time.perf_counter()
        Ztr, Zva, Zte = string_kernel_kpca(seqs, sp, alphabet, k=3, n_components=50)
        evaluate("String kernel", Ztr, Zva, Zte, {"embed_s": time.perf_counter() - t})
    if todo("Autoencoder") or todo("WDGRL"):
        Otr, Ova, Ote = (one_hot(seqs, sp[k], alphabet, Lmax) for k in ("train", "val", "test"))
        if todo("Autoencoder"):
            t = time.perf_counter()
            Ztr, Zva, Zte, info = autoencoder(Otr, Ova, Ote, a.seed)
            evaluate("Autoencoder", Ztr, Zva, Zte, {"embed_s": time.perf_counter() - t, "note": str(info)})
        if todo("WDGRL"):
            t = time.perf_counter()
            Ztr, Zva, Zte, info = wdgrl(Otr, ytr, Ova, Ova, Ote, a.seed)
            evaluate("WDGRL", Ztr, Zva, Zte, {"embed_s": time.perf_counter() - t, "note": str(info)})
        del Otr, Ova, Ote
    e = p(cfg, "data", "emb", a.ds, "seqvec.npy")
    if alphabet == "protein" and e.exists() and todo("SeqVec"):
        E = np.load(e)
        evaluate("SeqVec", E[sp["train"]], E[sp["val"]], E[sp["test"]], {})
    log("done prior", a.ds, a.scheme, a.seed)


if __name__ == "__main__":
    main()
