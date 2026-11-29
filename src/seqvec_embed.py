"""SeqVec protein embeddings (Heinzinger et al., BMC Bioinformatics 2019): frozen ELMo model trained on
UniRef50. Per-protein embedding = residue embeddings summed over the three ELMo layers and averaged
over residues (1024 dimensions), as in the original paper.

Runs in its own environment (Python 3.7, allennlp 0.9; see scripts/setup_prior.sh), on CPU or a GPU
(--device cuda; on CPU it takes tens of seconds per full-length spike protein).
  python seqvec_embed.py --ds spike7k --shard 0 --nshards 4      # each shard writes a part
  python seqvec_embed.py --ds spike7k --merge --nshards 4         # -> data/emb/<ds>/seqvec.npy
"""
import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--model-dir", default=str(ROOT / "tools" / "seqvec"))
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = ap.parse_args()
    od = ROOT / "data" / "emb" / a.ds
    od.mkdir(parents=True, exist_ok=True)
    if a.merge:
        parts = [np.load(str(od / "seqvec_part{}of{}.npy".format(i, a.nshards))) for i in range(a.nshards)]
        times = [json.load(open(str(od / "seqvec_part{}of{}.json".format(i, a.nshards)))) for i in range(a.nshards)]
        n = sum(t["n"] for t in times)
        E = np.zeros((n, parts[0].shape[1]), dtype=np.float32)
        for i, P in enumerate(parts):
            E[np.arange(i, n, a.nshards)] = P
        np.save(str(od / "seqvec.npy"), E)
        wall = sum(t["embed_wall_s"] for t in times)
        json.dump({"model": "seqvec", "hf_id": "SeqVec (ELMo, UniRef50)", "device": times[0].get("device", "cpu"),
                   "gpu": times[0].get("gpu"),
                   "cpu_threads": times[0]["threads"], "host": times[0]["host"], "n_sequences": n,
                   "embed_wall_s": wall, "embed_s_per_seq": wall / n, "peak_rss_mb": max(t["peak_rss_mb"] for t in times),
                   "note": "sum over shards of per-shard wall time"},
                  open(str(od / "seqvec_timing_{}.json".format("gpu" if times[0].get("device") == "cuda" else "cpu")), "w"), indent=2)
        print("merged", E.shape)
        return
    from allennlp.commands.elmo import ElmoEmbedder
    import torch
    torch.set_num_threads(int(os.environ.get("GZ_NJOBS", "4")))
    df = pd.read_csv(str(ROOT / "data" / "processed" / a.ds / "sequences.csv"))
    seqs = df["sequence"].astype(str).str.upper().tolist()
    idx = list(range(a.shard, len(seqs), a.nshards))
    emb = ElmoEmbedder(os.path.join(a.model_dir, "options.json"), os.path.join(a.model_dir, "weights.hdf5"), cuda_device=0 if a.device == "cuda" else -1)
    out = np.zeros((len(idx), 1024), dtype=np.float32)
    t = time.perf_counter()
    done_part = od / "seqvec_part{}of{}_partial.npy".format(a.shard, a.nshards)
    start = 0
    if done_part.exists():  # resume
        prev = np.load(str(done_part))
        start = int((np.abs(prev).sum(axis=1) > 0).sum())
        out[:start] = prev[:start]
    for j, i in enumerate(idx):
        if j < start:
            continue
        e = emb.embed_sentence(list(seqs[i]))  # (3, L, 1024)
        out[j] = e.sum(axis=0).mean(axis=0)
        if j % 20 == 0:
            print(time.strftime("[%Y-%m-%d %H:%M:%S]"), a.ds, "seqvec shard", a.shard, j, "/", len(idx), flush=True)
            np.save(str(done_part), out)
    wall = time.perf_counter() - t
    np.save(str(od / "seqvec_part{}of{}.npy".format(a.shard, a.nshards)), out)
    json.dump({"n": len(seqs), "n_shard": len(idx), "embed_wall_s": wall, "threads": torch.get_num_threads(), "device": a.device,
               "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
               "host": os.uname().nodename, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0},
              open(str(od / "seqvec_part{}of{}.json".format(a.shard, a.nshards)), "w"))
    print("done shard", a.shard, flush=True)


if __name__ == "__main__":
    main()
