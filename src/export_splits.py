"""Export the exact splits used in every experiment, without the sequences themselves.

splits/<ds>_index.csv          idx, id, label, length, sha1 of the upper-case sequence
splits/<ds>_<scheme>.json      {"seed0": {"train": [...], "val": [...], "test": [...]}, ...}

With the original data files, the index table identifies every sequence (by its identifier and the
SHA-1 of its sequence), so the splits can be reproduced exactly. For GISAID data the identifiers
are EPI_ISL accession numbers; sequences must be obtained from GISAID.
"""
import argparse
import hashlib
import json

import pandas as pd

from common import ensure_dir, load_config, p, read_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    od = ensure_dir(a.out or p(cfg, "splits"))
    for ds in cfg["datasets"]:
        f = p(cfg, "data", "processed", ds, "sequences.csv")
        if not f.exists():
            continue
        df = pd.read_csv(f)
        s = df["sequence"].astype(str).str.upper()
        pd.DataFrame({"idx": df["idx"], "id": df["id"], "label": df["label"], "length": s.str.len(),
                      "sha1": s.map(lambda x: hashlib.sha1(x.encode()).hexdigest())}).to_csv(od / f"{ds}_index.csv", index=False)
        for sd in sorted(p(cfg, "data", "splits", ds).iterdir()):
            seeds = sorted(sd.glob("seed*.json"), key=lambda x: int(x.stem[4:]))
            if not seeds:
                continue
            out = {}
            for f in seeds:
                j = read_json(f)
                out[f.stem] = {k: j[k] for k in ("train", "val", "test")}
            with open(od / f"{ds}_{sd.name}.json", "w") as fh:
                json.dump(out, fh, separators=(",", ":"))
        print("exported", ds)


if __name__ == "__main__":
    main()
