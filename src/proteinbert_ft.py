"""ProteinBERT (Brandes et al., Bioinformatics 2022), fine-tuned end to end for sequence classification,
following the authors' fine-tuning procedure (protein_bert.finetune): pretrained weights from the
authors, a categorical output head, first training with the pretrained layers frozen, then
training all layers; ReduceLROnPlateau and early stopping on the validation partition (patience 2,
best weights restored). Test sequences are used only for the final evaluation.

Runs in its own environment (TensorFlow + protein-bert; see scripts/setup_prior.sh).
Writes results/<ds>/<scheme>/seed<k>_pbert.csv (one row, classifier = "fine-tuned").
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import classify as C
from common import ensure_dir, load_config, log, p, read_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--ds", required=True)
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-epochs-per-stage", type=int, default=40)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out_csv = ensure_dir(p(cfg, "results", a.ds, a.scheme)) / f"seed{a.seed}_pbert.csv"
    if out_csv.exists():
        log("exists", out_csv)
        return
    nt = int(os.environ.get("GZ_NJOBS", "4"))
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(nt)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.random.set_seed(a.seed)
    np.random.seed(a.seed)
    from tensorflow import keras
    # protein_bert's fine-tuning code calls optimizer.get_weights()/set_weights(), which only the
    # legacy Keras optimizers provide in TensorFlow >= 2.11
    if hasattr(keras.optimizers, "legacy"):
        keras.optimizers.Adam = keras.optimizers.legacy.Adam
    from proteinbert import FinetuningModelGenerator, OutputSpec, OutputType, finetune, load_pretrained_model
    from proteinbert.conv_and_global_attention_model import get_model_with_hidden_layers_as_outputs

    df = pd.read_csv(p(cfg, "data", "processed", a.ds, "sequences.csv"))
    seqs = df["sequence"].astype(str).str.upper().to_numpy()
    y = df["label"].astype(str).to_numpy()
    sp = {k: np.array(v, dtype=int) for k, v in read_json(p(cfg, "data", "splits", a.ds, a.scheme, f"seed{a.seed}.json")).items() if k != "stats"}
    used = np.concatenate([sp["train"], sp["val"], sp["test"]])
    seq_len = int(np.ceil((max(len(s) for s in seqs[used]) + 2) / 64) * 64)
    labels = sorted(set(y[sp["train"]]))
    keep_va = np.isin(y[sp["val"]], labels)
    pre_gen, input_encoder = load_pretrained_model(local_model_dump_dir=str(p(cfg, "tools", "proteinbert")),
                                                 local_model_dump_file_name="epoch_92400_sample_23500000.pkl",
                                                 download_model_dump_if_not_exists=False)
    spec = OutputSpec(OutputType(False, "categorical"), labels)
    gen = FinetuningModelGenerator(pre_gen, spec, pretraining_model_manipulation_function=get_model_with_hidden_layers_as_outputs,
                                   dropout_rate=0.5)
    cb = [keras.callbacks.ReduceLROnPlateau(patience=1, factor=0.25, min_lr=1e-5, verbose=1),
          keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)]
    t = time.perf_counter()
    finetune(gen, input_encoder, spec, seqs[sp["train"]], y[sp["train"]],
             seqs[sp["val"]][keep_va], y[sp["val"]][keep_va], seq_len=seq_len, batch_size=a.batch_size,
             max_epochs_per_stage=a.max_epochs_per_stage, lr=1e-4, begin_with_frozen_pretrained_layers=True,
             lr_with_frozen_pretrained_layers=1e-2, n_final_epochs=0, final_seq_len=seq_len, final_lr=1e-5, callbacks=cb)
    train_s = time.perf_counter() - t
    model = gen.create_model(seq_len)
    t = time.perf_counter()
    proba = model.predict(input_encoder.encode_X(seqs[sp["test"]], seq_len), batch_size=a.batch_size)
    pred_s = (time.perf_counter() - t) / len(sp["test"])
    pv = model.predict(input_encoder.encode_X(seqs[sp["val"]], seq_len), batch_size=a.batch_size)
    classes = np.array(labels)
    pred, predv = classes[proba.argmax(1)], classes[pv.argmax(1)]
    res = C.metrics(y[sp["test"]], pred, proba, classes)
    vm = C.metrics(y[sp["val"]], predv)
    row = {"representation": "ProteinBERT (fine-tuned)", "family": "prior", "dim": np.nan, **res,
           "classifier": "fine-tuned", "params": f"seq_len={seq_len}", "val_f1_m": vm["f1_m"], "val_acc": vm["acc"],
           "train_s": train_s, "predict_s_per_seq": pred_s}
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    log(a.ds, a.scheme, a.seed, "ProteinBERT", f"acc={res['acc']:.3f} f1m={res['f1_m']:.3f}", f"train {train_s:.0f}s")


if __name__ == "__main__":
    main()
