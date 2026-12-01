# gzip: compression-based representations for molecular sequences

Alignment-free embeddings for DNA and protein sequences built from the
Normalized Compression Distance (NCD) with standard compressors (Gzip, Bz2, LZMA),
a Gaussian kernel, and kernel PCA. The embeddings are fed to ordinary classifiers.
No neural network is trained to produce the representation, and no GPU is needed for it.

This repository contains the full pipeline: data preparation, splitting, NCD computation,
embedding, baselines, ablations, controls, statistics, timing, and table generation.

## Method

1. **NCD.** For sequences `x` and `y`, with `C(.)` the compressed length in bytes of the UTF-8 string:
   `NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))`.
   Both orders are computed and averaged: `D'(x, y) = (NCD(x, y) + NCD(y, x)) / 2`.
2. **Kernel.** The kernel is applied elementwise to the distances:
   `K(x, y) = exp(-D'(x, y)^2 / 2)` (bandwidth sigma = 1).
3. **Kernel PCA.** `min(500, n_train / 4)` components, fitted on the training-by-training kernel only.
   Validation and test sequences are projected out of sample using their kernel values against
   the training sequences (`K(new, train)`).
4. **PSD check.** This kernel is not guaranteed to be positive semi-definite.
   `src/kernel_checks.py psd` reports the eigenvalues of the centered training kernel
   (smallest eigenvalue, number and mass of negative eigenvalues); kernel PCA keeps only leading
   components, whose eigenvalues are positive. `src/kernel_checks.py sens` reports validation
   accuracy over sigma and the number of components.
5. **Classifier.** SVM, Naive Bayes, MLP, k-NN, Random Forest, Logistic Regression, Decision Tree.

Nothing that depends on the split (kernel centering, kernel PCA, classifier hyperparameters)
uses validation or test sequences. A new sequence is embedded by computing its
NCD to each training sequence and projecting.

## Evaluation protocol

- **Splits.** 60/10/30 train/validation/test. Two schemes:
  stratified random splits, and cluster-disjoint splits where whole MMseqs2 clusters
  (`easy-cluster`, coverage 0.8) go to one partition. Several identity thresholds are run;
  thresholds at which a usable split cannot be formed are reported and skipped.
- **Runs.** 10 runs per scheme. Each run uses a different split and model seed.
  All representations share the same splits, so comparisons are paired.
- **Model selection.** Classifier hyperparameters are chosen by validation macro-F1
  (the kernel settings of the main method are fixed; ablations that tune them use validation macro-F1). The test partition is used only for the final numbers.
- **Metrics.** Accuracy; support-weighted precision, recall and F1; macro precision, recall and F1;
  ROC-AUC (one-vs-rest, macro-averaged, from predicted probabilities; decision values for the SVM).
- **Statistics.** Mean, standard deviation and 95% confidence interval per configuration.
  Paired t-test and Wilcoxon signed-rank test between the best compression-based configuration and
  each baseline, with mean difference, confidence interval, Cohen's d_z, and Holm correction.

## What is compared

| Group | Representations |
|---|---|
| Compression-based (main) | Gzip, Bz2, LZMA: elementwise kernel exp(-D'^2/2) + kernel PCA fitted on training sequences |
| Foundation models (frozen, mean-pooled) | ESM-2 650M and ProtT5-XL-U50 for proteins; Nucleotide Transformer v2-500M for DNA |
| Earlier-work baselines (re-implemented) | PWM2Vec, string kernel, autoencoder, WDGRL (all datasets); SeqVec, ProteinBERT fine-tuned end to end (proteins) |
| Simple baselines | sequence length; residue composition (and GC content); 3-mer spectrum; compressed length |
| Ablations | k-NN directly on NCD; distance profile without PCA; linear PCA; Gaussian kernel on distance profiles (row kernel, bandwidth and components chosen on validation); elementwise kernel with bandwidth chosen on validation; transductive variant (kernel PCA fitted on all sequences before splitting) |
| Controls | shuffled training labels; residue-shuffled sequences (composition preserved); random Gaussian features; label-permutation null distribution |

### Earlier-work baselines

Re-implemented from the original papers (details and parameters in `src/prior_baselines.py`),
fitted on the training partition only and evaluated on the same splits and classifiers:

| Method | Reference | Settings |
|---|---|---|
| PWM2Vec | Ali et al., Biology 2022 | k = 9, pseudocount 0.1, uniform background, log2 odds; per-sequence PWM; k-mer scores in order, zero-padded |
| String kernel | Ali et al., IEEE/ACM TCBB 2023 (approximates Farhan et al., NeurIPS 2017) | k-spectrum kernel with k = 3, m = 0 (computed exactly); kernel PCA, 50 components |
| Autoencoder | Xie et al., ICML 2016 | one-hot input; encoder input-512-128, mirrored decoder; MSE, Adam; early stopping on validation |
| WDGRL | Shen et al., AAAI 2018 | one-hot input; extractor input-512-128; critic 128-64-1 with gradient penalty 10; 5 critic steps; source = training, target = unlabelled validation |
| SeqVec | Heinzinger et al., BMC Bioinformatics 2019 | frozen ELMo; residue embeddings summed over layers, averaged over residues (1024-d) |
| ProteinBERT | Brandes et al., Bioinformatics 2022 | authors' pretrained weights and fine-tuning procedure (frozen then unfrozen, early stopping on validation); on CPU, so run on the first 3 runs of each split with at most 3 epochs per stage (`PBERT_SEEDS`, `PBERT_EPOCHS`) |

SeqVec and ProteinBERT need their own environments: `bash scripts/setup_prior.sh`.

Cost is also measured: CPU time of all compression calls, peak memory, time to embed one new
sequence on one CPU core, and foundation-model embedding time on GPU and on CPU.

## Installation

```bash
git clone https://github.com/sarwanpasha/gzip.git
cd gzip
bash scripts/setup_cpu.sh      # conda env in ./env with MMseqs2, scikit-learn, CPU PyTorch
bash scripts/setup_gpu.sh      # on the GPU machine instead: env with CUDA PyTorch for embeddings
```

Both scripts expect `conda` (set `CONDA=/path/to/conda` if it is not in `~/miniconda3` or
`~/anaconda3`). They create `./env` and keep model weights in `./tools`.
`setup_gpu.sh` pins PyTorch 1.12.1 (CUDA 11.3) so that older GPUs work; edit it for newer cards.
Without conda: `pip install -r requirements.txt` and install
[MMseqs2](https://github.com/soedinglab/MMseqs2) separately.

## Data

Put the input files in `data/raw/` and describe them in `config.json`. Supported formats:

| `format` | File layout |
|---|---|
| `tsv_seq_class` | tab-separated with a header; column 1 = sequence, column 2 = class |
| `fasta_label_last_field` | FASTA; the label is the last field of the header (`>id|...|label`, separator set by `header_sep`) |
| `csv` | columns `sequence`, `label`, and optionally `id` |

Each dataset entry also needs `"alphabet": "dna"` or `"protein"`.

The default `config.json` expects `data/raw/human_dna.csv`, `data/raw/coronavirus_host.csv` and
`data/raw/spike7k.csv`. The Human DNA dataset is public and is downloaded by `setup_cpu.sh`.
Sequences obtained from GISAID cannot be redistributed and are not included here;
download them from [GISAID](https://gisaid.org) under its terms of use.

### GISAID spike benchmark with a date-based split

SARS-CoV-2 spike proteins are almost all more than 99% identical, so cluster-disjoint splits are
not possible for them. `src/gisaid_prepare.py` builds a lineage-classification benchmark in which
the test sequences of every lineage were collected later than its training sequences:

1. keep human-host records with a complete collection date and a lineage label;
2. keep sequences of 1260 to 1280 residues made only of the 20 standard amino acids;
3. keep each distinct sequence once (earliest date) and drop sequences listed under more than
   one lineage;
4. take the 20 lineages with the most distinct sequences and draw 750 sequences from each;
5. for each run, draw 500 of these per lineage and split them by date (earliest 60% train,
   next 10% validation, latest 30% test), and also at random within each lineage (same sequences),
   so the two splits are directly comparable.

Inputs: the GISAID spike protein FASTA ("spikeprot" download; header fields
`Spike|name|collection date|accession|...|host|...`) and a CSV without header whose first two
columns are accession and Pango lineage.

```bash
cd src
python gisaid_prepare.py --fasta ../data/raw_gisaid/spikeprot.fasta --labels ../data/raw_gisaid/lineages.csv
python data.py --datasets gisaid_spike
cd .. && GZ_DATASETS=gisaid_spike bash scripts/run.sh ncd     # then fmgpu, exp
```

`data/raw/gisaid_spike_prepare_report.json` records the number of sequences removed by each
filter, the chosen lineages and their date ranges; each split file records how many lineages have
all test sequences collected on or after their latest training sequence. The prepared files and
GISAID accession lists stay local and are not part of this repository.

## Running

Every stage runs in its own `tmux` session named `gzip_*`, and writes a log to `logs/`.
Reattach with `tmux attach -t gzip_<name>`.

```bash
bash scripts/run.sh prepare   # dataset report, splits, MMseqs2 clustering, C(x)
bash scripts/run.sh ncd       # all-pairs NCD for each dataset and compressor
bash scripts/run.sh fmgpu     # GPU machine: frozen foundation-model embeddings
bash scripts/run.sh fmcpu     # CPU timing of the foundation models
bash scripts/run.sh exp       # all representations x classifiers x runs
bash scripts/run.sh prior     # earlier-work baselines (PWM2Vec, string kernel, autoencoder, WDGRL, SeqVec)
bash scripts/run.sh seqvec    # SeqVec embeddings (then: bash scripts/run.sh seqvec_merge)
bash scripts/run.sh pbert     # ProteinBERT fine-tuning on the protein datasets
bash scripts/run.sh checks    # PSD and sensitivity checks of the main kernel
bash scripts/run.sh post      # statistics, permutation null, timing, LaTeX tables
bash scripts/run.sh status    # sessions and last log line of each
```

`GZ_DATASETS="a b"` restricts any subcommand to some datasets.
Parallelism is set with `NCD_PROCS`, `EXP_WORKERS` and `EXP_THREADS`
(for example `NCD_PROCS=8 bash scripts/run.sh ncd`).
If embeddings are computed on another machine, copy `data/emb/` back before `exp`.
All steps skip work that is already done, so they can be restarted.

## Outputs

```
data/processed/<dataset>/report.json     sizes, length statistics, duplicates, non-standard symbols,
                                         concatenation sizes vs. the 32 KiB Gzip window
data/splits/<dataset>/                   split indices, cluster assignments, cluster statistics,
                                         MMseqs2 version and exact commands
data/ncd/<dataset>/<compressor>/         C(x), symmetrized NCD matrix, compression timing
data/emb/<dataset>/                      foundation-model embeddings and timing
results/<dataset>/<scheme>/seed*.csv     one row per representation and classifier
results/summary/                         summary.csv, best_by_validation.csv, paired_tests.csv,
                                         kernel_grid_validation.csv, timing.csv, cluster_stats.csv
results/<dataset>/<scheme>/seed*_prior.csv, seed*_pbert.csv   earlier-work baselines
results/kernel_checks/                   eigenvalues and sensitivity of the main kernel
results/tables/                          LaTeX tables generated from the files above
splits/                                  split indices per dataset and scheme (export_splits.py)
```

## Code layout

| File | Purpose |
|---|---|
| `src/data.py` | load raw data, write common format and dataset report |
| `src/splits.py` | random and cluster-disjoint splits with statistics |
| `src/gisaid_prepare.py` | GISAID spike benchmark: filtering, deduplication, date-based splits |
| `src/ncd.py` | compressed lengths and all-pairs NCD |
| `src/features.py` | distance profiles, kernel PCA, ablations, simple baselines |
| `src/classify.py` | classifiers, hyperparameter grids, metrics |
| `src/fm_embed.py` | frozen foundation-model embeddings |
| `src/run_experiment.py` | one (dataset, scheme, run): build all representations, evaluate |
| `src/aggregate.py` | summaries and paired statistical tests |
| `src/perm_null.py` | label-permutation null distribution |
| `src/timing_bench.py` | cost of embedding new sequences |
| `src/prior_baselines.py` | PWM2Vec, string kernel, autoencoder, WDGRL, SeqVec classifiers |
| `src/seqvec_embed.py` | SeqVec embeddings |
| `src/proteinbert_ft.py` | ProteinBERT fine-tuning |
| `src/kernel_checks.py` | eigenvalues and validation sensitivity of the main kernel |
| `src/export_splits.py` | exact split indices with sequence identifiers and hashes |
| `src/make_tables.py` | LaTeX tables |

## Compressor settings

| Compressor | Setting | Window / block |
|---|---|---|
| Gzip | `gzip.compress`, level 9 | 32 KiB sliding window |
| Bz2 | `bz2.compress`, level 9 | 900 kB blocks |
| LZMA | `lzma.compress`, xz preset 6 | 8 MiB dictionary |

Gzip cannot see redundancy between two sequences once their concatenation is longer than its
window. `report.json` lists how many pairs exceed it, including each sequence paired with itself.

## License

MIT

## Cluster statistics

The `clusters/` folder documents the MMseqs2 clustering of every dataset:

- `cluster_stats.csv`: number of clusters, largest cluster, and size distribution per dataset and identity threshold.
- `<dataset>_mmseqs_commands.txt`: the exact MMseqs2 commands and software version.
- `<dataset>_cluster_id<t>_clusters.tsv`: cluster assignments (representative, member), using the `idx` column of `splits/<dataset>_index.csv`.
- `<dataset>_cluster_id<t>_stats.json`: statistics of one clustering.
- `partition_counts.csv`: number of sequences and classes in the training, validation, and test partition of every run.
