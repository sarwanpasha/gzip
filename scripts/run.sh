#!/bin/bash
# tmux-based runner (no SLURM). Every job runs in its own tmux session named gzip_*;
# reattach with:  tmux attach -t gzip_<name>      list with:  tmux ls | grep gzip_
# Logs: logs/<session>.log
#
#  CPU machine:  bash scripts/run.sh prepare | ncd | fmcpu | exp | post | status
#                bash scripts/run.sh prior | seqvec | pbert | checks | redo_svm   (see README)
#  GPU machine:  bash scripts/run.sh fmgpu | status
set -euo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p $W/logs
NCD_PROCS=${NCD_PROCS:-5}     # processes per NCD session (9 sessions -> ~45 cores)
EXP_WORKERS=${EXP_WORKERS:-6} # parallel experiment sessions
EXP_THREADS=${EXP_THREADS:-4} # threads per experiment session (BLAS + random forest)
ENVV="export HF_HOME=$W/tools/hf PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PATH=$W/env/bin:\$PATH; cd $W/src"
PY=$W/env/bin/python
# GZ_DATASETS="a b" restricts every subcommand to those datasets (default: all in config.json)
DATASETS=${GZ_DATASETS:-$($PY -c "import json;print(' '.join(json.load(open('$W/config.json'))['datasets']))")}

launch() {  # launch <session> <commands>: writes logs/<session>.sh and runs it in tmux
  local s=$1; shift
  if tmux has-session -t "$s" 2>/dev/null; then echo "session $s already exists (attach: tmux attach -t $s)"; return; fi
  {
    echo "#!/bin/bash"
    echo "$ENVV"
    echo "set -o pipefail"
    echo "( $* ) 2>&1 | tee -a $W/logs/$s.log"
    echo 'echo "[finished, exit $?]" | tee -a '"$W/logs/$s.log"
    echo 'exec bash'
  } > $W/logs/$s.sh
  tmux new-session -d -s "$s" "bash $W/logs/$s.sh"
  echo "started tmux session $s"
}

case "${1:-}" in
prepare)
  DSA=$(echo $DATASETS)
  CX="for ds in $DATASETS; do for c in gzip bz2 lzma; do for v in original shuffled; do python ncd.py cx --ds \$ds --comp \$c --variant \$v; done; done; done"
  launch gzip_prepare "python data.py --datasets $DSA && python splits.py --datasets $DSA && $CX && echo PREPARE_DONE" ;;
ncd)
  for ds in $DATASETS; do
    N=$(cd $W/src && $PY ncd.py nchunks --ds $ds)
    for c in gzip bz2 lzma; do
      launch gzip_ncd_${ds}_${c} "for v in original shuffled; do for ch in \$(seq 0 $((N-1))); do python ncd.py rows --ds $ds --comp $c --variant \$v --chunk \$ch --procs $NCD_PROCS || exit 1; done; python ncd.py merge --ds $ds --comp $c --variant \$v || exit 1; done; echo NCD_DONE"
    done
  done ;;
fmgpu)   # GPU machine (uses GPUs 0 and 1)
  P="for ds in $DATASETS; do a=\$(python -c \"import json;print(json.load(open('$W/config.json'))['datasets']['\$ds']['alphabet'])\"); [ \$a = protein ] || continue; for m in esm2_650m prott5_xl_u50; do python fm_embed.py --ds \$ds --model \$m --device cuda || exit 1; done; done"
  D="for ds in $DATASETS; do a=\$(python -c \"import json;print(json.load(open('$W/config.json'))['datasets']['\$ds']['alphabet'])\"); [ \$a = dna ] || continue; python fm_embed.py --ds \$ds --model nt_v2_500m --device cuda || exit 1; done"
  launch gzip_fm_gpu0 "export CUDA_VISIBLE_DEVICES=0; python data.py && $P && echo FM_GPU0_DONE"
  launch gzip_fm_gpu1 "export CUDA_VISIBLE_DEVICES=1; sleep 120; $D && echo FM_GPU1_DONE" ;;
fmcpu)   # CPU timing of the foundation models on the same CPU as the NCD jobs
  N=$($PY -c "import json;print(json.load(open('$W/config.json'))['cpu_timing_n_sequences'])")
  launch gzip_fm_cpu "export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; for ds in $DATASETS; do a=\$(python -c \"import json;print(json.load(open('$W/config.json'))['datasets']['\$ds']['alphabet'])\"); for m in \$(python -c \"import json;print(' '.join(json.load(open('$W/config.json'))['foundation_models']['\$a']))\"); do taskset -c 0-7 python fm_embed.py --ds \$ds --model \$m --device cpu --limit $N || exit 1; done; done; echo FM_CPU_DONE" ;;
exp)
  (cd $W/src && $PY plan.py)
  NT=$(wc -l < $W/results/tasks.txt)
  for w in $(seq 0 $((EXP_WORKERS-1))); do
    launch gzip_exp_$w "export OMP_NUM_THREADS=$EXP_THREADS OPENBLAS_NUM_THREADS=$EXP_THREADS MKL_NUM_THREADS=$EXP_THREADS GZ_NJOBS=$EXP_THREADS; for t in \$(seq $w $EXP_WORKERS $((NT-1))); do python run_experiment.py --task \$t || exit 1; done; echo EXP_DONE"
  done ;;
post)
  launch gzip_post "export OMP_NUM_THREADS=8 GZ_NJOBS=8; python aggregate.py && for ds in $DATASETS; do python perm_null.py --ds \$ds && python timing_bench.py --ds \$ds --n-queries 20 || exit 1; done && python aggregate.py && python make_tables.py && echo POST_DONE" ;;
prior)   # earlier-work baselines (PWM2Vec, string kernel, autoencoder, WDGRL, SeqVec) on every task
  (cd $W/src && $PY plan.py >/dev/null)
  PW=${PRIOR_WORKERS:-6}
  for w in $(seq 0 $((PW-1))); do
    launch gzip_prior_$w "export OMP_NUM_THREADS=$EXP_THREADS MKL_NUM_THREADS=$EXP_THREADS GZ_NJOBS=$EXP_THREADS; awk -v w=$w -v n=$PW 'NR%n==w' $W/results/tasks.txt | while read d s k; do python prior_baselines.py --ds \$d --scheme \$s --seed \$k || exit 1; done; echo PRIOR_DONE"
  done ;;
seqvec)  # SeqVec embeddings for the protein datasets (CPU, tools/env_seqvec)
  NS=${SEQVEC_SHARDS:-2}
  for ds in $DATASETS; do
    a=$($PY -c "import json;print(json.load(open('$W/config.json'))['datasets']['$ds']['alphabet'])"); [ $a = protein ] || continue
    for i in $(seq 0 $((NS-1))); do
      launch gzip_seqvec_${ds}_$i "export OMP_NUM_THREADS=3 GZ_NJOBS=3; $W/tools/env_seqvec/bin/python seqvec_embed.py --ds $ds --shard $i --nshards $NS && echo SEQVEC_SHARD_DONE"
    done
  done ;;
seqvec_gpu)  # SeqVec on one GPU (GPU index SEQVEC_GPU_ID, default 0), all protein datasets in sequence
  launch gzip_seqvec_gpu "export CUDA_VISIBLE_DEVICES=${SEQVEC_GPU_ID:-0} GZ_NJOBS=4; for ds in $(echo $DATASETS); do a=\$(python -c \"import json;print(json.load(open('$W/config.json'))['datasets']['\$ds']['alphabet'])\"); [ \$a = protein ] || continue; [ -f $W/data/emb/\$ds/seqvec.npy ] && continue; $W/tools/env_seqvec/bin/python seqvec_embed.py --ds \$ds --device cuda --shard 0 --nshards 1 && $W/tools/env_seqvec/bin/python seqvec_embed.py --ds \$ds --merge --nshards 1 || exit 1; done; echo SEQVEC_GPU_DONE" ;;
seqvec_merge)
  for ds in $DATASETS; do [ -f $W/data/emb/$ds/seqvec_part0of${SEQVEC_SHARDS:-2}.npy ] && (cd $W/src && $W/tools/env_seqvec/bin/python seqvec_embed.py --ds $ds --merge --nshards ${SEQVEC_SHARDS:-2}); done ;;
pbert)   # ProteinBERT fine-tuning on the protein datasets (tools/env_pbert). CPU fine-tuning is slow,
         # so by default only the first PBERT_SEEDS runs (3) of each split, with at most PBERT_EPOCHS (3)
         # epochs per stage (frozen, then unfrozen; early stopping on validation within that cap)
  (cd $W/src && $PY plan.py >/dev/null)
  PB=${PBERT_WORKERS:-6}
  PROT=$($PY -c "import json;c=json.load(open('$W/config.json'));print(' '.join(d for d,v in c['datasets'].items() if v['alphabet']=='protein'))")
  for w in $(seq 0 $((PB-1))); do
    launch gzip_pbert_$w "export GZ_NJOBS=$EXP_THREADS TF_CPP_MIN_LOG_LEVEL=2; grep -wE '$(echo $PROT | tr ' ' '|')' $W/results/tasks.txt | awk -v ns=${PBERT_SEEDS:-3} '\$3<ns' | awk -v w=$w -v n=$PB 'NR%n==w' | while read d s k; do $W/tools/env_pbert/bin/python proteinbert_ft.py --ds \$d --scheme \$s --seed \$k --max-epochs-per-stage ${PBERT_EPOCHS:-3}; done; echo PBERT_DONE"
  done ;;
checks)  # PSD and sensitivity checks of the main kernel
  launch gzip_checks "export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2; for ds in $DATASETS; do python kernel_checks.py psd --ds \$ds --procs ${CHECK_PROCS:-6} && python kernel_checks.py sens --ds \$ds --procs ${CHECK_PROCS:-6} || exit 1; done; echo CHECKS_DONE" ;;
redo_svm) # recompute SVM rows (ROC-AUC from decision values everywhere) and any missing representations
  (cd $W/src && $PY plan.py >/dev/null)
  RW=${REDO_WORKERS:-4}
  for w in $(seq 0 $((RW-1))); do
    launch gzip_redo_$w "export OMP_NUM_THREADS=$EXP_THREADS OPENBLAS_NUM_THREADS=$EXP_THREADS MKL_NUM_THREADS=$EXP_THREADS GZ_NJOBS=$EXP_THREADS; awk -v w=$w -v n=$RW 'NR%n==w' $W/results/tasks.txt | while read d s k; do while pgrep -f \"run_experiment.py --ds \$d --scheme \$s --seed \$k\$\" >/dev/null; do sleep 60; done; python run_experiment.py --ds \$d --scheme \$s --seed \$k --redo-classifiers SVM || exit 1; done; echo REDO_DONE"
  done ;;
status)
  tmux ls 2>/dev/null | grep gzip_ || echo "no gzip_ sessions"
  for f in $W/logs/gzip_*.log; do [ -f "$f" ] && echo "== $(basename $f): $(tail -n 1 $f | cut -c1-150)"; done ;;
*)
  echo "usage: bash scripts/run.sh {prepare|ncd|fmgpu|fmcpu|exp|prior|seqvec|seqvec_merge|pbert|checks|redo_svm|post|status}"; exit 1 ;;
esac
