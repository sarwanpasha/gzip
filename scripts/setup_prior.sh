#!/bin/bash
# Environments and pretrained weights for the earlier-work baselines that need their own frameworks:
#   tools/env_seqvec  Python 3.7 + allennlp 0.9 (SeqVec, ELMo)     weights -> tools/seqvec/
#   tools/env_pbert   Python 3.11 + TensorFlow + protein-bert       weights -> tools/proteinbert/
set -uo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
CONDA=${CONDA:-$(command -v conda || echo $HOME/miniconda3/bin/conda)}
mkdir -p $W/tools/seqvec $W/tools/proteinbert $W/tools/tmp
# keep temporary files and caches inside the project folder (system /tmp and home may be small).
# If conda cannot write to ~/.cache, run with HOME=$W/tools/home XDG_CACHE_HOME=$W/tools/home/.cache
export TMPDIR=$W/tools/tmp PIP_CACHE_DIR=$W/tools/tmp/pip CONDA_PKGS_DIRS=$W/tools/tmp/conda_pkgs

# ---- SeqVec
if [ ! -x $W/tools/env_seqvec/bin/python ]; then
  $CONDA create -y -p $W/tools/env_seqvec -c conda-forge python=3.7 jsonnet numpy pandas h5py
fi
# SEQVEC_GPU=1 installs the CUDA 10.1 build (works on older GPUs such as the Tesla K80)
if [ "${SEQVEC_GPU:-0}" = 1 ]; then TORCH="torch==1.4.0"; else TORCH="torch==1.4.0+cpu"; fi
$W/tools/env_seqvec/bin/pip install --no-cache-dir "$TORCH" -f https://download.pytorch.org/whl/torch_stable.html
# compiled dependencies (spaCy 2.1 and friends) from conda-forge: on older systems pip would try to
# build them from source with a Cython that no longer supports Python 3.7
$CONDA install -y -p $W/tools/env_seqvec -c conda-forge "spacy>=2.1.0,<2.2" "cython<3" jsonnet scikit-learn
$W/tools/env_seqvec/bin/pip install --no-cache-dir --no-build-isolation "allennlp==0.9.0" "overrides==3.1.0"
# model files: the links in the SeqVec repository (rostlab.org/~deepppi/seqvec.zip) no longer
# resolve; bio_embeddings (Dallago et al. 2021, same group) serves the same files:
for f in options.json weights.hdf5; do
  [ -s $W/tools/seqvec/$f ] || curl -fL -o $W/tools/seqvec/$f http://data.bioembeddings.com/public/embeddings/embedding_models/seqvec/$f
done
ls -l $W/tools/seqvec
$W/tools/env_seqvec/bin/python -c "
from allennlp.commands.elmo import ElmoEmbedder
e = ElmoEmbedder('$W/tools/seqvec/options.json', '$W/tools/seqvec/weights.hdf5', cuda_device=-1)
print('SeqVec ok', e.embed_sentence(list('MKTAYIAKQR')).shape)" && echo SEQVEC_OK

[ "${SKIP_PBERT:-0}" = 1 ] && { echo SETUP_PRIOR_DONE; exit 0; }
# ---- ProteinBERT
[ -x $W/tools/env_pbert/bin/python ] || $W/env/bin/python -m venv $W/tools/env_pbert
$W/tools/env_pbert/bin/pip install --no-cache-dir "tensorflow==2.15.1" protein-bert pandas scikit-learn scipy
# authors' pretrained weights (Zenodo record 10371965, md5 1f3c245ada256ef65300b771a96edc18),
# saved under the file name the protein_bert package expects
F=epoch_92400_sample_23500000.pkl
if [ ! -s $W/tools/proteinbert/$F ]; then
  curl -fL -o $W/tools/proteinbert/$F "https://zenodo.org/records/10371965/files/full_go_epoch_92400_sample_23500000.pkl?download=1" || \
  curl -fL -o $W/tools/proteinbert/$F "https://huggingface.co/Zakia/ProteinBERT/resolve/main/$F?download=true"
fi
md5sum $W/tools/proteinbert/$F
cd $W/src && $W/tools/env_pbert/bin/python -c "
from proteinbert import load_pretrained_model
g, enc = load_pretrained_model(local_model_dump_dir='$W/tools/proteinbert', local_model_dump_file_name='epoch_92400_sample_23500000.pkl', download_model_dump_if_not_exists=False)
print('ProteinBERT ok', g.create_model(128).count_params())" && echo PBERT_OK
echo SETUP_PRIOR_DONE
