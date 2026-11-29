#!/bin/bash
# Environments and pretrained weights for the earlier-work baselines that need their own frameworks:
#   tools/env_seqvec  Python 3.7 + allennlp 0.9 (SeqVec, ELMo)     weights -> tools/seqvec/
#   tools/env_pbert   Python 3.11 + TensorFlow + protein-bert       weights -> tools/proteinbert/
set -uo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
CONDA=${CONDA:-$(command -v conda || echo $HOME/miniconda3/bin/conda)}
mkdir -p $W/tools/seqvec $W/tools/proteinbert

# ---- SeqVec
if [ ! -x $W/tools/env_seqvec/bin/python ]; then
  $CONDA create -y -p $W/tools/env_seqvec -c conda-forge python=3.7 jsonnet numpy pandas h5py
fi
$W/tools/env_seqvec/bin/pip install --no-cache-dir "torch==1.4.0+cpu" -f https://download.pytorch.org/whl/torch_stable.html
$W/tools/env_seqvec/bin/pip install --no-cache-dir "allennlp==0.9.0" "overrides==3.1.0"
for f in options.json weights.hdf5; do
  [ -s $W/tools/seqvec/$f ] || curl -fL -o $W/tools/seqvec/$f https://rostlab.org/~deepppi/embedding_repo/embedding_models/seqvec/$f
done
$W/tools/env_seqvec/bin/python -c "
from allennlp.commands.elmo import ElmoEmbedder
e = ElmoEmbedder('$W/tools/seqvec/options.json', '$W/tools/seqvec/weights.hdf5', cuda_device=-1)
print('SeqVec ok', e.embed_sentence(list('MKTAYIAKQR')).shape)" && echo SEQVEC_OK

# ---- ProteinBERT
[ -x $W/tools/env_pbert/bin/python ] || $W/env/bin/python -m venv $W/tools/env_pbert
$W/tools/env_pbert/bin/pip install --no-cache-dir "tensorflow==2.15.1" protein-bert pandas scikit-learn scipy
F=epoch_92400_sample_23500000.pkl
if [ ! -s $W/tools/proteinbert/$F ]; then
  curl -fL -o $W/tools/proteinbert/$F ftp://ftp.cs.huji.ac.il/users/nadavb/protein_bert/$F || \
  curl -fL -o $W/tools/proteinbert/$F "https://zenodo.org/records/10371965/files/$F?download=1"
fi
cd $W/src && $W/tools/env_pbert/bin/python -c "
from proteinbert import load_pretrained_model
g, enc = load_pretrained_model(local_model_dump_dir='$W/tools/proteinbert', download_model_dump_if_not_exists=False)
print('ProteinBERT ok', g.create_model(128).count_params())" && echo PBERT_OK
echo SETUP_PRIOR_DONE
