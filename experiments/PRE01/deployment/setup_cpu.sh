#!/usr/bin/env bash
set -eu
umask 077
v="/data1/$(id -un)/vpr"
runtime="$v/runtimes/cpython-3.12.16-20261201"
envdir="$v/environments/pre01-cpu"
archive="$v/cache/staging/cpython-3.12.16+20261201-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
requirements="$v/cache/staging/requirements-cpu.txt"
printf '%s  %s\n' '9c494efad4224aa6f6ed2e0083ff26abd2a743c6698451fd99758974b453a617' "$archive" | sha256sum -c --status
export TMPDIR="$v/cache/tmp" PIP_CACHE_DIR="$v/cache/pip" HF_HOME="$v/cache/huggingface" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
if test ! -d "$runtime"; then
    mkdir "$runtime"
    tar -xzf "$archive" -C "$runtime"
fi
py="$runtime/python/bin/python3.12"
"$py" --version
if test ! -x "$envdir/bin/python"; then
    "$py" -m venv "$envdir"
fi
py="$envdir/bin/python"
if test "$#" -gt 0; then
    "$py" -m pip install --disable-pip-version-check --no-index --find-links "$1" -r "$requirements" \
        'transformers==4.57.6' 'torch==2.9.1+cpu'
else
    "$py" -m pip install --disable-pip-version-check -r "$requirements" 'transformers==4.57.6'
    "$py" -m pip install --disable-pip-version-check 'torch==2.9.1+cpu' \
        --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
fi
"$py" -m pip check
"$py" -m pip freeze > "$v/logs/pre01-cpu-requirements.lock"
"$py" -c 'import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__, torch.version.cuda)'
