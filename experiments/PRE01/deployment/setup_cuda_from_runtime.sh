#!/usr/bin/env bash
set -eu
umask 077
source_python="$1"
v="/data1/$(id -un)/vpr"
dest="$v/environments/pre01-cuda-reuse"
uv="$v/runtimes/uv-x86_64-unknown-linux-gnu/uv"
export UV_CACHE_DIR="$v/cache/uv" TMPDIR="$v/cache/tmp" PYTHONUTF8=1 UV_HTTP_TIMEOUT=40 UV_CONCURRENT_DOWNLOADS=8
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
if ! test -x "$dest/bin/python"; then
    "$source_python" -m venv --without-pip "$dest"
fi
"$source_python" - "$dest" <<'PY'
import importlib.metadata as md
import json
import pathlib
import shutil
import site
import sys

names = {"torch", "triton", "filelock", "typing-extensions", "setuptools", "sympy", "mpmath", "networkx",
         "jinja2", "markupsafe", "fsspec", "packaging"}
target = pathlib.Path(sys.argv[1]) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
source = pathlib.Path(site.getsitepackages()[0]).resolve()
copied = {}
for dist in md.distributions(path=[str(source)]):
    name = dist.metadata["Name"].lower().replace("_", "-")
    if name not in names and not name.startswith(("cuda-", "nvidia-")):
        continue
    count = 0
    for entry in dist.files or ():
        path = pathlib.Path(str(entry))
        if path.is_absolute() or ".." in path.parts or "__pycache__" in path.parts:
            continue
        old = source / path
        if not old.is_file():
            continue
        new = target / path
        new.parent.mkdir(parents=True, exist_ok=True)
        if not new.exists() or new.stat().st_size != old.stat().st_size:
            shutil.copy2(old, new)
        count += 1
    copied[name] = {"version": dist.version, "files": count}
print(json.dumps({"copied_allowlisted_distributions": copied}), flush=True)
PY
wheel_args=()
if test "$#" -ge 2; then
    wheel_args=("$2"/{numpy,scipy,pyarrow}-*.whl)
fi
"$uv" pip install --python "$dest/bin/python" --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
    -r "$v/cache/staging/requirements-cpu.txt" 'transformers==4.57.6' "${wheel_args[@]}"
"$uv" pip install --python "$dest/bin/python" --default-index https://repo.huaweicloud.com/repository/pypi/simple \
    'setuptools==83.0.0' 'protobuf>=6.30.2,<7' backports-strenum
"$uv" pip check --python "$dest/bin/python"
"$dest/bin/python" -c 'import torch, transformers, math_verify; print(torch.__version__, torch.version.cuda, transformers.__version__)'
"$uv" pip freeze --python "$dest/bin/python" > "$v/logs/pre01-cuda-reuse-requirements.lock"
