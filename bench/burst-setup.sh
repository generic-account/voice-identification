#!/usr/bin/env bash
# Build the benchmark's Python env on a burst worker (Colab/GCE). Idempotent and fast when cached.
# Colab's system Python cannot make venvs with pip (ensurepip fails), so use uv, which burst provides.
set -euo pipefail
venv="$BURST_ENV/venv"
unset UV_SYSTEM_PYTHON   # Colab images can steer uv to the system Python
uv python install 3.12.3
uv venv --allow-existing --python 3.12.3 "$venv"
uv pip install --python "$venv/bin/python" -r requirements-bench.txt
"$venv/bin/python" -c 'import numpy, scipy; print("numpy", numpy.__version__, "scipy", scipy.__version__)'
