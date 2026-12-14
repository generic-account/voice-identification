#!/usr/bin/env bash
# Install into the environment keyed by the embedding project's lockfiles on the worker.
set -euo pipefail
venv="$BURST_ENV/venv"
wheel=cpu
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    wheel=cu126
fi
if [[ -x "$venv/bin/python" && -f "$BURST_ENV/embed-$wheel.ready" ]]; then
    exit 0
fi

unset UV_SYSTEM_PYTHON
uv python install 3.12.3
uv venv --allow-existing --python 3.12.3 "$venv"
uv pip install --python "$venv/bin/python" --index "https://download.pytorch.org/whl/$wheel" \
    "$(sed -n '/^torch==/p' requirements-embed.txt)" \
    "$(sed -n '/^torchaudio==/p' requirements-embed.txt)"
uv pip install --python "$venv/bin/python" -r requirements-embed.txt
"$venv/bin/python" -c 'import speechbrain, torch, torchaudio; from transformers import WavLMModel, WavLMForXVector'
touch "$BURST_ENV/embed-$wheel.ready"
