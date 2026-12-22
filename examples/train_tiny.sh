#!/usr/bin/env sh
set -eu
mkdir -p data
python - <<'PY'
from pathlib import Path
sample = 'def add(a, b):\\n    """Return the sum of two values."""\\n    return a + b\\n\\n'
Path("data/example.txt").write_text(sample * 100, encoding="utf-8")
PY
numi-swart train --data data --output checkpoints/tiny --size tiny --steps 50 --batch-size 4
