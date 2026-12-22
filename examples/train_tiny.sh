#!/usr/bin/env sh
set -eu
mkdir -p data
if [ ! -f data/example.txt ]; then
  printf 'def add(a, b):\\n    return a + b\\n\\n' > data/example.txt
fi
numi-swart train --data data --output checkpoints/tiny --size tiny --steps 50 --batch-size 4
