#!/usr/bin/env bash
# Full pipeline: train both models, then evaluate and render every figure/GIF into results/.
set -e
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
$PY -u -m planner.train
$PY -u -m ik.train
$PY -u -m arm6.train
$PY -u -m planner.evaluate
$PY -u -m ik.evaluate
$PY -u -m arm6.evaluate
