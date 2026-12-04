#!/bin/bash
# Overnight chain (after mpd2500 training + tuning): benchmark -> physics videos -> ablation models -> ablation eval.
cd "$(dirname "$0")"
until grep -qE "chosen|Traceback" logs/mpd_tune.log 2>/dev/null; do sleep 10; done
grep -q chosen logs/mpd_tune.log || exit 1
nice -n 10 .venv/bin/python -u -m mpd.evaluate bench > logs/mpd_bench.log 2>&1
nice -n 10 .venv/bin/python -u -m mpd.execute > logs/mpd_execute.log 2>&1
nice -n 10 .venv/bin/python -u -m mpd.train mpd500 500 12000 > logs/mpd500.log 2>&1
nice -n 10 .venv/bin/python -u -m mpd.train mpd2500_inpaint 2500 12000 inpaint > logs/mpd2500_inpaint.log 2>&1
nice -n 10 .venv/bin/python -u -m mpd.evaluate ablate > logs/mpd_ablate.log 2>&1
echo ALL_DONE >> logs/mpd_ablate.log
