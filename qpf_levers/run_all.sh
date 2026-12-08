#!/usr/bin/env bash
# Reproduce every table, number and figure from the shipped data (about 5 minutes; trials.py is the slow step).
set -euo pipefail
cd "$(dirname "$0")/scripts"
python3 evaluate.py      # results/evals.csv.gz, results/choices.csv.gz
python3 ladder.py        # results/ladder.csv
python3 qetu.py          # results/qetu.csv
python3 trials.py        # results/trials.csv  (rebuilds eigenvectors; pass a max N, e.g. 10, for a quick run)
python3 tables.py        # results/numbers.md, results/table1_fits.csv
python3 figures.py       # results/fig_*.pdf, .png
