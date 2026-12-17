#!/bin/bash
# Regenerates the manuscript figures into figures/ and the per-regime R^2 table into
# results/tables/ from the recorded summaries.
#   TikZ diagrams (Figs 1, 3, 4):  pdflatex
#   data figures (Figs 2, 5-10):   matplotlib, reading results/figure_data and results/evaluation
# The extract_*.py scripts recompute results/figure_data from the raw table and the
# trained checkpoints (they need the dataset, which is not distributed).
set -e
cd "$(dirname "$0")"
OUT=../../figures
for f in fig_datagen fig_simulation fig_training; do
  pdflatex -interaction=nonstopmode -output-directory "$OUT" "$f.tex" > /dev/null
  rm -f "$OUT/$f.aux" "$OUT/$f.log"
done
for s in make_regime_table make_results_figures make_dataset_figure make_classifier_figures make_alpha_grid make_pred_true; do
  python "$s.py"
done
echo "figures written to figures/"
