#!/bin/bash
# Regenerates the data figures of the paper into figures/ and the per-regime R^2 values into
# results/tables/r2_regimes.csv, from results/figure_data and results/evaluation.
# The extract_*.py scripts recompute results/figure_data from the raw table and the
# trained checkpoints (they need the dataset, which is not distributed).
set -e
cd "$(dirname "$0")"
for s in make_regime_table make_results_figures make_dataset_figure make_classifier_figures make_alpha_grid make_pred_true; do
  python "$s.py"
done
echo "figures written to figures/"
