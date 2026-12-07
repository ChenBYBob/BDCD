#!/usr/bin/env bash
# The four commands behind the paper's per-dataset numbers.
# Requires: data/<dataset>/{response.csv,node_features.csv,q_matrix.csv}
# Usage: bash scripts/run.sh [data_root] [out_dir]
set -euo pipefail

DATA=${1:-./data}
OUT=${2:-./results}
SEEDS=800,801,802
COMMON="--data_root $DATA --out_dir $OUT --aggr mean --max_edge_ratio 0.5 --seeds $SEEDS"

python bdcd.py --dataset pisa   $COMMON --lambda_orth 0.5 --beta 1.0
python bdcd.py --dataset assist $COMMON --lambda_orth 0.1 --beta 1.0
python bdcd.py --dataset eedi   $COMMON --lambda_orth 0.5 --beta 6.0
python bdcd.py --dataset slp    $COMMON --lambda_orth 0.1 --beta 6.0

echo "done -> $OUT"
