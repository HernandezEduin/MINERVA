#!/usr/bin/env bash
set -euo pipefail

# Run after activating the repository environment.
# CWQ-Composition structural calibration, matching configs/cwq_composition/evaluate.yaml.
# Usage: bash scripts/baselines/run_cwq_composition.sh [seeds...]

seeds=("$@")
if [[ $# -eq 0 ]]; then
  seeds=(0 42 100)
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

output_dir="output/cwq_composition/baselines"
mkdir -p "$output_dir"

common_args=(
  --data-input-dir ./datasets/nlq/cwq_composition/
  --question-path ./datasets/nlq/cwq_composition/cwq_qa_nhop.csv
  --cached-qa-metadata-path ./.cache/itl/cwq_qa_nhop.json
  --test-only
  --use-self-loops
  --use-full-graph
  --include-inverse-relations
  --num-rollout-steps 5
  --max-num-actions 200
  --action-order lex
  --deduplicate-actions
)

for seed in "${seeds[@]}"; do
  python -m code.baselines.random_walk_stats \
    "${common_args[@]}" \
    --num-walks 100 \
    --seed "$seed" \
    --output "$output_dir/random_walk_stats_cwq_composition_seed${seed}.json"

  python -m code.baselines.shortcut_oracle_stats \
    "${common_args[@]}" \
    --seed "$seed" \
    --output "$output_dir/shortcut_oracle_stats_cwq_composition_seed${seed}.json"
done
