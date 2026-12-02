#!/bin/bash
set -euo pipefail

mode="$1"
config="$2"
gpu_id="${3:-}"

seeds=(0 42 100)

case "$mode" in
    train) runner="./scripts/run_nlq.sh" ;;
    eval)  runner="./scripts/run_eval.sh" ;;
    *)
        echo "Invalid mode: $mode. Use train or eval."
        exit 1
        ;;
esac

temp_config=$(mktemp --suffix=.yaml)
trap 'rm -f "$temp_config"' EXIT

for seed in "${seeds[@]}"; do
    echo "========================================"
    echo "Running $mode with seed $seed"
    echo "========================================"

    # Replace the seed without modifying the original configuration.
    sed -E "s/^seed:.*/seed: ${seed}/" "$config" > "$temp_config"

    bash "$runner" "$temp_config" "$gpu_id"
done

echo "All seeds completed successfully."