#!/usr/bin/env bash
set -euo pipefail

# This preprocessing assumes that the MQuAKE-ST dataset has been downloaded to:
#   ./raw_data/cwq_composition_dataset
#
# It is available from the HalcyonSolutions dataset storage:
#   TODO: Add link to dataset
#
# This script copies the required KG and QA files into:
#   ./datasets/${SUBFOLDER}/cwq_composition

SUBFOLDER="${1:-nlq}"

RAW_DIR="./raw_data/cwq_composition_dataset"
OUTPUT_DIR="./datasets/${SUBFOLDER}/cwq_composition"

mkdir -p "${OUTPUT_DIR}"

# Knowledge graph
cp "${RAW_DIR}/kg/triplets.txt" \
    "${OUTPUT_DIR}/triplets.txt"

# QA
cp "${RAW_DIR}/qa/cwq_qa_nhop.csv" \
   "${OUTPUT_DIR}/cwq_qa_nhop.csv"

# Metadata
cp "${RAW_DIR}/metadata/node_data.csv" \
    "${OUTPUT_DIR}/node_data.csv"

cp "${RAW_DIR}/metadata/node_types.csv" \
    "${OUTPUT_DIR}/node_types.csv"

cp "${RAW_DIR}/metadata/relation_data.csv" \
    "${OUTPUT_DIR}/relation_data.csv"

# # Readme and license
# cp "${RAW_DIR}/README.md" \
#    "${OUTPUT_DIR}/README.md"

# cp "${RAW_DIR}/LICENSE" \
#    "${OUTPUT_DIR}/LICENSE"

echo "Preparing CWQ Composition dataset..."

bash scripts/preprocessing/dataset.sh cwq_composition "${SUBFOLDER}" MID RID

echo "CWQ Composition dataset preparation complete."
echo "Files written to ${OUTPUT_DIR}/"