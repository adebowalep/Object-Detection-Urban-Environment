#!/bin/bash
# Entry point of the SageMaker training job: train, evaluate, export, benchmark.
set -euo pipefail

MODEL_DIR=${SM_HP_MODEL_DIR}
PIPELINE_CONFIG_PATH=${SM_HP_PIPELINE_CONFIG_PATH}
NUM_TRAIN_STEPS=${SM_HP_NUM_TRAIN_STEPS}
SAMPLE_1_OF_N_EVAL_EXAMPLES=${SM_HP_SAMPLE_1_OF_N_EVAL_EXAMPLES}
CHECKPOINT_EVERY_N=${SM_HP_CHECKPOINT_EVERY_N:-500}
# Everything written here is uploaded to S3 as output.tar.gz
OUTPUT_DATA_DIR=${SM_OUTPUT_DATA_DIR:-/opt/ml/output/data}
MODEL_OUTPUT_DIR=${SM_MODEL_DIR:-/opt/ml/model}
VAL_DIR=${SM_CHANNEL_VAL:-/opt/ml/input/data/val}
mkdir -p "${OUTPUT_DATA_DIR}" "${MODEL_OUTPUT_DIR}"

NUM_GPUS=${SM_NUM_GPUS:-0}
if [ "${NUM_GPUS}" -gt 0 ]; then
    NUM_WORKERS=${NUM_GPUS}
else
    NUM_WORKERS=1
fi

cp "${PIPELINE_CONFIG_PATH}" "${OUTPUT_DATA_DIR}/pipeline.config"
pip freeze > "${OUTPUT_DATA_DIR}/pip_freeze.txt" || true

echo "===TRAINING THE MODEL=="
python model_main_tf2.py \
    --pipeline_config_path "${PIPELINE_CONFIG_PATH}" \
    --model_dir "${MODEL_DIR}" \
    --num_train_steps "${NUM_TRAIN_STEPS}" \
    --num_workers "${NUM_WORKERS}" \
    --checkpoint_every_n "${CHECKPOINT_EVERY_N}" \
    --alsologtostderr

echo "==EVALUATING THE MODEL=="
# Evaluate every saved checkpoint, oldest first, so that validation loss and mAP
# can be plotted against the training step. The last one is the final model.
FINAL_OK=0
for INDEX in $(ls "${MODEL_DIR}"/ckpt-*.index | sed 's/.*ckpt-\([0-9]*\)\.index/\1/' | sort -n); do
    NAME="ckpt-${INDEX}"
    EVAL_CKPT_DIR="/tmp/eval_${NAME}"
    mkdir -p "${EVAL_CKPT_DIR}"
    cp "${MODEL_DIR}/${NAME}".* "${EVAL_CKPT_DIR}/"
    echo "model_checkpoint_path: \"${NAME}\"" > "${EVAL_CKPT_DIR}/checkpoint"
    echo "--- evaluating ${NAME}"
    if PER_CLASS_OUT="${OUTPUT_DATA_DIR}/eval_${NAME}.json" python eval_with_per_class.py \
        --pipeline_config_path "${PIPELINE_CONFIG_PATH}" \
        --model_dir "${MODEL_DIR}" \
        --checkpoint_dir "${EVAL_CKPT_DIR}" \
        --sample_1_of_n_eval_examples "${SAMPLE_1_OF_N_EVAL_EXAMPLES}" \
        --eval_timeout 10 \
        --alsologtostderr; then
        FINAL_OK=1
        cp "${OUTPUT_DATA_DIR}/eval_${NAME}.json" "${OUTPUT_DATA_DIR}/eval_final.json" 2>/dev/null || FINAL_OK=0
    else
        FINAL_OK=0
        echo "WARNING: evaluation of ${NAME} failed"
    fi
done
if [ "${FINAL_OK}" -ne 1 ]; then
    # Never keep an older checkpoint's numbers as the final result.
    rm -f "${OUTPUT_DATA_DIR}/eval_final.json"
    echo "WARNING: final evaluation metrics are missing. Check the log above."
fi

echo "==EXPORTING THE MODEL=="
EXPORT_DIR=$(mktemp -d)/exported
python exporter_main_v2.py \
    --trained_checkpoint_dir "${MODEL_DIR}" \
    --pipeline_config_path "${PIPELINE_CONFIG_PATH}" \
    --output_directory "${EXPORT_DIR}"

mv "${EXPORT_DIR}/saved_model" "${MODEL_OUTPUT_DIR}/1"

echo "==BENCHMARKING THE EXPORTED MODEL=="
python benchmark_latency.py --saved_model "${MODEL_OUTPUT_DIR}/1" \
    --records "${VAL_DIR}/*.tfrecord" \
    --output "${OUTPUT_DATA_DIR}/latency.json" || echo "WARNING: latency benchmark failed"

echo "==DONE=="
