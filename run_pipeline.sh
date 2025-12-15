#!/bin/bash
# FLAME-RL完整流程运行脚本

set -e

# 配置参数
MALICIOUS_DIR="./malicious_samples"
BENIGN_DIR="./benign_samples"
VM_NAME="Windows7_VM"
EXECUTION_TIME=30
MAX_SAMPLES=10
DEVICE="cpu"  # 或 "cuda"

# 目录配置
SAMPLE_DIR="./samples"
VM_DIR="./vms"
DUMP_DIR="./memory_dumps"
FEATURE_EXTRACT_DIR="./extracted_features"
MULTIMODAL_DIR="./multimodal_features"
OUTPUT_DIR="./pipeline_output"

echo "=========================================="
echo "FLAME-RL完整流程开始"
echo "=========================================="

# 运行完整流程
python run_pipeline.py \
    --sample_dir "$SAMPLE_DIR" \
    --vm_dir "$VM_DIR" \
    --dump_dir "$DUMP_DIR" \
    --feature_extract_dir "$FEATURE_EXTRACT_DIR" \
    --multimodal_dir "$MULTIMODAL_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --malicious_dir "$MALICIOUS_DIR" \
    --benign_dir "$BENIGN_DIR" \
    --vm_name "$VM_NAME" \
    --execution_time $EXECUTION_TIME \
    --max_samples $MAX_SAMPLES \
    --device "$DEVICE" \
    --auto_image_size

echo "=========================================="
echo "FLAME-RL完整流程完成"
echo "=========================================="


