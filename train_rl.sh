#!/bin/bash
# FLAME-RL模型训练脚本

set -e

# 配置参数
MULTIMODAL_DIR="./multimodal_features"
OUTPUT_DIR="./ckpt/flame_rl"
PRETRAIN_MODEL=""  # 可选：预训练模型路径
MAX_SAMPLES=1000

# 训练配置
TRAIN_BATCH_SIZE=8
MAX_EPOCHS=10
LEARNING_RATE=1e-5
LOGGING_STEPS=10
SAVE_STEPS=100

echo "=========================================="
echo "FLAME-RL模型训练开始"
echo "=========================================="

# 运行训练
python train_rl.py \
    --multimodal_dir "$MULTIMODAL_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --max_samples $MAX_SAMPLES \
    --train_batch_size $TRAIN_BATCH_SIZE \
    --max_epochs $MAX_EPOCHS \
    --actor_learning_rate $LEARNING_RATE \
    --logging_steps $LOGGING_STEPS \
    --save_steps $SAVE_STEPS \
    --bf16 \
    --zero_stage 2

echo "=========================================="
echo "FLAME-RL模型训练完成"
echo "=========================================="


