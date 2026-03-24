#!/bin/bash
set -e

PROJECT_ROOT=$(pwd)
WORK_DIR="/home/rpwang/distillm_reproduction_gsm8k_final"
mkdir -p $WORK_DIR

# 配置路径
TEACHER_MODEL="/home/share/models/Qwen2.5-7B-Instruct"
STUDENT_MODEL="/home/share/models/Qwen2.5-1.5B-Instruct"
PROC_DATA_DIR="$WORK_DIR/processed_dataset"
DISTILL_OUTPUT="$WORK_DIR/distill_checkpoint"
CONFIG_FILE="$WORK_DIR/distill_config.yaml"

echo "�� Starting DistiLLM-2 Training (Fixed Version)..."

# 生成配置文件
cat <<YAML > "$CONFIG_FILE"
model_name_or_path: $STUDENT_MODEL
ref_model_name_or_path: $TEACHER_MODEL
output_dir: $DISTILL_OUTPUT
dataset_mixer:
  $PROC_DATA_DIR: 1.0
dataset_splits: [train]
preprocessing_num_workers: 8
num_train_epochs: 1
per_device_train_batch_size: 4
gradient_accumulation_steps: 8
learning_rate: 5.0e-5
logging_steps: 5
save_steps: 100
save_total_limit: 2
loss_type: distillm_v2
bf16: true
gradient_checkpointing: true
use_peft: true
lora_r: 16
lora_alpha: 128
lora_dropout: 0.05
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
YAML

# 启动训练 (直接用 accelerate 调用源码)
accelerate launch \
    --config_file accelerate_configs/deepspeed_zero2.yaml \
    --num_processes=1 \
    src/run_distillm.py "$CONFIG_FILE"
