#!/bin/bash
set -e

PROJECT_ROOT=$(pwd)
WORK_DIR="/home/rpwang/distillm_reproduction_gsm8k_final"
mkdir -p $WORK_DIR

# 配置
TEACHER_MODEL="/home/share/models/Qwen2.5-7B-Instruct"
STUDENT_MODEL="/home/share/models/Qwen2.5-1.5B-Instruct"
RAW_DATA="/home/rpwang/quickly-check-for-mulit-teacher-kava-ache/data/datasets/gsm8k/gsm8k_train.jsonl"
PROC_DATA_DIR="$WORK_DIR/processed_dataset"
DISTILL_OUTPUT="$WORK_DIR/distill_checkpoint"
CONFIG_FILE="$WORK_DIR/distill_config.yaml"

# 开关 (你已完成 Step 1-3，所以这里只开启 DISTILL)
RUN_DATA_PREP=false
RUN_GEN=false 
RUN_DISTILL=true

echo "========================================================"
echo "🚀 DistiLLM-2 纯净版启动 (无源码侵入)"
echo "========================================================"

if [ "$RUN_DATA_PREP" = true ]; then
    echo "[Step 1] 准备 Prompt..."
    mkdir -p "$WORK_DIR/data"
    python3 -c "
import json
with open('$RAW_DATA', 'r') as f_in, open('$WORK_DIR/data/train_prompts.jsonl', 'w') as f_out:
    for line in f_in:
        if line.strip():
            try:
                item = json.loads(line)
                q = item.get('question', item.get('prompt', ''))
                if q: f_out.write(json.dumps({'prompt': q}) + '\n')
            except: pass
"
fi

if [ "$RUN_GEN" = true ]; then
    echo "[Step 2] 启动 vLLM 生成..."
    # 【关键技巧】为了不改原始 generate_vllm.py，我们拷贝一份临时的来改
    cp generate/generate_vllm.py generate/generate_vllm_temp.py
    
    # 修改副本：强制单卡 TP=1
    sed -i 's/tensor_parallel_size=2/tensor_parallel_size=1/g' generate/generate_vllm_temp.py
    # 修改副本：支持本地 json 加载
    sed -i "s/load_dataset(data_dir, split=args.split)/load_dataset('json', data_files=data_dir, split='train')/g" generate/generate_vllm_temp.py

    echo " -> Student 生成..."
    python generate/generate_vllm_temp.py --model $STUDENT_MODEL --data_dir "$WORK_DIR/data/train_prompts.jsonl" --output_dir "$WORK_DIR/gen_student"
    
    echo " -> Teacher 生成..."
    python generate/generate_vllm_temp.py --model $TEACHER_MODEL --data_dir "$WORK_DIR/data/train_prompts.jsonl" --output_dir "$WORK_DIR/gen_teacher"
    
    # 用完删除副本
    rm generate/generate_vllm_temp.py
    
    echo "[Step 3] 格式化数据..."
    S_FILE=$(find $WORK_DIR/gen_student -name "*.json" | head -1)
    T_FILE=$(find $WORK_DIR/gen_teacher -name "*.json" | head -1)
    python generate/reformat.py --teacher_file "$T_FILE" --student_file "$S_FILE" --output_dir "$PROC_DATA_DIR"
fi

if [ "$RUN_DISTILL" = true ]; then
    echo "[Step 4] 启动训练 (使用 Launcher 热补丁)..."
    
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

    # 【关键】调用 launcher.py 而不是 src/run_distillm.py
    accelerate launch \
        --config_file accelerate_configs/deepspeed_zero2.yaml \
        --num_processes=1 \
        launcher.py "$CONFIG_FILE"
fi
