#!/bin/bash
set -e 

# ==========================================
# 0. 完美复现配置 (单卡 A100 模拟官方 4xA100 环境)
# ==========================================
PROJECT_ROOT=$(pwd)
WORK_DIR="/home/rpwang/distillm_reproduction_gsm8k_final"
mkdir -p $WORK_DIR

# --- 模型路径 (保持不变) ---
TEACHER_MODEL="/home/share/models/Qwen2.5-7B-Instruct"
STUDENT_MODEL="/home/share/models/Qwen2.5-1.5B-Instruct"

# --- 数据路径 ---
RAW_TRAIN_DATA="/home/rpwang/quickly-check-for-mulit-teacher-kava-ache/data/datasets/gsm8k/gsm8k_train.jsonl"

# --- 流程开关 ---
RUN_DATA_PREP=true
RUN_GEN=true
RUN_DISTILL=true
RUN_EVAL=true

echo "========================================================"
echo "🚀 DistiLLM-2 完美复现脚本 (1:1 官方参数)"
echo "🧪 任务: GSM8K 数学能力蒸馏"
echo "🔧 硬件适配: 单卡 A100 (等效 Batch Size = 32)"
echo "========================================================"

# ==========================================
# Step 1: 数据清洗 (GSM8K -> Chat)
# ==========================================
if [ "$RUN_DATA_PREP" = true ]; then
    echo -e "\n[Step 1] 正在转换 GSM8K 数据..."
    mkdir -p "$WORK_DIR/data"
    PROMPTS_FILE="$WORK_DIR/data/train_prompts.jsonl"
    
    python3 -c "
import json
input_path = '$RAW_TRAIN_DATA'
output_path = '$PROMPTS_FILE'
data = []
with open(input_path, 'r') as f:
    for line in f:
        if not line.strip(): continue
        try:
            item = json.loads(line)
            # 提取 Question
            q = item.get('question', item.get('prompt', ''))
            if q:
                # 仅保留 Prompt 部分供 Teacher/Student 回答
                data.append({'messages': [{'role': 'user', 'content': q}]})
        except: pass
with open(output_path, 'w') as f:
    for item in data:
        f.write(json.dumps(item) + '\n')
print(f'✅ 已准备 {len(data)} 条 Prompt')
"
fi

# ==========================================
# Step 2: 双向生成 (Contrastive Generation)
# ==========================================
if [ "$RUN_GEN" = true ]; then
    echo -e "\n[Step 2] 正在生成 Teacher & Student 对比数据..."
    DATA_FOR_GEN="$WORK_DIR/data/train_prompts.jsonl"
    
    # 2.1 Student 生成 (负样本/对比样本)
    echo "  -> Student 推理中..."
    python generate/generate_vllm.py \
        --model $STUDENT_MODEL \
        --output_dir $WORK_DIR/gen_student \
        --data_dir $DATA_FOR_GEN \
        --seed 42 \
        --max_tokens 1024

    # 2.2 Teacher 生成 (正样本/目标样本)
    echo "  -> Teacher 推理中..."
    python generate/generate_vllm.py \
        --model $TEACHER_MODEL \
        --output_dir $WORK_DIR/gen_teacher \
        --data_dir $DATA_FOR_GEN \
        --seed 42 \
        --max_tokens 1024
fi

# ==========================================
# Step 3: 数据对齐 (Pairing)
# ==========================================
if [ "$RUN_DISTILL" = true ]; then
    echo -e "\n[Step 3] 正在构建 {Prompt, Chosen, Rejected} 数据对..."
    
    # 自动捕获文件名
    S_FILE=$(find $WORK_DIR/gen_student -name "*.json" | head -1)
    T_FILE=$(find $WORK_DIR/gen_teacher -name "*.json" | head -1)
    PROC_DATA_DIR="$WORK_DIR/processed_dataset"
    
    # 使用 Python 处理并保存为 Disk Dataset (确保路径绝对正确)
    python3 -c "
import json
from datasets import Dataset
def load_gen(path):
    with open(path) as f: return json.load(f)

s_data = load_gen('$S_FILE')
t_data = load_gen('$T_FILE')

dataset_list = []
# 严格对齐 Teacher(chosen) 和 Student(rejected)
for s, t in zip(s_data, t_data):
    dataset_list.append({
        'prompt': t['messages'][:-1],
        'chosen': t['messages'],
        'rejected': s['messages']
    })

ds = Dataset.from_list(dataset_list)
ds.save_to_disk('$PROC_DATA_DIR/train')
print(f'✅ 训练集已封装: {len(ds)} 条数据')
"

    # ==========================================
    # Step 4: 蒸馏训练 (1:1 官方参数)
    # ==========================================
    echo -e "\n[Step 4] 启动完美复现训练..."
    DISTILL_OUTPUT="$WORK_DIR/distill_checkpoint"
    CONFIG_FILE="$WORK_DIR/distill_config.yaml"
    
    # 动态生成 YAML (关键参数已修正)
    cat <<EOF > "$CONFIG_FILE"
model_name_or_path: $STUDENT_MODEL
ref_model_name_or_path: $TEACHER_MODEL
output_dir: $DISTILL_OUTPUT

# 数据加载
dataset_mixer:
  $PROC_DATA_DIR: 1.0
dataset_splits: [train]
preprocessing_num_workers: 12

# ⚡️ 核心训练参数 (完全对齐官方配置)
# 官方配置: 1 epoch for Instruct models
num_train_epochs: 1

# ⚡️ Batch Size 等效计算
# 官方: 4 GPU * 1 Batch * 8 Accum = 32 Total BS
# 我们: 1 GPU * 4 Batch * 8 Accum = 32 Total BS (完美等效)
per_device_train_batch_size: 4
gradient_accumulation_steps: 8

learning_rate: 5.0e-5
logging_steps: 5
save_steps: 100
save_total_limit: 2
loss_type: distillm_v2  # 核心 Loss
bf16: true
gradient_checkpointing: true

# ⚡️ LoRA 参数 (修正为官方的 128 Alpha)
#
use_peft: true
lora_r: 16
lora_alpha: 128  # 之前是32，修正为128以匹配官方
lora_dropout: 0.05
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
EOF

    # 启动单卡训练
    accelerate launch \
        --config_file accelerate_configs/deepspeed_zero2.yaml \
        --num_processes=1 \
        src/run_distillm.py "$CONFIG_FILE"
fi

# ==========================================
# Step 5: 模型合并 (Merging)
# ==========================================
if [ "$RUN_EVAL" = true ]; then
    echo -e "\n[Step 5] 合并最终模型..."
    MERGED_MODEL="$WORK_DIR/final_merged_model"
    
    python utils/merging.py \
        --base-model-name $STUDENT_MODEL \
        --lora-model-name $DISTILL_OUTPUT \
        --output_path $MERGED_MODEL
        
    echo "🎉 完美复现流程结束！"
    echo "🏆 最终模型位置: $MERGED_MODEL"
fi