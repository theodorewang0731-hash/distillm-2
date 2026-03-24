#!/bin/bash
set -e  # 遇到错误立即停止

# ================= 配置区域 =================
# 项目根目录 (根据你的要求)
PROJECT_ROOT="/home/rpwang/distillm-2"
cd $PROJECT_ROOT

# 模型定义 (使用 HF 上的模型 ID，或者你本地的绝对路径)
TEACHER_MODEL="Qwen/Qwen2.5-7B-Instruct"
STUDENT_MODEL="Qwen/Qwen2.5-1.5B-Instruct"

# 结果保存路径
DATA_DIR="${PROJECT_ROOT}/data"
TEACHER_OUTPUT="${DATA_DIR}/teacher_generations"
STUDENT_OUTPUT="${DATA_DIR}/student_generations"
FINAL_DATA_DIR="${DATA_DIR}/processed"
TRAIN_OUTPUT="${PROJECT_ROOT}/checkpoints/qwen2.5-1.5b-distillm2"

# 配置文件路径
CONFIG_FILE="${PROJECT_ROOT}/training_configs/qwen2.5-1.5b-distillm2.yaml"

# 创建目录
mkdir -p $DATA_DIR $TEACHER_OUTPUT $STUDENT_OUTPUT $FINAL_DATA_DIR $TRAIN_OUTPUT

echo "🚀 [1/5] 开始生成 Teacher 数据 (Positive Samples)..."
# 使用 vllm 高速生成
python generate/generate_vllm.py \
    --model $TEACHER_MODEL \
    --output_dir $TEACHER_OUTPUT \
    --seed 42 \
    --max_new_tokens 2048
# 注意：默认 generate_vllm.py 会自动下载 UltraChat/Evol-Instruct 数据集，请确保网络通畅

echo "🚀 [2/5] 开始生成 Student 数据 (Negative Samples)..."
# 生成学生模型的回复，用于对比学习中的"负样本"
python generate/generate_vllm.py \
    --model $STUDENT_MODEL \
    --output_dir $STUDENT_OUTPUT \
    --seed 42 \
    --max_new_tokens 2048

echo "🚀 [3/5] 格式化数据 (Reformat)..."
# 将 Teacher 和 Student 的生成结果合并成训练所需的 pair 格式
# 注意：generate_vllm.py 生成的文件名通常包含种子，这里使用通配符匹配
python generate/reformat.py \
    --teacher_file ${TEACHER_OUTPUT}/output_42.json \
    --student_file ${STUDENT_OUTPUT}/output_42.json \
    --output_dir $FINAL_DATA_DIR

# 获取生成的最终训练数据路径 (通常是 train.json 或类似)
TRAIN_DATA_FILE=$(find $FINAL_DATA_DIR -name "*.json" | head -n 1)
echo "✅ 训练数据已就绪: $TRAIN_DATA_FILE"

echo "🚀 [4/5] 调整 Student 词表大小 (Resize Embeddings)..."
# Qwen2.5 不同尺寸模型的词表头可能不一致，必须运行此步防止报错
python utils/resize_embedding.py \
    --teacher-model $TEACHER_MODEL \
    --student-model $STUDENT_MODEL

echo "🚀 [5/5] 启动 DistiLLM-2 训练..."
# 关键：我们需要在命令行覆盖配置文件中的 dataset 路径，指向我们要用的数据
# 同时也指定输出目录
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
    --num_processes 4 \
    src/run_distillm.py \
    $CONFIG_FILE \
    --dataset_name $TRAIN_DATA_FILE \
    --output_dir $TRAIN_OUTPUT \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4

echo "🎉 全流程运行结束！检查点保存在: $TRAIN_OUTPUT"