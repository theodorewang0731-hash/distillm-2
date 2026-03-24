#!/bin/bash
set -e

echo "🔧 Fixing 'KeyError: test' in src/run_distillm.py..."
PROJECT_ROOT=$(pwd)
cd $PROJECT_ROOT

# =======================================================
# 1. 修复 Split 遍历逻辑
#    原代码: for split in ["train", "test"]:
#    新代码: for split in raw_datasets:
#    (这样它只会遍历实际存在的 split，不会因为找不到 test 而崩溃)
# =======================================================
sed -i 's/for split in \["train", "test"\]:/for split in raw_datasets:/g' src/run_distillm.py

# =======================================================
# 2. 修复 Trainer 初始化时的 test 集引用
#    原代码: eval_dataset=raw_datasets["test"],
#    新代码: eval_dataset=raw_datasets.get("test"),
#    (使用 .get() 方法，如果不存在则返回 None，Trainer 会自动处理)
# =======================================================
sed -i 's/eval_dataset=raw_datasets\["test"\],/eval_dataset=raw_datasets.get("test"),/g' src/run_distillm.py

echo "✅ Logic fixed. Test split is now optional."

# =======================================================
# 3. 启动训练
# =======================================================
echo "🚀 Relaunching Training..."
WORK_DIR="/home/rpwang/distillm_reproduction_gsm8k_final"
CONFIG_FILE="$WORK_DIR/distill_config.yaml"

nohup accelerate launch \
    --config_file accelerate_configs/deepspeed_zero2.yaml \
    --num_processes=1 \
    src/run_distillm.py "$CONFIG_FILE" > run.log 2>&1 &

echo "✅ Training started (again). Check run.log."
