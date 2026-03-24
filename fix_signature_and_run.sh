#!/bin/bash
set -e

echo "🔧 Fixing 'compute_loss' signature in src/distillm_trainer.py..."
PROJECT_ROOT=$(pwd)
cd $PROJECT_ROOT

# =======================================================
# 使用 Python 脚本精准修改文件，避免 sed 处理多行文本出错
# =======================================================
cat << 'PYTHON' > patch_trainer_signature.py
import os

file_path = "src/distillm_trainer.py"

with open(file_path, "r") as f:
    content = f.read()

# 1. 修复 compute_loss 签名
#    目标：在 return_outputs=False, 后面加上 **kwargs,
old_signature = "return_outputs=False,"
new_signature = "return_outputs=False, **kwargs,"

if new_signature not in content:
    # 只替换 compute_loss 定义里的那一处，防止误伤
    # 我们利用上下文来定位
    target_block = """    def compute_loss(
        self,
        model: Union[PreTrainedModel, nn.Module],
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs=False,
    )"""
    
    replacement_block = """    def compute_loss(
        self,
        model: Union[PreTrainedModel, nn.Module],
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs=False,
        **kwargs,
    )"""
    
    if target_block in content:
        content = content.replace(target_block, replacement_block)
        print("✅ Patched compute_loss signature.")
    else:
        # 备用方案：如果格式稍微不同（比如空格），尝试更宽泛的替换
        print("⚠️ Exact block match failed, trying fuzzy replace...")
        content = content.replace("return_outputs=False,\n    ) -> Union", "return_outputs=False, **kwargs,\n    ) -> Union")

# 2. 顺便检查一下 prediction_step，以防万一它也报同样的错
if "prediction_loss_only: bool," in content and "**kwargs" not in content.split("def prediction_step")[1].split(")")[0]:
    content = content.replace("prediction_loss_only: bool,", "prediction_loss_only: bool, **kwargs,")
    print("✅ Patched prediction_step signature (preventative).")

with open(file_path, "w") as f:
    f.write(content)
PYTHON

# 运行补丁脚本
python3 patch_trainer_signature.py

# =======================================================
# 启动训练
# =======================================================
echo "🚀 Relaunching Training..."
WORK_DIR="/home/rpwang/distillm_reproduction_gsm8k_final"
CONFIG_FILE="$WORK_DIR/distill_config.yaml"

nohup accelerate launch \
    --config_file accelerate_configs/deepspeed_zero2.yaml \
    --num_processes=1 \
    src/run_distillm.py "$CONFIG_FILE" > run.log 2>&1 &

echo "✅ Training started. Check run.log."
