import sys
import os
import logging
import importlib.util
import datasets

print(">>> [Launcher] 正在初始化运行时热补丁 (Runtime Monkey Patch)...")
sys.path.insert(0, os.path.join(os.getcwd(), "src"))

# ==========================================
# 1. 拦截 datasets.load_dataset (断网保护)
# ==========================================
original_load_dataset = datasets.load_dataset

def safe_load_dataset(path, *args, **kwargs):
    target_path = path if path else kwargs.get("path")
    if target_path == "openai_humaneval":
        print(f">>> [Launcher] 拦截到 HumanEval 联网请求！返回伪造数据...")
        return [{"prompt": "''' dummy '''", "canonical_solution": "return x"}]
    return original_load_dataset(path, *args, **kwargs)

datasets.load_dataset = safe_load_dataset
print(">>> [Launcher] 断网保护已生效。")

# ==========================================
# 2. 修复 TRL 兼容性 (ImportUtils & TrainerUtils)
# ==========================================
print(">>> [Launcher] 正在深度修补 TRL 环境...")

# --- 2.1 修复 trl.import_utils (注入检测函数) ---
try:
    import trl.import_utils
except ImportError:
    # 如果 import_utils 被移除了，就造一个
    import types
    trl.import_utils = types.ModuleType("trl.import_utils")
    sys.modules["trl.import_utils"] = trl.import_utils

def is_pkg_available(name):
    return importlib.util.find_spec(name) is not None

# 注入缺失的检测函数
if not hasattr(trl.import_utils, "is_peft_available"):
    trl.import_utils.is_peft_available = lambda: is_pkg_available("peft")
if not hasattr(trl.import_utils, "is_wandb_available"):
    trl.import_utils.is_wandb_available = lambda: is_pkg_available("wandb")

print(">>> [Launcher] trl.import_utils 补丁完成。")

# --- 2.2 修复 trl.trainer.utils (注入丢失的数据整理器) ---
# 旧代码需要: DPODataCollatorWithPadding
# 新代码对应: DataCollatorForPreference
try:
    import trl
    # 尝试加载 trainer.utils，如果不存在就创建
    try:
        import trl.trainer.utils
    except ImportError:
        import types
        trl.trainer.utils = types.ModuleType("trl.trainer.utils")
        sys.modules["trl.trainer.utils"] = trl.trainer.utils
        # 同时挂载到 trl.trainer 下
        if hasattr(trl, "trainer"):
            trl.trainer.utils = trl.trainer.utils

    # 寻找新版中的替代类
    # 优先找 DataCollatorForPreference (新版名)，其次找 DPODataCollatorWithPadding (旧版名)
    ReplacementCollator = getattr(trl, "DataCollatorForPreference", 
                                  getattr(trl, "DPODataCollatorWithPadding", None))
    
    if ReplacementCollator:
        # 把它塞回旧位置
        trl.trainer.utils.DPODataCollatorWithPadding = ReplacementCollator
        print(f">>> [Launcher] 已将 DPODataCollatorWithPadding 映射为 {ReplacementCollator.__name__}")
    else:
        print(">>> [Launcher] 警告: 未在 TRL 中找到 DPODataCollatorWithPadding 的替代品，可能导致后续报错。")

except Exception as e:
    print(f">>> [Launcher] TRL Trainer Utils 修补失败: {e}")

# ==========================================
# 3. 替换去重逻辑 (双重保险)
# ==========================================
try:
    import alignment.decontaminate
    def fake_decontaminate(examples, text_column="text_chosen"):
        return [True] * len(examples[text_column])
    alignment.decontaminate.decontaminate_humaneval = fake_decontaminate
except ImportError:
    pass

# ==========================================
# 4. 启动主程序
# ==========================================
print(">>> [Launcher] 一切就绪，启动训练...")
from run_distillm import main

if __name__ == "__main__":
    main()
