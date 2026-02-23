import os
import jittor.utils.pytorch_converter as pc

# 1. 你的项目根目录
target_dir = "/home/dowser47/e2v_jittor_version/jittor_code"

print(f"🚀 开始手动批量转换目录: {target_dir}")

def convert_file_content(file_path):
    # 读取原始代码
    with open(file_path, 'r', encoding='utf-8') as f:
        original_code = f.read()
    
    # 备份原始文件
    with open(file_path + ".bak", 'w', encoding='utf-8') as f:
        f.write(original_code)
    
    # 调用 Jittor 的核心转换逻辑 (处理代码字符串)
    # Jittor 内部转换器主要处理 ast.parse(code)
    try:
        # 使用 pc.convert 的核心逻辑：
        # 这里直接模拟 converter 的处理过程
        new_code = pc.convert_code(original_code) 
        
        # 将转换后的代码写回
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(new_code)
        return True
    except Exception as e:
        print(f"   ❌ 转换逻辑出错: {e}")
        return False

# 2. 递归遍历目录
for root, dirs, files in os.walk(target_dir):
    for file in files:
        # 只处理 .py 文件，排除备份和脚本自身
        if file.endswith(".py") and not file.endswith(".bak") and file not in ["final_convert.py", "env_setup.py", "jittor_config.py", "do_convert.py", "icebreaker.py"]:
            file_path = os.path.join(root, file)
            print(f"正在转换: {file_path} ... ", end="")
            
            if convert_file_content(file_path):
                print("✅ 成功")
            else:
                print("⚠️ 跳过")

print("\n✨ 批量转换尝试结束！")