import os
import sys

# --- 1. 路径定义 ---
base = "/home/dowser47/miniconda3/envs/e2v_jittor"
conda_gxx = f"{base}/bin/x86_64-conda-linux-gnu-g++"

# 定位 fatbinary_section.h 所在的目录 (通常在 triton 下)
triton_include = f"{base}/lib/python3.11/site-packages/triton/backends/nvidia/include"
# 备用路径：有些 conda 环境会放在这里
cuda_extras = f"{base}/targets/x86_64-linux/include"

# --- 2. 注入环境变量 ---
os.environ["cc_path"] = conda_gxx
os.environ["nvcc_path"] = f"{base}/bin/nvcc"

# 关键修复：把包含 fatbinary_section.h 的路径加入 CPATH
# 我们把 triton 路径和标准 include 路径都加进去
current_cpath = os.environ.get("CPATH", "")
os.environ["CPATH"] = f"{triton_include}:{cuda_extras}:{base}/include:{current_cpath}"

# 修复库路径
os.environ["LD_LIBRARY_PATH"] = f"{base}/lib64:{base}/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["DISABLE_MULTIPROCESSING"] = "1"

# --- 3. 导入 Jittor 并测试 ---
try:
    import jittor as jt
    print("✅ Jittor 导入成功，路径补齐完成")
    jt.flags.log_v = 2
    jt.flags.use_cuda = 1
    
    print("⏳ 正在进行核心算子编译...")
    a = jt.randn(2, 2).cuda()
    print("🎉 完美通过！CUDA 数组内容：\n", a)

except Exception as e:
    print("❌ 报错详情:")
    print(e)