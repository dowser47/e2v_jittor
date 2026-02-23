import os
import sys

def init_jittor_env():
    # 你的 Conda 环境基础路径
    base = "/home/dowser47/miniconda3/envs/e2v_jittor"
    
    # 1. 编译器锁定
    os.environ["cc_path"] = f"{base}/bin/x86_64-conda-linux-gnu-g++"
    os.environ["nvcc_path"] = f"{base}/bin/nvcc"
    
    # 2. 路径补齐 (解决 fatbinary_section.h 等问题)
    triton_inc = f"{base}/lib/python3.11/site-packages/triton/backends/nvidia/include"
    os.environ["CPATH"] = f"{triton_inc}:{base}/include:" + os.environ.get("CPATH", "")
    
    # 3. 动态库锁定 (解决 libcudart.so 问题)
    os.environ["LD_LIBRARY_PATH"] = f"{base}/lib64:{base}/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
    
    # 4. 稳定性配置
    os.environ["DISABLE_MULTIPROCESSING"] = "1"
    
    print("✅ Jittor 运行环境已就绪 (GCC 12 + CUDA 12.1)")

# 自动执行
init_jittor_env()