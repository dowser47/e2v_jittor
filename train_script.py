#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Event2Vec 训练脚本 - 原生 Jittor 版本
移除了 PyTorch Lightning 依赖，完全使用 Jittor 原生 API
"""
import os
import sys
import subprocess
import shutil

# ================= 核心环境修复 =================

# 1. 定义关键路径
CUDA_HOME = "/usr/local/cuda-12.1"
GCC_LIB_PATH = "/home/dowser47/miniconda3/envs/cuda_build/lib"
CONDA_ENV_PATH = "/home/dowser47/miniconda3/envs/e2v_jittor"
CONDA_BIN = f"{CONDA_ENV_PATH}/bin"

# 2. 【关键步骤】物理屏蔽 Conda 里的残缺 nvcc
# 只要这个文件存在，Jittor 就可能优先找到它。我们把它改名备份。
conda_nvcc = f"{CONDA_BIN}/nvcc"
conda_nvcc_bak = f"{CONDA_BIN}/nvcc.bak.disabled_by_script"

if os.path.exists(conda_nvcc) and not os.path.exists(conda_nvcc_bak):
    print(f"[FIX] Detecting残缺 nvcc at {conda_nvcc}. Renaming to avoid conflict...")
    try:
        shutil.move(conda_nvcc, conda_nvcc_bak)
        print(f"[FIX] Successfully renamed {conda_nvcc} -> {conda_nvcc_bak}")
    except Exception as e:
        print(f"[WARN] Failed to rename nvcc: {e}. Please run manually: mv {conda_nvcc} {conda_nvcc_bak}")
elif os.path.exists(conda_nvcc_bak):
    print(f"[FIX] Conda nvcc already disabled.")

# 3. 设置环境变量 (确保系统 CUDA 优先级最高)
# LD_LIBRARY_PATH: 必须包含 CUDA lib 和 GCC lib (for libgomp)
current_ld = os.environ.get("LD_LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = f"{CUDA_HOME}/lib64:{GCC_LIB_PATH}:{CONDA_ENV_PATH}/lib:" + current_ld

# PATH: 必须把系统 CUDA bin 放在最前面
current_path = os.environ.get("PATH", "")
# 注意：这里我们把 CUDA_HOME/bin 放在最前，同时不再依赖 CONDA_BIN 里的 nvcc
os.environ["PATH"] = f"{CUDA_HOME}/bin:" + current_path

# 其他必要变量
os.environ["CUDA_HOME"] = CUDA_HOME
os.environ["XLA_FLAGS"] = f"--xla_gpu_cuda_data_dir={CUDA_HOME}"
os.environ["DISABLE_MULTIPROCESSING"] = "1"

# 4. 禁用 MKL 自动编译 (避免之前的 AssertionError)
os.environ["JT_NO_MKL"] = "1"
os.environ["USE_OPENBLAS"] = "1"

# 5. 验证配置是否生效
try:
    result = subprocess.run(["which", "nvcc"], capture_output=True, text=True, check=True)
    found_nvcc = result.stdout.strip()
    if CUDA_HOME in found_nvcc:
        print(f"✅ [CHECK] Correct nvcc found: {found_nvcc}")
    else:
        print(f"❌ [ERROR] Wrong nvcc found: {found_nvcc}")
        print(f"   Expected path containing: {CUDA_HOME}")
        print(f"   Please ensure 'mv {conda_nvcc} {conda_nvcc_bak}' was successful.")
        # 即使报错也继续，让 Jittor 尝试失败，给用户明确提示
except Exception as e:
    print(f"⚠️ [WARN] Could not verify nvcc path: {e}")

print(f"✅ Environment setup complete.")
print(f"   - CUDA_HOME: {CUDA_HOME}")
print(f"   - LD_LIBRARY_PATH includes: {CUDA_HOME}/lib64")
import time
import yaml
import argparse
import numpy as np
import jittor as jt
jt.flags.use_cuda = 1
print(f"Jittor CUDA Enabled: {jt.flags.use_cuda}")
print(f"Jittor Device Count: {jt.get_device_count()}")
from jittor import nn, init
# from jittor.optim.lr_scheduler import CosineAnnealingLR, StepLR, MultiStepLR
from jittor.dataset import DataLoader
from tqdm import tqdm

# 项目导入
# import env_setup
from event_dataset import EventDataModule
from models import Event2VecClassifier

# ============================================================================
# 配置加载
# ============================================================================

import math

# ================= 手动实现学习率调度器 =================
class CosineAnnealingLR:
    """
    手动实现的余弦退火学习率调度器
    替代 jittor.optim.lr_scheduler.CosineAnnealingLR
    """
    def __init__(self, optimizer, T_max, eta_min=0):
        self.optimizer = optimizer
        self.T_max = T_max
        self.eta_min = eta_min
        self.base_lr = optimizer.lr  # 记录初始学习率
        self.step_num = 0
    
    def step(self):
        self.step_num += 1
        # 余弦退火公式
        lr = self.eta_min + (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * self.step_num / self.T_max)) / 2
        self.optimizer.lr = lr
    
    def state_dict(self):
        return {'step_num': self.step_num, 'base_lr': self.base_lr}
    
    def load_state_dict(self, state_dict):
        self.step_num = state_dict['step_num']
        self.base_lr = state_dict['base_lr']
        # 恢复当前学习率
        lr = self.eta_min + (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * self.step_num / self.T_max)) / 2
        self.optimizer.lr = lr

# 如果需要其他调度器，可以在这里添加 StepLR 等
class StepLR:
    def __init__(self, optimizer, step_size, gamma=0.1):
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.base_lr = optimizer.lr
        self.step_num = 0
    
    def step(self):
        self.step_num += 1
        if self.step_num % self.step_size == 0:
            self.optimizer.lr *= self.gamma
    
    def state_dict(self):
        return {'step_num': self.step_num, 'base_lr': self.base_lr}
    
    def load_state_dict(self, state_dict):
        self.step_num = state_dict['step_num']
        self.base_lr = state_dict['base_lr']

# 在 CosineAnnealingLR 类下面添加：

class MultiStepLR:
    """
    手动实现的多步长学习率调度器
    """
    def __init__(self, optimizer, milestones, gamma=0.1):
        self.optimizer = optimizer
        self.milestones = sorted(milestones)  # 确保里程碑有序
        self.gamma = gamma
        self.base_lr = optimizer.lr
        self.step_num = 0
        self.current_milestone_idx = 0
    
    def step(self):
        self.step_num += 1
        # 检查是否到达下一个里程碑
        if self.current_milestone_idx < len(self.milestones):
            if self.step_num == self.milestones[self.current_milestone_idx]:
                self.optimizer.lr *= self.gamma
                self.current_milestone_idx += 1
    
    def state_dict(self):
        return {
            'step_num': self.step_num,
            'base_lr': self.base_lr,
            'current_milestone_idx': self.current_milestone_idx
        }
    
    def load_state_dict(self, state_dict):
        self.step_num = state_dict['step_num']
        self.base_lr = state_dict['base_lr']
        self.current_milestone_idx = state_dict.get('current_milestone_idx', 0)
        # 恢复当前学习率（重新计算）
        current_lr = self.base_lr
        for i in range(self.current_milestone_idx):
            current_lr *= self.gamma
        self.optimizer.lr = current_lr

def load_config(config_path):
    """加载 YAML 配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def extract_model_args(config):
    """从 Lightning CLI 格式的配置中提取模型参数"""
    # 处理 Lightning CLI 的嵌套结构
    if 'model' in config:
        if 'init_args' in config['model']:
            return config['model']['init_args']
        elif isinstance(config['model'], dict):
            # 扁平化结构
            return config['model']
    
    # 如果配置已经是扁平结构，直接返回
    return config.get('model', {})


def extract_data_args(config):
    """从配置中提取数据模块参数"""
    if 'data' in config:
        if 'init_args' in config['data']:
            return config['data']['init_args']
        elif isinstance(config['data'], dict):
            return config['data']
    return config.get('data', {})


def extract_train_args(config):
    """从配置中提取训练参数"""
    if 'train' in config:
        if 'init_args' in config['train']:
            return config['train']['init_args']
        elif isinstance(config['train'], dict):
            return config['train']
    
    # Lightning CLI 有时把 trainer 参数放在根目录
    trainer_args = {}
    if 'max_epochs' in config:
        trainer_args['max_epochs'] = config['max_epochs']
    if 'val_repeats' in config:
        trainer_args['val_repeats'] = config['val_repeats']
    
    return trainer_args


# ============================================================================
# 训练与验证循环
# ============================================================================

def train_one_epoch(model, optimizer, train_loader, epoch, max_epochs, label_smoothing=0.0):
    """执行一个训练 epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total_samples = 0
    
    # 进度条设置
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epochs}") if jt.rank == 0 else train_loader
    
    for batch_idx, batch in enumerate(pbar):
        # 1. 数据解包
        if isinstance(batch, (list, tuple)) and len(batch) == 6:
            x, y, t, p, intensity, label = batch
        elif isinstance(batch, dict):
            x = batch['x']
            y = batch['y']
            t = batch['t']
            p = batch['p']
            intensity = batch['intensity']
            label = batch['label']
        else:
            raise ValueError(f"Unsupported batch format: {type(batch)}")

        # 2. 确保数据是 Jittor 变量
        if isinstance(x, np.ndarray):
            x = jt.array(x)
            y = jt.array(y)
            t = jt.array(t)
            p = jt.array(p)
            intensity = jt.array(intensity)
            label = jt.array(label)
        
        # 组装 xytp: [B, N, 4]
        xytp = jt.stack([x, y, t, p], dim=-1)
        
        # 生成 valid_mask: [B, N]
        valid_mask = jt.ones_like(x).bool()
        
        output = model(xytp, intensity, valid_mask, label)
        
        logits = None
        aux_loss = None

        if isinstance(output, (tuple, list)) and len(output) >= 2:
            item0, item1 = output[0], output[1]
            
            # 智能判断：形状为 [B, C] 的是 Logits
            if len(item0.shape) == 2 and item0.shape[1] > 1:
                logits = item0
                # 第二个元素可能是 loss (scalar/[B]) 或 target ([B] int)
                # 我们不再信任它作为 loss，而是自己算！
                # 但如果它是 target，我们可以用来做辅助检查，不过这里直接用 label 参数
            elif len(item1.shape) == 2 and item1.shape[1] > 1:
                logits = item1
            
            # 如果都没匹配到，假设第一个是 logits (以防 shape 推断失败，但这很危险)
            if logits is None:
                logits = item0 
                
        elif isinstance(output, jt.Var):
            logits = output
        else:
            raise ValueError("Model output format not recognized")

        # --- 核心修复：自己计算 Loss，绝不依赖模型返回的 loss ---
        # 确保 label 是一维整数
        target_for_loss = label.reshape(-1)
        if len(target_for_loss.shape) > 1: # 如果是 one-hot
            target_for_loss = target_for_loss.argmax(dim=1)
        if target_for_loss.dtype != jt.int32 and target_for_loss.dtype != jt.int64:
            target_for_loss = target_for_loss.int32()
            
        # 计算交叉熵 Loss
        loss = jt.nn.cross_entropy_loss(logits, target_for_loss)
        
        # 如果需要 label_smoothing，可以在这里应用，或者直接上面的函数支持的话
        # loss = jt.nn.cross_entropy_loss(logits, target_for_loss, label_smoothing=label_smoothing)

        # 5. 反向传播
        if optimizer is not None:
            optimizer.step(loss)
        
                # --- 6. 统计准确率 (修复版) ---
        
        # A. 获取预测索引
        # jt.argmax 可能返回 (values, indices) 元组，也可能直接返回 indices
        res = logits.argmax(dim=1)
        if isinstance(res, tuple):
            # 取第二个元素作为索引 (indices)
            pred_labels = res[1]
        else:
            pred_labels = res
        
        # B. 准备 Target (确保是一维整数)
        target_for_loss = label.reshape(-1)
        # 如果 target 是 one-hot [B, C]，转为索引
        if len(target_for_loss.shape) > 1 and target_for_loss.shape[1] > 1:
            target_for_loss = target_for_loss.argmax(dim=1)
        # 强制转为 int32
        if target_for_loss.dtype != jt.int32 and target_for_loss.dtype != jt.int64:
            target_for_loss = target_for_loss.int32()
            
        # C. 对齐预测值的类型
        if pred_labels.dtype != target_for_loss.dtype:
            pred_labels = pred_labels.int32()
            
        # D. 计算正确数量
        # 此时 pred_labels 和 target_for_loss 都应该是 1D Tensor
        correct_batch = (pred_labels == target_for_loss).sum().item()
        
        correct += correct_batch
        total_samples += label.shape[0]
        
        # --- 结束统计 ---
        # 累加 Loss (现在是我们自己算的，绝对正确)
        total_loss += loss.item() * label.shape[0]
        # 更新进度条
        if jt.rank == 0 and isinstance(pbar, tqdm):
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    avg_loss = total_loss / max(total_samples, 1)
    accuracy = correct / max(total_samples, 1)
    
    return avg_loss, accuracy

@jt.no_grad()
# def validate(model, val_loader, epoch=None, max_epochs=None):
#     """执行验证"""
#     model.eval()
#     total_loss = 0.0
#     correct = 0
#     total_samples = 0
    
#     desc = f"Validating" if epoch is None else f"Epoch {epoch+1}/{max_epochs} Val"
#     pbar = tqdm(val_loader, desc=desc) if jt.rank == 0 else val_loader
    
#     for batch in pbar:
#         if isinstance(batch, (list, tuple)) and len(batch) == 6:
#             x, y, t, p, intensity, label = batch
#         elif isinstance(batch, dict):
#             x = batch['x']
#             y = batch['y']
#             t = batch['t']
#             p = batch['p']
#             intensity = batch['intensity']
#             label = batch['label']
#         else:
#             raise ValueError(f"Unsupported batch format: {type(batch)}")
        
#         if isinstance(x, np.ndarray):
#             x = jt.array(x)
#             y = jt.array(y)
#             t = jt.array(t)
#             p = jt.array(p)
#             intensity = jt.array(intensity)
#             label = jt.array(label)
        
#         xytp = jt.stack([x, y, t, p], dim=-1)
#         # valid_mask = jt.ones_like(x, dtype='bool')
#         valid_mask = jt.ones_like(x).bool()

#         output = model(xytp, intensity, valid_mask, label)
        
#         if isinstance(output, dict):
#             loss = output.get('loss', output.get('total_loss', 0))
#             preds = output.get('preds', None)
#         elif isinstance(output, tuple):
#             # 【新增分支】如果输出是元组，通常第一个元素是 loss
#             loss = output[0]
#             # 如果元组第二个元素是预测值，也可以在这里解包，防止后面 preds 为 None 导致不计算准确率
#             if len(output) > 1:
#                 preds = output[1]
#             else:
#                 preds = None
#         else:
#             # 如果既不是字典也不是元组，那就是直接的 Tensor
#             loss = output
#             preds = None
        
#         if preds is not None:
#             pred_labels = preds.argmax(dim=1) if preds.dim() > 1 else preds
#             correct += (pred_labels == label).sum().item()
        
#         total_samples += label.shape[0]
#         # total_loss += loss.item() * label.shape[0]
#         if loss.numel() > 1:
#             batch_loss_scalar = loss.sum()
#         else:
#             batch_loss_scalar = loss
        
#         # 1. 累加总 loss (使用标量)
#         total_loss += batch_loss_scalar.item()

#         # 2. 更新进度条显示 (必须使用标量，不能用原始的 loss)
#         if jt.rank == 0 and isinstance(pbar, tqdm):
#             pbar.set_postfix({'loss': f"{batch_loss_scalar.item():.4f}"})  

#     # 在 validate 函数循环内添加
#     # if batch_idx == 0: # 只打印第一个 batch
#     # print(f"\n[DEBUG] Label shape: {label.shape}, content: {label.numpy()}")
#     # print(f"[DEBUG] Preds shape: {preds.shape}, argmax: {pred_labels.numpy()}")

#     # # 如果 loss 也是向量，打印前几个元素也要转 numpy
#     # if loss.numel() > 1:
#     #     print(f"[DEBUG] Loss raw value (first 5): {loss.numpy().flatten()[:5]}")
#     # else:
#     #     print(f"[DEBUG] Loss raw value: {loss.item()}")

#     # print(f"[DEBUG] Match result: {(pred_labels == label).numpy()}")
    
    
#     avg_loss = total_loss / max(total_samples, 1)
#     accuracy = correct / max(total_samples, 1)
    
#     return avg_loss, accuracy

def validate(model, val_loader, epoch, max_epochs):
    model.eval() # 设置为评估模式
    total_loss = 0.0
    correct = 0
    total_samples = 0
    
    # 进度条
    pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{max_epochs} Val") if jt.rank == 0 else val_loader
    
    with jt.no_grad(): # 【重要】验证时必须关闭梯度计算，节省显存并加速
        for batch_idx, batch in enumerate(pbar):
            # 1. 数据解包 (和 train 一样)
            if isinstance(batch, (list, tuple)) and len(batch) == 6:
                x, y, t, p, intensity, label = batch
            elif isinstance(batch, dict):
                x = batch['x']; y = batch['y']; t = batch['t']
                p = batch['p']; intensity = batch['intensity']; label = batch['label']
            else:
                continue # 或者报错

            # 转 Jittor
            if isinstance(x, np.ndarray):
                x = jt.array(x); y = jt.array(y); t = jt.array(t)
                p = jt.array(p); intensity = jt.array(intensity); label = jt.array(label)
            
            xytp = jt.stack([x, y, t, p], dim=-1)
            valid_mask = jt.ones_like(x).bool()
            
            # 2. 前向传播
            output = model(xytp, intensity, valid_mask, label)
            
            # 3. 【核心修复】提取 Logits (忽略模型返回的其他东西)
            logits = None
            if isinstance(output, (tuple, list)) and len(output) >= 2:
                item0, item1 = output[0], output[1]
                # 找形状为 [B, C] 的那个
                if len(item0.shape) == 2 and item0.shape[1] > 1:
                    logits = item0
                elif len(item1.shape) == 2 and item1.shape[1] > 1:
                    logits = item1
                else:
                    logits = item0 # 兜底
            elif isinstance(output, jt.Var):
                logits = output
            
            if logits is None:
                continue

            # 4. 【核心修复】手动计算 Loss (交叉熵)
            target_for_loss = label.reshape(-1)
            if len(target_for_loss.shape) > 1 and target_for_loss.shape[1] > 1:
                target_for_loss = target_for_loss.argmax(dim=1)
            if target_for_loss.dtype != jt.int32 and target_for_loss.dtype != jt.int64:
                target_for_loss = target_for_loss.int32()
            
            # 计算 Loss
            loss = jt.nn.cross_entropy_loss(logits, target_for_loss)
            
            # 5. 【核心修复】手动计算 Accuracy
            res = logits.argmax(dim=1)
            if isinstance(res, tuple):
                pred_labels = res[1]
            else:
                pred_labels = res
            
            if pred_labels.dtype != target_for_loss.dtype:
                pred_labels = pred_labels.int32()
                
            correct_batch = (pred_labels == target_for_loss).sum().item()
            
            # 累加
            total_loss += loss.item() * label.shape[0]
            correct += correct_batch
            total_samples += label.shape[0]
            
            # 进度条显示
            if jt.rank == 0 and isinstance(pbar, tqdm):
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = correct / max(total_samples, 1)
    return avg_loss, accuracy
# ============================================================================
# 优化器与学习率调度器
# ============================================================================

def create_optimizer(model, optimizer_name, lr, weight_decay):
    """创建优化器"""
    optimizer_name = optimizer_name.lower()
    
    if optimizer_name == 'adamw':
        return nn.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'adam':
        return nn.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'sgd':
        return nn.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    else:
        print(f"Warning: Unknown optimizer '{optimizer_name}', using AdamW")
        return nn.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def create_scheduler(optimizer, scheduler_name, max_epochs, min_lr=0.0, warmup_epochs=0):
    """创建学习率调度器"""
    if scheduler_name == 'CosineAnnealingLR' or scheduler_name == 'cosine':
        return CosineAnnealingLR(optimizer, T_max=max_epochs - warmup_epochs, eta_min=min_lr)
    elif scheduler_name == 'StepLR' or scheduler_name == 'step':
        return StepLR(optimizer, step_size=10, gamma=0.1)
    elif scheduler_name == 'MultiStepLR' or scheduler_name == 'multistep':
        return MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.1)
    elif scheduler_name == 'None' or scheduler_name == 'none':
        return None
    else:
        print(f"Warning: Unknown scheduler '{scheduler_name}', using CosineAnnealingLR")
        return CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=min_lr)


# ============================================================================
# 主函数
# ============================================================================

def main():
    # ------------------- 命令行参数 -------------------
    parser = argparse.ArgumentParser(description="Event2Vec Training - Native Jittor")
    parser.add_argument("--config", type=str, default="config/asl_dvs.yaml", help="配置文件路径")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--resume", type=str, default=None, help="检查点路径")
    parser.add_argument("--test_only", action="store_true", help="仅测试")
    parser.add_argument("--compile", action="store_true", help="启用 Jittor 编译加速")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()
    
    # ------------------- 环境设置 -------------------
    # jt.set_device(args.gpu)
    
    # 通过环境变量设置 GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    jt.set_seed(args.seed)
    
    # 设置 Triton 环境变量 (如果原项目需要)
    os.environ['TRITON_PRINT_AUTOTUNING'] = '0'
    
    if jt.rank == 0:
        print("=" * 60)
        print("Event2Vec Training - Native Jittor Version")
        print("=" * 60)
        print(f"GPU: {jt.get_device_name(args.gpu) if hasattr(jt, 'get_device_name') else f'ID {args.gpu}'}")
        print(f"Seed: {args.seed}")
        print(f"Config: {args.config}")
        print("=" * 60)
    
    # ------------------- 加载配置 -------------------
    config = load_config(args.config)
    
    model_args = extract_model_args(config)
    data_args = extract_data_args(config)
    train_args = extract_train_args(config)
    
    if jt.rank == 0:
        print(f"\n模型参数: {len(model_args)} 项")
        print(f"数据参数: {len(data_args)} 项")
        print(f"训练参数: {len(train_args)} 项")
    
    # ------------------- 数据准备 -------------------
    if jt.rank == 0:
        print("\n[1/4] 准备数据...")
    
    # 实例化数据模块
    datamodule = EventDataModule(**data_args)
    datamodule.setup()
    
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()
    
    if jt.rank == 0:
        print(f"  训练集大小: {len(datamodule.train_dataset) if hasattr(datamodule, 'train_dataset') else 'N/A'}")
        print(f"  验证集大小: {len(datamodule.val_dataset) if hasattr(datamodule, 'val_dataset') else 'N/A'}")
        print(f"  Batch Size: {data_args.get('batch_size', 32)}")
    
    # ------------------- 模型初始化 -------------------
    if jt.rank == 0:
        print("\n[2/4] 初始化模型...")
    
    # 从配置中提取关键参数
    batch_size = data_args.get('batch_size', 32)
    max_epochs = train_args.get('max_epochs', config.get('max_epochs', 16))
    
    # 构建模型参数字典
    model_init_args = {
        'P': model_args.get('P', 128),
        'H': model_args.get('H', 128),
        'W': model_args.get('W', 128),
        'h': model_args.get('h', 8),
        'w': model_args.get('w', 8),
        'd_model': model_args.get('d_model', 256),
        'd_feedforward': model_args.get('d_feedforward', 512),
        'nheads': model_args.get('nheads', 4),
        'n_layers': model_args.get('n_layers', 4),
        'n_classes': model_args.get('n_classes', 24),
        'activation': model_args.get('activation', 'gelu'),
        'mask_ratio': model_args.get('mask_ratio', 0.0),
        'p_token_mix': model_args.get('p_token_mix', 0.0),
        'p_intensity_drop': model_args.get('p_intensity_drop', 0.0),
        'drop_path': model_args.get('drop_path', 0.0),
        'pool_every_layer': model_args.get('pool_every_layer', 1),
        'train_transform_args': model_args.get('train_transform_args', ''),
        'train_transform_policy': model_args.get('train_transform_policy', 'none'),
        'test_transform_args': model_args.get('test_transform_args', ''),
        'compile': args.compile,
        'lr': model_args.get('lr', 1e-3),
        'min_lr': model_args.get('min_lr', 0.0),
        'batch_size': batch_size,
        'warmup_epochs': model_args.get('warmup_epochs', 0),
        'optimizer': model_args.get('optimizer', 'adamw'),
        'lrs': model_args.get('lrs', 'CosineAnnealingLR'),
        'wd': model_args.get('wd', 0.0),
        'label_smoothing': model_args.get('label_smoothing', 0.0),
        'load': model_args.get('load', None),
        'max_epochs': max_epochs,
        'val_repeats': model_args.get('val_repeats', 1),
        'test_repeats': model_args.get('test_repeats', 1),
        'n_unique_samples': model_args.get('n_unique_samples', None)
    }
    
    # 移除 None 值
    model_init_args = {k: v for k, v in model_init_args.items() if v is not None}
    
    model = Event2VecClassifier(**model_init_args)
    
    if jt.rank == 0:
        print(f"  模型已创建: {model.__class__.__name__}")
        # 打印参数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  总参数量: {total_params:,}")
    
    # ------------------- 优化器与调度器 -------------------
    if jt.rank == 0:
        print("\n[3/4] 创建优化器...")
    
    lr = model_args.get('lr', 1e-3)
    optimizer_name = model_args.get('optimizer', 'adamw')
    wd = model_args.get('wd', 0.0)
    scheduler_name = model_args.get('lrs', 'CosineAnnealingLR')
    min_lr = model_args.get('min_lr', 0.0)
    warmup_epochs = model_args.get('warmup_epochs', 0)
    
    optimizer = create_optimizer(model, optimizer_name, lr, wd)
    scheduler = create_scheduler(optimizer, scheduler_name, max_epochs, min_lr, warmup_epochs)
    
    if jt.rank == 0:
        print(f"  优化器: {optimizer_name}")
        print(f"  学习率: {lr}")
        print(f"  调度器: {scheduler_name}")
    
    # ------------------- 断点续训 -------------------
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        if jt.rank == 0:
            print(f"\n[加载检查点] {args.resume}")
        
        checkpoint = jt.load(args.resume)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if scheduler and 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        
        if jt.rank == 0:
            print(f"  恢复到 Epoch {start_epoch}")
    
    # ------------------- 训练循环 -------------------
    if jt.rank == 0:
        print("\n[4/4] 开始训练...")
        print("=" * 60)
    
    save_dir = "./checkpoints"
    os.makedirs(save_dir, exist_ok=True)
    
    best_val_acc = 0.0
    best_val_loss = float('inf')
    
    for epoch in range(start_epoch, max_epochs):
        t_epoch_start = time.time()
        
        # 训练
        train_loss, train_acc = train_one_epoch(
            model, optimizer, train_loader, 
            epoch, max_epochs,
            label_smoothing=model_args.get('label_smoothing', 0.0)
        )
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, epoch, max_epochs)
        
        t_epoch_end = time.time()
        
        if jt.rank == 0:
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{max_epochs} | 耗时: {t_epoch_end - t_epoch_start:.1f}s")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            print(f"{'='*60}")
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_ckpt_path = os.path.join(save_dir, "best_model.pkl")
                jt.save({
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler else None,
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'config': config
                }, best_ckpt_path)
                print(f"  ★ 新最佳模型已保存: {best_ckpt_path} (Val Acc: {val_acc:.4f})")
            
            # 定期保存检查点
            if (epoch + 1) % 10 == 0 or epoch == max_epochs - 1:
                ckpt_path = os.path.join(save_dir, f"checkpoint_epoch{epoch+1}.pkl")
                jt.save({
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler else None,
                    'val_acc': val_acc,
                    'val_loss': val_loss
                }, ckpt_path)
                print(f"  检查点已保存: {ckpt_path}")
        
        # 学习率调度
        if scheduler:
            scheduler.step()
    
    if jt.rank == 0:
        print("\n" + "=" * 60)
        print("训练完成!")
        print(f"最佳验证准确率: {best_val_acc:.4f}")
        print(f"最佳验证损失: {best_val_loss:.4f}")
        print("=" * 60)


if __name__ == "__main__":
    main()