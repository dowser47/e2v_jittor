# model_zoo/jittor_utils.py
"""
Jittor 兼容的工具函数
替代 timm 等 PyTorch 专属库的功能
"""

import jittor as jt
from jittor import nn


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    
    Jittor 版本，替代 timm.layers.drop.DropPath
    
    参考: https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/drop.py
    """
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def execute(self, x):
        """
        前向传播
        :param x: 输入张量 [B, ...]
        :return: 经过 DropPath 处理的张量
        """
        if self.drop_prob == 0. or not self.is_training():
            return x
        
        keep_prob = 1 - self.drop_prob
        
        # 生成随机 mask [B, 1, 1, ...]
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = jt.random.uniform(shape, dtype=x.dtype)
        random_tensor = random_tensor + keep_prob
        binary_tensor = jt.floor(random_tensor)
        
        # 缩放输出
        if self.scale_by_keep:
            output = x * binary_tensor / keep_prob
        else:
            output = x * binary_tensor
        
        return output

    def extra_repr(self):
        return f'drop_prob={self.drop_prob:.3f}, scale_by_keep={self.scale_by_keep}'


def make_divisible(v, divisor=8, min_value=None):
    """
    确保通道数能被 divisor 整除
    替代 timm.layers.helpers.make_divisible
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def trunc_normal_(tensor, mean=0., std=1.):
    """
    截断正态分布初始化
    替代 timm.layers.weight_init.trunc_normal_
    """
    # Jittor 的 init 模块可能没有直接的 trunc_normal
    # 这里用正态分布近似，或者手动实现截断
    tensor[:] = jt.init.gauss_(tensor, mean=mean, std=std)
    # 简单截断
    lower = mean - 2 * std
    upper = mean + 2 * std
    tensor[:] = jt.clamp(tensor, lower, upper)
    return tensor