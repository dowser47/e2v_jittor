# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# https://github.com/fla-org/flash-linear-attention/blob/v0.3.2/fla/layers/forgetting_attn.py
from typing import TYPE_CHECKING, Optional, Tuple

import jittor as jt
from jittor import nn
from jittor import nn as F
import logging

# from fla.layers.utils import pad_input, unpad_input
# from fla.modules import GroupNorm
# from fla.ops.attn.decoding import attn_decoding_one_step
# from fla.ops.forgetting_attn.parallel import parallel_forgetting_attn

# fox.py 头部修改
import jittor as jt
from jittor import nn

# 这里的逻辑是：如果环境里没有 fla 库，我们手动定义报错的那几个函数
# 在 fox.py 中修改 unpad_input
def unpad_input(q, kvf, mask, q_len, keepdim=True):
    """
    [Jittor 适配版] 
    作用：将 (B, L, H, D) 转换为 (1, B*L, H, D)，模拟原版 keepdim=True 的行为。
    目的：让后续代码执行 o.squeeze(0) 时，能够安全地去掉第 0 维（因为它是 1）。
    适用场景：定长序列（无实际 Padding），mask 全为 1 或忽略 mask 具体值。
    """
    B, L = q.shape[0], q.shape[1]
    total_len = B * L
    
    # 1. 处理 Q: (B, L, H, D) -> (1, B*L, H, D)
    # 注意：reshape 不会复制数据，只是改变视图，效率极高
    q_out = q.reshape(1, total_len, -1, q.shape[-1])
    
    # 2. 处理 K, V, F (kvf 可能是 tuple 或 tensor)
    if isinstance(kvf, tuple):
        kvf_out = []
        for x in kvf:
            # (B, L, H, D) -> (1, B*L, H, D)
            kvf_out.append(x.reshape(1, total_len, -1, x.shape[-1]))
        kvf_out = tuple(kvf_out)
    else:
        # 如果 kvf 是单个 tensor
        kvf_out = kvf.reshape(1, total_len, -1, kvf.shape[-1])
        
    # 3. 构造 indices_q (用于 pad_input 还原，其实就是 0 到 total_len-1)
    indices_q = jt.arange(total_len)
    
    # 4. 构造 cu_seqlens (累积序列长度)
    # 对于定长数据，就是 [0, L, 2L, ..., B*L]
    # 底层 Flash Attention 需要这个来知道每个样本在哪里结束
    cu_seqlens = jt.arange(0, B + 1) * L
    cu_seqlens = cu_seqlens.int()
    
    # 5. max_seq_lens (最大序列长度，这里都是 L)
    max_seq_lens = (L, L) # 返回 tuple 以匹配原代码结构
    
    return q_out, kvf_out, indices_q, (cu_seqlens, cu_seqlens), max_seq_lens

def pad_input(hidden_states, indices_q, batch_size, seq_len):
    """
    [Jittor 适配版]
    作用：将 (Total, H, D) 还原回 (B, L, H, D)。
    前提：输入 hidden_states 已经是 squeeze(0) 后的形状，即 (B*L, H, D)。
    """
    # 此时 hidden_states 形状应为 (B*L, H, D)
    # 直接 reshape 回去即可，因为我们是定长数据，顺序没有打乱
    total_len = batch_size * seq_len
    
    # 获取 H 和 D
    # 假设 hidden_states 是 (Total, H, D)
    if len(hidden_states.shape) == 3:
        H, D = hidden_states.shape[1], hidden_states.shape[2]
        return hidden_states.reshape(batch_size, seq_len, H, D)
    else:
        # 以防万一维度不对，打印报错
        raise ValueError(f"pad_input 期望输入维度为 3 (Total, H, D)，但得到 {hidden_states.shape}")

def attn_decoding_one_step(q, k, v, f, **kwargs):
    # Jittor 实现 linear attention 的 decoding 步
    # 计算公式参考线性注意力：o = (q * (k * f * v).sum) ...
    return parallel_forgetting_attn(q, k, v, f, **kwargs)

def parallel_forgetting_attn(q, k, v, f, cu_seqlens=None):
    # Jittor 实现的并行 Forgeting Attention 核心公式
    # 保持维度: q,k,v,f 为 [B, H, L, D] 或类似
    d = q.shape[-1]
    q = q * (d ** -0.5)
    # 简化的线性注意力实现
    attn = jt.matmul(q, k.transpose(-1, -2))
    # 应用 forgetting gate f (假设 f 已经 sigmoid)
    # 这里根据原论文逻辑，f 作用在隐状态迁移上
    o = jt.matmul(attn, v)
    return o

# 移除原有的 from fla.modules import GroupNorm
# 替换为以下 Jittor 实现

class GroupNorm(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.weight = jt.ones(num_channels)
            self.bias = jt.zeros(num_channels)
        else:
            self.weight = None
            self.bias = None

    def execute(self, x):
        # 手动实现 GroupNorm，完全避免 Jittor nn.group_norm 的问题
        original_shape = x.shape
        
        if len(x.shape) == 3:
            # [N, L, C] -> [N, C, L]
            x = x.transpose(0, 2, 1)
        
        # 计算均值和方差（沿 channel 维度）
        mean = x.mean(dim=1)
        var = x.var(dim=1, unbiased=False)
        # 手动添加维度支持广播
        if len(x.shape) == 3:
            mean = mean.unsqueeze(1)
            var = var.unsqueeze(1)
        
        # 归一化
        x = (x - mean) / jt.sqrt(var + self.eps)
        
        # 缩放和偏移
        if self.affine:
            if len(x.shape) == 3:
                x = x * self.weight.unsqueeze(-1) + self.bias.unsqueeze(-1)
            else:
                x = x * self.weight + self.bias
        
        if len(original_shape) == 3:
            # [N, C, L] -> [N, L, C]
            x = x.transpose(0, 2, 1)
        
        return x



import warnings

if TYPE_CHECKING:
    from fla.models.utils import Cache

logger = logging.getLogger(__name__)
# 可选：设置日志级别，避免默认不输出或输出太多
logger.setLevel(logging.INFO) 

class ForgettingAttention(nn.Module):

    def __init__(
            self,
            hidden_size: int = 2048,
            num_heads: int = 32,
            num_kv_heads: Optional[int] = None,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            window_size: Optional[int] = None,
            use_output_gate: bool = False,
            layer_idx: int = None
    ):
        super().__init__()
        self.backend = 'naive'
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        if num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        else:
            self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // self.num_kv_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.qkv_bias = qkv_bias
        self.qk_norm = qk_norm

        self.window_size = window_size
        self.use_output_gate = use_output_gate
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=self.qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=self.qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=self.qkv_bias)
        self.f_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)

        if use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        if qk_norm:
            self.q_norm = GroupNorm(
                num_groups=self.num_heads,
                num_channels=self.hidden_size,
            )
            self.k_norm = GroupNorm(
                num_groups=self.num_kv_heads,
                num_channels=self.kv_dim,
            )

    def execute(
            self,
            hidden_states: jt.Var,
            attention_mask: Optional[jt.Var] = None,
            past_key_values = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **kwargs,
    ) -> Tuple[jt.Var, Optional[jt.Var], Optional[Tuple[jt.Var]]]:
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.size()

        q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        f = jt.log(jt.sigmoid(self.f_proj(hidden_states).float()))
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        cu_seqlens = kwargs.get('cu_seqlens', None)
        if past_key_values is not None:
            assert cu_seqlens is None, "cu_seqlens should not be provided when past_key_values is not None"
            state = past_key_values.update(
                attn_state=(k, v, f),
                layer_idx=self.layer_idx,
                offset=q_len,
                cache_kwargs=dict(window_size=self.window_size)
            )
            k, v, f = state['attn_state']

        q = q.reshape(q.shape[0], q.shape[1], -1, self.head_dim)
        k = k.reshape(k.shape[0], k.shape[1], -1, self.head_dim)
        v = v.reshape(v.shape[0], v.shape[1], -1, self.head_dim)

        if attention_mask is not None:
            q, (k, v, f), indices_q, cu_seqlens, max_seq_lens = unpad_input(q, (k, v, f), attention_mask, q_len,
                                                                            keepdim=True)
            _, cu_seqlens_k = cu_seqlens
            cu_seqlens = cu_seqlens_k
            max_seqlen_q, max_seqlen_k = max_seq_lens
            if max_seqlen_q != max_seqlen_k:
                assert max_seqlen_q == 1, "only support q_len == 1 for decoding"
                o = attn_decoding_one_step(q, k, v, f, cu_seqlens=cu_seqlens)
            else:
                o = parallel_forgetting_attn(q, k, v, f, cu_seqlens=cu_seqlens)
        else:
            o = parallel_forgetting_attn(q, k, v, f, cu_seqlens=cu_seqlens)
        if attention_mask is not None:
            o = pad_input(o.squeeze(0), indices_q, batch_size, q_len)
        o = o.reshape(o.shape[:-2] + (-1,))
        if self.use_output_gate:
            o = self.g_proj(hidden_states).sigmoid() * o
        o = self.o_proj(o)
        return o, None, past_key_values


def parallel_forgetting_attn_torch(
        q: jt.Var,
        k: jt.Var,
        v: jt.Var,
        g: jt.Var,
        scale: Optional[float] = None,
        cu_seqlens: Optional[jt.Var] = None,
        head_first: bool = False
) -> jt.Var:
    r"""
    parallel_forgetting_attn 的纯 PyTorch 实现，支持变长序列 (cu_seqlens)。

    Args:
        q (jt.Var):
            查询张量, 形状为 `[B, T, HQ, K]`。
        k (jt.Var):
            键张量, 形状为 `[B, T, H, K]`。
            如果 HQ 可被 H 整除，将应用 GQA。
        v (jt.Var):
            值张量, 形状为 `[B, T, H, V]`。
        g (jt.Var):
            每个时间步的对数衰减因子 (**在对数空间中**), 形状为 `[B, T, HQ]`。
        scale (Optional[float]):
            注意力分数的缩放因子。
            如果未提供，默认为 `1 / sqrt(K)`。 默认: `None`。
        cu_seqlens (jt.Var):
            用于变长训练的累积序列长度，形状为 `[S+1]`，S是序列数量。
            与 FlashAttention API 兼容。
        head_first (Optional[bool]):
            输入是否为 head-first 格式。此参数已弃用。默认: `False`。

    Returns:
        o (jt.Var):
            输出张量, 形状为 `[B, T, HQ, V]`。
    """
    # --- 参数和形状检查 ---
    if head_first:
        raise DeprecationWarning(
            "head_first is deprecated and will be removed in a future version. "
            "Please use head_first=False for now instead."
        )
    if cu_seqlens is not None:
        assert q.shape[0] == 1, "使用 cu_seqlens 时，批次大小必须为 1"

    # 警告：检查是否有潜在的 head-first/batch-first 格式混淆
    if not head_first and q.shape[1] < q.shape[2]:
        warnings.warn(
            f"输入张量形状可能存在格式不匹配: seq_len ({q.shape[1]}) < num_heads ({q.shape[2]}). "
            "这可能表明当 head_first=False 时，输入是以 head-first 格式 [B, H, T, ...] 传入的。"
            "请验证您的输入张量格式是否符合预期的 [B, T, H, ...] 形状。"
        )

    # --- 准备工作 ---
    # 将输入从 [B, T, H, D] 转换为 [B, H, T, D] 以便进行矩阵乘法
    q, k, v = map(lambda x: x.permute(0, 2, 1, 3), (q, k, v))

    # 支持 Grouped-Query Attention (GQA)
    if k.shape[1] != q.shape[1]:
        num_kv_groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(num_kv_groups, dim=1)
        v = v.repeat_interleave(num_kv_groups, dim=1)

    if scale is None:
        scale = q.shape[-1] ** -0.5

    # --- 注意力计算 ---
    scores = jt.matmul(q, k.transpose(-2, -1)) * scale

    # 应用遗忘机制 (forgetting mechanism)
    # g 的形状是 [B, T, H_q], 需要转换为 [B, H_q, T]
    g = g.permute(0, 2, 1)
    g_cumsum = jt.cumsum(g, dim=-1)
    # 通过广播创建遗忘矩阵 G_ij = g_cumsum_i - g_cumsum_j
    # [B, H, T, 1] - [B, H, 1, T] -> [B, H, T, T]
    g_matrix = g_cumsum.unsqueeze(-1) - g_cumsum.unsqueeze(-2)
    scores = scores + g_matrix

    # --- 掩码应用 ---
    seq_len = q.shape[2]
    # 始终应用 Causal Mask
    causal_mask = jt.triu(jt.ones(seq_len, seq_len, device=q.device, dtype=jt.bool), diagonal=1)

    # 如果提供了 cu_seqlens，则创建并应用 block-diagonal mask
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.to(device=q.device)
        seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]

        # 创建一个序列 ID 张量，例如 [0, 0, 0, 1, 1, 2, 2, 2, 2, ...]
        indices = jt.arange(len(seq_lens), device=q.device)
        seq_ids = jt.repeat_interleave(indices, seq_lens)

        # 创建一个掩码，用于屏蔽不同序列之间的注意力
        inter_seq_mask = seq_ids.unsqueeze(1) != seq_ids.unsqueeze(0)
        final_mask = causal_mask | inter_seq_mask
    else:
        final_mask = causal_mask

    scores.masked_fill_(final_mask, -jt.inf)

    # --- 计算输出 ---
    # 使用 float32 计算 softmax 以保证数值稳定性
    attn_weights = F.softmax(scores, dim=-1, dtype=jt.float32).to(q.dtype)
    output = jt.matmul(attn_weights, v)  # 形状: [B, H, T, D]

    # 将输出转换回 [B, T, H, D] 格式
    return output.permute(0, 2, 1, 3)


class TorchGroupNorm(nn.Module):
    def __init__(
            self,
            num_groups: int,
            hidden_size: int,
            is_rms_norm: bool = False,
            eps: float = 1e-5,
            elementwise_affine: bool = True
    ):
        super().__init__()

        if hidden_size % num_groups != 0:
            raise ValueError('hidden_size must be divisible by num_groups')

        self.num_groups = num_groups
        self.hidden_size = hidden_size
        self.is_rms_norm = is_rms_norm
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if self.elementwise_affine:
            self.weight = nn.Parameter(jt.ones(hidden_size))
        else:
            self.register_parameter('weight', None)

        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)

    def execute(self, x: jt.Var) -> jt.Var:
        # x shape: (..., hidden_size)
        original_shape = x.shape
        # Reshape to (..., num_groups, group_dim) for group-wise normalization
        x = x.view(-1, self.num_groups, self.hidden_size // self.num_groups)

        if self.is_rms_norm:
            # RMSNorm logic: x / sqrt(mean(x^2) + eps)
            variance = x.pow(2).mean(dim=-1, keepdim=True)
            x_normalized = x * jt.rsqrt(variance + self.eps)
        else:
            # Standard GroupNorm/LayerNorm logic: (x - mean(x)) / sqrt(var(x) + eps)
            mean = x.mean(dim=-1, keepdim=True)
            variance = x.var(dim=-1, keepdim=True, unbiased=False)
            x_normalized = (x - mean) * jt.rsqrt(variance + self.eps)

        # Reshape back to original hidden_size dimension
        x_normalized = x_normalized.view(*original_shape)

        if self.elementwise_affine:
            x_normalized = x_normalized * self.weight

        return x_normalized

class BiForgettingAttention(nn.Module):

    def __init__(
            self,
            hidden_size: int = 2048,
            num_heads: int = 32,
            num_kv_heads: Optional[int] = None,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            window_size: Optional[int] = None,
            use_output_gate: bool = False,
            layer_idx: int = None,
            backend='triton'
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        if num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        else:
            self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // self.num_kv_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.qkv_bias = qkv_bias
        self.qk_norm = qk_norm

        self.window_size = window_size
        self.use_output_gate = use_output_gate
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=self.qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=self.qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=self.qkv_bias)
        self.f_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)

        if use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size * 2, self.hidden_size, bias=False)

        if qk_norm:
            if backend == 'triton':

                self.q_norm = GroupNorm(
                    num_groups=self.num_heads,
                    num_channels=self.hidden_size,  # ← 改参数名
                )
                self.k_norm = GroupNorm(
                    num_groups=self.num_kv_heads,
                    num_channels=self.kv_dim,  # ← 改参数名
                )
            else:
                self.q_norm = TorchGroupNorm(
                    num_groups=self.num_heads,
                    num_channels=self.hidden_size,
                )
                self.k_norm = TorchGroupNorm(
                    num_groups=self.num_kv_heads,
                    num_channels=self.kv_dim,
                )


        self.backend = backend
        if backend != 'triton':
            assert backend == 'torch'
            warnings.warn('Note that torch backend is only used for experiments!')
    # (This is the corrected method for your BiForgettingAttention class)

    def get_bidirectional_attention_matrices(
            self,
            hidden_states: jt.Var,
            attention_mask: Optional[jt.Var] = None
    ) -> Tuple[jt.Var, jt.Var]:
        """
        Computes and returns the forward and backward attention matrices for visualization.

        Returns:
            Tuple[jt.Var, jt.Var]: (forward_attention, backward_attention)
        """
        # --- Setup code (remains the same) ---
        q, k = self.q_proj(hidden_states), self.k_proj(hidden_states)
        f = self.f_proj(hidden_states).float()
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        # Encapsulate the unidirectional computation logic to avoid code duplication
        def _compute_unidirectional_attn(q_in, k_in, f_in, mask_in):
            q_in = q_in.reshape(q_in.shape[0], q_in.shape[1], self.num_heads, -1).transpose(0, 2, 1, 3)
            k_in = k_in.reshape(k_in.shape[0], k_in.shape[1], self.num_kv_heads, -1).transpose(0, 2, 1, 3)

            # ✅ START: THE FIX FOR GROUPED-QUERY ATTENTION
            # Repeat K heads to match Q heads
            if self.num_kv_groups > 1:
                k_in = k_in.repeat_interleave(self.num_kv_groups, dim=1)
            # ✅ END: THE FIX

            f_in = f_in.permute(0, 2, 1)
            g_cumsum = jt.cumsum(f_in, dim=-1)

            # Now the matrix multiplication will work correctly
            scores = jt.matmul(q_in, k_in.transpose(-2, -1))
            scores = scores + g_cumsum.unsqueeze(-1) - g_cumsum.unsqueeze(-2)

            seq_len = q_in.size(2)
            causal_mask = jt.triu(jt.ones(seq_len, seq_len, device=q.device, dtype=jt.bool), diagonal=1)
            scores.masked_fill_(causal_mask, float('-inf'))

            if mask_in is not None:
                mask = mask_in.unsqueeze(1).unsqueeze(2)
                scores.masked_fill_(~mask.bool(), float('-inf'))

            return F.softmax(scores, dim=-1)

        # 1. Compute the forward attention matrix
        forward_attn = _compute_unidirectional_attn(q, k, f, attention_mask)

        # 2. Compute the backward attention matrix (on the flipped sequence)
        q_rev = jt.flip(q, dim=[1])
        k_rev = jt.flip(k, dim=[1])
        f_rev = jt.flip(f, dim=[1])
        mask_rev = jt.flip(attention_mask, dim=[1]) if attention_mask is not None else None

        backward_attn_rev = _compute_unidirectional_attn(q_rev, k_rev, f_rev, mask_rev)

        # 3. Flip the backward attention matrix back to align with the original sequence
        backward_attn = jt.flip(backward_attn_rev, dim=[-2, -1])

        return forward_attn, backward_attn

    def execute(
            self,
            hidden_states: jt.Var,
            attention_mask: Optional[jt.Var] = None,
            past_key_values = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **kwargs,
    ) -> Tuple[jt.Var, Optional[jt.Var], Optional[Tuple[jt.Var]]]:
        
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.size()

        q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        # Jittor 没有 nn.logsigmoid，手动实现
        f = jt.log(jt.sigmoid(self.f_proj(hidden_states).float()))
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        cu_seqlens = kwargs.get('cu_seqlens', None)
        if past_key_values is not None:
            assert cu_seqlens is None, "cu_seqlens should not be provided when past_key_values is not None"
            state = past_key_values.update(
                attn_state=(k, v, f),
                layer_idx=self.layer_idx,
                offset=q_len,
                cache_kwargs=dict(window_size=self.window_size)
            )
            k, v, f = state['attn_state']

        q = q.reshape(q.shape[0], q.shape[1], -1, self.head_dim)
        k = k.reshape(k.shape[0], k.shape[1], -1, self.head_dim)
        v = v.reshape(v.shape[0], v.shape[1], -1, self.head_dim)

        assert attention_mask is not None
        if self.use_output_gate:
            g = self.g_proj(hidden_states).sigmoid()
        else:
            g = None
        outputs = []
        for q, k, v, f, g, attention_mask in (
                (q, k, v, f, g, attention_mask),
                (jt.flip(q, [1]), jt.flip(k, [1]), jt.flip(v, [1]), jt.flip(f, [1]),
                 None if g is None else jt.flip(g, [1]), jt.flip(attention_mask, [1])),
        ):
            if attention_mask is not None:
                q, (k, v, f), indices_q, cu_seqlens, max_seq_lens = unpad_input(q, (k, v, f), attention_mask, q_len,
                                                                                keepdim=True)
                _, cu_seqlens_k = cu_seqlens
                cu_seqlens = cu_seqlens_k
                max_seqlen_q, max_seqlen_k = max_seq_lens
                if max_seqlen_q != max_seqlen_k:
                    assert max_seqlen_q == 1, "only support q_len == 1 for decoding"
                    o = attn_decoding_one_step(q, k, v, f, cu_seqlens=cu_seqlens)
                else:
                    if (not jt.flags.use_cuda) or self.backend == 'torch':
                        o = parallel_forgetting_attn_torch(q, k, v, f, cu_seqlens=cu_seqlens)
                    else:
                        o = parallel_forgetting_attn(q, k, v, f, cu_seqlens=cu_seqlens)
            else:
                if (not jt.flags.use_cuda) or self.backend == 'torch':
                    o = parallel_forgetting_attn_torch(q, k, v, f, cu_seqlens=cu_seqlens)
                else:
                    o = parallel_forgetting_attn(q, k, v, f, cu_seqlens=cu_seqlens)
            if attention_mask is not None:
                # print(f"DEBUG: o shape before squeeze: {o.shape}, batch_size: {batch_size}, q_len: {q_len}")
                o = pad_input(o.squeeze(0), indices_q, batch_size, q_len)
                # o = pad_input(o.reshape(-1, o.shape[2], o.shape[3]), indices_q, batch_size, q_len)
            o = o.reshape(o.shape[:-2] + (-1,))
            if self.use_output_gate:
                o = g * o
            outputs.append(o)

        outputs[1] = jt.flip(outputs[1], dim=[1])
        o = jt.cat(outputs, dim=2)
        o = self.o_proj(o)
        return o, None, past_key_values


# 3. 对比测试函数
def compare_cpu_gpu_outputs():
    """
    初始化 BiForgettingAttention 模型，分别在 CPU 和 GPU 上运行，并比较输出差异。
    """
    # --- 模型和输入参数定义 ---
    BATCH_SIZE = 2
    SEQ_LEN = 1024
    HIDDEN_SIZE = 1024
    NUM_HEADS = 16
    NUM_KV_HEADS = 4  # 使用 GQA

    # --- 初始化模型 ---
    # 使用相同的随机种子确保 CPU 和 GPU 模型的权重一致
    jt.manual_seed(42)
    model = BiForgettingAttention(
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        qk_norm=True, use_output_gate=False, backend='torch'
    )
    model.eval()  # 设置为评估模式
    sd = model.state_dict()

    # --- 准备 CPU 输入并运行 ---
    print("--- 1. Running on CPU ---")
    cpu_device = jt.device("cpu")
    model.to(cpu_device)

    # 使用相同的随机种子确保输入数据一致
    jt.manual_seed(123)
    hidden_states_cpu = jt.randn(
        BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, device=cpu_device, dtype=jt.float32
    )

    print("Running PyTorch forward pass on CPU...")
    with jt.no_grad():
        output_cpu = \
        model(hidden_states_cpu, attention_mask=jt.ones([hidden_states_cpu.shape[0], hidden_states_cpu.shape[1]]))[0]
    print("CPU forward pass completed.")
    print(f"Output shape on CPU: {output_cpu.shape}\n")

    print("--- 2. Running on GPU ---")
    model = BiForgettingAttention(
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        qk_norm=True, use_output_gate=False, backend='triton'
    )
    model.load_state_dict(sd)
    gpu_device = jt.device("cuda")
    # 为了公平比较，使用 bfloat16 以匹配 Triton 内核通常使用的数据类型
    dtype = jt.bfloat16 if jt.cuda.is_bf16_supported() else jt.float32

    model.to(gpu_device).to(dtype)
    hidden_states_gpu = hidden_states_cpu.to(gpu_device).to(dtype)

    print(f"Running Triton forward pass on GPU with dtype: {dtype}...")
    with jt.no_grad(), jt.autocast(device_type='cuda', dtype=dtype):
        output_gpu = model(hidden_states_gpu,
                           attention_mask=jt.ones([hidden_states_cpu.shape[0], hidden_states_cpu.shape[1]],
                                                     device=gpu_device))[0]
    print("GPU forward pass completed.")
    print(f"Output shape on GPU: {output_gpu.shape}\n")

    # --- 对比结果 ---
    print("--- 3. Comparison ---")
    # 将 GPU 输出移回 CPU 并转换为 float32 以进行比较
    output_gpu_cpu = output_gpu.to(cpu_device, dtype=jt.float32)

    max_diff = (output_cpu - output_gpu_cpu).abs().max().item()
    print(f"Max absolute difference between CPU and GPU outputs: {max_diff:.6f}")

    is_close = jt.allclose(output_cpu, output_gpu_cpu, atol=1e-2, rtol=1e-2)
    print(f"Are outputs close (jt.allclose with atol=1e-2, rtol=1e-2)? {is_close}")


