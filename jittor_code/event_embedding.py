from typing import Any

import jittor as jt
from jittor import nn
from jittor import nn as F
import math
import warnings
import importlib
import utils


class Embedding(nn.Embedding):
    def execute_with_mask(self, indices: jt.Var, valid_mask: jt.Var):
        # indices.shape = [B, L]
        # valid_mask.shape = [B, L]
        indices += 1
        # although the pad value is -1, they may change, e.g., after p * H * W + y * W + x
        indices = indices * valid_mask.cast(indices.dtype)  # set padding to zeros
        return super().execute(indices)

    def __init__(self, *args, **kwargs):
        # 保持简单的初始化，不要在里面挂载函数
        super().__init__(*args, **kwargs)

    def execute(self, indices: jt.Var, valid_mask=None):
        # 逻辑一：如果传入了 mask，执行带 mask 的逻辑
        if valid_mask is not None:
            # 内部逻辑：将无效位设为 0
            indices = indices + 1
            # 注意：Jittor 中类型转换建议显式
            indices = indices * valid_mask.cast(indices.dtype)
            return super().execute(indices)
        
        # 逻辑二：如果没有 mask，直接退化回原生的 Embedding
        return super().execute(indices)


class EventEmbedding(Embedding):
    def __init__(self, P: int, H: int, W: int, d: int):
        self.P = P
        self.H = H
        self.W = W
        self.d = d
        super().__init__(num_embeddings=P * H * W + 1, embedding_dim=d, padding_idx=0)

    def execute(self, p: jt.Var, y: jt.Var, x: jt.Var, valid_mask=None):
        indices = p * (self.H * self.W) + y * self.W + x
        return super().execute(indices, valid_mask)


class MLPEmbedding(nn.Module):
    def __init__(self, P: int, H: int, W: int, d_model: int, norm: bool, return_embed_matrix: bool, norm_type:str='ln', activation:str='relu'):
        super().__init__()
        self.P = P
        self.H = H
        self.W = W
        if norm_type == 'ln':
            norm_class = nn.LayerNorm
        elif norm_type == 'rms':
            norm_class = nn.RMSNorm

        self.embed = nn.Sequential(
            nn.Linear(3, d_model // 4, bias=False),
            norm_class(d_model // 4),
            utils.create_activation(activation, inplace=True),
            nn.Linear(d_model // 4, d_model // 2, bias=False),
            norm_class(d_model // 2),
            utils.create_activation(activation, inplace=True),

            nn.Linear(d_model // 2, d_model, bias=False),
            norm_class(d_model),
        )
        self.norm = norm
        self.return_embed_matrix = return_embed_matrix

    def embedding_matrix(self, padding:bool):
        c = jt.arange(self.P * self.H * self.W, dtype=jt.float)
        x = c % self.W
        y = (c // self.W) % self.H
        p = c // (self.W * self.H)
        # assert jt.all(p * self.H * self.W + y * self.W + x == c)
        if self.norm:
            if self.P > 1:
                p *= (2. / (self.P - 1))
                p -= 1.
            if self.H > 1:
                y *= (2. / (self.H - 1))
                y -= 1.
            if self.W > 1:
                x *= (2. / (self.W - 1))
                x -= 1.

        w = self.embed(jt.stack((x, y, p), dim=1))
        if not padding:
            return w  # [PHW, d]

        return jt.cat((
            jt.zeros([1, w.shape[1]], dtype=w.dtype),
            w
        ), dim=0)  # [PHW + 1, d]

    def execute(self, p: jt.Var, y: jt.Var, x: jt.Var, valid_mask: jt.Var):
        if self.return_embed_matrix:
            return self.embed_forward(p, y, x, valid_mask)

        else:
            return self.direct_forward(p, y, x, valid_mask)


    def embed_forward(self, p: jt.Var, y: jt.Var, x: jt.Var, valid_mask: jt.Var):
        w = self.embedding_matrix(padding=True)
        index = p * (self.H * self.W) + y * self.W + x
        index += 1
        index = index * valid_mask.cast(index.dtype)
        if self.return_embed_matrix:
            return F.embedding(index, w, padding_idx=0), w
        else:
            return F.embedding(index, w, padding_idx=0)


    def direct_forward(self, p: jt.Var, y: jt.Var, x: jt.Var, valid_mask: jt.Var):
        p = p.float()
        y = y.float()
        x = x.float()

        valid_mask_float = valid_mask.float()

        if self.norm:
            # to [-1, 1]
            p *= (2. / (self.P - 1))
            p -= 1.
            y *= (2. / (self.H - 1))
            y -= 1.
            x *= (2. / (self.W - 1))
            x -= 1.

        c = jt.stack((x, y, p), dim=2)
        c *= valid_mask_float.unsqueeze(2)

        c = self.embed(c)
        return c
