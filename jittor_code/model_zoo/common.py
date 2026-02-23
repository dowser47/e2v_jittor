import math

import jittor as jt
from jittor import nn
from jittor import nn
import utils



class FFN(nn.Module):
    def __init__(self, d_model: int, dim_feedforward: int,
                 activation: str, bias: bool, dropout: float):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias)
        self.activation = utils.create_activation(activation)
        self.dropout = nn.Dropout(dropout)

    # def execute(self, src):
    #     src = self.linear2(self.dropout(self.activation(self.linear1(src))))
    #     return src
    def execute(self, src):
        # 确保 activation 返回的是 jt.nn 算子
        x = self.linear1(src)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x



class EncoderLayer(nn.Module):
    def __init__(
            self,
            attention: nn.Module,
            d_model: int,
            dim_feedforward: int,
            activation: str,
            bias: bool,
            ffn_dropout: float,
            norm_type='ln',
            pre_norm:bool=False
    ):
        super().__init__()
        self.attention = attention
        if norm_type == 'ln':
            norm_class = nn.LayerNorm
        elif norm_type == 'rms':
            norm_class = nn.RMSNorm
        self.pre_norm = pre_norm
        self.norm1 = norm_class(d_model)
        self.norm2 = norm_class(d_model)

        self.ffn = FFN(d_model=d_model, dim_feedforward=dim_feedforward, activation=activation, dropout=ffn_dropout,
                        bias=bias)
        

    def execute(self, src: jt.Var, valid_mask: jt.Var, drop_path: nn.Module):
        # 显式转换 mask 类型以防算子不兼容
        valid_mask = valid_mask.bool()
        if self.pre_norm:
            # Pre-Norm 模式
            src = src + drop_path(self.attention(self.norm1(src), valid_mask))
            src = src + drop_path(self.ffn(self.norm2(src)))
        else:
            # Post-Norm 模式
            src = self.norm1(src + drop_path(self.attention(src, valid_mask)))
            src = self.norm2(src + drop_path(self.ffn(src)))
        return src
    
    def _sa_block(
            self,
            src: jt.Var,
            valid_mask: jt.Var,
    ):
        return self.attention(src=src, valid_mask=valid_mask)

    def _ff_block(self, src):
        return self.ffn(src)
