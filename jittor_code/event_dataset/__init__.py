import os
import numpy as np
import jittor as jt
from jittor.dataset import DataLoader, Dataset

# 导入具体的数据集类
from .asl_dvs import ASLDVS


class EventDataModule:
    """
    原生 Jittor 数据模块
    参数名与 asl_dvs.yaml 完全保持一致
    """
    def __init__(self, 
                 name: str = 'asl_dvs',
                 root: str = './data',
                 sample_number: int = None,
                 sampler: str = None,
                 batch_size: int = 32,
                 num_workers: int = 4,
                 repeats: int = 1,
                 **kwargs):
        self.name = name
        self.root = root
        self.sample_number = sample_number
        self.sampler = sampler
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.repeats = repeats
        # 注意：不存储 kwargs，避免传递未知参数

    def setup(self, stage=None):
        """
        创建数据集实例
        只传递 ASLDVS.__init__ 能接受的参数
        """
        dataset_map = {
            'asl_dvs': ASLDVS,
        }
        
        if self.name not in dataset_map:
            raise ValueError(f"Unknown dataset: {self.name}. Available: {list(dataset_map.keys())}")
        
        dataset_cls = dataset_map[self.name]
        
        # 显式构建参数字典 - 只包含 ASLDVS 能接受的 4 个参数
        dataset_kwargs = {}
        if self.root is not None:
            dataset_kwargs['root'] = self.root
        if self.sample_number is not None:
            dataset_kwargs['sample_number'] = self.sample_number
        if self.sampler is not None:
            dataset_kwargs['sampler'] = self.sampler
        if self.repeats is not None:
            dataset_kwargs['repeats'] = self.repeats
        
        # 调试信息
        print(f"[EventDataModule] 创建数据集: {self.name}")
        print(f"[EventDataModule] 参数: {dataset_kwargs}")
        
        # 实例化训练集 - training=True
        self.train_dataset = dataset_cls(training=True, **dataset_kwargs)

        # 实例化验证集 - training=False
        self.val_dataset = dataset_cls(training=False, **dataset_kwargs)

        # 实例化测试集 - training=False
        self.test_dataset = dataset_cls(training=False, **dataset_kwargs)

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup('fit')
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=True
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            self.setup('validate')
            
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            self.setup('test')
            
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False
        )


__all__ = ['EventDataModule']