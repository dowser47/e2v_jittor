# import types
# from .utils import EventNPDataset

# class ASLDVS(EventNPDataset):
#     def __init__(self, training: bool, root: str, sample_number: int, sampler: types.FunctionType, repeats:int=1):
#         super().__init__(training=training, root=root, sample_number=sample_number, sampler=sampler, repeats=repeats)

#         train_ratio = 0.8
#         num_classes = 24

#         samples_in_class = []
#         for i in range(num_classes):
#             samples_in_class.append([])

#         for i in range(len(self.samples)):
#             path, label = self.samples[i]
#             samples_in_class[label].append([path, label])

#         self.samples.clear()
#         for i in range(num_classes):
#             pos = int(len(samples_in_class[i]) * train_ratio)
#             if self.training:
#                 self.samples.extend(samples_in_class[i][0:pos])
#             else:
#                 self.samples.extend(samples_in_class[i][pos:])

#         # del self.classes
#         # del self.class_to_idx
#         # del self.targets


#     @staticmethod
#     def num_classes():
#         return 24


#     @staticmethod
#     def event_size():
#         P = 2
#         H = 180
#         W = 240
#         return P, H, W

import os
import json
import numpy as np
import types
from typing import List, Tuple, Any
from .utils import EventNPDataset


class ASLDVS(EventNPDataset):
    def __init__(self, training: bool, root: str, sample_number: int, sampler: types.FunctionType, repeats: int = 1):
        """
        ASL-DVS 数据集类，支持数据完整性检测缓存机制。
        首次运行时检测所有文件并保存缓存，后续运行直接加载缓存。
        """
        # 1. 调用父类初始化
        super().__init__(training=training, root=root, sample_number=sample_number, sampler=sampler, repeats=repeats)

        # 【关键调试】如果父类扫出来是 0 个样本，说明父类不支持数字文件夹名
        if len(self.samples) == 0:
            print("⚠️ 父类未检测到样本（可能是文件夹命名问题），正在尝试手动扫描...")
            self.samples = self._manual_scan(root, training)
        
        train_ratio = 0.8
        num_classes = 24
        
        # 2. 生成缓存文件路径
        cache_filename = f"asl_dvs_cache_{'train' if training else 'val'}.json"
        cache_path = os.path.join(root, cache_filename)
        
        # 3. 尝试加载缓存
        cached_samples = None
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    cache_data = json.load(f)
                
                # 验证缓存有效性：检查缓存中的文件是否仍然存在
                print(f"📂 [ASLDVS] 发现缓存文件: {cache_path}")
                valid_cached_samples = []
                missing_count = 0
                
                for item in cache_data['samples']:
                    path, label = item
                    if os.path.exists(path):
                        valid_cached_samples.append([path, label])
                    else:
                        missing_count += 1
                
                if missing_count == 0 and len(valid_cached_samples) > 0:
                    cached_samples = valid_cached_samples
                    print(f"✅ [ASLDVS] 缓存加载成功: {len(cached_samples)} 个有效样本")
                else:
                    print(f"⚠️ [ASLDVS] 缓存中有 {missing_count} 个文件丢失，将重新检测数据完整性")
                    
            except Exception as e:
                print(f"⚠️ [ASLDVS] 缓存加载失败 ({str(e)})，将重新检测数据完整性")
        
        # 4. 如果有有效缓存，直接使用；否则执行完整性检测
        if cached_samples is not None:
            samples_in_class = [[] for _ in range(num_classes)]
            for path, label in cached_samples:
                if 0 <= label < num_classes:
                    samples_in_class[label].append([path, label])
            
            print(f"🚀 [ASLDVS] 使用缓存数据，跳过完整性检测")
        else:
            # 执行完整的完整性检测
            print(f"🔍 [ASLDVS] 开始预检查数据完整性 (总共 {len(self.samples)} 个样本)...")
            
            samples_in_class = [[] for _ in range(num_classes)]
            bad_files_count = 0
            checked_count = 0
            valid_samples_for_cache = []

            for i in range(len(self.samples)):
                path, label = self.samples[i]
                
                # 安全检查
                if not (0 <= label < num_classes):
                    print(f"  ⚠️ 跳过标签越界文件：{path} (Label: {label})")
                    continue

                is_valid = False
                try:
                    data = np.load(path, allow_pickle=True)
                    if data.ndim == 0:
                        data = data.item()
                    
                    p_data = None
                    if isinstance(data, dict):
                        p_data = data.get('p', None)
                    elif hasattr(data, 'dtype') and data.dtype.names and 'p' in data.dtype.names:
                        p_data = data['p']
                    
                    if p_data is not None and len(p_data) > 0:
                        unique_p = np.unique(p_data)
                        has_0 = 0 in unique_p
                        has_1 = 1 in unique_p
                        has_neg1 = -1 in unique_p
                        
                        if (has_0 and has_1) or (has_0 and has_neg1) or (has_1 and has_neg1):
                            is_valid = True
                except Exception as e:
                    pass

                if is_valid:
                    samples_in_class[label].append([path, label])
                    valid_samples_for_cache.append([path, label])
                else:
                    bad_files_count += 1
                    if bad_files_count <= 5:
                        print(f"  ❌ 跳过损坏文件：{os.path.basename(path)} (Class: {label})")
                
                checked_count += 1

            if bad_files_count > 5:
                print(f"  ... 还有 {bad_files_count - 5} 个损坏文件未显示。")
            
            print(f"✅ [ASLDVS] 检查完成：有效样本 {checked_count - bad_files_count}, 跳过 {bad_files_count} 个损坏文件。")
            
            # 5. 保存缓存
            try:
                cache_data = {
                    'samples': valid_samples_for_cache,
                    'num_classes': num_classes,
                    'total_checked': checked_count,
                    'bad_files': bad_files_count
                }
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump(cache_data, f, ensure_ascii=False, indent=2)
                print(f"💾 [ASLDVS] 缓存已保存至：{cache_path}")
            except Exception as e:
                print(f"⚠️ [ASLDVS] 缓存保存失败：{str(e)}")

        # 6. 重新构建 self.samples (按训练/验证集划分)
        self.samples.clear()
        
        for i in range(num_classes):
            count = len(samples_in_class[i])
            if count == 0:
                print(f"  ⚠️ 警告：类别 {i} 没有有效样本！")
            
            pos = int(count * train_ratio)
            if self.training:
                if pos == 0 and count > 0:
                    pos = 1
                self.samples.extend(samples_in_class[i][:pos])
            else:
                if pos == count and count > 0:
                    pos = count - 1
                self.samples.extend(samples_in_class[i][pos:])

        print(f"📊 [ASLDVS] 最终数据集划分：{'Train' if self.training else 'Val'} 集包含 {len(self.samples)} 个样本。")

    def _manual_scan(self, root, training):
        """
        仅当父类扫描失败时调用的备用扫描函数。
        直接扫描 root 下的所有数字文件夹 (0, 1, 2...)。
        """
        samples = []
        if not os.path.exists(root):
            return samples
            
        # 获取所有子文件夹 (假设是 0, 1, 2...)
        folders = [f for f in os.listdir(root) if os.path.isdir(os.path.join(root, f))]
        # 尝试按数字排序，防止顺序混乱
        folders.sort(key=lambda x: int(x) if x.isdigit() else 999)
        
        for folder_name in folders:
            if not folder_name.isdigit():
                continue  # 跳过非数字文件夹
            
            label = int(folder_name)
            folder_path = os.path.join(root, folder_name)
            
            # 扫描所有 .npy 文件
            files = [f for f in os.listdir(folder_path) if f.endswith('.npy')]
            for f in files:
                samples.append([os.path.join(folder_path, f), label])
        
        print(f"   📂 手动扫描发现 {len(samples)} 个样本。")
        return samples

    @staticmethod
    def num_classes():
        return 24

    @staticmethod
    def event_size():
        P = 2
        H = 180
        W = 240
        return P, H, W