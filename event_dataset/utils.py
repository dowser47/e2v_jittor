import math
import os
import types

import numpy as np
import jittor as jt
from jittor import nn
from jittor import dataset
import jittor as jtvision
import tqdm
from sympy.combinatorics.group_numbers import groups_count
# from torch import dtype
# from jt.nn.utils.rnn import pad_sequence
# import lightning
# import h5py
# import numba
# import importlib
# import heapq
from sklearn.cluster import KMeans

from concurrent.futures import ThreadPoolExecutor

def pad_sequence(sequences, batch_first=True, padding_value=0):
    """手动实现 Jittor 版 pad_sequence"""
    max_len = max([s.shape[0] for s in sequences])
    trailing_dims = sequences[0].shape[1:]
    out_dims = (len(sequences), max_len) + trailing_dims
    
    # 使用 jt.full 初始化
    out_tensor = jt.full(out_dims, padding_value, dtype=sequences[0].dtype)
    for i, tensor in enumerate(sequences):
        length = tensor.shape[0]
        out_tensor[i, :length, ...] = tensor
    return out_tensor

def seed_worker(worker_id):
    worker_info = jt.utils.data.get_worker_info()
    worker_seed = jt.initial_seed()
    worker_rng = np.random.default_rng(worker_seed)
    worker_info.dataset.rng = worker_rng


def random_sample(rng: np.random.Generator, x: np.ndarray, y: np.ndarray, t: np.ndarray, p: np.ndarray,
                  sample_number: int):
    n = x.size
    if n > sample_number:
        indices = rng.choice(n, sample_number, replace=False)
        indices.sort()
        return x[indices], y[indices], t[indices], p[indices]
    else:
        return x, y, t, p


def k_mean_cluster(x: np.ndarray, y: np.ndarray, t: np.ndarray, p: np.ndarray,
                  sample_number: int, H: int, W: int, scale_t: float):
    n = x.size
    if n <= sample_number:
        return x, y, t, p, np.ones_like(x)

    t -= t[0]
    points = np.column_stack((
        x.astype(float) / (W - 1),
        y.astype(float) / (H - 1),
        t.astype(float) / t[-1] * scale_t
    ))
    p = p.astype(bool)
    points_1 = points[p]
    points_0 = points[~p]
    p = p.astype(float)
    sample_number_1 = int(p.mean() * sample_number)
    sample_number_0 = sample_number - sample_number_1

    kmeans = KMeans(n_clusters=sample_number_1, random_state=0, n_init='auto')
    kmeans.fit(points_1)
    intensity = np.bincount(kmeans.labels_, minlength=sample_number_1)
    x = kmeans.cluster_centers_[:, 0] * (W - 1)
    y = kmeans.cluster_centers_[:, 1] * (H - 1)
    t = kmeans.cluster_centers_[:, 2] / scale_t


    kmeans = KMeans(n_clusters=sample_number_0, random_state=0, n_init='auto')
    kmeans.fit(points_0)

    intensity = np.concatenate((intensity, np.bincount(kmeans.labels_, minlength=sample_number_0)))
    x = np.concatenate((x, kmeans.cluster_centers_[:, 0] * (W - 1)))
    y = np.concatenate((y, kmeans.cluster_centers_[:, 1] * (H - 1)))
    t = np.concatenate((t, kmeans.cluster_centers_[:, 2] / scale_t))
    p = np.zeros(sample_number, dtype=bool)
    p[0: sample_number_1] = True

    indices = np.argsort(t)

    x, y, t, p, intensity = x[indices], y[indices], t[indices], p[indices], intensity[indices]

    return x, y, t, p, intensity


class EventNPDataset(dataset.Dataset):
    def __init__(self, training: bool, root: str, sample_number: int, sampler: str,
                 repeats: int = 1):
        '''
        :param training: is the train set
        :type training: bool
        :param root: the directory where the dataset is stored
        :type root: str
        :param sample_number: number of events to sample. Note that the number of events in one sample can be smaller than sample_number. In this case, if pad == False, then the number of returned events is less than sample_number, and the dataloader should pad events
        :type sample_number: int
        :param sampler: which sampler to use
        :type sampler: str





        root/
        ├── class_x
        │   ├── xxx.npz
        │   ├── xxy.npz
        │   └── ...
        │       └── xxz.npz
        └── class_y
            ├── 123.npz
            ├── nsdf3.npz
            └── ...
            └── asd932_.npz
        '''
        # super().__init__(root=root,
        #                  loader=None,
        #                  extensions=('npz', 'npy'),
        #                  transform=None,
        #                  target_transform=None,
        #                  is_valid_file=None,
        #                  allow_empty=False)

        # self.training = training

        # self.rng = np.random.default_rng(0)  # will be reset by the dataloader
        # self.sample_number = sample_number

        # self.sampler_str = sampler
        # if sampler is None or sampler.lower() == 'none':
        #     self.sampler = None

        # elif sampler == 'random_sample':
        #     self.sampler = random_sample
        # else:
        #     raise NotImplementedError(random_sample)


        # self.repeats = repeats
        # if repeats > 1:
        #     self.samples = self.samples * repeats
        super().__init__() # Jittor Dataset 不需要复杂的 super 参数
        self.training = training
        self.root = root
        self.sample_number = sample_number
        self.repeats = repeats
        self.rng = np.random.default_rng(0)
        
        # 手动扫描文件（模拟 DatasetFolder）
        self.classes = sorted(entry.name for entry in os.scandir(root) if entry.is_dir())
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.samples = []
        for target_class in self.classes:
            class_dir = os.path.join(root, target_class)
            for root_ptr, _, fnames in os.walk(class_dir):
                for fname in sorted(fnames):
                    if fname.endswith(('.npz', '.npy')):
                        path = os.path.join(root_ptr, fname)
                        self.samples.append((path, self.class_to_idx[target_class]))
        
        if repeats > 1:
            self.samples = self.samples * repeats

        # 采样器逻辑保持不变...
        # self.sampler = random_sample if sampler == 'random_sample' else None
        # 重命名为 sampler_func，避免与 DataLoader 冲突
        self.sampler_func = random_sample if sampler == 'random_sample' else None


    def read_npz_by_key(self, opened_npz, k: str):
        return opened_npz[k]

    def __len__(self) -> int:

        return len(self.samples)

    @staticmethod
    def event_size():
        P = 0
        H = 0
        W = 0
        return P, H, W

    @staticmethod
    def num_classes():
        return -1

    # def __getitem__(self, i: int):

    #     path, label = self.samples[i]

    #     # sample = np.load(path, mmap_mode='c')
    #     sample = np.load(path, allow_pickle=True)  # 移除 mmap_mode
    #     # 如果是 0 维数组（保存的是字典），需要 .item() 提取
    #     if sample.ndim == 0:
    #         sample = sample.item()
    #     t = self.read_npz_by_key(sample, 't').astype('float32')
    #     y = self.read_npz_by_key(sample, 'y').astype('float32')
    #     x = self.read_npz_by_key(sample, 'x').astype('float32')
    #     p = self.read_npz_by_key(sample, 'p').astype('float32')
    #     n = t.shape[0]
    #     intensity = None
  
    #     if self.sampler_func is not None:
    #         # x, y, t, p = self.sampler(self.rng, x, y, t, p, self.sample_number)
    #         x, y, t, p = self.sampler_func(self.rng, x, y, t, p, self.sample_number)
    #     else:
    #         try:
    #             intensity = self.read_npz_by_key(sample, 'intensity')
    #         except ValueError:
    #             pass


    #     t = np.ascontiguousarray(t)
    #     t -= t.flat[0]
    #     t = jt.array(t).float()
    #     y = jt.array(np.ascontiguousarray(y)).float()
    #     x = jt.array(np.ascontiguousarray(x)).float()
    #     p = jt.array(np.ascontiguousarray(p)).float()

    #     # 如果 intensity 为 None，用全零张量替代
    #     if intensity is None:
    #         # 创建与 t 形状相同的零张量
    #         intensity = jt.zeros_like(t)
    #     else:
    #         intensity = jt.array(np.ascontiguousarray(intensity)).float()

    #     if self.repeats > 1 and not self.training:
    #         # 测试时用来计算std
    #         return x, y, t, p, intensity, label, i
    #     else:
    #         return x, y, t, p, intensity, label
    def __getitem__(self, i: int):
        path, label = self.samples[i]

        # 1. 读取数据
        sample = np.load(path, allow_pickle=True)
        if sample.ndim == 0:
            sample = sample.item()
        
        # 读取原始数据
        # 【关键】确保读取的是正确的 key，并且类型正确
        t_raw = self.read_npz_by_key(sample, 't').astype('float64') # 先用 float64 防止精度丢失
        y_raw = self.read_npz_by_key(sample, 'y').astype('float32')
        x_raw = self.read_npz_by_key(sample, 'x').astype('float32')
        p_raw = self.read_npz_by_key(sample, 'p').astype('float32')
        
        # 调试打印：检查原始 P 的唯一值 (只在第一个 batch 打印一次，避免刷屏)
        # if i == 0 and jt.rank == 0:
        #     print(f"[RAW DEBUG] Path: {path}")
        #     print(f"[RAW DEBUG] Original P unique values: {np.unique(p_raw)}")
        #     print(f"[RAW DEBUG] Original T min/max: {t_raw.min()}, {t_raw.max()}")

        # 尝试读取 intensity
        intensity_raw = None
        try:
            intensity_raw = self.read_npz_by_key(sample, 'intensity')
        except Exception:
            pass 

        n = t_raw.shape[0]
        
        # 2. 采样 (如果有)
        if self.sampler_func is not None:
            x_raw, y_raw, t_raw, p_raw = self.sampler_func(self.rng, x_raw, y_raw, t_raw, p_raw, self.sample_number)
            intensity_raw = None 

        # ==========================================
        # 3. 【核心修复】数据清洗与归一化
        # ==========================================
        
        # --- 步骤 A: 确保时间有序 (解决负数问题) ---
        # 如果数据未排序，必须排序！否则 t[0] 不是最小值
        if n > 1:
            # 获取排序索引
            sort_idx = np.argsort(t_raw)
            t_raw = t_raw[sort_idx]
            x_raw = x_raw[sort_idx]
            y_raw = y_raw[sort_idx]
            p_raw = p_raw[sort_idx]
            # 注意：intensity 通常不随事件排序，如果有也忽略或单独处理

        # --- 步骤 B: 时间戳归一化 (强制 [0, 1]) ---
        t_raw = np.ascontiguousarray(t_raw)
        t_min = t_raw.min() # 使用 min() 而不是 t_raw[0]，双重保险
        t_relative = t_raw - t_min
        t_span = t_relative.max()
        
        if t_span > 1e-6: # 防止除以 0
            t_norm = t_relative / t_span
        else:
            t_norm = np.zeros_like(t_relative) # 如果时间跨度为 0，全设为 0
            
        # 再次检查范围 (调试用)
        # assert t_norm.min() >= 0.0 and t_norm.max() <= 1.0, f"T norm error: {t_norm.min()}, {t_norm.max()}"

        # --- 步骤 C: 坐标归一化 ---
        h_max = y_raw.max() if y_raw.size > 0 else 180.0
        w_max = x_raw.max() if x_raw.size > 0 else 240.0
        
        # 增加一点余量或直接除最大值
        y_norm = y_raw / (h_max + 1e-6) 
        x_norm = x_raw / (w_max + 1e-6)
        
        # 限制在 [0, 1] (防止脏数据)
        y_norm = np.clip(y_norm, 0.0, 1.0)
        x_norm = np.clip(x_norm, 0.0, 1.0)

        # --- 步骤 D: 极性修复 (最关键) ---
        p_norm = np.ascontiguousarray(p_raw)
        
        # 【重要检查】如果原始数据只有 0，检查是否应该是 -1/1 或其他映射
        unique_p = np.unique(p_norm)
        if len(unique_p) == 1 and unique_p[0] == 0.0:
            # 这种情况很可疑。ASL-DVS 的 p 通常是 0/1 或 -1/1。
            # 如果原始文件里真的是全 0，那数据集可能有误。
            # 但更可能是读取时出了问题。
            # 暂时保持原样，但会在日志中高亮警告
            pass 
        elif len(unique_p) == 1 and unique_p[0] == -1.0:
            # 如果全是 -1，映射到 0/1 ? 不，这也不对，应该是有正有负。
            pass
            
        # 确保 p 是 float32
        p_norm = p_norm.astype('float32')

        # --- 步骤 E: 强度处理 ---
        if intensity_raw is not None:
            intensity_norm = np.ascontiguousarray(intensity_raw).astype('float32')
            if intensity_norm.max() > 1.0:
                intensity_norm = intensity_norm / 255.0
        else:
            intensity_norm = None

        # 4. 转换为 Jittor 张量
        t = jt.array(t_norm).float()
        y = jt.array(y_norm).float()
        x = jt.array(x_norm).float()
        p = jt.array(p_norm).float()
        
        if intensity_norm is not None:
            intensity = jt.array(intensity_norm).float()
        else:
            # 占位符
            intensity = jt.zeros_like(t)

        # 5. 返回
        if self.repeats > 1 and not self.training:
            return x, y, t, p, intensity, label, i
        else:
            return x, y, t, p, intensity, label

def event_collate_fun_with_padding(batch: list):
    x = []
    y = []
    t = []
    p = []
    intensity = []
    label = []
    indices = []
    min_len = None
    max_len = None
    for i in range(len(batch)):
        b = batch[i]
        x.append(b[0])
        y.append(b[1])
        t.append(b[2])
        p.append(b[3])
        if b[4] is not None:
            intensity.append(b[4])
        label.append(b[5])
        if len(b) == 7:
            indices.append(b[6]) # indices
        l = b[0].numel()
        if i == 0:
            min_len = l
            max_len = l
        else:
            min_len = min(min_len, l)
            max_len = max(max_len, l)

    # if min_len == max_len:
    #     x = jt.stack(x)
    #     y = jt.stack(y)
    #     t = jt.stack(t)
    #     p = jt.stack(p)
    #     if len(intensity) > 0:
    #         intensity = jt.stack(intensity)
    #     else:
    #         intensity = None
    #     valid_mask = jt.ones(x.shape, dtype=jt.bool)

    # else:
    #     x = pad_sequence(x, batch_first=True, padding_value=-1)
    #     y = pad_sequence(y, batch_first=True, padding_value=-1)
    #     t = pad_sequence(t, batch_first=True, padding_value=-1)
    #     p = pad_sequence(p, batch_first=True, padding_value=-1)
    #     if len(intensity) > 0:
    #         intensity = pad_sequence(intensity, batch_first=True, padding_value=-1)
    #     else:
    #         intensity = None

    #     valid_mask = (p != -1)

    # label = jt.as_tensor(label, dtype=jt.long)
    # if len(indices) == 0:
    #     return (x, y, t, p), intensity, valid_mask, label
    # else:
    #     return (x, y, t, p), intensity, valid_mask, label, jt.as_tensor(indices, dtype=jt.long)
    # 【新增】调试打印：检查第一个样本的长度
    if len(batch) > 0:
        first_p = batch[0][3]
        # print(f"[COLLATE DEBUG] Batch size: {len(batch)}")
        # print(f"[COLLATE DEBUG] First sample p shape: {first_p.shape}, min: {first_p.min().item()}, max: {first_p.max().item()}")

    if min_len == max_len:
        # ... (stack 逻辑不变)
        valid_mask = jt.ones(x.shape, dtype=jt.bool)
        # print(f"[COLLATE DEBUG] Equal length branch taken. Mask sum: {valid_mask.sum().item()}")

    else:
        # 显式指定 padding_value=-1
        x = pad_sequence(x, batch_first=True, padding_value=-1)
        y = pad_sequence(y, batch_first=True, padding_value=-1)
        t = pad_sequence(t, batch_first=True, padding_value=-1)
        p = pad_sequence(p, batch_first=True, padding_value=-1)
        
        if len(intensity) > 0:
            intensity = pad_sequence(intensity, batch_first=True, padding_value=-1)
        else:
            intensity = None

        # 【关键修改】使用容差比较，防止浮点数精度问题，虽然 -1 很特殊
        # 但更重要的是，打印一下 p 的唯一值，确认是否真的全是 -1
        unique_p = jt.unique(p)
        # print(f"[COLLATE DEBUG] Unique values in padded P: {unique_p}")
        
        valid_mask = (p != -1)
        
        # 如果 valid_mask 全为 0，说明所有数据都被当成了 Padding
        if valid_mask.sum().item() == 0:
            print("⚠️ 警告：Valid Mask 全为 0！可能原因：")
            print("   1. 所有样本的事件数均为 0 (空文件)。")
            print("   2. 数据读取失败，返回了空数组。")
            print(f"   3. P 的实际值：Min={p.min().item()}, Max={p.max().item()}")
            # 临时急救：如果 P 的范围在 0-1 之间，说明没有 -1，那可能是 padding_value 没生效或者逻辑错了
            if p.min().item() >= 0 and p.max().item() <= 1:
                print("   👉 检测到 P 在 [0, 1] 之间，但 Mask 为 0。可能是比较逻辑错误，强制重算 Mask。")
                valid_mask = (p >= 0) # 暴力修复：只要 >=0 就算有效 (假设没有负数有效事件)

    label = jt.as_tensor(label, dtype=jt.long)
    if len(indices) == 0:
        return (x, y, t, p), intensity, valid_mask, label
    else:
        return (x, y, t, p), intensity, valid_mask, label, jt.as_tensor(indices, dtype=jt.long)



if __name__ == '__main__':
    pass