import os
import struct
import numpy as np
import tqdm

def parse_aedat(file_path):
    """
    解析 ASL-DVS 的 .aedat 格式 (通常为 AEDAT 2.0)
    返回: x, y, t, p 的 numpy 数组
    """
    x, y, t, p = [], [], [], []
    with open(file_path, 'rb') as f:
        # 跳过文件头 (以 # 开头的行)
        line = f.readline()
        while line.startswith(b'#'):
            line = f.readline()
        
        # 读取二进制数据: 每 8 字节为一个事件 (4字节数据 + 4字节时间戳)
        while True:
            data = f.read(8)
            if len(data) < 8: break
            
            # 解析数据
            addr, timestamp = struct.unpack('>II', data)
            
            # 解码坐标和极性 (ASL-DVS 使用 DAVIS240 传感器逻辑)
            # x_mask = 0x000001FE, y_mask = 0x0001FE00, p_mask = 0x00000001
            x_val = (addr >> 1) & 0x1FF
            y_val = (addr >> 12) & 0x1FF
            p_val = addr & 0x1
            
            x.append(x_val)
            y.append(y_val)
            t.append(timestamp)
            p.append(p_val)
            
    return np.array(x), np.array(y), np.array(t), np.array(p)

def convert_dataset(src_root, target_root):
    """
    src_root: ASLDVS_raw 所在的路径
    target_root: 转换后保存的路径
    """
    if not os.path.exists(target_root):
        os.makedirs(target_root)
        print(f"创建目标文件夹: {target_root}")

    # 遍历 subject 文件夹
    subjects = [d for d in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, d))]
    
    for sub in tqdm.tqdm(subjects, desc="Processing Subjects"):
        sub_path = os.path.join(src_root, sub)
        for file in os.listdir(sub_path):
            if not file.endswith('.aedat'): continue
            
            # 假设文件名格式为 'a.aedat', 'b.aedat' ...
            # 提取字母作为类别标签 (A=0, B=1 ...)
            label_char = file.split('.')[0].lower()
            if len(label_char) != 1: continue # 过滤非标准文件
            label_idx = ord(label_char) - ord('a')
            
            # 创建类别子目录
            class_dir = os.path.join(target_root, str(label_idx))
            os.makedirs(class_dir, exist_ok=True)
            
            # 解析并保存
            try:
                x, y, t, p = parse_aedat(os.path.join(sub_path, file))
                # 构造文件名: subject_name + original_name
                save_name = f"{sub}_{file.replace('.aedat', '.npy')}"
                # 将 4 个数组打包保存，方便 EventNPDataset 读取
                np.save(os.path.join(class_dir, save_name), 
                        {'x': x, 'y': y, 't': t, 'p': p})
            except Exception as e:
                print(f"处理文件 {file} 出错: {e}")

if __name__ == "__main__":
    # 根据你的文件结构设置路径
    RAW_DATA = "/home/dowser47/code/event2vec/ASLDVS_raw"
    TARGET_DATA = "/home/dowser47/e2v_jittor_version/ASL_DVS_npy"
    
    convert_dataset(RAW_DATA, TARGET_DATA)
    print("🎉 转换完成！数据已存放在 ASL_DVS_npy 下。")