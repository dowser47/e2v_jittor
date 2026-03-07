import jittor as jt

class MeanMetric:
    def __init__(self):
        self.total = 0.0
        self.count = 0
    def update(self, value, weight=1):
        # 核心：必须用 .item() 触发计算并转为标量
        v = value.item() if isinstance(value, jt.Var) else value
        self.total += v * weight
        self.count += weight
    def compute(self):
        return self.total / self.count if self.count > 0 else 0.0
    def reset(self):
        self.total, self.count = 0.0, 0

class Accuracy:
    def __init__(self):
        self.correct = 0
        self.total = 0
    def update(self, preds, target):
        # 自动处理 one-hot 或 类别索引
        if preds.ndim > 1:
            preds = jt.argmax(preds, dim=1)[0]
        self.correct += (preds == target).sum().item()
        self.total += target.shape[0]
    def compute(self):
        return self.correct / self.total if self.total > 0 else 0.0
    def reset(self):
        self.correct, self.total = 0, 0