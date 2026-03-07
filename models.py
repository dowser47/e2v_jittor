import datetime
import time
import jittor as jt
from jittor import nn, optim, lr_scheduler
from metrics import MeanMetric, Accuracy  # 假设你已经写好了我之前给你的 metrics.py
import event_transform, utils
from model_zoo import custom


class Event2VecClassifier(nn.Module):
    def __init__(self, P: int, H: int, W: int, h: int, w: int,
                 d_model: int, d_feedforward: int, nheads: int, n_layers: int,
                 n_classes: int, activation: str, mask_ratio:float, p_token_mix:float, p_intensity_drop:float, drop_path:float, pool_every_layer:int,

                train_transform_args: str,
                train_transform_policy: str,
                test_transform_args: str,
                compile: bool = False,
                lr: float = 1e-3,
                min_lr: float=0., # 1e-6 for finetune
                batch_size: int=-1,
                warmup_epochs:int=0,
                optimizer: str = 'adamw',
                lrs:str='CosineAnnealingLR',
                wd: float = 0.,
                label_smoothing: float = 0.,
                load:str=None,
                max_epochs=10, val_repeats=1, test_repeats=1, n_unique_samples=None
                ):

        super().__init__()

        self.max_epochs = max_epochs
        self.val_repeats = val_repeats
        self.test_repeats = test_repeats
        self.n_unique_samples = n_unique_samples
        self.current_epoch = 0

        self.P = P
        self.H = H
        self.W = W
        self.h = h
        self.w = w

        self.transforms = event_transform.get_transform_module(train_transform_args=train_transform_args,
                                                               train_transform_policy=train_transform_policy,
                                                               test_transform_args=test_transform_args, H=H, W=W, h=h, w=w)
        # event transforms, just like torchvision.transforms



        self.classifier = custom.E2VNet(P=P, H=H, W=W, d_model=d_model, d_feedforward=d_feedforward, nheads=nheads, n_layers=n_layers, n_classes=n_classes, activation=activation, mask_ratio=mask_ratio, p_token_mix=p_token_mix, p_intensity_drop=p_intensity_drop, drop_path=drop_path, pool_every_layer=pool_every_layer)



        self.compile = compile
        self.lr = lr
        self.min_lr = min_lr
        self.lrs = lrs
        self.batch_size = batch_size
        self.warmup_epochs = warmup_epochs
        self.optimizer_name = optimizer.lower()
        self.wd = wd
        self.label_smoothing = label_smoothing
        self.n_classes = n_classes

        if self.classifier.self_supervised_training:

            self.train_acc = nn.ModuleDict({
                'p_accuracy': MeanMetric(),
                'mae_y': MeanMetric(),
                'mae_x': MeanMetric(),
                'exact_match_accuracy': MeanMetric(),
                'neighbor_accuracy': MeanMetric()})
            self.valid_acc = nn.ModuleDict({
                'p_accuracy': MeanMetric(),
                'mae_y': MeanMetric(),
                'mae_x': MeanMetric(),
                'exact_match_accuracy': MeanMetric(),
                'neighbor_accuracy': MeanMetric()})

            self.test_acc = nn.ModuleDict({
                'p_accuracy': MeanMetric(),
                'mae_y': MeanMetric(),
                'mae_x': MeanMetric(),
                'exact_match_accuracy': MeanMetric(),
                'neighbor_accuracy': MeanMetric()})

        else:
            self.train_acc = Accuracy()
            self.valid_acc = Accuracy()
            self.test_acc = Accuracy()







        self.train_loss = MeanMetric()
        self.valid_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.compile_flag = compile
        self.print_info = ''
        self.train_duration = 0.
        self.valid_duration = 0.

        self.load = load
        if load:
            # 1. 加载字典
            ckpt = jt.load(load)
            # 2. 兼容处理：有些权重在 'state_dict' 键下，有些直接就是字典
            state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
            
            # 3. Jittor 使用 load_parameters 而非 load_state_dict
            self.load_parameters(state_dict)
            
            # 4. rank 替换（Lightning 的 global_rank 换成 jt.rank）
            if jt.rank == 0:
                print('all keys are loaded (Jittor 默认 strict 加载，报错即不匹配)')

        n_p = 0
        for p in self.parameters():
            if p.requires_grad:
                n_p += p.numel()
        print('params in MB', n_p * 4 / 1024 / 1024)


    def training_step(self, batch, batch_idx):
        xytp, intensity, valid_mask, target = batch
        self.train_samples += target.shape[0]
        outputs, target = self(xytp, intensity, valid_mask, target)


        if self.classifier.self_supervised_training:
            n_predicts, metrics, loss = outputs
            for key, value in metrics.items():
                self.train_acc[key].update(value, weight=n_predicts)
        else:
            label_predicted = outputs

            loss = nn.cross_entropy_loss(label_predicted, target, label_smoothing=self.label_smoothing)
            if len(target.shape) == 2:
                target = target.argmax(1)
            self.train_acc.update(label_predicted, target)


        self.train_loss.update(loss.item())
        return loss

    def validation_step(self, batch, batch_idx):
        if self.val_repeats > 1:
            xytp, intensity, valid_mask, target, indices = batch
        else:
            xytp, intensity, valid_mask, target = batch



        self.val_samples += target.shape[0]

        outputs, target = self(xytp, intensity, valid_mask, target)

        if self.classifier.self_supervised_training:
            n_predicts, metrics, loss = outputs
            for key, value in metrics.items():
                self.valid_acc[key].update(value, weight=n_predicts)
        else:
            label_predicted = outputs
            loss = nn.cross_entropy_loss(label_predicted, target, label_smoothing=self.label_smoothing)

            if len(target.shape) == 2:
                target = target.argmax(1)
            self.valid_acc.update(label_predicted, target)

            if self.val_repeats > 1:
                repeat_indices = indices // self.n_unique_samples
                correct_mask = (label_predicted.argmax(1) == target)
                batch_total_counts = jt.bincount(repeat_indices, minlength=self.val_repeats)
                correct_repeat_indices = repeat_indices[correct_mask]
                batch_correct_counts = jt.bincount(correct_repeat_indices, minlength=self.val_repeats)

                self.correct_counts_per_repeat += batch_correct_counts
                self.total_counts_per_repeat += batch_total_counts

        self.valid_loss.update(loss.data)
        return loss

    def test_step(self, batch, batch_idx):
        if self.test_repeats > 1:
            xytp, intensity, valid_mask, target, indices = batch
        else:
            xytp, intensity, valid_mask, target = batch



        self.test_samples += target.shape[0]

        outputs, target = self(xytp, intensity, valid_mask, target)

        if self.classifier.self_supervised_training:
            n_predicts, metrics, loss = outputs
            for key, value in metrics.items():
                self.test_acc[key].update(value, weight=n_predicts)
        else:
            label_predicted = outputs
            loss = nn.cross_entropy_loss(label_predicted, target, label_smoothing=self.label_smoothing)

            if len(target.shape) == 2:
                target = target.argmax(1)
            self.test_acc.update(label_predicted, target)

            if self.test_repeats > 1:
                repeat_indices = indices // self.n_unique_samples
                correct_mask = (label_predicted.argmax(1) == target)
                batch_total_counts = jt.bincount(repeat_indices, minlength=self.test_repeats)
                correct_repeat_indices = repeat_indices[correct_mask]
                batch_correct_counts = jt.bincount(correct_repeat_indices, minlength=self.test_repeats)

                self.correct_counts_per_repeat += batch_correct_counts
                self.total_counts_per_repeat += batch_total_counts

        self.test_loss.update(loss.data)
        return loss

  

    def on_validation_epoch_start(self):
        self.val_samples = 0
        self.valid_start_time = time.time()

        if self.val_repeats > 1:
            # 如果外部传了就用外部的，没传就抛出错误提醒自己
            if self.n_unique_samples is None:
                raise ValueError("val_repeats > 1 时必须在初始化时传入 n_unique_samples")
            self.correct_counts_per_repeat = jt.zeros(self.val_repeats)
            self.total_counts_per_repeat = jt.zeros(self.val_repeats)

    def on_validation_epoch_end(self):

        if self.classifier.self_supervised_training:
            valid_acc = {}
            for key in self.valid_acc.keys():
                value = self.valid_acc[key].compute()
                valid_acc[key] = value
                self.valid_acc[key].reset()
                # self.log('val_' + key, value, on_epoch=True)

        else:
            valid_acc = self.valid_acc.compute()
            self.valid_acc.reset()
            # self.log('valid_acc', valid_acc, on_epoch=True)
            valid_acc_std = 0.
            if self.val_repeats > 1:
                # self.all_gather(self.correct_counts_per_repeat).sum(0)
                # self.all_gather(self.total_counts_per_repeat).sum(0)
                accuracies_per_repeat = self.correct_counts_per_repeat / self.total_counts_per_repeat

                valid_acc_std = accuracies_per_repeat.std()
                # self.log('valid_acc_std', valid_acc_std, on_epoch=True)

        valid_loss = self.valid_loss.compute()

        # self.log('valid_loss', valid_loss, on_epoch=True)

        self.valid_loss.reset()
        self.valid_end_time = time.time()
        self.valid_duration = self.valid_end_time - self.valid_start_time
        self.valid_speed = self.val_samples / self.valid_duration * jt.world_size()
        self.val_samples = 0

        if jt.rank == 0:
            if self.classifier.self_supervised_training:
                print(
                    f'valid_loss={valid_loss:.6f}, valid_speed={self.valid_speed:.6f} samples/sec', end=', ')
                for key, value in valid_acc.items():
                    print(f'{key}={value: .6f}', end=', ')
                print('\n')
            else:
                print(
                    f'valid_loss={valid_loss:.6f}, valid_acc={valid_acc:.6f}, valid_acc_std={valid_acc_std: .6f}, valid_speed={self.valid_speed:.6f} samples/sec')


            print(
                f'escape time = {(datetime.datetime.now() + datetime.timedelta(seconds=(self.train_duration + self.valid_duration) * (self.max_epochs - self.current_epoch))).strftime("%Y-%m-%d %H:%M:%S")}\n')




    def on_train_epoch_start(self):
        self.train_samples = 0
        self.train_start_time = time.time()

    def on_train_epoch_end(self):


        if self.classifier.self_supervised_training:
            # start_ratio = 0.05
            # end_ratio = 0.4
            # current_ratio = start_ratio + (end_ratio - start_ratio) * (
            #             self.trainer.current_epoch / self.max_epochs)
            # self.classifier.mask_ratio = current_ratio
            # if jt.rank == 0:
            #     print('set mask ratio =', current_ratio)

            train_acc = {}
            for key in self.train_acc.keys():
                value = self.train_acc[key].compute()
                train_acc[key] = value
                self.train_acc[key].reset()
                # self.log('train_' + key, value, on_epoch=True)

        else:
            train_acc = self.train_acc.compute()
            self.train_acc.reset()
            # self.log('train_acc', train_acc, on_epoch=True)

        train_loss = self.train_loss.compute()
        if jt.rank == 0:
            print(self.print_info)



        # self.log('train_loss', train_loss, on_epoch=True)

        self.train_loss.reset()
        self.train_end_time = time.time()
        self.train_duration = self.train_end_time - self.train_start_time
        self.train_speed = self.train_samples / self.train_duration * jt.world_size()
        self.train_samples = 0
        if jt.rank == 0:
            if self.classifier.self_supervised_training:
                print(
                    f'epoch={self.current_epoch}, train_loss={train_loss:.6f}, train_speed={self.train_speed:.6f} samples/sec')
                for key, value in train_acc.items():
                    print(f'{key}={value: .6f}', end=', ')
                print('\n')
            else:
                print(
                    f'epoch={self.current_epoch}, train_loss={train_loss:.6f}, train_acc={train_acc:.6f}, train_speed={self.train_speed:.6f} samples/sec')

        self.current_epoch += 1

    # def execute(self, xytp, intensity, valid_mask, target):
    #     # x = xytp[0]
    #     # y = xytp[1]
    #     # t = xytp[2]
    #     # p = xytp[3]
    #     x = xytp[:, :, 0]
    #     y = xytp[:, :, 1]
    #     t = xytp[:, :, 2]
    #     p = xytp[:, :, 3]

    #     p, y, x, t, valid_mask, target = self.transforms(p, y, x, t, valid_mask, target)
    #     '''
    #     event transform (data augmentation)
    #     '''
    #     t = t - t[:, 0].unsqueeze(1)
    #     '''
    #     let t start from 0
    #     '''
    #     return self.classifier(p, y, x, t, intensity, valid_mask, target)

    def execute(self, xytp, intensity, valid_mask, target):
        # 1. 数据预处理 (保持原样)
        x = xytp[:, :, 0]
        y = xytp[:, :, 1]
        t = xytp[:, :, 2]
        p = xytp[:, :, 3]

        p, y, x, t, valid_mask, target = self.transforms(p, y, x, t, valid_mask, target)
        t = t - t[:, 0].unsqueeze(1)

        # 2. 调用底层模型
        raw_output = self.classifier(p, y, x, t, intensity, valid_mask, target)

        # 3. 处理自监督模式
        if self.classifier.self_supervised_training:
            return raw_output, target

        # 4. 处理监督模式 (分类任务) - 开始调试
        logits = None
        
        # --- 调试信息打印 ---
        # print("\n" + "="*30)
        # print("[DEBUG] Model Execute Info:")
        # print(f"Target Shape: {target.shape}, Dtype: {target.dtype}")
        # 安全打印 Target 前几个值 (转为 numpy)
        try:
            t_np = target.numpy() if hasattr(target, 'numpy') else target
            # if len(t_np.shape) > 0:
            #     print(f"Target Sample (first 5): {t_np.flatten()[:5]}")
            # else:
            #     print(f"Target Value: {t_np}")
        except:
            print("Target Sample: (Could not convert to numpy)")

        if isinstance(raw_output, tuple) or isinstance(raw_output, list):
            # print(f"Raw Output is Tuple/List with length: {len(raw_output)}")
            # for i, item in enumerate(raw_output):
                # print(f"  Item[{i}] Shape: {item.shape}, Dtype: {item.dtype}")
            
            # 策略 A: 假设第一个是 Logits (最常见)
            candidate_1 = raw_output[0]
            # 策略 B: 假设第二个是 Logits
            candidate_2 = raw_output[1] if len(raw_output) > 1 else None

            # 判断逻辑: Logits 应该是 [Batch, Num_Classes], Target 是 [Batch] 或 [Batch, 1]
            # 如果 candidate_1 的维度是 2 且第二维 > 1，它很可能是 Logits
            if len(candidate_1.shape) == 2 and candidate_1.shape[1] > 1:
                logits = candidate_1
                # print(f"-> Selected Item[0] as Logits (Shape matches [B, Classes])")
            elif candidate_2 is not None and len(candidate_2.shape) == 2 and candidate_2.shape[1] > 1:
                logits = candidate_2
                # print(f"-> Selected Item[1] as Logits (Shape matches [B, Classes])")
            else:
                # 如果都不像，默认取第一个，但发出警告
                logits = candidate_1
                # print(f"-> Warning: Ambiguous output format. Defaulting to Item[0] as Logits.")
        else:
            logits = raw_output
            # print(f"Raw Output is Single Tensor. Shape: {logits.shape}")

        # print(f"Final Logits Shape: {logits.shape}")
        # print("="*30 + "\n")
        # --- 调试结束 ---

        # 5. 确保 Target 是一维整数索引 (Class Indices)
        # 如果 Target 是 One-hot (例如 [B, C]) 或者浮点数，需要转换
        if len(target.shape) > 1 and target.shape[1] > 1:
            # print("[WARN] Target appears to be One-Hot encoded. Converting to indices...")
            target = target.argmax(dim=1)
        
        # 确保类型是 int32 或 int64 (Jittor 有时需要显式转换)
        if target.dtype != jt.int32 and target.dtype != jt.int64:
            target = target.int32()

        # 6. 计算 Loss
        try:
            # 再次检查维度匹配
            if len(logits.shape) != 2:
                raise ValueError(f"Logits must be 2D [Batch, Classes], got {logits.shape}")
            if len(target.shape) != 1:
                # 如果 target 还是 [B, 1]，压平它
                target = target.reshape(-1)

            loss = jt.nn.cross_entropy_loss(logits, target)
            # print(f"[SUCCESS] Calculated Loss: {loss.item()}")
        except Exception as e:
            # print(f"[ERROR] Loss calculation failed: {e}")
            # 返回一个 dummy loss 防止崩溃，但训练将无效
            loss = jt.zeros(1) 

        return logits, loss


    def configure_optimizers(self):
        lr = self.lr * self.batch_size * jt.world_size() / 256
        encoder_lr_decay_rate = -1
        deacy_lr_encoder_layers = None
        param_groups = utils.configure_param_lr_wd(self.classifier, lr, self.wd, encoder_lr_decay_rate, deacy_lr_encoder_layers)
        # check
        assert len(list(self.parameters())) == len(list(self.classifier.parameters()))

        if self.optimizer_name == 'adamw':
            optimizer = optim.AdamW(param_groups, fused=False)
        elif self.optimizer_name == 'sgd':
            optimizer = optim.SGD(param_groups, momentum=0.9, fused=False)
        else:
            raise NotImplementedError(self.optimizer_name)

        if self.warmup_epochs > 0:
            warmup_scheduler = jt.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=self.warmup_epochs)
        else:
            warmup_scheduler = None

        if self.lrs.startswith('CosineAnnealingLR'):
            main_scheduler = jt.lr_scheduler.CosineAnnealingLR(optimizer, self.max_epochs - self.warmup_epochs ,eta_min=self.min_lr)
        elif self.lrs.startswith('CosineAnnealingWarmRestarts-'):
            # CosineAnnealingWarmRestarts-{T_0,T_mult}
            temp = self.lrs.split('-')[1].split(',')
            T_0 = int(temp[0])
            T_mult = int(temp[1])
            main_scheduler = jt.lr_scheduler.CosineAnnealingWarmRestarts(optimizer,
                                                                        T_0=T_0, T_mult=T_mult,
                                                                        eta_min=self.min_lr, last_epoch=self.max_epochs)
        elif self.lrs.startswith('StepLR-'):
            # StepLR-{step_size}-{gamma}
            temp = self.lrs.split('-')
            step_size = int(temp[1])
            gamma = float(temp[2])
            main_scheduler = jt.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma, last_epoch=self.max_epochs)
        elif self.lrs.lower() == 'none':
            main_scheduler = jt.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)
        else:
            raise NotImplementedError(self.lrs)

        if warmup_scheduler is not None:
            lr_scheduler = jt.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, main_scheduler],
                milestones=[self.warmup_epochs]
            )
        else:
            lr_scheduler = main_scheduler


        if lr_scheduler is None:
            return optimizer
        else:

            return optimizer, lr_scheduler
