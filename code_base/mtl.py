import torch.nn as nn
import torch
import torch.nn.functional as F
from mobilenet_mtl import MobileNetV3_Small_mtl


class BaseLearner(nn.Module):
    """The class for inner loop."""

    def __init__(self, args, z_dim):
        super().__init__()
        # 将SS参数设置为可学习的参数
        self.args = args
        self.z_dim = z_dim
        self.vars = nn.ParameterList()
        self.fc1_w = nn.Parameter(torch.ones([self.args.way, self.z_dim]))
        torch.nn.init.kaiming_normal_(self.fc1_w)
        self.vars.append(self.fc1_w)
        self.fc1_b = nn.Parameter(torch.zeros(self.args.way))
        self.vars.append(self.fc1_b)

    def forward(self, input_x, the_vars=None):
        if the_vars is None:
            the_vars = self.vars
        fc1_w = the_vars[0]
        fc1_b = the_vars[1]
        net = F.linear(input_x, fc1_w, fc1_b)
        return net

    def parameters(self):
        return self.vars


class MtlLearner(nn.Module):
    """The class for outer loop."""

    def __init__(self, args, mode='meta', num_classes=6):
        super().__init__()
        self.args = args
        self.mode = mode
        self.update_lr = args.base_lr
        self.update_step = args.update_step
        z_dim = 18432
        self.base_learner = BaseLearner(args, z_dim)

        if self.mode == 'meta':
            self.encoder = MobileNetV3_Small_mtl()
        else:
            self.encoder = MobileNetV3_Small_mtl(mtl=False)
            self.pre_fc = nn.Sequential(nn.Linear(18432, 1024), nn.ReLU(), nn.Linear(1024, num_classes))

    def forward(self, inp, target=None, mixup_alpha=None, polar_mixup_alpha=None):
        """The function to forward the model.
        Args:
          inp: input images.
          target: labels for Manifold Mixup (optional, only for pre mode)
          mixup_alpha: Beta distribution parameter for Manifold Mixup (optional)
          polar_mixup_alpha: Beta distribution parameter for Polar Manifold Mixup (optional)
        Returns:
          the outputs of MTL model.
          If training with Mixup: (logits, target_a, target_b, lam)
          Otherwise: logits
        """
        if self.mode == 'pre':
            return self.pretrain_forward(inp, target=target, mixup_alpha=mixup_alpha, polar_mixup_alpha=polar_mixup_alpha)
        elif self.mode == 'meta':
            data_shot, label_shot, data_query = inp
            return self.meta_forward(data_shot, label_shot, data_query, mixup_alpha=mixup_alpha, polar_mixup_alpha=polar_mixup_alpha)
        elif self.mode == 'preval':
            data_shot, label_shot, data_query = inp
            return self.preval_forward(data_shot, label_shot, data_query)
        else:
            raise ValueError('Please set the correct mode.')

    def pretrain_forward(self, inp, target=None, mixup_alpha=None, polar_mixup_alpha=None):
        """预训练前向传播，支持 Manifold Mixup 和 Polar Manifold Mixup
        """
        encoder_output = self.encoder(inp, target=target, mixup_alpha=mixup_alpha, polar_mixup_alpha=polar_mixup_alpha)
        
        # 判断返回值类型：tuple 表示触发了 Mixup
        if isinstance(encoder_output, tuple):
            # Mixup 模式：解包 (features, target_a, target_b, lam)
            features, target_a, target_b, lam = encoder_output
            logits = self.pre_fc(features)
            return logits, target_a, target_b, lam
        else:
            # 正常模式：encoder_output 就是 features
            features = encoder_output
            logits = self.pre_fc(features)
            return logits

    # inner loop
    def meta_forward(self, data_shot, label_shot, data_query, mixup_alpha=None, polar_mixup_alpha=None):
        """元训练前向传播，Support Set 可要 Mixup，Query Set 不变
        """
        embedding_query = self.encoder(data_query)
        
        # Support Set: 可选 Manifold/Polar Mixup
        support_output = self.encoder(data_shot, target=label_shot, mixup_alpha=mixup_alpha, polar_mixup_alpha=polar_mixup_alpha)
        
        # 判断返回值类型：tuple 表示触发了 Mixup
        if isinstance(support_output, tuple):
            # Mixup 模式：解包 (features, target_a, target_b, lam)
            embedding_shot, target_a, target_b, lam = support_output
            use_mixup = True
        else:
            # 正常模式：support_output 就是 features
            embedding_shot = support_output
            use_mixup = False
        
        # ============ 第一次 Inner Loop 更新 ============
        logits = self.base_learner(embedding_shot)
        
        # 根据是否使用 Mixup 选择 Loss 计算方式
        if use_mixup:
            loss = lam * F.cross_entropy(logits, target_a) + (1 - lam) * F.cross_entropy(logits, target_b)
        else:
            loss = F.cross_entropy(logits, label_shot)
        
        # 计算梯度并更新 fast_weights
        grad = torch.autograd.grad(loss, self.base_learner.parameters())
        fast_weights = list(map(lambda p: p[1] - self.update_lr * p[0], zip(grad, self.base_learner.parameters())))
        logits_q = self.base_learner(embedding_query, fast_weights)

        # ============ 后续 Inner Loop 迭代更新 ============
        for _ in range(1, self.update_step):
            logits = self.base_learner(embedding_shot, fast_weights)
            
            # 继续使用相同的 Loss 计算方式
            if use_mixup:
                loss = lam * F.cross_entropy(logits, target_a) + (1 - lam) * F.cross_entropy(logits, target_b)
            else:
                loss = F.cross_entropy(logits, label_shot)
            
            grad = torch.autograd.grad(loss, fast_weights)
            fast_weights = list(map(lambda p: p[1] - self.update_lr * p[0], zip(grad, fast_weights)))
            logits_q = self.base_learner(embedding_query, fast_weights)
        
        return logits_q

    def preval_forward(self, data_shot, label_shot, data_query):
        """The function to forward meta-validation during pretrain phase.
        Args:
          data_shot: train images for the task
          label_shot: train labels for the task
          data_query: test images for the task.
        Returns:
          logits_q: the predictions for the test samples.
        """
        # 这里的encoder就是特征提取模块
        embedding_query = self.encoder(data_query)
        embedding_shot = self.encoder(data_shot)
        logits = self.base_learner(embedding_shot)
        loss = F.cross_entropy(logits, label_shot)
        grad = torch.autograd.grad(loss, self.base_learner.parameters())
        fast_weights = list(map(lambda p: p[1] - 0.01 * p[0], zip(grad, self.base_learner.parameters())))
        logits_q = self.base_learner(embedding_query, fast_weights)

        for _ in range(1, 100):
            logits = self.base_learner(embedding_shot, fast_weights)
            loss = F.cross_entropy(logits, label_shot)
            grad = torch.autograd.grad(loss, fast_weights)
            fast_weights = list(map(lambda p: p[1] - 0.01 * p[0], zip(grad, fast_weights)))
            logits_q = self.base_learner(embedding_query, fast_weights)
        return logits_q
