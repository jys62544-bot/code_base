import itertools
from torch.utils.data import DataLoader
from dataload import CategoriesSampler
from utls import Averager, Timer, count_acc, ensure_path
from dataload import RadioML2016, getlabel, load_pre_data
from mobilenet_mtl import MobileNetV3_Small_mtl
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseLearner(nn.Module):
    """The class for inner loop."""

    def __init__(self, z_dim):
        super().__init__()

        self.z_dim = z_dim
        self.vars = nn.ParameterList()
        self.fc1_w = nn.Parameter(torch.ones([5, self.z_dim]))
        torch.nn.init.kaiming_normal_(self.fc1_w)
        self.vars.append(self.fc1_w)
        self.fc1_b = nn.Parameter(torch.zeros(5))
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

    def __init__(self, mode='meta', num_classes=11):
        super().__init__()

        self.mode = mode
        self.update_lr = 0.01
        self.update_step = 100
        z_dim = 1280
        self.base_learner = BaseLearner(z_dim)

        if self.mode == 'meta':
            self.encoder = MobileNetV3_Small_mtl()
        else:
            self.encoder = MobileNetV3_Small_mtl(mtl=False)
            self.pre_fc = nn.Sequential(nn.Linear(1280, 1000), nn.ReLU(), nn.Linear(1000, num_classes))

    def forward(self, inp):
        """The function to forward the model.
        Args:
          inp: input images.
        Returns:
          the outputs of MTL model.
        """
        if self.mode == 'pre':
            return self.pretrain_forward(inp)
        elif self.mode == 'meta':
            data_shot, label_shot, data_query = inp
            return self.meta_forward(data_shot, label_shot, data_query)
        elif self.mode == 'preval':
            data_shot, label_shot, data_query = inp
            return self.preval_forward(data_shot, label_shot, data_query)
        else:
            raise ValueError('Please set the correct mode.')

    def pretrain_forward(self, inp):
        """The function to forward pretrain phase.
        Args:
          inp: input images.
        Returns:
          the outputs of pretrain model.
        """
        return self.pre_fc(self.encoder(inp))

    def meta_forward(self, data_shot, label_shot, data_query):
        """The function to forward meta-train phase.
        Args:
          data_shot: train images for the task
          label_shot: train labels for the task
          data_query: test images for the task.
        Returns:
          logits_q: the predictions for the test samples.
        """
        embedding_query = self.encoder(data_query)
        embedding_shot = self.encoder(data_shot)
        logits = self.base_learner(embedding_shot)
        loss = F.cross_entropy(logits, label_shot)
        grad = torch.autograd.grad(loss, self.base_learner.parameters())
        fast_weights = list(map(lambda p: p[1] - self.update_lr * p[0], zip(grad, self.base_learner.parameters())))
        logits_q = self.base_learner(embedding_query, fast_weights)

        for _ in range(1, self.update_step):
            logits = self.base_learner(embedding_shot, fast_weights)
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


valset = load_pre_data()[1]
val_sampler = CategoriesSampler(getlabel(valset), 100, 5, 16)
val_loader = DataLoader(dataset=valset, batch_sampler=val_sampler, num_workers=8, pin_memory=True)
model = MtlLearner(mode='preval', num_classes=11)
model.to("cuda")
label = torch.arange(5).repeat(15)
losses = []
if torch.cuda.is_available():
    label = label.type(torch.cuda.LongTensor)
else:
    label = label.type(torch.LongTensor)
label_shot = torch.arange(5).repeat(1)
if torch.cuda.is_available():
    label_shot = label_shot.type(torch.cuda.LongTensor)
else:
    label_shot = label_shot.type(torch.LongTensor)
for i, batch in enumerate(val_loader, 1):
    data, _ = [_.cuda() for _ in batch]
    p = 5
    data_shot, data_query = data[:p], data[p:]
    logits = model((data_shot, label_shot, data_query))
    loss = F.cross_entropy(logits, label)
    losses.append(loss)
print(losses)