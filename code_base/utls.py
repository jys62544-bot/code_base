import os
import time
import pprint
import torch
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from mtl import MtlLearner
import seaborn as sns


def ensure_path(path):
    """The function to make log path.
    Args:
      path: the generated saving path.
    """
    if os.path.exists(path):
        pass
    else:
        os.mkdir(path)


class Averager():
    """The class to calculate the average."""

    def __init__(self):
        self.n = 0
        self.v = 0

    def add(self, x):
        self.v = (self.v * self.n + x) / (self.n + 1)
        self.n += 1

    def item(self):
        return self.v


def count_acc(logits, label):
    """The function to calculate the .
    Args:
      logits: input logits.
      label: ground truth labels.
    Return:
      The output accuracy.
    """
    pred = F.softmax(logits, dim=1).argmax(dim=1)
    if torch.cuda.is_available():
        return (pred == label).type(torch.cuda.FloatTensor).mean().item()
    return (pred == label).type(torch.FloatTensor).mean().item()


class Timer():
    """The class for timer."""

    def __init__(self):
        self.o = time.time()

    def measure(self, p=1):
        x = (time.time() - self.o) / p
        x = int(x)
        if x >= 3600:
            return '{:.1f}h'.format(x / 3600)
        if x >= 60:
            return '{}m'.format(round(x / 60))
        return '{}s'.format(x)


_utils_pp = pprint.PrettyPrinter()


def pprint(x):
    _utils_pp.pprint(x)


def compute_confidence_interval(data):
    """The function to calculate the .
    Args:
      data: input records
      label: ground truth labels.
    Return:
      m: mean value
      pm: confidence interval.
    """
    a = 1.0 * np.array(data)
    m = np.mean(a)
    std = np.std(a)
    pm = 1.96 * (std / np.sqrt(len(a)))
    return m, pm


def plot_confusion_matrix(cm, title='Confusion matrix', cmap=plt.cm.Blues, labels=[], save_filename=None):
    plt.figure(figsize=(8, 6))
    # plt.imshow(cm, interpolation='nearest', cmap=cmap,vmax=1,vmin=0)

    sns.heatmap(data=cm, cmap=cmap, annot=True, vmax=1, vmin=0, xticklabels=labels, yticklabels=labels)
    font1 = {'family': 'Times New Roman', 'weight': 'normal', 'size': 14}
    plt.title(title, fontdict=font1)

    # plt.colorbar()
    # tick_marks = np.arange(len(labels))
    # plt.xticks(tick_marks, labels, rotation=45)
    # plt.yticks(tick_marks, labels)
    # plt.tight_layout()

    plt.ylabel('True label', fontdict=font1)
    plt.xlabel('Predicted label', font1)
    if save_filename is not None:
        plt.savefig(save_filename)
    # plt.show()
    plt.close()
