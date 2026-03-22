import h5py
import numpy as np
import torch
from tqdm import tqdm
from itertools import product
from typing import List, Dict, Tuple
import os
import gc
import itertools


def getlabel(datas):
    label = []

    for batch_idx, (data, target) in enumerate(datas):
        label.append(target)

    return label


def loaddata(data_in):
    dataset = data_in()

    return dataset


class CategoriesSampler():
    """The class to generate episodic data"""

    def __init__(self, label, n_batch, n_cls, n_per):
        self.n_batch = n_batch
        self.n_cls = n_cls
        self.n_per = n_per

        label = np.array(label)
        self.m_ind = []
        for i in range(max(label) + 1):
            ind = np.argwhere(label == i).reshape(-1)
            ind = torch.from_numpy(ind)
            self.m_ind.append(ind)

    def __len__(self):
        return self.n_batch

    def __iter__(self):
        for i_batch in range(self.n_batch):
            batch = []
            classes = torch.randperm(len(self.m_ind))[:self.n_cls]
            for c in classes:
                l = self.m_ind[c]
                pos = torch.randperm(len(l))[:self.n_per]
                batch.append(l[pos])
            batch = torch.stack(batch).t().reshape(-1)
            yield batch


class train_dataset(torch.utils.data.Dataset):
    MODULATIONS_zhuanhuan = {
        0: 'OOK',
        1: '4ASK',
        2: '8ASK',
        3: 'BPSK',
        4: 'QPSK',
        5: '8PSK',
        6: '16PSK',
        7: '32PSK',
        8: '16APSK',
        9: '32APSK',
        10: '64APSK',
        11: '128APSK',
        12: '16QAM',
        13: '32QAM',
        14: '64QAM',
        15: '128QAM',
        16: '256QAM',
        17: 'AM-SSB-WC',
        18: 'AM-SSB-SC',
        19: 'AM-DSB-WC',
        20: 'AM-DSB-SC',
        21: 'FM',
        22: 'GMSK',
        23: 'OQPSK',
    }

    # 10-7-7_3划分
    MODULATIONS = {
        'OOK': 0,
        '64QAM': 1,
        'BPSK': 2,
        'QPSK': 3,
        '32APSK': 4,
        '16APSK': 5,
        'AM-DSB-WC': 6,
        '16QAM': 7,
        '32QAM': 8,
        'AM-SSB-SC': 9,
    }
    # SNRS = [-20, -18, -16, -14, -12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
    SNRS = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
    modulations = MODULATIONS
    snrs = SNRS

    def __init__(self, data_dir: str = "/root/MTL_code/codev2/mnt/MTL/2018.01",
                 file_name: str = "GOLD_XYZ_OSC.0001_1024.hdf5"):
        self.file_name = file_name
        self.data_dir = data_dir
        self.n_classes = len(self.modulations)
        self.X, self.label = self.load_data()
        # 假设gc是Python的垃圾回收模块，但实际上Python中没有gc.collect()的用法
        # gc.collect()  # 调用垃圾回收（如果需要）

    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        with h5py.File(os.path.join(self.data_dir, self.file_name), 'r') as h5file:
            X_ = h5file['X'][:]  # [samples, features, IQ]
            X_ = np.transpose(X_, (0, 2, 1))
            Y_ = h5file['Y'][:]  # [samples, num_classes]
            Z_ = h5file['Z'][:]  # [samples, 1]
        '''
        X__, Y__, Z__ = [], [], []
        for ii in range(24):
            for jj in range(26):
                X__.append(X_[(ii*26+jj)*4096:(ii*26+jj)*4096+4095])
                Y__.append(Y_[(ii*26+jj)*4096:(ii*26+jj)*4096+4095])
                Z__.append(Z_[(ii*26+jj)*4096:(ii*26+jj)*4096+4095])
        X__ = np.vstack(X__)
        Y__ = np.vstack(Y__)
        Z__ = np.vstack(Z__)
        # 将Y_的独热编码转换为类别索引
        Y__indices = np.argmax(Y__, axis=1)

        # 根据类别索引获取调制类型名称
        Y__names = [self.MODULATIONS_zhuanhuan[yi] for yi in Y__indices]

        # 创建标签列表，每个元素是一个 (调制方式, 信噪比索引) 元组
        labels = [(Y__names[i], Z__[i][0]) for i in range(len(Y__names))]
        '''

        # 将Y_的独热编码转换为类别索引
        Y_indices = np.argmax(Y_, axis=1)
        Y_indices = Y_indices.tolist()
        # 根据类别索引获取调制类型名称
        Y_names = [self.MODULATIONS_zhuanhuan[yi] for yi in Y_indices]
        # 创建标签列表，每个元素是一个 (调制方式, 信噪比索引) 元组
        labels = [(Y_names[i], Z_[i][0]) for i in range(len(Y_names))]

        X, label = [], []
        print("Processing dataset")
        for mod, snr in tqdm(list(product(self.modulations.keys(), self.snrs))):
            # 找到特定(mod, snr)组合的索引
            index = [i for i, (mod1, snr1) in enumerate(labels) if mod1 == mod and snr1 == snr]
            # 尝试从data中获取对应调制方式和信噪比的数据
            X.append(X_[index])

            for i in range(len(index)):
                label.append((mod, snr))
        # 确保X是NumPy数组
        X = np.vstack(X)

        return X, label

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """ Load a batch of input and labels """
        x, (mod, snr) = self.X[idx], self.label[idx]
        label = self.modulations[mod]
        x, label = torch.from_numpy(x), torch.tensor(label, dtype=torch.long)
        x = x.to(torch.float).unsqueeze(0)
        return x, label

    def __len__(self) -> int:
        return self.X.shape[0]

    def get_signals(self, mod: List[str] = None, snr: List[int] = None) -> Dict:
        """ Return signals of a certain modulation or signal-to-noise ratio """

        # If None then it means all mods or snrs
        if mod is None:
            modulations = self.modulations.copy()
        if snr is None:
            snrs = self.snrs.copy()

        # If single mod or snr then convert to list to make iterable
        if not isinstance(mod, List):
            modulations = [mod]
        if not isinstance(snr, List):
            snrs = [snr]

        # Aggregate signals into a dictionary
        X = {}
        for mod, snr in list(itertools.product(modulations, snrs)):
            X[(mod, snr)] = []
            for idx, (m, s) in enumerate(self.label):
                if m == mod and s == snr:
                    X[(mod, snr)].append(np.expand_dims(self.X[idx, ...], axis=0))

            X[(mod, snr)] = np.concatenate(X[(mod, snr)], axis=0)

        return X


class test_dataset(torch.utils.data.Dataset):
    MODULATIONS_zhuanhuan = {
        0: 'OOK',
        1: '4ASK',
        2: '8ASK',
        3: 'BPSK',
        4: 'QPSK',
        5: '8PSK',
        6: '16PSK',
        7: '32PSK',
        8: '16APSK',
        9: '32APSK',
        10: '64APSK',
        11: '128APSK',
        12: '16QAM',
        13: '32QAM',
        14: '64QAM',
        15: '128QAM',
        16: '256QAM',
        17: 'AM-SSB-WC',
        18: 'AM-SSB-SC',
        19: 'AM-DSB-WC',
        20: 'AM-DSB-SC',
        21: 'FM',
        22: 'GMSK',
        23: 'OQPSK',
    }

    # 10-7-7_3划分
    MODULATIONS = {
        '4ASK': 0,
        '16PSK': 1,
        '64APSK': 2,
        '128QAM': 3,
        '8PSK': 4,
        'AM-SSB-WC': 5,
        'GMSK': 6,
        'OFDM': 7,
    }
    # SNRS = [-20, -18, -16, -14, -12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
    SNRS = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
    modulations = MODULATIONS
    snrs = SNRS

    def __init__(self, data_dir: str = "/root/MTL_code/codev2/mnt/MTL/2018.01/",
                 file_name: str = "GOLD_XYZ_OSC.0001_1024.hdf5"):
        self.file_name = file_name
        self.data_dir = data_dir
        self.n_classes = len(self.modulations)
        self.X, self.label = self.load_data()
        # 假设gc是Python的垃圾回收模块，但实际上Python中没有gc.collect()的用法
        # gc.collect()  # 调用垃圾回收（如果需要）

    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        with h5py.File(os.path.join(self.data_dir, self.file_name), 'r') as h5file:
            X_ = h5file['X'][:]  # [samples, features, IQ]
            X_ = np.transpose(X_, (0, 2, 1))
            Y_ = h5file['Y'][:]  # [samples, num_classes]
            Z_ = h5file['Z'][:]  # [samples, 1]

        '''
        X__, Y__, Z__ = [], [], []
        for ii in range(24):
            for jj in range(26):
                X__.append(X_[(ii*26+jj)*4096:(ii*26+jj)*4096+4095])
                Y__.append(Y_[(ii*26+jj)*4096:(ii*26+jj)*4096+4095])
                Z__.append(Z_[(ii*26+jj)*4096:(ii*26+jj)*4096+4095])
        X__ = np.vstack(X__)
        Y__ = np.vstack(Y__)
        Z__ = np.vstack(Z__)
        # 将Y_的独热编码转换为类别索引
        Y__indices = np.argmax(Y__, axis=1)
        # 根据类别索引获取调制类型名称
        Y__names = [self.MODULATIONS_zhuanhuan[yi] for yi in Y__indices]
        # 创建标签列表，每个元素是一个 (调制方式, 信噪比索引) 元组
        labels = [(Y__names[i], Z__[i][0]) for i in range(len(Y__names))]

        '''
        # 将Y_的独热编码转换为类别索引
        Y_indices = np.argmax(Y_, axis=1)
        Y_indices = Y_indices.tolist()
        # 根据类别索引获取调制类型名称
        Y_names = [self.MODULATIONS_zhuanhuan[yi] for yi in Y_indices]
        # 创建标签列表，每个元素是一个 (调制方式, 信噪比索引) 元组
        labels = [(Y_names[i], Z_[i][0]) for i in range(len(Y_names))]
        X, label = [], []

        print("Processing dataset")
        for mod, snr in tqdm(list(product(self.modulations.keys(), self.snrs))):
            # 找到特定(mod, snr)组合的索引
            index = [i for i, (mod1, snr1) in enumerate(labels) if mod1 == mod and snr1 == snr]
            # 尝试从data中获取对应调制方式和信噪比的数据
            X.append(X_[index])

            for i in range(len(index)):
                label.append((mod, snr))
        # 确保X是NumPy数组
        X = np.vstack(X)

        return X, label

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """ Load a batch of input and labels """
        x, (mod, snr) = self.X[idx], self.label[idx]
        label = self.modulations[mod]
        x, label = torch.from_numpy(x), torch.tensor(label, dtype=torch.long)
        x = x.to(torch.float).unsqueeze(0)
        return x, label

    def __len__(self) -> int:
        return self.X.shape[0]

    def get_signals(self, mod: List[str] = None, snr: List[int] = None) -> Dict:
        """ Return signals of a certain modulation or signal-to-noise ratio """

        # If None then it means all mods or snrs
        if mod is None:
            modulations = self.modulations.copy()
        if snr is None:
            snrs = self.snrs.copy()

        # If single mod or snr then convert to list to make iterable
        if not isinstance(mod, List):
            modulations = [mod]
        if not isinstance(snr, List):
            snrs = [snr]

        # Aggregate signals into a dictionary
        X = {}
        for mod, snr in list(itertools.product(modulations, snrs)):
            X[(mod, snr)] = []
            for idx, (m, s) in enumerate(self.label):
                if m == mod and s == snr:
                    X[(mod, snr)].append(np.expand_dims(self.X[idx, ...], axis=0))

            X[(mod, snr)] = np.concatenate(X[(mod, snr)], axis=0)

        return X

# 使用示例
# data_dir = "mnt/MTL/2018.01"
# dataset = train_dataset(data_dir=data_dir)