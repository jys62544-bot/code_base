import pickle
import numpy as np
import os.path as osp
from torch.utils.data import DataLoader, random_split
from torch.utils.data.sampler import SubsetRandomSampler
from tqdm import tqdm
import torch
import os
import gc
import itertools
from typing import Tuple, List, Dict


class RadioML2016(torch.utils.data.Dataset):
    MODULATIONS = {
    "8PSK": 0,
    "AM-DSB": 1,
    "AM-SSB": 2,
    "BPSK": 3,
    "CPFSK": 4,
    "GFSK": 5,
    "PAM4": 6,
    "QAM16": 7,
    "QAM64": 8,
    "QPSK": 9,
    "WBFM":10
                }
    SNRS = [-20, -18, -16, -14, -12, -10, -8, -6, -4, -2,0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
    
    
    modulations = MODULATIONS
    snrs = SNRS
    def __init__(self,data_dir:str="mnt\MTL",file_name:str="RML2016.10a_dict.pkl"):
        self.file_name = file_name
        self.data_dir = data_dir
        self.n_classes = len(self.modulations)
        self.X, self.label = self.load_data()
        gc.collect()
    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """ Load data from file """
        print("Loading dataset from file...")
        with open(os.path.join(self.data_dir, self.file_name), "rb") as f:
            data = pickle.load(f, encoding="latin1")
        
        X, label = [], []
        print("Processing dataset")
        for mod, snr in tqdm(list(itertools.product(self.modulations, self.snrs))):
            X.append(data[(mod, snr)])

            for i in range(data[(mod, snr)].shape[0]):
                label.append((mod, snr))

        X = np.vstack(X)

        return X, label
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """ Load a batch of input and labels """
        x, (mod, snr) = self.X[idx], self.label[idx]
        label = self.modulations[mod]
        
        x, label= torch.from_numpy(x), torch.tensor(label, dtype=torch.long)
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
            
            X[(mod, snr)] =  np.concatenate(X[(mod, snr)], axis=0)
        

        return X


def getlabel(datas):
    
    label=[]
    
    for batch_idx, (data,target) in enumerate(datas):
        label.append(target)
    
    return label

def load_pre_data():
    dataset = RadioML2016()
    total = len(dataset)
    lengths = [int(len(dataset)*0.7)]
    lengths.append(total - lengths[0])

    train_set, val_set = random_split(dataset, lengths)
    return train_set,val_set


def loaddata(data_in):
    
    dataset=data_in()
    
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

'''
# 验证CategoriesSampler函数
labels = [1, 0, 0, 1, 2, 2, 0, 0, 1, 2]
n_batch = 5
n_cls = 2
n_per = 2

sampler = CategoriesSampler(labels, n_batch, n_cls, n_per)
for batch in sampler:
    print(batch)
'''

class train_dataset(torch.utils.data.Dataset):
    MODULATIONS = {
    "8PSK": 0,
    "AM-DSB": 1,
    "AM-SSB": 2,
    "BPSK": 3,
    #"QAM64": 4,
    #"GFSK": 5,
    
                }
    SNRS = [-20, -18, -16, -14, -12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
    
    
    modulations = MODULATIONS
    snrs = SNRS
    def __init__(self,data_dir:str="mnt\MTL",file_name:str="RML2016.10a_dict.pkl"):
        self.file_name = file_name
        self.data_dir = data_dir
        self.n_classes = len(self.modulations)
        self.X, self.label = self.load_data()
        gc.collect()
    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """ Load data from file """
        print("Loading dataset from file...")
        with open(os.path.join(self.data_dir, self.file_name), "rb") as f:
            data = pickle.load(f, encoding="latin1")
        
        X, label = [], []
        print("Processing dataset")

        for mod, snr in tqdm(list(itertools.product(self.modulations, self.snrs))):
            X.append(data[(mod, snr)])

            for i in range(data[(mod, snr)].shape[0]):
                label.append((mod, snr))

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
            
            X[(mod, snr)] =  np.concatenate(X[(mod, snr)], axis=0)
        

        return X


class test_dataset(torch.utils.data.Dataset):
    MODULATIONS = {

    "QAM64": 0,
    "GFSK": 1,
    "PAM4": 2,
    #"QAM16": 3,

                }
    SNRS = [-20, -18, -16, -14, -12, -10, -8, -6, -4, -2,0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
    
    
    modulations = MODULATIONS
    snrs = SNRS
    def __init__(self,data_dir:str="mnt\MTL",file_name:str="RML2016.10a_dict.pkl"):
        self.file_name = file_name
        self.data_dir = data_dir
        self.n_classes = len(self.modulations)
        self.X, self.label = self.load_data()
        gc.collect()
    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """ Load data from file """
        print("Loading dataset from file...")
        with open(os.path.join(self.data_dir, self.file_name), "rb") as f:
            data = pickle.load(f, encoding="latin1")
        
        X, label = [], []
        print("Processing dataset")
        for mod, snr in tqdm(list(itertools.product(self.modulations, self.snrs))):
            X.append(data[(mod, snr)])

            for i in range(data[(mod, snr)].shape[0]):
                label.append((mod, snr))

        X = np.vstack(X)

        return X, label
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """ Load a batch of input and labels """
        x, (mod, snr) = self.X[idx], self.label[idx]
        label = self.modulations[mod]
        x, label= torch.from_numpy(x), torch.tensor(label, dtype=torch.long)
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
            
            X[(mod, snr)] =  np.concatenate(X[(mod, snr)], axis=0)
        

        return X


