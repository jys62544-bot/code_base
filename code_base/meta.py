import os.path as osp
import os
import tqdm
import torch
import torch.nn.functional as F
import numpy as np
import h5py
from torch.utils.data import DataLoader
from dataload import CategoriesSampler
from mtl import MtlLearner
import matplotlib.pyplot as plt
from utls import Averager, Timer, count_acc, ensure_path, compute_confidence_interval, plot_confusion_matrix
from tensorboardX import SummaryWriter
from dataload_2018 import getlabel, loaddata, train_dataset, test_dataset
import json
import pickle as pk
from poutyne.framework import Model

class MetaTrainer(object):
    """The class that contains the code for the meta-train phase and meta-eval phase."""
    def __init__(self, args):
        # Set the folder to save the records and checkpoints
        log_base_dir = './logs/'
        if not osp.exists(log_base_dir):
            os.mkdir(log_base_dir)
        meta_base_dir = osp.join(log_base_dir, 'nmeta')
        if not osp.exists(meta_base_dir):
            os.mkdir(meta_base_dir)
        
        save_path2 = 'shot' + str(args.shot) + '_way'+str(args.way) + '_query' + str(args.train_query) + \
            '_step' + str(args.step_size) + '_gamma' + str(args.gamma) + '_lr1' + str(args.meta_lr1) + '_lr2' + str(args.meta_lr2) + \
            '_batch' + str(args.num_batch) + '_maxepoch' + str(args.max_epoch) + \
            '_baselr' + str(args.base_lr) + '_updatestep' + str(args.update_step) + \
            '_stepsize' + str(args.step_size) + '_' + args.meta_label
        args.save_path = meta_base_dir  + '/'+save_path2
        ensure_path(args.save_path)

        # Set args to be shareable in the class
        self.args = args

        # Load meta-train set
        self.trainset = loaddata(train_dataset)
        self.train_sampler = CategoriesSampler(getlabel(self.trainset), self.args.num_batch, self.args.way, self.args.shot + self.args.train_query)
        self.train_loader = DataLoader(dataset=self.trainset, batch_sampler=self.train_sampler, num_workers=24, pin_memory=True)

        # Load meta-val set
        self.valset = loaddata(test_dataset)
        self.val_sampler = CategoriesSampler(getlabel(self.valset), 600, self.args.way, self.args.shot + self.args.val_query)
        self.val_loader = DataLoader(dataset=self.valset, batch_sampler=self.val_sampler, num_workers=24, pin_memory=True)
        
        # Build meta-transfer learning model
        self.model = MtlLearner(self.args)

        # Set optimizer 
        self.optimizer = torch.optim.Adam([{'params': filter(lambda p: p.requires_grad, self.model.encoder.parameters())}, \
            {'params': self.model.base_learner.parameters(), 'lr': self.args.meta_lr2}], lr=self.args.meta_lr1)
        # Set learning rate scheduler 
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=self.args.step_size, gamma=self.args.gamma)

        # load pretrained model without FC classifier
        self.model_dict = self.model.state_dict()
        if self.args.init_weights is not None:
            pretrained_dict = torch.load(self.args.init_weights)['params']
        else:
            pre_base_dir = osp.join(log_base_dir, 'pre')
            
            pre_save_path2 = 'batchsize' + str(args.pre_batch_size) + '_lr' + str(args.pre_lr) + '_gamma' + str(args.pre_gamma) + '_step' + \
                str(args.pre_step_size) + '_maxepoch' + str(args.pre_max_epoch)
            pre_save_path = pre_base_dir + '/' + pre_save_path2
            pretrained_dict = torch.load(osp.join(pre_save_path, 'max_acc.pth'))['params']
        pretrained_dict = {'encoder.'+k: v for k, v in pretrained_dict.items()}
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in self.model_dict}
        print(pretrained_dict.keys())
        self.model_dict.update(pretrained_dict)
        self.model.load_state_dict(self.model_dict)    

        # Set model to GPU
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            self.model = self.model.cuda()
        
    def save_model(self, name):
        """The function to save checkpoints.
        Args:
          name: the name for saved checkpoint
        """  
        torch.save(dict(params=self.model.state_dict()), osp.join(self.args.save_path, name + '.pth'))           

    def train(self):
        """The function for the meta-train phase."""
        # Set the meta-train log
        trlog = {}
        trlog['args'] = vars(self.args)
        trlog['train_loss'] = []
        trlog['val_loss'] = []
        trlog['train_acc'] = []
        trlog['val_acc'] = []
        trlog['max_acc'] = 0.0
        trlog['max_acc_epoch'] = 0

        # Set the timer
        timer = Timer()
        # Set global count to zero
        global_count = 0
        # Set tensorboardX
        writer = SummaryWriter(comment=self.args.save_path)


        # Generate the labels for train set of the episodes
        label_shot = torch.arange(self.args.way).repeat(self.args.shot)
        if torch.cuda.is_available():
            label_shot = label_shot.type(torch.cuda.LongTensor)
        else:
            label_shot = label_shot.type(torch.LongTensor)

        # Start meta-train
        for epoch in range(1, self.args.max_epoch + 1):
            # Update learning rate
            # Set the model to train mode
            self.model.train()
            
            # 【重要修改】强制冻结 Encoder 中的 BN 层
            # 解决 5-way 1-shot (Batch=5) 导致的统计量崩溃问题
            # 这样 Encoder 会使用预训练阶段学到的全局均值和方差，而不是当前极其不稳定的 Batch 统计量
            for m in self.model.encoder.modules():
                if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                    m.eval()
            
            # Set averager classes to record training losses and accuracies
            train_loss_averager = Averager()
            train_acc_averager = Averager()
            # Generate the labels for test set of the episodes during meta-train updates
            label = torch.arange(self.args.way).repeat(self.args.train_query)
            if torch.cuda.is_available():
                label = label.type(torch.cuda.LongTensor)
            else:
                label = label.type(torch.LongTensor)
                
            # 【重要修改】启用 1-shot Mixup
            # 原代码可能禁用了 shot<=1 的情况，现在始终允许，只要 args 设置了 alpha
            mixup_alpha = getattr(self.args, 'mixup_alpha', 0.2)
            polar_mixup_alpha = getattr(self.args, 'polar_mixup_alpha', 0.2)

            # Using tqdm to read samples from train loader
            tqdm_gen = tqdm.tqdm(self.train_loader)
            for i, batch in enumerate(tqdm_gen, 1):
                # Update global count number 
                global_count = global_count + 1
                if torch.cuda.is_available():
                    data, _ = [_.cuda() for _ in batch]
                else:
                    data = batch[0]
                abb = self.args.shot * self.args.way

                data_shot, data_query = data[:abb], data[abb:]
                # Output logits for model (传入 mixup_alpha 和 polar_mixup_alpha)
                logits = self.model((data_shot, label_shot, data_query), mixup_alpha=mixup_alpha, polar_mixup_alpha=polar_mixup_alpha)
                # Calculate meta-train loss
                loss = F.cross_entropy(logits, label)
                # Calculate meta-train accuracy
                acc = count_acc(logits, label)
                # Write the tensorboardX records
                writer.add_scalar('data/loss', float(loss), global_count)
                writer.add_scalar('data/acc', float(acc), global_count)
                # Print loss and accuracy for this step
                tqdm_gen.set_description('Epoch {}, Loss={:.4f} Acc={:.4f}'.format(epoch, loss.item(), acc))

                # Add loss and accuracy for the averagers
                train_loss_averager.add(loss.item())
                train_acc_averager.add(acc)

                # Loss backwards and optimizer updates
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            self.lr_scheduler.step()
            # Update the averagers
            train_loss_averager = train_loss_averager.item()
            train_acc_averager = train_acc_averager.item()

            # Start validation for this epoch, set model to eval mode
            self.model.eval()

            # Set averager classes to record validation losses and accuracies
            val_loss_averager = Averager()
            val_acc_averager = Averager()

            # Generate the labels for test set of the episodes during meta-val for this epoch
            label = torch.arange(self.args.way).repeat(self.args.val_query)
            if torch.cuda.is_available():
                label = label.type(torch.cuda.LongTensor)
            else:
                label = label.type(torch.LongTensor)
                
            # Print previous information
            if epoch % 5 == 0:
                print('Best Epoch {}, Best Val Acc={:.4f}'.format(trlog['max_acc_epoch'], trlog['max_acc']))
            # Run meta-validation
            for i, batch in enumerate(self.val_loader, 1):
                if torch.cuda.is_available():
                    data, _ = [_.cuda() for _ in batch]
                else:
                    data = batch[0]
                p = self.args.shot * self.args.way
                data_shot, data_query = data[:p], data[p:]
                # 验证阶段不传 mixup_alpha，确保使用原始数据评估
                logits = self.model((data_shot, label_shot, data_query))
                loss = F.cross_entropy(logits, label)
                acc = count_acc(logits, label)

                val_loss_averager.add(loss.item())
                val_acc_averager.add(acc)

            # Update validation averagers
            val_loss_averager = val_loss_averager.item()
            val_acc_averager = val_acc_averager.item()
            # Write the tensorboardX records
            writer.add_scalar('data/val_loss', float(val_loss_averager), epoch)
            writer.add_scalar('data/val_acc', float(val_acc_averager), epoch)       
            # Print loss and accuracy for this epoch
            print('Epoch {}, Val, Loss={:.4f} Acc={:.4f}'.format(epoch, val_loss_averager, val_acc_averager))

            # Update best saved model
            if val_acc_averager > trlog['max_acc']:
                trlog['max_acc'] = val_acc_averager
                trlog['max_acc_epoch'] = epoch
                self.save_model('max_acc')
            # Save model every 10 epochs
            if epoch % 5 == 0:
                self.save_model('epoch'+str(epoch))

            # Update the logs
            trlog['train_loss'].append(train_loss_averager)
            trlog['train_acc'].append(train_acc_averager)
            trlog['val_loss'].append(val_loss_averager)
            trlog['val_acc'].append(val_acc_averager)

            # Save log
            torch.save(trlog, osp.join(self.args.save_path, 'trlog'))

            if epoch % 5 == 0:
                print('Running Time: {}, Estimated Time: {}'.format(timer.measure(), timer.measure(epoch / self.args.max_epoch)))

        writer.close()
    
    def eval(self):
        """The function for the meta-eval phase."""
        # Load the logs
        trlog = torch.load(osp.join(self.args.save_path, 'trlog'))

        
        # Load meta-test set
        # f=open('mnt\MTL\RML2016.10a_dict.pkl','rb')
        # Xd=pk.load(f,encoding='latin1')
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

        
        
        with h5py.File('/root/MTL_code/codev2/mnt/MTL/2018.01/GOLD_XYZ_OSC.0001_1024.hdf5', 'r') as h5file:
            X_ = h5file['X'][:]  # [samples, features, IQ]
            X_ = np.transpose(X_, (0, 2, 1))
            Y_ = h5file['Y'][:]  # [samples, num_classes]
            Z_ = h5file['Z'][:]  # [samples, 1]
            
        '''
        X__, Y__, Z__ = [], [], []
        for ii in range(24):
            for jj in range(26):
                X__.append(X_[(ii*26+jj)*4096:(ii*26+jj)*4096+2500])
                Y__.append(Y_[(ii*26+jj)*4096:(ii*26+jj)*4096+2500])
                Z__.append(Z_[(ii*26+jj)*4096:(ii*26+jj)*4096+2500])
        X__ = np.vstack(X__)
        Y__ = np.vstack(Y__)
        Z__ = np.vstack(Z__)
        # 将Y_的独热编码转换为类别索引
        Y__indices = np.argmax(Y__, axis=1)

        # 根据类别索引获取调制类型名称
        Y__names = [MODULATIONS_zhuanhuan[yi] for yi in Y__indices]

        # 创建标签列表，每个元素是一个 (调制方式, 信噪比索引) 元组
        labels = [(Y__names[i], Z__[i][0]) for i in range(len(Y__names))]
        '''
        
         # 将Y_的独热编码转换为类别索引
        Y_indices = np.argmax(Y_, axis=1)
        Y_indices = Y_indices.tolist()
        # 根据类别索引获取调制类型名称
        Y_names = [MODULATIONS_zhuanhuan[yi] for yi in Y_indices]
        # 创建标签列表，每个元素是一个 (调制方式, 信噪比索引) 元组
        labels = [(Y_names[i], Z_[i][0]) for i in range(len(Y_names))]
        
        
        #10-7-7_3划分
        mods = [
            '8ASK',
            '128APSK',
            '32PSK',
            'OQPSK',
            '256QAM',
            'FM',
            'AM-DSB-SC',
            'OTFS'
        ]
        
        '''
        mods = [
        # 根据RML2018的实际调制方式填充
        '128QAM',
        'AM-SSB-WC',
        'FM',
        'OQPSK',
        'GMSK',
        #'128APSK': 5,
        #'BPSK': 6,
        ]
        '''
        
        #snrs = [-20, -18, -16, -14, -12, -10, -8, -6, -4, -2,0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
        snrs = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
        X = []  
        lbl = []
        for mod in mods:
            for snr in snrs:
                index = [i for i, (mod1, snr1) in enumerate(labels) if mod1 == mod and snr1 == snr]
                X.append(X_[index])
                for i in range(len(index)):  lbl.append((mod,snr))
        X = np.vstack(X)
        n_examples=X.shape[0]
        n_train=n_examples
        test_idx = np.random.choice(range(0,n_examples), size=int(n_train), replace=False)
        X_test=X[test_idx]
        def to_onehot(yy):
            yy1 = torch.zeros([len(yy), max(yy)+1])
            yy1[torch.arange(len(yy)), yy] = 1
            return yy1
        Y_test = list(map(lambda x: mods.index(lbl[x][0]), test_idx))
        Y_test_onehot = to_onehot(list(map(lambda x: mods.index(lbl[x][0]), test_idx)))
        
        classes = mods
        acc={}
        acc_MTL={}


        
        # Set test accuracy recorder
        test_acc_record = np.zeros((600,))
        

        # Load model for meta-test phase
        if self.args.eval_weights is not None:
            self.model.load_state_dict(torch.load(self.args.eval_weights)['params'])
        else:
            self.model.load_state_dict(torch.load(osp.join(self.args.save_path, 'max_acc' + '.pth'))['params'])
        # Set model to eval mode
        self.model.eval()

        # Set accuracy averager
        ave_acc = Averager()
        label = torch.arange(self.args.way).repeat(self.args.val_query)
        if torch.cuda.is_available():
            label = label.type(torch.cuda.LongTensor)
        else:
            label = label.type(torch.LongTensor)
        label_shot = torch.arange(self.args.way).repeat(self.args.shot)
        if torch.cuda.is_available():
            label_shot = label_shot.type(torch.cuda.LongTensor)
        else:
            label_shot = label_shot.type(torch.LongTensor)
            
        # Start meta-test
        
        
        for jj in range(16):
            jjj = jj
            snr=snrs[jjj]
            test_SNRs = [lbl[x][1] for x in test_idx]
            test_X_i = X_test[np.where(np.array(test_SNRs)==snr)]
            test_Y_i = Y_test_onehot[np.where(np.array(test_SNRs)==snr)]

            X_test_re=test_X_i.reshape(test_X_i.shape[0],1,2,1024)
            X_test_tensor=torch.Tensor(X_test_re)

            # Y_test_tensor=torch.tensor(test_Y_i, dtype=torch.long)
            Y_test_tensor = test_Y_i.clone().detach().to(dtype=torch.long)

            Y_test_tensor_n=torch.topk(Y_test_tensor, 1)[1].squeeze(1)
            test_dataset=torch.utils.data.TensorDataset(X_test_tensor,Y_test_tensor_n)
            sampler = CategoriesSampler(Y_test_tensor_n, 1000, self.args.way, self.args.shot + self.args.val_query)
            loader = DataLoader(test_dataset, batch_sampler=sampler, num_workers=16, pin_memory=True)
            test_Y_i_hat=[]
            label_test=[]
            label_ture=[]
            for i, batch in enumerate(loader, 1):
                if torch.cuda.is_available():
                    data, _ = [_.cuda() for _ in batch]
                else:
                    data = batch[0]
                #
                label_zhenshi = batch[1][0:5]
                
                k = self.args.way * self.args.shot
                data_shot, data_query = data[:k], data[k:]
                logits = self.model((data_shot, label_shot, data_query))
                with torch.no_grad():
                    label_hot = to_onehot(label)
                    label_shot = label_shot
                    pred = F.softmax(logits, dim=1)
                    pred=pred.to('cpu')
                    test_Y_i_hat.append(pred)
                    label_test.append(label_hot)
                    #
                    label_ture.append(label_zhenshi)
                    
            label_test_hat=torch.vstack(label_test)
            #
            label_ture_hat = torch.vstack(label_ture)
            #lable_ture_hat = lable_ture_hat.flatten().unsqueeze(1)  # 结果是 (N*125, 1)
            print(label_ture_hat.shape)
            print(label_ture_hat.dtype)
            print(label_test_hat.shape)
            test_Y_i_hat_hat=torch.vstack(test_Y_i_hat)
            conf = np.zeros([len(classes), len(classes)])
            confnorm = np.zeros([len(classes), len(classes)])
            
            #for i in range(0, test_X_i.shape[0]):
            for i in range(0, label_test_hat.shape[0]):
                j = list(label_test_hat[i, :]).index(1)
                k = int(torch.argmax(test_Y_i_hat_hat[i, :]))
                row_index = int(label_ture_hat[i//125, j].item())
                col_index = int(label_ture_hat[i//125, k].item())
                conf[row_index, col_index] += 1
                #hang = int(i//125)
                #conf[label_ture_hat[hang,j],label_ture_hat[hang,k]]+=1
                #conf[j, k] += 1
            for i in range(0, len(classes)):
                confnorm[i, :] = conf[i, :] / np.sum(conf[i, :])


            save_svg_path = f'confusion_matrix/5way_1shot_snr={snr}.svg'
            plot_confusion_matrix(confnorm, labels=classes, title="Confusion Matrix (SNR=%d)" % (snr), save_filename=save_svg_path)


            '''
            # 绘制混淆矩阵
            ConfusionMatrixDisplay(confusion_matrix=confnorm, display_labels=classes).plot(cmap=plt.cm.Blues)
            plt.title(f"Confusion Matrix (SNR={snr})")
            # 动态生成保存路径
            save_svg_path = f'confusion_matrix/5way_5shot_snr={snr}.svg'
            # 保存图像为 SVG 格式
            plt.savefig(save_svg_path)
            # 关闭当前图像
            plt.close()
            '''


            cor = np.sum(np.diag(conf))
            ncor = np.sum(conf) - cor
            print ("Overall Accuracy: ", cor / (cor + ncor))
            if snr == snrs[0]:
                with open('acc_baocun/5way_1shot_acc.txt', 'w') as file:
                    file.write(f'{cor / (cor + ncor)}\n')

                print("数据已成功写入到 5way_1shot_acc.txt")
            else:
                with open('acc_baocun/5way_1shot_acc.txt', 'a') as file:
                    file.write(f'{cor / (cor + ncor)}\n')

                print("数据已成功追加写入到 5way_1shot_acc.txt")