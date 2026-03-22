import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from conv2d_mtl import Conv2dMtl, Conv1dMtl
import numpy as np

def conv(in_channels, out_channels, kernel_size, padding=0, groups=1, stride=1, bias=False, dilation=1):
    """标准2D卷积"""
    return nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                     padding=padding, groups=groups, bias=bias, dilation=dilation)


def convmtl(in_channels, out_channels, kernel_size, padding=0, groups=1, stride=1, bias=False, dilation=1):
    """MTL 2D卷积（带SS参数）"""
    return Conv2dMtl(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                     padding=padding, groups=groups, bias=bias, dilation=dilation)


# ==================== Manifold Mixup ====================

def mixup_process(x, target, alpha=1.0):
    """
    Manifold Mixup: 在隐藏层混合特征和标签
    
    在特征空间中进行混合，创建更平滑的决策边界，增强模型泛化能力。
    
    Args:
        x: 隐藏特征张量 (B, C, H, W) 或 (B, C)
        target: 标签张量 (B,)
        alpha: Beta分布参数，控制混合程度。alpha=1.0 时为均匀分布
    
    Returns:
        mixed_x: 混合后的特征
        target_a: 原始标签
        target_b: 打乱后的标签
        lam: 混合系数 (0到1之间)
    """
    # 使用Beta分布生成混合系数
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    # 获取batch大小并生成随机排列索引
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    # 混合特征: mixed_x = lam * x + (1 - lam) * x[shuffled]
    mixed_x = lam * x + (1 - lam) * x[index, :]
    
    # 保存原始标签和打乱后的标签
    target_a, target_b = target, target[index]
    
    return mixed_x, target_a, target_b, lam


# ==================== 伪复数 1D 卷积 ====================

class PseudoComplexConv1d(nn.Module):
    """
    伪复数 1D 卷积 — 将 IQ 信号视为复数信号进行卷积。
    
    复数卷积原理:
        输入: x = I + jQ  (实部 I, 虚部 Q)
        权重: W = W_re + jW_im
        输出: W·x = (W_re·I - W_im·Q) + j(W_re·Q + W_im·I)
    
    输出的前 out_channels_half 个通道为 "Latent I" (实部)，
    后 out_channels_half 个通道为 "Latent Q" (虚部)，
    总共输出 2*out_channels_half 个通道。
    
    输入:  (B, 2, 1024)  → I=x[:,0,:], Q=x[:,1,:]
    输出:  (B, 16, 512)  → Latent_I=out[:,:8,:], Latent_Q=out[:,8:,:]
    """
    
    def __init__(self, out_channels_half=8, kernel_size=3, stride=2, padding=1, use_mtl=False):
        super(PseudoComplexConv1d, self).__init__()
        self.out_channels_half = out_channels_half
        
        # 选择卷积类型：MTL模式使用 Conv1dMtl（带SS参数），否则使用 nn.Conv1d
        Conv1d = Conv1dMtl if use_mtl else nn.Conv1d
        
        # 复数卷积核的实部 W_re
        self.conv_real = Conv1d(1, out_channels_half, kernel_size=kernel_size,
                                stride=stride, padding=padding, bias=False)
        # 复数卷积核的虚部 W_im
        self.conv_imag = Conv1d(1, out_channels_half, kernel_size=kernel_size,
                                stride=stride, padding=padding, bias=False)
        
        # 对完整的 16 通道做 BN + 激活
        self.bn = nn.BatchNorm1d(out_channels_half * 2)
        self.act = hswish()
    
    def forward(self, x):
        """
        Args:
            x: (B, 2, 1024) — dim=1: 0=I, 1=Q
        Returns:
            out: (B, 16, 512) — 前 8ch Latent I, 后 8ch Latent Q
        """
        I = x[:, 0:1, :]  # (B, 1, 1024)
        Q = x[:, 1:2, :]  # (B, 1, 1024)
        
        # 复数卷积: W·x = (W_re·I - W_im·Q) + j(W_re·Q + W_im·I)
        latent_I = self.conv_real(I) - self.conv_imag(Q)  # (B, 8, 512)
        latent_Q = self.conv_real(Q) + self.conv_imag(I)  # (B, 8, 512)
        
        out = torch.cat([latent_I, latent_Q], dim=1)  # (B, 16, 512)
        out = self.bn(out)
        out = self.act(out)
        return out


# ==================== Polar Manifold Mixup ====================

def polar_manifold_mixup(latent_x, target, alpha=0.2):
    """
    极坐标流形混合 — 在 PseudoComplexConv1d 输出的潜在空间上操作。
    
    步骤:
      A. 切分 Latent I/Q → 极坐标 (amp, phase)
      B. 单个标量 lam ~ Beta(alpha, alpha)
      C. 幅度线性插值 + 相位环形插值
      D. 转回笛卡尔坐标
    
    Args:
        latent_x: (B, 16, 512) — Stage 1 输出
        target: (B,) — 标签
        alpha: Beta 分布参数
    Returns:
        mixed_x, target_a, target_b, lam
    """
    # 步骤 B: 统一混合系数
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = latent_x.size(0)
    index = torch.randperm(batch_size).to(latent_x.device)
    
    # 步骤 A: 分离与极坐标映射
    latent_I = latent_x[:, :8, :]   # (B, 8, 512)
    latent_Q = latent_x[:, 8:, :]   # (B, 8, 512)
    
    # 幅度: 加 1e-8 防止 sqrt(0) 梯度爆炸
    amp = torch.sqrt(latent_I ** 2 + latent_Q ** 2 + 1e-8)  # (B, 8, 512)
    # 相位: 加 1e-8 防止 atan2(0,0) 梯度 NaN
    #   atan2 梯度公式: ∂/∂y = x/(x²+y²)，当 x=y=0 时为 0/0 = NaN
    #   对 I 加 eps 后：∂/∂y = eps/(eps²+0²) = 1/eps，有限
    phase = torch.atan2(latent_Q, latent_I + 1e-8)             # (B, 8, 512)
    
    amp_j = amp[index]
    phase_j = phase[index]
    
    # 步骤 C: 流形插值
    # 幅度线性插值
    amp_mixed = lam * amp + (1 - lam) * amp_j
    
    # 相位最短路径环形插值: atan2(sin(Δ), cos(Δ)) 保证 Δ ∈ [-π, π]
    delta = torch.atan2(torch.sin(phase_j - phase), torch.cos(phase_j - phase))
    phase_mixed = phase + (1 - lam) * delta
    
    # 步骤 D: 重构笛卡尔空间
    latent_I_mixed = amp_mixed * torch.cos(phase_mixed)  # (B, 8, 512)
    latent_Q_mixed = amp_mixed * torch.sin(phase_mixed)  # (B, 8, 512)
    
    mixed_x = torch.cat([latent_I_mixed, latent_Q_mixed], dim=1)  # (B, 16, 512)
    
    target_a = target
    target_b = target[index]
    
    return mixed_x, target_a, target_b, lam


# ==================== 激活函数 ====================

class hswish(nn.Module):
    """Hard Swish 激活函数"""
    def forward(self, x):
        return x * F.relu6(x + 3, inplace=True) / 6


class hsigmoid(nn.Module):
    """Hard Sigmoid 激活函数"""
    def forward(self, x):
        return F.relu6(x + 3, inplace=True) / 6


# ==================== 空洞卷积时序建模模块 ====================

class DilatedConvBlock(nn.Module):
    """
    空洞卷积块，用于捕获信号的长距离时序依赖性
    
    特点:
    - 多尺度感受野：使用不同膨胀率的卷积层 (1, 2, 4, 8)
    - 高效计算：完全基于卷积，比RNN更快
    - 残差连接：防止梯度消失
    - 门控机制：类似于LSTM的门控单元
    - MTL支持：可以在预训练和元训练模式切换
    
    输入: (B, C, H, W) - 卷积特征图
    输出: (B, C, H, W) - 增强后的特征图
    
    膨胀卷积感受野计算:
    - dilation=1: 感受野=3 (标准卷积)
    - dilation=2: 感受野=5
    - dilation=4: 感受野=9
    - dilation=8: 感受野=17
    总感受野: ~17个时间步
    """
    
    def __init__(self, input_channels, reduction=4, use_mtl=False):
        super(DilatedConvBlock, self).__init__()
        
        self.input_channels = input_channels
        
        # 中间通道数（降维以减少参数）
        mid_channels = max(input_channels // reduction, 16)
        
        # 选择卷积类型
        Conv = convmtl if use_mtl else conv
        
        # ============ 多尺度空洞卷积分支 ============
        # 使用不同的膨胀率捕获不同范围的时序依赖
        
        # Branch 1: dilation=1 (标准卷积，捕获局部依赖)
        self.conv_d1 = nn.Sequential(
            Conv(input_channels, mid_channels, kernel_size=(1, 3), padding=(0, 1), bias=False, dilation=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        
        # Branch 2: dilation=2 (捕获中等范围依赖)
        self.conv_d2 = nn.Sequential(
            Conv(input_channels, mid_channels, kernel_size=(1, 3), padding=(0, 2), bias=False, dilation=(1, 2)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        
        # Branch 3: dilation=4 (捕获更长范围依赖)
        self.conv_d4 = nn.Sequential(
            Conv(input_channels, mid_channels, kernel_size=(1, 3), padding=(0, 4), bias=False, dilation=(1, 4)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        
        # Branch 4: dilation=8 (捕获长距离依赖)
        self.conv_d8 = nn.Sequential(
            Conv(input_channels, mid_channels, kernel_size=(1, 3), padding=(0, 8), bias=False, dilation=(1, 8)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        
        # ============ 特征融合 ============
        # 将多尺度特征融合回原始通道数
        self.fusion = nn.Sequential(
            Conv(mid_channels * 4, input_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(input_channels)
        )
        
        # ============ 门控机制 ============
        # 类似于LSTM的门控单元，控制信息流
        self.gate = nn.Sequential(
            Conv(input_channels, input_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(input_channels),
            nn.Sigmoid()
        )
        
        # ============ 残差连接系数 ============
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) 卷积特征图
        Returns:
            out: (B, C, H, W) 增强后的特征图
        """
        # 保存原始输入用于残差连接
        identity = x
        
        # 多尺度空洞卷积
        d1 = self.conv_d1(x)  # (B, mid_channels, H, W)
        d2 = self.conv_d2(x)  # (B, mid_channels, H, W)
        d4 = self.conv_d4(x)  # (B, mid_channels, H, W)
        d8 = self.conv_d8(x)  # (B, mid_channels, H, W)
        
        # 拼接多尺度特征
        multi_scale = torch.cat([d1, d2, d4, d8], dim=1)  # (B, mid_channels*4, H, W)
        
        # 融合特征
        fused = self.fusion(multi_scale)  # (B, C, H, W)
        
        # 门控机制：决定保留多少新特征
        gate = self.gate(fused)  # (B, C, H, W)
        gated_features = fused * gate  # (B, C, H, W)
        
        # 残差连接
        out = self.gamma * gated_features + identity
        
        return out


# ==================== 原始自注意力 ====================

class Self_Attn_base(nn.Module):
    """原始自注意力层（预训练模式）"""
    def __init__(self, in_dim):
        super(Self_Attn_base, self).__init__()
        self.chanel_in = in_dim
        self.dropout = nn.Dropout(0.1)
        
        # 确保通道数至少为8
        query_channels = max(in_dim // 8, 1)
        
        self.query_conv = conv(in_channels=in_dim, out_channels=query_channels, kernel_size=1)
        self.key_conv = conv(in_channels=in_dim, out_channels=query_channels, kernel_size=1)
        self.value_conv = conv(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        m_batchsize, C, width, height = x.size()
        proj_query = self.query_conv(x).view(m_batchsize, -1, width*height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(m_batchsize, -1, width*height)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        attention = self.dropout(attention)
        proj_value = self.value_conv(x).view(m_batchsize, -1, width*height)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, width, height)
        out = self.gamma * out + x
        return out


class Self_Attn_mtl(nn.Module):
    """原始自注意力层（MTL模式）"""
    def __init__(self, in_dim):
        super(Self_Attn_mtl, self).__init__()
        self.chanel_in = in_dim
        self.dropout = nn.Dropout(0.1)
        
        # 确保通道数至少为8
        query_channels = max(in_dim // 8, 1)
        
        self.query_conv = convmtl(in_channels=in_dim, out_channels=query_channels, kernel_size=1)
        self.key_conv = convmtl(in_channels=in_dim, out_channels=query_channels, kernel_size=1)
        self.value_conv = convmtl(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        m_batchsize, C, width, height = x.size()
        proj_query = self.query_conv(x).view(m_batchsize, -1, width*height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(m_batchsize, -1, width*height)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        attention = self.dropout(attention)
        proj_value = self.value_conv(x).view(m_batchsize, -1, width*height)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, width, height)
        out = self.gamma * out + x
        return out


# ==================== 原始SE模块（SE + Self-Attention） ====================

class SeModule_base(nn.Module):
    """SE通道注意力模块（预训练模式）"""
    def __init__(self, in_size, reduction=4):
        super(SeModule_base, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            conv(in_size, in_size // reduction, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_size // reduction),
            nn.ReLU(inplace=True),
            conv(in_size // reduction, in_size, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_size),
            hsigmoid()
        )
    
    def forward(self, x):
        return x * self.se(x)


class SeModule_mtl(nn.Module):
    """SE通道注意力模块（MTL模式）"""
    def __init__(self, in_size, reduction=4):
        super(SeModule_mtl, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            convmtl(in_size, in_size // reduction, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_size // reduction),
            nn.ReLU(inplace=True),
            convmtl(in_size // reduction, in_size, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_size),
            hsigmoid()
        )
    
    def forward(self, x):
        return x * self.se(x)


# ==================== MobileNetV3 Block ====================

class Block_base(nn.Module):
    """MobileNetV3 Block（预训练模式）"""
    def __init__(self, kernel_size, in_size, expand_size, out_size, nolinear, semodule, stride):
        super(Block_base, self).__init__()
        self.stride = stride
        self.se = semodule

        self.conv1 = conv(in_size, expand_size, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(expand_size)
        self.nolinear1 = nolinear
        self.conv2 = conv(expand_size, expand_size, kernel_size=kernel_size, stride=stride, 
                         padding=kernel_size//2, groups=expand_size, bias=False)
        self.bn2 = nn.BatchNorm2d(expand_size)
        self.nolinear2 = nolinear
        self.conv3 = conv(expand_size, out_size, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_size)

        self.shortcut = nn.Sequential()
        if stride == 1 and in_size != out_size:
            self.shortcut = nn.Sequential(
                conv(in_size, out_size, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_size),
            )

    def forward(self, x):
        out = self.nolinear1(self.bn1(self.conv1(x)))
        out = self.nolinear2(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se is not None:
            out = self.se(out)
        if self.stride == 1:
            out = out + self.shortcut(x)
        return out


class Block_mtl(nn.Module):
    """MobileNetV3 Block（MTL模式）"""
    def __init__(self, kernel_size, in_size, expand_size, out_size, nolinear, semodule, stride):
        super(Block_mtl, self).__init__()
        self.stride = stride
        self.se = semodule

        self.conv1 = convmtl(in_size, expand_size, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(expand_size)
        self.nolinear1 = nolinear
        self.conv2 = convmtl(expand_size, expand_size, kernel_size=kernel_size, stride=stride,
                            padding=kernel_size//2, groups=expand_size, bias=False)
        self.bn2 = nn.BatchNorm2d(expand_size)
        self.nolinear2 = nolinear
        self.conv3 = convmtl(expand_size, out_size, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_size)

        self.shortcut = nn.Sequential()
        if stride == 1 and in_size != out_size:
            self.shortcut = nn.Sequential(
                convmtl(in_size, out_size, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_size),
            )

    def forward(self, x):
        out = self.nolinear1(self.bn1(self.conv1(x)))
        out = self.nolinear2(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se is not None:
            out = self.se(out)
        if self.stride == 1:
            out = out + self.shortcut(x)
        return out


# ==================== 主网络 ====================

class MobileNetV3_Small_mtl(nn.Module):
    """
    改进的 MobileNetV3-Small MTL 特征提取器
    
    架构顺序（先局部后全局）:
    1. PseudoComplexConv1d: 伪复数特征提取 (2→16ch, 前8=LatentI, 后8=LatentQ)
    2. Bottleneck: 局部特征提取 (16→96ch)
    3. Dilated Conv: 多尺度时序建模 (96ch)
    4. Self-Attention: 全局特征建模 (96ch)
    5. Output Conv: 通道扩展 (96→576ch)
    6. Flatten: 展平 (18432维)
    
    Mixup 策略 (训练时 4 选 1):
    - Layer 0 [Polar]: Stage 1 之后做 Polar Manifold Mixup (16ch, 极坐标)
    - Layer 1 [Manifold]: Bottleneck 之后 (96ch)
    - Layer 2 [Manifold]: DilatedConv 之后 (96ch)
    - Layer 3 [Manifold]: Self-Attention 之后 (96ch)
    
    输入: (Batch_Size, 1, 2, 1024)
    输出: (Batch_Size, 18432)
    """
    
    def __init__(self, num_classes=11, mtl=True):
        super(MobileNetV3_Small_mtl, self).__init__()
        
        self.mtl = mtl
        
        # 选择卷积类型和模块
        if mtl:
            self.Conv2d = Conv2dMtl
            self.selfattention = Self_Attn_mtl
            Block = Block_mtl
            SeModule = SeModule_mtl
        else:
            self.Conv2d = nn.Conv2d
            self.selfattention = Self_Attn_base
            Block = Block_base
            SeModule = SeModule_base
        
        # ============ Stage 1: 伪复数特征提取 ============
        # 输入 (B, 1, 2, 1024) → squeeze → (B, 2, 1024) → PseudoComplexConv1d → (B, 16, 512)
        # 前 8ch = Latent I, 后 8ch = Latent Q (BN + HSwish 已内置)
        self.pseudo_complex_conv = PseudoComplexConv1d(
            out_channels_half=8, kernel_size=3, stride=2, padding=1, use_mtl=mtl
        )
        
        # ============ Stage 2: MobileNetV3 Bottleneck (局部特征提取) ============
        self.bneck = nn.Sequential(
            Block(3, 16, 16, 16, nn.ReLU(inplace=True), SeModule(16), 2),
            Block(3, 16, 72, 24, nn.ReLU(inplace=True), None, 2),
            Block(3, 24, 88, 24, nn.ReLU(inplace=True), None, 1),
            Block(5, 24, 96, 40, hswish(), SeModule(40), 2),
            Block(5, 40, 240, 40, hswish(), SeModule(40), 1),
            Block(5, 40, 240, 40, hswish(), SeModule(40), 1),
            Block(5, 40, 120, 48, hswish(), SeModule(48), 1),
            Block(5, 48, 144, 48, hswish(), SeModule(48), 1),
            Block(5, 48, 288, 96, hswish(), SeModule(96), 2),
            Block(5, 96, 576, 96, hswish(), SeModule(96), 1),
            Block(5, 96, 576, 96, hswish(), SeModule(96), 1),
        )
        
        # ============ Stage 3: 空洞卷积 (多尺度时序建模) ============
        # 在Bottleneck输出(96ch)上捕获多尺度时序依赖
        self.dilated_conv = DilatedConvBlock(
            input_channels=96,
            reduction=4,  # 中间通道: max(96//4, 16) = 24
            use_mtl=mtl
        )
        
        # ============ Stage 4: Self-Attention (全局特征建模) ============
        # 在局部+多尺度特征基础上建立全局关联
        # 注意力矩阵: 32×32, Query/Key通道: max(96//8,1) = 12
        self.encoder = self.selfattention(96)
        
        # ============ Stage 5: 输出卷积 (通道扩展) ============
        self.conv2 = self.Conv2d(96, 576, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(576)
        self.hs2 = hswish()
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv1d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, Conv2dMtl):
                pass  # Conv2dMtl 有自己的初始化
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
    
    def forward(self, x, target=None, mixup_alpha=None, polar_mixup_alpha=None):
        """
        前向传播（支持 Manifold Mixup 和 Polar Manifold Mixup）
        
        Args:
            x: 输入张量 (Batch_Size, 1, 2, 1024)
            target: 标签张量 (Batch_Size,)
            mixup_alpha: Manifold Mixup 的 Beta 分布参数
            polar_mixup_alpha: Polar Manifold Mixup 的 Beta 分布参数
        
        Returns:
            训练时使用 Mixup: (out, target_a, target_b, lam)
            否则: out
            
        Mixup 策略 (训练时 4 选 1):
            - Layer 0 [Polar]: Stage 1 之后 Polar Manifold Mixup (16ch, 极坐标)
            - Layer 1 [Manifold]: Bottleneck 之后 (96ch)
            - Layer 2 [Manifold]: DilatedConv 之后 (96ch)
            - Layer 3 [Manifold]: Self-Attention 之后 (96ch)
        """
        # 初始化 Mixup 相关变量
        target_a, target_b, lam = None, None, 1.0
        mixup_layer = -1
        
        # 训练时决定 Mixup 策略
        if self.training and target is not None:
            has_polar = (polar_mixup_alpha is not None and polar_mixup_alpha > 0)
            has_manifold = (mixup_alpha is not None and mixup_alpha > 0)
            
            if has_polar and has_manifold:
                mixup_layer = np.random.randint(0, 4)  # 0=Polar, 1/2/3=Manifold
            elif has_polar:
                mixup_layer = 0  # 仅 Polar
            elif has_manifold:
                mixup_layer = np.random.randint(1, 4)  # 仅 Manifold (1,2,3)
        
        # ============ Stage 1: 伪复数特征提取 ============
        # (B, 1, 2, 1024) → (B, 2, 1024)
        x = x.squeeze(1)
        # (B, 2, 1024) → (B, 16, 512), 前8ch=Latent_I, 后8ch=Latent_Q
        x = self.pseudo_complex_conv(x)
        
        # Layer 0: Polar Manifold Mixup (在极坐标空间混合)
        if mixup_layer == 0:
            x, target_a, target_b, lam = polar_manifold_mixup(
                x, target, polar_mixup_alpha
            )
        
        # (B, 16, 512) → (B, 16, 1, 512) 适配后续 Conv2d
        x = x.unsqueeze(2)
        
        # ============ Stage 2: Bottleneck (局部特征提取) ============
        x = self.bneck(x)           # (B, 96, 1, 32)
        
        # Layer 1: Manifold Mixup
        if mixup_layer == 1:
            x, target_a, target_b, lam = mixup_process(x, target, mixup_alpha)
        
        # ============ Stage 3: 空洞卷积 (多尺度时序建模) ============
        x = self.dilated_conv(x)    # (B, 96, 1, 32)
        
        # Layer 2: Manifold Mixup
        if mixup_layer == 2:
            x, target_a, target_b, lam = mixup_process(x, target, mixup_alpha)
        
        # ============ Stage 4: Self-Attention (全局特征建模) ============
        x = self.encoder(x)         # (B, 96, 1, 32)
        
        # Layer 3: Manifold Mixup
        if mixup_layer == 3:
            x, target_a, target_b, lam = mixup_process(x, target, mixup_alpha)
        
        # ============ Stage 5: 输出卷积 (通道扩展) ============
        x = self.conv2(x)           # (B, 576, 1, 32)
        x = self.bn2(x)
        x = self.hs2(x)
        
        # ============ Stage 6: 展平 ============
        out = x.view(x.size(0), -1)  # (B, 18432)
        
        # 返回值
        if self.training and target is not None and mixup_layer >= 0:
            return out, target_a, target_b, lam
        else:
            return out


# ==================== 辅助函数 ====================

def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 统计各部分参数
    conv_params = 0
    dilated_params = 0
    bn_params = 0
    attention_params = 0
    other_params = 0
    
    for name, param in model.named_parameters():
        if 'dilated_conv' in name.lower():
            dilated_params += param.numel()
        elif 'self_attn' in name.lower() or 'query' in name.lower() or 'key' in name.lower() or 'value' in name.lower():
            attention_params += param.numel()
        elif 'conv' in name.lower() or 'weight' in name.lower():
            conv_params += param.numel()
        elif 'bn' in name.lower():
            bn_params += param.numel()
        else:
            other_params += param.numel()
    
    return {
        'total': total,
        'trainable': trainable,
        'total_M': total / 1e6,
        'trainable_M': trainable / 1e6,
        'dilated_params_M': dilated_params / 1e6,
        'attention_params_M': attention_params / 1e6,
    }


# ==================== 测试代码 ====================

if __name__ == "__main__":
    print("=" * 60)
    print("测试改进的 MobileNetV3-Small MTL")
    print("(PseudoComplexConv1d → Bottleneck → DilatedConv → Self-Attention)")
    print("=" * 60)
    
    # 测试输入
    batch_size = 100
    x = torch.randn(batch_size, 1, 2, 1024)
    print(f"\n输入形状: {x.shape}")
    
    # 测试预训练模式 (mtl=False)
    print("\n[1] 预训练模式 (mtl=False)")
    print("-" * 40)
    model_pretrain = MobileNetV3_Small_mtl(mtl=False)
    model_pretrain.eval()
    
    with torch.no_grad():
        out_pretrain = model_pretrain(x)
    
    stats_pretrain = count_parameters(model_pretrain)
    print(f"输出形状: {out_pretrain.shape}")
    print(f"总参数量: {stats_pretrain['total_M']:.2f} M")
    print(f"可训练参数量: {stats_pretrain['trainable_M']:.2f} M")
    
    # 测试MTL模式 (mtl=True)
    print("\n[2] MTL模式 (mtl=True)")
    print("-" * 40)
    model_mtl = MobileNetV3_Small_mtl(mtl=True)
    model_mtl.eval()
    
    with torch.no_grad():
        out_mtl = model_mtl(x)
    
    stats_mtl = count_parameters(model_mtl)
    print(f"输出形状: {out_mtl.shape}")
    print(f"总参数量: {stats_mtl['total_M']:.2f} M")
    print(f"可训练参数量: {stats_mtl['trainable_M']:.2f} M")
    
    # 验证输出维度
    print("\n[3] 验证输出维度")
    print("-" * 40)
    assert out_pretrain.shape == (batch_size, 18432), f"预训练模式输出维度错误: {out_pretrain.shape}"
    assert out_mtl.shape == (batch_size, 18432), f"MTL模式输出维度错误: {out_mtl.shape}"
    print(f"✓ 输出维度正确: (B, 18432)")
    
    # 测试梯度流
    print("\n[4] 测试梯度流")
    print("-" * 40)
    model_mtl.train()
    x_grad = torch.randn(4, 1, 2, 1024, requires_grad=True)
    out = model_mtl(x_grad)
    loss = out.sum()
    loss.backward()
    print(f"✓ 梯度流正常，输入梯度形状: {x_grad.grad.shape}")
    
    # 测试各阶段的输出维度
    print("\n[5] 各阶段输出维度验证")
    print("-" * 40)
    model_test = MobileNetV3_Small_mtl(mtl=False)
    model_test.eval()
    
    x_test = torch.randn(4, 1, 2, 1024)
    print(f"输入: {x_test.shape}")
    
    with torch.no_grad():
        # Stage 1: PseudoComplexConv1d
        x1 = x_test.squeeze(1)  # (4, 2, 1024)
        x1 = model_test.pseudo_complex_conv(x1)
        print(f"Stage 1 (PseudoComplexConv1d): {x1.shape}")
        assert x1.shape == (4, 16, 512), f"Stage 1 输出维度错误: {x1.shape}"
        print(f"  Latent I (ch 0-7): {x1[:, :8, :].shape}")
        print(f"  Latent Q (ch 8-15): {x1[:, 8:, :].shape}")
        
        # unsqueeze for Conv2d
        x1 = x1.unsqueeze(2)  # (4, 16, 1, 512)
        
        # Stage 2: Bottleneck
        x2 = model_test.bneck(x1)
        print(f"Stage 2 (Bottleneck 局部特征): {x2.shape}")
        assert x2.shape == (4, 96, 1, 32), f"Stage 2 输出维度错误: {x2.shape}"
        
        # Stage 3: Dilated Conv
        x3 = model_test.dilated_conv(x2)
        print(f"Stage 3 (空洞卷积 多尺度): {x3.shape}")
        assert x3.shape == (4, 96, 1, 32)
        
        # Stage 4: Self-Attention
        x4 = model_test.encoder(x3)
        print(f"Stage 4 (Self-Attention 全局): {x4.shape}")
        assert x4.shape == (4, 96, 1, 32)
        
        # Stage 5: Output Conv
        x5 = model_test.conv2(x4)
        x5 = model_test.bn2(x5)
        x5 = model_test.hs2(x5)
        print(f"Stage 5 (输出卷积): {x5.shape}")
        assert x5.shape == (4, 576, 1, 32)
        
        # Stage 6: Flatten
        x6 = x5.view(x5.size(0), -1)
        print(f"Stage 6 (展平): {x6.shape}")
        assert x6.shape == (4, 18432)
    
    print("\n✓ 所有阶段维度正确!")
    
    # ==================== PseudoComplexConv1d 专项测试 ====================
    print("\n" + "=" * 60)
    print("PseudoComplexConv1d 专项测试")
    print("=" * 60)
    
    print("\n[6] 测试 PseudoComplexConv1d 模块")
    print("-" * 40)
    pcc = PseudoComplexConv1d(out_channels_half=8, kernel_size=3, stride=2, padding=1)
    x_iq = torch.randn(4, 2, 1024)
    out_pcc = pcc(x_iq)
    print(f"输入: {x_iq.shape}")
    print(f"输出: {out_pcc.shape}")
    assert out_pcc.shape == (4, 16, 512), f"形状错误: {out_pcc.shape}"
    print("✓ PseudoComplexConv1d 测试通过!")
    
    # ==================== Polar Manifold Mixup 测试 ====================
    print("\n" + "=" * 60)
    print("Polar Manifold Mixup 功能测试")
    print("=" * 60)
    
    # 测试 polar_manifold_mixup 函数
    print("\n[7] 测试 polar_manifold_mixup 函数")
    print("-" * 40)
    latent_x = torch.randn(8, 16, 512)
    labels = torch.randint(0, 5, (8,))
    mixed, ta, tb, lam_val = polar_manifold_mixup(latent_x, labels, alpha=0.2)
    print(f"输入: {latent_x.shape}")
    print(f"混合后: {mixed.shape}")
    print(f"lam: {lam_val:.4f}")
    assert mixed.shape == latent_x.shape, "混合后形状应不变"
    assert not torch.isnan(mixed).any(), "混合结果不应含 NaN"
    assert not torch.isinf(mixed).any(), "混合结果不应含 Inf"
    assert 0 <= lam_val <= 1, "lam 应在 [0, 1]"
    print("✓ polar_manifold_mixup 测试通过!")
    
    # 测试梯度反向传播 — atan2(sin, cos) 环形插值
    print("\n[8] 梯度反向传播验证 (atan2 环形插值)")
    print("-" * 40)
    latent_x_grad = torch.randn(4, 16, 512, requires_grad=True)
    
    lam_test = 0.7
    index_test = torch.randperm(4)
    
    latent_I_g = latent_x_grad[:, :8, :]
    latent_Q_g = latent_x_grad[:, 8:, :]
    amp_g = torch.sqrt(latent_I_g ** 2 + latent_Q_g ** 2 + 1e-8)
    phase_g = torch.atan2(latent_Q_g, latent_I_g)
    
    amp_j_g = amp_g[index_test]
    phase_j_g = phase_g[index_test]
    
    amp_mixed_g = lam_test * amp_g + (1 - lam_test) * amp_j_g
    delta_g = torch.atan2(
        torch.sin(phase_j_g - phase_g),
        torch.cos(phase_j_g - phase_g)
    )
    phase_mixed_g = phase_g + (1 - lam_test) * delta_g
    
    out_I_g = amp_mixed_g * torch.cos(phase_mixed_g)
    out_Q_g = amp_mixed_g * torch.sin(phase_mixed_g)
    result_g = torch.cat([out_I_g, out_Q_g], dim=1)
    
    loss_g = result_g.sum()
    loss_g.backward()
    
    assert latent_x_grad.grad is not None, "梯度不应为 None"
    assert not torch.isnan(latent_x_grad.grad).any(), "梯度不应含 NaN"
    assert not torch.isinf(latent_x_grad.grad).any(), "梯度不应含 Inf"
    print(f"输入梯度形状: {latent_x_grad.grad.shape}")
    print(f"梯度绝对值最大: {latent_x_grad.grad.abs().max().item():.6f}")
    print(f"梯度绝对值最小: {latent_x_grad.grad.abs().min().item():.6f}")
    print("✓ atan2 环形插值梯度反向传播正常!")
    
    # 边界情况: 接近零的幅度
    print("\n[9] 边界情况: 接近零幅度的梯度安全性")
    print("-" * 40)
    near_zero = torch.zeros(4, 16, 512, requires_grad=True)  # 全零输入
    idx_nz = torch.randperm(4)
    
    I_nz = near_zero[:, :8, :]
    Q_nz = near_zero[:, 8:, :]
    amp_nz = torch.sqrt(I_nz ** 2 + Q_nz ** 2 + 1e-8)  # 1e-8 防止 sqrt 梯度爆炸
    phase_nz = torch.atan2(Q_nz, I_nz + 1e-8)  # 1e-8 防止 atan2(0,0) 梯度 NaN
    
    result_nz = (amp_nz * torch.cos(phase_nz)).sum() + (amp_nz * torch.sin(phase_nz)).sum()
    result_nz.backward()
    
    has_nan = torch.isnan(near_zero.grad).any().item()
    has_inf = torch.isinf(near_zero.grad).any().item()
    print(f"全零输入梯度含 NaN: {has_nan}")
    print(f"全零输入梯度含 Inf: {has_inf}")
    assert not has_nan, "全零输入梯度不应含 NaN!"
    assert not has_inf, "全零输入梯度不应含 Inf!"
    print("✓ 接近零幅度梯度安全!")
    
    # ==================== Forward 集成测试 ====================
    print("\n" + "=" * 60)
    print("Forward 集成测试")
    print("=" * 60)
    
    # 测试 Polar Mixup
    print("\n[10] Forward 集成测试 (Polar Manifold Mixup)")
    print("-" * 40)
    model_polar = MobileNetV3_Small_mtl(mtl=False)
    model_polar.train()
    x_full = torch.randn(8, 1, 2, 1024)
    labels_full = torch.randint(0, 5, (8,))
    
    result_polar = model_polar(x_full, target=labels_full, polar_mixup_alpha=0.2)
    assert isinstance(result_polar, tuple), "Polar Mixup 应返回 tuple"
    out_p, ta_p, tb_p, lam_p = result_polar
    assert out_p.shape == (8, 18432), f"输出形状错误: {out_p.shape}"
    print(f"输出: {out_p.shape}, lam: {lam_p:.4f}")
    print("✓ Polar Mixup Forward 测试通过!")
    
    # 测试 Manifold Mixup (兼容性)
    print("\n[11] Forward 集成测试 (Manifold Mixup 兼容)")
    print("-" * 40)
    result_manifold = model_polar(x_full, target=labels_full, mixup_alpha=1.0)
    assert isinstance(result_manifold, tuple), "Manifold Mixup 应返回 tuple"
    out_m, ta_m, tb_m, lam_m = result_manifold
    assert out_m.shape == (8, 18432)
    print(f"输出: {out_m.shape}, lam: {lam_m:.4f}")
    print("✓ Manifold Mixup 兼容测试通过!")
    
    # 测试推理模式
    print("\n[12] 推理模式（无 Mixup）")
    print("-" * 40)
    model_polar.eval()
    result_eval = model_polar(x_full)
    assert not isinstance(result_eval, tuple), "推理时应只返回输出张量"
    assert result_eval.shape == (8, 18432)
    print(f"推理模式输出: {result_eval.shape}")
    print("✓ 推理模式测试通过!")
    
    # 端到端梯度流测试
    print("\n[13] 端到端梯度流测试 (Polar Mixup)")
    print("-" * 40)
    model_e2e = MobileNetV3_Small_mtl(mtl=False)
    model_e2e.train()
    fc_test = nn.Linear(18432, 5)
    
    x_e2e = torch.randn(4, 1, 2, 1024, requires_grad=True)
    lbl_e2e = torch.randint(0, 5, (4,))
    
    out_e, ta_e, tb_e, lam_e = model_e2e(
        x_e2e, target=lbl_e2e, polar_mixup_alpha=0.2
    )
    logits_e = fc_test(out_e)
    loss_e = lam_e * F.cross_entropy(logits_e, ta_e) + \
             (1 - lam_e) * F.cross_entropy(logits_e, tb_e)
    loss_e.backward()
    
    assert x_e2e.grad is not None, "输入梯度不应为 None"
    assert not torch.isnan(x_e2e.grad).any(), "输入梯度不应含 NaN"
    assert not torch.isinf(x_e2e.grad).any(), "输入梯度不应含 Inf"
    print(f"Loss: {loss_e.item():.4f}")
    print(f"输入梯度: {x_e2e.grad.shape}")
    print("✓ 端到端梯度流正常!")
    
    # Manifold Mixup 梯度流
    print("\n[14] 端到端梯度流测试 (Manifold Mixup)")
    print("-" * 40)
    model_mm = MobileNetV3_Small_mtl(mtl=True)
    model_mm.train()
    fc_mm = nn.Linear(18432, 5)
    
    x_mm = torch.randn(4, 1, 2, 1024, requires_grad=True)
    lbl_mm = torch.randint(0, 5, (4,))
    
    out_mm, ta_mm, tb_mm, lam_mm = model_mm(
        x_mm, target=lbl_mm, mixup_alpha=1.0
    )
    logits_mm = fc_mm(out_mm)
    loss_mm = lam_mm * F.cross_entropy(logits_mm, ta_mm) + \
              (1 - lam_mm) * F.cross_entropy(logits_mm, tb_mm)
    loss_mm.backward()
    
    assert x_mm.grad is not None
    assert not torch.isnan(x_mm.grad).any(), "Manifold Mixup 梯度含 NaN!"
    print(f"Loss: {loss_mm.item():.4f}")
    print("✓ Manifold Mixup 梯度流正常!")
    
    print("\n" + "=" * 60)
    print("所有测试通过! ✓")
    print("=" * 60)
    
    # 架构总结
    print("\n[15] 完整架构总结")
    print("-" * 40)
    print("MobileNetV3-Small MTL（含 Polar Manifold Mixup）")
    print("\n特征提取顺序:")
    print("  1. PseudoComplexConv1d → 2. Bottleneck(局部) → 3. DilatedConv(多尺度)")
    print("  → 4. Self-Attention(全局) → 5. OutputConv(通道扩展) → 6. Flatten")
    print("\nMixup 策略 (4 选 1):")
    print("  - Layer 0 [Polar]: PseudoComplexConv1d 后 (16ch, 极坐标插值)")
    print("  - Layer 1 [Manifold]: Bottleneck 后 (96ch, 线性插值)")
    print("  - Layer 2 [Manifold]: DilatedConv 后 (96ch, 线性插值)")
    print("  - Layer 3 [Manifold]: Self-Attention 后 (96ch, 线性插值)")
    print("  - 随机选择一个层进行混合")
