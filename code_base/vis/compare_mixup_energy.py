import h5py
import numpy as np
import os
from tqdm import tqdm
from itertools import product
import matplotlib
matplotlib.use('Agg')  # 后端渲染，不弹窗
import matplotlib.pyplot as plt

DATA_DIR = "/root/MTL_code/codev2/mnt/MTL/2018.01"
FILE_NAME = "GOLD_XYZ_OSC.0001_1024.hdf5"

# 采样配置
NUM_PAIRS_PER_MOD_SNR = 200   # 每个 (mod, snr) 组合采样对数
ALPHA = 0.2                    # Beta 分布参数
NUM_LAMBDA_SAMPLES = 50        # 每对信号采样多少个 lambda 值

SEED = 42

# 24 种调制方式 index → name 映射 
MODULATIONS_INDEX_TO_NAME = {
    0: 'OOK', 1: '4ASK', 2: '8ASK', 3: 'BPSK', 4: 'QPSK',
    5: '8PSK', 6: '16PSK', 7: '32PSK', 8: '16APSK', 9: '32APSK',
    10: '64APSK', 11: '128APSK', 12: '16QAM', 13: '32QAM', 14: '64QAM',
    15: '128QAM', 16: '256QAM', 17: 'AM-SSB-WC', 18: 'AM-SSB-SC',
    19: 'AM-DSB-WC', 20: 'AM-DSB-SC', 21: 'FM', 22: 'GMSK', 23: 'OQPSK',
}

# 训练集使用的 10 种调制方式 (与 dataload_2018.py train_dataset 一致)
MODULATIONS = {
    'OOK': 0, '64QAM': 1, 'BPSK': 2, 'QPSK': 3, '32APSK': 4,
    '16APSK': 5, 'AM-DSB-WC': 6, '16QAM': 7, '32QAM': 8, 'AM-SSB-SC': 9,
}

SNRS = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]

def compute_amplitude(I, Q):
    """计算瞬时幅度: amp[t] = sqrt(I[t]^2 + Q[t]^2)"""
    return np.sqrt(I**2 + Q**2)


def manifold_mixup(x_i, x_j, lam):
    """
    标准 Manifold Mixup (逐元素线性插值)
    x_i, x_j: (2, 1024) — [0]=I, [1]=Q
    返回: mixed (2, 1024)
    """
    return lam * x_i + (1 - lam) * x_j


def polar_mixup(x_i, x_j, lam):
    """
    Polar Manifold Mixup (极坐标空间混合)
    x_i, x_j: (2, 1024) — [0]=I, [1]=Q
    返回: mixed (2, 1024)
    
    步骤:
      1. 转极坐标: amp, phase = (sqrt(I^2+Q^2), atan2(Q, I))
      2. 幅度线性插值: amp_mix = λ·amp_i + (1-λ)·amp_j
      3. 相位环形插值: delta = atan2(sin(φ_j-φ_i), cos(φ_j-φ_i))
                       phase_mix = φ_i + (1-λ)·delta
      4. 重构笛卡尔: I_mix = amp_mix·cos(phase_mix), Q_mix = amp_mix·sin(phase_mix)
    """
    I_i, Q_i = x_i[0], x_i[1]
    I_j, Q_j = x_j[0], x_j[1]
    
    # 转极坐标
    amp_i = np.sqrt(I_i**2 + Q_i**2 + 1e-8)
    amp_j = np.sqrt(I_j**2 + Q_j**2 + 1e-8)
    phase_i = np.arctan2(Q_i, I_i + 1e-8)
    phase_j = np.arctan2(Q_j, I_j + 1e-8)
    
    # 幅度线性插值
    amp_mix = lam * amp_i + (1 - lam) * amp_j
    
    # 相位环形插值 (最短路径)
    delta = np.arctan2(np.sin(phase_j - phase_i), np.cos(phase_j - phase_i))
    phase_mix = phase_i + (1 - lam) * delta
    
    # 重构笛卡尔
    I_mix = amp_mix * np.cos(phase_mix)
    Q_mix = amp_mix * np.sin(phase_mix)
    
    mixed = np.stack([I_mix, Q_mix], axis=0)  # (2, 1024)
    return mixed


def p95_amplitude(x):
    """计算信号的 95th 百分位瞬时幅度"""
    amp = compute_amplitude(x[0], x[1])
    return np.percentile(amp, 95)


def plot_energy_vs_phase_gap(data):
    """
    基于 RadioML 2018.01A 真实 I/Q 样本, 生成 1×2 组图:
      Subplot 1 — Energy Retention vs Phase Gap: 折线 + 5th–95th 置信带
      Subplot 2 — Cartesian 能量塌陷热力图: ρ_CM = f(|Δφ|, λ)

    数学定义:
      z_i = I_i + jQ_i,  A_i = |z_i|,  φ_i = angle(z_i)
      Phase Gap:  |Δφ| = |angle(z_i · conj(z_j))| ∈ [0, π]
      Ideal envelope: A_ideal = λ·A_i + (1-λ)·A_j
      Cartesian MM:   z_CM = λ·z_i + (1-λ)·z_j  →  ρ_CM = |z_CM| / A_ideal
      PMM:            A_mix = λ·A_i + (1-λ)·A_j   →  ρ_PMM ≡ 1  (by construction)
    """

    print("\n" + "=" * 70)
    print("   生成 Energy Retention vs Phase Gap 1×2 组图 ...")
    print("=" * 70)

    rng = np.random.RandomState(SEED + 200)

    # ---- 1. 汇集所有信号 ----
    all_sigs = []
    for key, sigs in data.items():
        if sigs.shape[0] > 0:
            all_sigs.append(sigs)
    all_sigs = np.concatenate(all_sigs, axis=0)  # (N_total, 2, 1024)
    n_total = all_sigs.shape[0]
    print(f"  信号池: {n_total} 条信号")

    # ---- 2. 向量化采样 10 000 对信号 ----
    N_PAIRS = 10000
    idx_i = rng.choice(n_total, size=N_PAIRS, replace=True)
    idx_j = rng.choice(n_total, size=N_PAIRS, replace=True)
    # 确保两个信号不同
    same = idx_i == idx_j
    idx_j[same] = (idx_j[same] + 1) % n_total

    # 提取 I/Q 并转复数  (N_PAIRS, 1024)
    x_i = all_sigs[idx_i]  # (N, 2, 1024)
    x_j = all_sigs[idx_j]
    z_i = x_i[:, 0, :] + 1j * x_i[:, 1, :]  # (N, 1024)
    z_j = x_j[:, 0, :] + 1j * x_j[:, 1, :]

    A_i = np.abs(z_i)  # (N, 1024)
    A_j = np.abs(z_j)

    # ---- 3. Phase Gap: |Δφ| = |angle(z_i · z_j*)| ∈ [0, π] ----
    delta_phi = np.abs(np.angle(z_i * np.conj(z_j)))  # (N, 1024)

    # ---- 4. λ ~ Uniform(0, 1), 每对一个 ----
    lam = rng.uniform(0, 1, size=N_PAIRS)  # (N,)
    lam_2d = lam[:, np.newaxis]  # (N, 1) → broadcast 到 1024

    # ---- 5. 计算 Cartesian Mixup retention ratio ----
    A_ideal = lam_2d * A_i + (1 - lam_2d) * A_j  # (N, 1024)
    z_CM = lam_2d * z_i + (1 - lam_2d) * z_j
    A_CM = np.abs(z_CM)

    valid = A_ideal > 1e-10
    rho_CM = np.full_like(A_CM, np.nan)
    rho_CM[valid] = A_CM[valid] / A_ideal[valid]

    # 展平为 1-D 方便 binning
    dphi_flat = delta_phi[valid]
    rho_flat = rho_CM[valid]
    lam_flat = np.broadcast_to(lam_2d, delta_phi.shape)[valid]

    print(f"  有效采样点: {len(dphi_flat):,}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5),
                                    gridspec_kw={'wspace': 0.18})

    # ---------- Subplot 1: 折线 + 5th–95th 置信带 ----------
    N_BINS_LINE = 25
    edges = np.linspace(0, np.pi, N_BINS_LINE + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    bin_idx = np.clip(np.digitize(dphi_flat, edges) - 1, 0, N_BINS_LINE - 1)

    mean_rho = np.full(N_BINS_LINE, np.nan)
    p5_rho   = np.full(N_BINS_LINE, np.nan)
    p95_rho  = np.full(N_BINS_LINE, np.nan)

    for b in range(N_BINS_LINE):
        mask = bin_idx == b
        if mask.sum() > 100:
            v = rho_flat[mask]
            mean_rho[b] = v.mean()
            p5_rho[b]   = np.percentile(v, 5)
            p95_rho[b]  = np.percentile(v, 95)

    ok = ~np.isnan(mean_rho)

    # Cartesian MM: 5th–95th 阴影带 + 均值线
    ax1.fill_between(centers[ok], p5_rho[ok], p95_rho[ok],
                     color='#e74c3c', alpha=0.15, zorder=2,
                     label='Cartesian MM (5th–95th pctl)')
    ax1.plot(centers[ok], mean_rho[ok], color='#e74c3c', linewidth=2,
             label='Cartesian MM (mean)', zorder=3)

    # PMM: ρ ≡ 1 恒定水平线
    ax1.axhline(y=1.0, color='#2ecc71', linewidth=2, linestyle='--',
                label=r'PMM ($\rho \equiv 1$)', zorder=3)

    ax1.set_xlabel(r'Phase Gap $|\Delta\phi|$ (rad)', fontsize=12)
    ax1.set_ylabel(r'Retention Ratio $\rho$', fontsize=12)
    ax1.set_title('(a) Energy Retention vs. Phase Gap',
                  fontsize=13, fontweight='bold')
    ax1.set_xlim(0, np.pi)
    ax1.set_ylim(0, 1.15)
    ax1.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
    ax1.set_xticklabels([r'$0$', r'$\pi/4$', r'$\pi/2$',
                         r'$3\pi/4$', r'$\pi$'])
    ax1.legend(fontsize=9, loc='lower left',
               framealpha=0.92, edgecolor='#cccccc')
    ax1.grid(True, alpha=0.3, linewidth=0.5)

    # ---------- Subplot 2: IQ 平面轨迹对比 ----------
    # 构造等幅近反相信号对 (amplitude collapse 最严重的场景)
    _A0, _A1 = 1.0, 1.0
    _phi0 = np.deg2rad(0)
    _phi1 = np.deg2rad(179.9)
    _z0 = _A0 * np.exp(1j * _phi0)
    _z1 = _A1 * np.exp(1j * _phi1)

    _n = 60
    _t = np.linspace(0, 1, _n)

    # Cartesian 插值轨迹
    _z_cart = (1 - _t) * _z0 + _t * _z1

    # Polar 插值轨迹 (幅度线性 + 相位最短弧)
    _p0, _p1 = np.angle(_z0), np.angle(_z1)
    _d = ((_p1 - _p0) + np.pi) % (2 * np.pi) - np.pi
    _A_t = (1 - _t) * np.abs(_z0) + _t * np.abs(_z1)
    _p_t = _p0 + _t * _d
    _z_polar = _A_t * np.exp(1j * _p_t)

    # 背景幅度参考半圆
    _theta = np.linspace(0, np.pi, 400)
    for _r in [0.25, 0.5, 0.75, 1.0, 1.25]:
        ax2.plot(_r * np.cos(_theta), _r * np.sin(_theta),
                 color='gray', linewidth=0.8, alpha=0.25)
    ax2.axhline(0, linewidth=0.8, alpha=0.4, color='gray')
    ax2.axvline(0, linewidth=0.8, alpha=0.4, color='gray')

    # Cartesian MM 轨迹 — 与 (a) 图同色
    ax2.plot(_z_cart.real, _z_cart.imag, linewidth=2, color='#e74c3c',
             label='Cartesian MM')
    ax2.scatter(_z_cart.real[::6], _z_cart.imag[::6],
                s=15, color='#e74c3c', alpha=0.9)

    # PMM 轨迹 (虚线)
    ax2.plot(_z_polar.real, _z_polar.imag, linewidth=2, color='#2ecc71',
             linestyle='--', label='PMM')
    ax2.scatter(_z_polar.real[::6], _z_polar.imag[::6],
                s=15, color='#2ecc71', alpha=0.9)

    # 端点标记
    ax2.scatter([_z0.real, _z1.real], [_z0.imag, _z1.imag],
                s=80, color='black', zorder=5)

    # amplitude collapse 标注
    _idx_min = np.argmin(np.abs(_z_cart))
    _zc_min = _z_cart[_idx_min]
    ax2.scatter([_zc_min.real], [_zc_min.imag], s=100, marker='x',
                color='red', zorder=6, linewidths=2)
    ax2.text(_zc_min.real + 0.03, _zc_min.imag + 0.06,
             'amplitude\ncollapse', fontsize=9, color='red')

    ax2.set_aspect('equal', 'box')
    ax2.set_xlabel('In-phase (I)', fontsize=12)
    ax2.set_ylabel('Quadrature (Q)', fontsize=12)
    ax2.set_title(r'(b) IQ Plane Trajectory ($|z_i|=|z_j|=1.0$)',
                  fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9, loc='upper right',
               framealpha=0.92, edgecolor='#cccccc')
    ax2.grid(True, alpha=0.3, linewidth=0.5)
    ax2.set_xlim(-1.35, 1.35)
    ax2.set_ylim(-0.12, 1.4)

    plt.tight_layout()

    # ---- 保存 PNG + PDF ----
    base_dir = os.path.dirname(os.path.abspath(__file__))
    png_path = os.path.join(base_dir, "energy_retention_vs_phase_gap.png")
    pdf_path = os.path.join(base_dir, "energy_retention_vs_phase_gap.pdf")
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    print(f"  PNG 已保存: {png_path}")
    print(f"  PDF 已保存: {pdf_path}")
    plt.close()


def load_data_2018():
    """
    加载 RML2018.01 数据集，按 (mod, snr) 分组存放。
    返回: data_dict = { (mod_name, snr): np.ndarray(N, 2, 1024) }
    """
    data_path = os.path.join(DATA_DIR, FILE_NAME)
    print(f"Loading dataset: {data_path}")
    
    with h5py.File(data_path, 'r') as h5file:
        X_ = h5file['X'][:]   # (total_samples, 1024, 2)
        X_ = np.transpose(X_, (0, 2, 1))  # → (total_samples, 2, 1024)
        Y_ = h5file['Y'][:]   # (total_samples, 24) one-hot
        Z_ = h5file['Z'][:]   # (total_samples, 1)  SNR
    
    print(f"Raw data shape: X={X_.shape}, Y={Y_.shape}, Z={Z_.shape}")
    
    # one-hot → 类别索引 → 调制名称
    Y_indices = np.argmax(Y_, axis=1)
    Y_names = [MODULATIONS_INDEX_TO_NAME[yi] for yi in Y_indices]
    
    # 按 (mod, snr) 分组
    labels = [(Y_names[i], Z_[i][0]) for i in range(len(Y_names))]
    
    data_dict = {}
    print("Grouping by (mod, snr)...")
    for mod_name in tqdm(MODULATIONS.keys(), desc="Modulations"):
        for snr in SNRS:
            indices = [i for i, (m, s) in enumerate(labels) if m == mod_name and s == snr]
            if len(indices) > 0:
                data_dict[(mod_name, snr)] = X_[indices]  # (N, 2, 1024)
            else:
                data_dict[(mod_name, snr)] = np.empty((0, 2, 1024))
    
    total_samples = sum(v.shape[0] for v in data_dict.values())
    print(f"Dataset loaded: {len(MODULATIONS)} modulations × {len(SNRS)} SNRs, "
          f"total {total_samples} signals\n")
    
    return data_dict


def run_experiment():
    np.random.seed(SEED)
    
    # ---------- 加载数据 ----------
    data = load_data_2018()
    
    # ---------- 按 SNR 统计 ----------
    # 存储结构: snr -> { 'original_p95': [], 'manifold_p95': [], 'polar_p95': [] }
    results_by_snr = {snr: {'original_p95': [], 'manifold_p95': [], 'polar_p95': []} for snr in SNRS}
    
    # 全局统计
    all_original_p95 = []
    all_manifold_p95 = []
    all_polar_p95 = []
    
    total_combos = len(MODULATIONS) * len(SNRS)
    pbar = tqdm(total=total_combos, desc="Processing")
    
    for mod_name in MODULATIONS:
        for snr in SNRS:
            key = (mod_name, snr)
            signals = data[key]  # (N, 2, 1024)
            n_signals = signals.shape[0]
            
            if n_signals < 2:
                pbar.update(1)
                continue
            
            # 采样信号对
            n_pairs = min(NUM_PAIRS_PER_MOD_SNR, n_signals * (n_signals - 1) // 2)
            
            for _ in range(n_pairs):
                # 随机选两个不同的信号
                idx_i, idx_j = np.random.choice(n_signals, size=2, replace=False)
                x_i = signals[idx_i]  # (2, 1024)
                x_j = signals[idx_j]  # (2, 1024)
                
                # 采样多个 lambda 值
                lambdas = np.random.beta(ALPHA, ALPHA, size=NUM_LAMBDA_SAMPLES)
                
                # 原始信号的平均 P95
                p95_i = p95_amplitude(x_i)
                p95_j = p95_amplitude(x_j)
                avg_original_p95 = (p95_i + p95_j) / 2.0
                
                for lam in lambdas:
                    # Manifold Mixup
                    mixed_manifold = manifold_mixup(x_i, x_j, lam)
                    p95_manifold = p95_amplitude(mixed_manifold)
                    
                    # Polar Mixup
                    mixed_polar = polar_mixup(x_i, x_j, lam)
                    p95_polar = p95_amplitude(mixed_polar)
                    
                    # 记录
                    results_by_snr[snr]['original_p95'].append(avg_original_p95)
                    results_by_snr[snr]['manifold_p95'].append(p95_manifold)
                    results_by_snr[snr]['polar_p95'].append(p95_polar)
                    
                    all_original_p95.append(avg_original_p95)
                    all_manifold_p95.append(p95_manifold)
                    all_polar_p95.append(p95_polar)
            
            pbar.update(1)
    
    pbar.close()
    
    # ---------- 打印总结 ----------
    print("\n" + "=" * 90)
    print("                    Manifold Mixup vs Polar Mixup — P95 幅度保留对比")
    print("=" * 90)
    print(f"{'SNR':>5s} | {'Original P95':>13s} | {'Manifold P95':>13s} | {'Polar P95':>13s} | "
          f"{'Manifold Ratio':>15s} | {'Polar Ratio':>12s} | {'Δ Ratio':>8s}")
    print("-" * 90)
    
    snr_list = []
    manifold_ratio_list = []
    polar_ratio_list = []
    
    for snr in SNRS:
        r = results_by_snr[snr]
        if len(r['original_p95']) == 0:
            continue
        
        orig = np.mean(r['original_p95'])
        manif = np.mean(r['manifold_p95'])
        polar = np.mean(r['polar_p95'])
        
        ratio_manif = manif / orig if orig > 0 else 0
        ratio_polar = polar / orig if orig > 0 else 0
        delta = ratio_polar - ratio_manif
        
        snr_list.append(snr)
        manifold_ratio_list.append(ratio_manif)
        polar_ratio_list.append(ratio_polar)
        
        print(f"{snr:>5d} | {orig:>13.6f} | {manif:>13.6f} | {polar:>13.6f} | "
              f"{ratio_manif:>14.4f}x | {ratio_polar:>11.4f}x | {delta:>+7.4f}x")
    
    print("-" * 90)
    
    # 全局统计
    global_orig = np.mean(all_original_p95)
    global_manif = np.mean(all_manifold_p95)
    global_polar = np.mean(all_polar_p95)
    global_ratio_manif = global_manif / global_orig if global_orig > 0 else 0
    global_ratio_polar = global_polar / global_orig if global_orig > 0 else 0
    global_delta = global_ratio_polar - global_ratio_manif
    
    print(f"{'ALL':>5s} | {global_orig:>13.6f} | {global_manif:>13.6f} | {global_polar:>13.6f} | "
          f"{global_ratio_manif:>14.4f}x | {global_ratio_polar:>11.4f}x | {global_delta:>+7.4f}x")
    print("=" * 90)
    
    print(f"\n总样本数: {len(all_original_p95)}")
    print(f"Alpha (Beta distribution): {ALPHA}")
    print(f"每对信号采样 lambda 数: {NUM_LAMBDA_SAMPLES}")
    
    # 统计 Polar 优于 Manifold 的比例
    polar_wins = sum(1 for m, p in zip(all_manifold_p95, all_polar_p95) if p > m)
    total = len(all_manifold_p95)
    print(f"\nPolar P95 > Manifold P95 的比例: {polar_wins}/{total} = {polar_wins/total*100:.2f}%")
    
    # ---------- 可视化 ----------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 图1: 各 SNR 下的能量保留率
    ax1 = axes[0]
    ax1.plot(snr_list, manifold_ratio_list, 'o-', color='#e74c3c', label='Manifold Mixup', linewidth=2, markersize=5)
    ax1.plot(snr_list, polar_ratio_list, 's-', color='#2ecc71', label='Polar Mixup', linewidth=2, markersize=5)
    ax1.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Ideal (ratio=1)')
    ax1.set_xlabel('SNR (dB)', fontsize=12)
    ax1.set_ylabel('Energy Retention Ratio\n(P95_mixed / P95_original)', fontsize=11)
    ax1.set_title('Energy Retention Ratio vs SNR', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(snr_list[::2])
    
    # 图2: P95 幅度分布直方图
    ax2 = axes[1]
    ax2.hist(all_manifold_p95, bins=80, alpha=0.6, color='#e74c3c', label='Manifold Mixup', density=True)
    ax2.hist(all_polar_p95, bins=80, alpha=0.6, color='#2ecc71', label='Polar Mixup', density=True)
    ax2.axvline(x=np.mean(all_original_p95), color='blue', linestyle='--', linewidth=2, 
                label=f'Original Mean P95={global_orig:.4f}')
    ax2.set_xlabel('P95 Amplitude', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title('Distribution of P95 Amplitude', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 图3: Polar 保留率 - Manifold 保留率 (差值)
    ax3 = axes[2]
    delta_ratios = [p - m for m, p in zip(manifold_ratio_list, polar_ratio_list)]
    colors = ['#2ecc71' if d >= 0 else '#e74c3c' for d in delta_ratios]
    ax3.bar(snr_list, delta_ratios, color=colors, width=1.5, edgecolor='black', linewidth=0.5)
    ax3.axhline(y=0, color='black', linewidth=0.8)
    ax3.set_xlabel('SNR (dB)', fontsize=12)
    ax3.set_ylabel('Δ Ratio (Polar − Manifold)', fontsize=11)
    ax3.set_title('Energy Retention Advantage\n(Polar over Manifold)', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_xticks(snr_list[::2])
    
    plt.tight_layout()
    
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mixup_energy_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n图表已保存: {save_path}")
    plt.close()
    
    print("\n" + "=" * 70)
    print("        按 λ 值范围分析 (越接近 0.5, 混合程度越大)")
    print("=" * 70)
    
    # 重新按 lambda 段统计
    lam_bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    
    print(f"\n重新采样 (使用固定 lambda 段) ...")
    
    # 取所有信号扁平化
    all_signals = []
    for key, sigs in data.items():
        for i in range(sigs.shape[0]):
            all_signals.append(sigs[i])
    all_signals = np.array(all_signals)  # (N_total, 2, 1024)
    n_total = all_signals.shape[0]
    
    n_sample_pairs = 2000
    
    print(f"{'λ range':>12s} | {'Manifold P95':>13s} | {'Polar P95':>13s} | {'Orig Avg P95':>13s} | "
          f"{'Manif Ratio':>12s} | {'Polar Ratio':>12s}")
    print("-" * 85)
    
    for lo, hi in lam_bins:
        manif_p95s = []
        polar_p95s = []
        orig_p95s = []
        
        for _ in range(n_sample_pairs):
            idx_i, idx_j = np.random.choice(n_total, size=2, replace=False)
            x_i = all_signals[idx_i]
            x_j = all_signals[idx_j]
            lam = np.random.uniform(lo, hi)
            
            avg_p95 = (p95_amplitude(x_i) + p95_amplitude(x_j)) / 2.0
            
            manif_p95s.append(p95_amplitude(manifold_mixup(x_i, x_j, lam)))
            polar_p95s.append(p95_amplitude(polar_mixup(x_i, x_j, lam)))
            orig_p95s.append(avg_p95)
        
        mean_orig = np.mean(orig_p95s)
        mean_manif = np.mean(manif_p95s)
        mean_polar = np.mean(polar_p95s)
        ratio_m = mean_manif / mean_orig if mean_orig > 0 else 0
        ratio_p = mean_polar / mean_orig if mean_orig > 0 else 0
        
        print(f"[{lo:.1f}, {hi:.1f}] | {mean_manif:>13.6f} | {mean_polar:>13.6f} | {mean_orig:>13.6f} | "
              f"{ratio_m:>11.4f}x | {ratio_p:>11.4f}x")
    
    print("=" * 85)
    print("\n完成! 结论: 如果 Polar Ratio 始终更接近 1.0, 则说明 Polar Mixup 更好地保留了信号能量。")

    # ---------- 图 A: Energy Retention vs Phase Gap ----------
    plot_energy_vs_phase_gap(data)


if __name__ == "__main__":
    run_experiment()
