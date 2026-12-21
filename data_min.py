# -*- coding: utf-8 -*-
"""最小数据单元：Sleep-EDF(edf) -> 官方 8 槽位输入（单通道 EEG 只占 1 个槽）。

只使用 mne 读取 EDF/EDF+ 注释；单通道 EEG 换算为微伏(uV)，按官方 8 通道
归一化常量标准化，空槽位填 0 并由 channel_mask 屏蔽。
"""
from pathlib import Path

import mne
import numpy as np
import torch

import config_min as C


def pair_edf_files(data_dir):
    """返回 {subject_prefix: (psg_path, hypnogram_path)}。"""
    #[数据目录路径] -> [文件名前六位记录ID : (PSG路径, Hypnogram路径) 字典]
    data_dir = Path(data_dir)
    psg_files = sorted(data_dir.glob('*-PSG.edf'))
    hyp_files = sorted(data_dir.glob('*-Hypnogram.edf'))
    pairs = {}
    for p in psg_files:
        prefix = p.name[:6]
        hs = [h for h in hyp_files if h.name[:6] == prefix]
        if not hs:
            raise FileNotFoundError(f'{p.name} 找不到对应的 Hypnogram')
        pairs[prefix] = (p, hs[0])
    if not pairs:
        raise FileNotFoundError(f'{data_dir} 下没有 *-PSG.edf')
    return pairs


def read_hypnogram_stages(hyp_path):
    """读取 Hypnogram EDF+ 注释 -> [(onset_sec, duration_sec, label)]，只保留 5 类睡眠期。"""
    #读取Hypnogram EDF的文件，得到起始时间，持续时间和标签，作为一个列表中元素
    ann = mne.read_annotations(str(hyp_path))
    out = []
    for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
        desc = str(desc)
        if desc in C.STAGE_MAP:
            out.append((float(onset), float(dur), C.STAGE_MAP[desc]))
    return out


def labels_from_annotations(events, n_epochs):
    """把注释铺到 30s 一期的标签数组上，未覆盖/无关期为 -1。"""
    #n_epochs,由信号长度除以30得来的
    #对原本的数据处理成每30s一个标签，最终只保留了标签，eg,[0, 0, 1, 1, 1, 2, -1, -1]
    labels = np.full(n_epochs, C.UNKNOWN_LABEL, dtype=np.int64)
    for onset, dur, code in events:
        if dur <= 0:
            dur = C.EPOCH_SEC
        e0 = int(round(onset / C.EPOCH_SEC))
        e1 = int(round((onset + dur) / C.EPOCH_SEC))
        e0 = max(0, e0)
        e1 = min(n_epochs, max(e0, e1))
        labels[e0:e1] = code
    return labels


def select_epochs(labels, trim=True, edge_epochs=60):
    """与官方 preprocess_2018.py 一致：保留首个非 Wake 之前 60 期到最后一个非 Wake 之后 60 期。"""
    #删除前后没用的清醒期，但是保留了三十分钟用于上下文的识别。
    #输入：[0, 0, 1, 1, 1, 2, -1, -1]，这是包含了所有信号的原始标签 
    #输出：裁剪了之后的标签下标 array([ 5,  6,  7, ..., 54])。保留的下标，用于之后对信号进行处理
    valid = np.where(labels >= 0)[0]
    if not trim:
        return valid
    nw = np.where((labels != 0) & (labels >= 0))[0]
    if len(nw) == 0:
        return valid
    start = max(0, int(nw[0]) - edge_epochs)
    end = min(len(labels), int(nw[-1]) + edge_epochs + 1)
    return valid[(valid >= start) & (valid < end)]


def load_single_channel(psg_path, channel=C.DEFAULT_CHANNEL, target_fs=C.FS):
    """读取单个通道，换算为 uV，必要时重采样到 100Hz（官方要求 100Hz）。"""
    raw = mne.io.read_raw_edf(str(psg_path), preload=True, verbose='ERROR')
    if channel not in raw.ch_names:
        raise ValueError(f'通道 {channel!r} 不存在，可选: {raw.ch_names}')
    if abs(float(raw.info['sfreq']) - target_fs) > 1e-6:
        raw.resample(target_fs, verbose='ERROR')
    data = raw.get_data(picks=[channel])[0].astype(np.float32) * 1e6  # V -> uV
    return data


def load_subject(psg_path, hyp_path, channel=C.DEFAULT_CHANNEL, trim=True):
    #串起前面的步骤
    """返回 (signal_uV, labels[N], selected_epoch_indices)。"""
    signal = load_single_channel(psg_path, channel)
    n_epochs = len(signal) // C.SAMPLES_PER_EPOCH
    events = read_hypnogram_stages(hyp_path)
    labels = labels_from_annotations(events, n_epochs)
    epochs = select_epochs(labels, trim=trim)
    return signal, labels, epochs


def make_batch(signal, epoch_indices, slot):
    """按官方方式构造一批输入：8 槽位、单通道放 slot、其余 0；官方 MU8/STD8 归一化。"""
    #构造bach，x: (B, 8, 3000)。对所要的单个通道置1，其他置0.然后对每个bath的数据进行归一化
    B = len(epoch_indices)
    x = torch.zeros((B, C.NUM_SLOTS, C.SAMPLES_PER_EPOCH), dtype=torch.float32)#x: (B, 8, 3000) —— batch × 8 槽位 × 每期 3000 点。
    for i, e in enumerate(epoch_indices):
        s = int(e) * C.SAMPLES_PER_EPOCH#下标*3000，得到原始信号的初始采样点位置
        x[i, slot] = torch.from_numpy(
            np.asarray(signal[s:s + C.SAMPLES_PER_EPOCH], dtype=np.float32))#numpy 数组 → PyTorch 张量（零拷贝，共享内存）。对于选定的3000个数据，存入唯一的那个槽位
    mu = torch.tensor(C.MU8, dtype=torch.float32).view(1, C.NUM_SLOTS, 1)
    std = torch.tensor(C.STD8, dtype=torch.float32).view(1, C.NUM_SLOTS, 1)
    x = (x - mu) / std
    mask = torch.zeros((B, C.NUM_SLOTS), dtype=torch.float32)
    mask[:, slot] = 1.0
    return x, mask
