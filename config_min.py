# -*- coding: utf-8 -*-
"""最小单元配置：与官方 SleepGPT 预训练权重对应的常量。

来源：
- main/modules/multiway_transformer.py  (backbone_large_patch200)
- main/transforms/transform.py          (normalize)
- main/preprocessing/preprocess_2018.py (Sleep-EDF 标签映射与选区)
"""
from pathlib import Path

# ---------------- 路径 ----------------
PROJECT_DIR = Path(__file__).resolve().parent   # 项目根目录（本文件所在目录）
DATA_DIR = PROJECT_DIR / 'data'                 # 完整数据集
CKPT_PATH = (
    PROJECT_DIR / 'checkpoint'
    / 'ModelCheckpoint-epoch=79-val_acc=0.0000-val_score=4.2305.ckpt'
)
OUT_DIR = PROJECT_DIR / 'output'

# ---------------- 数据 ----------------
EPOCH_SEC = 30
FS = 100
SAMPLES_PER_EPOCH = EPOCH_SEC * FS          # 3000
PATCH_SIZE = 200
NUM_PATCHES = SAMPLES_PER_EPOCH // PATCH_SIZE  # 15

# 官方 8 个通道槽位顺序（random_choose_channels=8 时）
SLOT_NAMES = ['C3', 'C4', 'EMG', 'EOG', 'F3', 'Fpz', 'O1', 'Pz']
NUM_SLOTS = len(SLOT_NAMES)                 # 8

# 官方 normalize（transforms/transform.py）8 通道常量（单位：微伏 uV）
MU8 = [-0.068460, 0.19104, 0.38937, -2.0938,
       0.0016496, -4.8439e-05, 8.1125e-04, 7.1748e-05]
STD8 = [34.6887, 34.9556, 23.2826, 35.4035,
        26.8738, 4.9272, 25.1366, 3.6142]

# 单通道电极名 -> 槽位（与官方 actual_channels 的 EDF 映射一致：3=EOG, 5=Fpz, 7=Pz）
CHANNEL_SLOT_MAP = {
    'EEG Fpz-Cz': 5,   # Fpz
    'EEG Pz-Oz': 7,    # Pz
    'C3': 0, 'C4': 1, 'EMG': 2, 'EOG': 3,
    'F3': 4, 'Fpz': 5, 'O1': 6, 'Pz': 7,
}
DEFAULT_CHANNEL = 'EEG Fpz-Cz'


def resolve_slot(channel_name, slot=None):
    """给定通道名，返回它应放入的 8 槽位下标。"""
    if slot is not None:
        if not (0 <= int(slot) < NUM_SLOTS):
            raise ValueError(f'slot 必须在 0..{NUM_SLOTS - 1}, got {slot}')
        return int(slot)
    name = str(channel_name)
    if name in CHANNEL_SLOT_MAP:
        return CHANNEL_SLOT_MAP[name]
    # 兼容 'EEG Fpz-Cz' 这类带前后缀的名字
    for key, idx in CHANNEL_SLOT_MAP.items():
        if key in name:
            return idx
    return 5  # 默认放在 Fpz 槽（单通道 EEG 的合理位置）


# 官方 preprocess_2018.py 的分期映射（5 类：0=W,1=N1,2=N2,3=N3(含3+4),4=REM）
STAGE_MAP = {
    'Sleep stage W': 0,
    'Sleep stage 1': 1,
    'Sleep stage 2': 2,
    'Sleep stage 3': 3,
    'Sleep stage 4': 3,
    'Sleep stage R': 4,
}
STAGE_NAMES = ['Wake', 'N1', 'N2', 'N3', 'REM']
UNKNOWN_LABEL = -1

# ---------------- 模型（backbone_large_patch200） ----------------
MODEL_CFG = dict(
    patch_size=PATCH_SIZE,
    embed_dim=768,
    depth=12,
    num_heads=16,
    mlp_ratio=4.0,
    qkv_bias=True,
    tfffn_start_layer_index=10,
    epoch_duration=EPOCH_SEC,
    fs=FS,
    max_channels=NUM_SLOTS,
)
FEATURE_DIM = MODEL_CFG['embed_dim'] * 2  # time-CLS + fft-CLS = 1536
