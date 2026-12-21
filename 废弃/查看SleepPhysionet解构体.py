"""
该文件是查看类文件
理解SleepPhysionet得到的数据格式
并且调整了默认下载，使用本地数据集
"""


from pathlib import Path
import os
# 放在所有 import mne / braindecode 之前
os.environ['MNE_DATA'] = str(Path(__file__).resolve().parent / 'datasets')


from braindecode.datasets import SleepPhysionet
from braindecode.preprocessing import create_windows_from_events
import numpy as np


dataset = SleepPhysionet(
    subject_ids=[42],
    crop_wake_mins=30,
    recording_ids=[1]
)

print("=" * 60)
print("1) dataset 整体类型")
print("=" * 60)
print("type(dataset):", type(dataset))
print("len(dataset)（总时间点数）:", len(dataset))
print("len(dataset.datasets)（记录条数）:", len(dataset.datasets))

raw_ds = dataset.datasets[0]
print("\n单条记录类型:", type(raw_ds))
print("raw_ds.raw 类型:", type(raw_ds.raw))

raw = raw_ds.raw
print("\n" + "=" * 60)
print("2) MNE Raw 对象")
print("=" * 60)
print(raw)
print("通道名 ch_names:", raw.ch_names)
print("采样率 sfreq:", raw.info["sfreq"])
print("总时长(秒):", raw.times[-1])
data = raw.get_data()
print("数据 shape (n_channels, n_times):", data.shape)
print("数据 dtype:", data.dtype)
print("通道 0 单位编码 unit:", raw.info["chs"][0]["unit"], "(107 = FIFF_UNIT_V)")
print("通道 0 前 5 个采样值 (V):", data[0, :5])
print("通道 0 前 5 个采样值 (μV):", data[0, :5] * 1e6)

print("\n" + "=" * 60)
print("3) description")
print("=" * 60)
print("raw_ds.description 类型:", type(raw_ds.description))
print(raw_ds.description)
print("\ndataset.description 类型:", type(dataset.description))
print(dataset.description)
print("dataset.description 列名:", dataset.description.columns.tolist())

print("\n" + "=" * 60)
print("4) 切窗后 windows_dataset")
print("=" * 60)
mapping = {
    "Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
    "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4
}
windows_dataset = create_windows_from_events(
    dataset,
    trial_start_offset_samples=0,
    trial_stop_offset_samples=0,
    window_size_samples=3000,
    window_stride_samples=3000,
    preload=True,
    mapping=mapping,
)
print("windows_dataset 类型:", type(windows_dataset))
print("窗口总数 len(windows_dataset):", len(windows_dataset))

X, y, crop_inds = windows_dataset[0]
print("\n单个窗口 X 的 shape:", np.asarray(X).shape)
print("单个窗口 y (标签):", y)
print("crop_inds:", crop_inds, " -> [窗口序号, 起始样本, 结束样本]")