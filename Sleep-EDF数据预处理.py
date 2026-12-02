# 逐受试者加载数据 → 单位转换与低通滤波 → 按 30 秒睡眠分期切无重叠窗口
# → 窗口级逐通道 z-score → 按受试者随机划分 Train/Valid/Test
# → 按标签目录将每个窗口保存为独立 .pt 文件。
from pathlib import Path
import os

# 放在所有 import mne / braindecode 之前
os.environ['MNE_DATA'] = str(Path(__file__).resolve().parent / 'datasets')
from braindecode.datasets import SleepPhysionet
from braindecode.preprocessing import preprocess, Preprocessor
from braindecode.preprocessing import create_windows_from_events
import numpy as np
from braindecode.preprocessing.preprocess import preprocess, Preprocessor

from numpy import multiply
from braindecode.preprocessing.windowers import create_windows_from_events
from sklearn.preprocessing import scale as standard_scale

import numpy as np
import torch
import os

def channel_wise_standard_scale(X):
    # X shape: (n_channels, n_times)
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    return (X - mean) / (std + 1e-8)


n_jobs = 4

# -- convert the data to microvolts and apply a lowpass filter. Since the Sleep Physionet data is already sampled at 100 Hz
high_cut_hz = 30
# Factor to convert from V to uV
factor = 1e6

preprocessors = [
    Preprocessor(lambda data: multiply(data, factor)),  # Convert from V to uV
    Preprocessor('filter', l_freq=None, h_freq=high_cut_hz, n_jobs=n_jobs)
]

# Transform the data


# --  extract 30-s windows to be used in both the pretext and downstream tasks.

window_size_s = 30
sfreq = 100
window_size_samples = window_size_s * sfreq

mapping = {  # We merge stages 3 and 4 following AASM standards.
    'Sleep stage W': 0,
    'Sleep stage 1': 1,
    'Sleep stage 2': 2,
    'Sleep stage 3': 3,
    'Sleep stage 4': 3,
    'Sleep stage R': 4
}

# -- reprocess the windows by applying channel-wise z-score normalization

# dataset_fold = "./sleep_edf/"
dataset_fold = str(Path(__file__).resolve().parent / "sleep_edf") + "/"

train_dataset_fold = dataset_fold + "TrainFold/"
valid_dataset_fold = dataset_fold + "ValidFold/"
test_dataset_fold = dataset_fold + "TestFold/"

# subjects = np.unique(windows_dataset.description['subject'])
np.random.seed(7)
for sub in range(39, 83):  # This dataset contains subjects 0 to 82 with missing subjects [39, 68, 69, 78, 79].
    if sub in [36, 39, 52, 68, 69, 78, 79]: continue
    r = np.random.rand()
    if r < 0.6:
        save_path = train_dataset_fold
    elif r < 0.8:
        save_path = valid_dataset_fold
    else:
        save_path = test_dataset_fold

    dataset = SleepPhysionet(subject_ids=[sub],
                             recording_ids=[1],#暂时先使用第一天的数据
                             crop_wake_mins=30)  # recording_ids=[1],       #裁剪记录开头/结尾部分清醒期

    preprocess(dataset, preprocessors)
    windows_dataset = create_windows_from_events(
        dataset, trial_start_offset_samples=0, trial_stop_offset_samples=0,
        window_size_samples=window_size_samples,
        window_stride_samples=window_size_samples, preload=True,
        mapping=mapping,
        on_missing='warn')  # on_missing='warn'   # 或者 'ignore'处理那些不在mapping中的M和？标签


    # (x, y, crop_inds)
    # x:EEG 窗口数据；
    # y:睡眠分期标签
    # crop_inds:窗口在原始 trial 中的位置信息，例如窗口起止样本索引。



    # preprocess(windows_dataset, [Preprocessor(channel_wise_standard_scale)])
    # preprocess(windows_dataset, [Preprocessor(standard_scale, channel_wise=True)])#之前的
    # for i, x in enumerate(windows_dataset):
    #     path = save_path + str(x[1]) + '/'
    #     os.makedirs(path, exist_ok=True)
    #     path += f"s{sub}_{x[2][1]}_{x[2][2]}.pt"
    #     torch.save(torch.tensor(x[0]), path)

    for i, x in enumerate(windows_dataset):
        # 【恢复为你原来的字符串拼接格式】
        path = save_path + str(x[1]) + '/'
        os.makedirs(path, exist_ok=True)
        file_path = path + f"s{sub}_{x[2][1]}_{x[2][2]}.pt"

        # --- 开始真正的“窗口级、通道级标准化” ---
        # x[0] 是当前窗口的数据，形状是 (2, 3000) [2个通道，3000个时间点]
        data = x[0]

        # axis=1 表示沿着时间轴（3000个点）算均值和标准差
        # keepdims=True 保证算出来的形状是 (2, 1)，这样可以直接和 (2, 3000) 相减，不用循环
        mean = data.mean(axis=1, keepdims=True)
        std = data.std(axis=1, keepdims=True)

        # 减去均值，除以标准差（加 1e-8 是防止标准差为 0 导致程序除以零崩溃）
        data_normalized = (data - mean) / (std + 1e-8)
        # --- 标准化结束 ---

        # 保存
        torch.save(torch.tensor(data_normalized), file_path)

    print(f"受试者 {sub} 处理完毕，共保存 {len(windows_dataset)} 个窗口。")
