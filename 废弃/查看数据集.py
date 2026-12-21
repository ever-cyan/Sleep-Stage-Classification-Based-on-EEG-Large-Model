import mne
import numpy as np
import matplotlib.pyplot as plt
import os

# 数据集路径
data_dir = "datasets/physionet-sleep-data"
psg_file = os.path.join(data_dir, "SC4001E0-PSG.edf")
hyp_file = os.path.join(data_dir, "SC4001EC-Hypnogram.edf")

# ---------- 1. 读取 PSG 数据 ----------
print("--- 正在读取 PSG 文件 ---")
raw = mne.io.read_raw_edf(psg_file, preload=True)
print(f"采样率: {raw.info['sfreq']} Hz")
print(f"总时长: {raw.times[-1] / 3600:.2f} 小时")
print("包含的通道列表:", raw.ch_names)

# 提取两个脑电 + Event marker 标记通道
target_channels = ['EEG Fpz-Cz', 'EEG Pz-Oz', 'Event marker']
existing_chs = [ch for ch in target_channels if ch in raw.ch_names]
if not existing_chs:
    raise ValueError("未找到目标通道！")
print(f"提取的通道: {existing_chs}")

raw_eeg = raw.copy().pick(existing_chs)

# ---------- 2. 读取 Hypnogram 标签 ----------
print("\n--- 正在读取 Hypnogram 标签文件 ---")
annotations = mne.read_annotations(hyp_file)
print(f"总共包含 {len(annotations)} 个睡眠阶段标注段。")
print("前 10 个标注如下：")
for i in range(min(10, len(annotations))):
    onset = annotations[i]['onset']
    duration = annotations[i]['duration']
    desc = annotations[i]['description']
    print(f"  片段 {i+1}: 开始时间 {onset:.1f}s, 持续 {duration}s, 标签: '{desc}'")

raw_eeg.set_annotations(annotations)

# ---------- 3. 打印在EEG时间范围内的标注（前20个） ----------
print("\n--- 与 EEG 数据时间范围对应的睡眠阶段标注（前 20 个） ---")
tmax = raw_eeg.times[-1]
count = 0
for ann in annotations:
    if ann['onset'] <= tmax:
        count += 1
        print(f"  开始 {ann['onset']:.1f}s, 持续 {ann['duration']}s, 阶段: {ann['description']}")
        if count >= 20:
            break

# ---------- 4. 绘制波形图（三路） ----------
print("\n--- 正在生成波形图 ---")
start_time = 0
duration = 600
sfreq = raw_eeg.info['sfreq']
start_sample = int(start_time * sfreq)
end_sample = int((start_time + duration) * sfreq)

data, times = raw_eeg[:, start_sample:end_sample]

fig, axes = plt.subplots(nrows=len(existing_chs), ncols=1, figsize=(15, 8), sharex=True)
for idx, ch_name in enumerate(existing_chs):
    ax = axes[idx]
    ax.plot(times, data[idx], linewidth=0.5, color='k')
    ax.set_ylabel('Amplitude')
    ax.set_title(ch_name, fontsize=12)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel('Time (seconds)')
plt.suptitle(f'Sleep EEG + Event marker - Subject SC4001\n{start_time}-{start_time+duration} seconds', fontsize=14)
plt.tight_layout()
plt.show()

# fig.savefig('eeg_with_marker.png', dpi=300)
