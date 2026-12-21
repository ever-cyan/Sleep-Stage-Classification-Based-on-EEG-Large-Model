# -*- coding: utf-8 -*-
"""最小单元自检：验证特征形状、预训练权重加载、频域分支与单通道 mask 推理。"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_min as C
from sleepgpt_min import SleepGPTFeatureExtractor


def main():
    torch.manual_seed(0)
    model = SleepGPTFeatureExtractor()
    n_loaded = model.load_pretrained(C.CKPT_PATH)
    print(f'加载权重张量数: {n_loaded}')
    model.eval()

    B = 2
    x = torch.zeros(B, C.NUM_SLOTS, C.SAMPLES_PER_EPOCH)
    x[:, 5] = torch.randn(B, C.SAMPLES_PER_EPOCH)
    mask = torch.zeros(B, C.NUM_SLOTS)
    mask[:, 5] = 1.0

    with torch.no_grad():
        fft = model.transformer.get_fft(x)
        res = model.transformer.embed(x, fft)
        out = model(x, mask)

    assert tuple(fft.shape) == (B, C.NUM_SLOTS, 30, 100), fft.shape
    assert tuple(res['x'].shape) == (B, C.NUM_SLOTS * 15 * 2 + 2, 768), res['x'].shape
    assert tuple(out['features'].shape) == (B, C.FEATURE_DIM), out['features'].shape
    assert torch.isfinite(out['features']).all(), '特征出现 NaN/Inf'
    print(f'get_fft   : {tuple(fft.shape)}')
    print(f'embed     : {tuple(res["x"].shape)}')
    print(f'features  : {tuple(out["features"].shape)} (time-CLS + fft-CLS)')
    print('自检通过')


if __name__ == '__main__':
    main()
