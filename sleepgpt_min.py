# -*- coding: utf-8 -*-
"""SleepGPT 最小推理单元（自包含，只依赖 torch）。

从官方 main/modules/multiway_transformer.py 原样搬运推理必需部分：
Mlp / Attention / Block / PatchEmbed / MultiWayTransformer(embed, get_fft)，
并复刻官方 backbone.py 的 infer() 前向：
    get_fft -> embed -> token_type_embeddings -> 12 层 blocks -> norm
输出特征 = [time-CLS token, fft-CLS token] 拼接（1536 维）。

不包含：训练/微调、多任务头、随机掩码、数据增强、triton、SpO2/WearableAdapter。
"""
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

import config_min as C


# ---------------------------------------------------------------- 基础组件
class DropPath(nn.Module):
    """Stochastic depth（eval 时恒等，仅保留官方结构，不产生参数）。"""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.0, use_cb=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.use_cb = use_cb

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        if self.use_cb:
            x = 0.5 * x + 0.5 * x.mean(dim=1, keepdim=True)
        return x


class Attention(nn.Module):
    """官方 Attention 的推理子集（无 relative pos bias / triton）。"""

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        B, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias,
                                  torch.zeros_like(self.v_bias, requires_grad=False),
                                  self.v_bias))
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        if mask is not None:
            assert mask.shape[-1] == attn.shape[-1], f'mask:{mask.shape}, attn:{attn.shape}'
            mask = mask.bool()
            attn = attn.masked_fill(~mask[:, None, None, :], float('-inf'))
        attn = attn.softmax(dim=-1).type_as(x)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    """官方 Block（覆盖 with_tfffn 两种结构，状态字典键名保持一致）。"""

    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, qk_scale=None,
                 drop=0.0, attn_drop=0.0, drop_path=0.0, act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, with_tfffn=False,
                 layer_scale_init_values=0.1, max_time_len=120):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp_tf = None
        if with_tfffn:
            self.mlp_tf = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                              act_layer=act_layer, drop=drop)
            self.norm2_tf = norm_layer(dim)
        else:
            self.norm2_time = norm_layer(dim)
            self.mlp_time = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                                act_layer=act_layer, drop=drop)
            self.norm2_fft = norm_layer(dim)
            self.mlp_fft = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                               act_layer=act_layer, drop=drop)
        self.gamma_1 = nn.Parameter(layer_scale_init_values * torch.ones((dim)))
        self.gamma_2 = nn.Parameter(layer_scale_init_values * torch.ones((dim)))
        self.max_time_len = max_time_len

    def forward(self, x, mask=None, modality_type=None):
        x = x + self.drop_path(
            self.gamma_1 * self.attn(self.norm1(x), mask=mask))
        if modality_type == 'time':
            x = x + self.drop_path(self.gamma_2 * self.mlp_time(self.norm2_time(x)))
        elif modality_type == 'fft':
            x = x + self.drop_path(self.gamma_2 * self.mlp_fft(self.norm2_fft(x)))
        else:
            if self.mlp_tf is None:
                x_time = x[:, :1 + self.max_time_len]
                x_fft = x[:, 1 + self.max_time_len:]
                x_time = x_time + self.drop_path(
                    self.gamma_2 * self.mlp_time(self.norm2_time(x_time)))
                x_fft = x_fft + self.drop_path(
                    self.gamma_2 * self.mlp_fft(self.norm2_fft(x_fft)))
                x = torch.cat([x_time, x_fft], dim=1)
            else:
                x = x + self.drop_path(self.gamma_2 * self.mlp_tf(self.norm2_tf(x)))
        return x


class PatchEmbed(nn.Module):
    """官方 PatchEmbed：time Conv1d + fft Conv2d（depthwise，groups=in_chans）。"""

    def __init__(self, epoch_duration=30, fs=100, patch_size=200, in_chans=8,
                 embed_dim=768, no_patch_embed_bias=False):
        super().__init__()
        time_samps = epoch_duration * fs
        self.epoch_size = time_samps
        self.patch_size = patch_size
        self.num_patches = time_samps // patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv1d(
            in_chans, in_chans * embed_dim, kernel_size=patch_size,
            stride=patch_size, bias=not no_patch_embed_bias, groups=in_chans)
        self.fft_proj = nn.Conv2d(
            in_chans, in_chans * embed_dim, kernel_size=(2, 100),
            stride=(2, 100), bias=not no_patch_embed_bias, groups=in_chans)

    def forward(self, x):
        """x = (time[B,8,3000], fft[B,8,30,100]) -> [B, 240, 768]."""
        x_time, x_fft = x[0], x[1]
        B, C, S = x_time.shape
        assert S == self.epoch_size, f'Input size ({S}) != model {self.epoch_size}'
        assert C == self.in_chans
        time_proj = self.proj(x_time)                      # [B, C*D, P]
        time_proj = time_proj.reshape(B, C, self.embed_dim, self.num_patches)
        time_proj = time_proj.permute(0, 1, 3, 2).reshape(B, C * self.num_patches, self.embed_dim)
        fft_proj = self.fft_proj(x_fft).squeeze(-1)        # [B, C*D, P]
        fft_proj = fft_proj.reshape(B, C, self.embed_dim, self.num_patches)
        fft_proj = fft_proj.permute(0, 1, 3, 2).reshape(B, C * self.num_patches, self.embed_dim)
        return torch.cat([time_proj, fft_proj], dim=1)


class MultiWayTransformer(nn.Module):
    """官方骨干的推理子集（只保留 embed / get_fft / blocks / norm）。"""

    def __init__(self, patch_size=200, embed_dim=768, depth=12, num_heads=16,
                 mlp_ratio=4.0, qkv_bias=True, qk_scale=None, drop_rate=0.0,
                 attn_drop_rate=0.0, drop_path_rate=0.0, norm_layer=None,
                 use_abs_pos_emb=True, layer_scale_init_values=0.1,
                 tfffn_start_layer_index=10, epoch_duration=30, fs=100,
                 max_channels=8):
        super().__init__()
        self.embed_dim = self.num_features = embed_dim
        self.max_channels = max_channels
        self.epoch_duration = epoch_duration
        self.fs = fs
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.tfffn_start_layer_index = tfffn_start_layer_index
        self.use_abs_pos_emb = use_abs_pos_emb
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)

        self.patch_embed = PatchEmbed(
            epoch_duration=epoch_duration, fs=fs, patch_size=patch_size,
            in_chans=max_channels, embed_dim=embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.hop_length = patch_size // 2

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.fft_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = (nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
                          if use_abs_pos_emb else None)
        self.cls_token_pos_embed = (nn.Parameter(torch.zeros(1, 1, embed_dim))
                                    if use_abs_pos_emb else None)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))  # 预训练权重里有，推理不用
        self.channel_embed = nn.Parameter(torch.zeros(1, max_channels, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.max_time_len = self.num_patches * max_channels   # 15*8=120
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
                with_tfffn=(i >= tfffn_start_layer_index),
                layer_scale_init_values=layer_scale_init_values,
                max_time_len=self.max_time_len))
        self.norm = norm_layer(embed_dim)

    # ---------------- 官方 get_fft（multiway_transformer.py:851） ----------------
    def get_fft(self, x, aug=False):
        res = []
        n_fft = 256
        hop_length = self.hop_length
        win_length = self.patch_size
        window = torch.hann_window(win_length, device=x.device)
        for c in range(self.max_channels):
            spec = torch.stft(x[:, c], n_fft, hop_length, win_length, window,
                              return_complex=False)
            magnitude = torch.sqrt(spec[..., 0] ** 2 + spec[..., 1] ** 2)[:, :100, 1:]
            log_magnitude = 10 * torch.log10(magnitude + 1e-8)
            log_magnitude = log_magnitude.transpose(-2, -1)
            mean = log_magnitude.mean(dim=-1)
            std = log_magnitude.std(dim=-1).unsqueeze(-1)
            log_magnitude = torch.where(std != 0,
                                        (log_magnitude - mean.unsqueeze(-1)) / std,
                                        torch.zeros_like(log_magnitude))
            res.append(log_magnitude)
        return torch.stack(res, dim=1)   # [B, 8, 30, 100]

    # ---------------- 官方 embed（multiway_transformer.py:782，mask=False 分支） ----------------
    def embed(self, x_time, x_fft):
        x = self.patch_embed((x_time, x_fft))        # [B, 240, D]
        B = x.shape[0]
        start_idx = self.num_patches * self.max_channels
        x_time = x[:, :start_idx]
        x_fft = x[:, start_idx:]

        fft_cls = self.fft_cls_token.expand(B, -1, -1)
        x_fft = torch.cat((fft_cls, x_fft), dim=1)
        time_cls = self.cls_token.expand(B, -1, -1)
        x_time = torch.cat((time_cls, x_time), dim=1)

        if self.pos_embed is not None:
            x_time[:, 1:] = x_time[:, 1:] + self.pos_embed.repeat(1, self.max_channels, 1)
            x_time[:, 0, :] = x_time[:, 0, :] + self.cls_token_pos_embed
            x_fft[:, 1:] = x_fft[:, 1:] + self.pos_embed.repeat(1, self.max_channels, 1)
            x_fft[:, 0, :] = x_fft[:, 0, :] + self.cls_token_pos_embed
        x_time[:, 1:] = x_time[:, 1:] + self.channel_embed.repeat_interleave(self.num_patches, dim=1)
        x_fft[:, 1:] = x_fft[:, 1:] + self.channel_embed.repeat_interleave(self.num_patches, dim=1)

        x = torch.cat([x_time, x_fft], dim=1)
        assert x.shape[1] == self.max_time_len * 2 + 2, x.shape
        x = self.pos_drop(x)
        return {'x': x, 'x_len': x_time.shape[1], 'fft_len': x_fft.shape[1]}


class SleepGPTFeatureExtractor(nn.Module):
    """完整最小特征提取器：输入已归一化的 8 槽位时域信号，输出 1536 维特征。"""

    def __init__(self, **kwargs):
        super().__init__()
        cfg = dict(C.MODEL_CFG)
        cfg.update(kwargs)
        self.transformer = MultiWayTransformer(
            patch_size=cfg['patch_size'], embed_dim=cfg['embed_dim'],
            depth=cfg['depth'], num_heads=cfg['num_heads'],
            mlp_ratio=cfg['mlp_ratio'], qkv_bias=cfg['qkv_bias'],
            tfffn_start_layer_index=cfg['tfffn_start_layer_index'],
            epoch_duration=cfg['epoch_duration'], fs=cfg['fs'],
            max_channels=cfg['max_channels'])
        self.token_type_embeddings = nn.Embedding(2, cfg['embed_dim'])

    def forward(self, x_time, channel_mask):
        """
        x_time: [B, 8, 3000] float32，已按官方 8 通道 MU8/STD8 归一化
        channel_mask: [B, 8] float32，1 表示该槽位有效（单通道时为 1 的槽位）
        return: dict(features [B,1536], cls_time [B,768], cls_fft [B,768])
        """
        B = x_time.shape[0]
        x_fft = self.transformer.get_fft(x_time)
        res = self.transformer.embed(x_time, x_fft)
        x = res['x']
        time_max_len = res['x_len']          # 121

        # 官方 backbone.py infer(): 分别加 time/fft 的 token_type_embeddings
        tt = self.token_type_embeddings
        x_time_emb = x[:, :time_max_len] + tt(
            torch.zeros((B, time_max_len), dtype=torch.long, device=x.device))
        x_fft_emb = x[:, time_max_len:] + tt(
            torch.ones((B, x.shape[1] - time_max_len), dtype=torch.long, device=x.device))
        x = torch.cat([x_time_emb, x_fft_emb], dim=1)

        # 官方 Model.get_attention_mask（actual_channels=None, time_only/fft_only=False）
        attn = channel_mask.repeat_interleave(self.transformer.num_patches, dim=1)
        cls = torch.ones((attn.shape[0], 1), device=attn.device)
        attn_fft = attn.clone()
        full_mask = torch.cat([cls, attn, cls, attn_fft], dim=1)

        for blk in self.transformer.blocks:
            x = blk(x, mask=full_mask, modality_type='tf')
        x = self.transformer.norm(x)

        cls_time = x[:, 0]
        cls_fft = x[:, time_max_len]
        features = torch.cat([cls_time, cls_fft], dim=-1)
        return {'features': features, 'cls_time': cls_time, 'cls_fft': cls_fft}

    # ---------------- 权重加载：只取推理需要的官方预训练权重 ----------------
    def load_pretrained(self, ckpt_path):
        import gc
        ck = torch.load(str(ckpt_path), map_location='cpu', mmap=True,
                        weights_only=False)
        sd = ck['state_dict']
        keep = {k: v for k, v in sd.items()
                if k.startswith('transformer.') or k == 'token_type_embeddings.weight'}
        missing, unexpected = self.load_state_dict(keep, strict=False)
        del sd, ck
        gc.collect()
        if missing or unexpected:
            raise RuntimeError(f'权重不匹配: missing={missing[:5]} unexpected={unexpected[:5]}')
        return len(keep)
