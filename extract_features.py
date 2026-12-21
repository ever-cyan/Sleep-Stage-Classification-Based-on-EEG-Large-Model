# -*- coding: utf-8 -*-
"""从 Sleep-EDF (edf) 数据提取 SleepGPT 特征并保存为 npz。

整体流程（对应代码中的 [1/3] [2/3] [3/3] 三个阶段）：
    1. 加载最小推理模型，并从官方 ckpt 中只加载推理需要的 253 个权重张量；
    2. 遍历数据目录中的每个 subject（PSG + Hypnogram 成对）：
         EDF/Hypnogram -> 单通道 EEG(uV) -> 30s 切期并裁剪 -> 按 8 槽位构造 batch
         -> SleepGPT 前向 -> time-CLS 与 fft-CLS 拼接成 1536 维特征；
    3. 把所有 subject 的特征、标签、受试者名、epoch 索引拼接后保存为
       output/features.npz，同时写一份 meta.json 记录运行配置与各类别统计。

用法（在 最小单元 目录下）：
    python extract_features.py                                  # 全量提取
    python extract_features.py --max-epochs-per-subject 200     # 每个 subject 只取前 200 期（快速试跑）
    python extract_features.py --per-class 100                  # 每个 subject 每类最多 100 期（均衡抽样）
    python extract_features.py --data-dir ... --ckpt ... --channel "EEG Fpz-Cz"
    python extract_features.py --only SC4001,SC4002             # 只跑指定 subject 前缀
    python extract_features.py --channel "EEG Pz-Oz"            # 指定另一条单通道

产出（默认 output/）：
    features.npz: features[N,1536] labels[N] subject[N] epoch[N]
    meta.json   : 运行配置与各类别统计
"""
# argparse 解析命令行参数；json 写 meta.json；sys 修改模块搜索路径；time 统计提取耗时
import argparse
import json
import sys
import time
# Path 统一处理路径（跨 Windows/Linux 的相对/绝对路径）
from pathlib import Path

# numpy 做数组运算；torch 跑模型前向
import numpy as np
import torch

# 把本脚本所在目录（最小单元/）加入 Python 模块搜索路径，
# 这样无论从哪个工作目录执行，都能 `import config_min` 等同目录模块。
sys.path.insert(0, str(Path(__file__).resolve().parent))
# C：常量配置（路径、通道->槽位映射、MU8/STD8 归一化统计、特征维度等）
import config_min as C
# pair_edf_files：把 PSG 与 Hypnogram 按文件名前缀配对，返回 {subject前缀: (psg路径, hyp路径)}
# load_subject  ：读入单个 subject 的单通道信号、每个 30s epoch 的标签、以及需要保留的 epoch 索引
# make_batch    ：把一个 epoch 索引列表变成模型输入的 batch（8 槽位张量 + 通道 mask）
from data_min import pair_edf_files, load_subject, make_batch
# SleepGPTFeatureExtractor：搬运自官方推理子集的模型封装，前向返回 1536 维特征
from sleepgpt_min import SleepGPTFeatureExtractor


def main():
    # ============================================================
    # 第一步：解析命令行参数
    # ------------------------------------------------------------
    # argparse 定义"旋钮"：用户在命令行输入 --max-epochs-per-subject 200 时，
    # args.max_epochs_per_subject 就是 200；不输入则用 default 里的默认值。
    # ============================================================
    ap = argparse.ArgumentParser()
    # --data-dir：数据目录（默认取 config_min.DATA_DIR，即 D:\桌面\毕设\流程\2.基础搭建\data）
    ap.add_argument('--data-dir', default=C.DATA_DIR)
    # --ckpt：预训练权重路径（默认取 config_min.CKPT_PATH）
    ap.add_argument('--ckpt', default=C.CKPT_PATH)
    # --out-dir：输出目录，默认脚本所在目录下的 output/
    ap.add_argument('--out-dir', default=str(Path(__file__).resolve().parent / 'output'))
    # --channel：要读取的单通道名称（默认 EEG Fpz-Cz）
    ap.add_argument('--channel', default=C.DEFAULT_CHANNEL)
    # --slot：手动指定该通道放入 8 槽位中的哪一个；默认 None 表示按通道名自动映射（Fpz-Cz->5，Pz-Oz->7）
    ap.add_argument('--slot', type=int, default=None, help='覆盖槽位（默认按通道名映射）')
    # --max-epochs-per-subject：每个 subject 最多保留前 N 个 epoch；0 表示不截断（用全部候选 epoch）
    ap.add_argument('--max-epochs-per-subject', type=int, default=0, help='0 = 全部')
    # --per-class：每个 subject 内、每个睡眠期类别最多抽 K 个 epoch（类内均匀抽样实现均衡）；0 表示不做均衡抽样
    ap.add_argument('--per-class', type=int, default=0,
                    help='每个 subject 内每类最多抽 K 期（均衡抽样，0=全部）')
    # --batch-size：一次送入模型前向的 epoch 数量，默认 32
    ap.add_argument('--batch-size', type=int, default=32)
    # --no-trim：加了这个开关就不做官方"首个非 Wake 前 60 期 ~ 最后一个非 Wake 后 60 期"的裁剪
    ap.add_argument('--no-trim', action='store_true', help='不做非Wake前后60期裁剪')
    # --only：只处理指定 subject 前缀（逗号分隔），例如 SC4001,SC4002；默认空 = 全部
    ap.add_argument('--only', default='', help='只跑指定 subject 前缀，逗号分隔')
    # 真正解析命令行，得到 args 对象；后续都用 args.xxx 访问参数
    args = ap.parse_args()

    # ============================================================
    # 第二步：确定通道槽位、设备与输出目录
    # ============================================================
    # 槽位决定单通道 EEG 放进 8 槽位中的哪一格：命令行给了 --slot 就用它，
    # 否则调用 config_min.resolve_slot 按通道名映射（默认 Fpz-Cz -> 槽位 5）。
    slot = args.slot if args.slot is not None else C.resolve_slot(args.channel)
    # 固定当前 torch 线程数（至少 1 个线程），避免线程数异常导致不必要的开销。
    torch.set_num_threads(max(1, torch.get_num_threads()))
    # 本最小单元只实现 CPU 推理（本机 torch 为 CPU 版），显式指定设备。
    device = torch.device('cpu')

    # 解析输出目录路径；mkdir(parents=True, exist_ok=True) 保证目录不存在时自动创建、已存在不报错。
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 第三步（[1/3]）：加载最小模型与官方预训练权重
    # ============================================================
    print(f'[1/3] 加载模型与预训练权重: {args.ckpt}')
    # 构造只含推理必需结构的模型（12 层 MultiWayTransformer + token_type_embeddings）
    model = SleepGPTFeatureExtractor()
    # load_pretrained 从官方 Lightning ckpt 里只挑出 transformer.* 和 token_type_embeddings.weight，
    # 并检查缺失/多余键；返回值 n_loaded 是实际加载的权重张量个数（本权重为 253）。
    n_loaded = model.load_pretrained(args.ckpt)
    # eval() 关闭 dropout 等训练行为；to(device) 把模型参数搬到 CPU。
    model.eval().to(device)
    print(f'      已加载 {n_loaded} 个推理权重张量，特征维度={C.FEATURE_DIM}')

    # ============================================================
    # 第四步：找出所有 subject（PSG + Hypnogram 成对）
    # ============================================================
    # pair_edf_files 扫描 --data-dir，按文件名前 6 个字符（subject 前缀）把 *-PSG.edf
    # 与 *-Hypnogram.edf 配对，返回 {前缀: (psg路径, hyp路径)}。
    pairs = pair_edf_files(args.data_dir)
    # 若用户用 --only 指定了部分 subject，就只保留这些前缀对应的 pair。
    if args.only:
        only = set(x.strip() for x in args.only.split(',') if x.strip())
        pairs = {k: v for k, v in pairs.items() if k in only}
    # 过滤后一个 subject 都没有，说明路径或 --only 写错了，直接退出。
    if not pairs:
        raise SystemExit('没有可处理的 subject')

    # ============================================================
    # 第五步（[2/3]）：逐个 subject 提取特征
    # ------------------------------------------------------------
    # 先准备 4 个列表，分别收集：特征块、标签块、subject 名、epoch 索引块；
    # 全部 subject 处理完后统一 concatenate 成一个整体。
    # ============================================================
    all_feats, all_labels, all_subj, all_epoch = [], [], [], []
    print(f'[2/3] 提取特征: {len(pairs)} 个 subject，通道={args.channel!r} slot={slot}，'
          f'归一化=官方8通道 MU8/STD8，其余槽位=0+mask')
    # t0 记录开始时间，用于计算整体速度；done_epochs 累计已处理的 epoch 数。
    t0 = time.time()
    done_epochs = 0
    # 遍历每个 subject；si 是从 1 开始的序号，仅用于打印进度；
    # prefix 是 subject 前缀（如 SC4001），(psg, hyp) 是该受试者的 PSG 与 Hypnogram 文件路径。
    for si, (prefix, (psg, hyp)) in enumerate(pairs.items(), 1):
        # 读取单个 subject：
        #   signal ：单通道 EEG，单位微伏(uV)，长度 3000×epoch 数；
        #   labels ：长度 = 可用 epoch 数，值为 0=W,1=N1,2=N2,3=N3,4=REM，-1 表示未知；
        #   epochs ：筛选后要送进模型的 epoch 索引（已按官方规则裁剪）。
        # trim=not args.no_trim 控制是否做官方裁剪（默认裁剪）。
        signal, labels, epochs = load_subject(
            psg, hyp, channel=args.channel, trim=not args.no_trim)
        # 如果用户指定了 --max-epochs-per-subject，只保留前 N 个候选 epoch。
        if args.max_epochs_per_subject > 0:
            epochs = epochs[:args.max_epochs_per_subject]
        # 如果用户指定了 --per-class，做"每类最多 K 期"的均衡抽样：
        # 对每个在当前候选集中出现的类别：
        #   1) 取出该类所有 epoch 索引 idx_lab；
        #   2) 若数量超过 K，用 np.linspace 在类内均匀取 K 个位置（首尾都覆盖），
        #      round 后去重，得到该类均匀分布的 K 个 epoch；
        #   3) 所有类别的抽样结果拼在一起，再排序回时间顺序。
        if args.per_class > 0:
            keep_parts = []
            # labels[epochs] 是候选 epoch 对应的标签；set(...) 去重后排序，得到出现过的类别
            for lab in sorted(set(labels[epochs].tolist())):
                # 取出该类别对应的所有候选 epoch 索引
                idx_lab = epochs[labels[epochs] == lab]
                if len(idx_lab) > args.per_class:
                    # 在 0..len-1 范围内等间隔取 K 个位置，保证整夜均匀覆盖
                    pick = np.linspace(0, len(idx_lab) - 1, args.per_class).round().astype(int)
                    # np.unique 去掉 round 可能产生的重复位置，再按位置取 epoch 索引
                    idx_lab = idx_lab[np.unique(pick)]
                keep_parts.append(idx_lab)
            # 合并所有类别抽出的 epoch 并排序，保持时间顺序
            epochs = np.sort(np.concatenate(keep_parts))
        # 极端情况：没有任何可用 epoch，跳过该 subject 并打印提示。
        if len(epochs) == 0:
            print(f'  [{si}/{len(pairs)}] {prefix}: 无可用于推理的 epoch，跳过')
            continue

        # 当前 subject 待提取的 epoch 总数
        n_ep = len(epochs)
        # 按 batch_size 分批前向；start 是当前 batch 在 epochs 中的起始下标
        for start in range(0, n_ep, args.batch_size):
            # 当前 batch 的 epoch 索引切片
            idx = epochs[start:start + args.batch_size]
            # make_batch 构造模型输入：
            #   x   ：[B,8,3000]，单通道信号放进 slot，其余槽位填 0；
            #   mask：[B,8]，slot 位置=1，其余=0（attention mask，屏蔽空槽位）；
            #   同时内部已按官方 MU8/STD8 做归一化。
            x, mask = make_batch(signal, idx, slot)
            # 推理不需要计算梯度，torch.no_grad() 省显存/内存并加速。
            with torch.no_grad():
                # 模型前向：get_fft -> patch_embed -> embed -> 12 层 transformer -> norm
                # 返回字典含 features [B,1536]、cls_time [B,768]、cls_fft [B,768]
                out = model(x.to(device), mask.to(device))
            # 取 1536 维特征，搬回 CPU 并转 float32 后加入收集列表
            all_feats.append(out['features'].cpu().numpy().astype(np.float32))
            # 当前 batch 每个 epoch 的真实标签（int64）
            all_labels.append(labels[idx].astype(np.int64))
            # 每个 epoch 记录所属 subject 前缀，重复 len(idx) 次
            all_subj.extend([prefix] * len(idx))
            # 记录每个特征对应的原始 epoch 索引（整夜中的第几个 30s 期）
            all_epoch.append(idx.astype(np.int64))

        # 累计已提取 epoch 数，并打印当前 subject 的标签序列与实时速度
        done_epochs += n_ep
        el = time.time() - t0
        print(f'  [{si}/{len(pairs)}] {prefix}: epoch={n_ep} label={labels[epochs].tolist()} '
              f'已提取={done_epochs} 用时={el:.1f}s 速度={done_epochs / max(el, 1e-6):.1f} epoch/s')

    # 如果所有 subject 都没产出特征，说明数据有问题，直接报错退出。
    if not all_feats:
        raise SystemExit('没有提取到任何特征')
    # ============================================================
    # 第六步：拼接所有批次并保存
    # ============================================================
    # 沿第 0 维（样本维）把所有 batch 特征块拼成一个 [N,1536] 矩阵
    feats = np.concatenate(all_feats, axis=0)
    # 拼成一个长度 N 的标签数组（int64）
    labels = np.concatenate(all_labels, axis=0)
    # subject 名字列表转 numpy 字符串数组，长度 N
    subject = np.array(all_subj)
    # epoch 索引数组，长度 N
    epoch = np.concatenate(all_epoch, axis=0)
    # 最终输出文件路径
    npz_path = out_dir / 'features.npz'
    # savez_compressed 以压缩方式保存 npz，包含 4 个数组：
    # features、labels、subject、epoch
    np.savez_compressed(npz_path, features=feats, labels=labels,
                        subject=subject, epoch=epoch)

    # 统计保存结果里实际出现过的类别编号（升序），用于写 meta.json
    present = sorted(set(int(v) for v in labels.tolist()))
    # meta.json 记录这次运行的全部关键配置与结果统计，方便以后复现和核对
    meta = {
        'data_dir': str(args.data_dir),      # 数据目录
        'ckpt': str(args.ckpt),              # 使用的预训练权重路径
        'channel': args.channel,             # 读取的单通道名称
        'slot': slot,                        # 该通道放入的 8 槽位下标
        'slot_name': C.SLOT_NAMES[slot],     # 槽位对应的通道名（如 Fpz）
        'feature_dim': C.FEATURE_DIM,        # 特征维度 1536
        'normalization': {'mu8': C.MU8, 'std8': C.STD8},  # 使用的官方 8 通道归一化统计
        'num_subjects': len(set(subject.tolist())),        # 实际参与提取的 subject 数
        'num_epochs': int(len(labels)),                    # 总特征/epoch 数
        'label_counts': {str(k): int((labels == k).sum()) for k in present},  # 各类别数量
        'label_names': {str(k): C.STAGE_NAMES[k] for k in present},           # 各类别名称
    }
    # 以 UTF-8 打开 meta.json 写入，indent=2 缩进美化，ensure_ascii=False 保留中文正常显示
    with open(out_dir / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 最后打印完成信息与 meta 内容
    print(f'[3/3] 完成：{len(feats)} 条特征 -> {npz_path}')
    print(json.dumps(meta, ensure_ascii=False, indent=2))


# 只有直接运行本脚本时才执行 main()；被其他模块 import 时不自动跑。
if __name__ == '__main__':
    main()
