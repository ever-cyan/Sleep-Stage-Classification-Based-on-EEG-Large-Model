# -*- coding: utf-8 -*-
"""随机森林睡眠分期分类：使用 extract_features.py 产出的 SleepGPT 特征。

用法：
    python train_rf.py
    python train_rf.py --features output/features.npz --n-estimators 200

评估方式：若有 >=2 个 subject，按 subject 做留一交叉验证（更接近真实泛化）；
否则退回分层 K 折。最后用全部数据训练最终模型并保存为 output/rf_model.joblib。
"""
# 标准库：解析参数、写 json、导入同目录模块、路径处理
import argparse
import json
import sys
from pathlib import Path

# 科学计算与机器学习：numpy 存特征，RandomForest 是分类器，metrics 算指标，joblib 存模型
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold
import joblib

# 让脚本无论从哪个目录执行都能 import 同目录的 config_min
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_min as C


def main():
    # ---------- 命令行参数（省略细节说明） ----------
    # 默认读 output/features.npz、写到 output/，200 棵树、单进程（沙箱下 joblib 多进程会失败）
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default=str(Path(__file__).resolve().parent / 'output' / 'features.npz'))
    ap.add_argument('--out-dir', default=str(Path(__file__).resolve().parent / 'output'))
    ap.add_argument('--n-estimators', type=int, default=200)
    ap.add_argument('--n-jobs', type=int, default=1,
                    help='joblib 并行进程数；受限环境/沙箱下请保持 1')
    ap.add_argument('--random-state', type=int, default=42)
    args = ap.parse_args()

    # ---------- 读取特征文件 ----------
    # features.npz 由 extract_features.py 产出，含 4 个数组：
    #   features [N,1536]、labels [N]、subject [N]、epoch [N]
    data = np.load(args.features, allow_pickle=False)
    X = data['features']                 # 特征矩阵：每行是一个 30s epoch 的 1536 维特征
    y = data['labels']                   # 标签：0=Wake,1=N1,2=N2,3=N3,4=REM
    subjects = data['subject'].astype(str)  # 每个样本所属的 subject 前缀
    print(f'特征矩阵: X={X.shape}, y={y.shape}, subjects={len(set(subjects.tolist()))}')

    # 本数据中实际出现过的类别编号（升序）；以及创建输出目录
    classes = sorted(set(int(v) for v in y.tolist()))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 构造随机森林的工厂函数 ----------
    # 每次调用返回一个未训练的新分类器，供各折和最终模型共用同一套超参数。
    def make_rf():
        return RandomForestClassifier(
            n_estimators=args.n_estimators, random_state=args.random_state,
            n_jobs=args.n_jobs)

    # ============================================================
    # 交叉验证：对每个样本预测一次"没在训练集里见过该样本"的结果
    # ------------------------------------------------------------
    # oof_pred 保存每个样本的折外预测（out-of-fold），初始化 -1 表示尚未预测；
    # fold_rows 记录每一折的 subject/fold 与准确率，稍后写进 metrics。
    # ============================================================
    unique_subjects = sorted(set(subjects.tolist()))
    oof_pred = np.full(len(y), -1, dtype=np.int64)
    fold_rows = []
    # 关键分支 1：有至少 2 个 subject -> 留一 subject 交叉验证（LOSO）。
    # 每折把"一个 subject 的全部样本"作为测试集，其余 subject 作为训练集，
    # 这样测试集受试者从未参与训练，能更真实地反映跨人泛化能力。
    if len(unique_subjects) >= 2:
        scheme = 'leave_one_subject_out'
        for s in unique_subjects:
            te = subjects == s          # 测试集掩码：当前 subject 的全部样本
            tr = ~te                    # 训练集掩码：其余 subject
            clf = make_rf()
            clf.fit(X[tr], y[tr])       # 用其余 subject 训练
            pred = clf.predict(X[te])   # 对留出的 subject 预测
            oof_pred[te] = pred         # 把预测结果写回该 subject 的位置
            acc = accuracy_score(y[te], pred)
            fold_rows.append({'subject': s, 'n': int(te.sum()), 'accuracy': float(acc)})
            print(f'  fold {s}: n={int(te.sum())} acc={acc:.4f}')
    # 关键分支 2：只有 1 个 subject（或无 subject 信息）-> 退回分层 K 折。
    # 这里没有跨人泛化可言，只能在同一受试者内部按类别比例切分评估。
    else:
        scheme = 'stratified_kfold'
        # 折数受最小类样本数限制，避免某折训练集缺类；最多 5 折，至少 2 折
        min_count = min(int((y == k).sum()) for k in classes)
        n_splits = max(2, min(5, min_count))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                              random_state=args.random_state)
        for i, (tr, te) in enumerate(skf.split(X, y)):
            clf = make_rf()
            clf.fit(X[tr], y[tr])
            pred = clf.predict(X[te])
            oof_pred[te] = pred
            acc = accuracy_score(y[te], pred)
            fold_rows.append({'fold': i, 'n': int(len(te)), 'accuracy': float(acc)})
            print(f'  fold {i}: n={len(te)} acc={acc:.4f}')

    # ============================================================
    # 汇总全部折外预测，计算总体指标
    # ------------------------------------------------------------
    # y_true / y_pred 是"每个样本恰好被预测一次"的真实标签与预测标签；
    # 这样算出的准确率、macro-F1、分类报告和混淆矩阵才是完整的评估结果。
    # ============================================================
    mask = oof_pred >= 0                # 只保留确实被预测过的样本（过滤初始化的 -1）
    y_true = y[mask]
    y_pred = oof_pred[mask]
    # 评估时使用的标签集合 = 真实标签中出现过的类别 ∪ 数据集全部类别，保证报告列齐全
    eval_labels = sorted(set(y_true.tolist()) | set(classes))
    # 关键指标：总体准确率、macro-F1（每类 F1 等权平均，缓解类别不平衡）
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', labels=eval_labels,
                        zero_division=0)
    # 分类报告（precision/recall/F1/support），target_names 把编号转成 Wake/N1/...
    report_txt = classification_report(
        y_true, y_pred, labels=eval_labels,
        target_names=[C.STAGE_NAMES[k] for k in eval_labels],
        zero_division=0)
    # 混淆矩阵：行=真实类别，列=预测类别
    cm = confusion_matrix(y_true, y_pred, labels=eval_labels)
    print(f'\n[{scheme}] 总体准确率={acc:.4f} macro-F1={macro_f1:.4f}')
    print(report_txt)
    print('混淆矩阵(行=真实, 列=预测):')
    print(cm)

    # ============================================================
    # 训练最终模型：用全部样本（所有 subject、所有 epoch）重新训练一个随机森林，
    # 保存用于以后对新数据推理；评估阶段用的是上面的折外预测，互不混淆。
    # ============================================================
    clf_final = make_rf()
    clf_final.fit(X, y)
    model_path = out_dir / 'rf_model.joblib'
    joblib.dump(clf_final, model_path)
    # ---------- 汇总并保存结果（配置、指标、报告） ----------
    metrics = {
        'scheme': scheme,                              # 评估方案：LOSO 或分层 K 折
        'n_subjects': len(unique_subjects),
        'n_epochs': int(len(y)),
        'accuracy': float(acc),
        'macro_f1': float(macro_f1),
        'classes': [int(c) for c in eval_labels],
        'class_names': {str(k): C.STAGE_NAMES[k] for k in classes},
        'folds': fold_rows,                            # 每折的 subject/fold 与准确率
        'confusion_matrix': cm.tolist(),
        'n_estimators': args.n_estimators,
        'model_path': str(model_path),
    }
    # rf_metrics.json：机器可读的完整指标；rf_report.txt：文本版分类报告与混淆矩阵
    with open(out_dir / 'rf_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(out_dir / 'rf_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_txt)
        f.write('\n混淆矩阵(行=真实, 列=预测):\n')
        f.write(str(cm))
    print(f'最终模型已保存: {model_path}')


# 只有直接运行本脚本时才执行 main()
if __name__ == '__main__':
    main()
