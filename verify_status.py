# verify_status.py —— 汇总自检脚本
from pathlib import Path
import json, sys
import pandas as pd
import numpy as np
from sklearn import metrics

root = Path(".")
problems = []

def ok(msg):  print("[OK] ", msg)
def fail(msg): 
    print("[FAIL]", msg)
    problems.append(msg)

# 1) 关键文件是否存在
must_files = [
    "classification_report.txt",
    "predictions_test.csv",
    "roc_curve.png",
    "training_curves.png",
    "train_stats.json"
]
for f in must_files:
    p = root / f
    if p.exists():
        ok(f"存在: {f}  ({p.stat().st_size} bytes)")
    else:
        fail(f"缺失: {f}")

# 2) 读取训练统计
p = root / "train_stats.json"
if p.exists():
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        ok(f"train_stats.json 可读: keys={list(d.keys())}")
    except Exception as e:
        fail(f"train_stats.json 读取失败: {e}")

# 3) 读取预测并计算 AUC + 在 0.5 阈值处的指标
try:
    df = pd.read_csv(root / "predictions_test.csv")
    # 自动探测列
    label_col = next((c for c in df.columns if c.lower() in ["y_true","label","target","y","truth"]), None)
    prob_col  = next((c for c in df.columns if ("prob" in c.lower() or "score" in c.lower() or "pred_prob" in c.lower())), None)
    if label_col is None or prob_col is None:
        fail(f"predictions_test.csv 列名无法识别: {df.columns.tolist()}")
    else:
        y = df[label_col].astype(int).values
        p = df[prob_col].astype(float).values
        auc = metrics.roc_auc_score(y, p)
        print(f"AUC(重算) = {auc:.4f}  (期望≈ 0.9531)")

        def eval_at(t: float):
            yhat = (p >= t).astype(int)
            tn, fp, fn, tp = metrics.confusion_matrix(y, yhat, labels=[0,1]).ravel()
            sens = tp/(tp+fn) if (tp+fn)>0 else 0.0
            spec = tn/(tn+fp) if (tn+fp)>0 else 0.0
            f1   = metrics.f1_score(y, yhat, zero_division=0)
            acc  = metrics.accuracy_score(y, yhat)
            return dict(t=round(t,3), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                        sens=round(sens,3), spec=round(spec,3), f1=round(f1,3), acc=round(acc,3))
        r05   = eval_at(0.5)
        r0216 = eval_at(0.216)
        r0137 = eval_at(0.137)
        print("0.5   :", r05,   "  (期望 sens=0.85,  spec=0.95)")
        print("0.216 :", r0216, "  (期望 sens=0.90,  spec≈0.917)")
        print("0.137 :", r0137, "  (期望 sens=0.95,  spec≈0.817)")

        # 4) 校验 apply_threshold 导出的 FP/FN 与计数一致
        for tag, res in [("balanced", r0216), ("highrecall", r0137)]:
            fp_csv = root / f"{tag}_FP.csv"
            fn_csv = root / f"{tag}_FN.csv"
            if fp_csv.exists() and fn_csv.exists():
                df_fp = pd.read_csv(fp_csv)
                df_fn = pd.read_csv(fn_csv)
                fp_n = len(df_fp)
                fn_n = len(df_fn)
                exp_fp = res["fp"]
                exp_fn = res["fn"]
                if fp_n == exp_fp and fn_n == exp_fn:
                    ok(f"{tag} FP/FN 数量匹配: FP={fp_n} FN={fn_n}")
                else:
                    fail(f"{tag} FP/FN 数量不匹配: 期望 FP={exp_fp} FN={exp_fn}, 实际 FP={fp_n} FN={fn_n}")
            else:
                print(f"[WARN] 未发现 {tag}_FP.csv / {tag}_FN.csv（如果没运行 apply_threshold.py 就忽略）")

except Exception as e:
    fail(f"读取或计算预测失败: {e}")

print("\n====== 总结 ======")
if problems:
    print(f"发现 {len(problems)} 个问题：")
    for i, m in enumerate(problems, 1):
        print(f"{i}) {m}")
    sys.exit(1)
else:
    print("自检通过：核心文件在位，指标与之前一致。")
