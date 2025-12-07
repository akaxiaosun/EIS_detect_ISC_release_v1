# make_threshold_table.py —— 生成阈值对比表 threshold_compare.csv
import argparse
import pandas as pd
import numpy as np
from sklearn import metrics
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--thresholds", type=str, default="0.5,0.216,0.137",
                    help="逗号分隔阈值列表，如: 0.5,0.216,0.137")
args = parser.parse_args()

csv = Path("predictions_test.csv")
df = pd.read_csv(csv)

# 自动识别列
label_col = None
prob_col  = None
for c in df.columns:
    lc = c.lower()
    if label_col is None and lc in ["y_true","label","target","y","truth"]:
        label_col = c
    if prob_col is None and ("prob" in lc or "score" in lc or "pred_prob" in lc):
        prob_col = c
if label_col is None or prob_col is None:
    raise RuntimeError(f"列名不明: {df.columns.tolist()} 需要标签列(如 label/y_true)和概率列(如 prob/score)")

y = df[label_col].astype(int).values
p = df[prob_col].astype(float).values

def eval_at(t):
    yhat = (p >= t).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y, yhat, labels=[0,1]).ravel()
    sens = tp/(tp+fn) if (tp+fn)>0 else 0.0  # recall
    spec = tn/(tn+fp) if (tn+fp)>0 else 0.0
    prec = metrics.precision_score(y, yhat, zero_division=0)
    rec  = metrics.recall_score(y, yhat, zero_division=0)
    f1   = metrics.f1_score(y, yhat, zero_division=0)
    acc  = metrics.accuracy_score(y, yhat)
    youden = sens + spec - 1.0
    return {
        "threshold": round(float(t), 6),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "youdenJ": round(youden, 4)
    }

ths = [float(s) for s in args.thresholds.split(",") if s.strip()!=""]
rows = [eval_at(t) for t in ths]
ap = metrics.average_precision_score(y, p)
auc = metrics.roc_auc_score(y, p)

out = pd.DataFrame(rows)
out["AUC"] = round(auc, 4)
out["AP"]  = round(ap, 4)
out.to_csv("threshold_compare.csv", index=False, encoding="utf-8-sig")

print("已生成: threshold_compare.csv")
