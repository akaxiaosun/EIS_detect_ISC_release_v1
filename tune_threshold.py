import pandas as pd
import numpy as np
from sklearn import metrics

df = pd.read_csv("predictions_test.csv")

# 自动识别列名
label_col = None
prob_col  = None
for c in df.columns:
    lc = c.lower()
    if label_col is None and lc in ["y_true","label","target","y","truth"]:
        label_col = c
    if prob_col is None and ("prob" in lc or "score" in lc or "pred_prob" in lc):
        prob_col = c

if label_col is None or prob_col is None:
    raise RuntimeError(f"列名不明: 找到的列={df.columns.tolist()}，需要包含标签列(如 label/y_true)和概率列(如 prob/score)。")

y = df[label_col].astype(int).values
p = df[prob_col].astype(float).values

def eval_at(t: float):
    yhat = (p >= t).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y, yhat, labels=[0,1]).ravel()
    sens = tp/(tp+fn) if (tp+fn)>0 else 0.0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0.0
    f1   = metrics.f1_score(y, yhat, zero_division=0)
    acc  = metrics.accuracy_score(y, yhat)
    return dict(t=round(t,3), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                sens=round(sens,3), spec=round(spec,3), f1=round(f1,3), acc=round(acc,3))

# 0) AUC 与默认0.5
print("AUC =", round(metrics.roc_auc_score(y, p), 4))
print("At threshold 0.5:", eval_at(0.5))

# 1) Youden J 最优
best_j, best_row = -1.0, None
for t in np.linspace(0,1,1001):
    row = eval_at(float(t))
    j = row["sens"] + row["spec"] - 1
    if j > best_j:
        best_j, best_row = j, row
print("Best Youden J  :", best_row, " (J =", round(best_j,3), ")")

# 2) 召回阈值推荐
target_recall = 0.92
cand = []
for t in np.linspace(0,1,1001):
    row = eval_at(float(t))
    if row["sens"] >= target_recall:
        cand.append(row)
best_high_recall = max(cand, key=lambda r: r["f1"]) if cand else None
print(f"Recommendation for recall >= {target_recall}:", best_high_recall)
