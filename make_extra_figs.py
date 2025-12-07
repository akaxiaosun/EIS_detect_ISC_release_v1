# make_extra_figs.py  —— 生成 PR 曲线和概率校准曲线
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn import metrics

# 可选的校准导入（没有也能跑 PR）
try:
    from sklearn.calibration import calibration_curve
    HAS_CAL = True
except Exception:
    HAS_CAL = False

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

# === 1) PR 曲线 ===
precision, recall, _ = metrics.precision_recall_curve(y, p)
ap = metrics.average_precision_score(y, p)

plt.figure()
plt.step(recall, precision, where="post", label=f"AP={ap:.4f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend(loc="best")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("pr_curve.png", dpi=200)
plt.close()

# === 2) 概率校准曲线（可选）===
if HAS_CAL:
    # strategy="uniform"：等宽分箱，n_bins=10 足够
    prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="uniform")
    plt.figure()
    plt.plot([0,1],[0,1], linestyle="--", label="Perfectly calibrated")
    plt.plot(prob_pred, prob_true, marker="o", label="Model")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title("Calibration Curve")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("calibration_curve.png", dpi=200)
    plt.close()
    print("已生成: pr_curve.png, calibration_curve.png")
else:
    print("已生成: pr_curve.png（未安装校准模块，跳过 calibration_curve.png）")
