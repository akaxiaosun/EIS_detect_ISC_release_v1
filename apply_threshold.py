import argparse
import pandas as pd
from sklearn.metrics import confusion_matrix

parser = argparse.ArgumentParser()
parser.add_argument("--t", type=float, required=True)
parser.add_argument("--out_prefix", type=str, default="thres")
parser.add_argument("--csv", type=str, default="predictions_test.csv")
args = parser.parse_args()

df = pd.read_csv(args.csv)

label_col = next((c for c in df.columns if c.lower() in ["y_true","label","target","y","truth"]), None)
prob_col  = next((c for c in df.columns if ("prob" in c.lower() or "score" in c.lower() or "pred_prob" in c.lower())), None)
if label_col is None or prob_col is None:
    raise RuntimeError(f"列名不明: {df.columns.tolist()}")

y = df[label_col].astype(int)
p = df[prob_col].astype(float)
yhat = (p >= args.t).astype(int)

tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0,1]).ravel()
print(f"t={args.t}  TP={tp} FP={fp} FN={fn} TN={tn}")

df[(y==0) & (yhat==1)].to_csv(f"{args.out_prefix}_FP.csv", index=False, encoding="utf-8-sig")
df[(y==1) & (yhat==0)].to_csv(f"{args.out_prefix}_FN.csv", index=False, encoding="utf-8-sig")
