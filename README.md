# EIS_detect_ISC 复现包（release_v1）

## 环境
- Python 3.10（conda 环境均可）
- 依赖：numpy 1.23.x, pandas, scikit-learn, matplotlib

## 数据
- `predictions_test.csv`：评估集（含真实标签与预测概率）

## 主要曲线/图
- ROC：`roc_curve.png`
- PR：`pr_curve.png`
- 校准：`calibration_curve.png`
- 训练过程：`training_curves.png`
- 混淆矩阵：`confusion_matrix.png`

## 全局指标
- AUC（ROC）：**0.9531**
- AP（PR-AUC）：**0.9675**

## 阈值表现
- **t = 0.500**：Precision=0.9444, Recall=0.8500, Specificity=0.9500, F1=0.8947, Acc=0.9000, YoudenJ=0.8000
- **t = 0.216（主阈值，均衡推荐）**：Precision=0.9153, Recall=0.9000, Specificity=0.9167, F1=0.9076, Acc=0.9083, YoudenJ=0.8167
- **t = 0.137（高召回）**：Precision=0.8382, Recall=0.9500, Specificity=0.8167, F1=0.8906, Acc=0.8833, YoudenJ=0.7667

## 复现步骤
```bash
python tune_threshold.py
python make_extra_figs.py
python make_threshold_table.py --thresholds "0.5,0.216,0.137"
python apply_threshold.py --t 0.216 --out_prefix balanced
python apply_threshold.py --t 0.137 --out_prefix highrecall
python verify_status.py
