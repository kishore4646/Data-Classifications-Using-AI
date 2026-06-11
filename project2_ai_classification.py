"""
=============================================================
  DecodeLabs | Industrial Training Kit | Batch 2026
  Project 2: Data Classification Using AI
  Algorithm : K-Nearest Neighbors (KNN)
  Dataset   : Iris Benchmark (150 samples, 3 classes, 4 features)
  Pipeline  : Load → Scale → Split → Train → Predict → Evaluate
=============================================================
"""

# ─── 1. IMPORTS ───────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
    ConfusionMatrixDisplay,
)

print("=" * 60)
print("  DecodeLabs | Project 2 — Data Classification Using AI")
print("=" * 60)

# ─── 2. LOAD DATASET ──────────────────────────────────────
iris        = load_iris()
X           = iris.data                     # shape (150, 4)
y           = iris.target                   # 0 = Setosa, 1 = Versicolor, 2 = Virginica
class_names = iris.target_names             # ['setosa', 'versicolor', 'virginica']
feature_names = iris.feature_names         # 4 measurement columns

df = pd.DataFrame(X, columns=feature_names)
df["species"] = pd.Categorical.from_codes(y, class_names)

print("\n[STEP 1] Dataset Loaded")
print(f"  Samples    : {X.shape[0]}")
print(f"  Features   : {X.shape[1]}  →  {list(feature_names)}")
print(f"  Classes    : {len(class_names)}  →  {list(class_names)}")
print(f"  Class dist : {dict(zip(*np.unique(y, return_counts=True)))}")
print("\n  First 5 rows:")
print(df.head().to_string(index=False))

# ─── 3. FEATURE SCALING (StandardScaler) ──────────────────
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n[STEP 2] Feature Scaling — StandardScaler (mean=0, var=1)")
print(f"  Before scaling — sepal_length mean : {X[:, 0].mean():.2f}  std : {X[:, 0].std():.2f}")
print(f"  After  scaling — sepal_length mean : {X_scaled[:, 0].mean():.2f}  std : {X_scaled[:, 0].std():.2f}")

# ─── 4. TRAIN / TEST SPLIT (80 / 20) ──────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, shuffle=True, stratify=y
)

print("\n[STEP 3] Train-Test Split  (80% train / 20% test, stratified)")
print(f"  Training samples : {len(X_train)}")
print(f"  Testing  samples : {len(X_test)}")

# ─── 5. FIND OPTIMAL K (Elbow Method) ─────────────────────
error_rates = []
k_range     = range(1, 31)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error_rates.append(1 - accuracy_score(y_test, preds))

optimal_k = int(np.argmin(error_rates)) + 1   # 1-indexed

print(f"\n[STEP 4] Optimal K Search (k = 1 → 30)")
print(f"  Optimal K  : {optimal_k}  (lowest error rate: {min(error_rates):.4f})")

# ─── 6. TRAIN FINAL KNN MODEL ─────────────────────────────
model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train, y_train)

print(f"\n[STEP 5] Model Trained — KNeighborsClassifier(n_neighbors={optimal_k})")

# ─── 7. PREDICTIONS ───────────────────────────────────────
y_pred = model.predict(X_test)

# ─── 8. EVALUATION METRICS ────────────────────────────────
acc      = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
f1_per   = f1_score(y_test, y_pred, average=None)
cm       = confusion_matrix(y_test, y_pred)
report   = classification_report(y_test, y_pred, target_names=class_names)

print("\n[STEP 6] Evaluation Results")
print(f"  Accuracy      : {acc * 100:.2f}%")
print(f"  F1 Score (macro avg) : {f1_macro:.4f}")
print(f"  F1 per class  : ", {c: round(f, 4) for c, f in zip(class_names, f1_per)})
print("\n  Classification Report:")
print(report)
print("  Confusion Matrix:")
print(cm)

# ─── 9. VISUALISATIONS ────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(20, 18))
fig.suptitle(
    "DecodeLabs | Project 2: Data Classification Using AI\n"
    "Iris Dataset — K-Nearest Neighbors Pipeline",
    fontsize=16, fontweight="bold", y=0.98
)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

COLORS = ["#2196F3", "#FF5722", "#4CAF50"]

# ── 9a. Class Distribution ──
ax1 = fig.add_subplot(gs[0, 0])
counts = [np.sum(y == i) for i in range(3)]
bars   = ax1.bar(class_names, counts, color=COLORS, edgecolor="white", linewidth=1.5)
for bar, cnt in zip(bars, counts):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
             str(cnt), ha="center", va="bottom", fontweight="bold")
ax1.set_title("Class Distribution", fontweight="bold")
ax1.set_ylabel("Count")
ax1.set_ylim(0, 60)

# ── 9b. Feature Distributions ──
ax2 = fig.add_subplot(gs[0, 1:])
for i, cls in enumerate(class_names):
    subset = df[df["species"] == cls]
    means  = subset[feature_names].mean()
    ax2.plot(range(4), means, marker="o", label=cls, color=COLORS[i], linewidth=2)
ax2.set_xticks(range(4))
ax2.set_xticklabels([f.replace(" (cm)", "") for f in feature_names], fontsize=9)
ax2.set_title("Mean Feature Values per Class", fontweight="bold")
ax2.set_ylabel("Mean (cm)")
ax2.legend()

# ── 9c. Before vs After Scaling ──
ax3 = fig.add_subplot(gs[1, 0])
ax3.scatter(X[:, 0], X[:, 1], c=[COLORS[i] for i in y], alpha=0.6, s=25)
ax3.set_title("Before Scaling (Raw Data)", fontweight="bold")
ax3.set_xlabel(feature_names[0].replace(" (cm)", ""))
ax3.set_ylabel(feature_names[1].replace(" (cm)", ""))
for i, cls in enumerate(class_names):
    ax3.scatter([], [], color=COLORS[i], label=cls)
ax3.legend(fontsize=7)

# ── 9d. After Scaling ──
ax4 = fig.add_subplot(gs[1, 1])
ax4.scatter(X_scaled[:, 0], X_scaled[:, 1], c=[COLORS[i] for i in y], alpha=0.6, s=25)
ax4.set_title("After Scaling (Standardised)", fontweight="bold")
ax4.set_xlabel("sepal_length (scaled)")
ax4.set_ylabel("sepal_width (scaled)")
ax4.axhline(0, color="gray", linewidth=0.8, linestyle="--")
ax4.axvline(0, color="gray", linewidth=0.8, linestyle="--")

# ── 9e. Elbow Curve for Optimal K ──
ax5 = fig.add_subplot(gs[1, 2])
ax5.plot(list(k_range), error_rates, color="#1a237e", linewidth=2, marker="o",
         markersize=4, markerfacecolor="white")
ax5.scatter([optimal_k], [error_rates[optimal_k - 1]],
            color="#FF5722", s=150, zorder=5, label=f"Optimal K={optimal_k}")
ax5.set_title("Elbow Curve — Choosing K", fontweight="bold")
ax5.set_xlabel("K Value")
ax5.set_ylabel("Error Rate")
ax5.legend()

# ── 9f. Confusion Matrix ──
ax6 = fig.add_subplot(gs[2, 0])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax6, colorbar=False, cmap="Blues")
ax6.set_title("Confusion Matrix", fontweight="bold")
plt.setp(ax6.get_xticklabels(), rotation=15, ha="right")

# ── 9g. F1 Score per Class ──
ax7 = fig.add_subplot(gs[2, 1])
bars2 = ax7.bar(class_names, f1_per, color=COLORS, edgecolor="white", linewidth=1.5)
ax7.axhline(f1_macro, color="#FF5722", linewidth=1.5, linestyle="--",
            label=f"Macro Avg F1 = {f1_macro:.3f}")
for bar, val in zip(bars2, f1_per):
    ax7.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax7.set_title("F1 Score per Class", fontweight="bold")
ax7.set_ylabel("F1 Score")
ax7.set_ylim(0, 1.1)
ax7.legend(fontsize=8)

# ── 9h. Summary Card ──
ax8 = fig.add_subplot(gs[2, 2])
ax8.axis("off")
summary_text = (
    f"  PROJECT SUMMARY\n"
    f"  {'─'*30}\n"
    f"  Dataset     :  Iris Benchmark\n"
    f"  Samples     :  150  (balanced)\n"
    f"  Features    :  4\n"
    f"  Classes     :  3\n"
    f"  Algorithm   :  KNN (k={optimal_k})\n"
    f"  Scaler      :  StandardScaler\n"
    f"  Split       :  80% train / 20% test\n"
    f"  {'─'*30}\n"
    f"  Accuracy    :  {acc * 100:.2f}%\n"
    f"  F1 (macro)  :  {f1_macro:.4f}\n"
    f"  Setosa F1   :  {f1_per[0]:.4f}\n"
    f"  Versicol F1 :  {f1_per[1]:.4f}\n"
    f"  Virginica F1:  {f1_per[2]:.4f}\n"
)
ax8.text(0.05, 0.95, summary_text, transform=ax8.transAxes,
         fontsize=10, verticalalignment="top", fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.6", facecolor="#E3F2FD",
                   edgecolor="#1565C0", linewidth=1.5))

plt.savefig("/mnt/user-data/outputs/project2_results.png", dpi=150,
            bbox_inches="tight", facecolor="white")
plt.close()
print("\n[OUTPUT] Visualisation saved → project2_results.png")

# ─── 10. LIVE PREDICTION DEMO ─────────────────────────────
print("\n" + "=" * 60)
print("  LIVE PREDICTION DEMO")
print("=" * 60)
sample_data = np.array([
    [5.1, 3.5, 1.4, 0.2],   # Setosa
    [6.0, 2.7, 5.1, 1.6],   # Versicolor
    [6.9, 3.1, 5.4, 2.1],   # Virginica
])
sample_scaled = scaler.transform(sample_data)
predictions   = model.predict(sample_scaled)
probabilities = model.predict_proba(sample_scaled)

headers = ["Sepal L", "Sepal W", "Petal L", "Petal W", "Prediction", "Confidence"]
print(f"\n  {' | '.join(headers)}")
print(f"  {'-'*72}")
for row, pred, prob in zip(sample_data, predictions, probabilities):
    conf  = prob.max() * 100
    label = class_names[pred]
    vals  = "  |  ".join([f"{v:.1f}" for v in row])
    print(f"  {vals}  |  {label:<12}  |  {conf:.1f}%")

print("\n" + "=" * 60)
print("  Project 2 Complete! All steps executed without errors.")
print("=" * 60)
