# 🤖 Project 2: Data Classification Using AI

> **DecodeLabs | Industrial Training Kit | Batch 2026**  
> Track: Artificial Intelligence → Supervised Learning  
> Milestone: Data Classification Using K-Nearest Neighbors (KNN)

---

## 📌 Project Overview

This project demonstrates the complete supervised learning pipeline for data classification using the classic **Iris Benchmark Dataset**. The goal is to train a **K-Nearest Neighbors (KNN)** model that can accurately classify iris flowers into one of three species based on four physical measurements.

Instead of writing manual if/else rules (heuristic approach), the machine **derives its own decision logic** from labeled training data — the core principle of supervised learning.

---

## 🎯 Objectives

- Load and explore a real-world dataset
- Apply feature scaling to remove measurement bias
- Split data into training and testing sets
- Train a KNN classification model
- Evaluate performance using Confusion Matrix and F1 Score
- Visualise the full pipeline from raw data to intelligent decision making

---

## 🗂️ Project Structure

```
project2/
│
├── project2_ai_classification.py   # Main Python script (full pipeline)
├── project2_results.png            # 8-panel visualisation output
└── README.md                       # This file
```

---

## 📦 Dataset — The Iris Benchmark

| Property    | Value                                      |
|-------------|--------------------------------------------|
| Samples     | 150 (balanced — 50 per class)              |
| Classes     | 3 (Setosa, Versicolor, Virginica)          |
| Features    | 4                                          |
| Source      | `sklearn.datasets.load_iris()`             |

**Features (Input — X):**
| # | Feature Name       | Unit |
|---|--------------------|------|
| 1 | Sepal Length       | cm   |
| 2 | Sepal Width        | cm   |
| 3 | Petal Length       | cm   |
| 4 | Petal Width        | cm   |

**Target (Output — y):**
| Label | Class       |
|-------|-------------|
| 0     | Setosa      |
| 1     | Versicolor  |
| 2     | Virginica   |

---

## ⚙️ Pipeline — IPO Framework

```
INPUT  →  PROCESS  →  OUTPUT
```

### INPUT
- Raw Iris data loaded from scikit-learn
- Feature Scaling using `StandardScaler` (mean = 0, variance = 1)

### PROCESS
- Train-Test Split: **80% training / 20% testing** (stratified, shuffled)
- Elbow Method to find the **optimal value of K**
- KNN model trained using `KNeighborsClassifier`

### OUTPUT
- **Confusion Matrix** — breakdown of TP, FP, FN, TN per class
- **F1 Score** — harmonic mean of Precision and Recall

---

## 🧠 Algorithm — K-Nearest Neighbors (KNN)

**Proximity Principle:** *Similar things exist in close proximity.*

KNN classifies a new data point by looking at the **K closest training examples** and assigning the **majority class** among them.

```
Steps:
  1. Calculate Euclidean distance from the new point to all training points
  2. Select the K nearest neighbours
  3. Majority vote → assign that class label
```

**Choosing K — The Elbow Method:**
- K too small (K=1) → Overfitting (memorises noise)
- K too large (K=100) → Underfitting (too generic)
- **Optimal K** = the "elbow" point with the lowest error rate

---

## 🔧 Installation & Requirements

### Prerequisites
- Python 3.8+
- pip

### Install Dependencies

```bash
pip install scikit-learn pandas numpy matplotlib seaborn
```

Or using the requirements list:

```
scikit-learn
pandas
numpy
matplotlib
seaborn
```

---

## ▶️ How to Run

```bash
python project2_ai_classification.py
```

That's it. The script will:
1. Load and display the dataset
2. Scale features and show before/after comparison
3. Perform the train-test split
4. Search for the optimal K (k=1 to k=30)
5. Train the final KNN model
6. Print the full evaluation report
7. Save `project2_results.png` with all visualisations
8. Run a live prediction demo on 3 sample flowers

---

## 📊 Results

| Metric              | Value   |
|---------------------|---------|
| **Accuracy**        | 96.67%  |
| **F1 Score (macro)**| 0.9666  |
| Setosa F1           | 1.0000  |
| Versicolor F1       | 0.9524  |
| Virginica F1        | 0.9474  |
| Optimal K           | 1       |
| Train samples       | 120     |
| Test samples        | 30      |

### Confusion Matrix

```
               Predicted
               Setosa  Versicolor  Virginica
Actual Setosa  [  10        0           0  ]
    Versicolor [   0       10           0  ]
     Virginica [   0        1           9  ]
```

Only **1 misclassification** out of 30 test samples (a Virginica predicted as Versicolor).

---

## 📈 Visualisations (project2_results.png)

The output image contains 8 panels:

| Panel | Description |
|-------|-------------|
| 1 | Class distribution bar chart |
| 2 | Mean feature values per class (line plot) |
| 3 | Raw data scatter (before scaling) |
| 4 | Standardised data scatter (after scaling) |
| 5 | Elbow curve — error rate vs K value |
| 6 | Confusion matrix heatmap |
| 7 | F1 score per class (bar chart) |
| 8 | Project summary card |

---

## 💡 Key Concepts Covered

| Concept | Description |
|---------|-------------|
| **Supervised Learning** | Training on labeled data to predict unseen examples |
| **StandardScaler** | Normalises features so no single measurement dominates KNN distance |
| **Train-Test Split** | Keeps test data locked away to simulate real-world unseen data |
| **Stratified Shuffle** | Ensures all 3 classes are proportionally represented in both sets |
| **Confusion Matrix** | Shows TP, FP, FN, TN — more informative than accuracy alone |
| **F1 Score** | Harmonic mean of Precision & Recall — robust metric for classification |
| **Accuracy Mirage** | Why high accuracy can be misleading on imbalanced datasets |

---

## 🔮 What's Next

This project establishes the **foundation** of the supervised learning pipeline. The next steps in the DecodeLabs AI track build on this:

```
Project 2 (KNN Classification)
        ↓
Deep Learning & Neural Networks
        ↓
Computer Vision & CNNs
```

---

## 📬 Contact

**DecodeLabs**  
📞 +91 89330 06408  
✉️ decodelabs.tech@gmail.com  
🌐 www.decodelabs.tech  
📍 Greater Lucknow, India

---

*DecodeLabs Industrial Training Kit — Batch 2026 | Powered by DecodeLabs*
