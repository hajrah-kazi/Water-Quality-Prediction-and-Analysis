# Water Quality Prediction and Analysis

> **Water Quality Screening & Diagnostic Studio** — End-to-end, leak-free Machine Learning pipeline, executed Jupyter Notebook, and interactive Streamlit dashboard for water potability screening using `water_potability.csv`.

---

## Project & Internship Metadata

| Field | Details |
| :--- | :--- |
| **Project Title** | **Water Quality Prediction and Analysis** |
| **Author** | **Hajrah Saleha Kazi** |
| **Programme / Track** | **VOIS For Tech_AICTE November Batch_AI/ML Internship_Project_2026-27** |
| **Partner / Organization** | Edunet Foundation / VOIS |
| **AICTE Student ID** | `[AICTE Student ID]` |
| **Registered Internship Email** | `[Registered Internship Email]` |

---

## Problem Statement & Unique Angle

Water potability depends on multiple interacting chemical and physical measurements (`ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, and `Turbidity`). Raw measurements present three practical machine learning challenges:

1. **Significant Missing Sensor Data:** `38.61%` of rows (`1,265` of `3,276`) contain missing readings across `Sulfate`, `ph`, and `Trihalomethanes`.
2. **Class Imbalance:** `60.99%` of samples are Non-Potable (`0`) vs. `39.01%` Potable (`1`), causing naive unweighted linear classifiers to collapse to predicting `0` for every sample (`60.98%` Accuracy, `0.00` F1).
3. **Near-Zero Linear Correlations:** Individual features show weak linear correlation with `Potability` (`|r| <= 0.034`), requiring non-linear tree ensembles to capture multi-parameter boundaries.

To solve this rigorously, this project implements a **zero-leakage scikit-learn Pipeline** and an interactive **Water Quality Screening & Diagnostic Studio** featuring an Imbalance Lab, Parameter Health Explorer, Interactive Decision Threshold Arena, Single-Sample & Batch CSV Scorer, and transparent screening caveats.

---

## Architecture (Zero-Leakage ML Pipeline)

```mermaid
flowchart LR
    A["water_potability.csv<br/>(3,276 rows, 9 features)"] --> B["Stratified 80/20 Split<br/>(2,620 Train / 656 Test)"]
    B --> C["SimpleImputer<br/>(strategy='median', fit on Train only)"]
    C --> D["StandardScaler<br/>(Logistic Regression only)"]
    C --> E["Tree-Based Pipelines<br/>(DT, Random Forest, HistGB)"]
    D --> F["Class-Balanced Logistic Regression"]
    E --> G["Model Evaluation & Artifacts<br/>(models/*.joblib, models/metrics.json, assets/*.png)"]
    F --> G
    G --> H["Streamlit Diagnostic Studio<br/>(app.py)"]
```

---

## Dataset Summary (`water_potability.csv`)

- **Total Samples:** `3,276` rows × `10` columns (`0` duplicate rows)
- **Complete Rows:** `2,011` (`61.39%`) | **Rows with ≥1 Missing Value:** `1,265` (`38.61%`)
- **Missing Value Breakdown:**
  - `Sulfate`: `781` missing (`23.84%`)
  - `ph`: `491` missing (`14.99%`)
  - `Trihalomethanes`: `162` missing (`4.95%`)
- **Target (`Potability`):**
  - `0` (Non-Potable): `1,998` samples (`60.99%`)
  - `1` (Potable): `1,278` samples (`39.01%`)

![Class Imbalance and Missingness](assets/class_imbalance_and_missingness.png)

---

## Model Benchmark Results (Hold-Out Test Set, n = 656)

All models are wrapped inside scikit-learn `Pipeline` objects with `SimpleImputer(strategy="median")` fit strictly on `X_train` and `class_weight="balanced"`.

| Model | Tier | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | Core Ensemble | **0.6723** | 0.6306 | 0.3867 | 0.4794 | **0.6661** |
| **Decision Tree** | Core Interpretable | 0.6601 | **0.6341** | 0.3047 | 0.4116 | 0.6297 |
| **Logistic Regression** | Core Baseline | 0.5244 | 0.4146 | **0.5312** | 0.4658 | 0.5474 |
| **HistGradientBoosting** | Bonus Ensemble | 0.6387 | 0.5419 | 0.4805 | **0.5093** | 0.6466 |
| *Unweighted Logistic Regression* | *Diagnostic Trap* | *0.6098* | *0.0000* | *0.0000* | *0.0000* | *0.5481* |

> **Why Accuracy Alone Misleads:** The unweighted Logistic Regression diagnostic check achieves `60.98%` Accuracy by predicting `Non-Potable (0)` for **all 656 test rows** (`Recall = 0.0000`, `F1 = 0.0000`). Evaluating Precision, Recall, F1-score, Confusion Matrices, and ROC-AUC prevents silent majority-class collapse.

| Model Comparison | Confusion Matrices | Feature Importance |
| :---: | :---: | :---: |
| ![Model Comparison](assets/model_comparison_metrics.png) | ![Confusion Matrices](assets/confusion_matrices.png) | ![Feature Importance](assets/feature_importance.png) |

---

## Repository Structure

```text
Water-Quality-Prediction-and-Analysis/
├── app.py                                           # Streamlit Water Quality Screening & Diagnostic Studio
├── requirements.txt                                 # Python dependencies
├── water_potability.csv                             # Dataset (3,276 samples, 9 features + Potability)
├── README.md                                        # Project documentation
├── .gitignore                                       # Git ignore rules
├── notebooks/
│   └── Water_Quality_Prediction_and_Analysis.ipynb  # Executed end-to-end analysis & modeling notebook
├── src/
│   ├── __init__.py
│   ├── config.py                                    # Metadata, feature reference ranges, & diagnostic presets
│   └── train_and_evaluate.py                        # Reproducible leak-free training, CV, & asset export script
├── models/
│   ├── logistic_regression.joblib                   # Saved Logistic Regression Pipeline
│   ├── decision_tree.joblib                         # Saved Decision Tree Pipeline
│   ├── random_forest.joblib                         # Saved Random Forest Pipeline
│   ├── hist_gradient_boosting.joblib                # Saved HistGradientBoosting Pipeline (Bonus)
│   └── metrics.json                                 # Logged audit, CV, test metrics, sweeps & importances
└── assets/
    ├── class_imbalance_and_missingness.png
    ├── feature_distributions_by_potability.png
    ├── correlation_heatmap.png
    ├── model_comparison_metrics.png
    ├── confusion_matrices.png
    ├── roc_curves.png
    └── feature_importance.png
```

---

## Setup & How to Run Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Reproducible Training & Evaluation Script
Generates `models/*.joblib`, `models/metrics.json`, and high-resolution charts in `assets/`:
```bash
python src/train_and_evaluate.py
```

### 3. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
Then open the local URL shown in your terminal (typically `http://localhost:8501`).

### 4. Inspect or Re-run the Jupyter Notebook
```bash
jupyter notebook notebooks/Water_Quality_Prediction_and_Analysis.ipynb
```

---

## Honest Limitations & Lab-Testing Disclaimer

- **Early Screening Only — Not Lab Certification:** Predictions produced by these models are intended strictly for early data-driven screening and educational exploration. They **cannot replace certified laboratory water testing**.
- **Dataset Scope & Missing Safety Signals:** `water_potability.csv` measures 9 physicochemical attributes and omits critical health indicators such as *E. coli*/coliform bacteria, heavy metals (lead, arsenic), nitrates, and chemical pesticides.
- **Benchmark Characteristics:** Substantial missingness (`Sulfate` 23.84%, `ph` 14.99%, `Trihalomethanes` 4.95%) and overlapping class distributions limit achievable ROC-AUC to ~`0.67`. Real-world deployment requires local calibration, microbiological testing, and regulatory compliance checks.
