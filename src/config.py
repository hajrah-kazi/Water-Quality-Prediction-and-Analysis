"""
Project configuration, metadata, feature specifications, and diagnostic presets.

Project Title: Water Quality Prediction and Analysis
Author: Hajrah Saleha Kazi
Programme: VOIS For Tech_AICTE November Batch_AI/ML Internship_Project_2026-27 (Edunet Foundation / VOIS)
AICTE Student ID: [AICTE Student ID]
Registered Email: [Registered Internship Email]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "water_potability.csv"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Project & Internship Metadata
PROJECT_METADATA: dict[str, str] = {
    "project_title": "Water Quality Prediction and Analysis",
    "studio_subtitle": "Water Quality Screening & Diagnostic Studio",
    "author": "Hajrah Saleha Kazi",
    "programme": "VOIS For Tech_AICTE November Batch_AI/ML Internship_Project_2026-27",
    "organization": "Edunet Foundation / VOIS",
    "aicte_student_id": "[AICTE Student ID]",
    "registered_email": "[Registered Internship Email]",
}

TARGET_COL = "Potability"
FEATURE_COLS: list[str] = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

# Feature specifications and general drinking-water reference ranges
# NOTE: Reference ranges are informational context from general drinking-water
# guidelines (e.g., WHO / BIS / EPA) and are NOT a substitute for certified lab testing.
FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "ph": {
        "label": "pH Level",
        "unit": "pH units",
        "ref_min": 6.5,
        "ref_max": 8.5,
        "ref_label": "6.5 – 8.5 (WHO/EPA operational range)",
        "slider_min": 0.0,
        "slider_max": 14.0,
        "step": 0.1,
        "description": "Acid-base balance of water; extreme values cause corrosion or bitter taste.",
    },
    "Hardness": {
        "label": "Hardness",
        "unit": "mg/L as CaCO₃",
        "ref_min": 60.0,
        "ref_max": 200.0,
        "ref_label": "60 – 200 mg/L (Soft to moderately hard context)",
        "slider_min": 40.0,
        "slider_max": 330.0,
        "step": 1.0,
        "description": "Concentration of dissolved calcium and magnesium salts.",
    },
    "Solids": {
        "label": "Total Dissolved Solids (TDS)",
        "unit": "ppm (mg/L)",
        "ref_min": 50.0,
        "ref_max": 1000.0,
        "ref_label": "≤ 500–1,000 ppm (Palatability reference; dataset spans higher)",
        "slider_min": 300.0,
        "slider_max": 62000.0,
        "step": 100.0,
        "description": "Dissolved minerals and salts; high values alter taste and scale pipes.",
    },
    "Chloramines": {
        "label": "Chloramines",
        "unit": "ppm (mg/L)",
        "ref_min": 0.5,
        "ref_max": 4.0,
        "ref_label": "≤ 4.0 ppm (EPA disinfectant residual reference)",
        "slider_min": 0.3,
        "slider_max": 13.5,
        "step": 0.1,
        "description": "Disinfectant formed by combining chlorine and ammonia in water treatment.",
    },
    "Sulfate": {
        "label": "Sulfate",
        "unit": "mg/L",
        "ref_min": 0.0,
        "ref_max": 250.0,
        "ref_label": "≤ 250 mg/L (Secondary taste/aesthetic threshold)",
        "slider_min": 120.0,
        "slider_max": 490.0,
        "step": 1.0,
        "description": "Naturally occurring mineral anion; elevated levels affect taste.",
    },
    "Conductivity": {
        "label": "Electrical Conductivity",
        "unit": "μS/cm",
        "ref_min": 50.0,
        "ref_max": 400.0,
        "ref_label": "≤ 400 μS/cm (General freshwater reference)",
        "slider_min": 180.0,
        "slider_max": 760.0,
        "step": 5.0,
        "description": "Ability of water to conduct electrical current, reflecting ionic concentration.",
    },
    "Organic_carbon": {
        "label": "Total Organic Carbon (TOC)",
        "unit": "ppm (mg/L)",
        "ref_min": 0.0,
        "ref_max": 4.0,
        "ref_label": "≤ 2–4 ppm (Treated drinking water TOC context)",
        "slider_min": 2.0,
        "slider_max": 30.0,
        "step": 0.2,
        "description": "Carbon bound in organic compounds; precursor for disinfection byproducts.",
    },
    "Trihalomethanes": {
        "label": "Trihalomethanes (THMs)",
        "unit": "μg/L (ppb)",
        "ref_min": 0.0,
        "ref_max": 80.0,
        "ref_label": "≤ 80 μg/L (EPA regulatory THM reference)",
        "slider_min": 0.5,
        "slider_max": 125.0,
        "step": 0.5,
        "description": "Disinfection byproducts formed when chlorine reacts with organic matter.",
    },
    "Turbidity": {
        "label": "Turbidity",
        "unit": "NTU",
        "ref_min": 0.0,
        "ref_max": 5.0,
        "ref_label": "≤ 1.0–5.0 NTU (WHO aesthetic/filtration reference)",
        "slider_min": 1.0,
        "slider_max": 7.0,
        "step": 0.05,
        "description": "Cloudiness caused by suspended solids; hinders disinfection.",
    },
}

# Realistic presets derived from dataset ranges to explore model behavior & imputation
SAMPLE_PRESETS: dict[str, dict[str, Any]] = {
    "Balanced Sample": {
        "description": "Near-median water chemistry profile with neutral pH (~7.1) and moderate mineral content.",
        "values": {
            "ph": 7.10,
            "Hardness": 195.0,
            "Solids": 18500.0,
            "Chloramines": 7.10,
            "Sulfate": 330.0,
            "Conductivity": 410.0,
            "Organic_carbon": 13.8,
            "Trihalomethanes": 65.0,
            "Turbidity": 3.85,
        },
    },
    "High TDS / Conductivity": {
        "description": "Elevated dissolved solids (>42,000 ppm), high electrical conductivity, and elevated sulfate.",
        "values": {
            "ph": 7.60,
            "Hardness": 245.0,
            "Solids": 44500.0,
            "Chloramines": 8.20,
            "Sulfate": 415.0,
            "Conductivity": 640.0,
            "Organic_carbon": 16.5,
            "Trihalomethanes": 79.0,
            "Turbidity": 4.45,
        },
    },
    "Extreme pH": {
        "description": "Strongly acidic/alkaline stress test (pH 3.8) outside the 6.5–8.5 drinking-water band.",
        "values": {
            "ph": 3.80,
            "Hardness": 145.0,
            "Solids": 22000.0,
            "Chloramines": 6.50,
            "Sulfate": 355.0,
            "Conductivity": 490.0,
            "Organic_carbon": 15.2,
            "Trihalomethanes": 72.0,
            "Turbidity": 4.60,
        },
    },
    "Missing Sensor Reading": {
        "description": "Simulates sensor dropouts (pH, Sulfate, Trihalomethanes = NaN) to demonstrate leak-free median imputation.",
        "values": {
            "ph": None,
            "Hardness": 201.0,
            "Solids": 21200.0,
            "Chloramines": 7.35,
            "Sulfate": None,
            "Conductivity": 425.0,
            "Organic_carbon": 14.1,
            "Trihalomethanes": None,
            "Turbidity": 3.95,
        },
    },
}

MODEL_DISPLAY_INFO: dict[str, dict[str, str]] = {
    "logistic_regression": {
        "name": "Logistic Regression",
        "tier": "Core Baseline",
        "note": "SimpleImputer(median) + StandardScaler + LogisticRegression(class_weight='balanced')",
    },
    "decision_tree": {
        "name": "Decision Tree",
        "tier": "Core Interpretable",
        "note": "SimpleImputer(median) + DecisionTreeClassifier(max_depth=8, min_samples_leaf=8, class_weight='balanced')",
    },
    "random_forest": {
        "name": "Random Forest",
        "tier": "Core Ensemble",
        "note": "SimpleImputer(median) + RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=3, class_weight='balanced')",
    },
    "hist_gradient_boosting": {
        "name": "HistGradientBoosting",
        "tier": "Bonus Ensemble",
        "note": "SimpleImputer(median) + HistGradientBoostingClassifier(max_iter=200, max_depth=6, class_weight='balanced')",
    },
}
