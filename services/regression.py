# -*- coding: utf-8 -*-
"""
services/analysis.py —— 线性回归 / 逻辑回归 · 训练与预测
=========================================================
把实验2（城市内涝）里的模型能力做成可复用服务：

    1. load_urban_data()               读取 2/urban_pluvial_flood_risk_dataset.csv
    2. train_linear_regression()       线性回归：预测历史降雨强度 (mm/h)
    3. train_logistic_regression()     逻辑回归：预测是否“积水风险热点”
    4. predict_linear() / predict_logistic()  单样本推理
    5. evaluate_*()                    评估指标（MAE/MSE/R²，准确率/F1/混淆矩阵/AUC）

逻辑回归标签：把 risk_labels 中含 "ponding_hotspot" 视为正类（积水热点）。
这是弱监督标签，已在阶段1 D4 中说明口径，界面会明确标注。
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URBAN_CSV = os.path.join(PROJECT_ROOT, "2", "urban_pluvial_flood_risk_dataset.csv")

# 输入特征顺序（与界面一致）
FEATURES = [
    "latitude", "longitude", "elevation_m",
    "drainage_density_km_per_km2", "storm_drain_proximity_m", "return_period_years",
]
TARGET_REG = "historical_rainfall_intensity_mm_hr"
RISK_PATTERN = "ponding_hotspot"


# =============================================================================
# 数据
# =============================================================================
def load_urban_data(csv_path: str = URBAN_CSV) -> pd.DataFrame | None:
    """读取城市内涝数据集；不存在时返回 None。"""
    if not os.path.isfile(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None
    return df


def prepare_regression(df: pd.DataFrame):
    """去除缺失行，返回 (X, y, df_clean)。"""
    d = df.dropna(subset=FEATURES + [TARGET_REG]).copy()
    return d[FEATURES], d[TARGET_REG].astype(float), d


def prepare_logistic(df: pd.DataFrame):
    """构造二分类标签：risk_labels 含 ponding_hotspot → 1，否则 0。"""
    d = df.copy()
    d["label"] = d["risk_labels"].fillna("").astype(str).str.lower().str.contains(RISK_PATTERN).astype(int)
    d = d.dropna(subset=FEATURES).copy()
    return d[FEATURES], d["label"], d


# =============================================================================
# 线性回归
# =============================================================================
def train_linear_regression(df: pd.DataFrame | None = None, test_size: float = 0.2,
                            random_state: int = 42):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    if df is None:
        df = load_urban_data()
    if df is None:
        raise FileNotFoundError("未找到 2/urban_pluvial_flood_risk_dataset.csv")

    X, y, d = prepare_regression(df)
    if len(d) < 20:
        raise ValueError(f"样本不足（{len(d)} 行），无法训练线性回归")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=random_state)
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    metrics = {
        "MAE": float(mean_absolute_error(y_te, y_pred)),
        "MSE": float(mean_squared_error(y_te, y_pred)),
        "R2": float(r2_score(y_te, y_pred)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }
    return model, metrics, {"y_test": y_te, "y_pred": y_pred, "n": len(d)}


def predict_linear(model, values: dict[str, float]) -> float:
    X_new = pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)
    return float(model.predict(X_new)[0])


# =============================================================================
# 逻辑回归
# =============================================================================
def train_logistic_regression(df: pd.DataFrame | None = None, test_size: float = 0.2,
                              random_state: int = 42, class_weight: str | None = "balanced"):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                 roc_auc_score, confusion_matrix)

    if df is None:
        df = load_urban_data()
    if df is None:
        raise FileNotFoundError("未找到 2/urban_pluvial_flood_risk_dataset.csv")

    X, y, d = prepare_logistic(df)
    if y.nunique() < 2:
        raise ValueError("标签只有一类，无法训练逻辑回归")
    if len(d) < 30:
        raise ValueError(f"样本不足（{len(d)} 行），无法训练逻辑回归")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight=class_weight))
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    try:
        proba = model.predict_proba(X_te)[:, 1]
        auc = float(roc_auc_score(y_te, proba))
    except Exception:
        proba = np.array([])
        auc = float("nan")

    metrics = {
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "precision": float(precision_score(y_te, y_pred, zero_division=0)),
        "recall": float(recall_score(y_te, y_pred, zero_division=0)),
        "f1": float(f1_score(y_te, y_pred, zero_division=0)),
        "roc_auc": auc,
        "pos_rate": float(y.mean()),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "n_pos": int(y.sum()),
        "n": int(len(d)),
        "class_weight": class_weight,
        "label_rule": "risk_labels 含 ponding_hotspot → 正类（1）",
    }
    cm = confusion_matrix(y_te, y_pred).tolist()
    return model, metrics, {"y_test": y_te, "y_pred": y_pred, "proba": proba,
                            "cm": cm, "positive_rate": float(y.mean())}


def predict_logistic(model, values: dict[str, float]) -> tuple[int, float]:
    """返回 (类别 0/1, 正类概率)"""
    X_new = pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)
    proba = float(model.predict_proba(X_new)[0][1])
    return int(proba >= 0.5), proba


__all__ = [
    "FEATURES", "TARGET_REG", "RISK_PATTERN", "load_urban_data",
    "prepare_regression", "prepare_logistic", "train_linear_regression",
    "train_logistic_regression", "predict_linear", "predict_logistic",
]
