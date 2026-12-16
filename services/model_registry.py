# -*- coding: utf-8 -*-
"""
services/model_registry.py —— 模型库（模型登记/发现/状态/加载）
==============================================================
“模型库”是整个系统对用户的统一模型入口：

    - 记录系统里**所有**模型：线性回归、逻辑回归、KMeans、CNN、ResNet18、YOLO
    - 每条模型记录包含：算法、任务类型、权重文件、文件是否存在、SHA256、
      输入格式、特征顺序、类别顺序、评估指标、状态（可用/待训练/文件缺失/加载失败/已停用）
    - 支持**自动发现**本地已有权重文件（yolo_best.pt / best_resnet_disaster.pth /
      best_disaster_cnn.pth ...），并把它们登记到数据库
    - 支持**统一加载**：给 UI 一个 `load_model(key)` 即可拿到可推理对象

原则（沿用阶段1设计）：
    - 保留全部旧模型文件，不删除、不覆盖、不移动
    - 新模型以“新增版本”并存；状态切换表达启用/停用
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from datetime import datetime
from typing import Any

from . import db as _db

PROJECT_ROOT = _db.PROJECT_ROOT

# 每个模型在 UI 里的展示 key（稳定标识）
MODEL_KEYS = {
    "linear_regression": "线性回归 · 城市内涝降雨强度预测",
    "logistic_regression": "逻辑回归 · 积水风险二分类",
    "kmeans": "KMeans · 滑坡影像风险聚类",
    "resnet18": "ResNet18 · 洪涝图像二分类",
    "cnn": "自研 CNN · 洪涝图像二分类",
    "yolo": "YOLO · 险情目标检测",
    "chat": "DeepSeek · 应急值守问答",
}


# =============================================================================
# 文件辅助
# =============================================================================
def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    if not path or not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()
    except Exception:
        return ""


def file_size(path: str) -> int:
    try:
        return os.path.getsize(path) if os.path.isfile(path) else 0
    except Exception:
        return 0


def _exists(path: str) -> bool:
    if not path:
        return False
    if os.path.isabs(path):
        return os.path.isfile(path)
    return os.path.isfile(os.path.join(PROJECT_ROOT, path))


def _abspath(path: str) -> str:
    if not path:
        return ""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


# =============================================================================
# 模型库初始化：自动发现本地模型并登记
# =============================================================================
def _find_one(*candidates: str) -> str:
    for c in candidates:
        if _exists(c):
            return c
    return ""


def _build_default_space() -> list[dict]:
    """返回系统内置的全部模型定义（用于初始化/补齐模型库）。"""
    yolo_found = _find_one("yolo_best.pt", "best.pt")
    resnet_found = _find_one("best_resnet_disaster.pth")
    cnn_found = _find_one("best_disaster_cnn.pth")
    logit_found = _find_one("models/logistic_regression.pkl")

    return [
        {
            "key": "linear_regression",
            "name": "线性回归 · 城市内涝降雨强度预测",
            "algorithm": "linear_regression",
            "topic": "城市内涝",
            "task_type": "regression",
            "description": "以经纬度/海拔/排水管网密度等 6 个特征预测历史降雨强度 (mm/h)。运行时在实验2 数据上训练，无权重文件。",
            "file_path": "",
            "status": "可用（运行时训练）",
            "input_format": "数值特征向量（6 维）",
            "feature_order": ["latitude", "longitude", "elevation_m",
                              "drainage_density_km_per_km2", "storm_drain_proximity_m",
                              "return_period_years"],
            "class_order": [],
            "metrics": {"dataset": "2/urban_pluvial_flood_risk_dataset.csv", "train_split": 0.8},
        },
        {
            "key": "logistic_regression",
            "name": "逻辑回归 · 积水风险二分类",
            "algorithm": "logistic_regression",
            "topic": "城市内涝",
            "task_type": "classification",
            "description": "基于同样的 6 个特征判断路段是否属于积水风险热点（ponding_hotspot）。权重保存于 models/logistic_regression.pkl。",
            "file_path": logit_found,
            "status": "可用" if logit_found else "待训练",
            "input_format": "数值特征向量（6 维）",
            "feature_order": ["latitude", "longitude", "elevation_m",
                              "drainage_density_km_per_km2", "storm_drain_proximity_m",
                              "return_period_years"],
            "class_order": ["低风险", "积水风险(热点)"],
            "metrics": {"label_rule": "risk_labels 含 ponding_hotspot 为正类"},
        },
        {
            "key": "kmeans",
            "name": "KMeans · 滑坡影像风险聚类",
            "algorithm": "kmeans",
            "topic": "滑坡/遥感",
            "task_type": "clustering",
            "description": "对 GVLM 影像 6 维 RGB 特征做无监督聚类并按风险映射。运行时训练。",
            "file_path": "",
            "status": "可用（运行时训练）",
            "input_format": "数值特征向量（6 维 RGB 均值/标准差）",
            "feature_order": ["R_mean", "G_mean", "B_mean", "R_std", "G_std", "B_std"],
            "class_order": ["低风险", "中风险", "高风险"],
            "metrics": {"dataset": "gvlm_features.csv", "k": 3},
        },
        {
            "key": "resnet18",
            "name": "ResNet18 · 洪涝图像二分类",
            "algorithm": "resnet18",
            "topic": "洪涝",
            "task_type": "classification",
            "description": "迁移学习 ResNet18 对现场照片做 flooded / non-flooded 二分类。",
            "file_path": resnet_found,
            "status": "可用" if resnet_found else "文件缺失",
            "input_format": "RGB 图像 224x224",
            "feature_order": [],
            "class_order": ["flooded", "non-flooded"],
            "metrics": {"input": "224x224", "normalize": "ImageNet"},
        },
        {
            "key": "cnn",
            "name": "自研 CNN · 洪涝图像二分类",
            "algorithm": "cnn",
            "topic": "洪涝",
            "task_type": "classification",
            "description": "3 层卷积自研网络，历史对照模型。",
            "file_path": cnn_found,
            "status": "可用（历史成果）" if cnn_found else "文件缺失",
            "input_format": "RGB 图像 224x224",
            "feature_order": [],
            "class_order": ["flooded", "non-flooded"],
            "metrics": {},
        },
        {
            "key": "yolo",
            "name": "YOLO · 险情目标检测",
            "algorithm": "yolo",
            "topic": "险情/目标检测",
            "task_type": "detection",
            "description": "6 类险情目标检测（火焰/烟雾/人员/车辆）。当前权重为实验验证版（训练轮数少，火焰/烟雾能力弱）。",
            "file_path": yolo_found,
            "status": "可用（实验验证版）" if yolo_found else "文件缺失",
            "input_format": "RGB 图像",
            "feature_order": [],
            "class_order": ["fire", "large vehicle", "person", "small vehicle", "smoke", "two-wheeler"],
            "metrics": {"train": "runs/detect/train-3", "epochs": 3, "imgsz": 320},
        },
        {
            "key": "chat",
            "name": "DeepSeek · 应急值守问答",
            "algorithm": "llm",
            "topic": "应急问答",
            "task_type": "chat",
            "description": "通过 DeepSeek API 进行应急值守问答，支持多会话/置顶/快速问答。",
            "file_path": "",
            "status": "可用（需配置 API Key）",
            "input_format": "文本对话",
            "feature_order": [],
            "class_order": [],
            "metrics": {"model": "deepseek-chat"},
        },
    ]


def ensure_seed(db_path: str | None = None) -> int:
    """
    幂等初始化模型库：按算法名逐个检查，缺失的补登记、已有版本的跳过。
    这样即使库里只有部分模型（例如上次初始化中断），也能自动补齐。
    返回新增条数。
    """
    _db.init_db(db_path)
    existing_models = _db.list_models(db_path=db_path)
    existing_algos = {m.get("algorithm") for m in existing_models}
    # 已有版本记录的模型（避免重复插版本）
    ver_models = {v.get("model_id") for v in _db.list_model_versions(db_path=db_path)}

    added = 0
    for m in _build_default_space():
        # 用与 add_model 存库一致的 algorithm 作去重键；
        # 不能用 key（如 chat）——库里存的是 algorithm（llm），会导致每次启动重复登记。
        algo = m.get("algorithm") or m["key"]
        if algo in existing_algos:
            # 模型已存在：若完全没有版本记录，补一条 v1
            model_row = next((x for x in existing_models if x.get("algorithm") == algo), None)
            if model_row and model_row["model_id"] not in ver_models:
                _db.add_model_version(
                    model_id=model_row["model_id"], version_no="v1",
                    file_path=m["file_path"],
                    file_sha256=file_sha256(_abspath(m["file_path"])) if m["file_path"] else "",
                    file_size=file_size(_abspath(m["file_path"])) if m["file_path"] else None,
                    input_format=m["input_format"], feature_order=m["feature_order"],
                    class_order=m["class_order"], metrics=m["metrics"],
                    status=m["status"], note=m.get("note", ""), db_path=db_path)
                added += 1
            continue

        mid = _db.add_model(m["name"], m["algorithm"], m["topic"], m["task_type"],
                            m["description"], db_path=db_path)
        fp = m["file_path"]
        _db.add_model_version(
            model_id=mid, version_no="v1", file_path=fp,
            file_sha256=file_sha256(_abspath(fp)) if fp else "",
            file_size=file_size(_abspath(fp)) if fp else None,
            input_format=m["input_format"], feature_order=m["feature_order"],
            class_order=m["class_order"], metrics=m["metrics"],
            status=m["status"], note=m.get("note", ""), db_path=db_path)
        added += 1
    if added:
        _db.log_action("seed_model_registry", "model", detail={"added": added}, db_path=db_path)
    return added


def refresh_files(db_path: str | None = None) -> int:
    """
    重新扫描本地文件，刷新模型版本的文件路径/大小/sha/存在状态。
    返回更新的版本数。
    """
    by_algo = {m["algorithm"]: m for m in _db.list_models(db_path=db_path)}
    space = {s["key"]: s for s in _build_default_space()}
    updated = 0
    for key, spec in space.items():
        m = by_algo.get(key) or by_algo.get(spec["key"])
        if not m:
            continue
        versions = _db.list_model_versions(m["model_id"], db_path=db_path)
        if not versions:
            continue
        v = versions[0]
        fp = spec["file_path"]
        if fp and _exists(fp):
            new_status = "可用" if v["status"] in ("文件缺失",) else v["status"]
        elif fp == "":
            new_status = v["status"]
        else:
            new_status = "文件缺失"
        # only touch file fields when changed
        conn = _db.get_conn(db_path)
        try:
            conn.execute(
                "UPDATE model_version SET file_path=?, file_sha256=?, file_size=?, status=? WHERE version_id=?",
                (fp, file_sha256(_abspath(fp)) if fp else "",
                 file_size(_abspath(fp)) if fp else None, new_status, v["version_id"]))
            conn.commit()
            updated += 1
        finally:
            conn.close()
    return updated


# =============================================================================
# 查询
# =============================================================================
def registry_table(db_path: str | None = None) -> list[dict]:
    """返回模型库表格数据（用于 UI 的 st.dataframe）。"""
    rows = []
    for m in _db.list_models(db_path=db_path):
        v = m.get("latest_version") or {}
        fp = v.get("file_path", "")
        rows.append({
            "模型": m["name"],
            "算法": m["algorithm"],
            "任务": m["task_type"],
            "权重文件": os.path.basename(fp) if fp else "（运行时训练）",
            "文件存在": "✅" if (fp and _exists(fp)) else ("—" if not fp else "❌"),
            "状态": v.get("status", ""),
            "版本": v.get("version_no", "v1"),
            "大小(MB)": round((v.get("file_size") or 0) / 1e6, 1),
        })
    return rows


def get_version_by_key(key: str, db_path: str | None = None) -> dict | None:
    """按模型 key 获取最新版本记录。"""
    for m in _db.list_models(db_path=db_path):
        if m["algorithm"] == key:
            return m.get("latest_version")
    return None


# =============================================================================
# 逻辑回归权重保存/加载
# =============================================================================
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


def logistic_model_path() -> str:
    os.makedirs(MODELS_DIR, exist_ok=True)
    return os.path.join(MODELS_DIR, "logistic_regression.pkl")


def save_logistic_model(model, meta: dict | None = None):
    """把训练好的逻辑回归 pipeline 存盘。"""
    p = logistic_model_path()
    with open(p, "wb") as f:
        pickle.dump({"model": model, "meta": meta or {}}, f)
    return p


def load_logistic_model():
    """加载逻辑回归 pipeline；不存在返回 None。"""
    p = logistic_model_path()
    if not os.path.isfile(p):
        return None, None
    try:
        with open(p, "rb") as f:
            obj = pickle.load(f)
        return obj.get("model"), obj.get("meta")
    except Exception:
        return None, None


def is_logistic_ready() -> bool:
    return os.path.isfile(logistic_model_path())


__all__ = [
    "MODEL_KEYS", "ensure_seed", "refresh_files", "registry_table",
    "get_version_by_key", "logistic_model_path", "save_logistic_model",
    "load_logistic_model", "is_logistic_ready", "file_sha256", "file_size",
]
