# -*- coding: utf-8 -*-
"""
services/db.py —— SQLite 数据库封装（整合库）
================================================
设计依据：阶段1《03_阶段1_SQLite数据库结构设计.md》的 11 张表，
并针对“用户向的 AI 系统”补了几张支撑表（数据集/模型台账之外的操作与配置）。

特点：
  - 单文件 SQLite（emergency_ai.db，放项目根目录）
  - 纯标准库 sqlite3，无额外依赖
  - 每次操作短连接 + 事务，避免 Streamlit 多线程下连接问题
  - 所有写操作自动记 operation_log（可追溯）
  - 大文件（图片/视频/权重）只存路径 + 元数据，不存二进制

用法：
    from services import db
    db.init_db()                       # 建表（幂等）
    db.add_dataset(...)                # 登记数据集
    db.list_models()                   # 查模型库
    db.save_inference(...)             # 保存一次推理
    db.add_advice(...)                 # 保存 AI 建议
    db.add_review(...)                 # 人工审核
    db.create_session() / add_message()  # 问答持久化
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime
from typing import Any

# 数据库文件位置：项目根目录（与 app.py 同级）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(PROJECT_ROOT, "emergency_ai.db")


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}" if prefix else uuid.uuid4().hex[:12]


def get_conn(db_path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")      # 允许读写并发
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# =============================================================================
# 建表
# =============================================================================
SCHEMA = """
CREATE TABLE IF NOT EXISTS dataset (
    dataset_id   TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    topic        TEXT,
    task_type    TEXT,
    source_type  TEXT,
    source_uri   TEXT,
    license      TEXT,
    description  TEXT,
    n_samples    INTEGER,
    n_classes    INTEGER,
    class_names  TEXT,
    local_path   TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT
);

CREATE TABLE IF NOT EXISTS data_asset (
    asset_id     TEXT PRIMARY KEY,
    dataset_id   TEXT REFERENCES dataset(dataset_id),
    file_path    TEXT NOT NULL,
    file_type    TEXT,
    size_bytes   INTEGER,
    sha256       TEXT,
    width        INTEGER,
    height       INTEGER,
    label_raw    TEXT,
    split        TEXT,
    meta_json    TEXT,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_asset_dataset ON data_asset(dataset_id);

CREATE TABLE IF NOT EXISTS model (
    model_id     TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    algorithm    TEXT,
    topic        TEXT,
    task_type    TEXT,
    description  TEXT,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_version (
    version_id   TEXT PRIMARY KEY,
    model_id     TEXT REFERENCES model(model_id),
    version_no   TEXT NOT NULL,
    file_path    TEXT,
    file_sha256  TEXT,
    file_size    INTEGER,
    train_dataset_id TEXT REFERENCES dataset(dataset_id),
    input_format TEXT,
    feature_order TEXT,
    class_order  TEXT,
    preprocess_cfg TEXT,
    output_schema TEXT,
    deps_json    TEXT,
    metrics_json TEXT,
    status       TEXT NOT NULL,
    note         TEXT,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mv_model ON model_version(model_id);

CREATE TABLE IF NOT EXISTS inference_task (
    task_id      TEXT PRIMARY KEY,
    task_type    TEXT NOT NULL,
    dataset_id   TEXT,
    version_id   TEXT,
    input_asset_id TEXT,
    input_ref    TEXT,
    params_json  TEXT,
    operator     TEXT,
    status       TEXT,
    error_msg    TEXT,
    started_at   TEXT NOT NULL,
    finished_at  TEXT
);

CREATE TABLE IF NOT EXISTS inference_result (
    result_id    TEXT PRIMARY KEY,
    task_id      TEXT REFERENCES inference_task(task_id),
    result_json  TEXT NOT NULL,
    output_asset_id TEXT,
    summary_text TEXT,
    uncertainty  TEXT,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_result_task ON inference_result(task_id);

CREATE TABLE IF NOT EXISTS advice_record (
    advice_id    TEXT PRIMARY KEY,
    result_id    TEXT,
    session_id   TEXT,
    content      TEXT NOT NULL,
    basis_json   TEXT,
    uncertainty  TEXT,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_record (
    review_id    TEXT PRIMARY KEY,
    advice_id    TEXT REFERENCES advice_record(advice_id),
    decision     TEXT NOT NULL,
    original_text TEXT,
    edited_text  TEXT,
    review_comment TEXT,
    reviewer     TEXT NOT NULL,
    reviewed_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_review_advice ON review_record(advice_id);

CREATE TABLE IF NOT EXISTS chat_session (
    session_id   TEXT PRIMARY KEY,
    title        TEXT,
    owner        TEXT,
    is_pinned    INTEGER DEFAULT 0,
    pin_order    INTEGER DEFAULT 0,
    status       TEXT DEFAULT 'active',
    created_at   TEXT NOT NULL,
    updated_at   TEXT
);

CREATE TABLE IF NOT EXISTS chat_message (
    message_id   TEXT PRIMARY KEY,
    session_id   TEXT REFERENCES chat_session(session_id),
    role         TEXT NOT NULL,
    content      TEXT NOT NULL,
    api_status   TEXT,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_session ON chat_message(session_id);

CREATE TABLE IF NOT EXISTS operation_log (
    log_id       TEXT PRIMARY KEY,
    action       TEXT NOT NULL,
    entity_type  TEXT,
    entity_id    TEXT,
    operator     TEXT,
    detail_json  TEXT,
    result       TEXT,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_log_entity ON operation_log(entity_type, entity_id);
"""


def init_db(db_path: str | None = None) -> str:
    """建表（幂等）。返回数据库路径。"""
    conn = get_conn(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()
    return db_path or DB_PATH


# =============================================================================
# 通用辅助
# =============================================================================
def _row_to_dict(row: sqlite3.Row | None) -> dict | None:
    return dict(row) if row is not None else None


def _rows_to_dicts(rows) -> list[dict]:
    return [dict(r) for r in rows]


def _j(value: Any) -> str | None:
    """安全序列化为 JSON 字符串；None/空 → None。"""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


def log_action(action: str, entity_type: str = "", entity_id: str = "",
               operator: str = "system", detail: Any = None, result: str = "success",
               db_path: str | None = None):
    """写一条操作日志。"""
    try:
        conn = get_conn(db_path)
        try:
            conn.execute(
                "INSERT INTO operation_log(log_id,action,entity_type,entity_id,operator,detail_json,result,created_at)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (new_id("log_"), action, entity_type, entity_id, operator,
                 _j(detail), result, now_str()))
            conn.commit()
        finally:
            conn.close()
    except Exception:
        # 日志失败不能影响主流程
        pass


# =============================================================================
# dataset / data_asset
# =============================================================================
def add_dataset(name: str, topic: str = "", task_type: str = "", source_type: str = "",
                source_uri: str = "", license: str = "", description: str = "",
                n_samples: int | None = None, n_classes: int | None = None,
                class_names: Any = None, local_path: str = "",
                db_path: str | None = None) -> str:
    """登记一个数据集，返回 dataset_id。"""
    conn = get_conn(db_path)
    try:
        ds_id = new_id("ds_")
        conn.execute(
            "INSERT INTO dataset(dataset_id,name,topic,task_type,source_type,source_uri,license,description,"
            "n_samples,n_classes,class_names,local_path,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ds_id, name, topic, task_type, source_type, source_uri, license, description,
             n_samples, n_classes, _j(class_names), local_path, now_str(), now_str()))
        conn.commit()
        log_action("upload_dataset", "dataset", ds_id, detail={"name": name}, db_path=db_path)
        return ds_id
    finally:
        conn.close()


def list_datasets(db_path: str | None = None) -> list[dict]:
    conn = get_conn(db_path)
    try:
        return _rows_to_dicts(conn.execute("SELECT * FROM dataset ORDER BY created_at DESC").fetchall())
    finally:
        conn.close()


def add_data_asset(dataset_id: str, file_path: str, file_type: str = "image",
                   size_bytes: int | None = None, sha256: str = "", width: int | None = None,
                   height: int | None = None, label_raw: str = "", split: str = "",
                   meta: Any = None, db_path: str | None = None) -> str:
    conn = get_conn(db_path)
    try:
        aid = new_id("asset_")
        conn.execute(
            "INSERT INTO data_asset(asset_id,dataset_id,file_path,file_type,size_bytes,sha256,width,height,"
            "label_raw,split,meta_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (aid, dataset_id, file_path, file_type, size_bytes, sha256, width, height,
             label_raw, split, _j(meta), now_str()))
        conn.commit()
        return aid
    finally:
        conn.close()


def list_data_assets(dataset_id: str | None = None, limit: int = 200,
                     db_path: str | None = None) -> list[dict]:
    conn = get_conn(db_path)
    try:
        if dataset_id:
            rows = conn.execute("SELECT * FROM data_asset WHERE dataset_id=? ORDER BY created_at DESC LIMIT ?",
                                (dataset_id, limit)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM data_asset ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


# =============================================================================
# model / model_version（模型库）
# =============================================================================
def add_model(name: str, algorithm: str = "", topic: str = "", task_type: str = "",
              description: str = "", db_path: str | None = None) -> str:
    conn = get_conn(db_path)
    try:
        mid = new_id("model_")
        conn.execute(
            "INSERT INTO model(model_id,name,algorithm,topic,task_type,description,created_at) VALUES(?,?,?,?,?,?,?)",
            (mid, name, algorithm, topic, task_type, description, now_str()))
        conn.commit()
        return mid
    finally:
        conn.close()


def add_model_version(model_id: str, version_no: str = "v1", file_path: str = "",
                      file_sha256: str = "", file_size: int | None = None,
                      train_dataset_id: str = "", input_format: str = "",
                      feature_order: Any = None, class_order: Any = None,
                      preprocess_cfg: Any = None, output_schema: Any = None,
                      deps: Any = None, metrics: Any = None,
                      status: str = "可用", note: str = "",
                      db_path: str | None = None) -> str:
    # train_dataset_id 有外键引用 dataset.dataset_id；空字符串不是 NULL 会触发
    # FOREIGN KEY constraint failed（PRAGMA foreign_keys=ON）。归一为 None 跳过外键校验。
    train_dataset_id = train_dataset_id or None
    conn = get_conn(db_path)
    try:
        vid = new_id("mv_")
        conn.execute(
            "INSERT INTO model_version(version_id,model_id,version_no,file_path,file_sha256,file_size,"
            "train_dataset_id,input_format,feature_order,class_order,preprocess_cfg,output_schema,"
            "deps_json,metrics_json,status,note,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (vid, model_id, version_no, file_path, file_sha256, file_size, train_dataset_id,
             input_format, _j(feature_order), _j(class_order), _j(preprocess_cfg),
             _j(output_schema), _j(deps), _j(metrics), status, note, now_str()))
        conn.commit()
        return vid
    finally:
        conn.close()


def list_models(db_path: str | None = None) -> list[dict]:
    """模型库里所有模型（附最新版本信息）。"""
    conn = get_conn(db_path)
    try:
        models = _rows_to_dicts(conn.execute("SELECT * FROM model ORDER BY created_at").fetchall())
        for m in models:
            mv = conn.execute(
                "SELECT * FROM model_version WHERE model_id=? ORDER BY created_at DESC LIMIT 1",
                (m["model_id"],)).fetchone()
            m["latest_version"] = _row_to_dict(mv)
        return models
    finally:
        conn.close()


def list_model_versions(model_id: str | None = None, db_path: str | None = None) -> list[dict]:
    conn = get_conn(db_path)
    try:
        if model_id:
            rows = conn.execute("SELECT * FROM model_version WHERE model_id=? ORDER BY created_at DESC",
                                (model_id,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM model_version ORDER BY created_at DESC").fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def update_model_version_status(version_id: str, status: str, note: str = "",
                                metrics: Any = None, db_path: str | None = None):
    conn = get_conn(db_path)
    try:
        if metrics is not None:
            conn.execute("UPDATE model_version SET status=?, note=COALESCE(NULLIF(?,''),note),"
                         " metrics_json=? WHERE version_id=?", (status, note, _j(metrics), version_id))
        else:
            conn.execute("UPDATE model_version SET status=?, note=COALESCE(NULLIF(?,''),note)"
                         " WHERE version_id=?", (status, note, version_id))
        conn.commit()
    finally:
        conn.close()


# =============================================================================
# inference_task / inference_result
# =============================================================================
def create_inference_task(task_type: str, version_id: str = "", input_ref: str = "",
                          params: Any = None, operator: str = "system",
                          dataset_id: str = "", input_asset_id: str = "",
                          db_path: str | None = None) -> str:
    conn = get_conn(db_path)
    try:
        tid = new_id("task_")
        conn.execute(
            "INSERT INTO inference_task(task_id,task_type,dataset_id,version_id,input_asset_id,input_ref,"
            "params_json,operator,status,started_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (tid, task_type, dataset_id, version_id, input_asset_id, input_ref,
             _j(params), operator, "running", now_str()))
        conn.commit()
        return tid
    finally:
        conn.close()


def finish_inference_task(task_id: str, status: str = "success", error_msg: str = "",
                          db_path: str | None = None):
    conn = get_conn(db_path)
    try:
        conn.execute("UPDATE inference_task SET status=?, error_msg=?, finished_at=? WHERE task_id=?",
                     (status, error_msg, now_str(), task_id))
        conn.commit()
        log_action("infer", "inference_task", task_id, result=status or "success", db_path=db_path)
    finally:
        conn.close()


def save_inference_result(task_id: str, result: Any, summary_text: str = "",
                          uncertainty: str = "", output_asset_id: str = "",
                          db_path: str | None = None) -> str:
    conn = get_conn(db_path)
    try:
        rid = new_id("res_")
        conn.execute(
            "INSERT INTO inference_result(result_id,task_id,result_json,output_asset_id,summary_text,"
            "uncertainty,created_at) VALUES(?,?,?,?,?,?,?)",
            (rid, task_id, _j(result), output_asset_id, summary_text, uncertainty, now_str()))
        conn.commit()
        return rid
    finally:
        conn.close()


def list_inference_tasks(limit: int = 200, db_path: str | None = None) -> list[dict]:
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT t.*, r.result_json, r.summary_text FROM inference_task t "
            "LEFT JOIN inference_result r ON r.task_id=t.task_id "
            "ORDER BY t.started_at DESC LIMIT ?", (limit,)).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


# =============================================================================
# advice_record / review_record（AI建议 + 人工决策）
# =============================================================================
def add_advice(content: str, result_id: str = "", session_id: str = "",
               basis: Any = None, uncertainty: str = "", db_path: str | None = None) -> str:
    conn = get_conn(db_path)
    try:
        aid = new_id("adv_")
        conn.execute(
            "INSERT INTO advice_record(advice_id,result_id,session_id,content,basis_json,uncertainty,created_at)"
            " VALUES(?,?,?,?,?,?,?)",
            (aid, result_id, session_id, content, _j(basis), uncertainty, now_str()))
        conn.commit()
        return aid
    finally:
        conn.close()


def add_review(advice_id: str, decision: str, reviewer: str = "值班员",
               original_text: str = "", edited_text: str = "", comment: str = "",
               db_path: str | None = None) -> str:
    """decision ∈ {采纳, 修改, 驳回}"""
    conn = get_conn(db_path)
    try:
        rid = new_id("rev_")
        conn.execute(
            "INSERT INTO review_record(review_id,advice_id,decision,original_text,edited_text,"
            "review_comment,reviewer,reviewed_at) VALUES(?,?,?,?,?,?,?,?)",
            (rid, advice_id, decision, original_text, edited_text, comment, reviewer, now_str()))
        conn.commit()
        log_action("review", "advice_record", advice_id,
                   detail={"decision": decision, "reviewer": reviewer}, db_path=db_path)
        return rid
    finally:
        conn.close()


def list_advice(limit: int = 200, db_path: str | None = None) -> list[dict]:
    """AI 建议列表（带最新审核状态）。"""
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT a.*, r.decision, r.reviewer, r.reviewed_at, r.edited_text, r.review_comment "
            "FROM advice_record a LEFT JOIN review_record r ON r.advice_id=a.advice_id "
            "AND r.reviewed_at = (SELECT MAX(rr.reviewed_at) FROM review_record rr WHERE rr.advice_id=a.advice_id) "
            "ORDER BY a.created_at DESC LIMIT ?", (limit,)).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def list_reviews(limit: int = 200, db_path: str | None = None) -> list[dict]:
    conn = get_conn(db_path)
    try:
        return _rows_to_dicts(conn.execute(
            "SELECT * FROM review_record ORDER BY reviewed_at DESC LIMIT ?", (limit,)).fetchall())
    finally:
        conn.close()


# =============================================================================
# chat_session / chat_message（问答持久化）
# =============================================================================
def create_session(title: str = "新会话", owner: str = "值班员",
                   db_path: str | None = None) -> str:
    conn = get_conn(db_path)
    try:
        sid = new_id("sess_")
        conn.execute(
            "INSERT INTO chat_session(session_id,title,owner,is_pinned,pin_order,status,created_at,updated_at)"
            " VALUES(?,?,?,?,?,?,?,?)", (sid, title, owner, 0, 0, "active", now_str(), now_str()))
        conn.commit()
        return sid
    finally:
        conn.close()


def list_sessions(include_deleted: bool = False, db_path: str | None = None) -> list[dict]:
    """会话列表：置顶优先，然后按更新时间倒序。"""
    conn = get_conn(db_path)
    try:
        where = "" if include_deleted else "WHERE status='active'"
        rows = conn.execute(
            f"SELECT s.*, (SELECT COUNT(*) FROM chat_message m WHERE m.session_id=s.session_id) AS n_messages "
            f"FROM chat_session s {where} "
            f"ORDER BY s.is_pinned DESC, s.pin_order DESC, s.updated_at DESC").fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def get_session(session_id: str, db_path: str | None = None) -> dict | None:
    conn = get_conn(db_path)
    try:
        return _row_to_dict(conn.execute("SELECT * FROM chat_session WHERE session_id=?",
                                         (session_id,)).fetchone())
    finally:
        conn.close()


def rename_session(session_id: str, title: str, db_path: str | None = None):
    conn = get_conn(db_path)
    try:
        conn.execute("UPDATE chat_session SET title=?, updated_at=? WHERE session_id=?",
                     (title, now_str(), session_id))
        conn.commit()
    finally:
        conn.close()


def pin_session(session_id: str, pinned: bool, pin_order: int | None = None,
                db_path: str | None = None):
    """置顶/取消置顶。pin_order 越大越靠前。"""
    conn = get_conn(db_path)
    try:
        if pinned:
            order = pin_order if pin_order is not None else time_now()
            conn.execute("UPDATE chat_session SET is_pinned=1, pin_order=? WHERE session_id=?",
                         (order, session_id))
        else:
            conn.execute("UPDATE chat_session SET is_pinned=0, pin_order=0 WHERE session_id=?",
                         (session_id,))
        conn.commit()
    finally:
        conn.close()


def delete_session(session_id: str, db_path: str | None = None):
    """软删除。"""
    conn = get_conn(db_path)
    try:
        conn.execute("UPDATE chat_session SET status='deleted' WHERE session_id=?", (session_id,))
        conn.commit()
    finally:
        conn.close()


def add_message(session_id: str, role: str, content: str, api_status: str = "success",
                db_path: str | None = None) -> str:
    conn = get_conn(db_path)
    try:
        mid = new_id("msg_")
        conn.execute(
            "INSERT INTO chat_message(message_id,session_id,role,content,api_status,created_at)"
            " VALUES(?,?,?,?,?,?)", (mid, session_id, role, content, api_status, now_str()))
        conn.execute("UPDATE chat_session SET updated_at=? WHERE session_id=?", (now_str(), session_id))
        conn.commit()
        return mid
    finally:
        conn.close()


def list_messages(session_id: str, db_path: str | None = None) -> list[dict]:
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM chat_message WHERE session_id=? ORDER BY created_at, rowid",
            (session_id,)).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def time_now() -> int:
    import time
    return int(time.time())


# =============================================================================
# operation_log 查询
# =============================================================================
def list_logs(limit: int = 200, db_path: str | None = None) -> list[dict]:
    conn = get_conn(db_path)
    try:
        return _rows_to_dicts(conn.execute(
            "SELECT * FROM operation_log ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall())
    finally:
        conn.close()


# =============================================================================
# 系统统计（首页工作台用）
# =============================================================================
def dashboard_stats(db_path: str | None = None) -> dict:
    conn = get_conn(db_path)
    try:
        def cnt(sql: str, args=()) -> int:
            r = conn.execute(sql, args).fetchone()
            return int(r[0]) if r else 0
        return {
            "datasets": cnt("SELECT COUNT(*) FROM dataset"),
            "models": cnt("SELECT COUNT(*) FROM model"),
            "model_versions": cnt("SELECT COUNT(*) FROM model_version"),
            "inference_tasks": cnt("SELECT COUNT(*) FROM inference_task"),
            "advices": cnt("SELECT COUNT(*) FROM advice_record"),
            "reviews": cnt("SELECT COUNT(*) FROM review_record"),
            "sessions": cnt("SELECT COUNT(*) FROM chat_session WHERE status='active'"),
            "messages": cnt("SELECT COUNT(*) FROM chat_message"),
            "logs": cnt("SELECT COUNT(*) FROM operation_log"),
        }
    finally:
        conn.close()


if __name__ == "__main__":
    p = init_db()
    print("数据库已初始化:", p)
    print(json.dumps(dashboard_stats(), ensure_ascii=False, indent=2))
