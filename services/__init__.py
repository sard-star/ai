# -*- coding: utf-8 -*-
"""
services —— 应急智能管理系统 · 服务层
====================================
把“数据库 / 模型库 / 推理 / DeepSeek 代理”从 Streamlit 页面中抽出来，
让 app.py（主系统）和 yolo.py / 11.py 等入口共用同一套能力。

模块：
    db.py              SQLite 数据库封装（建表、增删查改、操作日志）
    model_registry.py  模型库（登记/查询/状态/版本/评估指标）
    regression.py      线性回归 + 逻辑回归（训练/预测/评估）
    chat_proxy.py      DeepSeek API 统一代理（密钥只在服务端读取）
    camera.py          实时摄像头检测（OpenCV 逐帧 + YOLO）
"""
