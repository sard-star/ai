# -*- coding: utf-8 -*-
"""
services/chat_proxy.py —— DeepSeek API 统一代理
=================================================
把所有对大模型的调用收口到这里：

    - 密钥只从环境变量 / .env 读取，不硬编码、不下发前端
    - 提供三个入口：
        chat_complete()  普通一次性问答（返回完整文本）
        chat_stream()    流式生成器（逐块返回）
        chat_quick()     快速问答（系统预设问题 + 数据快照注入）
    - 统一系统提示词：强调“依据数据、不编造灾情”
    - 统一错误处理：返回可读的失败原因（不伪装成功）
    - 每次调用可把消息写入 SQLite（可选）

用法：
    from services import chat_proxy
    text = chat_proxy.chat_complete([{"role":"user","content":"..."}])
    for chunk in chat_proxy.chat_stream(messages): ...
"""

from __future__ import annotations

import os
from typing import Iterator

from . import db as _db

# 默认系统提示词（与实验6 保持一致的“底线”）
DEFAULT_SYSTEM_PROMPT = """你是一个专业、冷静的应急智能值守助手。
【你的能力】解答气象常识、地理知识、灾害避险指南，并结合系统提供的快照数据分析。
【绝对底线】如果用户询问具体的实时灾情数据（如某地伤亡人数、具体降雨量），且未提供数据上下文，请回答“暂无实时数据，请以官方通报为准”，绝不编造。
"""


# =============================================================================
# 配置读取（延迟、每次读取，便于 UI 修改 .env 后立即生效）
# =============================================================================
def _load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass


def _secret_get(name: str, default: str = "") -> str:
    """云端兼容：访客会话密钥(BYOK) > Streamlit Secrets > 环境变量 > .env。"""
    try:
        import streamlit as st
        # 0) 访客在页面上临时输入的自带密钥（仅当前浏览器会话，不落盘）
        if name == "DEEPSEEK_API_KEY":
            guest = st.session_state.get("guest_api_key", "") if hasattr(st, "session_state") else ""
            if guest:
                return str(guest)
        # 1) Streamlit Cloud Secrets
        v = st.secrets.get(name, "")
        if v:
            return str(v)
    except Exception:
        pass
    # 2) 环境变量（Hugging Face Spaces / 本地 .env 注入）
    return os.getenv(name, default)


def get_config() -> dict:
    _load_env()
    return {
        "api_key": _secret_get("DEEPSEEK_API_KEY", ""),
        "base_url": _secret_get("BASE_URL", "https://api.deepseek.com"),
        "model": _secret_get("MODEL_NAME", "deepseek-chat"),
    }


def is_configured() -> bool:
    return bool(get_config()["api_key"])


def _client(config: dict):
    from openai import OpenAI
    return OpenAI(api_key=config["api_key"], base_url=config["base_url"])


# =============================================================================
# 快照数据（给“注入快照”类快速问答用）
# =============================================================================
def get_data_snapshot() -> str:
    """从城市内涝数据集里抽一段系统级快照，供大模型引用。"""
    try:
        from . import regression
        df = regression.load_urban_data()
        if df is None or len(df) == 0:
            return ""
        red = df[df["risk_labels"].astype(str).str.contains("ponding_hotspot", na=False)]
        top = df.nlargest(1, "historical_rainfall_intensity_mm_hr").iloc[0]
        return (f"【系统实时快照】\n"
                f"1. 当前有 {len(red)} 个积水热点（ponding_hotspot）路段。\n"
                f"2. 历史最大降雨在 {top.get('city_name','未知')}，"
                f"达 {float(top.get('historical_rainfall_intensity_mm_hr', 0)):.1f} mm/h。\n"
                f"3. 数据集共 {len(df)} 条路段记录。\n")
    except Exception:
        return ""


# =============================================================================
# 调用入口
# =============================================================================
def chat_complete(messages: list[dict], system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                  extra_context: str = "", timeout: int = 30,
                  max_tokens: int | None = None) -> tuple[str, str]:
    """
    非流式问答。
    返回 (回答文本, api_status)；api_status ∈ {success, not_configured, error:<msg>, timeout}
    """
    config = get_config()
    if not config["api_key"]:
        return "⚠️ 未配置 DEEPSEEK_API_KEY，请在 .env 中设置后再使用问答功能。", "not_configured"

    full = [{"role": "system", "content": system_prompt}]
    if extra_context:
        full.append({"role": "system", "content": extra_context})
    full += messages

    try:
        client = _client(config)
        kwargs = dict(model=config["model"], messages=full, timeout=timeout)
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        resp = client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or ""), "success"
    except Exception as e:
        msg = str(e)
        if "timeout" in msg.lower() or "timed out" in msg.lower():
            return f"⏱️ 请求超时：{msg}", "timeout"
        return f"❌ 调用失败：{msg}", f"error:{msg[:200]}"


def chat_stream(messages: list[dict], system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                extra_context: str = "", timeout: int = 30) -> Iterator[str]:
    """流式问答生成器。失败时 yield 一段可读错误文本。"""
    config = get_config()
    if not config["api_key"]:
        yield "⚠️ 未配置 DEEPSEEK_API_KEY，请在 .env 中设置后再使用问答功能。"
        return

    full = [{"role": "system", "content": system_prompt}]
    if extra_context:
        full.append({"role": "system", "content": extra_context})
    full += messages

    try:
        client = _client(config)
        stream = client.chat.completions.create(
            model=config["model"], messages=full, timeout=timeout, stream=True)
        for chunk in stream:
            try:
                delta = chunk.choices[0].delta.content
            except Exception:
                delta = None
            if delta:
                yield delta
    except Exception as e:
        yield f"❌ 调用失败：{str(e)}"


# =============================================================================
# 快速问答（预设问题 + 可选快照注入）
# =============================================================================
def quick_questions() -> list[dict]:
    """返回系统内置的快速问答条目：{label, prompt, inject_data}"""
    return [
        {
            "label": "📊 注入快照并分析",
            "prompt": "请结合当前的系统数据快照，帮我写一段今日值班情况概述，并给出 3 条防范建议。",
            "inject_data": True,
        },
        {
            "label": "⚠️ 生成暴雨预警通知",
            "prompt": "假设目前降雨量已经超过 50mm/h，请帮我起草一份发给街道办的山洪气象预警通知，要求包含防范措施。",
            "inject_data": False,
        },
        {
            "label": "🚁 无人机巡查建议",
            "prompt": "当前有红色暴雨预警，如果我要派无人机去巡查高危路段，有什么注意事项？",
            "inject_data": False,
        },
        {
            "label": "🖼️ 图像识别结果解读",
            "prompt": "请解释：YOLO 目标检测模型输出的“火焰/烟雾/人员/车辆”各代表什么风险，我应该如何据此做处置决策？",
            "inject_data": False,
        },
        {
            "label": "🧭 系统操作指引",
            "prompt": "请简要说明这个应急智能系统的各模块用途，以及我作为值班员应如何使用模型库与人工审核。",
            "inject_data": False,
        },
    ]


# =============================================================================
# 带持久化的对话（供 app.py 实验6 面板使用）
# =============================================================================
def send_and_save(session_id: str, user_text: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                  extra_context: str = "", stream: bool = True) -> Iterator[str]:
    """
    发送一条用户消息并流式返回回答；同时把双方消息写入 SQLite。
    若回答失败也写入 api_status，保证可追溯。
    """
    history = _db.list_messages(session_id)
    messages = [{"role": m["role"], "content": m["content"]} for m in history
                if m["role"] in ("user", "assistant")][-20:]
    messages.append({"role": "user", "content": user_text})
    _db.add_message(session_id, "user", user_text)

    if stream:
        chunks = []
        for chunk in chat_stream(messages, system_prompt=system_prompt, extra_context=extra_context):
            chunks.append(chunk)
            yield chunk
        full = "".join(chunks)
    else:
        full, status = chat_complete(messages, system_prompt=system_prompt, extra_context=extra_context)
        yield full

    status = "success" if not full.strip().startswith(("❌", "⚠️", "⏱️")) else "error"
    _db.add_message(session_id, "assistant", full, api_status=status)


__all__ = [
    "DEFAULT_SYSTEM_PROMPT", "get_config", "is_configured",
    "get_data_snapshot", "chat_complete", "chat_stream",
    "quick_questions", "send_and_save",
]
