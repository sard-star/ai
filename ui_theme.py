# -*- coding: utf-8 -*-
"""
ui_theme.py —— 应急智能研判系统 · 前端设计系统
================================================
集中管理所有页面共用的视觉规范与组件，避免各页面各写一套样式：

    - COLORS         调色板
    - inject_css()   注入全局样式（一次）
    - header()       统一页头（标题/说明/状态徽章）
    - card()         卡片容器
    - kpi()          KPI 指标卡
    - badge()        状态徽章
    - alert_bar()    告警条（红/橙/黄/蓝）
    - section()      分节标题
    - empty_state()  空状态提示
    - model_status() 模型/API 状态徽章

只做「展示」，不包含任何业务逻辑。
"""

from __future__ import annotations

import streamlit as st


# =============================================================================
# 一、设计变量
# =============================================================================
COLORS = {
    "bg": "#f5f7fa",
    "surface": "#ffffff",
    "ink": "#1f2937",
    "ink_soft": "#475569",
    "ink_mute": "#94a3b8",
    "line": "#e5e9f0",
    "primary": "#1A73E8",
    "primary_soft": "#e8f0fe",
    "red": "#dc2626",
    "orange": "#ea580c",
    "yellow": "#eab308",
    "blue": "#3b82f6",
    "green": "#16a34a",
    "teal": "#0d9488",
}

# 实验7 V7.1：按《系统重构(V7.0)》的八大业务模块组织导航。
# 每个模块列出真实存在的页面 key，保证"模块图上的每个模块都能点到"。
MODULES = [
    {"name": "综合工作台", "icon": "🏠", "desc": "任务概览、快捷操作、统一任务流程",
     "pages": ["总览"]},
    {"name": "数据资源管理", "icon": "📦", "desc": "数据集、图片、视频、结构化数据",
     "pages": ["数据资源"]},
    {"name": "模型应用中心", "icon": "🧭", "desc": "六类模型独立入口与运行",
     "pages": ["城市内涝", "滑坡聚类", "图像分类", "险情检测", "摄像头", "模型库"]},
    {"name": "DeepSeek智能助手", "icon": "🤖", "desc": "问答、解释、辅助分析",
     "pages": ["智能问答"]},
    {"name": "AI辅助研判", "icon": "🧠", "desc": "多模型结果综合展示与 AI 解释",
     "pages": ["AI辅助研判"]},
    {"name": "人工审核决策", "icon": "✅", "desc": "审核、采纳、修改、驳回",
     "pages": ["人工审核决策"]},
    {"name": "历史任务管理", "icon": "🕘", "desc": "任务记录、结果查看、操作日志",
     "pages": ["历史档案"]},
    {"name": "系统配置", "icon": "⚙️", "desc": "API、模型路径、运行状态",
     "pages": ["系统管理"]},
]

# 侧栏导航由八大模块生成（保持单一数据源，避免模块图与系统不一致）
NAV_GROUPS = [(f"{m['icon']} {m['name']}", m["pages"]) for m in MODULES]

# 实验7：用户角色 → 工作任务 → 系统功能（按用户任务组织模块）
# 每项任务映射到真实存在的系统页面，保证"以用户身份验证功能能否点到"。
ROLE_PROFILES = {
    "应急值守值班员": {
        "emoji": "🛡️",
        "duty": "7×24 值班值守，第一时间发现险情、看图研判并初报，必要时向指挥员提请复核。",
        "tasks": [
            ("实时摄像头巡检", "摄像头"),
            ("图片/视频险情检测", "险情检测"),
            ("洪水图像快速分类", "图像分类"),
            ("智能问答查询处置要点", "智能问答"),
        ],
    },
    "研判员": {
        "emoji": "🔍",
        "duty": "对结构化数据与遥感影像做量化分析，核验模型指标，产出可追溯的研判依据。",
        "tasks": [
            ("城市内涝数值预测与风险分类", "城市内涝"),
            ("滑坡遥感影像特征聚类", "滑坡聚类"),
            ("核验模型版本与评估指标", "模型库"),
            ("调阅数据集与来源", "数据资源"),
        ],
    },
    "指挥员": {
        "emoji": "🎖️",
        "duty": "审阅 AI 辅助建议并做最终决策（采纳/修改/驳回），追溯全过程档案。",
        "tasks": [
            ("审阅工作台态势", "总览"),
            ("审核 AI 建议并决策", "人工审核决策"),
            ("查询历史任务与操作日志", "历史档案"),
            ("查看系统运行信息", "系统管理"),
        ],
    },
}
DEFAULT_ROLE = "应急值守值班员"

LEVEL_COLOR = {
    "CRITICAL": "#dc2626",
    "HIGH": "#ea580c",
    "MEDIUM": "#eab308",
    "LOW": "#3b82f6",
    "NONE": "#94a3b8",
}


# =============================================================================
# 二、全局样式
# =============================================================================
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;500;700&display=swap');

    :root {
      --bg: #f5f7fa;          /* 浅灰背景 */
      --surface: #ffffff;     /* 白色内容区 */
      --ink: #1f2937;
      --ink-soft: #475569;
      --ink-mute: #94a3b8;
      --line: #e5e9f0;
      --primary: #1A73E8;     /* 主色：专业蓝 */
      --primary-soft: #e8f0fe;
    }

    html, body, [class*="css"] {
      font-family: 'Noto Sans SC', 'Microsoft YaHei', 'PingFang SC', sans-serif;
    }
    .stApp { background: var(--bg); }

    /* 主容器留白：大屏观感 */
    .block-container {
      padding-top: 1.4rem;
      padding-bottom: 3rem;
      max-width: 1560px;
    }

    /* ---------- 页头（浅色蓝白） ---------- */
    .hero {
      display: flex; align-items: flex-start; justify-content: space-between;
      background: #ffffff;
      border: 1px solid var(--line);
      border-left: 5px solid var(--primary);
      border-radius: 12px; padding: 22px 26px; color: var(--ink);
      box-shadow: 0 1px 3px rgba(16, 24, 40, .06);
      margin-bottom: 18px;
    }
    .hero .hero-title { font-size: 25px; font-weight: 700; letter-spacing: .3px; margin: 0; color: var(--ink); }
    .hero .hero-sub { margin-top: 8px; font-size: 13.5px; color: var(--ink-soft); line-height: 1.7; max-width: 820px; }
    .hero .hero-badges { display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }

    .badge {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 5px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
      background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1;
      white-space: nowrap;
    }
    /* 浅色内容区上的 badge 变体 */
    .badge.b-light-ok   { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .badge.b-light-warn { background: #ffedd5; color: #9a3412; border: 1px solid #fdba74; }
    .badge.b-light-err  { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .badge.b-light-plain{ background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }

    /* 页头（浅色 hero）上的 badge：沿用浅色变体，主色描边 */
    .hero .badge { background: var(--primary-soft); color: var(--primary); border-color: #c6dafc; }
    .hero .badge.ok { background: #dcfce7; color: #166534; border-color: #86efac; }
    .hero .badge.warn { background: #ffedd5; color: #9a3412; border-color: #fdba74; }
    .hero .badge.err { background: #fee2e2; color: #991b1b; border-color: #fca5a5; }
    .hero .badge.plain { background: #f1f5f9; color: #334155; border-color: #cbd5e1; }

    /* ---------- 卡片 ---------- */
    .card {
      background: var(--surface); border: 1px solid var(--line);
      border-radius: 12px; padding: 18px 20px;
      box-shadow: 0 1px 3px rgba(16, 24, 40, .05);
      margin-bottom: 14px;
    }
    .card-title { font-size: 15px; font-weight: 700; color: var(--ink); margin: 0 0 6px 0; }
    .card-sub { font-size: 12.5px; color: var(--ink-soft); line-height: 1.65; }

    /* ---------- KPI 指标卡 ---------- */
    .kpi {
      background: var(--surface); border: 1px solid var(--line);
      border-radius: 12px; padding: 16px 18px;
      box-shadow: 0 1px 3px rgba(16, 24, 40, .05);
      height: 100%;
    }
    .kpi .kpi-label { font-size: 12px; color: var(--ink-mute); font-weight: 600; letter-spacing: .3px; }
    .kpi .kpi-value { font-size: 28px; font-weight: 700; color: var(--primary); line-height: 1.25; margin-top: 2px; }
    .kpi .kpi-unit { font-size: 13px; color: var(--ink-soft); font-weight: 500; margin-left: 3px; }
    .kpi .kpi-delta { font-size: 12px; margin-top: 6px; color: var(--ink-soft); }
    .kpi.accent-red  { border-left: 4px solid #dc2626; }
    .kpi.accent-orange { border-left: 4px solid #ea580c; }
    .kpi.accent-yellow { border-left: 4px solid #eab308; }
    .kpi.accent-blue { border-left: 4px solid var(--primary); }

    /* ---------- 告警条 ---------- */
    .alert {
      border-radius: 12px; padding: 14px 18px; margin: 8px 0 12px 0;
      border-left: 6px solid var(--line); font-size: 13.5px; line-height: 1.7;
    }
    .alert h4 { margin: 0 0 4px 0; font-size: 15px; }
    .alert p { margin: 0; color: #334155; }

    /* ---------- 分节标题 ---------- */
    .section-head {
      display: flex; align-items: center; gap: 10px;
      margin: 18px 0 10px 0; font-size: 17px; font-weight: 700; color: var(--ink);
    }
    .section-head::before {
      content: ""; width: 4px; height: 18px; border-radius: 2px;
      background: var(--primary);
    }

    /* ---------- 空状态 ---------- */
    .empty {
      text-align: center; padding: 34px 16px; color: var(--ink-mute);
      border: 1px dashed #cbd5e1; border-radius: 14px; background: #f8fafc;
      font-size: 13.5px;
    }

    /* ---------- 侧边栏（浅色蓝白） ---------- */
    section[data-testid="stSidebar"] {
      background: #ffffff;
      border-right: 1px solid var(--line);
    }
    section[data-testid="stSidebar"] * { color: #334155 !important; }
    section[data-testid="stSidebar"] .sidebar-brand {
      display: flex; align-items: center; gap: 10px;
      padding: 6px 2px 14px 2px; border-bottom: 1px solid var(--line);
      margin-bottom: 8px;
    }
    .sidebar-brand .sb-logo {
      width: 38px; height: 38px; border-radius: 10px;
      background: var(--primary);
      display: flex; align-items: center; justify-content: center;
      font-size: 20px; color: #fff !important;
    }
    .sidebar-brand .sb-name { font-size: 15px; font-weight: 700; color: var(--ink) !important; line-height: 1.3; }
    .sidebar-brand .sb-ver { font-size: 11px; color: var(--primary) !important; }

    /* 导航按钮 */
    section[data-testid="stSidebar"] .stButton > button {
      width: 100%; text-align: left; border: 1px solid transparent; border-radius: 9px;
      background: transparent; color: #475569 !important;
      padding: 8px 12px; font-size: 13.5px; font-weight: 500;
      transition: all .15s ease;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
      background: var(--primary-soft); color: var(--primary) !important;
    }
    section[data-testid="stSidebar"] .stButton > button:focus { box-shadow: none; }
    section[data-testid="stSidebar"] .nav-group {
      font-size: 11.5px; font-weight: 700; letter-spacing: 1px;
      color: #94a3b8 !important; padding: 14px 4px 4px 4px; text-transform: uppercase;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
      background: var(--primary);
      color: #fff !important; font-weight: 600; border-color: var(--primary);
      box-shadow: none;
    }

    /* 侧栏底部状态 */
    .sb-status {
      margin-top: 14px; padding: 12px; border-radius: 10px;
      background: #f8fafc; border: 1px solid var(--line);
      font-size: 12px; line-height: 1.9; color: #475569 !important;
    }

    /* 表格/输入控件圆角统一 */
    .stDataFrame { border-radius: 12px; overflow: hidden; }
    .stTextInput input, .stTextArea textarea, .stSelectbox [data-baseweb="select"] > div {
      border-radius: 10px !important;
    }
    div[data-testid="stExpander"] {
      border: 1px solid var(--line) !important; border-radius: 12px !important;
      background: #fff !important;
    }
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# 三、组件
# =============================================================================
def header(title: str, subtitle: str = "", badges: list[tuple[str, str]] | None = None):
    """统一页头。badges: [(文本, 状态 class)]，class ∈ ok/warn/err/plain"""
    badge_html = ""
    if badges:
        badge_html = '<div class="hero-badges">' + "".join(
            f'<span class="badge {cls}">{text}</span>' for text, cls in badges) + "</div>"
    st.markdown(
        f"""<div class="hero">
              <div>
                <p class="hero-title">{title}</p>
                <div class="hero-sub">{subtitle}</div>
              </div>
              {badge_html}
            </div>""",
        unsafe_allow_html=True)


def section(text: str, emoji: str = ""):
    st.markdown(f'<div class="section-head">{emoji} {text}</div>', unsafe_allow_html=True)


def card(inner_html: str, title: str = "", sub: str = ""):
    head = ""
    if title:
        head = f'<div class="card-title">{title}</div>'
    if sub:
        head += f'<div class="card-sub">{sub}</div>'
    st.markdown(f'<div class="card">{head}{inner_html}</div>', unsafe_allow_html=True)


def kpi(label: str, value, unit: str = "", delta: str = "", accent: str = ""):
    acc = f" accent-{accent}" if accent else ""
    u = f'<span class="kpi-unit">{unit}</span>' if unit else ""
    d = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f'<div class="kpi{acc}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}{u}</div>{d}</div>',
        unsafe_allow_html=True)


def alert_bar(level: str, title: str, advice: str, color: str | None = None):
    """告警条。level 用于取色，也可直接传 color。"""
    c = color or LEVEL_COLOR.get(level, "#94a3b8")
    st.markdown(
        f'<div class="alert" style="border-left-color:{c}; background:{c}12;">'
        f'<h4 style="color:{c};">{title}</h4><p>{advice}</p></div>',
        unsafe_allow_html=True)


def badge(text: str, cls: str = "plain", hero: bool = False):
    """状态徽章。默认用于浅色主内容区（可读的深色字）；hero=True 时用于深色页头。"""
    if hero:
        st.markdown(f'<span class="badge {cls}">{text}</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="badge b-light-{cls}">{text}</span>', unsafe_allow_html=True)


def empty_state(text: str, emoji: str = "📭"):
    st.markdown(f'<div class="empty">{emoji}<br>{text}</div>', unsafe_allow_html=True)


def sidebar_brand():
    st.markdown(
        """<div class="sidebar-brand">
             <div class="sb-logo">🛟</div>
             <div>
               <div class="sb-name">应急智能研判系统</div>
               <div class="sb-ver">V7.0</div>
             </div>
           </div>""",
        unsafe_allow_html=True)


def sidebar_status(model_ok: bool, api_ok: bool, n_models: int = 0, n_logs: int = 0):
    """侧栏底部状态卡。"""
    m = '<span class="badge ok">就绪</span>' if model_ok else '<span class="badge warn">未就绪</span>'
    a = '<span class="badge ok">已配置</span>' if api_ok else '<span class="badge warn">未配置</span>'
    st.markdown(
        f"""<div class="sb-status">
             检测模型：{m}<br>
             智能问答：{a}<br>
             模型数：{n_models}　日志：{n_logs}
            </div>""",
        unsafe_allow_html=True)
